/* victorymetal-daemon: the arm64 half of the split bridge (SPEC §2).
 * Linked with the same unix sources as victorymetal.so, built -arch arm64
 * -DVM_SPLIT_DAEMON, and runs their __wine_unix_call_funcs on params the
 * x86_64 proxy marshalled (split_marshal.h).
 *
 * Threads: control (Mach messages), ring executor (ordered records, never
 * waits on the proxy: R8), one sync thread per proxy slot (P1-3), watchdog
 * (proxy dead name, parent NOTE_EXIT), heartbeat. */
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include "split_classes.h"
#include "split_marshal.h"
#include "split_wait.h"
#include "winemetal_thunks.h"
#include "gpu_profile.h"
#include "pass.h"
#include "rt.h"
#include "as_async.h"
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <servers/bootstrap.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/event.h>
#include <sys/sysctl.h>
#include <unistd.h>

typedef int32_t NTSTATUS_T;
#define ST_SUCCESS 0
#define ST_UNSUCCESSFUL ((NTSTATUS_T)0xC0000001)
#define ST_NOT_IMPLEMENTED ((NTSTATUS_T)0xC0000002)
#define ST_INVALID_HANDLE ((NTSTATUS_T)0xC0000008)
#define ST_INVALID_PARAMETER ((NTSTATUS_T)0xC000000D)
#define ST_IO_TIMEOUT ((NTSTATUS_T)0xC00000B5)

extern const void *__wine_unix_call_funcs[];
typedef NTSTATUS_T (*sb_unix_fn)(void *);

/* winemetal_unix.c references NtSetEvent (setWin32EventAtValue, sel 104,
 * no production caller): never reached in the daemon. */
NTSTATUS_T
NtSetEvent(void *handle, void *prev) {
  (void)handle;
  (void)prev;
  return ST_NOT_IMPLEMENTED;
}
MTLPixelFormat to_metal_pixel_format(uint32_t format);

static struct sb_ctl *ctl;
static uint8_t *ring;
static uint64_t ring_bytes;
static semaphore_t exec_sem, space_sem, present_sem;
static mach_port_t proxy_port, my_port, notify_port;

struct dslot {
  uint8_t *buf;
  uint64_t bytes;
  semaphore_t req, rep;
  pthread_t thread;
  int running;
};
static struct dslot dslots[SB_SLOTS];

struct dregion {
  uint8_t *va;
  uint64_t len;
  int transient;
};
static struct dregion *regions;
/* region unmaps (NoCopy deallocator, any thread) against remap mirrors
 * (control thread): a mirror never maps into a range already given back */
static os_unfair_lock region_lock = OS_UNFAIR_LOCK_INIT;
static int selftest_enabled;

#define LOG(...)                                                                                                       \
  do {                                                                                                                 \
    fprintf(stderr, "victorymetal-daemon: " __VA_ARGS__);                                                              \
    fputc('\n', stderr);                                                                                               \
  } while (0)

static void
die(const char *what, kern_return_t kr) {
  LOG("FATAL %s kr=%d (%s)", what, kr, mach_error_string(kr));
  _exit(3);
}

/* ------------------------------------------------- client handle table */

static os_unfair_lock ctab_lock = OS_UNFAIR_LOCK_INIT;
static uint64_t *ctab_key, *ctab_val;
static uint64_t ctab_cap, ctab_n;

static uint64_t
ctab_hash(uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdull;
  k ^= k >> 33;
  return k;
}

static void
ctab_put_locked(uint64_t k, uint64_t v) {
  for (uint64_t i = ctab_hash(k) & (ctab_cap - 1);; i = (i + 1) & (ctab_cap - 1))
    if (ctab_key[i] == 0 || ctab_key[i] == k) {
      if (ctab_key[i] == 0)
        ctab_n++;
      ctab_key[i] = k;
      ctab_val[i] = v;
      return;
    }
}

static void
ctab_put(uint64_t k, uint64_t v) {
  os_unfair_lock_lock(&ctab_lock);
  if ((ctab_n + 1) * 2 > ctab_cap) {
    uint64_t oc = ctab_cap, *ok = ctab_key, *ov = ctab_val;
    ctab_cap = oc ? oc * 2 : 4096;
    ctab_key = calloc(ctab_cap, 8);
    ctab_val = calloc(ctab_cap, 8);
    ctab_n = 0;
    for (uint64_t i = 0; i < oc; i++)
      if (ok[i] && ok[i] != 1)
        ctab_put_locked(ok[i], ov[i]);
    free(ok);
    free(ov);
  }
  ctab_put_locked(k, v);
  os_unfair_lock_unlock(&ctab_lock);
}

/* key 1 = tombstone */
static uint64_t
ctab_get(uint64_t k, int remove) {
  uint64_t v = 0;
  os_unfair_lock_lock(&ctab_lock);
  if (ctab_cap)
    for (uint64_t i = ctab_hash(k) & (ctab_cap - 1);; i = (i + 1) & (ctab_cap - 1)) {
      if (ctab_key[i] == 0)
        break;
      if (ctab_key[i] == k) {
        v = ctab_val[i];
        if (remove) {
          ctab_key[i] = 1;
          ctab_val[i] = 0;
        }
        break;
      }
    }
  os_unfair_lock_unlock(&ctab_lock);
  return v;
}

static uint64_t
xlate(uint64_t h) {
  return SB_IN_TABLE(h) ? ctab_get(h, 0) : h;
}

/* An arm64 ObjC tagged pointer has bit 63 set, the client-handle bit. Bind
 * it to a table handle (bits 63+62) before it crosses: the proxy then never
 * fences on it and the daemon translates it back like a client handle. One
 * handle per crossing, dropped by that crossing's RELEASE. */
static uint64_t
tagged_bind(uint64_t v) {
  static _Atomic uint64_t next = 1;
  uint64_t h = SB_TAGGED_BITS | atomic_fetch_add(&next, 1);
  ctab_put(h, v);
  atomic_fetch_add(&ctl->tagged_live, 1);
  return h;
}

/* ------------------------------------------------------ swapchains */

struct dswap {
  IOSurfaceRef surf[SB_SWAP_IMAGES];
  id<MTLTexture> tex[SB_SWAP_IMAGES];
};
static struct dswap swaps[SB_SWAPCHAINS];

/* ------------------------------------------- Slice 4: pool heap ranges */

/* Contents of the VM_PoolHeapNew buffers made here (sel 169): the only
 * daemon memory SB_CTL_POOL_EXPORT hands out. Kept for the run (a pool has
 * 4 sections); the proxy maps each right after the call. */
#define POOL_RANGES 64u
static os_unfair_lock poolr_lock = OS_UNFAIR_LOCK_INIT;
static struct {
  uint64_t va, len;
} pool_ranges[POOL_RANGES];
static unsigned pool_range_next;

static void
pool_range_add(uint64_t va, uint64_t len) {
  os_unfair_lock_lock(&poolr_lock);
  unsigned i = pool_range_next++ % POOL_RANGES;
  pool_ranges[i].va = va;
  pool_ranges[i].len = len;
  os_unfair_lock_unlock(&poolr_lock);
}

static int
pool_range_has(uint64_t a, uint64_t len) {
  int hit = 0;
  os_unfair_lock_lock(&poolr_lock);
  for (unsigned i = 0; i < POOL_RANGES && !hit; i++)
    hit = pool_ranges[i].va && a >= pool_ranges[i].va && len <= pool_ranges[i].len &&
          a - pool_ranges[i].va <= pool_ranges[i].len - len;
  os_unfair_lock_unlock(&poolr_lock);
  return hit;
}

/* SB_CTL_POOL_EXPORT: one memory entry over daemon [a0, a0 + a1) sharing
 * its pages (no copy); it may cover less (an entry stops at the first VM
 * entry boundary): r a0 = what it covers, rounded down to a host page. */
static void
ctl_pool_export(const sb_ctl_msg *q, sb_ctl_msg *r) {
  uint64_t a = (uint64_t)q->a[0], len = (uint64_t)q->a[1];
  if (!len || ((a | len) & (SB_PAGE - 1)) || !pool_range_has(a, len)) {
    r->kr = KERN_INVALID_ARGUMENT;
    return;
  }
  memory_object_size_t sz = len;
  mach_port_t entry = MACH_PORT_NULL;
  kern_return_t kr = mach_make_memory_entry_64(mach_task_self(), &sz, a, VM_PROT_READ | VM_PROT_WRITE, &entry,
                                               MACH_PORT_NULL);
  if (kr) {
    /* refused across a VM entry boundary: ask for the entry holding a only */
    mach_vm_address_t ra = a;
    mach_vm_size_t rs = 0;
    vm_region_basic_info_data_64_t bi;
    mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t obj = MACH_PORT_NULL;
    if (!mach_vm_region(mach_task_self(), &ra, &rs, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&bi, &cnt, &obj) &&
        ra <= a && ra + rs > a) {
      sz = ra + rs - a < len ? ra + rs - a : len;
      entry = MACH_PORT_NULL;
      kr = mach_make_memory_entry_64(mach_task_self(), &sz, a, VM_PROT_READ | VM_PROT_WRITE, &entry, MACH_PORT_NULL);
    }
  }
  if (sz > len)
    sz = len;
  sz &= ~(memory_object_size_t)(SB_PAGE - 1);
  if (kr || !sz) {
    if (entry != MACH_PORT_NULL)
      mach_port_deallocate(mach_task_self(), entry);
    r->kr = kr ? kr : KERN_INVALID_ADDRESS;
    return;
  }
  r->p[0].name = entry;
  r->p[0].disposition = MACH_MSG_TYPE_MOVE_SEND;
  r->a[0] = (int64_t)sz;
  r->kr = KERN_SUCCESS;
}

/* ------------------------------------ Slice 4: currentAllocatedSize */

/* The reading the proxy answers sel 6 from (split_proto.h alloc_*). Taken
 * by the sampler thread when a sync creation completed or a RELEASE record
 * ran (alloc_dirty), and by every sel 6 round trip. Labels: alloc_exec and
 * alloc_gen are loaded before the reading, so it includes at least that. */
static os_unfair_lock alloc_lock = OS_UNFAIR_LOCK_INIT;
static semaphore_t alloc_sem;
static _Atomic uint32_t alloc_dirty;
static _Atomic int alloc_have; /* a device was asked about (sel 6) */

static void
alloc_publish(uint64_t device, uint64_t value, uint64_t exec, uint64_t gen) {
  os_unfair_lock_lock(&alloc_lock);
  uint64_t s = atomic_load_explicit(&ctl->alloc_seq, memory_order_relaxed);
  atomic_store_explicit(&ctl->alloc_seq, s + 1, memory_order_relaxed);
  atomic_thread_fence(memory_order_release);
  atomic_store_explicit(&ctl->alloc_device, device, memory_order_relaxed);
  atomic_store_explicit(&ctl->alloc_value, value, memory_order_relaxed);
  atomic_store_explicit(&ctl->alloc_exec, exec, memory_order_relaxed);
  atomic_store_explicit(&ctl->alloc_gen, gen, memory_order_relaxed);
  atomic_store_explicit(&ctl->alloc_seq, s + 2, memory_order_release);
  os_unfair_lock_unlock(&alloc_lock);
}

static void
alloc_dirty_signal(void) {
  if (atomic_load_explicit(&alloc_have, memory_order_relaxed) &&
      !atomic_exchange_explicit(&alloc_dirty, 1, memory_order_acq_rel))
    semaphore_signal(alloc_sem);
}

static void *
alloc_sampler(void *arg) {
  (void)arg;
  pthread_setname_np("vm-split-alloc");
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
  for (;;) {
    mach_timespec_t ts = {0, 100 * 1000 * 1000};
    semaphore_timedwait(alloc_sem, ts);
    if (!ctl || !atomic_exchange_explicit(&alloc_dirty, 0, memory_order_acq_rel))
      continue;
    uint64_t gen = atomic_load_explicit(&ctl->create_done, memory_order_acquire);
    uint64_t exec = atomic_load_explicit(&ctl->executed, memory_order_acquire);
    struct unixcall_generic_obj_uint64_ret q = {atomic_load_explicit(&ctl->alloc_device, memory_order_relaxed), 0};
    @autoreleasepool {
      ((sb_unix_fn)__wine_unix_call_funcs[6])(&q);
    }
    alloc_publish(q.handle, q.ret, exec, gen);
    atomic_fetch_add_explicit(&ctl->alloc_samples, 1, memory_order_relaxed);
    usleep(50); /* coalesce a burst of releases into the next reading */
  }
  return NULL;
}

/* ------------------------------------------------ Slice 4: self-test */

/* --ipc only (VICTORY_METAL_SPLIT_SELFTEST=1): an object that answers the
 * messages sel 6/13/14 and VM_PoolHeapNew send, so they run end to end with
 * no GPU. currentAllocatedSize = live objects x 64 KiB, so a stale cached
 * reading shows. */
static _Atomic uint64_t sbt_live;
@interface SBTestObject : NSObject
@end
/* Slice 5: a timestamp sample buffer (no GPU): samples start as 0x5757, what
 * an earlier command buffer would have left; a sampled test pass writes
 * 1000 + index */
@interface SBTestSampleBuffer : SBTestObject {
@public
  uint64_t *vals;
  NSUInteger n;
}
- (instancetype)initWithCount:(NSUInteger)count;
- (void)writeFrom:(NSUInteger)base count:(NSUInteger)k;
@end
/* Slice 5: a command buffer still on the GPU (status Scheduled) */
@interface SBTestPendingCB : SBTestObject
@end
/* Slice 5 (P2-4): a command buffer the GPU failed (status Error) */
@interface SBTestErrorCB : SBTestObject
@end
@interface SBTestCounterSet : NSObject
@end
@implementation SBTestCounterSet
- (NSString *)name {
  return MTLCommonCounterSetTimestamp;
}
- (NSArray *)counters {
  return @[];
}
@end
@implementation SBTestObject
- (instancetype)init {
  if ((self = [super init]))
    atomic_fetch_add(&sbt_live, 1);
  return self;
}
- (void)dealloc {
  atomic_fetch_sub(&sbt_live, 1);
  [super dealloc];
}
- (NSUInteger)currentAllocatedSize {
  return (NSUInteger)(atomic_load(&sbt_live) << 16);
}
- (void)waitUntilCompleted {
}
- (MTLCommandBufferStatus)status {
  return MTLCommandBufferStatusCompleted;
}
/* Slice 5: VM_GpuProfile's device and command buffer messages */
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)point {
  return point == MTLCounterSamplingPointAtStageBoundary;
}
- (NSArray *)counterSets {
  return @[ [[[SBTestCounterSet alloc] init] autorelease] ];
}
- (id)newCounterSampleBufferWithDescriptor:(MTLCounterSampleBufferDescriptor *)desc error:(NSError **)error {
  if (error)
    *error = nil;
  return [[SBTestSampleBuffer alloc] initWithCount:desc.sampleCount];
}
- (void)sampleTimestamps:(MTLTimestamp *)cpu gpuTimestamp:(MTLTimestamp *)gpu {
  *cpu = 111;
  *gpu = 222;
}
- (CFTimeInterval)GPUStartTime {
  return 1.5;
}
- (CFTimeInterval)GPUEndTime {
  return 2.5;
}
@end
@implementation SBTestSampleBuffer
- (instancetype)initWithCount:(NSUInteger)count {
  if ((self = [super init])) {
    n = count;
    vals = malloc(count * sizeof *vals + 8);
    for (NSUInteger i = 0; i < count; i++)
      vals[i] = 0x5757;
  }
  return self;
}
- (void)dealloc {
  free(vals);
  [super dealloc];
}
- (NSUInteger)sampleCount {
  return n;
}
- (NSData *)resolveCounterRange:(NSRange)range {
  if (range.location + range.length > n)
    return nil;
  return [NSData dataWithBytes:vals + range.location length:range.length * sizeof *vals];
}
- (void)writeFrom:(NSUInteger)base count:(NSUInteger)k {
  for (NSUInteger i = 0; i < k && base + i < n; i++)
    vals[base + i] = 1000 + base + i;
}
@end
@implementation SBTestPendingCB
- (MTLCommandBufferStatus)status {
  return MTLCommandBufferStatusScheduled;
}
@end
@implementation SBTestErrorCB
- (MTLCommandBufferStatus)status {
  return MTLCommandBufferStatusError;
}
@end

/* VM_PoolHeapNew on an SBTestObject "device": test objects for the heap and
 * buffer, contents over three VM entries (one memory entry cannot cover
 * them) with a pattern; gpu_address = the daemon contents, for the test. */
static NTSTATUS_T
selftest_pool_heap(struct vm_pool_heap_params *p) {
  const uint64_t L = 4 * SB_PAGE;
  uint64_t len = (p->length + 3 * L - 1) / (3 * L) * (3 * L);
  mach_vm_address_t a = 0;
  if (mach_vm_map(mach_task_self(), &a, len, SB_PAGE - 1, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0, FALSE, VM_PROT_NONE,
                  VM_PROT_ALL, VM_INHERIT_NONE))
    return ST_UNSUCCESSFUL;
  uint64_t piece = len / 3;
  for (uint64_t i = 0; i < 3; i++) {
    memory_object_size_t sz = piece;
    mach_port_t e = MACH_PORT_NULL;
    mach_vm_address_t at = a + i * piece;
    kern_return_t kr = mach_make_memory_entry_64(mach_task_self(), &sz, 0,
                                                 MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE, &e, MACH_PORT_NULL);
    if (!kr)
      kr = mach_vm_map(mach_task_self(), &at, piece, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, e, 0, FALSE,
                       VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
    if (e != MACH_PORT_NULL)
      mach_port_deallocate(mach_task_self(), e);
    if (kr)
      return ST_UNSUCCESSFUL;
    for (uint64_t o = 0; o < piece; o += 8)
      *(uint64_t *)(uintptr_t)(at + o) = ((0xE1ull + i) << 56) | o;
  }
  p->max_buffer_length = 1ull << 40;
  p->heap = (uint64_t)[[SBTestObject alloc] init];
  p->buffer = (uint64_t)[[SBTestObject alloc] init];
  p->contents = a;
  p->gpu_address = a;
  p->heap_size = len;
  p->status = VM_POOL_HEAP_OK;
  return ST_SUCCESS;
}

/* -------------------------------- Slice 5: VM_GpuProfile and native RT */

/* Per sample buffer NEW_BUFFER made, one word per sample: the command
 * buffer whose ENCODE (an ordered sync call, P1-2) last set a sampled pass up
 * at that index, or 0 (P2-4). RESOLVE of command buffer cb reads a sample
 * only when its owner is cb, then clears the owners of the range it read:
 * each command buffer use of a pooled buffer resolves its own samples once,
 * and a pass that was refused sampling, never ran here, or belonged to an
 * earlier use reads MTLCounterErrorValue, never whatever an earlier command
 * buffer left. An errored command buffer reads nothing.
 *
 * Open addressing, linear probing, tombstones (P2-5): the final RELEASE of
 * a tracked buffer (gp_forget) removes its entry and frees its owners
 * outside the lock; a tombstone keeps the probe chains of the others whole
 * and is reused by the next insert. gp_lock is a leaf: held for the table
 * and the words only, never across a Metal call, an allocation, a free or a
 * wait. */
#define GP_BUFS 1024u              /* the Rust pool makes 256 at most */
#define GP_SAMPLES_MAX (1u << 20)  /* samples per buffer the daemon tracks */
#define GP_ERROR_VALUE UINT64_MAX  /* MTLCounterErrorValue */
#define GP_STATUS_POLL_NS 100000000ull
#define GP_EMPTY 0ull
#define GP_TOMB 1ull /* never an object address */

struct gp_buf {
  uint64_t buf; /* GP_EMPTY, GP_TOMB or the buffer */
  uint32_t count;
  uint64_t *owner;
};
static struct gp_buf gp_bufs[GP_BUFS];
static os_unfair_lock gp_lock = OS_UNFAIR_LOCK_INIT;
static _Atomic uint32_t gp_live; /* entries holding a buffer: RELEASE skips the lookup at 0 */

static struct gp_buf *
gp_find_locked(uint64_t buf, int create) {
  if (buf <= GP_TOMB)
    return NULL;
  uint32_t h = (uint32_t)(ctab_hash(buf) % GP_BUFS);
  struct gp_buf *tomb = NULL;
  for (uint32_t i = 0; i < GP_BUFS; i++) {
    struct gp_buf *e = &gp_bufs[(h + i) % GP_BUFS];
    if (e->buf == buf)
      return e;
    if (e->buf == GP_TOMB) {
      if (!tomb)
        tomb = e;
      continue;
    }
    if (e->buf == GP_EMPTY) {
      if (!create)
        return NULL;
      e = tomb ? tomb : e;
      e->buf = buf;
      e->count = 0;
      e->owner = NULL;
      atomic_fetch_add_explicit(&gp_live, 1, memory_order_relaxed);
      return e;
    }
  }
  if (create && tomb) {
    tomb->buf = buf;
    tomb->count = 0;
    tomb->owner = NULL;
    atomic_fetch_add_explicit(&gp_live, 1, memory_order_relaxed);
    return tomb;
  }
  return NULL;
}

/* 0: the table is full (the caller drops the buffer) */
static int
gp_track(uint64_t buf, uint32_t count) {
  uint64_t *o = calloc(count ? count : 1, sizeof *o); /* nothing written yet */
  if (!o)
    return 0;
  uint64_t *old = NULL;
  os_unfair_lock_lock(&gp_lock);
  struct gp_buf *e = gp_find_locked(buf, 1);
  if (e) {
    old = e->owner;
    e->owner = o;
    e->count = count;
  }
  os_unfair_lock_unlock(&gp_lock);
  free(e ? old : o);
  return e != NULL;
}

/* The final RELEASE of h (P2-5): its entry goes, a tombstone stays. */
static void
gp_forget(uint64_t h) {
  if (!atomic_load_explicit(&gp_live, memory_order_relaxed))
    return;
  uint64_t *old = NULL;
  os_unfair_lock_lock(&gp_lock);
  struct gp_buf *e = gp_find_locked(h, 0);
  if (e) {
    old = e->owner;
    e->buf = GP_TOMB;
    e->owner = NULL;
    e->count = 0;
    atomic_fetch_sub_explicit(&gp_live, 1, memory_order_relaxed);
  }
  os_unfair_lock_unlock(&gp_lock);
  free(old);
}

/* ENCODE ran: the n samples from base belong to cb when sampled, else to nobody */
static void
gp_mark(uint64_t buf, uint32_t base, uint32_t n, uint64_t cb) {
  os_unfair_lock_lock(&gp_lock);
  struct gp_buf *e = gp_find_locked(buf, 0);
  if (e)
    for (uint32_t i = 0; i < n; i++)
      if ((uint64_t)base + i < e->count)
        e->owner[base + i] = cb;
  os_unfair_lock_unlock(&gp_lock);
}

/* RESOLVE of cb over span samples from base, of which the unix resolve
 * wrote the first `written`: a written sample that cb's own sampled pass
 * did not set up reads MTLCounterErrorValue; the span's samples cb owns
 * are cleared (one resolve per command buffer use). Marks another command
 * buffer owns stay (P2, review v2): a repeated or late resolve of cb never
 * wipes them. An untracked buffer reads nothing. */
static void
gp_consume(uint64_t buf, uint64_t cb, uint32_t base, uint64_t *samples, uint64_t span, uint64_t written) {
  uint64_t masked = 0;
  os_unfair_lock_lock(&gp_lock);
  struct gp_buf *e = gp_find_locked(buf, 0);
  for (uint64_t i = 0; i < span; i++) {
    uint64_t at = (uint64_t)base + i;
    int own = e && cb && at < e->count && e->owner[at] == cb;
    if (own)
      e->owner[at] = 0;
    if (i < written && !own && samples[i] != GP_ERROR_VALUE) {
      samples[i] = GP_ERROR_VALUE;
      masked++;
    }
  }
  os_unfair_lock_unlock(&gp_lock);
  if (masked)
    atomic_fetch_add_explicit(&ctl->gp_masked, masked, memory_order_relaxed);
}

/* --ipc: a pass on a test command buffer. Blit passes are refused sampling
 * (encoded plain); a compute pass with info 0xDEAD is refused both encoders
 * (as Metal refusing the sampled and the plain descriptor); compute and
 * render passes sample into a test buffer. */
#define SBT_REFUSE_INFO 0xDEADull
static void
selftest_gp_encode(struct vm_gpu_profile_params *p, struct vm_encode_pass_params *pass) {
  if (p->kind == VM_ENCODE_OP_COMPUTE && pass->info == SBT_REFUSE_INFO) {
    pass->encoder = 0;
    p->ret = 0;
    return;
  }
  int sampled = p->kind != VM_ENCODE_OP_BLIT && [(id)p->object isKindOfClass:[SBTestSampleBuffer class]];
  if (sampled)
    [(SBTestSampleBuffer *)(uintptr_t)p->object writeFrom:p->base count:p->kind == VM_ENCODE_OP_RENDER ? 4 : 2];
  pass->encoder = pass->cmdbuf; /* stands for the ended encoder */
  p->ret = (uint64_t)sampled;
}

static NTSTATUS_T
gp_call(struct sb_msg *m) {
  struct vm_gpu_profile_params *p = sb_msg_params(m);
  if (m->params_len < sizeof *p)
    return ST_INVALID_PARAMETER;
  sb_unix_fn unix_gp = (sb_unix_fn)__wine_unix_call_funcs[171];
  switch (p->op) {
  case VM_GPU_PROFILE_NEW_BUFFER: {
    if (p->count > GP_SAMPLES_MAX) {
      p->ret = 0;
      return ST_SUCCESS;
    }
    NTSTATUS_T st = unix_gp(p);
    if (p->ret && !gp_track(p->ret, p->count)) {
      [(id)p->ret release]; /* untracked samples could not be checked: no buffer */
      p->ret = 0;
      atomic_fetch_add(&ctl->gp_untracked, 1);
    }
    return st;
  }
  case VM_GPU_PROFILE_ENCODE: {
    /* an ordered sync call (P1-2): reply aux[0] says whether an encoder
     * (sampled or plain) was made, ret whether it samples */
    struct vm_encode_pass_params *pass = (struct vm_encode_pass_params *)(uintptr_t)p->pass;
    NTSTATUS_T st;
    if (selftest_enabled && pass && [(id)pass->cmdbuf isKindOfClass:[SBTestObject class]]) {
      selftest_gp_encode(p, pass);
      st = ST_SUCCESS;
    } else {
      st = unix_gp(p);
    }
    m->aux[0] = !st && pass && pass->encoder ? 1 : 0;
    if (p->object && pass &&
        (p->kind == VM_ENCODE_OP_COMPUTE || p->kind == VM_ENCODE_OP_RENDER || p->kind == VM_ENCODE_OP_BLIT)) {
      int sampled = !st && p->ret == 1 && pass->encoder;
      gp_mark(p->object, p->base, p->kind == VM_ENCODE_OP_RENDER ? 4 : 2, sampled ? pass->cmdbuf : 0);
      if (!sampled)
        atomic_fetch_add_explicit(&ctl->gp_unsampled, 1, memory_order_relaxed);
    }
    return st;
  }
  case VM_GPU_PROFILE_RESOLVE: {
    /* After completion only. A buffer the GPU finished whose status has not
     * flipped yet gets a bounded poll on this slot thread (the executor
     * never waits); one not on the GPU, still there after the poll, or in
     * Error (P2-4: what it sampled may never have run) reads nothing: ret
     * 0, both times 0, and its samples are consumed. */
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)(uintptr_t)p->pass;
    uint64_t *out = (uint64_t *)(uintptr_t)p->out;
    /* P2 (review v2): the two time words fit apart from any sample room:
     * a 16-byte out still has both cleared when nothing is read */
    int head = out && p->out_len >= 2 * sizeof(uint64_t);
    uint64_t room = head ? p->out_len / sizeof(uint64_t) - 2 : 0;
    uint64_t span = p->count < room ? p->count : room;
    if (cb) {
      MTLCommandBufferStatus s = [cb status];
      uint64_t t0 = sb_now_ns();
      while ((s == MTLCommandBufferStatusCommitted || s == MTLCommandBufferStatusScheduled) &&
             sb_now_ns() - t0 < GP_STATUS_POLL_NS) {
        usleep(200);
        s = [cb status];
      }
      if (s != MTLCommandBufferStatusCompleted) {
        if (head)
          out[0] = out[1] = 0;
        if (s == MTLCommandBufferStatusError && room)
          gp_consume(p->object, p->pass, p->base, out + 2, span, 0);
        p->ret = 0;
        atomic_fetch_add(&ctl->gp_unresolved, 1);
        return ST_SUCCESS;
      }
    }
    NTSTATUS_T st = unix_gp(p);
    uint64_t written = st ? 0 : (p->ret < span ? p->ret : span);
    if (p->object && room)
      gp_consume(p->object, p->pass, p->base, out + 2, span, written);
    return st;
  }
  case VM_GPU_PROFILE_ENCODE_ACCEL:
    /* pass is a PE-side pointer the proxy never marshals (it answers the op
     * itself, unrun): never one to follow here. */
    p->ret = 0;
    return ST_SUCCESS;
  default: /* CAPS, CALIBRATE: as in process */
    return unix_gp(p);
  }
}

/* --ipc RT on test objects (no GPU): counters the test reads back through
 * op_selftest 6 prove the deep copies and the handle translation */
static _Atomic uint64_t sbt_rt_ops, sbt_rt_tris, sbt_rt_objs;

static void
selftest_rt_geometries(const struct vm_rt_geometry *g, uint32_t n) {
  for (uint32_t k = 0; g && k < n; k++) {
    atomic_fetch_add(&sbt_rt_tris, g[k].triangle_count);
    if ([(id)g[k].vertex_buffer isKindOfClass:[SBTestObject class]])
      atomic_fetch_add(&sbt_rt_objs, 1);
  }
}

/* as _VM_RtPrepare on a test heap: every item of a known kind is made (a +1
 * test object), the first of another kind stops the batch */
static NTSTATUS_T
selftest_rt_prepare(struct vm_rt_prepare_params *p) {
  struct vm_rt_prepare_item *items = (struct vm_rt_prepare_item *)(uintptr_t)p->items;
  uint32_t made = 0;
  for (uint32_t i = 0; i < p->count; i++) {
    struct vm_rt_prepare_item *it = &items[i];
    it->out_as = 0;
    it->out_resource_id = 0;
    if (it->kind < VM_RT_BLAS_TRIANGLES || it->kind > VM_RT_TLAS_INDIRECT)
      break;
    if (it->kind != VM_RT_TLAS_INDIRECT)
      selftest_rt_geometries((const struct vm_rt_geometry *)(uintptr_t)it->geometries, it->count);
    it->out_as = (uint64_t)[[SBTestObject alloc] init];
    it->out_resource_id = 0xA5000 + i;
    it->out_size = it->out_build_scratch = it->out_refit_scratch = it->out_heap_size = 4096;
    made++;
  }
  p->made = made;
  return ST_SUCCESS;
}

/* rt_unix.m: sel 167 with a mode (as_async.h) */
struct vm_as_result vm_rt_encode_as(struct vm_rt_encode_params *p, uint32_t mode);

static void
selftest_rt_encode(struct vm_rt_encode_params *p) {
  const struct vm_rt_op *ops = (const struct vm_rt_op *)(uintptr_t)p->ops;
  uint32_t done = 0;
  for (; done < p->count; done++) {
    const struct vm_rt_op *op = &ops[done];
    /* P1-1 fake: Metal makes no encoder for an in-place compacting copy,
     * an op the proxy's static checks pass: the daemon's done is shorter */
    if (op->type == VM_RT_OP_COPY_COMPACT && op->src == op->dst)
      break;
    if (op->type == VM_RT_OP_BUILD_BLAS || op->type == VM_RT_OP_REFIT_BLAS)
      selftest_rt_geometries((const struct vm_rt_geometry *)(uintptr_t)op->desc, op->count);
    if ([(id)op->dst isKindOfClass:[SBTestObject class]])
      atomic_fetch_add(&sbt_rt_objs, 1);
    atomic_fetch_add(&sbt_rt_ops, 1);
  }
  const uint64_t *uses = (const uint64_t *)(uintptr_t)p->uses;
  for (uint32_t i = 0; uses && i < p->use_count; i++)
    if ([(id)uses[i] isKindOfClass:[SBTestObject class]])
      atomic_fetch_add(&sbt_rt_objs, 1);
  p->done = done;
}

/* ------------------------------------------------------------- calls */

static _Atomic uint64_t err_logged;

static void
note_error(struct sb_msg *m, NTSTATUS_T st, int from_ring) {
  if (from_ring)
    atomic_fetch_add(&ctl->exec_errors, 1);
  if (atomic_fetch_add(&err_logged, 1) < 64)
    LOG("op 0x%x status 0x%x (%s)", m->op, (unsigned)st, from_ring ? "ring" : "sync");
}

static NTSTATUS_T
op_newbuf_region(struct sb_msg *m) {
  id<MTLDevice> device = (id<MTLDevice>)xlate(m->aux[0]);
  uint64_t rid = m->aux[1], off = m->aux[2], len = m->aux[3];
  if (rid >= SB_REGIONS || !regions[rid].va || off + len > regions[rid].len)
    return ST_INVALID_PARAMETER;
  if (!device) {
    if (regions[rid].transient) {
      os_unfair_lock_lock(&region_lock);
      mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)regions[rid].va, regions[rid].len);
      regions[rid].va = NULL;
      os_unfair_lock_unlock(&region_lock);
      atomic_fetch_or(&ctl->region_free[rid / 64], 1ull << (rid % 64));
      atomic_fetch_add(&ctl->regions_freed, 1);
    }
    return ST_INVALID_PARAMETER;
  }
  struct {
    struct WMTBufferInfo info;
    uint64_t ret;
  } *p = sb_msg_params(m);
  struct dregion r = regions[rid];
  void (^give_back)(void) = ^{
    /* P1-5: the only place a region becomes reusable */
    if (r.transient) {
      os_unfair_lock_lock(&region_lock);
      mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)r.va, r.len);
      regions[rid].va = NULL;
      os_unfair_lock_unlock(&region_lock);
    }
    atomic_fetch_or(&ctl->region_free[rid / 64], 1ull << (rid % 64));
    atomic_fetch_add(&ctl->regions_freed, 1);
  };
  id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:r.va + off
                                                length:len
                                               options:(MTLResourceOptions)p->info.options
                                           deallocator:^(void *ptr, NSUInteger l) {
                                             (void)ptr;
                                             (void)l;
                                             give_back();
                                           }];
  /* no buffer, no deallocator: a wrap's pages go back now (a pool region
   * the proxy marks reusable itself) */
  if (!buf && r.transient)
    give_back();
  p->ret = (uint64_t)buf;
  p->info.gpu_address = buf ? buf.gpuAddress : 0;
  return ST_SUCCESS;
}

static NTSTATUS_T
op_present(struct sb_msg *m) {
  id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)xlate(m->aux[0]);
  uint64_t sc = m->aux[1], img = m->aux[2];
  if (!cb || sc >= SB_SWAPCHAINS || img >= SB_SWAP_IMAGES)
    return ST_INVALID_PARAMETER;
  struct sb_present *pr = &ctl->present[sc];
  [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
    (void)b;
    /* R8: a counter and a signal, never a wait */
    atomic_store_explicit(&pr->done_image, (uint32_t)img, memory_order_relaxed);
    atomic_fetch_add_explicit(&pr->img_done[img], 1, memory_order_release);
    atomic_fetch_add_explicit(&pr->done_ctr, 1, memory_order_release);
    semaphore_signal(present_sem);
  }];
  return ST_SUCCESS;
}

/* --ipc self-test hooks (no GPU): VICTORY_METAL_SPLIT_SELFTEST=1 only.
 *  1: params u64 <- an autoreleased tagged NSString ("vm-tag"), OUT_AUTORELEASED;
 *  2: params u64[2] <- the u64 at region aux1 + offset aux2 and that page's
 *     protection (no read when the page has no access). */
static NTSTATUS_T
op_selftest(struct sb_msg *m) {
  uint64_t *p = sb_msg_params(m);
  if (!selftest_enabled || m->params_len < 8)
    return ST_NOT_IMPLEMENTED;
  switch (m->aux[0]) {
  case 1:
    p[0] = (uint64_t)[NSString stringWithUTF8String:"vm-tag"];
    return ST_SUCCESS;
  case 2: {
    uint64_t rid = m->aux[1], off = m->aux[2];
    if (m->params_len < 16 || rid >= SB_REGIONS)
      return ST_INVALID_PARAMETER;
    os_unfair_lock_lock(&region_lock);
    struct dregion r = regions[rid];
    NTSTATUS_T st = ST_INVALID_PARAMETER;
    if (r.va && off + 8 <= r.len) {
      mach_vm_address_t a = (mach_vm_address_t)(r.va + off);
      mach_vm_size_t sz = 0;
      vm_region_basic_info_data_64_t info;
      mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64;
      mach_port_t obj = MACH_PORT_NULL;
      p[1] = 0;
      if (!mach_vm_region(mach_task_self(), &a, &sz, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &cnt, &obj) &&
          a <= (mach_vm_address_t)(r.va + off))
        p[1] = (uint64_t)info.protection;
      p[0] = (p[1] & VM_PROT_READ) ? *(volatile uint64_t *)(r.va + off) : 0;
      st = ST_SUCCESS;
    }
    os_unfair_lock_unlock(&region_lock);
    return st;
  }
  case 4: { /* the u64 at daemon address aux1 inside a pool range */
    uint64_t a = m->aux[1];
    if ((a & 7) || !pool_range_has(a & ~(uint64_t)(SB_PAGE - 1), SB_PAGE))
      return ST_INVALID_PARAMETER;
    p[0] = *(volatile uint64_t *)(uintptr_t)a;
    return ST_SUCCESS;
  }
  case 5: /* a new test object (+1, an OUT_PLUS1 handle): a creation */
    p[0] = (uint64_t)[[SBTestObject alloc] init];
    return ST_SUCCESS;
  case 6: /* Slice 5: RT ops and geometry triangles seen, test objects found behind handles, live test objects,
           * GPU-profile table entries */
    if (m->params_len < 40)
      return ST_INVALID_PARAMETER;
    p[0] = atomic_load(&sbt_rt_ops);
    p[1] = atomic_load(&sbt_rt_tris);
    p[2] = atomic_load(&sbt_rt_objs);
    p[3] = atomic_load(&sbt_live);
    p[4] = atomic_load(&gp_live);
    return ST_SUCCESS;
  case 7: /* Slice 5: a command buffer that stays Scheduled, or (aux1 1) one in Error (+1, an OUT_PLUS1 handle) */
    p[0] = m->aux[1] == 1 ? (uint64_t)[[SBTestErrorCB alloc] init] : (uint64_t)[[SBTestPendingCB alloc] init];
    return ST_SUCCESS;
  case 8: /* Slice 5 (P2-3): sleep aux1 ms where this runs (the ring: a wedged executor) */
    usleep((useconds_t)(m->aux[1] > 10000 ? 10000 : m->aux[1]) * 1000);
    return ST_SUCCESS;
  default:
    return ST_INVALID_PARAMETER;
  }
}

/* Executor blocking on a full queue would stall every thread's records
 * behind it, including the commits that would free a slot. Rust asks for 64
 * (backend/metal.rs) and 4 (order recovery); the daemon gives each queue
 * room for this many command buffers in flight. */
#define SB_QUEUE_MIN_CBS 1024u

static uint32_t pcb_num_workers;
static void pcb_cb_release_entry(uint64_t cb_ptr);

static NTSTATUS_T
exec_release_op(uint64_t h, uint64_t count) {
  if (SB_IS_TAGGED(h)) {
    if (ctab_get(h, 1)) /* a tagged pointer: nothing to release */
      atomic_fetch_sub(&ctl->tagged_live, 1);
  } else if (SB_IS_CLIENT(h)) {
    uint64_t raw = ctab_get(h, 1);
    if (raw && pcb_num_workers > 0)
      pcb_cb_release_entry(raw);
    [(id)raw release];
  } else if (h & SB_LOCAL_BIT) {
    return ST_INVALID_HANDLE; /* a proxy token: never a daemon object */
  } else {
    /* the proxy's final release of h (R1): a sample buffer leaves the
     * GPU-profile table before its address can be reused (P2-5) */
    gp_forget(h);
    for (uint64_t i = 0; i < count; i++)
      [(id)h release];
  }
  return ST_SUCCESS;
}

/* #5981: a sel 167 pass with a ticket that never runs (its record refused
 * below) is answered at once with nothing encoded, so the PE side's query
 * does not wait out SB_BOUNDED_FENCE_NS for a word no one writes. Only the
 * header's own bounds are trusted: relocation may have failed. */
static void
as_refused(const struct sb_msg *m, uint32_t avail) {
  struct vm_rt_encode_params ep;
  if (m->op != 167 || m->bytes > avail || m->bytes < sizeof *m || m->params_len < sizeof ep ||
      (uint64_t)m->params + m->params_len > m->bytes)
    return;
  memcpy(&ep, (const uint8_t *)m + m->params, sizeof ep);
  uint32_t mode = vm_as_mode_of(ep.pad);
  if (mode == VM_AS_SHADOW || mode == VM_AS_ASYNC)
    vm_as_publish(ctl->as_status, vm_as_ticket_of(ep.pad), 0, 1, 0, 0);
}

static NTSTATUS_T
prepare_msg(struct sb_msg *m, uint32_t avail, int from_ring) {
  NTSTATUS_T st;
  if (sb_msg_relocate(m, avail)) {
    st = ST_INVALID_PARAMETER;
    note_error(m, st, from_ring);
    as_refused(m, avail);
    m->status = st;
    return st;
  }
  struct sb_hfix *hf = sb_msg_hfix(m);
  uint8_t *b = (uint8_t *)m;
  for (uint32_t i = 0; i < m->nhfix; i++) {
    if (hf[i].kind != SB_H_IN)
      continue;
    uint64_t v;
    memcpy(&v, b + hf[i].field_off, 8);
    if (SB_IN_TABLE(v)) {
      uint64_t t = ctab_get(v, 0);
      if (!t) {
        st = ST_INVALID_HANDLE;
        note_error(m, st, from_ring);
        as_refused(m, avail);
        m->status = st; /* a sync caller reads it from the reply */
        return st;
      }
      memcpy(b + hf[i].field_off, &t, 8);
    }
  }
  return ST_SUCCESS;
}

static NTSTATUS_T
exec_prepared_msg(struct sb_msg *m, int from_ring) {
  NTSTATUS_T st;
  @autoreleasepool {
    struct sb_hfix *hf = sb_msg_hfix(m);
    uint8_t *b = (uint8_t *)m;
    /* sel 6 publishes its reading with labels taken before it (Slice 4) */
    uint64_t gen0 = atomic_load_explicit(&ctl->create_done, memory_order_acquire);
    uint64_t exec0 = atomic_load_explicit(&ctl->executed, memory_order_acquire);
    int created = m->op == SB_OP_NEWBUF_REGION || m->op == SB_OP_NEW_FENCES;
    switch (m->op) {
    case SB_OP_RELEASE:
      st = exec_release_op(m->aux[0], m->aux[1]);
      break;
    case SB_OP_RETAIN:
      if (SB_IS_LOCAL(m->aux[0])) {
        st = ST_INVALID_HANDLE;
        break;
      }
      [(id)xlate(m->aux[0]) retain];
      st = ST_SUCCESS;
      break;
    case SB_OP_NEW_FENCES: {
      id<MTLDevice> d = (id<MTLDevice>)m->aux[0];
      uint64_t *out = sb_msg_params(m);
      uint64_t n = m->params_len / 8;
      for (uint64_t i = 0; i < n; i++)
        out[i] = (uint64_t)[d newFence]; /* +1 each: one crossing per fence */
      st = ST_SUCCESS;
      break;
    }
    case SB_OP_NEWBUF_REGION:
      st = op_newbuf_region(m);
      break;
    case SB_OP_SET_LABEL: {
      id<MTLCommandEncoder> o = (id<MTLCommandEncoder>)xlate(m->aux[0]);
      NSString *s = [[NSString alloc] initWithBytes:sb_msg_params(m) length:m->params_len encoding:NSUTF8StringEncoding];
      [o setLabel:s];
      [s release];
      st = o ? ST_SUCCESS : ST_INVALID_HANDLE;
      break;
    }
    case SB_OP_PRESENT:
      st = op_present(m);
      break;
    case SB_OP_PING:
      st = ST_SUCCESS;
      break;
    case SB_OP_SELFTEST:
      st = op_selftest(m);
      break;
    case 169: {
      struct vm_pool_heap_params *pp = sb_msg_params(m);
      if (m->params_len < sizeof *pp) {
        st = ST_INVALID_PARAMETER;
        break;
      }
      if (selftest_enabled && [(id)pp->device isKindOfClass:[SBTestObject class]])
        st = selftest_pool_heap(pp);
      else
        st = ((sb_unix_fn)__wine_unix_call_funcs[169])(pp);
      /* the only memory SB_CTL_POOL_EXPORT gives the proxy */
      if (!st && pp->status == VM_POOL_HEAP_OK && pp->contents)
        pool_range_add(pp->contents, (pp->length + SB_PAGE - 1) & ~(uint64_t)(SB_PAGE - 1));
      break;
    }
    case 166: {
      struct vm_rt_prepare_params *rp = sb_msg_params(m);
      if (m->params_len < sizeof *rp) {
        st = ST_INVALID_PARAMETER;
        break;
      }
      if (selftest_enabled && [(id)rp->heap isKindOfClass:[SBTestObject class]])
        st = selftest_rt_prepare(rp);
      else
        st = ((sb_unix_fn)__wine_unix_call_funcs[166])(rp);
      break;
    }
    case 167: {
      struct vm_rt_encode_params *ep = sb_msg_params(m);
      if (m->params_len < sizeof *ep) {
        st = ST_INVALID_PARAMETER;
        break;
      }
      /* #5981: a ticket (shadow: the sync call; async: a ring record) gets
       * its answer in the status word whatever happens; no ticket: the base */
      uint32_t as_mode = vm_as_mode_of(ep->pad);
      if (as_mode == VM_AS_SHADOW || as_mode == VM_AS_ASYNC) {
        struct vm_as_result r = {0, 1, 0, 0};
        if (selftest_enabled && [(id)ep->cmdbuf isKindOfClass:[SBTestObject class]]) {
          selftest_rt_encode(ep);
          r.done = ep->done;
          r.failed = ep->done < ep->count;
          st = ST_SUCCESS;
        } else {
          r = vm_rt_encode_as(ep, as_mode);
          st = ST_SUCCESS;
        }
        if (ep->done < ep->count)
          atomic_fetch_add_explicit(&ctl->rt_short, ep->count - ep->done, memory_order_relaxed);
        vm_as_publish(ctl->as_status, vm_as_ticket_of(ep->pad), ep->done, r.failed, r.standins - r.missed, r.missed);
        break;
      }
      if (selftest_enabled && [(id)ep->cmdbuf isKindOfClass:[SBTestObject class]]) {
        selftest_rt_encode(ep);
        st = ST_SUCCESS;
      } else {
        st = ((sb_unix_fn)__wine_unix_call_funcs[167])(ep);
      }
      /* a sync reply (P1-1): the proxy returns this done, the prefix
       * really encoded; ops it sent that Metal did not encode are counted */
      if (!st && ep->done < ep->count)
        atomic_fetch_add_explicit(&ctl->rt_short, ep->count - ep->done, memory_order_relaxed);
      break;
    }
    case 171:
      st = gp_call(m);
      break;
    case VM_UNIX_NEW_MESH_PSO_TG_CAP:
      /* only the 56-byte params (SB_HELLO_SEL_179): bf57bfe3's proxy, which
       * judged this daemon by its a2 alone, sends 48 (no flags) that the handler
       * would read and write past; its PE thunk takes the status as "make it
       * through 35" */
      if (m->params_len != sizeof(struct unixcall_vm_newmeshpso_tgcap))
        st = ST_INVALID_PARAMETER;
      else if (__wine_unix_call_funcs[m->op])
        st = ((sb_unix_fn)__wine_unix_call_funcs[m->op])(sb_msg_params(m));
      else
        st = ST_NOT_IMPLEMENTED;
      break;
    case 9: {
      struct unixcall_generic_obj_uint64_obj_ret *q = sb_msg_params(m);
      if (m->params_len >= sizeof *q && q->arg < SB_QUEUE_MIN_CBS)
        q->arg = SB_QUEUE_MIN_CBS;
      st = ((sb_unix_fn)__wine_unix_call_funcs[9])(q);
      break;
    }
    default:
      if (m->op < SB_UNIX_COUNT && __wine_unix_call_funcs[m->op])
        st = ((sb_unix_fn)__wine_unix_call_funcs[m->op])(sb_msg_params(m));
      else
        st = ST_NOT_IMPLEMENTED;
      break;
    }
    /* r-opus P1-4: one daemon +1 per crossing, taken before this pool drains */
    for (uint32_t i = 0; i < m->nhfix; i++) {
      uint64_t v;
      memcpy(&v, b + hf[i].field_off, 8);
      if (hf[i].kind == SB_H_OUT_PLUS1 || hf[i].kind == SB_H_BIND_CLIENT_PLUS1)
        created = 1;
      switch (hf[i].kind) {
      case SB_H_OUT_PLUS1:
      case SB_H_OUT_AUTORELEASED:
      case SB_H_OUT_BORROWED:
        if (v & SB_CLIENT_BIT) {
          /* tagged pointer: immortal, no retain; cross as a table handle */
          uint64_t t = tagged_bind(v);
          memcpy(b + hf[i].field_off, &t, 8);
        } else if (v && hf[i].kind != SB_H_OUT_PLUS1) {
          [(id)v retain];
        }
        break;
      case SB_H_BIND_CLIENT:
      case SB_H_BIND_CLIENT_PLUS1:
        if (v) {
          if (hf[i].kind == SB_H_BIND_CLIENT)
            [(id)v retain];
          ctab_put(m->aux[0], v);
        } else {
          st = st ? st : ST_UNSUCCESSFUL;
        }
        break;
      default:
        break;
      }
    }
    if (!from_ring) {
      if (m->op == 6 && !st && m->params_len >= sizeof(struct unixcall_generic_obj_uint64_ret)) {
        struct unixcall_generic_obj_uint64_ret *q = sb_msg_params(m);
        alloc_publish(q->handle, q->ret, exec0, gen0);
        atomic_store_explicit(&alloc_have, 1, memory_order_relaxed);
      }
      if (m->op == 13 && !st && m->params_len >= sizeof(uint64_t)) {
        /* Slice 4: the status the proxy's next sel 14 would fetch, terminal
         * once waitUntilCompleted returned */
        struct unixcall_generic_obj_uint64_ret q = {*(uint64_t *)sb_msg_params(m), 0};
        ((sb_unix_fn)__wine_unix_call_funcs[14])(&q);
        m->aux[1] = q.ret;
        m->aux[2] = 1;
      }
      if (created) {
        /* before the reply: a reading the proxy takes after it must see it */
        atomic_fetch_add_explicit(&ctl->create_done, 1, memory_order_acq_rel);
        alloc_dirty_signal();
      }
    }
  }
  if (st)
    note_error(m, st, from_ring);
  m->status = st;
  return st;
}

static NTSTATUS_T
run_msg(struct sb_msg *m, uint32_t avail, int from_ring) {
  NTSTATUS_T st = prepare_msg(m, avail, from_ring);
  if (st)
    return st;
  return exec_prepared_msg(m, from_ring);
}

/* --------------------- parallel CB encoding (VICTORY_METAL_DAEMON_PARALLEL_CB) */

/* W12-286 (B4/B5): 2..4 persistent QOS_CLASS_USER_INTERACTIVE P-core worker
 * threads encoding distinct MTLCommandBuffers concurrently while enforcing:
 *   1. Strict sel 12 commit_seq order via non-blocking parking (NO [cb enqueue]
 *      at sel 11, so overlapping/side CBs and uncommitted CBs never wedge the
 *      Metal command queue or invert execution order vs serial).
 *   2. Per-CB FIFO job queue: at most 1 worker executes ops for a given CB at
 *      a time, preserving addCompletedHandler: before [cb commit].
 *   3. In-order retirement watermark for ctl->executed: never advances past an
 *      unfinished ring slot (zero ring overwrite, preserves all R3 fences).
 *   4. Deferred SB_OP_RELEASE executed only when the retirement watermark
 *      reaches it (zero UAF while earlier CB workers encode).
 *   5. Union-of-active-worker wall-span telemetry (encode_native_span_ns). */
#define PCB_MAX_WORKERS 4u
#define PCB_RET_CAP 4096u
#define PCB_RET_MASK (PCB_RET_CAP - 1u)
#define PCB_CB_CAP 2048u
#define PCB_CB_MASK (PCB_CB_CAP - 1u)
#define PCB_NO_SLOT UINT32_MAX
#define PCB_CB_EMPTY 0ull
#define PCB_CB_TOMB 1ull

enum pcb_slot_kind {
  PCB_SLOT_DONE = 0,
  PCB_SLOT_JOB = 1,
  PCB_SLOT_RELEASE = 2,
};

struct pcb_ret_slot {
  uint64_t end_pos;
  struct sb_msg *msg;
  uint64_t rel_handle;
  uint64_t rel_count;
  uint64_t cb_ptr;
  uint64_t retire_cb;
  uint64_t commit_seq;
  uint32_t next_job;
  uint8_t kind;
  uint8_t is_commit;
  _Atomic uint8_t done;
};

struct pcb_cb {
  uint64_t cb_ptr;
  uint32_t head_slot;
  uint32_t tail_slot;
  uint32_t ready_next;
  uint8_t running;
  uint8_t on_ready;
  uint8_t commit_parked;
  uint8_t ran_parallel;
};

static struct pcb_ret_slot *pcb_ret_ring;
static _Atomic uint64_t pcb_ret_head;
static _Atomic uint64_t pcb_ret_tail;
static pthread_mutex_t pcb_ret_advance_mu = PTHREAD_MUTEX_INITIALIZER;
static semaphore_t pcb_drain_sem;
static _Atomic uint32_t pcb_drain_waiting;

static os_unfair_lock pcb_lock = OS_UNFAIR_LOCK_INIT;
static struct pcb_cb *pcb_cbs;
static struct pcb_cb *pcb_cbs_scratch;
static uint64_t *pcb_rehash_ready_ptrs;
static uint32_t *pcb_parked_slots;
static uint64_t pcb_commit_issued;
static uint64_t pcb_commit_next;
static uint8_t pcb_committing;
static uint32_t pcb_live_cbs;
static uint32_t pcb_tomb_cbs;
static uint32_t pcb_max_inflight_cbs;
static uint32_t pcb_ready_head = PCB_NO_SLOT;
static uint32_t pcb_ready_tail = PCB_NO_SLOT;
static _Atomic uint32_t pcb_ready_count;
static _Atomic uint32_t pcb_workers_sleeping;
static semaphore_t pcb_work_sem;
static pthread_t pcb_worker_threads[PCB_MAX_WORKERS];

/* Telemetry (Invariant 5): union-of-active-worker intervals + counters */
static os_unfair_lock pcb_span_lock = OS_UNFAIR_LOCK_INIT;
static uint32_t pcb_active_workers;
static uint64_t pcb_span_start_ns;
static uint64_t pcb_encode_native_span_ns;
static uint64_t pcb_encode_native_sum_ns;
static _Atomic uint64_t pcb_cbs_total;
static _Atomic uint64_t pcb_cbs_parallel;
static _Atomic uint64_t pcb_commits_parked;
static _Atomic uint64_t pcb_jobs_done;
static _Atomic uint64_t pcb_releases_deferred;
static uint64_t pcb_last_log_ns;
static uint64_t pcb_last_log_cbs;

static uint32_t
parse_parallel_cb_workers(void) {
  const char *v = getenv("VICTORY_METAL_DAEMON_PARALLEL_CB");
  if (!v)
    return 0;
  while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n')
    v++;
  size_t len = strlen(v);
  while (len > 0 && (v[len - 1] == ' ' || v[len - 1] == '\t' || v[len - 1] == '\r' || v[len - 1] == '\n'))
    len--;
  if (len == 0)
    return 0;
  if ((len == 1 && v[0] == '0') || (len == 3 && strncasecmp(v, "off", 3) == 0) ||
      (len == 5 && strncasecmp(v, "false", 5) == 0))
    return 0;
  if ((len == 1 && v[0] == '1') || (len == 2 && strncasecmp(v, "on", 2) == 0) ||
      (len == 4 && strncasecmp(v, "true", 4) == 0))
    return 2;
  char *end = NULL;
  unsigned long n = strtoul(v, &end, 10);
  if (end != v + len || n == 0)
    return 0;
  if (n == 1)
    return 2;
  return n > PCB_MAX_WORKERS ? PCB_MAX_WORKERS : (uint32_t)n;
}

static int
pcb_worker_span_enter(uint64_t now_ns) {
  int is_parallel;
  os_unfair_lock_lock(&pcb_span_lock);
  if (pcb_active_workers == 0)
    pcb_span_start_ns = now_ns;
  pcb_active_workers++;
  is_parallel = pcb_active_workers >= 2;
  os_unfair_lock_unlock(&pcb_span_lock);
  return is_parallel;
}

static uint64_t
pcb_worker_span_leave(uint64_t start_ns, uint64_t end_ns) {
  uint64_t dur = end_ns > start_ns ? end_ns - start_ns : 0;
  uint64_t span_delta = 0;
  os_unfair_lock_lock(&pcb_span_lock);
  pcb_encode_native_sum_ns += dur;
  if (pcb_active_workers > 0) {
    pcb_active_workers--;
    if (pcb_active_workers == 0 && end_ns > pcb_span_start_ns) {
      span_delta = end_ns - pcb_span_start_ns;
      pcb_encode_native_span_ns += span_delta;
    }
  }
  os_unfair_lock_unlock(&pcb_span_lock);
  return span_delta;
}

static void
pcb_maybe_log_stats(int force) {
  if (!pcb_num_workers)
    return;
  uint64_t now = sb_now_ns();
  uint64_t cbs = atomic_load_explicit(&pcb_cbs_total, memory_order_relaxed);
  if (!force) {
    if (cbs - pcb_last_log_cbs < 500 && (pcb_last_log_ns && now - pcb_last_log_ns < 2000000000ull))
      return;
  }
  pcb_last_log_ns = now;
  pcb_last_log_cbs = cbs;
  os_unfair_lock_lock(&pcb_span_lock);
  uint64_t span_ns = pcb_encode_native_span_ns;
  uint64_t sum_ns = pcb_encode_native_sum_ns;
  os_unfair_lock_unlock(&pcb_span_lock);
  os_unfair_lock_lock(&pcb_lock);
  uint32_t max_inflight = pcb_max_inflight_cbs;
  os_unfair_lock_unlock(&pcb_lock);
  LOG("[vm-daemon-parallel-cb] workers=%u cbs=%llu cbs_parallel=%llu commits_parked=%llu jobs=%llu "
      "releases_deferred=%llu max_inflight_cbs=%u span_ms=%.3f sum_ms=%.3f",
      pcb_num_workers, (unsigned long long)cbs,
      (unsigned long long)atomic_load_explicit(&pcb_cbs_parallel, memory_order_relaxed),
      (unsigned long long)atomic_load_explicit(&pcb_commits_parked, memory_order_relaxed),
      (unsigned long long)atomic_load_explicit(&pcb_jobs_done, memory_order_relaxed),
      (unsigned long long)atomic_load_explicit(&pcb_releases_deferred, memory_order_relaxed), max_inflight,
      (double)span_ns / 1e6, (double)sum_ns / 1e6);
}

static uint32_t pcb_cb_find_locked(uint64_t cb_ptr, int create);

static void
pcb_cb_rehash_locked(void) {
  if (!pcb_cbs_scratch || !pcb_rehash_ready_ptrs || pcb_tomb_cbs == 0)
    return;
  uint32_t n_ready = 0;
  for (uint32_t cur = pcb_ready_head; cur != PCB_NO_SLOT && n_ready < PCB_CB_CAP; cur = pcb_cbs[cur].ready_next)
    pcb_rehash_ready_ptrs[n_ready++] = pcb_cbs[cur].cb_ptr;

  memset(pcb_cbs_scratch, 0, PCB_CB_CAP * sizeof *pcb_cbs_scratch);
  uint32_t live = 0;
  for (uint32_t i = 0; i < PCB_CB_CAP; i++) {
    uint64_t k = pcb_cbs[i].cb_ptr;
    if (k <= PCB_CB_TOMB)
      continue;
    uint32_t h = (uint32_t)(ctab_hash(k) & PCB_CB_MASK);
    for (uint32_t j = 0; j < PCB_CB_CAP; j++) {
      uint32_t dst = (h + j) & PCB_CB_MASK;
      if (pcb_cbs_scratch[dst].cb_ptr == PCB_CB_EMPTY) {
        pcb_cbs_scratch[dst] = pcb_cbs[i];
        pcb_cbs_scratch[dst].ready_next = PCB_NO_SLOT;
        pcb_cbs_scratch[dst].on_ready = 0;
        live++;
        break;
      }
    }
  }
  struct pcb_cb *tmp = pcb_cbs;
  pcb_cbs = pcb_cbs_scratch;
  pcb_cbs_scratch = tmp;
  pcb_live_cbs = live;
  pcb_tomb_cbs = 0;
  pcb_ready_head = PCB_NO_SLOT;
  pcb_ready_tail = PCB_NO_SLOT;
  for (uint32_t i = 0; i < n_ready; i++) {
    uint32_t idx = pcb_cb_find_locked(pcb_rehash_ready_ptrs[i], 0);
    if (idx != PCB_NO_SLOT) {
      pcb_cbs[idx].ready_next = PCB_NO_SLOT;
      pcb_cbs[idx].on_ready = 1;
      if (pcb_ready_tail != PCB_NO_SLOT) {
        pcb_cbs[pcb_ready_tail].ready_next = idx;
        pcb_ready_tail = idx;
      } else {
        pcb_ready_head = idx;
        pcb_ready_tail = idx;
      }
    }
  }
}

static uint32_t
pcb_cb_find_locked(uint64_t cb_ptr, int create) {
  if (cb_ptr <= PCB_CB_TOMB)
    return PCB_NO_SLOT;
  if (create && pcb_tomb_cbs > 0 && pcb_live_cbs + pcb_tomb_cbs > PCB_CB_CAP / 2)
    pcb_cb_rehash_locked();
  uint32_t h = (uint32_t)(ctab_hash(cb_ptr) & PCB_CB_MASK);
  uint32_t tomb = PCB_NO_SLOT;
  for (uint32_t i = 0; i < PCB_CB_CAP; i++) {
    uint32_t idx = (h + i) & PCB_CB_MASK;
    uint64_t k = pcb_cbs[idx].cb_ptr;
    if (k == cb_ptr)
      return idx;
    if (k == PCB_CB_TOMB) {
      if (tomb == PCB_NO_SLOT)
        tomb = idx;
      continue;
    }
    if (k == PCB_CB_EMPTY) {
      if (!create)
        return PCB_NO_SLOT;
      uint32_t dst = tomb != PCB_NO_SLOT ? tomb : idx;
      if (tomb != PCB_NO_SLOT && pcb_tomb_cbs > 0)
        pcb_tomb_cbs--;
      pcb_cbs[dst] = (struct pcb_cb){
          .cb_ptr = cb_ptr,
          .head_slot = PCB_NO_SLOT,
          .tail_slot = PCB_NO_SLOT,
          .ready_next = PCB_NO_SLOT,
          .running = 0,
          .on_ready = 0,
          .commit_parked = 0,
          .ran_parallel = 0,
      };
      pcb_live_cbs++;
      if (pcb_live_cbs > pcb_max_inflight_cbs)
        pcb_max_inflight_cbs = pcb_live_cbs;
      return dst;
    }
  }
  if (create && tomb != PCB_NO_SLOT) {
    if (pcb_tomb_cbs > 0)
      pcb_tomb_cbs--;
    pcb_cbs[tomb] = (struct pcb_cb){
        .cb_ptr = cb_ptr,
        .head_slot = PCB_NO_SLOT,
        .tail_slot = PCB_NO_SLOT,
        .ready_next = PCB_NO_SLOT,
        .running = 0,
        .on_ready = 0,
        .commit_parked = 0,
        .ran_parallel = 0,
    };
    pcb_live_cbs++;
    if (pcb_live_cbs > pcb_max_inflight_cbs)
      pcb_max_inflight_cbs = pcb_live_cbs;
    return tomb;
  }
  return PCB_NO_SLOT;
}

static void
pcb_cb_register(uint64_t cb_ptr) {
  os_unfair_lock_lock(&pcb_lock);
  (void)pcb_cb_find_locked(cb_ptr, 1);
  os_unfair_lock_unlock(&pcb_lock);
  atomic_fetch_add_explicit(&pcb_cbs_total, 1, memory_order_relaxed);
}

static int
pcb_cb_has(uint64_t cb_ptr) {
  os_unfair_lock_lock(&pcb_lock);
  int found = pcb_cb_find_locked(cb_ptr, 0) != PCB_NO_SLOT;
  os_unfair_lock_unlock(&pcb_lock);
  return found;
}

static void
pcb_cb_release_entry(uint64_t cb_ptr) {
  if (cb_ptr <= PCB_CB_TOMB)
    return;
  os_unfair_lock_lock(&pcb_lock);
  if (pcb_cbs) {
    uint32_t idx = pcb_cb_find_locked(cb_ptr, 0);
    if (idx != PCB_NO_SLOT) {
      struct pcb_cb *cb = &pcb_cbs[idx];
      if (!cb->running && !cb->on_ready && !cb->commit_parked && cb->head_slot == PCB_NO_SLOT) {
        cb->cb_ptr = PCB_CB_TOMB;
        if (pcb_live_cbs > 0)
          pcb_live_cbs--;
        pcb_tomb_cbs++;
        if (pcb_live_cbs + pcb_tomb_cbs > PCB_CB_CAP / 2)
          pcb_cb_rehash_locked();
      }
    }
  }
  os_unfair_lock_unlock(&pcb_lock);
}

static void wake_fence_waiters(uint64_t executed);

/* Invariant 3 & Invariant 4: advance ctl->executed strictly in ring order over
 * the contiguous completed prefix, executing deferred SB_OP_RELEASE records
 * only once every earlier encode job has completed. */
static void
pcb_advance_watermark(void) {
  pthread_mutex_lock(&pcb_ret_advance_mu);
  uint64_t h = atomic_load_explicit(&pcb_ret_head, memory_order_relaxed);
  uint64_t t = atomic_load_explicit(&pcb_ret_tail, memory_order_acquire);
  uint64_t advanced_pos = 0;
  int any_released = 0;
  while (h < t) {
    struct pcb_ret_slot *s = &pcb_ret_ring[h & PCB_RET_MASK];
    if (s->kind == PCB_SLOT_JOB) {
      if (!atomic_load_explicit(&s->done, memory_order_acquire))
        break;
      if (s->retire_cb)
        pcb_cb_release_entry(s->retire_cb);
    } else if (s->kind == PCB_SLOT_RELEASE) {
      NTSTATUS_T rst;
      @autoreleasepool {
        rst = exec_release_op(s->rel_handle, s->rel_count);
      }
      if (rst) {
        struct sb_msg rel_msg = {.op = SB_OP_RELEASE};
        note_error(&rel_msg, rst, 1);
      }
      any_released = 1;
    }
    advanced_pos = s->end_pos;
    h++;
  }
  if (advanced_pos) {
    atomic_store_explicit(&ctl->executed, advanced_pos, memory_order_release);
    atomic_store_explicit(&pcb_ret_head, h, memory_order_release);
  }
  pthread_mutex_unlock(&pcb_ret_advance_mu);
  if (advanced_pos) {
    if (any_released)
      alloc_dirty_signal(); /* after ctl->executed: the reading's label covers it */
    sb_wake(&ctl->prod_waiting, space_sem);
    wake_fence_waiters(advanced_pos);
    sb_wake(&pcb_drain_waiting, pcb_drain_sem);
  }
}

static void
pcb_wait_ret_space(void) {
  uint64_t tail = atomic_load_explicit(&pcb_ret_tail, memory_order_relaxed);
  while (tail - atomic_load_explicit(&pcb_ret_head, memory_order_acquire) >= PCB_RET_CAP) {
    pcb_advance_watermark();
    if (tail - atomic_load_explicit(&pcb_ret_head, memory_order_acquire) < PCB_RET_CAP)
      break;
    if (atomic_load_explicit(&ctl->dead, memory_order_acquire) & 3u)
      _exit(0);
    atomic_store_explicit(&pcb_drain_waiting, 1, memory_order_seq_cst);
    atomic_thread_fence(memory_order_seq_cst);
    if (tail - atomic_load_explicit(&pcb_ret_head, memory_order_acquire) >= PCB_RET_CAP) {
      mach_timespec_t ts = {0, (clock_res_t)(SB_WAIT_MS * 1000000u)};
      semaphore_timedwait(pcb_drain_sem, ts);
    }
    atomic_store_explicit(&pcb_drain_waiting, 0, memory_order_relaxed);
  }
}

static void
pcb_drain_all(void) {
  uint64_t tail = atomic_load_explicit(&pcb_ret_tail, memory_order_relaxed);
  while (atomic_load_explicit(&pcb_ret_head, memory_order_acquire) < tail) {
    pcb_advance_watermark();
    if (atomic_load_explicit(&pcb_ret_head, memory_order_acquire) >= tail)
      break;
    if (atomic_load_explicit(&ctl->dead, memory_order_acquire) & 3u)
      _exit(0);
    uint64_t t0 = sb_now_ns();
    while (sb_now_ns() - t0 < SB_SPIN_NS) {
      if (atomic_load_explicit(&pcb_ret_head, memory_order_acquire) >= tail)
        return;
      for (int k = 0; k < 32; k++)
        sb_cpu_relax();
    }
    atomic_store_explicit(&pcb_drain_waiting, 1, memory_order_seq_cst);
    atomic_thread_fence(memory_order_seq_cst);
    if (atomic_load_explicit(&pcb_ret_head, memory_order_acquire) < tail) {
      mach_timespec_t ts = {0, (clock_res_t)(SB_WAIT_MS * 1000000u)};
      semaphore_timedwait(pcb_drain_sem, ts);
    }
    atomic_store_explicit(&pcb_drain_waiting, 0, memory_order_relaxed);
  }
}

static void
pcb_retire_done(uint64_t end_pos) {
  pcb_wait_ret_space();
  uint64_t seq = atomic_load_explicit(&pcb_ret_tail, memory_order_relaxed);
  uint32_t slot_idx = (uint32_t)(seq & PCB_RET_MASK);
  pcb_ret_ring[slot_idx].end_pos = end_pos;
  pcb_ret_ring[slot_idx].msg = NULL;
  pcb_ret_ring[slot_idx].rel_handle = 0;
  pcb_ret_ring[slot_idx].rel_count = 0;
  pcb_ret_ring[slot_idx].cb_ptr = 0;
  pcb_ret_ring[slot_idx].retire_cb = 0;
  pcb_ret_ring[slot_idx].commit_seq = 0;
  pcb_ret_ring[slot_idx].next_job = PCB_NO_SLOT;
  pcb_ret_ring[slot_idx].kind = PCB_SLOT_DONE;
  pcb_ret_ring[slot_idx].is_commit = 0;
  atomic_store_explicit(&pcb_ret_ring[slot_idx].done, 1, memory_order_relaxed);
  atomic_store_explicit(&pcb_ret_tail, seq + 1, memory_order_release);
  pcb_advance_watermark();
}

static void
pcb_defer_release(uint64_t h, uint64_t count, uint64_t end_pos) {
  pcb_wait_ret_space();
  uint64_t seq = atomic_load_explicit(&pcb_ret_tail, memory_order_relaxed);
  uint32_t slot_idx = (uint32_t)(seq & PCB_RET_MASK);
  pcb_ret_ring[slot_idx].end_pos = end_pos;
  pcb_ret_ring[slot_idx].msg = NULL;
  pcb_ret_ring[slot_idx].rel_handle = h;
  pcb_ret_ring[slot_idx].rel_count = count;
  pcb_ret_ring[slot_idx].cb_ptr = 0;
  pcb_ret_ring[slot_idx].retire_cb = 0;
  pcb_ret_ring[slot_idx].commit_seq = 0;
  pcb_ret_ring[slot_idx].next_job = PCB_NO_SLOT;
  pcb_ret_ring[slot_idx].kind = PCB_SLOT_RELEASE;
  pcb_ret_ring[slot_idx].is_commit = 0;
  atomic_store_explicit(&pcb_ret_ring[slot_idx].done, 1, memory_order_relaxed);
  if (atomic_load_explicit(&pcb_ret_head, memory_order_acquire) < seq)
    atomic_fetch_add_explicit(&pcb_releases_deferred, 1, memory_order_relaxed);
  atomic_store_explicit(&pcb_ret_tail, seq + 1, memory_order_release);
  pcb_advance_watermark();
}

/* Returns 1 if enqueued onto a CB's FIFO worker queue, 0 if CB is untracked. */
static int
pcb_try_enqueue_cb_job(uint64_t cb_ptr, struct sb_msg *m, uint64_t end_pos, int is_commit) {
  if (cb_ptr <= PCB_CB_TOMB)
    return 0;
  pcb_wait_ret_space();
  uint64_t seq = atomic_load_explicit(&pcb_ret_tail, memory_order_relaxed);
  uint32_t slot_idx = (uint32_t)(seq & PCB_RET_MASK);
  pcb_ret_ring[slot_idx].end_pos = end_pos;
  pcb_ret_ring[slot_idx].msg = m;
  pcb_ret_ring[slot_idx].rel_handle = 0;
  pcb_ret_ring[slot_idx].rel_count = 0;
  pcb_ret_ring[slot_idx].cb_ptr = cb_ptr;
  pcb_ret_ring[slot_idx].retire_cb = is_commit ? cb_ptr : 0;
  pcb_ret_ring[slot_idx].commit_seq = 0;
  pcb_ret_ring[slot_idx].next_job = PCB_NO_SLOT;
  pcb_ret_ring[slot_idx].kind = PCB_SLOT_JOB;
  pcb_ret_ring[slot_idx].is_commit = (uint8_t)(is_commit ? 1 : 0);
  atomic_store_explicit(&pcb_ret_ring[slot_idx].done, 0, memory_order_relaxed);

  int queued = 0;
  int wake = 0;
  os_unfair_lock_lock(&pcb_lock);
  uint32_t cb_idx = pcb_cb_find_locked(cb_ptr, 0);
  if (cb_idx != PCB_NO_SLOT) {
    if (is_commit)
      pcb_ret_ring[slot_idx].commit_seq = pcb_commit_issued++;
    /* Publish tail BEFORE making the job visible to workers */
    atomic_store_explicit(&pcb_ret_tail, seq + 1, memory_order_release);
    struct pcb_cb *cb = &pcb_cbs[cb_idx];
    if (cb->tail_slot != PCB_NO_SLOT) {
      pcb_ret_ring[cb->tail_slot].next_job = slot_idx;
      cb->tail_slot = slot_idx;
    } else {
      cb->head_slot = slot_idx;
      cb->tail_slot = slot_idx;
    }
    if (!cb->running && !cb->on_ready && !cb->commit_parked) {
      cb->ready_next = PCB_NO_SLOT;
      if (pcb_ready_tail != PCB_NO_SLOT) {
        pcb_cbs[pcb_ready_tail].ready_next = cb_idx;
        pcb_ready_tail = cb_idx;
      } else {
        pcb_ready_head = cb_idx;
        pcb_ready_tail = cb_idx;
      }
      cb->on_ready = 1;
      atomic_fetch_add_explicit(&pcb_ready_count, 1, memory_order_release);
      wake = 1;
    }
    queued = 1;
  }
  os_unfair_lock_unlock(&pcb_lock);

  if (wake) {
    atomic_thread_fence(memory_order_seq_cst);
    if (atomic_load_explicit(&pcb_workers_sleeping, memory_order_relaxed) > 0)
      semaphore_signal(pcb_work_sem);
  }
  return queued;
}

static void *
pcb_worker_main(void *arg) {
  int id = (int)(intptr_t)arg;
  char name[32];
  snprintf(name, sizeof name, "vm-split-cb-%d", id);
  pthread_setname_np(name);
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

  for (;;) {
    uint64_t cb_ptr = 0;
    uint32_t slot_idx = PCB_NO_SLOT;

    os_unfair_lock_lock(&pcb_lock);
    if (pcb_ready_head != PCB_NO_SLOT) {
      uint32_t cb_idx = pcb_ready_head;
      struct pcb_cb *cb = &pcb_cbs[cb_idx];
      pcb_ready_head = cb->ready_next;
      if (pcb_ready_head == PCB_NO_SLOT)
        pcb_ready_tail = PCB_NO_SLOT;
      cb->ready_next = PCB_NO_SLOT;
      cb->on_ready = 0;
      cb->running = 1;
      cb_ptr = cb->cb_ptr;
      slot_idx = cb->head_slot;
      if (slot_idx != PCB_NO_SLOT) {
        cb->head_slot = pcb_ret_ring[slot_idx].next_job;
        if (cb->head_slot == PCB_NO_SLOT)
          cb->tail_slot = PCB_NO_SLOT;
        pcb_ret_ring[slot_idx].next_job = PCB_NO_SLOT;
      } else {
        cb->running = 0;
        cb_ptr = 0;
      }
      atomic_fetch_sub_explicit(&pcb_ready_count, 1, memory_order_relaxed);
    }
    os_unfair_lock_unlock(&pcb_lock);

    if (slot_idx == PCB_NO_SLOT) {
      uint64_t t0 = sb_now_ns();
      int got_work = 0;
      while (sb_now_ns() - t0 < SB_SPIN_NS) {
        if (atomic_load_explicit(&pcb_ready_count, memory_order_acquire) > 0) {
          got_work = 1;
          break;
        }
        if (atomic_load_explicit(&ctl->dead, memory_order_acquire) & 3u)
          return NULL;
        for (int k = 0; k < 32; k++)
          sb_cpu_relax();
      }
      if (got_work)
        continue;
      if (atomic_load_explicit(&ctl->dead, memory_order_acquire) & 3u)
        return NULL;
      atomic_fetch_add_explicit(&pcb_workers_sleeping, 1, memory_order_seq_cst);
      atomic_thread_fence(memory_order_seq_cst);
      if (atomic_load_explicit(&pcb_ready_count, memory_order_acquire) == 0) {
        mach_timespec_t ts = {0, (clock_res_t)(SB_WAIT_MS * 1000000u)};
        semaphore_timedwait(pcb_work_sem, ts);
      }
      atomic_fetch_sub_explicit(&pcb_workers_sleeping, 1, memory_order_relaxed);
      continue;
    }

    /* Drain this CB's FIFO queue serially on this worker (Invariant 2) */
    while (slot_idx != PCB_NO_SLOT) {
      struct pcb_ret_slot *s = &pcb_ret_ring[slot_idx];
      if (s->is_commit) {
        /* Invariant 1: execute [cb commit] strictly in sel 12 commit_seq order.
         * If an earlier commit_seq has not yet committed, park this slot without
         * blocking and immediately return this worker to the ready pool. */
        int can_commit = 0;
        os_unfair_lock_lock(&pcb_lock);
        if (s->commit_seq == pcb_commit_next && !pcb_committing) {
          pcb_committing = 1;
          can_commit = 1;
        } else {
          pcb_parked_slots[s->commit_seq & PCB_RET_MASK] = slot_idx;
          uint32_t cur_cb_idx = pcb_cb_find_locked(cb_ptr, 0);
          if (cur_cb_idx != PCB_NO_SLOT) {
            pcb_cbs[cur_cb_idx].commit_parked = 1;
            pcb_cbs[cur_cb_idx].running = 0;
          }
          atomic_fetch_add_explicit(&pcb_commits_parked, 1, memory_order_relaxed);
        }
        os_unfair_lock_unlock(&pcb_lock);

        if (!can_commit)
          break;

        /* Commit this slot and immediately chain any parked n+1, n+2, ... commits */
        uint32_t commit_slot = slot_idx;
        for (;;) {
          struct pcb_ret_slot *cs = &pcb_ret_ring[commit_slot];
          uint64_t commit_cb_ptr = cs->cb_ptr;
          uint64_t t0 = sb_now_ns();
          int job_parallel = pcb_worker_span_enter(t0);
          exec_prepared_msg(cs->msg, 1);
          uint64_t t1 = sb_now_ns();
          uint64_t span_delta = pcb_worker_span_leave(t0, t1);
          if (span_delta)
            atomic_fetch_add_explicit(&ctl->exec_busy_ns, span_delta, memory_order_relaxed);
          atomic_fetch_add_explicit(&pcb_jobs_done, 1, memory_order_relaxed);

          uint32_t next_commit_slot = PCB_NO_SLOT;
          int wake_cb = 0;
          os_unfair_lock_lock(&pcb_lock);
          uint32_t c_idx = pcb_cb_find_locked(commit_cb_ptr, 0);
          if (c_idx != PCB_NO_SLOT) {
            struct pcb_cb *ccb = &pcb_cbs[c_idx];
            if (job_parallel && !ccb->ran_parallel) {
              ccb->ran_parallel = 1;
              atomic_fetch_add_explicit(&pcb_cbs_parallel, 1, memory_order_relaxed);
            }
            ccb->commit_parked = 0;
            ccb->running = 0;
            if (ccb->head_slot != PCB_NO_SLOT && !ccb->on_ready) {
              ccb->ready_next = PCB_NO_SLOT;
              if (pcb_ready_tail != PCB_NO_SLOT) {
                pcb_cbs[pcb_ready_tail].ready_next = c_idx;
                pcb_ready_tail = c_idx;
              } else {
                pcb_ready_head = c_idx;
                pcb_ready_tail = c_idx;
              }
              ccb->on_ready = 1;
              atomic_fetch_add_explicit(&pcb_ready_count, 1, memory_order_release);
              wake_cb = 1;
            }
          }
          pcb_commit_next++;
          uint32_t parked = pcb_parked_slots[pcb_commit_next & PCB_RET_MASK];
          if (parked != PCB_NO_SLOT) {
            pcb_parked_slots[pcb_commit_next & PCB_RET_MASK] = PCB_NO_SLOT;
            next_commit_slot = parked;
          } else {
            pcb_committing = 0;
          }
          os_unfair_lock_unlock(&pcb_lock);

          /* Publish done AFTER releasing CB ownership, then advance watermark */
          atomic_store_explicit(&cs->done, 1, memory_order_release);
          pcb_advance_watermark();

          if (wake_cb) {
            atomic_thread_fence(memory_order_seq_cst);
            if (atomic_load_explicit(&pcb_workers_sleeping, memory_order_relaxed) > 0)
              semaphore_signal(pcb_work_sem);
          }
          if (next_commit_slot == PCB_NO_SLOT)
            break;
          commit_slot = next_commit_slot;
        }
        break;
      }

      uint64_t t0 = sb_now_ns();
      int job_parallel = pcb_worker_span_enter(t0);
      exec_prepared_msg(s->msg, 1);
      uint64_t t1 = sb_now_ns();
      uint64_t span_delta = pcb_worker_span_leave(t0, t1);
      if (span_delta)
        atomic_fetch_add_explicit(&ctl->exec_busy_ns, span_delta, memory_order_relaxed);
      atomic_fetch_add_explicit(&pcb_jobs_done, 1, memory_order_relaxed);

      uint32_t next_slot = PCB_NO_SLOT;
      os_unfair_lock_lock(&pcb_lock);
      uint32_t cur_cb_idx = pcb_cb_find_locked(cb_ptr, 0);
      if (cur_cb_idx != PCB_NO_SLOT) {
        struct pcb_cb *cb = &pcb_cbs[cur_cb_idx];
        if (job_parallel && !cb->ran_parallel) {
          cb->ran_parallel = 1;
          atomic_fetch_add_explicit(&pcb_cbs_parallel, 1, memory_order_relaxed);
        }
        if (cb->head_slot != PCB_NO_SLOT) {
          next_slot = cb->head_slot;
          cb->head_slot = pcb_ret_ring[next_slot].next_job;
          if (cb->head_slot == PCB_NO_SLOT)
            cb->tail_slot = PCB_NO_SLOT;
          pcb_ret_ring[next_slot].next_job = PCB_NO_SLOT;
        } else {
          cb->running = 0;
        }
      }
      os_unfair_lock_unlock(&pcb_lock);

      /* Publish done AFTER releasing CB ownership (if empty), then advance watermark */
      atomic_store_explicit(&s->done, 1, memory_order_release);
      pcb_advance_watermark();
      slot_idx = next_slot;
    }
  }
  return NULL;
}

static void
pcb_init(void) {
  pcb_num_workers = parse_parallel_cb_workers();
  if (!pcb_num_workers)
    return;
  pcb_ret_ring = calloc(PCB_RET_CAP, sizeof *pcb_ret_ring);
  pcb_cbs = calloc(PCB_CB_CAP, sizeof *pcb_cbs);
  pcb_cbs_scratch = calloc(PCB_CB_CAP, sizeof *pcb_cbs_scratch);
  pcb_rehash_ready_ptrs = calloc(PCB_CB_CAP, sizeof *pcb_rehash_ready_ptrs);
  pcb_parked_slots = malloc(PCB_RET_CAP * sizeof *pcb_parked_slots);
  if (!pcb_ret_ring || !pcb_cbs || !pcb_cbs_scratch || !pcb_rehash_ready_ptrs || !pcb_parked_slots) {
    free(pcb_ret_ring);
    free(pcb_cbs);
    free(pcb_cbs_scratch);
    free(pcb_rehash_ready_ptrs);
    free(pcb_parked_slots);
    pcb_ret_ring = NULL;
    pcb_cbs = NULL;
    pcb_cbs_scratch = NULL;
    pcb_rehash_ready_ptrs = NULL;
    pcb_parked_slots = NULL;
    pcb_num_workers = 0;
    return;
  }
  for (uint32_t i = 0; i < PCB_RET_CAP; i++)
    pcb_parked_slots[i] = PCB_NO_SLOT;
  kern_return_t kr_work = semaphore_create(mach_task_self(), &pcb_work_sem, SYNC_POLICY_FIFO, 0);
  kern_return_t kr_drain =
      kr_work == KERN_SUCCESS ? semaphore_create(mach_task_self(), &pcb_drain_sem, SYNC_POLICY_FIFO, 0) : KERN_FAILURE;
  if (kr_work != KERN_SUCCESS || kr_drain != KERN_SUCCESS) {
    if (kr_work == KERN_SUCCESS)
      semaphore_destroy(mach_task_self(), pcb_work_sem);
    if (kr_drain == KERN_SUCCESS)
      semaphore_destroy(mach_task_self(), pcb_drain_sem);
    free(pcb_ret_ring);
    free(pcb_cbs);
    free(pcb_cbs_scratch);
    free(pcb_rehash_ready_ptrs);
    free(pcb_parked_slots);
    pcb_ret_ring = NULL;
    pcb_cbs = NULL;
    pcb_cbs_scratch = NULL;
    pcb_rehash_ready_ptrs = NULL;
    pcb_parked_slots = NULL;
    pcb_num_workers = 0;
    LOG("[vm-daemon-parallel-cb] semaphore_create failed (work=%d drain=%d); falling back to serial", kr_work, kr_drain);
    return;
  }
  pcb_last_log_ns = sb_now_ns();
  uint32_t spawned = 0;
  for (uint32_t i = 0; i < pcb_num_workers; i++) {
    if (pthread_create(&pcb_worker_threads[spawned], NULL, pcb_worker_main, (void *)(uintptr_t)spawned) == 0)
      spawned++;
  }
  pcb_num_workers = spawned;
  if (!pcb_num_workers) {
    semaphore_destroy(mach_task_self(), pcb_work_sem);
    semaphore_destroy(mach_task_self(), pcb_drain_sem);
    free(pcb_ret_ring);
    free(pcb_cbs);
    free(pcb_cbs_scratch);
    free(pcb_rehash_ready_ptrs);
    free(pcb_parked_slots);
    pcb_ret_ring = NULL;
    pcb_cbs = NULL;
    pcb_cbs_scratch = NULL;
    pcb_rehash_ready_ptrs = NULL;
    pcb_parked_slots = NULL;
    LOG("[vm-daemon-parallel-cb] failed to spawn workers; falling back to serial");
    return;
  }
  LOG("[vm-daemon-parallel-cb] enabled workers=%u ret_cap=%u cb_cap=%u", pcb_num_workers, PCB_RET_CAP, PCB_CB_CAP);
}

static void
pcb_dispatch_record(struct sb_rec *r, uint64_t end_pos) {
  atomic_fetch_add_explicit(&ctl->exec_records, 1, memory_order_relaxed);
  if (r->kind != SB_REC_CALL) {
    pcb_retire_done(end_pos);
    return;
  }
  struct sb_msg *m = (struct sb_msg *)(r + 1);
  uint32_t avail = r->bytes - (uint32_t)sizeof *r;

  /* Invariant 4: defer SB_OP_RELEASE until the in-order retirement watermark passes */
  if (m->op == SB_OP_RELEASE) {
    if (sb_msg_relocate(m, avail)) {
      note_error(m, ST_INVALID_PARAMETER, 1);
      m->status = ST_INVALID_PARAMETER;
      pcb_retire_done(end_pos);
      return;
    }
    pcb_defer_release(m->aux[0], m->aux[1], end_pos);
    return;
  }

  /* sel 11 creates CB and registers it for parallel encoding.
   * Do NOT call [cb enqueue] here: overlapping side CBs (committed earlier) and
   * uncommitted CBs (recording_failed) must never wedge the Metal queue head. */
  if (m->op == 11) {
    uint64_t t0 = sb_now_ns();
    NTSTATUS_T st = run_msg(m, avail, 1);
    if (!st && SB_IS_CLIENT(m->aux[0])) {
      uint64_t cb_ptr = ctab_get(m->aux[0], 0);
      if (cb_ptr)
        pcb_cb_register(cb_ptr);
    }
    atomic_fetch_add_explicit(&ctl->exec_busy_ns, sb_now_ns() - t0, memory_order_relaxed);
    pcb_retire_done(end_pos);
    return;
  }

  /* Invariant 2: route CB-targeted ops into that CB's FIFO worker queue */
  if (m->op == 163 || m->op == 158 || m->op == 159 || m->op == 160 || m->op == 17 || m->op == 102 || m->op == 12 ||
      m->op == SB_OP_PRESENT || m->op == SB_OP_SET_LABEL) {
    if (prepare_msg(m, avail, 1)) {
      pcb_retire_done(end_pos);
      return;
    }
    uint64_t cb_ptr = 0;
    int is_commit = (m->op == 12);
    if (m->op == 163 && m->params_len >= sizeof(struct vm_encode_passes_params)) {
      cb_ptr = ((struct vm_encode_passes_params *)sb_msg_params(m))->cmdbuf;
    } else if ((m->op == 158 || m->op == 159 || m->op == 160) &&
               m->params_len >= sizeof(struct vm_encode_pass_params)) {
      cb_ptr = ((struct vm_encode_pass_params *)sb_msg_params(m))->cmdbuf;
    } else if (m->op == 12 && m->params_len >= sizeof(struct unixcall_generic_obj_noret)) {
      cb_ptr = ((struct unixcall_generic_obj_noret *)sb_msg_params(m))->handle;
    } else if ((m->op == 17 || m->op == 102) && m->params_len >= sizeof(struct unixcall_generic_obj_obj_uint64_noret)) {
      cb_ptr = ((struct unixcall_generic_obj_obj_uint64_noret *)sb_msg_params(m))->handle;
    } else if (m->op == SB_OP_PRESENT) {
      uint64_t resolved = xlate(m->aux[0]);
      m->aux[0] = resolved;
      cb_ptr = resolved;
    } else if (m->op == SB_OP_SET_LABEL) {
      uint64_t resolved = xlate(m->aux[0]);
      if (pcb_cb_has(resolved)) {
        m->aux[0] = resolved;
        cb_ptr = resolved;
      }
    }
    if (cb_ptr && pcb_try_enqueue_cb_job(cb_ptr, m, end_pos, is_commit)) {
      if (is_commit)
        pcb_maybe_log_stats(0);
      return;
    }
    /* Fallback: untracked CB or encoder label -> drain workers and run on ring thread */
    pcb_drain_all();
    uint64_t t0 = sb_now_ns();
    exec_prepared_msg(m, 1);
    if (is_commit) {
      pcb_commit_issued++;
      os_unfair_lock_lock(&pcb_lock);
      pcb_commit_next = pcb_commit_issued;
      os_unfair_lock_unlock(&pcb_lock);
    }
    atomic_fetch_add_explicit(&ctl->exec_busy_ns, sb_now_ns() - t0, memory_order_relaxed);
    pcb_retire_done(end_pos);
    return;
  }

  /* Barrier / fallback ring ops (sel 30-38, 45, 46, 86, 103, 133-137, PING, SELFTEST, etc.):
   * drain all in-flight CB workers first to preserve exact sequential semantics. */
  pcb_drain_all();
  uint64_t t0 = sb_now_ns();
  run_msg(m, avail, 1);
  atomic_fetch_add_explicit(&ctl->exec_busy_ns, sb_now_ns() - t0, memory_order_relaxed);
  pcb_retire_done(end_pos);
}

/* ----------------------------------------------------- ring executor */

static int
ring_has(const void *arg) {
  (void)arg;
  return atomic_load_explicit(&ctl->appended, memory_order_acquire) >
         atomic_load_explicit(&ctl->executed, memory_order_relaxed);
}

static int
ring_has_dispatched(const void *arg) {
  return atomic_load_explicit(&ctl->appended, memory_order_acquire) > *(const uint64_t *)arg;
}

static void
wake_fence_waiters(uint64_t executed) {
  if (!atomic_load_explicit(&ctl->fence_waiters, memory_order_acquire))
    return;
  for (int i = 0; i < SB_SLOTS; i++) {
    uint64_t f = atomic_load_explicit(&ctl->slot[i].wait_fence, memory_order_acquire);
    if (f && f <= executed && dslots[i].running)
      semaphore_signal(dslots[i].req);
  }
}

static void *
executor(void *arg) {
  (void)arg;
  pthread_setname_np("vm-split-ring");
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  if (pcb_num_workers > 0) {
    uint64_t dispatched_pos = atomic_load_explicit(&ctl->executed, memory_order_relaxed);
    for (;;) {
      if (sb_wait(ring_has_dispatched, &dispatched_pos, &ctl->exec_sleeping, exec_sem, &ctl->dead, 3u, NULL, NULL))
        _exit(0);
      uint64_t end = atomic_load_explicit(&ctl->appended, memory_order_acquire); /* R4: acquire */
      while (dispatched_pos < end) {
        struct sb_rec *r = (struct sb_rec *)(ring + dispatched_pos % ring_bytes);
        uint64_t next_pos = dispatched_pos + r->bytes;
        pcb_dispatch_record(r, next_pos);
        dispatched_pos = next_pos;
      }
    }
  }
  for (;;) {
    if (sb_wait(ring_has, NULL, &ctl->exec_sleeping, exec_sem, &ctl->dead, 3u, NULL, NULL))
      _exit(0);
    uint64_t pos = atomic_load_explicit(&ctl->executed, memory_order_relaxed);
    uint64_t end = atomic_load_explicit(&ctl->appended, memory_order_acquire); /* R4: acquire */
    while (pos < end) {
      struct sb_rec *r = (struct sb_rec *)(ring + pos % ring_bytes);
      uint64_t t0 = sb_now_ns();
      int released = 0;
      if (r->kind == SB_REC_CALL) {
        released = ((struct sb_msg *)(r + 1))->op == SB_OP_RELEASE;
        run_msg((struct sb_msg *)(r + 1), r->bytes - (uint32_t)sizeof *r, 1);
      }
      atomic_fetch_add_explicit(&ctl->exec_busy_ns, sb_now_ns() - t0, memory_order_relaxed);
      atomic_fetch_add_explicit(&ctl->exec_records, 1, memory_order_relaxed);
      pos += r->bytes;
      atomic_store_explicit(&ctl->executed, pos, memory_order_release);
      if (released)
        alloc_dirty_signal(); /* after `executed`: the reading's label covers it (Slice 4) */
      sb_wake(&ctl->prod_waiting, space_sem);
      wake_fence_waiters(pos);
    }
  }
  return NULL;
}

/* ------------------------------------------------------ sync threads */

struct fence_arg {
  uint64_t fence;
};
static int
fence_ready(const void *arg) {
  return atomic_load_explicit(&ctl->executed, memory_order_acquire) >= ((const struct fence_arg *)arg)->fence;
}
static int
deadline_passed(void *arg) {
  return sb_now_ns() > *(const uint64_t *)arg;
}
static int
req_ready(const void *arg) {
  const struct sb_slot *s = arg;
  return atomic_load_explicit(&((struct sb_slot *)s)->state, memory_order_acquire) == SB_SLOT_REQ;
}

static void *
slot_thread(void *arg) {
  int i = (int)(intptr_t)arg;
  struct sb_slot *s = &ctl->slot[i];
  struct dslot *d = &dslots[i];
  char name[32];
  snprintf(name, sizeof name, "vm-split-sync-%d", i);
  pthread_setname_np(name);
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  for (;;) {
    if (sb_wait(req_ready, s, &s->daemon_sleeping, d->req, &ctl->dead, 3u, NULL, NULL))
      _exit(0);
    struct sb_msg *m = (struct sb_msg *)d->buf;
    int timed_out = 0;
    if (m->flags & SB_MSG_FENCED) {
      /* R3: the answer must see every ring record appended before the call.
       * Only this slot's thread waits; the executor never does (P1-3, R8).
       * SB_MSG_BOUNDED (P2-3): at most SB_BOUNDED_FENCE_NS; past it the
       * call is not run and answers ST_IO_TIMEOUT, and the slot is free. */
      struct fence_arg fa = {m->fence};
      if (!fence_ready(&fa)) {
        atomic_store_explicit(&s->wait_fence, fa.fence, memory_order_release);
        atomic_fetch_add(&ctl->fence_waiters, 1);
        _Atomic uint32_t slept = 0;
        uint64_t deadline = sb_now_ns() + SB_BOUNDED_FENCE_NS;
        int rc = sb_wait(fence_ready, &fa, &slept, d->req, &ctl->dead, 3u,
                         (m->flags & SB_MSG_BOUNDED) ? deadline_passed : NULL, &deadline);
        atomic_fetch_sub(&ctl->fence_waiters, 1);
        atomic_store_explicit(&s->wait_fence, 0, memory_order_relaxed);
        if (rc == -2)
          timed_out = 1;
        else if (rc)
          _exit(0);
      }
    }
    if (timed_out) {
      m->status = ST_IO_TIMEOUT;
      atomic_fetch_add_explicit(&ctl->fence_timeouts, 1, memory_order_relaxed);
      if (atomic_fetch_add(&err_logged, 1) < 64)
        LOG("op 0x%x: ring did not reach the fence in %.1f s: not run (ST_IO_TIMEOUT)", m->op,
            SB_BOUNDED_FENCE_NS / 1e9);
    } else {
      run_msg(m, (uint32_t)d->bytes, 0);
    }
    s->calls++;
    atomic_store_explicit(&s->state, SB_SLOT_DONE, memory_order_release);
    sb_wake(&s->proxy_sleeping, d->rep);
  }
  return NULL;
}

/* ------------------------------------------------------------ control */

static void *
map_entry(mach_port_t entry, uint64_t bytes, kern_return_t *kr_out) {
  mach_vm_address_t a = 0;
  kern_return_t kr = mach_vm_map(mach_task_self(), &a, bytes, 0, VM_FLAGS_ANYWHERE, entry, 0, FALSE,
                                 VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
  mach_port_deallocate(mach_task_self(), entry);
  if (kr_out)
    *kr_out = kr;
  return kr == KERN_SUCCESS ? (void *)a : NULL;
}

static IOSurfaceRef
make_surface(uint64_t w, uint64_t h, MTLPixelFormat fmt, uint32_t *cv_out) {
  uint32_t cv = 'BGRA', bpe = 4;
  if (fmt == MTLPixelFormatRGBA16Float) {
    cv = 'RGhA';
    bpe = 8;
  } else if (fmt == MTLPixelFormatBGR10A2Unorm) {
    cv = 'l10r';
  }
  *cv_out = cv;
  size_t bpr = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, w * bpe);
  NSDictionary *props = @{
    (id)kIOSurfaceWidth : @(w),
    (id)kIOSurfaceHeight : @(h),
    (id)kIOSurfaceBytesPerElement : @(bpe),
    (id)kIOSurfaceBytesPerRow : @(bpr),
    (id)kIOSurfacePixelFormat : @(cv),
  };
  return IOSurfaceCreate((CFDictionaryRef)props);
}

static void
ctl_swapchain(const sb_ctl_msg *q, sb_ctl_msg *r) {
  uint64_t id_ = (uint64_t)q->a[0], w = (uint64_t)q->a[1], h = (uint64_t)q->a[2];
  id<MTLDevice> device = (id<MTLDevice>)q->a[4];
  MTLPixelFormat fmt = to_metal_pixel_format((uint32_t)q->a[3]);
  if (fmt != MTLPixelFormatRGBA16Float && fmt != MTLPixelFormatBGR10A2Unorm && fmt != MTLPixelFormatBGRA8Unorm_sRGB)
    fmt = MTLPixelFormatBGRA8Unorm;
  if (id_ >= SB_SWAPCHAINS || !w || !h || !device) {
    r->kr = KERN_INVALID_ARGUMENT;
    return;
  }
  struct dswap *s = &swaps[id_];
  for (unsigned i = 0; i < SB_SWAP_IMAGES; i++) {
    /* the proxy owns the old textures' crossings and releases them by ring */
    s->tex[i] = nil;
    if (s->surf[i])
      CFRelease(s->surf[i]);
    s->surf[i] = NULL;
  }
  for (unsigned i = 0; i < SB_SWAP_IMAGES; i++) {
    uint32_t cv;
    s->surf[i] = make_surface(w, h, fmt, &cv);
    if (!s->surf[i]) {
      r->kr = KERN_RESOURCE_SHORTAGE;
      return;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [device newTextureWithDescriptor:d iosurface:s->surf[i] plane:0];
    if (!t) {
      r->kr = KERN_FAILURE;
      return;
    }
    s->tex[i] = t;          /* +1: the crossing the proxy owns */
    r->a[i] = (int64_t)t;
    r->a[4 + i] = (int64_t)cv;
    r->p[i].name = IOSurfaceCreateMachPort(s->surf[i]);
    r->p[i].disposition = MACH_MSG_TYPE_MOVE_SEND;
  }
  r->a[3] = (int64_t)fmt;
  r->kr = KERN_SUCCESS;
}

/* VM_RemapPages mirror: [a1, a1 + a2) of wrap region a0 now shows what the
 * proxy's same pages show (entry p0, taken after its remap), or no access
 * (no entry). Same mechanism as the proxy (mach_vm_map, FIXED | OVERWRITE).
 * The GPU keeps the pages a buffer captured (Metal holds them), as in
 * process. A region already given back is skipped. */
static void
ctl_region_remap(const sb_ctl_msg *q, sb_ctl_msg *r) {
  uint64_t rid = (uint64_t)q->a[0], off = (uint64_t)q->a[1], len = (uint64_t)q->a[2];
  mach_port_t entry = q->p[0].name;
  r->kr = KERN_SUCCESS;
  os_unfair_lock_lock(&region_lock);
  if (regions && rid < SB_REGIONS && regions[rid].va && regions[rid].transient && len && off + len <= regions[rid].len &&
      !((off | len) & (SB_PAGE - 1))) {
    mach_vm_address_t at = (mach_vm_address_t)(regions[rid].va + off);
    kern_return_t kr;
    if (entry != MACH_PORT_NULL)
      kr = mach_vm_map(mach_task_self(), &at, len, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, entry, 0, FALSE,
                       VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
    else
      kr = mach_vm_map(mach_task_self(), &at, len, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, MEMORY_OBJECT_NULL, 0, FALSE,
                       VM_PROT_NONE, VM_PROT_NONE, VM_INHERIT_NONE);
    if (kr == KERN_SUCCESS && at != (mach_vm_address_t)(regions[rid].va + off))
      kr = KERN_INVALID_ADDRESS;
    r->kr = kr;
    atomic_fetch_add(kr ? &ctl->remap_errors : &ctl->remap_ranges, 1);
  } else if (regions && rid < SB_REGIONS && regions[rid].va) {
    r->kr = KERN_INVALID_ARGUMENT; /* a live region, a bad piece */
    atomic_fetch_add(&ctl->remap_errors, 1);
  }
  os_unfair_lock_unlock(&region_lock);
  if (entry != MACH_PORT_NULL)
    mach_port_deallocate(mach_task_self(), entry);
}

/* The semaphore send rights an OPEN carries (p[1], p[2]; null in a GROW),
 * released when the daemon does not keep them, so a rejected OPEN leaks no
 * names here (the proxy destroys the semaphores on any failure). */
static void
release_slot_sems(const sb_ctl_msg *q) {
  for (int k = 1; k <= 2; k++)
    if (MACH_PORT_VALID(q->p[k].name))
      mach_port_deallocate(mach_task_self(), q->p[k].name);
}

static void
ctl_loop(void) {
  for (;;) {
    sb_ctl_rcv in;
    memset(&in, 0, sizeof in);
    kern_return_t kr = mach_msg(&in.m.hdr, MACH_RCV_MSG, 0, sizeof in, my_port, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL);
    if (kr != KERN_SUCCESS)
      die("control receive", kr);
    const sb_ctl_msg *q = &in.m;
    sb_ctl_msg r;
    sb_ctl_init(&r, q->op);
    mach_port_t reply = q->hdr.msgh_remote_port;
    r.hdr.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_MOVE_SEND_ONCE, 0) | MACH_MSGH_BITS_COMPLEX;
    r.hdr.msgh_remote_port = reply;
    switch (q->op) {
    case SB_CTL_SETUP: {
      ctl = map_entry(q->p[0].name, (uint64_t)q->a[0], &r.kr);
      ring_bytes = (uint64_t)q->a[1];
      ring = ctl ? map_entry(q->p[1].name, ring_bytes, &r.kr) : NULL;
      exec_sem = q->p[2].name;
      space_sem = q->p[3].name;
      present_sem = q->p[4].name;
      if (!ctl || !ring || ctl->magic != SB_MAGIC || ctl->version != SB_VERSION) {
        r.kr = r.kr ? r.kr : KERN_INVALID_ARGUMENT;
        break;
      }
      regions = calloc(SB_REGIONS, sizeof *regions);
      pcb_init();
      pthread_t t;
      pthread_create(&t, NULL, executor, NULL);
      semaphore_create(mach_task_self(), &alloc_sem, SYNC_POLICY_FIFO, 0);
      pthread_create(&t, NULL, alloc_sampler, NULL);
      r.kr = KERN_SUCCESS;
      break;
    }
    case SB_CTL_SLOT_OPEN:
    case SB_CTL_SLOT_GROW: {
      int64_t i = q->a[0];
      if (!ctl || i < 0 || i >= SB_SLOTS) {
        r.kr = KERN_INVALID_ARGUMENT;
        if (MACH_PORT_VALID(q->p[0].name))
          mach_port_deallocate(mach_task_self(), q->p[0].name);
        release_slot_sems(q);
        break;
      }
      struct dslot *d = &dslots[i];
      uint8_t *nb = map_entry(q->p[0].name, (uint64_t)q->a[1], &r.kr); /* releases the entry */
      if (!nb) {
        release_slot_sems(q);
        break;
      }
      /* the slot's proxy thread is the one asking: its daemon thread is idle */
      if (d->buf)
        mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)d->buf, d->bytes);
      d->buf = nb;
      d->bytes = (uint64_t)q->a[1];
      if (q->op == SB_CTL_SLOT_OPEN && !d->running) {
        d->req = q->p[1].name;
        d->rep = q->p[2].name;
        d->running = 1;
        pthread_create(&d->thread, NULL, slot_thread, (void *)(intptr_t)i);
      } else {
        release_slot_sems(q); /* a GROW (none sent) or a slot already running: not kept */
      }
      r.kr = KERN_SUCCESS;
      break;
    }
    case SB_CTL_REGION_MAP: {
      uint64_t rid = (uint64_t)q->a[0];
      if (!regions || rid >= SB_REGIONS || regions[rid].va) {
        r.kr = KERN_INVALID_ARGUMENT;
        mach_port_deallocate(mach_task_self(), q->p[0].name);
        break;
      }
      uint64_t len = (uint64_t)q->a[1];
      uint8_t *va = NULL;
      if (q->p[0].name != MACH_PORT_NULL) {
        va = map_entry(q->p[0].name, len, &r.kr);
      } else if (q->a[2] && len && !(len & (SB_PAGE - 1))) {
        /* a wrap over several proxy VM entries: reserved with no access,
         * filled piece by piece by SB_CTL_REGION_REMAP (ctl_region_remap) */
        mach_vm_address_t a = 0;
        r.kr = mach_vm_map(mach_task_self(), &a, len, 0, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0, FALSE, VM_PROT_NONE,
                           VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
        va = r.kr == KERN_SUCCESS ? (uint8_t *)a : NULL;
      } else {
        r.kr = KERN_INVALID_ARGUMENT;
      }
      if (va)
        regions[rid] = (struct dregion){va, len, (int)q->a[2]};
      break;
    }
    case SB_CTL_REGION_REMAP:
      ctl_region_remap(q, &r);
      break;
    case SB_CTL_POOL_EXPORT:
      ctl_pool_export(q, &r);
      break;
    case SB_CTL_SWAPCHAIN:
      @autoreleasepool {
        ctl_swapchain(q, &r);
      }
      break;
    case SB_CTL_SHUTDOWN:
      pcb_maybe_log_stats(1);
      LOG("shutdown: records=%llu busy_ms=%.3f errors=%llu tagged_live=%llu remap=%llu remap_errors=%llu",
          (unsigned long long)ctl->exec_records, ctl->exec_busy_ns / 1e6, (unsigned long long)ctl->exec_errors,
          (unsigned long long)ctl->tagged_live, (unsigned long long)ctl->remap_ranges,
          (unsigned long long)ctl->remap_errors);
      _exit(0);
    default:
      r.kr = KERN_INVALID_ARGUMENT;
      break;
    }
    if (reply == MACH_PORT_NULL)
      continue;
    kr = mach_msg(&r.hdr, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof r, 0, MACH_PORT_NULL, 5000, MACH_PORT_NULL);
    if (kr != KERN_SUCCESS)
      LOG("control reply op %u kr=%d", q->op, kr);
  }
}

/* ----------------------------------------------------------- watchdog */

static void *
watch_dead_name(void *arg) {
  (void)arg;
  pthread_setname_np("vm-split-watch");
  sb_ctl_rcv in;
  mach_msg(&in.m.hdr, MACH_RCV_MSG | MACH_RCV_LARGE, 0, sizeof in, notify_port, MACH_MSG_TIMEOUT_NONE,
           MACH_PORT_NULL);
  /* SPEC §9.4: the proxy is gone; Metal drops this process's work */
  _exit(0);
}

static void *
watch_parent(void *arg) {
  pid_t ppid = (pid_t)(intptr_t)arg;
  int kq = kqueue();
  struct kevent ev;
  EV_SET(&ev, ppid, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, NULL);
  if (kevent(kq, &ev, 1, NULL, 0, NULL) == 0)
    kevent(kq, NULL, 0, &ev, 1, NULL);
  _exit(0);
}

static void *
heartbeat(void *arg) {
  (void)arg;
  /* starving this thread for 2 s reads as a dead daemon on the proxy side */
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  for (;;) {
    usleep(50000);
    if (ctl) {
      atomic_fetch_add_explicit(&ctl->daemon_heartbeat, 1, memory_order_relaxed);
      if (atomic_load_explicit(&ctl->dead, memory_order_relaxed) & 2u)
        _exit(0);
    }
  }
  return NULL;
}

int
main(int argc, char **argv) {
  const char *service = NULL;
  for (int i = 1; i + 1 < argc; i++)
    if (!strcmp(argv[i], "--service"))
      service = argv[++i];
  const char *st = getenv("VICTORY_METAL_SPLIT_SELFTEST");
  selftest_enabled = st && !strcmp(st, "1");
  if (!service) {
    LOG("usage: victorymetal-daemon --service <bootstrap name>");
    return 2;
  }
  int tr = 0;
  size_t n = sizeof tr;
  if (sysctlbyname("sysctl.proc_translated", &tr, &n, NULL, 0) == 0 && tr) {
    LOG("FATAL running translated: the daemon must be native arm64");
    return 3;
  }
  kern_return_t kr = bootstrap_look_up(bootstrap_port, service, &proxy_port);
  if (kr != KERN_SUCCESS)
    die("bootstrap_look_up", kr);
  if ((kr = mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &my_port)))
    die("control port", kr);
  if ((kr = mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &notify_port)))
    die("notify port", kr);
  mach_port_t prev = MACH_PORT_NULL;
  kr = mach_port_request_notification(mach_task_self(), proxy_port, MACH_NOTIFY_DEAD_NAME, 1, notify_port,
                                      MACH_MSG_TYPE_MAKE_SEND_ONCE, &prev);
  if (kr != KERN_SUCCESS)
    die("dead-name notification", kr);
  pthread_t t;
  pthread_create(&t, NULL, watch_dead_name, NULL);
  pthread_create(&t, NULL, watch_parent, (void *)(intptr_t)getppid());
  pthread_create(&t, NULL, heartbeat, NULL);

  sb_ctl_msg h;
  sb_ctl_init(&h, SB_CTL_HELLO);
  h.hdr.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MAKE_SEND) | MACH_MSGH_BITS_COMPLEX;
  h.hdr.msgh_remote_port = proxy_port;
  h.hdr.msgh_local_port = my_port;
  h.a[0] = getpid();
  h.a[1] = tr;
  h.a[2] = SB_UNIX_COUNT;
  h.a[3] = SB_HELLO_SELECTORS | (__wine_unix_call_funcs[VM_UNIX_NEW_COMPUTE_PSO_TG_CAP] ? SB_HELLO_SEL_178 : 0) |
           (__wine_unix_call_funcs[VM_UNIX_NEW_MESH_PSO_TG_CAP] ? SB_HELLO_SEL_179 : 0) |
           (vm_as_parse_mode(getenv("VICTORY_METAL_ASYNC_AS_ENCODE")) ? SB_HELLO_AS_STATUS : 0);
  kr = mach_msg(&h.hdr, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof h, 0, MACH_PORT_NULL, 5000, MACH_PORT_NULL);
  if (kr != KERN_SUCCESS)
    die("hello send", kr);
  ctl_loop();
  return 0;
}
