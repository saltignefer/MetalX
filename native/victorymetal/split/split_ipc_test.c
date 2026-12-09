/* split bridge IPC test without a GPU: an x86_64 host (Rosetta) with a stub
 * unix call table, linked with split_proxy.m, drives the real arm64
 * victorymetal-daemon with nil Metal receivers only (no device is created:
 * messages to nil return 0). Checks the table swap, daemon spawn, sync slots
 * (bypass + fenced), the ring across its wrap point, many threads at once,
 * Slice 2: a tagged NSString crossing as a table handle (no fence, getCString
 * and release work), a dropped drawable giving its image back, a nested pool
 * drain that leaves unrelated pools alone, VM_RemapPages mirrored into a
 * daemon wrap region, and kill -9 of the daemon (calls must fail within 1 s,
 * R9 / P2). Slice 3: a metal view keeping its daemon device, and MetalFX
 * (sel 150) descriptors and frames crossing with their handles. Slice 4:
 * currentAllocatedSize from the published reading (never stale), the
 * terminal status after waitUntilCompleted, and VM_PoolHeapNew contents
 * shown in the proxy over three daemon VM entries. Slice 5: VM_GpuProfile
 * (sel 171) caps, sample buffer, ring encodes, calibration, a resolve that
 * masks refused samples, a bounded resolve of an unfinished buffer; native
 * RT (165-167) caps, prepare with +1 crossings and the fenced retry, a ring
 * encode with done predicted, and their refusals. With
 * VICTORY_METAL_ASYNC_AS_ENCODE=1 or shadow in its environment (#5981, the
 * daemon inherits it), sel 167 carries a ticket and the queries read the
 * daemon's answers (selftest.sh --ipc runs all three).
 *
 * run: VICTORY_METAL_SPLIT_BRIDGE=1 VICTORY_METAL_SPLIT_SELFTEST=1
 *      VICTORY_METAL_SPLIT_DAEMON=<daemon> split_ipc_test */
#include "split_classes.h"
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "gpu_profile.h"
#include "pass.h"
#include "rt.h"
#include "as_async.h"

typedef int32_t NTSTATUS_T;
static NTSTATUS_T
stub(void *p) {
  (void)p;
  return 0x7777;
}
/* sel 172 as vm_unix.m's _VM_RemapPages: the proxy runs it, then mirrors */
struct remap_range {
  uint64_t dst, src, len;
};
struct remap_params {
  uint64_t ranges;
  uint32_t count, done;
  int32_t error;
  uint32_t pad;
};
static NTSTATUS_T
test_remap(void *args) {
  struct remap_params *p = args;
  const struct remap_range *r = (const struct remap_range *)(uintptr_t)p->ranges;
  p->done = 0;
  p->error = 0;
  for (uint32_t i = 0; i < p->count; i++) {
    mach_vm_address_t at = r[i].dst;
    kern_return_t kr;
    if (r[i].src) {
      vm_prot_t cur = 0, max = 0;
      kr = mach_vm_remap(mach_task_self(), &at, r[i].len, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(),
                         r[i].src, FALSE, &cur, &max, VM_INHERIT_SHARE);
    } else {
      kr = mach_vm_map(mach_task_self(), &at, r[i].len, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, MEMORY_OBJECT_NULL, 0,
                       FALSE, VM_PROT_NONE, VM_PROT_NONE, VM_INHERIT_NONE);
    }
    if (kr) {
      p->error = kr;
      return 0;
    }
    p->done = i + 1;
  }
  return 0;
}
/* sel 72 as CreateMetalViewFromHWND: a fake view and layer (no window) */
struct view_params {
  uint64_t hwnd, device, ret_view, ret_layer;
};
static NTSTATUS_T
test_view(void *args) {
  struct view_params *p = args;
  p->ret_view = 0x5170000;
  p->ret_layer = 0x5160000;
  return 0;
}
#define S8 &stub, &stub, &stub, &stub, &stub, &stub, &stub, &stub
#define S8_VIEW &test_view, &stub, &stub, &stub, &stub, &stub, &stub, &stub
const void *__wine_unix_call_funcs[SB_UNIX_COUNT] = {S8, S8, S8, S8, S8, S8, S8, S8, S8, S8_VIEW, S8, S8, S8, S8, S8, S8, S8, S8, S8, S8, S8,
                                           &stub, &stub, &stub, &stub, &test_remap, &stub, &stub, &stub};

/* proxy hooks (split_proxy.m, -DSB_IPC_TEST) */
int sb_test_tagged(uint64_t *h);
int sb_test_region_read(uint32_t rid, uint64_t off, uint64_t out[2]);
int sb_test_wrap(void *ptr, uint64_t len);
void sb_test_fake_swapchain(uint64_t layer);
int sb_test_pool_depth(void);
void sb_test_counters(uint64_t out[4]);
void sb_test_wrap_counters(uint64_t out[4]);
uint64_t sb_test_layer_device(uint64_t layer);
void sb_test_fx_counters(uint64_t out[3]);
int sb_test_object(uint64_t *h);
int sb_test_daemon_read(uint64_t a, uint64_t *v);
void sb_test_slice4_counters(uint64_t out[8]);
int sb_test_status_cached(uint64_t h);
int sb_test_pool_mapped(uint64_t va);
int sb_test_pool_export(uint64_t a, uint64_t len);
int sb_test_rt_counters(uint64_t out[5]);
int sb_test_pending_cb(uint64_t *h);
int sb_test_error_cb(uint64_t *h);
void sb_test_ring_sleep(uint64_t ms);
void sb_test_slice5_counters(uint64_t out[13]);

/* metalfx.h (sel 150) */
struct fx_call {
  uint32_t op, reserved;
  uint64_t object, command_buffer, params, result;
};
struct fx_temporal_frame {
  uint64_t color, depth, motion, exposure, reactive, output;
  uint32_t content_width, content_height, depth_reversed, reset;
  float jitter_x, jitter_y, motion_scale_x, motion_scale_y, pre_exposure;
  uint32_t reserved;
};
_Static_assert(sizeof(struct fx_temporal_frame) == 88, "temporal frame ABI");

/* the proxy references this (sel 72 metal view) only through the table */
typedef NTSTATUS_T (*fn)(void *);
#define CALL(sel, p) ((fn)__wine_unix_call_funcs[sel])(p)

struct obj_u64_ret {
  uint64_t handle, ret;
};
struct obj_u64_noret {
  uint64_t handle, arg;
};

static uint64_t
now(void) {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static int fails;
#define CHECK(c, ...)                                                                                                  \
  do {                                                                                                                 \
    if (!(c)) {                                                                                                        \
      fails++;                                                                                                         \
      printf("FAIL: " __VA_ARGS__);                                                                                    \
      printf("\n");                                                                                                    \
    }                                                                                                                  \
  } while (0)

static void *
worker(void *arg) {
  long id = (long)arg;
  for (int i = 0; i < 2000; i++) {
    struct obj_u64_noret s = {0, (uint64_t)i};
    if (CALL(103, &s)) /* ring: [nil signalValue:] */
      return (void *)1;
    if (i % 50 == 0) {
      struct obj_u64_ret q = {0, 99};
      if (CALL(i % 100 ? 3 : 6, &q) || q.ret != 0) /* sync bypass / fenced */
        return (void *)2;
    }
  }
  (void)id;
  return NULL;
}

int
main(void) {
  setvbuf(stdout, NULL, _IONBF, 0);
  int tr = 0;
  size_t n = sizeof tr;
  sysctlbyname("sysctl.proc_translated", &tr, &n, NULL, 0);
  printf("ipc test: pid %d translated=%d\n", getpid(), tr);
  CHECK(__wine_unix_call_funcs[3] != (const void *)&stub, "table not swapped (is VICTORY_METAL_SPLIT_BRIDGE=1 set?)");

  /* proxy-local: runs the original in process */
  struct obj_u64_ret os = {0, 0};
  CHECK(CALL(111, &os) == 0x7777, "PROXY_LOCAL did not reach the original");

  uint64_t t0 = now();
  struct obj_u64_ret q = {0, 99};
  NTSTATUS_T st = CALL(3, &q);
  printf("first sync call (spawn + setup + slot open): %.2f ms st=%#x ret=%llu\n", (now() - t0) / 1e6, st,
         (unsigned long long)q.ret);
  CHECK(st == 0 && q.ret == 0, "sync bypass");

  enum { N = 20000 };
  t0 = now();
  for (int i = 0; i < N; i++) {
    q.ret = 99;
    CALL(3, &q);
  }
  double sync_us = (now() - t0) / 1e3 / N;
  printf("sync bypass rtt: %.2f us/call\n", sync_us);

  /* ring past its 16 MiB wrap: 200k records of ~128 B */
  enum { R = 200000 };
  t0 = now();
  for (int i = 0; i < R; i++) {
    struct obj_u64_noret s = {0, (uint64_t)i};
    if (CALL(103, &s)) {
      CHECK(0, "ring call %d failed", i);
      break;
    }
  }
  double ring_us = (now() - t0) / 1e3 / R;
  t0 = now();
  q.ret = 99;
  st = CALL(6, &q); /* fenced: waits for all 200k records */
  printf("ring: %.3f us/record client; fenced drain of %d records: %.2f ms st=%#x\n", ring_us, R, (now() - t0) / 1e6, st);
  CHECK(st == 0 && q.ret == 0, "fenced sync after the ring");

  pthread_t th[24];
  for (long i = 0; i < 24; i++)
    pthread_create(&th[i], NULL, worker, (void *)i);
  int bad = 0;
  for (int i = 0; i < 24; i++) {
    void *r;
    pthread_join(th[i], &r);
    bad += r != NULL;
  }
  CHECK(!bad, "%d of 24 threads failed", bad);
  printf("24 threads x (2000 ring + 40 sync): %s\n", bad ? "FAIL" : "ok");

  /* r-opus slice1b #1: a tagged pointer (bit 63) crosses as a table handle */
  {
    uint64_t pool = 0; /* sel 10 params: {ret} */
    CALL(10, &pool);
    uint64_t c0[4], c1[4], h = 0;
    sb_test_counters(c0);
    NTSTATUS_T s1 = sb_test_tagged(&h);
    char buf[32] = {0};
    struct {
      uint64_t str, buffer_ptr, max_length, encoding; /* WMTStringEncoding : uint64_t */
      uint32_t ret, pad;
    } gc = {h, (uint64_t)(uintptr_t)buf, sizeof buf, 4 /* NSUTF8StringEncoding */, 0, 0};
    NTSTATUS_T s2 = CALL(8, &gc);
    struct {
      uint64_t str, encoding, ret;
    } ln = {h, 4, 0};
    NTSTATUS_T s3 = CALL(27, &ln);
    sb_test_counters(c1);
    printf("tagged NSString: handle %#llx getCString st=%#x ret=%u \"%s\" length st=%#x %llu, fenced +%llu, live %llu\n",
           (unsigned long long)h, s2, gc.ret, buf, s3, (unsigned long long)ln.ret, (unsigned long long)(c1[0] - c0[0]),
           (unsigned long long)c1[3]);
    CHECK(s1 == 0 && (h >> 62) == 3, "tagged pointer not bound to a table handle (h=%#llx st=%#x)", (unsigned long long)h, s1);
    CHECK(s2 == 0 && gc.ret == 1 && !strcmp(buf, "vm-tag"), "getCString on a tagged NSString");
    CHECK(s3 == 0 && ln.ret == 6, "lengthOfBytes on a tagged NSString");
    CHECK(c1[0] == c0[0], "a tagged handle made a call fenced");
    CHECK(c1[3] == 1, "daemon tagged entries %llu, want 1", (unsigned long long)c1[3]);
    CALL(1, &pool); /* drains: RELEASE of the table handle */
    struct obj_u64_ret f = {0, 99};
    CALL(6, &f); /* fenced on the last RELEASE */
    sb_test_counters(c1);
    CHECK(c1[3] == 0, "tagged entry not dropped by its RELEASE (live %llu)", (unsigned long long)c1[3]);
  }

  /* r-opus slice1b #6: a drawable released without a present frees its image */
  {
    const uint64_t layer = 0x5150000;
    sb_test_fake_swapchain(layer);
    uint64_t c0[4], c1[4];
    sb_test_counters(c0);
    t0 = now();
    int got = 0;
    for (int i = 0; i < 6; i++) {
      uint64_t pool = 0;
      CALL(10, &pool);
      struct obj_u64_ret d = {layer, 0};
      CALL(67, &d);
      got += d.ret != 0;
      CALL(1, &pool); /* dropped, never presented */
    }
    double ms = (now() - t0) / 1e6;
    sb_test_counters(c1);
    printf("6 dropped drawables: %d acquired in %.2f ms, %llu images given back\n", got, ms,
           (unsigned long long)(c1[1] - c0[1]));
    CHECK(got == 6 && ms < 500, "dropped drawables stall nextDrawable (%d of 6 in %.0f ms)", got, ms);
    CHECK(c1[1] - c0[1] == 6, "dropped drawables given back: %llu", (unsigned long long)(c1[1] - c0[1]));
    /* three held, the fourth waits out its 1 s and comes back nil */
    uint64_t pool = 0;
    CALL(10, &pool);
    int held = 0;
    for (int i = 0; i < 3; i++) {
      struct obj_u64_ret d = {layer, 0};
      CALL(67, &d);
      held += d.ret != 0;
    }
    struct obj_u64_ret d4 = {layer, 0};
    CALL(67, &d4);
    CHECK(held == 3 && d4.ret == 0, "three held drawables: fourth should be nil (held %d, fourth %#llx)", held,
          (unsigned long long)d4.ret);
    CALL(1, &pool);
    struct obj_u64_ret d5 = {layer, 0};
    CALL(67, &d5);
    CHECK(d5.ret != 0, "no drawable after the pool gave three back");
  }

  /* r-opus slice1b P2: draining a pool leaves outer and unrelated pools */
  {
    int base = sb_test_pool_depth();
    uint64_t p1 = 0, p2 = 0, p3 = 0;
    CALL(10, &p1);
    CALL(10, &p2);
    CALL(10, &p3);
    uint64_t bogus = (1ull << 62) | (1ull << 40) | 12345; /* a pool token nobody made */
    CALL(1, &bogus);
    CHECK(sb_test_pool_depth() == base + 3, "unknown pool token drained real pools");
    CALL(1, &p2); /* drains p3 and p2, not p1 */
    CHECK(sb_test_pool_depth() == base + 1, "nested drain depth %d, want %d", sb_test_pool_depth(), base + 1);
    CALL(1, &p2); /* already drained: nothing (and never reaches the daemon) */
    CHECK(sb_test_pool_depth() == base + 1, "second drain of a drained pool touched p1");
    CALL(1, &p1);
    CHECK(sb_test_pool_depth() == base, "outer pool");
    printf("pool drain: nested + unknown + repeated: %s\n", sb_test_pool_depth() == base ? "ok" : "FAIL");
  }

  /* r-opus slice1b #4: VM_RemapPages mirrored into a daemon wrap region */
  {
    const uint64_t P = 16384, L = 4 * P;
    mach_vm_address_t A = 0, B = 0;
    mach_vm_map(mach_task_self(), &A, L, P - 1, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0, FALSE,
                VM_PROT_READ | VM_PROT_WRITE, VM_PROT_ALL, VM_INHERIT_DEFAULT);
    mach_vm_map(mach_task_self(), &B, L, P - 1, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0, FALSE,
                VM_PROT_READ | VM_PROT_WRITE, VM_PROT_ALL, VM_INHERIT_DEFAULT);
    for (uint64_t o = 0; o < L; o += 8) {
      *(uint64_t *)(uintptr_t)(A + o) = 0xAAAA000000000000ull | o;
      *(uint64_t *)(uintptr_t)(B + o) = 0xBBBB000000000000ull | o;
    }
    int rid = sb_test_wrap((void *)(uintptr_t)A, L);
    CHECK(rid >= 0, "test wrap region");
    uint64_t r0[2] = {0}, r1[2] = {0}, r2[2] = {0}, r3[2] = {0};
    sb_test_region_read((uint32_t)rid, P + 8, r0);
    struct remap_range rg[2] = {{A + P, B + P, P}, {A + 2 * P, 0, P}};
    struct remap_params rp = {(uint64_t)(uintptr_t)rg, 2, 0, 0, 0};
    uint64_t c0[4], c1[4];
    sb_test_counters(c0);
    CALL(172, &rp);
    sb_test_counters(c1);
    sb_test_region_read((uint32_t)rid, P + 8, r1);
    *(volatile uint64_t *)(uintptr_t)(A + P + 8) = 0x1234567890ull; /* shared with B now, and with the daemon */
    sb_test_region_read((uint32_t)rid, P + 8, r2);
    sb_test_region_read((uint32_t)rid, 2 * P, r3);
    uint64_t r4[2] = {0};
    sb_test_region_read((uint32_t)rid, 8, r4);
    printf("remap mirror: before %#llx after %#llx write-through %#llx (B %#llx), no-access prot %llu, untouched %#llx, "
           "mirrored %llu\n",
           (unsigned long long)r0[0], (unsigned long long)r1[0], (unsigned long long)r2[0],
           (unsigned long long)*(uint64_t *)(uintptr_t)(B + P + 8), (unsigned long long)r3[1], (unsigned long long)r4[0],
           (unsigned long long)(c1[2] - c0[2]));
    CHECK(rp.done == 2, "local remap done %u error %d", rp.done, rp.error);
    CHECK(r0[0] == (0xAAAA000000000000ull | (P + 8)), "daemon wrap before remap");
    CHECK(r1[0] == (0xBBBB000000000000ull | (P + 8)), "daemon wrap still shows the old page after remap");
    CHECK(r2[0] == 0x1234567890ull, "daemon wrap does not share the remapped page");
    CHECK(r3[1] == 0, "no-access range readable in the daemon (prot %llu)", (unsigned long long)r3[1]);
    CHECK(r4[0] == (0xAAAA000000000000ull | 8), "untouched page changed");
    CHECK(c1[2] - c0[2] == 2, "mirrored pieces %llu, want 2", (unsigned long long)(c1[2] - c0[2]));
  }

  /* split-bridge-s2-smoke: one guest buffer over three VM entries (Wine's
   * VM_RemapPages leaves them); one memory entry stops at the first */
  {
    const uint64_t P = 16384, L = 4 * P;
    for (int hole = 0; hole < 2; hole++) {
      mach_vm_address_t A = 0;
      mach_vm_map(mach_task_self(), &A, 3 * L, P - 1, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0, FALSE, VM_PROT_NONE,
                  VM_PROT_ALL, VM_INHERIT_DEFAULT);
      for (uint64_t i = 0; i < 3; i++) {
        /* a named object each: adjacent anonymous memory could coalesce */
        memory_object_size_t sz = L;
        mach_port_t e = MACH_PORT_NULL;
        mach_vm_address_t at = A + i * L;
        kern_return_t kr = mach_make_memory_entry_64(mach_task_self(), &sz, 0,
                                                     MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE, &e, MACH_PORT_NULL);
        if (!kr)
          kr = mach_vm_map(mach_task_self(), &at, L, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, e, 0, FALSE,
                           VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_DEFAULT);
        mach_port_deallocate(mach_task_self(), e);
        CHECK(!kr && at == A + i * L, "piece %llu map kr=%d", (unsigned long long)i, kr);
        for (uint64_t o = 0; o < L; o += 8)
          *(uint64_t *)(uintptr_t)(at + o) = ((0xC1ull + i) << 56) | o;
      }
      if (hole)
        mach_vm_protect(mach_task_self(), A + L, L, FALSE, VM_PROT_NONE);
      memory_object_size_t one = 3 * L;
      mach_port_t e1 = MACH_PORT_NULL;
      kern_return_t k1 =
          mach_make_memory_entry_64(mach_task_self(), &one, A, VM_PROT_READ | VM_PROT_WRITE, &e1, MACH_PORT_NULL);
      if (e1)
        mach_port_deallocate(mach_task_self(), e1);
      CHECK(k1 || one < 3 * L, "one memory entry covered all three pieces: the test proves nothing");
      uint64_t w0[4], w1[4];
      sb_test_wrap_counters(w0);
      int rid = sb_test_wrap((void *)(uintptr_t)A, 3 * L);
      sb_test_wrap_counters(w1);
      CHECK(rid >= 0, "multi-entry wrap refused (hole %d)", hole);
      CHECK(w1[1] == w0[1], "wrap_refused %llu", (unsigned long long)(w1[1] - w0[1]));
      CHECK(w1[2] - w0[2] == 1, "wrap_pieced %llu, want 1", (unsigned long long)(w1[2] - w0[2]));
      CHECK(w1[3] - w0[3] == (uint64_t)hole, "wrap_holes %llu, want %d", (unsigned long long)(w1[3] - w0[3]), hole);
      uint64_t got[3][2] = {{0}}, tail[3][2] = {{0}};
      if (rid >= 0) {
        for (uint64_t i = 0; i < 3; i++)
          if (!(hole && i == 1))
            *(volatile uint64_t *)(uintptr_t)(A + i * L + 8) = 0xD1ull + i; /* after the wrap: shared? */
        for (uint64_t i = 0; i < 3; i++) {
          sb_test_region_read((uint32_t)rid, i * L + 8, got[i]);
          sb_test_region_read((uint32_t)rid, i * L + L - 8, tail[i]);
        }
      }
      printf("multi-entry wrap%s: one entry %#llx of %#llx, region %d, pieces %#llx/%#llx/%#llx, tails %#llx/%#llx/%#llx, "
             "middle prot %llu\n",
             hole ? " (no-access middle)" : "", (unsigned long long)one, (unsigned long long)(3 * L), rid,
             (unsigned long long)got[0][0], (unsigned long long)got[1][0], (unsigned long long)got[2][0],
             (unsigned long long)tail[0][0], (unsigned long long)tail[1][0], (unsigned long long)tail[2][0],
             (unsigned long long)got[1][1]);
      for (uint64_t i = 0; rid >= 0 && i < 3; i++) {
        if (hole && i == 1) {
          CHECK(got[1][1] == 0, "no-access middle readable in the daemon (prot %llu)", (unsigned long long)got[1][1]);
          continue;
        }
        CHECK(got[i][0] == 0xD1ull + i, "piece %llu write after the wrap: daemon reads %#llx", (unsigned long long)i,
              (unsigned long long)got[i][0]);
        CHECK(tail[i][0] == (((0xC1ull + i) << 56) | (L - 8)), "piece %llu pattern: daemon reads %#llx",
              (unsigned long long)i, (unsigned long long)tail[i][0]);
      }
    }
  }

  /* Slice 3: CreateMetalViewFromHWND keeps the daemon device for its layer */
  {
    struct view_params v = {0x1234, 0xD1CE0000, 0, 0};
    NTSTATUS_T s = CALL(72, &v);
    uint64_t d = sb_test_layer_device(v.ret_layer);
    printf("metal view: st=%#x layer %#llx keeps device %#llx\n", s, (unsigned long long)v.ret_layer,
           (unsigned long long)d);
    CHECK(s == 0 && v.ret_layer == 0x5160000 && d == 0xD1CE0000, "layer device not kept (%#llx)", (unsigned long long)d);
  }

  /* Slice 3: MetalFX (sel 150) crosses: descriptor and frame copied with their
   * handles, nil receivers answer 0, an encode with a command buffer is fenced,
   * a proxy token inside the frame is refused, a client handle inside it is
   * translated by the daemon */
  {
    uint64_t c0[4], c1[4], f0[3], f1[3];
    sb_test_counters(c0);
    sb_test_fx_counters(f0);
    uint32_t desc[12] = {64, 64, 128, 128, 115, 115, 252, 105, 0, 0, 0, 0}; /* vm_fx_temporal_desc */
    struct fx_call cr = {0, 0, 0, 0, (uint64_t)(uintptr_t)desc, 77};
    NTSTATUS_T s1 = CALL(150, &cr); /* CREATE_TEMPORAL on a nil device */
    CHECK(s1 == 0 && cr.result == 0 && cr.params == (uint64_t)(uintptr_t)desc,
          "create on nil device: st=%#x result=%#llx params restored=%d", s1, (unsigned long long)cr.result,
          cr.params == (uint64_t)(uintptr_t)desc);
    struct fx_call cr2 = {6, 0, 0, 0, (uint64_t)(uintptr_t)desc, 77}; /* CREATE_TEMPORAL2: 56 B, desc is 48 + 8 */
    uint32_t desc2[14] = {64, 64, 128, 128, 115, 115, 252, 105, 0, 0, 0, 0, 1, 0};
    cr2.params = (uint64_t)(uintptr_t)desc2;
    CHECK(CALL(150, &cr2) == 0 && cr2.result == 0, "create temporal2 on nil device");
    struct fx_temporal_frame fr = {0};
    fr.content_width = fr.content_height = 64;
    fr.pre_exposure = 1.0f;
    struct fx_call en = {3, 0, 0, 0, (uint64_t)(uintptr_t)&fr, 77};
    NTSTATUS_T s2 = CALL(150, &en); /* validation encode: no command buffer, not fenced */
    sb_test_counters(c1);
    CHECK(s2 == 0 && en.result == 0, "nil validation encode: st=%#x result=%llu", s2, (unsigned long long)en.result);
    CHECK(c1[0] == c0[0], "MetalFX create/validate fenced (+%llu)", (unsigned long long)(c1[0] - c0[0]));
    uint64_t pool = 0;
    CALL(10, &pool); /* a proxy token */
    fr.output = pool;
    NTSTATUS_T s3 = CALL(150, &en);
    sb_test_fx_counters(f1);
    CHECK(s3 != 0 && f1[0] == f0[0] + 1, "proxy token in the frame not refused (st=%#x local_in_call +%llu)", s3,
          (unsigned long long)(f1[0] - f0[0]));
    CALL(1, &pool);
    fr.output = (1ull << 63) | 0x7ffff0; /* a client handle the daemon never bound */
    en.command_buffer = (1ull << 63) | 0x7ffff1;
    sb_test_counters(c0);
    NTSTATUS_T s4 = CALL(150, &en);
    sb_test_counters(c1);
    sb_test_fx_counters(f1);
    printf("MetalFX: create st=%#x, validate st=%#x, token refused st=%#x, unknown client handles st=%#x fenced +%llu, "
           "sel 150 sync %llu, chain_violations +%llu\n",
           s1, s2, s3, s4, (unsigned long long)(c1[0] - c0[0]), (unsigned long long)(f1[2] - f0[2]),
           (unsigned long long)(f1[1] - f0[1]));
    CHECK(s4 == (NTSTATUS_T)0xC0000008 && fr.output == ((1ull << 63) | 0x7ffff0),
          "client handles in the frame: st=%#x (want invalid handle), output restored=%d", s4,
          fr.output == ((1ull << 63) | 0x7ffff0));
    CHECK(c1[0] == c0[0] + 1, "encode with a command buffer not fenced");
    CHECK(f1[1] == f0[1] && f1[2] - f0[2] == 4, "sel 150: chain_violations +%llu, sync %llu (want 4)",
          (unsigned long long)(f1[1] - f0[1]), (unsigned long long)(f1[2] - f0[2]));
  }

  /* Slice 4: currentAllocatedSize (sel 6) answered from the daemon's published
   * reading when it is current; never stale across a creation or a release.
   * The test object's reading is live test objects x 64 KiB. */
  {
    uint64_t c0[8], c1[8], dev = 0;
    sb_test_slice4_counters(c0);
    CHECK(sb_test_object(&dev) == 0 && dev, "test object");
    uint64_t live = 1, stale = 0, hits0, objs[48] = {0};
    struct obj_u64_ret a = {dev, 0};
    CHECK(CALL(6, &a) == 0 && a.ret == live << 16, "first reading %#llx", (unsigned long long)a.ret);
    uint64_t c_mid[8];
    for (int i = 0; i < 4; i++) {
      a.ret = 0;
      CALL(6, &a);
      stale += a.ret != live << 16;
    }
    sb_test_slice4_counters(c_mid);
    hits0 = c_mid[1] - c0[1];
    for (int i = 0; i < 48; i++) {
      CHECK(sb_test_object(&objs[i]) == 0 && objs[i], "test object %d", i);
      live++;
      a.ret = 0;
      CALL(6, &a); /* right after the creation's reply */
      stale += a.ret != live << 16;
      if (i % 3 == 0)
        usleep(500); /* let the sampler publish */
      a.ret = 0;
      CALL(6, &a);
      stale += a.ret != live << 16;
    }
    for (int i = 0; i < 48; i++) {
      CALL(1, &objs[i]); /* RELEASE by ring */
      live--;
      a.ret = 0;
      CALL(6, &a);
      stale += a.ret != live << 16;
      if (i % 3 == 0)
        usleep(500);
      a.ret = 0;
      CALL(6, &a);
      stale += a.ret != live << 16;
    }
    sb_test_slice4_counters(c1);
    printf("currentAllocatedSize: %llu readings, %llu cached (%llu quiet), %llu stale, creations +%llu, samples +%llu\n",
           (unsigned long long)(c1[0] - c0[0]), (unsigned long long)(c1[1] - c0[1]), (unsigned long long)hits0,
           (unsigned long long)stale, (unsigned long long)(c1[2] - c0[2]), (unsigned long long)(c1[3] - c0[3]));
    CHECK(!stale, "%llu stale currentAllocatedSize readings", (unsigned long long)stale);
    CHECK(hits0 >= 1, "no cached reading with nothing changing (%llu of 4)", (unsigned long long)hits0);
    CHECK(c1[1] - c0[1] > hits0, "no cached reading after the sampler published");
    CHECK(c1[2] - c0[2] >= 49, "creations counted %llu, want >= 49", (unsigned long long)(c1[2] - c0[2]));
    CHECK(c1[3] > c0[3], "the daemon sampler never published a reading");

    /* waitUntilCompleted (sel 13) brings the terminal status; status (sel 14)
     * right after it makes no round trip, until the handle's final release */
    uint64_t cb = 0;
    CHECK(sb_test_object(&cb) == 0 && cb, "test command buffer");
    sb_test_slice4_counters(c0);
    struct obj_u64_noret wq = {cb, 0};
    NTSTATUS_T sw = CALL(13, &wq);
    struct obj_u64_ret sq = {cb, 0};
    NTSTATUS_T ss = CALL(14, &sq);
    sb_test_slice4_counters(c1);
    struct obj_u64_noret wn = {0, 0};
    CALL(13, &wn); /* nil: status 0 is not terminal, not kept */
    struct obj_u64_ret sn = {0, 9};
    CALL(14, &sn);
    uint64_t c2[8];
    sb_test_slice4_counters(c2);
    int kept = sb_test_status_cached(cb);
    CALL(1, &cb);
    int after = sb_test_status_cached(cb);
    printf("cb status after wait: st=%#x/%#x status %llu, cached +%llu, sel 14 sync +%llu; nil cb sync +%llu; "
           "kept %d, after release %d\n",
           sw, ss, (unsigned long long)sq.ret, (unsigned long long)(c1[4] - c0[4]), (unsigned long long)(c1[7] - c0[7]),
           (unsigned long long)(c2[7] - c1[7]), kept, after);
    CHECK(sw == 0 && ss == 0 && sq.ret == 4, "status after wait: %llu (want Completed 4)", (unsigned long long)sq.ret);
    CHECK(c1[4] - c0[4] == 1 && c1[7] == c0[7], "status after wait made a round trip");
    CHECK(sn.ret == 0 && c2[7] - c1[7] == 1 && c2[4] == c1[4], "nil cb status served from the cache");
    CHECK(kept && !after, "status cache entry not dropped at the final release");

    /* VM_PoolHeapNew (sel 169): a nil device gives the daemon's reason and no heap */
    sb_test_slice4_counters(c0);
    uint64_t np[11] = {0, 1 << 20}; /* struct vm_pool_heap_params, 88 B */
    NTSTATUS_T sp = CALL(169, np);
    sb_test_slice4_counters(c1);
    CHECK(sp == 0 && np[10] == 1 && !np[2] && !np[3] && c1[5] == c0[5],
          "nil device pool heap: st=%#x status %llu heap %#llx", sp, (unsigned long long)np[10], (unsigned long long)np[2]);

    /* the test device: heap and buffer cross, the daemon contents (three VM
     * entries) are shown in the proxy in three pieces, both ways, and through
     * a VM_RemapPages alias as xmem does; released with the buffer */
    const uint64_t L = 4 * 16384, PL = 2 * L, PLEN = 3 * PL;
    uint64_t pp[11] = {dev, PLEN};
    sp = CALL(169, pp);
    sb_test_slice4_counters(c2);
    uint64_t contents = pp[4], daemon_va = pp[5];
    int pattern_ok = 1;
    if (!sp && !pp[10] && contents)
      for (uint64_t i = 0; i < 3; i++) {
        pattern_ok &= *(volatile uint64_t *)(uintptr_t)(contents + i * PL + 8) == (((0xE1ull + i) << 56) | 8);
        pattern_ok &= *(volatile uint64_t *)(uintptr_t)(contents + i * PL + PL - 8) == (((0xE1ull + i) << 56) | (PL - 8));
      }
    uint64_t back[3] = {0}, via_alias = 0;
    mach_vm_address_t alias = 0;
    if (!sp && !pp[10] && contents) {
      for (uint64_t i = 0; i < 3; i++) {
        *(volatile uint64_t *)(uintptr_t)(contents + i * PL + 16) = 0xFEED00ull + i;
        sb_test_daemon_read(daemon_va + i * PL + 16, &back[i]);
      }
      mach_vm_map(mach_task_self(), &alias, PLEN, 0xffff, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0, FALSE,
                  VM_PROT_READ | VM_PROT_WRITE, VM_PROT_ALL, VM_INHERIT_DEFAULT);
      struct remap_range rg = {alias, contents, PLEN};
      struct remap_params rp = {(uint64_t)(uintptr_t)&rg, 1, 0, 0, 0};
      CALL(172, &rp);
      *(volatile uint64_t *)(uintptr_t)(alias + PL + 24) = 0xA11A5ull;
      sb_test_daemon_read(daemon_va + PL + 24, &via_alias);
    }
    int mapped = sb_test_pool_mapped(contents);
    int bad_export = sb_test_pool_export(daemon_va + PLEN, 16384); /* past the range: refused */
    CALL(1, &pp[3]);
    int unmapped = !sb_test_pool_mapped(contents);
    CALL(1, &pp[2]);
    /* dev stays: the daemon sampler keeps asking it, as it keeps the MTLDevice */
    printf("pool heap: st=%#x status %llu heap %#llx buffer %#llx contents %#llx (daemon %#llx) pieces +%llu made +%llu, "
           "pattern %s, proxy writes seen %#llx/%#llx/%#llx, via alias %#llx, outside export kr=%d, unmapped %d\n",
           sp, (unsigned long long)pp[10], (unsigned long long)pp[2], (unsigned long long)pp[3],
           (unsigned long long)contents, (unsigned long long)daemon_va, (unsigned long long)(c2[6] - c1[6]),
           (unsigned long long)(c2[5] - c1[5]), pattern_ok ? "ok" : "BAD", (unsigned long long)back[0],
           (unsigned long long)back[1], (unsigned long long)back[2], (unsigned long long)via_alias, bad_export, unmapped);
    CHECK(sp == 0 && pp[10] == 0 && pp[2] && pp[3] && contents && !(contents & 0xffff), "pool heap not made");
    CHECK(c2[5] - c1[5] == 1 && c2[6] - c1[6] == 3, "pool made +%llu pieces +%llu (want 1, 3)",
          (unsigned long long)(c2[5] - c1[5]), (unsigned long long)(c2[6] - c1[6]));
    CHECK(pattern_ok, "daemon pattern not seen through the proxy mapping");
    CHECK(back[0] == 0xFEED00 && back[1] == 0xFEED01 && back[2] == 0xFEED02, "proxy writes not seen by the daemon");
    CHECK(via_alias == 0xA11A5, "write through a VM_RemapPages alias not seen by the daemon");
    CHECK(mapped && unmapped, "pool mapping kept %d, dropped at the buffer release %d", mapped, unmapped);
    CHECK(bad_export != 0, "export outside a pool range accepted");
    if (alias)
      mach_vm_deallocate(mach_task_self(), alias, PLEN);
  }

  /* Slice 5: VM_GpuProfile (sel 171) end to end on daemon test objects:
   * caps (nil device answered unusable, test device stage + timestamp set),
   * a +1 sample buffer, three passes encoded as ordered sync calls that
   * answer what the daemon made (P1-2: blit refused sampling by the test
   * rule answers ret 0; a pass refused both encoders answers encoder 0),
   * calibration, a fenced resolve that masks the refused pass's stale
   * samples, a second resolve of the same use (consumed: nothing), an
   * errored command buffer (P2-4: nothing, and its samples never leak into
   * the buffer's next use), a resolve of a command buffer still on the GPU
   * (bounded, nothing read), a resolve behind a wedged executor (P2-3:
   * ST_IO_TIMEOUT within the deadline, the slot reusable), refusals, and
   * the table entry leaving with the buffer (P2-5) */
  {
    uint64_t c0[13], c1[13], c2[13], f0[3], f1[3], k0[4], k1[4], r0[5], r1[5], dev = 0, cb = 0, pcb = 0, ecb = 0;
    CHECK(sb_test_object(&dev) == 0 && dev, "gp test device");
    CHECK(sb_test_object(&cb) == 0 && cb, "gp test command buffer");
    struct vm_gpu_profile_caps caps;
    memset(&caps, 0xee, sizeof caps);
    struct vm_gpu_profile_params gp = {.op = VM_GPU_PROFILE_CAPS, .out = (uint64_t)(uintptr_t)&caps, .out_len = sizeof caps};
    NTSTATUS_T s_nil = CALL(171, &gp);
    int nil_ok = s_nil == 0 && gp.ret == 1 && caps.abi_version == VM_GPU_PROFILE_ABI && caps.sampling == 0 &&
                 gp.out == (uint64_t)(uintptr_t)&caps;
    memset(&caps, 0, sizeof caps);
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_CAPS, .object = dev, .out = (uint64_t)(uintptr_t)&caps,
                                        .out_len = sizeof caps};
    NTSTATUS_T s_caps = CALL(171, &gp);
    uint32_t want = VM_GPU_PROFILE_AT_STAGE | VM_GPU_PROFILE_TIMESTAMP_SET;
    printf("gpu profile caps: nil st=%#x %s; test device st=%#x ret %llu abi %u sampling %#x sets %u\n", s_nil,
           nil_ok ? "unusable (ok)" : "BAD", s_caps, (unsigned long long)gp.ret, caps.abi_version, caps.sampling,
           caps.counter_sets);
    CHECK(nil_ok, "gp caps of a nil device: st=%#x ret %llu sampling %#x", s_nil, (unsigned long long)gp.ret, caps.sampling);
    CHECK(s_caps == 0 && gp.ret == 1 && caps.abi_version == VM_GPU_PROFILE_ABI && caps.sampling == want &&
              caps.counter_sets == 1,
          "gp caps of the test device");

    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_NEW_BUFFER, .count = 64};
    NTSTATUS_T s_nb0 = CALL(171, &gp);
    uint64_t nilbuf = gp.ret;
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_NEW_BUFFER, .object = dev, .count = 64};
    NTSTATUS_T s_nb = CALL(171, &gp);
    uint64_t buf = gp.ret;
    CHECK(s_nb0 == 0 && nilbuf == 0, "gp sample buffer from a nil device %#llx", (unsigned long long)nilbuf);
    CHECK(s_nb == 0 && buf && !(buf >> 62), "gp sample buffer not made (st=%#x %#llx)", s_nb, (unsigned long long)buf);

    sb_test_slice5_counters(c0);
    const char lbl[] = "gp pass";
    struct vm_encode_pass_params pc = {.cmdbuf = cb, .info = 1, .label = (uint64_t)(uintptr_t)lbl, .label_length = 7};
    struct vm_encode_pass_params pb = {.cmdbuf = cb}, pr = {.cmdbuf = cb}, pk = {.cmdbuf = cb, .encoder = 0x77};
    struct vm_gpu_profile_params ec = {.op = VM_GPU_PROFILE_ENCODE, .kind = VM_ENCODE_OP_COMPUTE, .object = buf,
                                       .pass = (uint64_t)(uintptr_t)&pc, .base = 0};
    struct vm_gpu_profile_params eb = {.op = VM_GPU_PROFILE_ENCODE, .kind = VM_ENCODE_OP_BLIT, .object = buf,
                                       .pass = (uint64_t)(uintptr_t)&pb, .base = 2};
    struct vm_gpu_profile_params er = {.op = VM_GPU_PROFILE_ENCODE, .kind = VM_ENCODE_OP_RENDER, .object = buf,
                                       .pass = (uint64_t)(uintptr_t)&pr, .base = 4};
    struct vm_gpu_profile_params ek = {.op = VM_GPU_PROFILE_ENCODE, .kind = 9, .object = buf,
                                       .pass = (uint64_t)(uintptr_t)&pk, .base = 8};
    struct vm_gpu_profile_params e0 = {.op = VM_GPU_PROFILE_ENCODE, .kind = VM_ENCODE_OP_COMPUTE, .object = buf};
    NTSTATUS_T s_ec = CALL(171, &ec), s_eb = CALL(171, &eb), s_er = CALL(171, &er), s_ek = CALL(171, &ek),
               s_e0 = CALL(171, &e0);
    sb_test_slice5_counters(c1);
    printf("gpu profile encode: st %#x/%#x/%#x ret %llu/%llu/%llu encoders %#llx/%#llx/%#llx; ring +%llu, sync +%llu (ordered acks); "
           "unknown kind ret %llu encoder %#llx, no pass ret %llu\n",
           s_ec, s_eb, s_er, (unsigned long long)ec.ret, (unsigned long long)eb.ret, (unsigned long long)er.ret,
           (unsigned long long)pc.encoder, (unsigned long long)pb.encoder, (unsigned long long)pr.encoder,
           (unsigned long long)(c1[9] - c0[9]), (unsigned long long)(c1[8] - c0[8]), (unsigned long long)ek.ret,
           (unsigned long long)pk.encoder, (unsigned long long)e0.ret);
    CHECK(!s_ec && !s_eb && !s_er && ec.ret == 1 && eb.ret == 0 && er.ret == 1 && pc.encoder && pb.encoder && pr.encoder,
          "gp encodes: the daemon's answers (want ret 1/0/1, three encoders)");
    CHECK(c1[0] - c0[0] == 3 && c1[9] == c0[9] && c1[8] - c0[8] == 3,
          "gp encodes: %llu encodes, %llu ring records, %llu round trips (want 3, 0, 3)", (unsigned long long)(c1[0] - c0[0]),
          (unsigned long long)(c1[9] - c0[9]), (unsigned long long)(c1[8] - c0[8]));
    CHECK(!s_ek && ek.ret == 0 && pk.encoder == 0x77 && !s_e0 && e0.ret == 0, "gp encode of an unknown kind or no pass");

    struct vm_gpu_profile_calibration cal = {0};
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_CALIBRATE, .object = dev, .out = (uint64_t)(uintptr_t)&cal,
                                        .out_len = sizeof cal};
    NTSTATUS_T s_cal = CALL(171, &gp);
    CHECK(s_cal == 0 && gp.ret == 1 && cal.cpu_ns == 111 && cal.gpu_ticks == 222 && cal.uptime_ns,
          "gp calibration st=%#x ret %llu cpu %llu gpu %llu", s_cal, (unsigned long long)gp.ret,
          (unsigned long long)cal.cpu_ns, (unsigned long long)cal.gpu_ticks);

    uint64_t out[2 + 8];
    for (int i = 0; i < 10; i++)
      out[i] = UINT64_MAX; /* as the Rust caller fills it */
    sb_test_counters(k0);
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_RESOLVE, .object = buf, .pass = cb, .base = 0, .count = 8,
                                        .out = (uint64_t)(uintptr_t)out, .out_len = sizeof out};
    NTSTATUS_T s_res = CALL(171, &gp);
    sb_test_slice5_counters(c2);
    sb_test_counters(k1);
    static const uint64_t want_s[8] = {1000, 1001, UINT64_MAX, UINT64_MAX, 1004, 1005, 1006, 1007};
    int samples_ok = 1;
    for (int i = 0; i < 8; i++)
      samples_ok &= out[2 + i] == want_s[i];
    printf("gpu profile resolve: st=%#x ret %llu gpu %llu..%llu samples %llu %llu %#llx %#llx %llu .. %llu; unsampled +%llu "
           "masked +%llu fenced +%llu\n",
           s_res, (unsigned long long)gp.ret, (unsigned long long)out[0], (unsigned long long)out[1],
           (unsigned long long)out[2], (unsigned long long)out[3], (unsigned long long)out[4], (unsigned long long)out[5],
           (unsigned long long)out[6], (unsigned long long)out[9], (unsigned long long)(c2[2] - c0[2]),
           (unsigned long long)(c2[3] - c1[3]), (unsigned long long)(k1[0] - k0[0]));
    CHECK(s_res == 0 && gp.ret == 8 && out[0] == 1500000000ull && out[1] == 2500000000ull, "gp resolve times");
    CHECK(samples_ok, "gp resolve samples (the refused blit's stale 0x5757 must read MTLCounterErrorValue)");
    CHECK(c2[2] - c0[2] == 1 && c2[3] - c1[3] == 2 && k1[0] - k0[0] == 1,
          "gp unsampled +%llu masked +%llu fenced +%llu (want 1, 2, 1)", (unsigned long long)(c2[2] - c0[2]),
          (unsigned long long)(c2[3] - c1[3]), (unsigned long long)(k1[0] - k0[0]));

    /* the same use resolved again: its samples were consumed, so every one
     * reads MTLCounterErrorValue (the pooled buffer's next use starts clean) */
    for (int i = 0; i < 10; i++)
      out[i] = UINT64_MAX;
    sb_test_slice5_counters(c0);
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_RESOLVE, .object = buf, .pass = cb, .base = 0, .count = 8,
                                        .out = (uint64_t)(uintptr_t)out, .out_len = sizeof out};
    NTSTATUS_T s_again = CALL(171, &gp);
    sb_test_slice5_counters(c1);
    int all_err = 1;
    for (int i = 0; i < 8; i++)
      all_err &= out[2 + i] == UINT64_MAX;
    printf("gpu profile resolve of a consumed use: st=%#x ret %llu all ERR %d masked +%llu\n", s_again,
           (unsigned long long)gp.ret, all_err, (unsigned long long)(c1[3] - c0[3]));
    CHECK(s_again == 0 && all_err && c1[3] - c0[3] == 8, "gp resolve of a consumed use must read nothing (masked +%llu, want 8)",
          (unsigned long long)(c1[3] - c0[3]));

    /* P1-2: a pass Metal refuses both encoders answers encoder 0 (the PE
     * side then never counts on its fence update) */
    struct vm_encode_pass_params pz = {.cmdbuf = cb, .info = 0xDEAD};
    struct vm_gpu_profile_params ez = {.op = VM_GPU_PROFILE_ENCODE, .kind = VM_ENCODE_OP_COMPUTE, .object = buf,
                                       .pass = (uint64_t)(uintptr_t)&pz, .base = 12};
    sb_test_slice5_counters(c0);
    NTSTATUS_T s_ez = CALL(171, &ez);
    sb_test_slice5_counters(c1);
    printf("gpu profile encode refused by Metal: st=%#x ret %llu encoder %#llx unsampled +%llu\n", s_ez,
           (unsigned long long)ez.ret, (unsigned long long)pz.encoder, (unsigned long long)(c1[2] - c0[2]));
    CHECK(s_ez == 0 && ez.ret == 0 && pz.encoder == 0 && c1[2] - c0[2] == 1,
          "gp encode refused by Metal must answer encoder 0 (st=%#x encoder %#llx)", s_ez, (unsigned long long)pz.encoder);

    /* P2-4: an errored command buffer reads nothing, and the samples its
     * pass set up never read as the buffer's next use */
    CHECK(sb_test_error_cb(&ecb) == 0 && ecb, "error test command buffer");
    struct vm_encode_pass_params pe = {.cmdbuf = ecb};
    struct vm_gpu_profile_params ee = {.op = VM_GPU_PROFILE_ENCODE, .kind = VM_ENCODE_OP_COMPUTE, .object = buf,
                                       .pass = (uint64_t)(uintptr_t)&pe, .base = 16};
    NTSTATUS_T s_ee = CALL(171, &ee);
    uint64_t eout[2 + 2] = {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
    sb_test_slice5_counters(c0);
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_RESOLVE, .object = buf, .pass = ecb, .base = 16, .count = 2,
                                        .out = (uint64_t)(uintptr_t)eout, .out_len = sizeof eout};
    NTSTATUS_T s_er2 = CALL(171, &gp);
    uint64_t eret = gp.ret;
    sb_test_slice5_counters(c1);
    uint64_t nout[2 + 2] = {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_RESOLVE, .object = buf, .pass = cb, .base = 16, .count = 2,
                                        .out = (uint64_t)(uintptr_t)nout, .out_len = sizeof nout};
    NTSTATUS_T s_next = CALL(171, &gp);
    printf("gpu profile errored buffer: encode st=%#x ret %llu; resolve st=%#x ret %llu times %llu/%llu samples %#llx %#llx "
           "unresolved +%llu; next use samples %#llx %#llx\n",
           s_ee, (unsigned long long)ee.ret, s_er2, (unsigned long long)eret, (unsigned long long)eout[0],
           (unsigned long long)eout[1], (unsigned long long)eout[2], (unsigned long long)eout[3],
           (unsigned long long)(c1[4] - c0[4]), (unsigned long long)nout[2], (unsigned long long)nout[3]);
    CHECK(s_ee == 0 && ee.ret == 1 && s_er2 == 0 && eret == 0 && eout[0] == 0 && eout[1] == 0 && eout[2] == UINT64_MAX &&
              eout[3] == UINT64_MAX && c1[4] - c0[4] == 1,
          "gp resolve of an errored command buffer must read nothing");
    CHECK(s_next == 0 && nout[2] == UINT64_MAX && nout[3] == UINT64_MAX,
          "gp: an errored use's samples (%#llx %#llx) read in the buffer's next use", (unsigned long long)nout[2],
          (unsigned long long)nout[3]);

    /* P2-3: a resolve behind a wedged executor (a ring record that sleeps
     * 2.6 s, heartbeat alive) is answered ST_IO_TIMEOUT by the daemon's 2 s
     * fence deadline, not run; that is an answer, so the daemon stays up
     * (no bounded retirement) and the slot serves the next call. Only a
     * published call unanswered past the proxy's 5 s deadline retires the
     * daemon, which would end this session, so it is not exercised here. */
    for (int i = 0; i < 10; i++)
      out[i] = UINT64_MAX;
    sb_test_slice5_counters(c0);
    sb_test_ring_sleep(2600);
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_RESOLVE, .object = buf, .pass = cb, .base = 0, .count = 8,
                                        .out = (uint64_t)(uintptr_t)out, .out_len = sizeof out};
    t0 = now();
    NTSTATUS_T s_wedge = CALL(171, &gp);
    double wedge_ms = (now() - t0) / 1e6;
    sb_test_slice5_counters(c1);
    memset(&caps, 0, sizeof caps);
    struct vm_gpu_profile_params gc = {.op = VM_GPU_PROFILE_CAPS, .object = dev, .out = (uint64_t)(uintptr_t)&caps,
                                       .out_len = sizeof caps};
    NTSTATUS_T s_after = CALL(171, &gc);
    struct obj_u64_ret wd = {0, 0};
    CALL(16, &wd); /* fenced, unbounded: the sleeping record ends */
    printf("gpu profile resolve behind a wedged executor: st=%#x ret %llu after %.0f ms, fence_timeouts +%llu, "
           "daemon retired +%llu; next call st=%#x\n",
           s_wedge, (unsigned long long)gp.ret, wedge_ms, (unsigned long long)(c1[10] - c0[10]),
           (unsigned long long)(c1[11] - c0[11]), s_after);
    CHECK(s_wedge == (NTSTATUS_T)0xC00000B5 && gp.ret == 0 && out[0] == UINT64_MAX && out[2] == UINT64_MAX &&
              wedge_ms >= 1900 && wedge_ms < 2600 && c1[10] - c0[10] == 1 && c1[11] == c0[11] && s_after == 0 &&
              gc.ret == 1,
          "gp resolve behind a wedged executor: st=%#x after %.0f ms", s_wedge, wedge_ms);

    /* a command buffer that never finishes: bounded, nothing read */
    CHECK(sb_test_pending_cb(&pcb) == 0 && pcb, "pending test command buffer");
    for (int i = 0; i < 10; i++)
      out[i] = UINT64_MAX;
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_RESOLVE, .object = buf, .pass = pcb, .base = 0, .count = 8,
                                        .out = (uint64_t)(uintptr_t)out, .out_len = sizeof out};
    sb_test_slice5_counters(c0);
    t0 = now();
    NTSTATUS_T s_pend = CALL(171, &gp);
    double pend_ms = (now() - t0) / 1e6;
    sb_test_slice5_counters(c1);
    printf("gpu profile resolve of a Scheduled buffer: st=%#x ret %llu after %.1f ms, unresolved +%llu\n", s_pend,
           (unsigned long long)gp.ret, pend_ms, (unsigned long long)(c1[4] - c0[4]));
    CHECK(s_pend == 0 && gp.ret == 0 && out[0] == 0 && out[1] == 0 && out[2] == UINT64_MAX && c1[4] - c0[4] == 1 &&
              pend_ms >= 90 && pend_ms < 1000,
          "gp resolve of an unfinished buffer");

    /* refusals: a proxy token never reaches the daemon; the encode is not
     * sent, so the PE side would encode the plain pass */
    sb_test_fx_counters(f0);
    struct vm_encode_pass_params pl = {.cmdbuf = (1ull << 62) | 5};
    struct vm_gpu_profile_params el = {.op = VM_GPU_PROFILE_ENCODE, .kind = VM_ENCODE_OP_COMPUTE, .object = buf,
                                       .pass = (uint64_t)(uintptr_t)&pl};
    NTSTATUS_T s_loc = CALL(171, &el);
    gp = (struct vm_gpu_profile_params){.op = VM_GPU_PROFILE_CAPS, .object = (1ull << 62) | 6,
                                        .out = (uint64_t)(uintptr_t)&caps, .out_len = sizeof caps};
    NTSTATUS_T s_locc = CALL(171, &gp);
    sb_test_fx_counters(f1);
    CHECK(s_loc != 0 && pl.encoder == 0 && el.ret == 0 && s_locc != 0 && f1[0] - f0[0] == 2,
          "gp proxy token not refused (st=%#x/%#x local_in_call +%llu)", s_loc, s_locc, (unsigned long long)(f1[0] - f0[0]));

    /* buffer and command buffers go back through the ring */
    struct obj_u64_ret dr = {0, 0};
    CALL(16, &dr); /* fenced: drain */
    sb_test_rt_counters(r0);
    CALL(1, &buf);
    CALL(1, &pcb);
    CALL(1, &ecb);
    CALL(1, &cb);
    CALL(16, &dr);
    sb_test_rt_counters(r1);
    printf("gpu profile release: live %llu -> %llu, sample table %llu -> %llu\n", (unsigned long long)r0[3],
           (unsigned long long)r1[3], (unsigned long long)r0[4], (unsigned long long)r1[4]);
    CHECK(r0[3] - r1[3] == 4, "gp objects not released: live %llu -> %llu", (unsigned long long)r0[3],
          (unsigned long long)r1[3]);
    CHECK(r0[4] >= 1 && r0[4] - r1[4] == 1, "gp sample table entry kept after the final release: %llu -> %llu",
          (unsigned long long)r0[4], (unsigned long long)r1[4]);
  }

  /* Slice 5: native RT (sel 165-167) on daemon test objects: caps of a nil
   * device (no RT, answered), sizes only, a heap batch whose +1 structures
   * cross (a bad item stops it; the fenced retry of the rest makes none), an
   * encode as an ordered sync call (P1-1) with only the statically valid
   * ops sent and done the daemon's own, a short encode where the daemon
   * did fewer than the proxy sent, and the error paths */
  {
    uint64_t c0[13], c1[13], k0[4], k1[4], r0[5], r1[5], r2[5], f0[3], f1[3];
    uint64_t dev = 0, heap = 0, cb = 0, vb = 0, scratch = 0, fence = 0;
    CHECK(sb_test_object(&dev) == 0 && sb_test_object(&heap) == 0 && sb_test_object(&cb) == 0 &&
              sb_test_object(&vb) == 0 && sb_test_object(&scratch) == 0 && sb_test_object(&fence) == 0,
          "rt test objects");
    struct vm_rt_caps_params rc = {0};
    NTSTATUS_T s_caps = CALL(165, &rc);
    printf("rt caps (nil device): st=%#x abi %u rt %u align %llu heap align %llu row major %u\n", s_caps, rc.abi_version,
           rc.supports_raytracing, (unsigned long long)rc.buffer_offset_alignment,
           (unsigned long long)rc.heap_as_alignment, rc.row_major_instances);
    CHECK(s_caps == 0 && rc.abi_version == VM_RT_ABI_VERSION && rc.supports_raytracing == 0 &&
              rc.buffer_offset_alignment == 256 && rc.heap_as_alignment == 0,
          "rt caps of a nil device");

    /* sizes only (nil device, no heap): nothing made, the client's pointers back */
    struct vm_rt_geometry g0 = {.vertex_stride = 12, .vertex_format = 30 /* Float3 */, .triangle_count = 1};
    struct vm_rt_prepare_item si[2] = {
        {.kind = VM_RT_BLAS_TRIANGLES, .count = 1, .geometries = (uint64_t)(uintptr_t)&g0},
        {.kind = VM_RT_TLAS_INDIRECT, .usage = VM_RT_USAGE_FAST_BUILD, .count = 4},
    };
    struct vm_rt_prepare_params sp = {.items = (uint64_t)(uintptr_t)si, .count = 2};
    NTSTATUS_T s_sz = CALL(166, &sp);
    CHECK(s_sz == 0 && sp.made == 0 && !si[0].out_as && !si[1].out_as && si[0].geometries == (uint64_t)(uintptr_t)&g0 &&
              sp.items == (uint64_t)(uintptr_t)si,
          "rt sizes only: st=%#x made %u", s_sz, sp.made);

    /* a test heap: three made, a bad kind stops the batch, the retry of the
     * rest (fenced) makes none */
    struct vm_rt_geometry g[3] = {
        {.vertex_buffer = vb, .vertex_stride = 12, .vertex_format = 30, .triangle_count = 3},
        {.vertex_buffer = vb, .vertex_stride = 12, .vertex_format = 30, .triangle_count = 5},
        {.vertex_buffer = vb, .vertex_stride = 24, .triangle_count = 7},
    };
    struct vm_rt_prepare_item it[5] = {
        {.kind = VM_RT_BLAS_TRIANGLES, .count = 2, .geometries = (uint64_t)(uintptr_t)&g[0]},
        {.kind = VM_RT_TLAS_INDIRECT, .count = 4},
        {.kind = VM_RT_BLAS_BOXES, .count = 1, .geometries = (uint64_t)(uintptr_t)&g[2]},
        {.kind = 0, .count = 1, .geometries = (uint64_t)(uintptr_t)&g[0]},
        {.kind = VM_RT_BLAS_TRIANGLES, .count = 1, .geometries = (uint64_t)(uintptr_t)&g[1]},
    };
    struct vm_rt_prepare_params pp = {.device = dev, .heap = heap, .items = (uint64_t)(uintptr_t)it, .count = 5};
    struct obj_u64_ret dr = {0, 0};
    CALL(16, &dr);
    sb_test_rt_counters(r0);
    sb_test_slice5_counters(c0);
    sb_test_counters(k0);
    NTSTATUS_T s_pp = CALL(166, &pp);
    sb_test_counters(k1);
    sb_test_slice5_counters(c1);
    sb_test_rt_counters(r1);
    printf("rt prepare (test heap): st=%#x made %u as %#llx/%#llx/%#llx/%#llx ids %#llx..%#llx retry +%llu fenced +%llu "
           "tris +%llu objs +%llu live +%llu\n",
           s_pp, pp.made, (unsigned long long)it[0].out_as, (unsigned long long)it[1].out_as,
           (unsigned long long)it[2].out_as, (unsigned long long)it[3].out_as, (unsigned long long)it[0].out_resource_id,
           (unsigned long long)it[2].out_resource_id, (unsigned long long)(c1[7] - c0[7]),
           (unsigned long long)(k1[0] - k0[0]), (unsigned long long)(r1[1] - r0[1]), (unsigned long long)(r1[2] - r0[2]),
           (unsigned long long)(r1[3] - r0[3]));
    CHECK(s_pp == 0 && pp.made == 3 && it[0].out_as && it[1].out_as && it[2].out_as && !it[3].out_as && !it[4].out_as &&
              it[0].out_resource_id == 0xA5000 && it[2].out_resource_id == 0xA5002 && it[1].out_size == 4096,
          "rt prepare outputs");
    CHECK(it[0].geometries == (uint64_t)(uintptr_t)&g[0] && it[2].geometries == (uint64_t)(uintptr_t)&g[2] &&
              pp.items == (uint64_t)(uintptr_t)it,
          "rt prepare: client pointers not restored");
    CHECK(c1[7] - c0[7] == 1 && k1[0] - k0[0] == 1, "rt prepare retry +%llu fenced +%llu (want 1, 1)",
          (unsigned long long)(c1[7] - c0[7]), (unsigned long long)(k1[0] - k0[0]));
    CHECK(r1[1] - r0[1] == 15 && r1[2] - r0[2] == 3 && r1[3] - r0[3] == 3,
          "rt prepare in the daemon: tris +%llu objs +%llu live +%llu (want 15, 3, 3)", (unsigned long long)(r1[1] - r0[1]),
          (unsigned long long)(r1[2] - r0[2]), (unsigned long long)(r1[3] - r0[3]));

    /* encode: ops 0-3 pass encode_op's checks, op 4 (copy without a source) does not */
    struct vm_rt_op ops[6] = {
        {.type = VM_RT_OP_BUILD_BLAS, .count = 2, .dst = it[0].out_as, .desc = (uint64_t)(uintptr_t)&g[0], .scratch = scratch},
        {.type = VM_RT_OP_BUILD_TLAS, .count = 4, .dst = it[1].out_as, .desc = vb, .scratch = scratch},
        {.type = VM_RT_OP_SPLIT},
        {.type = VM_RT_OP_COPY, .dst = it[2].out_as, .src = it[0].out_as},
        {.type = VM_RT_OP_COPY, .dst = it[2].out_as},
        {.type = VM_RT_OP_BUILD_BLAS, .count = 1, .dst = it[0].out_as, .desc = (uint64_t)(uintptr_t)&g[1], .scratch = scratch},
    };
    uint64_t uses[2] = {vb, scratch};
    const char rlbl[] = "rt test";
    struct vm_rt_encode_params ep = {.cmdbuf = cb, .ops = (uint64_t)(uintptr_t)ops, .count = 6,
                                     .uses = (uint64_t)(uintptr_t)uses, .use_count = 2, .fence = fence,
                                     .label = (uint64_t)(uintptr_t)rlbl};
    /* #5981: this run's VICTORY_METAL_ASYNC_AS_ENCODE; `1` makes the
     * encodes ring records, checked below instead of the sync ones */
    uint32_t as_env = vm_as_parse_mode(getenv("VICTORY_METAL_ASYNC_AS_ENCODE"));
    struct vm_rt_encode_params ep0 = ep;
    sb_test_slice5_counters(c0);
    sb_test_counters(k0);
    NTSTATUS_T s_ep = CALL(167, &ep);
    sb_test_counters(k1);
    sb_test_slice5_counters(c1);
    CALL(16, &dr);
    sb_test_rt_counters(r2);
    printf("rt encode: st=%#x done %u of 6, ring +%llu, fenced sync +%llu, cut +%llu; daemon ops +%llu tris +%llu objs +%llu\n",
           s_ep, ep.done, (unsigned long long)(c1[9] - c0[9]), (unsigned long long)(k1[0] - k0[0]),
           (unsigned long long)(c1[6] - c0[6]), (unsigned long long)(r2[0] - r1[0]), (unsigned long long)(r2[1] - r1[1]),
           (unsigned long long)(r2[2] - r1[2]));
    CHECK(as_env == VM_AS_ASYNC ||
              (s_ep == 0 && ep.done == 4 && c1[9] == c0[9] && k1[0] - k0[0] == 1 && c1[5] - c0[5] == 4 &&
               c1[6] - c0[6] == 1),
          "rt encode as an ordered sync call");
    CHECK(as_env != VM_AS_ASYNC || (s_ep == 0 && ep.done == 4 && c1[9] - c0[9] == 1 && k1[0] == k0[0]),
          "#5981 1: rt encode as a ring record with the proxy's prefix: done %u ring +%llu fenced +%llu", ep.done,
          (unsigned long long)(c1[9] - c0[9]), (unsigned long long)(k1[0] - k0[0]));
    CHECK(as_env ? (vm_as_ticket_of(ep.pad) != 0 && vm_as_mode_of(ep.pad) == as_env) : ep.pad == 0,
          "#5981: the encode's pad %#x (mode %u)", ep.pad, as_env);
    CHECK(r2[0] - r1[0] == 4 && r2[1] - r1[1] == 8 && r2[2] - r1[2] == 7,
          "rt encode in the daemon: ops +%llu tris +%llu objs +%llu (want 4, 8, 7)", (unsigned long long)(r2[0] - r1[0]),
          (unsigned long long)(r2[1] - r1[1]), (unsigned long long)(r2[2] - r1[2]));

    /* P1-1: a short encode. The proxy's static checks pass all three ops,
     * the daemon (Metal) stops after the first: done is the daemon's 1,
     * never the predicted 3, so Rust publishes no resource ID past it */
    struct vm_rt_op sops[3] = {
        {.type = VM_RT_OP_BUILD_BLAS, .count = 1, .dst = it[0].out_as, .desc = (uint64_t)(uintptr_t)&g[1], .scratch = scratch},
        {.type = VM_RT_OP_COPY_COMPACT, .dst = it[2].out_as, .src = it[2].out_as},
        {.type = VM_RT_OP_COPY, .dst = it[2].out_as, .src = it[0].out_as},
    };
    struct vm_rt_encode_params sh = {.cmdbuf = cb, .ops = (uint64_t)(uintptr_t)sops, .count = 3, .fence = fence};
    sb_test_slice5_counters(c0);
    NTSTATUS_T s_sh = CALL(167, &sh);
    if (as_env == VM_AS_ASYNC)
      CALL(16, &dr); /* the ring record ran before rt_short is read */
    sb_test_slice5_counters(c1);
    sb_test_rt_counters(r1);
    printf("rt encode short: st=%#x done %u of 3 (daemon), rt_short +%llu, cut +%llu, ring +%llu\n", s_sh, sh.done,
           (unsigned long long)(c1[12] - c0[12]), (unsigned long long)(c1[6] - c0[6]), (unsigned long long)(c1[9] - c0[9]));
    CHECK(as_env == VM_AS_ASYNC ||
              (s_sh == 0 && sh.done == 1 && c1[12] - c0[12] == 2 && c1[6] - c0[6] == 1 && c1[5] - c0[5] == 1 &&
               c1[9] == c0[9]),
          "rt short encode: done %u (want the daemon's 1, not the predicted 3), rt_short +%llu", sh.done,
          (unsigned long long)(c1[12] - c0[12]));

    /* #5981 with the switch set: each ticket's query reads the daemon's
     * answer for that pass alone. `1` returned the proxy's prefix (4 of
     * the first, all 3 of the short one); the answers say 4 and 1 (failed),
     * and the PE side keeps only those. Shadow returned them already. */
    if (as_env) {
      CHECK(as_env != VM_AS_ASYNC || (s_sh == 0 && sh.done == 3 && c1[12] - c0[12] == 2 && c1[9] - c0[9] == 1),
            "#5981 1: the short pass as a ring record: done %u (the prediction) rt_short +%llu", sh.done,
            (unsigned long long)(c1[12] - c0[12]));
      uint32_t want[2][2] = {{4, VM_AS_ANSWER | VM_AS_READY}, {1, VM_AS_ANSWER | VM_AS_READY | VM_AS_FAILED}};
      uint32_t pads[2] = {ep.pad, sh.pad};
      for (int k = 1; k >= 0; k--) { /* the older ticket after the newer one */
        struct vm_rt_encode_params q = {.pad = vm_as_pad(vm_as_ticket_of(pads[k]), VM_AS_QUERY)};
        uint64_t tq = now();
        NTSTATUS_T s_q = CALL(167, &q);
        uint64_t waited = now() - tq;
        CHECK(s_q == 0 && q.done == want[k][0] && q.pad == want[k][1] && waited < 500000000ull,
              "#5981 query %d: st %#x done %u pad %#x (want %u %#x) in %llu ns", k, s_q, q.done, q.pad, want[k][0],
              want[k][1], (unsigned long long)waited);
      }
      /* a query without the switch's ticket is no encode and no answer */
      struct vm_rt_encode_params q0 = {.pad = vm_as_pad(0, VM_AS_QUERY)};
      CHECK(CALL(167, &q0) == 0 && q0.pad == 0 && q0.done == 0, "#5981 ticket 0: pad %#x", q0.pad);
      /* the base encode left as it was: a second pass gets a new ticket */
      struct vm_rt_encode_params again = ep0;
      CHECK(CALL(167, &again) == 0 && vm_as_ticket_of(again.pad) != vm_as_ticket_of(ep.pad),
            "#5981: tickets repeat (%#x after %#x)", again.pad, ep.pad);
      CALL(16, &dr);
    }

    /* errors: no command buffer, a first op that cannot be encoded (split
     * without a fence), a proxy token among the uses, an oversized batch */
    struct vm_rt_encode_params e1 = ep, e2 = ep, e3 = ep;
    e1.cmdbuf = 0;
    e2.ops = (uint64_t)(uintptr_t)&ops[2];
    e2.count = 1;
    e2.fence = 0;
    uint64_t bad_uses[2] = {vb, (1ull << 62) | 9};
    e3.uses = (uint64_t)(uintptr_t)bad_uses;
    sb_test_slice5_counters(c0);
    sb_test_fx_counters(f0);
    NTSTATUS_T s1 = CALL(167, &e1), s2 = CALL(167, &e2), s3 = CALL(167, &e3);
    struct vm_rt_prepare_params big = {.device = dev, .heap = heap, .items = (uint64_t)(uintptr_t)it, .count = 1u << 20};
    NTSTATUS_T s4 = CALL(166, &big);
    sb_test_fx_counters(f1);
    sb_test_slice5_counters(c1);
    CHECK(s1 == 0 && e1.done == 0 && s2 == 0 && e2.done == 0 && s3 != 0 && e3.done == 0 && s4 != 0 && big.made == 0 &&
              c1[9] == c0[9] && f1[0] - f0[0] == 1,
          "rt error paths: st %#x/%#x/%#x/%#x done %u/%u/%u ring +%llu", s1, s2, s3, s4, e1.done, e2.done, e3.done,
          (unsigned long long)(c1[9] - c0[9]));

    /* the structures and test objects go back through the ring */
    for (int i = 0; i < 3; i++)
      CALL(1, &it[i].out_as);
    CALL(16, &dr);
    sb_test_rt_counters(r2);
    CHECK(r1[3] - r2[3] == 3, "rt structures not released: live %llu -> %llu", (unsigned long long)r1[3],
          (unsigned long long)r2[3]);
    uint64_t objs[6] = {dev, heap, cb, vb, scratch, fence};
    for (int i = 0; i < 6; i++)
      CALL(1, &objs[i]);
  }

  /* NOT implemented selectors fail without IPC */
  CHECK(CALL(54, &q) == (NTSTATUS_T)0xC0000002, "NOTIMPL selector");

  /* P2: kill -9 the daemon; calls must come back failed within 1 s */
  char cmd[128];
  snprintf(cmd, sizeof cmd, "pgrep -P %d victorymetal-daemon", getpid());
  FILE *f = popen(cmd, "r");
  int dpid = 0;
  if (f) {
    if (fscanf(f, "%d", &dpid) != 1)
      dpid = 0;
    pclose(f);
  }
  CHECK(dpid > 0, "daemon pid not found");
  if (dpid > 0) {
    kill(dpid, SIGKILL);
    t0 = now();
    NTSTATUS_T s2 = 0;
    for (int i = 0; i < 1000; i++) {
      q.ret = 99;
      s2 = CALL(3, &q);
      if (s2)
        break;
    }
    double ms = (now() - t0) / 1e6;
    printf("kill -9 daemon %d: calls fail after %.3f ms (st=%#x)\n", dpid, ms, s2);
    CHECK(s2 != 0 && ms < 1000, "calls after the daemon died");
    struct obj_u64_noret s = {0, 1};
    CHECK(CALL(103, &s) != 0, "ring call after the daemon died");
    /* Slice 5: a profiled pass after the daemon died is not sent: failed,
     * no encoder, so the PE side encodes (and fails) the plain pass once */
    struct vm_encode_pass_params dp = {.cmdbuf = 0x1000};
    struct vm_gpu_profile_params de = {.op = VM_GPU_PROFILE_ENCODE, .kind = VM_ENCODE_OP_COMPUTE, .object = 0x2000,
                                       .pass = (uint64_t)(uintptr_t)&dp};
    NTSTATUS_T s5 = CALL(171, &de);
    CHECK(s5 != 0 && dp.encoder == 0 && de.ret == 0, "profiled pass after the daemon died: st=%#x encoder %#llx", s5,
          (unsigned long long)dp.encoder);
    struct vm_rt_caps_params dc = {0};
    CHECK(CALL(165, &dc) != 0, "rt caps after the daemon died");
  }
  printf("split_ipc_test: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
