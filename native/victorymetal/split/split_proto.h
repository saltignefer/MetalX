/* victorymetal split bridge (SPEC d-split-bridge, VICTORY_METAL_SPLIT_BRIDGE, on by default):
 * the protocol shared by the x86_64 proxy (inside victorymetal.so, under
 * Rosetta) and the arm64 victorymetal-daemon. Every type has one layout on
 * both arches (LP64, little endian); the unixlib params structs cross as raw
 * bytes for the same reason.
 *
 * Transport:
 *  - control: Mach messages to the daemon's control port (setup, slot open,
 *    slot growth, region maps, swapchains); each carries a send-once reply.
 *  - ring: one ordered byte ring of records (ASYNC_RING calls, releases),
 *    many producers under one proxy lock, one daemon executor.
 *  - sync slots: one per proxy thread (up to SB_SLOTS), each served by its own
 *    daemon thread (r-opus P1-3), so a blocking wait never queues another
 *    thread's call.
 *  - every wait on either side is bounded (100 ms) and re-checks `dead` (R9). */
#pragma once
#include <mach/mach.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#define SB_VERSION 4
#define SB_SLOTS 32
#define SB_RING_BYTES (16u << 20)
#define SB_SLOT_BYTES0 (1u << 20) /* first slot buffer; grows by SB_CTL_SLOT_GROW */
#define SB_PAGE 16384u            /* arm64 page: NoCopy and region granularity */
#define SB_REGIONS 65536u
#define SB_SWAPCHAINS 8u
#define SB_SWAP_IMAGES 3u
#define SB_WAIT_MS 100u           /* R9: one bounded wait */
#define SB_SPIN_NS 50000u         /* hybrid wake: spin this long before sleeping */

/* Handle spaces, by bits 63 and 62:
 *  00  a daemon object, crossing as its daemon pointer;
 *  10  a client handle: an object the ring creates later (command buffers,
 *      fallback encoders), bound in the daemon table when its record runs.
 *      Never inside a wmtcmd chain (P1-2); a call carrying one is fenced (R3);
 *  11  a daemon table handle for an arm64 ObjC tagged pointer (bit 63 set,
 *      e.g. a short NSString). The daemon binds it before the value crosses,
 *      so the raw pointer never reaches the proxy; no fence needed;
 *  01  a proxy-local token (autorelease pools, NSStrings, drawables): never
 *      leaves the proxy. */
#define SB_CLIENT_BIT (1ull << 63)
#define SB_LOCAL_BIT (1ull << 62)
#define SB_TAGGED_BITS (SB_CLIENT_BIT | SB_LOCAL_BIT)
#define SB_IS_CLIENT(h) (((h) & SB_TAGGED_BITS) == SB_CLIENT_BIT)
#define SB_IS_TAGGED(h) (((h) & SB_TAGGED_BITS) == SB_TAGGED_BITS)
#define SB_IS_LOCAL(h) (((h) & SB_TAGGED_BITS) == SB_LOCAL_BIT)
/* daemon side: an IN handle the table translates (client or tagged) */
#define SB_IN_TABLE(h) (((h) & SB_CLIENT_BIT) != 0)

#define SB_LINE_ALIGN _Alignas(128)

enum sb_slot_state { SB_SLOT_IDLE = 0, SB_SLOT_REQ = 1, SB_SLOT_DONE = 2 };

struct sb_slot {
  SB_LINE_ALIGN _Atomic uint32_t state;
  _Atomic uint32_t daemon_sleeping; /* Dekker flag for req_sem */
  _Atomic uint32_t proxy_sleeping;  /* Dekker flag for rep_sem */
  uint32_t open;
  _Atomic uint64_t wait_fence; /* daemon: the ring position its thread waits for, 0 = none */
  uint64_t buf_bytes;
  uint64_t calls;
};

struct sb_present {
  _Atomic uint64_t done_ctr; /* bumped by the daemon completion handler */
  _Atomic uint32_t done_image;
  uint32_t pad;
  _Atomic uint64_t img_done[SB_SWAP_IMAGES]; /* completions per image */
};

struct sb_ctl {
  SB_LINE_ALIGN uint32_t magic;
  uint32_t version;
  uint64_t ring_bytes;
  SB_LINE_ALIGN _Atomic uint64_t appended; /* proxy: release-store after the record copy (R4) */
  SB_LINE_ALIGN _Atomic uint64_t executed; /* daemon: release-store after the record ran */
  SB_LINE_ALIGN _Atomic uint32_t exec_sleeping;
  _Atomic uint32_t prod_waiting;
  _Atomic uint32_t fence_waiters; /* daemon sync threads parked on a fence */
  SB_LINE_ALIGN _Atomic uint64_t daemon_heartbeat;
  _Atomic uint64_t proxy_heartbeat;
  _Atomic uint32_t dead; /* bit 0: daemon dead, bit 1: proxy dead */
  SB_LINE_ALIGN _Atomic uint64_t exec_busy_ns; /* daemon wall inside records (S1-5; union-of-workers span when parallel CB is active) */
  _Atomic uint64_t exec_records;
  _Atomic uint64_t exec_errors;
  _Atomic uint64_t regions_freed;
  _Atomic uint64_t tagged_live;  /* daemon table entries for tagged pointers */
  _Atomic uint64_t remap_ranges; /* VM_RemapPages pieces mirrored into wrap regions */
  _Atomic uint64_t remap_errors;
  /* Slice 5, daemon side of VM_GpuProfile (sel 171) and native RT (165-167) */
  _Atomic uint64_t gp_unsampled;  /* ENCODEs the daemon made without sampling (refused or no encoder) */
  _Atomic uint64_t gp_masked;     /* resolved samples replaced by MTLCounterErrorValue (never written) */
  _Atomic uint64_t gp_unresolved; /* RESOLVEs of a command buffer not Completed (still on the GPU, or Error): nothing read */
  _Atomic uint64_t gp_untracked;  /* NEW_BUFFERs refused: the daemon sample-buffer table was full */
  _Atomic uint64_t rt_short;      /* acceleration structure ops the proxy sent but Metal did not encode (done < count) */
  _Atomic uint64_t fence_timeouts; /* SB_MSG_BOUNDED calls answered ST_IO_TIMEOUT: the ring never reached their fence */
  /* MTLDevice.currentAllocatedSize, published by the daemon (seqlock: odd
   * while written) so the proxy answers sel 6 without a round trip when the
   * reading is still current: taken with every RELEASE record up to
   * alloc_exec executed and after creation number alloc_gen. */
  SB_LINE_ALIGN _Atomic uint64_t alloc_seq;
  _Atomic uint64_t alloc_device;
  _Atomic uint64_t alloc_value;
  _Atomic uint64_t alloc_exec;
  _Atomic uint64_t alloc_gen;
  _Atomic uint64_t alloc_samples; /* readings the sampler thread took */
  /* daemon: sync calls that may create (an OUT +1 handle, a NoCopy buffer,
   * fences), counted before the reply */
  SB_LINE_ALIGN _Atomic uint64_t create_done;
  struct sb_slot slot[SB_SLOTS];
  struct sb_present present[SB_SWAPCHAINS];
  /* Bit per region: set by the daemon NoCopy deallocator (R8: no waiting),
   * test-and-cleared by the proxy before it reuses the region (r-opus P1-5a). */
  SB_LINE_ALIGN _Atomic uint64_t region_free[SB_REGIONS / 64];
  /* VICTORY_METAL_ASYNC_AS_ENCODE (as_async.h): the daemon's answer to each
   * sel 167 pass carrying a ticket, by ticket % VM_AS_SLOTS. Written only
   * with the switch set; inside the ctl page the base already maps. */
  SB_LINE_ALIGN _Atomic uint64_t as_status[64];
};

#define SB_MAGIC 0x53424331u /* "SBC1" */

/* ----------------------------------------------------------------- records */

enum sb_rec_kind { SB_REC_PAD = 0, SB_REC_CALL = 1 };

struct sb_rec {
  uint32_t bytes; /* whole record, 16-aligned */
  uint16_t kind;
  uint16_t flags;
  uint64_t seq;
};
_Static_assert(sizeof(struct sb_rec) == 16, "record header");

/* A marshalled call (ring record payload, or a sync slot buffer).
 * Layout: header | blobs (params first) | fix[] | hfix[].
 * Offsets are from the header start. */
struct sb_msg {
  uint32_t op;       /* selector (< 256) or SB_OP_* */
  uint32_t flags;    /* SB_MSG_* */
  uint32_t bytes;    /* whole message */
  uint32_t params;   /* offset of the params blob */
  uint32_t params_len;
  uint32_t nfix;
  uint32_t fix_off;
  uint32_t nhfix;
  uint32_t hfix_off;
  int32_t status;    /* out: NTSTATUS of the call */
  uint64_t fence;    /* SYNC_FENCED: ring position to wait for */
  uint64_t aux[4];   /* op-specific scalars */
};
_Static_assert(sizeof(struct sb_msg) == 80, "msg header");

#define SB_MSG_FENCED 1u
#define SB_MSG_RETRIED 2u
/* Slice 5 (P2-3): a sync call with a deadline. The daemon waits at most
 * SB_BOUNDED_FENCE_NS for the ring to reach the fence; past it the call is
 * not run and is answered ST_IO_TIMEOUT. The proxy gives the whole call
 * (slot, publication, answer) at most SB_BOUNDED_REPLY_NS from its start;
 * a call published and unanswered past it retires the daemon (what it may
 * still run is never overtaken by a later ring record). */
#define SB_MSG_BOUNDED 4u
#define SB_BOUNDED_FENCE_NS 2000000000ull
#define SB_BOUNDED_REPLY_NS (SB_BOUNDED_FENCE_NS + 3000000000ull)

/* Pointer fix: the 8-byte field at field_off points at blob_off..+blob_len. */
struct sb_fix {
  uint32_t field_off;
  uint32_t blob_off;
  uint32_t blob_len;
  uint32_t dir; /* SB_IN, SB_OUT, SB_INOUT */
};
#define SB_IN 1u
#define SB_OUT 2u
#define SB_INOUT 3u

/* Handle field. IN: may hold a client handle the daemon translates.
 * OUT_*: an object the call returns; the daemon adds the +1 that the
 * crossing owns (r-opus P1-4) unless the call already returned +1. */
struct sb_hfix {
  uint32_t field_off;
  uint32_t kind;
};
enum sb_hkind {
  SB_H_IN = 1,
  SB_H_OUT_PLUS1 = 2,
  SB_H_OUT_AUTORELEASED = 3,
  SB_H_OUT_BORROWED = 4,
  SB_H_BIND_CLIENT = 5,       /* OUT autoreleased object bound to the client handle in msg aux[0] */
  SB_H_BIND_CLIENT_PLUS1 = 6, /* same for a +1 object */
};

/* Ops beyond the unix selectors. */
enum sb_op {
  SB_OP_BASE = 0x1000,
  SB_OP_RELEASE,        /* aux0 handle, aux1 n: release n times (P1-4); client handle: drop binding */
  SB_OP_RETAIN,         /* aux0 handle: pass-through for handles the proxy never saw */
  SB_OP_NEW_FENCES,     /* aux0 device, aux1 n; out blob: n handles (+1 each) (P1-2) */
  SB_OP_NEWBUF_REGION,  /* aux0 device, aux1 region, aux2 offset, aux3 len; params: WMTBufferInfo */
  SB_OP_SET_LABEL,      /* aux0 encoder or cb; params: UTF-8 bytes (P2-3) */
  SB_OP_PRESENT,        /* aux0 cmdbuf, aux1 swapchain, aux2 image, aux3 after_ns (0: none) */
  SB_OP_PING,
  SB_OP_SELFTEST, /* aux0 case; honoured only with VICTORY_METAL_SPLIT_SELFTEST=1 in the daemon */
};

/* ----------------------------------------------------------- control msgs */

enum sb_ctl_op {
  SB_CTL_HELLO = 1,    /* daemon -> proxy check-in; a0 pid, a1 translated, a2 SB_UNIX_COUNT (0 before W12-200), a3 SB_HELLO_* (0 before W12-211) */
  SB_CTL_SETUP,        /* p0 ctl entry, p1 ring entry, p2 exec_sem, p3 space_sem, p4 present_sem */
  SB_CTL_SLOT_OPEN,    /* a0 slot, a1 bytes; p0 buffer entry, p1 req_sem, p2 rep_sem */
  SB_CTL_SLOT_GROW,    /* a0 slot, a1 bytes; p0 buffer entry */
  SB_CTL_REGION_MAP,   /* a0 region, a1 bytes, a2 transient; p0 entry (NULL, transient: reserved no access) -> r a0 kr */
  SB_CTL_SWAPCHAIN,    /* a0 id, a1 w, a2 h, a3 pixel format, a4 device -> p0..2 IOSurfaces, a0..2 textures */
  SB_CTL_SHUTDOWN,
  SB_CTL_REGION_REMAP, /* a0 region, a1 offset, a2 bytes; p0 entry (NULL: no access) -> r kr (VM_RemapPages mirror) */
  SB_CTL_POOL_EXPORT,  /* a0 daemon address inside a VM_PoolHeapNew buffer, a1 bytes -> r p0 entry, a0 bytes it covers */
};

/* SB_CTL_HELLO a3: the selectors the PE side asks about before it calls them
 * (VM_ThreadQos probe bits) that the daemon's table holds, not only reaches:
 * SB_HELLO_SELECTORS says the daemon gives the bits at all. */
#define SB_HELLO_SELECTORS (1u << 0)
#define SB_HELLO_SEL_178 (1u << 1) /* VM_UNIX_NEW_COMPUTE_PSO_TG_CAP */
#define SB_HELLO_SEL_179 (1u << 2) /* VM_UNIX_NEW_MESH_PSO_TG_CAP, 56-byte params (none before W12-211b) */
/* #5981: the daemon answers sel 167 tickets in sb_ctl.as_status; given only
 * with VICTORY_METAL_ASYNC_AS_ENCODE set (the base's HELLO is unchanged) */
#define SB_HELLO_AS_STATUS (1u << 3)

#define SB_CTL_PORTS 6
typedef struct {
  mach_msg_header_t hdr;
  mach_msg_body_t body;
  mach_msg_port_descriptor_t p[SB_CTL_PORTS];
  uint32_t op;
  int32_t kr;
  int64_t a[8];
} sb_ctl_msg;
typedef struct {
  sb_ctl_msg m;
  mach_msg_max_trailer_t t;
} sb_ctl_rcv;
_Static_assert(sizeof(sb_ctl_msg) == 176, "same layout on x86_64 and arm64");

static inline void
sb_ctl_init(sb_ctl_msg *m, uint32_t op) {
  __builtin_memset(m, 0, sizeof *m);
  m->hdr.msgh_size = sizeof *m;
  m->hdr.msgh_id = (mach_msg_id_t)(0x5300 + op);
  m->body.msgh_descriptor_count = SB_CTL_PORTS;
  for (int i = 0; i < SB_CTL_PORTS; i++) {
    m->p[i].name = MACH_PORT_NULL;
    m->p[i].disposition = MACH_MSG_TYPE_COPY_SEND;
    m->p[i].type = MACH_MSG_PORT_DESCRIPTOR;
  }
  m->op = op;
}

static inline uint64_t
sb_align16(uint64_t v) {
  return (v + 15) & ~(uint64_t)15;
}
