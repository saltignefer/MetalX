/* victorymetal split bridge, x86_64 proxy half (SPEC d-split-bridge §2-§9).
 * Linked into victorymetal.so. On by default: VICTORY_METAL_SPLIT_BRIDGE
 * unset, empty or "1". Set to anything else ("0") the constructor returns
 * before touching anything: the unix call table, and so every call, stays
 * exactly as before (S1-6). Unset with no daemon next to victorymetal.so
 * stays off the same way; "1" with no daemon fails every call (device lost).
 *
 * On, every selector in split_classes.h is routed through sb_call():
 * PROXY_LOCAL ones run the original in-process function; the rest are
 * marshalled (split_marshal.h) to the arm64 victorymetal-daemon, which runs
 * the same unix functions natively. */
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <QuartzCore/QuartzCore.h>
#include "split_classes.h"
#include "split_marshal.h"
#include "split_wait.h"
#include "frame_profile.h"
#include "gpu_profile.h"
#include "metalfx.h"
#include "msc.h"
#include "pass.h"
#include "rt.h"
#include "as_async.h"
#include "winemetal_thunks.h"
#include <dlfcn.h>
#include <libgen.h>
#include <mach/mach_vm.h>
#include <errno.h>
#include <os/lock.h>
#include <pthread.h>
#include <sched.h>
#include <servers/bootstrap.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *);

typedef int32_t NTSTATUS_T;
#define ST_SUCCESS 0
#define ST_UNSUCCESSFUL ((NTSTATUS_T)0xC0000001)
#define ST_NOT_IMPLEMENTED ((NTSTATUS_T)0xC0000002)
#define ST_INVALID_HANDLE ((NTSTATUS_T)0xC0000008)
#define ST_INVALID_PARAMETER ((NTSTATUS_T)0xC000000D)
#define ST_NO_MEMORY ((NTSTATUS_T)0xC0000017)
#define ST_IO_TIMEOUT ((NTSTATUS_T)0xC00000B5)

extern const void *__wine_unix_call_funcs[];
typedef NTSTATUS_T (*sb_unix_fn)(void *);
static sb_unix_fn sb_orig[SB_UNIX_COUNT];

#define LOG(...)                                                                                                       \
  do {                                                                                                                 \
    fprintf(stderr, "victorymetal split: " __VA_ARGS__);                                                               \
    fputc('\n', stderr);                                                                                               \
  } while (0)

/* --------------------------------------------------------- selector table */

enum { C_ASYNC_RING, C_SYNC_BYPASS, C_SYNC_FENCED, C_SHM_NOCOPY, C_WINDOW_PRESENT, C_PROXY_LOCAL, C_UNSUPPORTED };
enum { O_NONE, O_PLUS1, O_AUTORELEASED, O_BORROWED, O_MIXED };
enum { S_IMPL, S_REFUSE, S_NOTIMPL };
struct sb_sel_info {
  uint8_t present, cls, own, status;
  const char *name;
};
#define SB_ROW(sel, name, cls, own, st) [sel] = {1, C_##cls, O_##own, S_##st, #name},
static const struct sb_sel_info sb_sel[SB_UNIX_COUNT] = {SB_SELECTORS(SB_ROW)};

/* ------------------------------------------------------------- session */

static struct sb_ctl *ctl;
static uint8_t *ring;
static uint64_t ring_bytes = SB_RING_BYTES;
static semaphore_t exec_sem, space_sem, present_sem;
static mach_port_t daemon_port, svc_port, notify_port;
/* the daemon's SB_UNIX_COUNT from its SB_CTL_HELLO; 0 from a daemon before W12-200 */
static uint64_t daemon_unix_count;
/* the daemon's SB_HELLO_* from its SB_CTL_HELLO a3; 0 from a daemon before W12-211 */
static uint64_t daemon_selectors;
static pid_t daemon_pid;
/* set once the bridge cannot work; read by every caller thread */
static _Atomic int sb_failed;
static pthread_once_t sb_once = PTHREAD_ONCE_INIT;

static _Atomic uint64_t st_calls, st_ns, st_ring, st_ring_bytes, st_sync, st_fenced, st_errors, st_chain_violations;
static _Atomic uint64_t st_local_in_call, st_shm_new, st_shm_reuse, st_wrap, st_wrap_refused, st_wrap_pieced,
    st_wrap_holes;
static _Atomic uint64_t st_const_hits, st_alloc_reads, st_alloc_waits, st_remap_calls, st_remap_mirrored, st_remap_failed;
static _Atomic uint64_t st_drawables_dropped, st_pool_foreign;
static _Atomic uint64_t st_alloc_cached, st_status_cached, st_pool_made, st_pool_refused, st_pool_pieces, st_pool_bytes;
static _Atomic uint64_t st_gp_encodes, st_gp_unknown, st_rt_ops, st_rt_cut, st_rt_retry, st_rt_unknown;
static _Atomic uint64_t st_bounded_retired; /* P1 (review v2): bounded sync calls left unanswered: daemon retired */
static _Atomic uint64_t st_by_sel[SB_UNIX_COUNT];
/* sync round trips by selector; the last bucket holds SB_OP_* messages */
static _Atomic uint64_t st_sync_by_sel[SB_UNIX_COUNT + 1], st_fenced_by_sel[SB_UNIX_COUNT + 1];

static void wake_slots(void);

static int
sb_dead(void) {
  return atomic_load_explicit(&sb_failed, memory_order_relaxed) || (ctl && (atomic_load_explicit(&ctl->dead, memory_order_relaxed) & 1u));
}

static void
sb_mark_dead(const char *why) {
  if (ctl && !(atomic_fetch_or(&ctl->dead, 1u) & 1u)) {
    LOG("daemon lost (%s): every call fails from here (device lost)", why);
    semaphore_signal_all(space_sem);
    semaphore_signal_all(present_sem);
  }
  atomic_store_explicit(&sb_failed, 1, memory_order_relaxed);
  wake_slots();
}

/* A daemon that still beats but stopped answering is wedged: take it down
 * so its GPU work and memory go with it, then fail as for a dead one. */
static void
sb_daemon_stalled(const char *why) {
  if (daemon_pid > 0 && !sb_dead()) {
    LOG("daemon pid %d stalled (%s): killing it", daemon_pid, why);
    kill(daemon_pid, SIGKILL);
  }
  sb_mark_dead(why);
}

struct hb {
  uint64_t value, since;
};
static int
heartbeat_stalled(void *arg) {
  struct hb *h = arg;
  uint64_t v = atomic_load_explicit(&ctl->daemon_heartbeat, memory_order_relaxed), now = sb_now_ns();
  if (v != h->value) {
    h->value = v;
    h->since = now;
    return 0;
  }
  return now - h->since > 2000000000ull; /* R9: 2 s without a daemon heartbeat */
}
static void
hb_init(struct hb *h) {
  h->value = ctl ? atomic_load(&ctl->daemon_heartbeat) : 0;
  h->since = sb_now_ns();
}

static __thread mach_port_t reply_port_tls;

static mach_port_t
thread_reply_port(void) {
  if (!reply_port_tls)
    mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &reply_port_tls);
  return reply_port_tls;
}

/* A pseudo-received control request gave back its header rights: one more
 * send reference to the daemon and a send-once right to this thread's reply
 * port. Release the first; destroy the reply port before the send-once
 * right, so the latter becomes a dead name that dies with no send-once
 * notification queued for the next control call (which allocates a fresh
 * reply port). */
static void
ctl_release_returned_header(sb_ctl_msg *q) {
  if (MACH_MSGH_BITS_REMOTE(q->hdr.msgh_bits) == MACH_MSG_TYPE_PORT_SEND && MACH_PORT_VALID(q->hdr.msgh_remote_port))
    mach_port_deallocate(mach_task_self(), q->hdr.msgh_remote_port);
  if (reply_port_tls) {
    mach_port_mod_refs(mach_task_self(), reply_port_tls, MACH_PORT_RIGHT_RECEIVE, -1);
    reply_port_tls = MACH_PORT_NULL;
  }
  if (MACH_MSGH_BITS_LOCAL(q->hdr.msgh_bits) == MACH_MSG_TYPE_PORT_SEND_ONCE && MACH_PORT_VALID(q->hdr.msgh_local_port))
    mach_port_deallocate(mach_task_self(), q->hdr.msgh_local_port);
}

/* Milliseconds left before an absolute deadline, at most cap, at least 1;
 * 0 once it passed. */
static mach_msg_timeout_t
ms_left(uint64_t deadline, mach_msg_timeout_t cap) {
  uint64_t now = sb_now_ns();
  if (now >= deadline)
    return 0;
  uint64_t ms = (deadline - now + 999999) / 1000000;
  return ms < cap ? (mach_msg_timeout_t)ms : cap;
}

/* What became of a control request's descriptor rights (ctl_call_until). */
enum ctl_fate {
  CTL_UNSENT,   /* never copied in: every right in q is still the caller's */
  CTL_RETURNED, /* the send failed after copyin (MACH_SEND_TIMED_OUT, or a
                 * MACH_SEND_NO_BUFFER whose header came back translated)
                 * and the kernel pseudo-received the message back into q
                 * (header rights already released by ctl_call_until):
                 * each port descriptor in q names one
                 * right the caller now holds on top of its own (a moved
                 * right back, possibly under a new name; a copied one as
                 * one more user reference) */
  CTL_SENT,     /* consumed: delivered (moved rights are the daemon's), or
                 * destroyed by a failed copyin of the body */
};

/* Control request; reply in *r. deadline (absolute, 0: none) bounds the
 * whole call: a request not sent by then was never sent (KERN_OPERATION_
 * TIMED_OUT, the daemon untouched); one sent and not answered by then
 * retires the daemon (its late reply would land on this thread's reply
 * port as the answer to its next control call). *fate (may be NULL): what
 * became of q's descriptor rights, for a caller that must release them
 * when the call fails. MACH_SEND_INVALID_REPLY fails before copyin
 * (CTL_UNSENT). MACH_SEND_NO_BUFFER comes either before descriptor copyin
 * (q untouched: header still COPY_SEND / MAKE_SEND_ONCE, CTL_UNSENT) or
 * after a pseudo-receive (header PORT_SEND / PORT_SEND_ONCE, CTL_RETURNED).
 * A send to a dead daemon (MACH_SEND_INVALID_DEST) counts as CTL_UNSENT:
 * its rights are the caller's, at worst short of the extra copy references
 * a pseudo-receive would add (a leak on a lost bridge, never a double
 * release). */
static kern_return_t
ctl_call_until(sb_ctl_msg *q, sb_ctl_rcv *r, uint64_t deadline, enum ctl_fate *fate) {
  enum ctl_fate unused;
  if (!fate)
    fate = &unused;
  *fate = CTL_UNSENT;
  mach_port_t rp = thread_reply_port();
  q->hdr.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MAKE_SEND_ONCE) | MACH_MSGH_BITS_COMPLEX;
  q->hdr.msgh_remote_port = daemon_port;
  q->hdr.msgh_local_port = rp;
  mach_msg_timeout_t send_ms = deadline ? ms_left(deadline, 5000) : 5000;
  if (!send_ms)
    return KERN_OPERATION_TIMED_OUT;
  kern_return_t kr = mach_msg(&q->hdr, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof *q, 0, MACH_PORT_NULL, send_ms,
                              MACH_PORT_NULL);
  kern_return_t send_kr = kr & ~MACH_MSG_MASK;
  int header_returned = MACH_MSGH_BITS_REMOTE(q->hdr.msgh_bits) == MACH_MSG_TYPE_PORT_SEND &&
                        MACH_MSGH_BITS_LOCAL(q->hdr.msgh_bits) == MACH_MSG_TYPE_PORT_SEND_ONCE;
  *fate = !kr                                  ? CTL_SENT
          : send_kr == MACH_SEND_TIMED_OUT     ? CTL_RETURNED
          : send_kr == MACH_SEND_NO_BUFFER     ? (header_returned ? CTL_RETURNED : CTL_UNSENT)
          : send_kr == MACH_SEND_INVALID_DEST  ? CTL_UNSENT
          : send_kr == MACH_SEND_INVALID_REPLY ? CTL_UNSENT
                                               : CTL_SENT;
  if (*fate == CTL_RETURNED)
    ctl_release_returned_header(q);
  if (send_kr == MACH_SEND_TIMED_OUT && deadline)
    return KERN_OPERATION_TIMED_OUT;
  if (kr)
    return kr;
  struct hb hb;
  hb_init(&hb);
  for (;;) {
    memset(r, 0, sizeof *r);
    /* at or past the deadline rcv_ms is 0: a zero-time receive, so an
     * answer already queued on the reply port still counts; only an empty
     * port is a call left unanswered */
    mach_msg_timeout_t rcv_ms = deadline ? ms_left(deadline, SB_WAIT_MS) : SB_WAIT_MS;
    kr = mach_msg(&r->m.hdr, MACH_RCV_MSG | MACH_RCV_TIMEOUT | MACH_RCV_LARGE, 0, sizeof *r, rp, rcv_ms,
                  MACH_PORT_NULL);
    if (kr == MACH_RCV_TIMED_OUT) {
      if (sb_dead())
        return KERN_ABORTED;
      if (deadline && sb_now_ns() >= deadline) {
        /* a timed receive that ran past the deadline (this thread off CPU
         * while the answer was queued) gets one final zero-time receive;
         * only an empty port on that one leaves the call unanswered */
        if (rcv_ms)
          continue;
        sb_daemon_stalled("control: bounded call unanswered");
        return KERN_ABORTED;
      }
      if (ctl && heartbeat_stalled(&hb)) {
        sb_daemon_stalled("control: heartbeat stopped");
        return KERN_ABORTED;
      }
      continue;
    }
    if (kr)
      return kr;
    return r->m.kr;
  }
}

static kern_return_t
ctl_call(sb_ctl_msg *q, sb_ctl_rcv *r) {
  return ctl_call_until(q, r, 0, NULL);
}

/* A named memory entry of `bytes`, mapped here. */
static void *
shm_create(uint64_t bytes, mach_port_t *entry) {
  memory_object_size_t sz = bytes;
  kern_return_t kr = mach_make_memory_entry_64(mach_task_self(), &sz, 0, MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE,
                                               entry, MACH_PORT_NULL);
  if (kr || sz < bytes)
    return NULL;
  mach_vm_address_t a = 0;
  kr = mach_vm_map(mach_task_self(), &a, bytes, SB_PAGE - 1, VM_FLAGS_ANYWHERE, *entry, 0, FALSE,
                   VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
  if (kr) {
    mach_port_deallocate(mach_task_self(), *entry);
    return NULL;
  }
  return (void *)a;
}

static void *present_thread(void *);

static void *
watch_daemon(void *arg) {
  (void)arg;
  pthread_setname_np("vm-split-watch");
  sb_ctl_rcv in;
  mach_msg(&in.m.hdr, MACH_RCV_MSG | MACH_RCV_LARGE, 0, sizeof in, notify_port, MACH_MSG_TIMEOUT_NONE,
           MACH_PORT_NULL);
  sb_mark_dead("dead name");
  return NULL;
}

static void *
reap_daemon(void *arg) {
  (void)arg;
  int status = 0;
  while (waitpid(daemon_pid, &status, 0) < 0 && errno == EINTR)
    ;
  char why[64];
  if (WIFSIGNALED(status))
    snprintf(why, sizeof why, "daemon killed by signal %d", WTERMSIG(status));
  else
    snprintf(why, sizeof why, "daemon exited with status %d", WEXITSTATUS(status));
  sb_mark_dead(why);
  return NULL;
}

/* One cumulative stats line: every 5 s from the present thread (a game
 * killed at its frame limit never reaches atexit) and once at exit. */
static void
sb_stats_line(int final) {
  if (!ctl)
    return;
  uint64_t calls = atomic_load(&st_calls);
  LOG("SB_STATS final=%d calls=%llu proxy_ms=%.3f ring_records=%llu ring_mb=%.2f sync=%llu fenced=%llu errors=%llu "
      "daemon_records=%llu daemon_busy_ms=%.3f daemon_errors=%llu chain_violations=%llu local_in_call=%llu "
      "shm_new=%llu shm_reuse=%llu wrap=%llu wrap_refused=%llu wrap_pieced=%llu wrap_holes=%llu regions_freed=%llu const_hits=%llu alloc_reads=%llu "
      "alloc_waits=%llu remap_calls=%llu remap_mirrored=%llu remap_failed=%llu daemon_remap=%llu daemon_remap_errors=%llu "
      "tagged_live=%llu drawables_dropped=%llu pool_foreign=%llu alloc_cached=%llu alloc_samples=%llu status_cached=%llu "
      "pool_made=%llu pool_refused=%llu pool_pieces=%llu pool_mib=%llu gp_encodes=%llu gp_unknown=%llu "
      "gp_unsampled=%llu gp_masked=%llu gp_unresolved=%llu gp_untracked=%llu rt_ops=%llu rt_cut=%llu rt_retry=%llu "
      "rt_unknown=%llu rt_short=%llu fence_timeouts=%llu bounded_retired=%llu",
      final, (unsigned long long)calls, atomic_load(&st_ns) / 1e6, (unsigned long long)st_ring, st_ring_bytes / 1048576.0,
      (unsigned long long)st_sync, (unsigned long long)st_fenced, (unsigned long long)st_errors,
      (unsigned long long)ctl->exec_records, ctl->exec_busy_ns / 1e6, (unsigned long long)ctl->exec_errors,
      (unsigned long long)st_chain_violations, (unsigned long long)st_local_in_call, (unsigned long long)st_shm_new,
      (unsigned long long)st_shm_reuse, (unsigned long long)st_wrap, (unsigned long long)st_wrap_refused,
      (unsigned long long)st_wrap_pieced, (unsigned long long)st_wrap_holes,
      (unsigned long long)ctl->regions_freed, (unsigned long long)st_const_hits, (unsigned long long)st_alloc_reads,
      (unsigned long long)st_alloc_waits, (unsigned long long)st_remap_calls, (unsigned long long)st_remap_mirrored,
      (unsigned long long)st_remap_failed, (unsigned long long)ctl->remap_ranges, (unsigned long long)ctl->remap_errors,
      (unsigned long long)ctl->tagged_live, (unsigned long long)st_drawables_dropped,
      (unsigned long long)st_pool_foreign, (unsigned long long)st_alloc_cached,
      (unsigned long long)ctl->alloc_samples, (unsigned long long)st_status_cached, (unsigned long long)st_pool_made,
      (unsigned long long)st_pool_refused, (unsigned long long)st_pool_pieces,
      (unsigned long long)(st_pool_bytes >> 20), (unsigned long long)st_gp_encodes, (unsigned long long)st_gp_unknown,
      (unsigned long long)ctl->gp_unsampled, (unsigned long long)ctl->gp_masked, (unsigned long long)ctl->gp_unresolved,
      (unsigned long long)ctl->gp_untracked, (unsigned long long)st_rt_ops, (unsigned long long)st_rt_cut,
      (unsigned long long)st_rt_retry, (unsigned long long)st_rt_unknown, (unsigned long long)ctl->rt_short,
      (unsigned long long)ctl->fence_timeouts, (unsigned long long)st_bounded_retired);
  /* the ten selectors with the most sync round trips: sel:name=sync/fenced/calls */
  char line[1536];
  int n = 0;
  int picked[10];
  for (int k = 0; k < 10; k++) {
    int best = -1;
    uint64_t most = 0;
    for (int i = 0; i <= SB_UNIX_COUNT; i++) {
      uint64_t v = atomic_load_explicit(&st_sync_by_sel[i], memory_order_relaxed);
      int seen = 0;
      for (int j = 0; j < k; j++)
        seen |= picked[j] == i;
      if (!seen && v > most) {
        most = v;
        best = i;
      }
    }
    if (best < 0)
      break;
    picked[k] = best;
    n += snprintf(line + n, sizeof line - (size_t)n, " %d:%s=%llu/%llu/%llu", best,
                  best < SB_UNIX_COUNT ? sb_sel[best].name : "SB_OP", (unsigned long long)most,
                  (unsigned long long)atomic_load_explicit(&st_fenced_by_sel[best], memory_order_relaxed),
                  (unsigned long long)(best < SB_UNIX_COUNT ? atomic_load(&st_by_sel[best]) : 0));
    if (n >= (int)sizeof line)
      break;
  }
  if (n)
    LOG("SB_SEL final=%d top_sync (sel:name=sync/fenced/calls)%s", final, line);
}

static void
sb_atexit(void) {
  if (!ctl)
    return;
  sb_stats_line(1);
  if (getenv("VICTORY_METAL_SPLIT_STATS"))
    for (int i = 0; i < SB_UNIX_COUNT; i++)
      if (st_by_sel[i])
        LOG("SB_SEL %d %s %llu", i, sb_sel[i].name, (unsigned long long)st_by_sel[i]);
  if (!sb_dead()) {
    sb_ctl_msg q;
    sb_ctl_init(&q, SB_CTL_SHUTDOWN);
    q.hdr.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, 0) | MACH_MSGH_BITS_COMPLEX;
    q.hdr.msgh_remote_port = daemon_port;
    /* drain first: executed == appended, at most 1 s (SPEC §9.6) */
    for (int i = 0; i < 100 && ctl->executed < ctl->appended; i++)
      usleep(10000);
    mach_msg(&q.hdr, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof q, 0, MACH_PORT_NULL, 1000, MACH_PORT_NULL);
  }
}

/* The daemon: VICTORY_METAL_SPLIT_DAEMON, else victorymetal-daemon next to
 * victorymetal.so. 0 when victorymetal.so cannot be located or a path does
 * not fit. */
static int
sb_daemon_path(char *path, size_t size) {
  const char *env = getenv("VICTORY_METAL_SPLIT_DAEMON");
  int n;
  if (env) {
    n = snprintf(path, size, "%s", env);
    return n >= 0 && (size_t)n < size;
  }
  Dl_info di;
  if (!dladdr((void *)sb_daemon_path, &di) || !di.dli_fname)
    return 0;
  char tmp[PATH_MAX];
  n = snprintf(tmp, sizeof tmp, "%s", di.dli_fname);
  if (n < 0 || (size_t)n >= sizeof tmp)
    return 0;
  const char *dir = dirname(tmp);
  if (!dir)
    return 0;
  n = snprintf(path, size, "%s/victorymetal-daemon", dir);
  return n >= 0 && (size_t)n < size;
}

/* A daemon the default may start: a regular file this process may execute
 * (access(X_OK) alone passes a searchable directory). */
static int
sb_daemon_runnable(const char *path) {
  struct stat st;
  return stat(path, &st) == 0 && S_ISREG(st.st_mode) && access(path, X_OK) == 0;
}

static void
sb_start(void) {
  char path[PATH_MAX];
  if (!sb_daemon_path(path, sizeof path)) {
    LOG("FATAL cannot locate victorymetal.so");
    atomic_store_explicit(&sb_failed, 1, memory_order_relaxed);
    return;
  }
  char name[128];
  snprintf(name, sizeof name, "com.metalvi.vm.%d.%llx", getpid(), (unsigned long long)sb_now_ns());
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  kern_return_t kr = bootstrap_check_in(bootstrap_port, name, &svc_port);
#pragma clang diagnostic pop
  if (kr) {
    LOG("FATAL bootstrap_check_in kr=%d", kr);
    atomic_store_explicit(&sb_failed, 1, memory_order_relaxed);
    return;
  }
  posix_spawnattr_t attr;
  posix_spawnattr_init(&attr);
  cpu_type_t pref[1] = {CPU_TYPE_ARM64};
  size_t ocount = 0;
  posix_spawnattr_setbinpref_np(&attr, 1, pref, &ocount);
  /* no Wine fd leaks into the daemon; Wine's blocked signals and handlers
   * stay behind too (a blocked SIGTERM/SIGPIPE in the daemon would outlive us) */
  sigset_t none, all;
  sigemptyset(&none);
  sigfillset(&all);
  posix_spawnattr_setsigmask(&attr, &none);
  posix_spawnattr_setsigdefault(&attr, &all);
  posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addinherit_np(&fa, 0);
  posix_spawn_file_actions_addinherit_np(&fa, 1);
  posix_spawn_file_actions_addinherit_np(&fa, 2);
  char *argv[] = {path, "--service", name, NULL};
  int rc = posix_spawn(&daemon_pid, path, &fa, &attr, argv, environ);
  posix_spawn_file_actions_destroy(&fa);
  posix_spawnattr_destroy(&attr);
  if (rc) {
    LOG("FATAL posix_spawn %s: %s", path, strerror(rc));
    atomic_store_explicit(&sb_failed, 1, memory_order_relaxed);
    return;
  }
  sb_ctl_rcv h;
  memset(&h, 0, sizeof h);
  kr = mach_msg(&h.m.hdr, MACH_RCV_MSG | MACH_RCV_TIMEOUT | MACH_RCV_LARGE, 0, sizeof h, svc_port, 20000, MACH_PORT_NULL);
  if (kr || h.m.op != SB_CTL_HELLO) {
    LOG("FATAL no hello from %s (kr=%d)", path, kr);
    atomic_store_explicit(&sb_failed, 1, memory_order_relaxed);
    return;
  }
  daemon_port = h.m.hdr.msgh_remote_port;
  daemon_unix_count = (uint64_t)h.m.a[2];
  daemon_selectors = (uint64_t)h.m.a[3];
  if (h.m.a[1]) {
    LOG("FATAL daemon runs translated");
    atomic_store_explicit(&sb_failed, 1, memory_order_relaxed);
    return;
  }
  mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &notify_port);
  mach_port_t prev = MACH_PORT_NULL;
  mach_port_request_notification(mach_task_self(), daemon_port, MACH_NOTIFY_DEAD_NAME, 1, notify_port,
                                 MACH_MSG_TYPE_MAKE_SEND_ONCE, &prev);

  mach_port_t ctl_entry, ring_entry;
  uint64_t ctl_bytes = (sizeof(struct sb_ctl) + SB_PAGE - 1) & ~(uint64_t)(SB_PAGE - 1);
  ctl = shm_create(ctl_bytes, &ctl_entry);
  ring = shm_create(ring_bytes, &ring_entry);
  if (!ctl || !ring) {
    LOG("FATAL shm");
    atomic_store_explicit(&sb_failed, 1, memory_order_relaxed);
    ctl = NULL;
    return;
  }
  memset(ctl, 0, sizeof *ctl);
  ctl->magic = SB_MAGIC;
  ctl->version = SB_VERSION;
  ctl->ring_bytes = ring_bytes;
  semaphore_create(mach_task_self(), &exec_sem, SYNC_POLICY_FIFO, 0);
  semaphore_create(mach_task_self(), &space_sem, SYNC_POLICY_FIFO, 0);
  semaphore_create(mach_task_self(), &present_sem, SYNC_POLICY_FIFO, 0);
  sb_ctl_msg q;
  sb_ctl_rcv r;
  sb_ctl_init(&q, SB_CTL_SETUP);
  q.p[0].name = ctl_entry;
  q.p[1].name = ring_entry;
  q.p[2].name = exec_sem;
  q.p[3].name = space_sem;
  q.p[4].name = present_sem;
  q.a[0] = (int64_t)ctl_bytes;
  q.a[1] = (int64_t)ring_bytes;
  kr = ctl_call(&q, &r);
  if (kr) {
    LOG("FATAL setup kr=%d", kr);
    atomic_store_explicit(&sb_failed, 1, memory_order_relaxed);
    return;
  }
  pthread_t t;
  pthread_create(&t, NULL, watch_daemon, NULL);
  pthread_create(&t, NULL, reap_daemon, NULL);
  pthread_create(&t, NULL, present_thread, NULL);
  atexit(sb_atexit);
  LOG("daemon pid %d up (%s)", daemon_pid, path);
}

static int
sb_ensure(void) {
  pthread_once(&sb_once, sb_start);
  return !sb_dead();
}

/* --------------------------------------------------------------- slots */

struct pslot {
  int idx;
  uint8_t *buf;
  uint64_t bytes;
  semaphore_t req, rep;
  int open;
};
static struct pslot pslots[SB_SLOTS];
static os_unfair_lock slot_lock = OS_UNFAIR_LOCK_INIT;
static uint32_t slot_used; /* bit per exclusive slot; the last slot is shared */
static pthread_mutex_t shared_slot_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_key_t slot_key;
static pthread_once_t slot_key_once = PTHREAD_ONCE_INIT;

static void
slot_release(void *p) {
  struct pslot *s = p;
  os_unfair_lock_lock(&slot_lock);
  slot_used &= ~(1u << s->idx);
  os_unfair_lock_unlock(&slot_lock);
}
static void
slot_key_init(void) {
  pthread_key_create(&slot_key, slot_release);
}

/* deadline: as ctl_call_until (0: none). A failed open or grow leaves
 * nothing behind: the buffer is unmapped, the memory entry (moved to the
 * daemon) released unless the daemon got it, and an open's new semaphores
 * (copied to the daemon, which keeps them only when it answers success)
 * destroyed. The slot takes them only once the daemon said yes. */
static int
slot_map(struct pslot *s, uint64_t bytes, int op, uint64_t deadline) {
  if (deadline && sb_now_ns() >= deadline)
    return 0;
  mach_port_t entry;
  uint8_t *b = shm_create(bytes, &entry);
  if (!b)
    return 0;
  semaphore_t req = MACH_PORT_NULL, rep = MACH_PORT_NULL;
  sb_ctl_msg q;
  sb_ctl_rcv r;
  sb_ctl_init(&q, op);
  q.a[0] = s->idx;
  q.a[1] = (int64_t)bytes;
  q.p[0].name = entry;
  q.p[0].disposition = MACH_MSG_TYPE_MOVE_SEND;
  enum ctl_fate fate = CTL_UNSENT;
  kern_return_t kr = KERN_SUCCESS;
  if (op == SB_CTL_SLOT_OPEN) {
    kr = semaphore_create(mach_task_self(), &req, SYNC_POLICY_FIFO, 0);
    if (!kr)
      kr = semaphore_create(mach_task_self(), &rep, SYNC_POLICY_FIFO, 0);
    q.p[1].name = req;
    q.p[2].name = rep;
  }
  if (!kr)
    kr = ctl_call_until(&q, &r, deadline, &fate);
  if (kr) {
    if (fate == CTL_RETURNED)
      for (int i = 1; i < SB_CTL_PORTS; i++)
        if (MACH_PORT_VALID(q.p[i].name))
          mach_port_deallocate(mach_task_self(), q.p[i].name); /* the returned copy */
    if (fate != CTL_SENT && MACH_PORT_VALID(q.p[0].name))
      mach_port_deallocate(mach_task_self(), q.p[0].name); /* the entry, ours or returned */
    if (MACH_PORT_VALID(req))
      semaphore_destroy(mach_task_self(), req); /* consumes our own send right */
    if (MACH_PORT_VALID(rep))
      semaphore_destroy(mach_task_self(), rep);
    mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)b, bytes);
    return 0;
  }
  if (op == SB_CTL_SLOT_OPEN) {
    s->req = req;
    s->rep = rep;
  }
  if (s->buf)
    mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)s->buf, s->bytes);
  s->buf = b;
  s->bytes = bytes;
  ctl->slot[s->idx].buf_bytes = bytes;
  return 1;
}

/* The overflow slot's mutex; with a deadline (P2, review v2) a bounded
 * try that gives up at the deadline or once the daemon is lost. */
static int
shared_slot_lock(uint64_t deadline) {
  if (!deadline) {
    pthread_mutex_lock(&shared_slot_mutex);
    return 1;
  }
  while (pthread_mutex_trylock(&shared_slot_mutex)) {
    if (sb_dead() || sb_now_ns() >= deadline)
      return 0;
    usleep(200);
  }
  return 1;
}

/* slot_lock for a first-use slot pick; with a deadline a bounded try, as
 * shared_slot_lock. */
static int
slot_lock_until(uint64_t deadline) {
  if (!deadline) {
    os_unfair_lock_lock(&slot_lock);
    return 1;
  }
  while (!os_unfair_lock_trylock(&slot_lock)) {
    if (sb_dead() || sb_now_ns() >= deadline)
      return 0;
    usleep(200);
  }
  return 1;
}

/* Why a slot step of a call with this deadline failed: its time ran out
 * before anything was published (not run), or the daemon is lost. */
static NTSTATUS_T
slot_fail_status(uint64_t deadline) {
  return !sb_dead() && deadline && sb_now_ns() >= deadline ? ST_IO_TIMEOUT : ST_UNSUCCESSFUL;
}

/* The calling thread's slot. *shared: the caller holds shared_slot_mutex.
 * NULL: *st says why. deadline: as ctl_call_until (0: none). */
static struct pslot *
slot_get(int *shared, uint64_t deadline, NTSTATUS_T *st) {
  pthread_once(&slot_key_once, slot_key_init);
  struct pslot *s = pthread_getspecific(slot_key);
  *shared = 0;
  if (!s) {
    int idx = -1;
    if (!slot_lock_until(deadline)) {
      *st = slot_fail_status(deadline);
      return NULL;
    }
    for (int i = 0; i < SB_SLOTS - 1; i++)
      if (!(slot_used & (1u << i))) {
        slot_used |= 1u << i;
        idx = i;
        break;
      }
    os_unfair_lock_unlock(&slot_lock);
    if (idx >= 0) {
      s = &pslots[idx];
      s->idx = idx;
      pthread_setspecific(slot_key, s);
    }
  }
  if (!s) {
    /* more than SB_SLOTS - 1 threads: share the last slot (head-of-line only
     * among these overflow threads) */
    if (!shared_slot_lock(deadline)) {
      *st = slot_fail_status(deadline);
      return NULL;
    }
    *shared = 1;
    s = &pslots[SB_SLOTS - 1];
    s->idx = SB_SLOTS - 1;
  }
  if (!s->open) {
    if (!slot_map(s, SB_SLOT_BYTES0, SB_CTL_SLOT_OPEN, deadline)) {
      if (*shared)
        pthread_mutex_unlock(&shared_slot_mutex);
      *st = slot_fail_status(deadline);
      return NULL;
    }
    s->open = 1;
  }
  return s;
}

static void
wake_slots(void) {
  for (int i = 0; i < SB_SLOTS; i++)
    if (pslots[i].open)
      semaphore_signal_all(pslots[i].rep);
}

static int
slot_done(const void *arg) {
  return atomic_load_explicit(&((struct sb_slot *)arg)->state, memory_order_acquire) == SB_SLOT_DONE;
}

/* Slice 5: set while this thread's sync request is with the daemon and no
 * reply came back (the daemon died or stalled): the call may have run
 * ("sent, result unknown"), so its caller must not replay it. 0 when the
 * request never reached the slot, or was answered. */
static __thread int sync_unanswered;

/* P2-3: the wait of a bounded call. The heartbeat (R9) as for every sync
 * call, plus a deadline: a daemon that beats while its executor (or this
 * call) is wedged must not hold the PE thread forever. */
struct bounded_wait {
  struct hb hb;
  uint64_t deadline; /* 0: none */
  int expired;
};
static int
bounded_stalled(void *arg) {
  struct bounded_wait *b = arg;
  if (heartbeat_stalled(&b->hb))
    return 1;
  if (b->deadline && sb_now_ns() >= b->deadline) {
    b->expired = 1;
    return 1;
  }
  return 0;
}

/* P1 (review v2): a bounded call published to the daemon and left
 * unanswered past its deadline may still be running there: a 167/171
 * encode a later commit or release on the ring could overtake, a 166 retry
 * whose late +1 would leak. Neither its slot nor the ring is trusted after
 * it, on an exclusive slot as on the shared one: the daemon is retired as
 * wedged (R9) and every call fails from here (device lost). A call the
 * daemon refused in time (ST_IO_TIMEOUT before running it) leaves it up. */
static void
bounded_unanswered(unsigned op) {
  if (atomic_fetch_add(&st_bounded_retired, 1) < 8)
    LOG("op %u: bounded sync call unanswered after %.1f s: daemon retired", op, SB_BOUNDED_REPLY_NS / 1e9);
  sb_daemon_stalled("sync: bounded call unanswered");
}

/* A bounded call publishes only while the daemon's fence window and 1 s
 * for its run and reply still fit before the deadline; with less left it
 * answers ST_IO_TIMEOUT unsent, rather than retire a daemon that only had
 * no time to answer. */
#define SB_BOUNDED_PUBLISH_NS (SB_BOUNDED_FENCE_NS + 1000000000ull)

/* fenced: 0 none, 1 everything appended so far (R3), 2 the fence in *w's
 * message already (a narrower one, e.g. the last RELEASE). bounded: P2-3
 * deadlines on both sides (SB_MSG_BOUNDED). The proxy's deadline is
 * absolute from the call's start (P2, review v2): the overflow slot's
 * mutex, a slot open or grow and the reply all count against it. A call
 * not published in time, or the daemon did not run in time, answers
 * ST_IO_TIMEOUT; one published and not answered at all leaves
 * sync_unanswered set and retires the daemon. */
static NTSTATUS_T
sync_call_ex(sb_w *w, int fenced, uint64_t fence, int bounded) {
  sync_unanswered = 0;
  uint64_t deadline = bounded ? sb_now_ns() + SB_BOUNDED_REPLY_NS : 0;
  struct sb_msg *m = sbw_finish(w);
  if (!m)
    return ST_NO_MEMORY;
  int shared;
  NTSTATUS_T st = ST_UNSUCCESSFUL;
  struct pslot *ps = slot_get(&shared, deadline, &st);
  if (!ps)
    return st;
  st = ST_UNSUCCESSFUL;
  memset(w->reply_aux, 0, sizeof w->reply_aux);
  if (m->bytes > ps->bytes) {
    uint64_t want = ps->bytes;
    while (want < m->bytes)
      want *= 2;
    if (!slot_map(ps, want, SB_CTL_SLOT_GROW, deadline)) {
      st = slot_fail_status(deadline);
      goto out;
    }
  }
  if (sb_dead())
    goto out;
  if (fenced) {
    m->flags |= SB_MSG_FENCED;
    m->fence = fenced == 2 ? fence : atomic_load_explicit(&ctl->appended, memory_order_acquire);
  }
  if (bounded)
    m->flags |= SB_MSG_BOUNDED;
  struct sb_slot *s = &ctl->slot[ps->idx];
  memcpy(ps->buf, m, m->bytes);
  /* recheck right before publishing, after the payload copy: the daemon
   * may have been lost, or the deadline spent, while this thread waited
   * for its slot or copied a large payload */
  if (sb_dead())
    goto out;
  if (deadline && sb_now_ns() + SB_BOUNDED_PUBLISH_NS > deadline) {
    st = ST_IO_TIMEOUT;
    goto out;
  }
  uint32_t bucket = m->op < SB_UNIX_COUNT ? m->op : SB_UNIX_COUNT;
  if (fenced) {
    atomic_fetch_add_explicit(&st_fenced, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&st_fenced_by_sel[bucket], 1, memory_order_relaxed);
  }
  atomic_fetch_add_explicit(&st_sync, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&st_sync_by_sel[bucket], 1, memory_order_relaxed);
  sync_unanswered = 1;
  atomic_store_explicit(&s->state, SB_SLOT_REQ, memory_order_release);
  sb_wake(&s->daemon_sleeping, ps->req);
  struct bounded_wait bw = {.deadline = deadline};
  hb_init(&bw.hb);
  int rc = sb_wait_until(slot_done, s, &s->proxy_sleeping, ps->rep, &ctl->dead, 1u, bounded_stalled, &bw, deadline);
  if (rc) {
    if (rc == -2 && bw.expired)
      bounded_unanswered(m->op);
    else if (rc == -2)
      sb_daemon_stalled("sync: heartbeat stopped");
    else
      sb_mark_dead("dead");
    goto out;
  }
  sync_unanswered = 0;
  sbw_copyback(w, (const struct sb_msg *)ps->buf);
  memcpy(w->reply_aux, ((const struct sb_msg *)ps->buf)->aux, sizeof w->reply_aux);
  st = ((const struct sb_msg *)ps->buf)->status;
  atomic_store_explicit(&s->state, SB_SLOT_IDLE, memory_order_relaxed);
out:
  if (shared)
    pthread_mutex_unlock(&shared_slot_mutex);
  return st;
}

static NTSTATUS_T
sync_call_at(sb_w *w, int fenced, uint64_t fence) {
  return sync_call_ex(w, fenced, fence, 0);
}

static NTSTATUS_T
sync_call(sb_w *w, int fenced) {
  return sync_call_at(w, fenced ? 1 : 0, 0);
}

/* ---------------------------------------------------------------- ring */

static os_unfair_lock ring_lock = OS_UNFAIR_LOCK_INIT;
static uint64_t ring_seq;
/* ring position just past the last RELEASE record: what a
 * currentAllocatedSize reading must wait for (sel 6) */
static _Atomic uint64_t release_end;
struct space_arg {
  uint64_t end;
};
static int
space_ready(const void *arg) {
  return ((const struct space_arg *)arg)->end - atomic_load_explicit(&ctl->executed, memory_order_acquire) <=
         ring_bytes;
}

/* R9 for a full ring: the daemon must keep beating (2 s) and its executor
 * must keep moving. No record blocks the executor for long (R8; queues hold
 * SB_QUEUE_MIN_CBS buffers in the daemon), so 20 s without progress while
 * a producer waits for space is a wedged executor: device lost. */
#define SB_EXEC_STALL_NS 20000000000ull
struct ring_stall {
  struct hb hb;
  uint64_t executed, since;
};
static int
ring_stalled(void *arg) {
  struct ring_stall *r = arg;
  if (heartbeat_stalled(&r->hb))
    return 1;
  uint64_t e = atomic_load_explicit(&ctl->executed, memory_order_acquire), now = sb_now_ns();
  if (e != r->executed) {
    r->executed = e;
    r->since = now;
    return 0;
  }
  return now - r->since > SB_EXEC_STALL_NS;
}

static NTSTATUS_T
ring_call(sb_w *w) {
  if (w->client_in_chain) {
    /* P1-2: never let a client handle reach a chain the daemon dereferences */
    atomic_fetch_add(&st_chain_violations, 1);
    LOG("BUG op %u: %u client handle(s) inside a command chain: record dropped", sbw_msg(w)->op, w->client_in_chain);
    return ST_INVALID_HANDLE;
  }
  struct sb_msg *m = sbw_finish(w);
  if (!m)
    return ST_NO_MEMORY;
  uint64_t need = sizeof(struct sb_rec) + sb_align16(m->bytes);
  if (need > ring_bytes / 4)
    return sync_call(w, 1); /* oversized payload: fenced sync through the slot (r-opus P2-4) */
  os_unfair_lock_lock(&ring_lock);
  uint64_t pos = atomic_load_explicit(&ctl->appended, memory_order_relaxed);
  uint64_t off = pos % ring_bytes, tail = ring_bytes - off;
  struct space_arg sa = {pos + need + (need > tail ? tail : 0)};
  struct ring_stall rs;
  hb_init(&rs.hb);
  rs.executed = atomic_load(&ctl->executed);
  rs.since = rs.hb.since;
  int rc = sb_wait(space_ready, &sa, &ctl->prod_waiting, space_sem, &ctl->dead, 1u, ring_stalled, &rs);
  if (rc) {
    os_unfair_lock_unlock(&ring_lock);
    if (rc == -2)
      sb_daemon_stalled(heartbeat_stalled(&rs.hb) ? "ring: heartbeat stopped" : "ring: executor made no progress for 20 s");
    return ST_UNSUCCESSFUL;
  }
  if (need > tail) {
    struct sb_rec *pad = (struct sb_rec *)(ring + off);
    pad->bytes = (uint32_t)tail;
    pad->kind = SB_REC_PAD;
    pad->seq = ++ring_seq;
    pos += tail;
    off = 0;
  }
  struct sb_rec *r = (struct sb_rec *)(ring + off);
  r->bytes = (uint32_t)need;
  r->kind = SB_REC_CALL;
  r->flags = 0;
  r->seq = ++ring_seq;
  memcpy(r + 1, m, m->bytes);
  atomic_store_explicit(&ctl->appended, pos + need, memory_order_release); /* R4 */
  if (m->op == SB_OP_RELEASE)
    atomic_store_explicit(&release_end, pos + need, memory_order_release);
  os_unfair_lock_unlock(&ring_lock);
  sb_wake(&ctl->exec_sleeping, exec_sem);
  atomic_fetch_add_explicit(&st_ring, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&st_ring_bytes, need, memory_order_relaxed);
  return ST_SUCCESS;
}

/* -------------------------------------------------- refcounts and pools */

/* r-opus P1-4: per daemon handle, the proxy refcount (what the PE side
 * owns) and the crossings (daemon +1s the proxy holds). At refcount 0 one
 * RELEASE(h, crossings) goes on the ring (R1, R2). */
struct ref {
  uint64_t h;
  int64_t ref;
  uint64_t cross;
  uint64_t fmt; /* texture pixel format once asked (getBytes/replaceRegion sizes), 0 unknown */
};
static os_unfair_lock ref_lock = OS_UNFAIR_LOCK_INIT;
static struct ref *refs;
static uint64_t refs_cap, refs_n;

static uint64_t
ref_hash(uint64_t k) {
  k ^= k >> 31;
  k *= 0x9e3779b97f4a7c15ull;
  return k ^ (k >> 29);
}

static struct ref *
ref_find_locked(uint64_t h, int create) {
  if (create && (refs_n + 1) * 2 > refs_cap) {
    struct ref *old = refs;
    uint64_t oc = refs_cap;
    refs_cap = oc ? oc * 2 : 8192;
    refs = calloc(refs_cap, sizeof *refs);
    refs_n = 0;
    for (uint64_t i = 0; i < oc; i++)
      if (old[i].h > 1) {
        struct ref *n = ref_find_locked(old[i].h, 1);
        *n = old[i];
      }
    free(old);
  }
  if (!refs_cap)
    return NULL;
  struct ref *tomb = NULL;
  for (uint64_t i = ref_hash(h) & (refs_cap - 1);; i = (i + 1) & (refs_cap - 1)) {
    if (refs[i].h == h)
      return &refs[i];
    if (refs[i].h == 1 && !tomb)
      tomb = &refs[i];
    if (refs[i].h == 0) {
      if (!create)
        return NULL;
      struct ref *n = tomb ? tomb : &refs[i];
      if (!tomb)
        refs_n++;
      n->h = h;
      n->ref = 0;
      n->cross = 0;
      n->fmt = 0;
      return n;
    }
  }
}

/* proxy-local objects: layers and views from CreateMetalViewFromHWND */
static os_unfair_lock local_lock = OS_UNFAIR_LOCK_INIT;
static uint64_t local_objs[64];
static int local_n;
static int
local_obj(uint64_t h) {
  int hit = 0;
  os_unfair_lock_lock(&local_lock);
  for (int i = 0; i < local_n; i++)
    hit |= local_objs[i] == h;
  os_unfair_lock_unlock(&local_lock);
  return hit;
}
static void
local_add(uint64_t h) {
  os_unfair_lock_lock(&local_lock);
  if (h && local_n < 64)
    local_objs[local_n++] = h;
  os_unfair_lock_unlock(&local_lock);
}

static void release_handle(uint64_t h);
static void const_forget(uint64_t h);
static void status_forget(uint64_t h);
static void pool_unmap(uint64_t h);

/* tokens: SB_LOCAL_BIT | kind << 40 | index */
enum { TK_POOL = 1, TK_STRING = 2, TK_DRAWABLE = 3 };
struct token {
  int kind;
  int64_t ref;
  char *str;
  uint64_t len;
  int swap, image;
  uint64_t gen;      /* drawable: the swapchain build it came from */
  int presented;     /* drawable: presentDrawable took its image */
  pthread_t owner;   /* pool: the thread that pushed it */
  void *real_pool;
  uint64_t *held;
  uint32_t nheld, capheld;
  int used;
};
/* fixed table: token_get reads it without the lock, so it never moves */
#define TOK_MAX 16384u
static os_unfair_lock tok_lock = OS_UNFAIR_LOCK_INIT;
static struct token toks[TOK_MAX];
static const uint32_t toks_cap = TOK_MAX;
static uint32_t tok_free_hint;

static uint64_t
token_new(int kind) {
  os_unfair_lock_lock(&tok_lock);
  uint32_t i, n;
  for (n = 0, i = tok_free_hint % TOK_MAX; n < TOK_MAX && toks[i].used; n++, i = (i + 1) % TOK_MAX)
    ;
  if (n == TOK_MAX) {
    os_unfair_lock_unlock(&tok_lock);
    LOG("FATAL %u proxy tokens live", TOK_MAX);
    abort();
  }
  memset(&toks[i], 0, sizeof toks[i]);
  toks[i].used = 1;
  toks[i].kind = kind;
  toks[i].ref = 1;
  tok_free_hint = i + 1;
  os_unfair_lock_unlock(&tok_lock);
  return SB_LOCAL_BIT | ((uint64_t)kind << 40) | i;
}

static struct token *
token_get(uint64_t h, int kind) {
  if (!SB_IS_LOCAL(h))
    return NULL;
  uint32_t i = (uint32_t)(h & 0xffffffffu);
  if ((int)((h >> 40) & 0xff) != kind || i >= toks_cap || !toks[i].used)
    return NULL;
  return &toks[i];
}

/* per thread: the open pool tokens, innermost last (grows: no depth limit) */
static __thread uint64_t *pool_stack;
static __thread int pool_depth, pool_cap;

static void
pool_push(uint64_t t) {
  if (pool_depth == pool_cap) {
    int cap = pool_cap ? pool_cap * 2 : 64;
    uint64_t *n = realloc(pool_stack, (size_t)cap * sizeof *n);
    if (!n) {
      LOG("FATAL pool stack");
      abort();
    }
    pool_stack = n;
    pool_cap = cap;
  }
  pool_stack[pool_depth++] = t;
}

static void
pool_add(uint64_t h) {
  if (!pool_depth) {
    static _Atomic int warned;
    if (!atomic_exchange(&warned, 1))
      LOG("autoreleased object %#llx with no pool on this thread: leaked (as in-process)", (unsigned long long)h);
    return;
  }
  os_unfair_lock_lock(&tok_lock);
  struct token *t = &toks[pool_stack[pool_depth - 1] & 0xffffffffu];
  if (t->nheld == t->capheld) {
    t->capheld = t->capheld ? t->capheld * 2 : 32;
    t->held = realloc(t->held, t->capheld * 8);
  }
  t->held[t->nheld++] = h;
  os_unfair_lock_unlock(&tok_lock);
}

static void
cross(uint64_t h, int own) {
  if (!h)
    return;
  os_unfair_lock_lock(&ref_lock);
  struct ref *r = ref_find_locked(h, 1);
  r->ref++;
  r->cross++;
  os_unfair_lock_unlock(&ref_lock);
  if (own == SB_H_OUT_AUTORELEASED || own == SB_H_OUT_BORROWED || own == SB_H_BIND_CLIENT)
    pool_add(h);
}

static void
ring_simple(uint32_t op, uint64_t a0, uint64_t a1) {
  sb_w w = {0};
  uint64_t none = 0;
  sbw_reset(&w, op, &none, 8);
  sbw_msg(&w)->aux[0] = a0;
  sbw_msg(&w)->aux[1] = a1;
  ring_call(&w);
  sbw_free(&w);
}

/* A proxy token no longer (or never) live: a pool drained already, a
 * string or drawable released to 0. It names nothing in the daemon, so it
 * must never go there as RETAIN/RELEASE (the daemon would message garbage). */
static void
local_token_gone(uint64_t h, const char *what) {
  static _Atomic int warned;
  if (atomic_fetch_add(&warned, 1) < 8)
    LOG("%s of a dead proxy token %#llx: ignored", what, (unsigned long long)h);
}

static void
retain_handle(uint64_t h) {
  struct token *t;
  if (!h)
    return;
  if ((t = token_get(h, TK_STRING)) || (t = token_get(h, TK_DRAWABLE)) || (t = token_get(h, TK_POOL))) {
    os_unfair_lock_lock(&tok_lock);
    t->ref++;
    os_unfair_lock_unlock(&tok_lock);
    return;
  }
  if (SB_IS_LOCAL(h)) {
    local_token_gone(h, "retain");
    return;
  }
  os_unfair_lock_lock(&ref_lock);
  struct ref *r = ref_find_locked(h, 0);
  if (r)
    r->ref++;
  os_unfair_lock_unlock(&ref_lock);
  if (r)
    return;
  if (local_obj(h)) {
    sb_orig[0](&h);
    return;
  }
  if (sb_ensure())
    ring_simple(SB_OP_RETAIN, h, 1); /* unknown to the proxy: today's semantics */
}

/* Releases what one pool token holds and frees the token. pop: also pop
 * its objc pool (only on the thread that pushed it). */
static void
pool_drain_one(struct token *p, int pop) {
  os_unfair_lock_lock(&tok_lock);
  uint64_t *held = p->held;
  uint32_t n = p->nheld;
  void *real = p->real_pool;
  p->held = NULL;
  p->nheld = p->capheld = 0;
  p->real_pool = NULL;
  p->used = 0;
  os_unfair_lock_unlock(&tok_lock);
  for (uint32_t i = 0; i < n; i++)
    release_handle(held[i]);
  free(held);
  if (real && pop)
    objc_autoreleasePoolPop(real);
}

static void
pool_drain(uint64_t tokh) {
  struct token *t = token_get(tokh, TK_POOL);
  if (!t)
    return; /* unknown or already drained: touches no other pool */
  int at = -1;
  for (int i = pool_depth - 1; i >= 0; i--)
    if (pool_stack[i] == tokh) {
      at = i;
      break;
    }
  if (at < 0) {
    /* not on this thread's stack (drained from another thread): only its
     * own objects; its objc pool belongs to the other thread */
    atomic_fetch_add(&st_pool_foreign, 1);
    static _Atomic int warned;
    if (!atomic_exchange(&warned, 1))
      LOG("pool %#llx drained off its thread: its objects only", (unsigned long long)tokh);
    pool_drain_one(t, pthread_equal(t->owner, pthread_self()));
    return;
  }
  /* pools nest per thread: drain the ones above it, innermost first */
  while (pool_depth > at) {
    uint64_t top = pool_stack[--pool_depth];
    struct token *p = token_get(top, TK_POOL);
    if (p)
      pool_drain_one(p, 1);
  }
}

static void drawable_dropped(int sc, int img, uint64_t gen);

static void
release_handle(uint64_t h) {
  struct token *t;
  if (!h)
    return;
  if ((t = token_get(h, TK_POOL))) {
    pool_drain(h);
    return;
  }
  if ((t = token_get(h, TK_STRING)) || (t = token_get(h, TK_DRAWABLE))) {
    os_unfair_lock_lock(&tok_lock);
    int gone = --t->ref == 0;
    int dropped = gone && t->kind == TK_DRAWABLE && !t->presented;
    int sc = t->swap, img = t->image;
    uint64_t gen = t->gen;
    if (gone) {
      free(t->str);
      t->str = NULL;
      t->used = 0;
    }
    os_unfair_lock_unlock(&tok_lock);
    if (dropped)
      drawable_dropped(sc, img, gen); /* never presented: its image is free again */
    return;
  }
  if (SB_IS_LOCAL(h)) {
    local_token_gone(h, "release");
    return;
  }
  uint64_t n = 0;
  int known = 0;
  os_unfair_lock_lock(&ref_lock);
  struct ref *r = ref_find_locked(h, 0);
  if (r) {
    known = 1;
    if (--r->ref == 0) {
      n = r->cross;
      r->h = 1; /* tombstone */
    }
  }
  os_unfair_lock_unlock(&ref_lock);
  if (n) {
    const_forget(h);
    status_forget(h);
    pool_unmap(h);
  }
  if (known) {
    if (n && !sb_dead())
      ring_simple(SB_OP_RELEASE, h, n); /* R1: final release only by ring */
    return;
  }
  if (local_obj(h)) {
    sb_orig[1](&h);
    return;
  }
  if (!sb_dead())
    ring_simple(SB_OP_RELEASE, h, 1);
}

/* ----------------------------------------------------- marshal helpers */

static sb_w *
tw(void) {
  static __thread sb_w w;
  return &w;
}

#define BEGIN(op, P)                                                                                                   \
  sb_w *w = tw();                                                                                                      \
  sbw_reset(w, (op), (P), sizeof *(P))
#define PF(P, field) sbw_pf(w, offsetof(__typeof__(*(P)), field))
#define HIN(P, field) sbw_handle(w, PF(P, field), SB_H_IN, &(P)->field)
#define HOUT(P, field, kind) sbw_handle(w, PF(P, field), (kind), NULL)

static uint64_t
client_handle_new(void) {
  static _Atomic uint64_t next = 1;
  return SB_CLIENT_BIT | atomic_fetch_add(&next, 1);
}

/* register crossings of the OUT handles a sync call returned in params */
static void
register_outs(sb_w *w) {
  for (uint32_t i = 0; i < w->nhfix; i++) {
    uint32_t k = w->hfix[i].kind;
    if (k != SB_H_OUT_PLUS1 && k != SB_H_OUT_AUTORELEASED && k != SB_H_OUT_BORROWED)
      continue;
    uint32_t off = w->hfix[i].field_off;
    if (off < w->params_off || off + 8 > w->params_off + w->params_len)
      continue;
    uint64_t v;
    memcpy(&v, (uint8_t *)w->client_params + (off - w->params_off), 8);
    cross(v, (int)k);
  }
}

static int
refuse_local_in_call(sb_w *w, unsigned sel) {
  for (uint32_t i = 0; i < w->nhfix; i++) {
    uint64_t v;
    if (w->hfix[i].kind != SB_H_IN)
      continue;
    memcpy(&v, w->buf + w->hfix[i].field_off, 8);
    if (SB_IS_LOCAL(v)) {
      atomic_fetch_add(&st_local_in_call, 1);
      LOG("sel %u %s: proxy-local token %#llx passed to the daemon: refused", sel, sb_sel[sel].name,
          (unsigned long long)v);
      return 1;
    }
  }
  return 0;
}

/* sync call; fenced when the class says so or a client handle is an argument (R3) */
static NTSTATUS_T
sync_sel(sb_w *w, unsigned sel, int fenced) {
  if (refuse_local_in_call(w, sel))
    return ST_INVALID_HANDLE;
  NTSTATUS_T st = sync_call(w, fenced || w->client_in_params);
  /* the daemon took its +1 for every object it returned, whatever the
   * status, and the copy-back handed them to the caller: always owned */
  if (w->copied)
    register_outs(w);
  return st;
}

/* Slice 5: a fenced sync call with deadlines (P2-3, SB_MSG_BOUNDED): the
 * ordered synchronous answer of a call whose result the PE side acts on
 * (sel 167 done, sel 171 ENCODE encoder/ret, RESOLVE, the 166 retry). The
 * fence orders it after every record appended before it; the reply carries
 * what the daemon actually did. A client handle inside a chain never goes
 * (P1-2: the daemon dereferences chains untranslated). */
static NTSTATUS_T
sync_sel_bounded(sb_w *w, unsigned sel) {
  /* P2 (review v2): a call refused here was never sent; a stale flag from
   * this thread's previous call must not read as "sent, unanswered" */
  sync_unanswered = 0;
  if (w->client_in_chain) {
    atomic_fetch_add(&st_chain_violations, 1);
    LOG("BUG sel %u: %u client handle(s) inside a command chain: call dropped", sel, w->client_in_chain);
    return ST_INVALID_HANDLE;
  }
  if (refuse_local_in_call(w, sel))
    return ST_INVALID_HANDLE;
  NTSTATUS_T st = sync_call_ex(w, 1, 0, 1);
  if (w->copied)
    register_outs(w);
  return st;
}

/* P2-6: a label of len client bytes for the message's pointer field at
 * label_off, whose length field is at len_off. The length is checked
 * against what a message can carry before it is narrowed, and the length
 * field the daemon reads is set to exactly the bytes sent: a label too
 * long for a message goes as no label (pointer and length 0). */
#define SB_LABEL_MAX (64u << 10)
static void
sbw_label(sb_w *w, uint32_t label_off, uint32_t len_off, uint64_t label, uint64_t len, void *client_field) {
  if (w->oom)
    return; /* the message is never finished */
  uint64_t n = label && len && len <= SB_LABEL_MAX && (uint64_t)w->len + 16 + len < UINT32_MAX / 2 ? len : 0;
  if (n && !sbw_ptr(w, label_off, (const void *)(uintptr_t)label, (uint32_t)n, SB_IN, client_field))
    n = 0;
  if (!n && label && len) {
    uint64_t zero = 0;
    memcpy(w->buf + label_off, &zero, 8); /* never a PE pointer the daemon would read */
  }
  memcpy(w->buf + len_off, &n, 8);
}

static NTSTATUS_T
ring_sel(sb_w *w, unsigned sel) {
  if (refuse_local_in_call(w, sel))
    return ST_INVALID_HANDLE;
  return ring_call(w);
}

/* bypass creation; one fenced retry when it returned nil: releases still in
 * the ring may hold the memory (SPEC §3.2) */
static NTSTATUS_T
sync_create(unsigned sel, void *params, size_t len, void (*describe)(sb_w *, void *), uint64_t *ret) {
  NTSTATUS_T st = ST_UNSUCCESSFUL;
  for (int attempt = 0; attempt < 2; attempt++) {
    sb_w *w = tw();
    sbw_reset(w, sel, params, (uint32_t)len);
    describe(w, params);
    st = sync_sel(w, sel, attempt == 1);
    if (st || *ret)
      break;
  }
  return st;
}

/* bytes readable at p, at most want (clamped to the end of its VM region):
 * replaceRegion/getBytes sizes are estimates for block-compressed formats */
static uint64_t
readable(const void *p, uint64_t want) {
  mach_vm_address_t a = (mach_vm_address_t)p;
  mach_vm_size_t sz = 0;
  vm_region_basic_info_data_64_t info;
  mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64;
  mach_port_t obj = MACH_PORT_NULL;
  if (mach_vm_region(mach_task_self(), &a, &sz, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &cnt, &obj))
    return want;
  if (a > (mach_vm_address_t)p)
    return 0;
  uint64_t end = a + sz, have = end - (uint64_t)p;
  /* follow adjacent regions (a heap block may span several) */
  while (have < want) {
    mach_vm_address_t b = end;
    mach_vm_size_t s2 = 0;
    cnt = VM_REGION_BASIC_INFO_COUNT_64;
    if (mach_vm_region(mach_task_self(), &b, &s2, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &cnt, &obj) ||
        b != end || !(info.protection & VM_PROT_READ))
      break;
    end = b + s2;
    have = end - (uint64_t)p;
  }
  return have < want ? have : want;
}

/* MTLPixelFormat -> block width, height and bytes (1x1 for plain formats).
 * 0: not known here. */
static int
fmt_block(uint64_t f, uint32_t *bw, uint32_t *bh, uint32_t *bytes) {
  static const uint8_t astc[15][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {0, 0}, {8, 5}, {8, 6},
                                      {8, 8}, {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}};
  *bw = *bh = 1;
  if (f >= 1 && f <= 19)
    *bytes = 1;
  else if (f >= 20 && f <= 49)
    *bytes = 2;
  else if (f >= 50 && f <= 99)
    *bytes = 4;
  else if (f >= 100 && f <= 119)
    *bytes = 8;
  else if (f >= 120 && f <= 129)
    *bytes = 16;
  else if (f >= 130 && f <= 153) {
    *bw = *bh = 4;
    *bytes = (f <= 131 || f == 140 || f == 141) ? 8 : 16; /* BC1, BC4: 8 */
  } else if (f >= 160 && f <= 167) {
    *bw = (f - 160) % 4 < 2 ? 8 : 4; /* PVRTC 2 bpp: 8x4 blocks */
    *bh = 4;
    *bytes = 8;
  } else if (f >= 170 && f <= 183) {
    *bw = *bh = 4;
    *bytes = (f == 170 || f == 172 || f >= 180) ? 8 : 16; /* R11, ETC2 RGB8(A1): 8 */
  } else if ((f >= 186 && f <= 200) || (f >= 204 && f <= 218) || (f >= 222 && f <= 236)) {
    uint64_t base = f >= 222 ? 222 : f >= 204 ? 204 : 186;
    if (!astc[f - base][0])
      return 0;
    *bw = astc[f - base][0];
    *bh = astc[f - base][1];
    *bytes = 16;
  } else if (f == 240 || f == 241) {
    *bw = 2;
    *bytes = 4;
  } else if (f == 250)
    *bytes = 2;
  else if (f == 252 || f == 255 || f == 554 || f == 555)
    *bytes = 4;
  else if (f == 253)
    *bytes = 1;
  else if (f == 552 || f == 553)
    *bytes = 8;
  else
    return 0;
  return 1;
}

/* The bytes replaceRegion reads / getBytes writes: the last image's last
 * block row ends at its row bytes, not at bytes_per_row (r-opus slice1b:
 * the old estimate counted pixel rows, 4x for block formats, and copied
 * bytes_per_row past the end of the caller's buffer). fmt 0: unknown, the
 * last row counts bytes_per_row. */
static uint64_t
region_bytes(const struct unixcall_mtltexture_replaceregion *p, uint64_t fmt) {
  uint32_t bw = 1, bh = 1, bb = 0;
  int known = fmt && fmt_block(fmt, &bw, &bh, &bb);
  uint64_t w = p->size.width ? p->size.width : 1, h = p->size.height ? p->size.height : 1;
  uint64_t d = p->size.depth ? p->size.depth : 1;
  uint64_t rows = (h + bh - 1) / bh;
  uint64_t row = known ? (w + bw - 1) / bw * bb : p->bytes_per_row;
  if (!row)
    row = p->bytes_per_row;
  uint64_t image = (rows - 1) * p->bytes_per_row + row;
  return (d - 1) * (p->bytes_per_image ? p->bytes_per_image : rows * p->bytes_per_row) + image;
}

/* ------------------------------------------------- device constants */

/* r-opus slice1b P2: answers that never change for a device, one RTT each
 * per (selector, device, argument). Dropped when the device handle's proxy
 * refcount reaches 0. */
#define CONST_SLOTS 512u
struct const_ent {
  uint64_t sel, h, arg, ret;
};
static struct const_ent const_tab[CONST_SLOTS];
static uint64_t const_handles[8];
static os_unfair_lock const_lock = OS_UNFAIR_LOCK_INIT;

static int
const_sel(unsigned sel, int *has_arg) {
  switch (sel) {
  case 5:   /* recommendedMaxWorkingSetSize */
  case 50:  /* supportsBCTextureCompression */
  case 52:  /* hasUnifiedMemory */
  case 68:  /* supportsFXSpatialScaler */
  case 69:  /* supportsFXTemporalScaler */
  case 125: /* registryID */
    *has_arg = 0;
    return 1;
  case 24: /* minimumLinearTextureAlignmentForPixelFormat */
  case 49: /* supportsFamily */
  case 51: /* supportsTextureSampleCount */
    *has_arg = 1;
    return 1;
  default:
    return 0;
  }
}

static uint32_t
const_slot(uint64_t sel, uint64_t h, uint64_t arg) {
  uint64_t k = (h ^ (sel << 48) ^ (arg * 0x9e3779b97f4a7c15ull)) * 0xff51afd7ed558ccdull;
  return (uint32_t)(k >> 40) & (CONST_SLOTS - 1);
}

static int
const_get(unsigned sel, uint64_t h, uint64_t arg, uint64_t *ret) {
  int hit = 0;
  os_unfair_lock_lock(&const_lock);
  for (uint32_t n = 0, i = const_slot(sel, h, arg); n < 16; n++, i = (i + 1) & (CONST_SLOTS - 1)) {
    struct const_ent *e = &const_tab[i];
    if (!e->h)
      break;
    if (e->sel == sel && e->h == h && e->arg == arg) {
      *ret = e->ret;
      hit = 1;
      break;
    }
  }
  os_unfair_lock_unlock(&const_lock);
  return hit;
}

static void
const_put(unsigned sel, uint64_t h, uint64_t arg, uint64_t ret) {
  os_unfair_lock_lock(&const_lock);
  int known = 0, free_h = -1;
  for (int i = 0; i < 8; i++) {
    known |= const_handles[i] == h;
    if (!const_handles[i] && free_h < 0)
      free_h = i;
  }
  if (known || free_h >= 0) {
    if (!known)
      const_handles[free_h] = h;
    for (uint32_t n = 0, i = const_slot(sel, h, arg); n < 16; n++, i = (i + 1) & (CONST_SLOTS - 1))
      if (!const_tab[i].h) {
        const_tab[i] = (struct const_ent){sel, h, arg, ret};
        break;
      }
  }
  os_unfair_lock_unlock(&const_lock);
}

static void
const_forget(uint64_t h) {
  os_unfair_lock_lock(&const_lock);
  int known = 0;
  for (int i = 0; i < 8; i++)
    if (const_handles[i] == h) {
      const_handles[i] = 0;
      known = 1;
    }
  if (known) {
    /* rebuild without h (open addressing: no holes left behind) */
    struct const_ent keep[CONST_SLOTS];
    uint32_t nk = 0;
    for (uint32_t i = 0; i < CONST_SLOTS; i++)
      if (const_tab[i].h && const_tab[i].h != h)
        keep[nk++] = const_tab[i];
    memset(const_tab, 0, sizeof const_tab);
    for (uint32_t k = 0; k < nk; k++)
      for (uint32_t n = 0, i = const_slot(keep[k].sel, keep[k].h, keep[k].arg); n < 16; n++, i = (i + 1) & (CONST_SLOTS - 1))
        if (!const_tab[i].h) {
          const_tab[i] = keep[k];
          break;
        }
  }
  os_unfair_lock_unlock(&const_lock);
}

/* ------------------------------------------------------- shm buffers */

struct pregion {
  uint8_t *va;
  uint64_t len;
  mach_port_t entry;
  int state; /* 0 unused, 1 pool in use, 2 pool free, 3 transient in use */
};
static struct pregion *pregions;
static uint32_t pregion_n;
static os_unfair_lock region_lock = OS_UNFAIR_LOCK_INIT;
static uint64_t regions_freed_seen;

static void
regions_collect_locked(void) {
  uint64_t f = atomic_load_explicit(&ctl->regions_freed, memory_order_acquire);
  if (f == regions_freed_seen)
    return;
  regions_freed_seen = f;
  for (uint32_t wd = 0; wd < (pregion_n + 63) / 64; wd++) {
    uint64_t bits = atomic_exchange_explicit(&ctl->region_free[wd], 0, memory_order_acq_rel);
    while (bits) {
      uint32_t rid = wd * 64 + (uint32_t)__builtin_ctzll(bits);
      bits &= bits - 1;
      if (pregions[rid].state == 1)
        pregions[rid].state = 2; /* daemon dropped it: reusable (P1-5a) */
      else if (pregions[rid].state == 3)
        pregions[rid].state = 0; /* transient: number reusable, daemon unmapped it */
    }
  }
}

static int
region_alloc_locked(void) {
  if (!pregions)
    pregions = calloc(SB_REGIONS, sizeof *pregions);
  for (uint32_t i = 0; i < pregion_n; i++)
    if (pregions[i].state == 0)
      return (int)i;
  return pregion_n < SB_REGIONS ? (int)pregion_n++ : -1;
}

static int
region_map(uint32_t rid, mach_port_t entry, uint64_t len, int transient) {
  sb_ctl_msg q;
  sb_ctl_rcv r;
  sb_ctl_init(&q, SB_CTL_REGION_MAP);
  q.a[0] = rid;
  q.a[1] = (int64_t)len;
  q.a[2] = transient;
  q.p[0].name = entry;
  return ctl_call(&q, &r) == KERN_SUCCESS;
}

struct newbuf_params {
  struct WMTBufferInfo info;
  uint64_t ret;
};

static NTSTATUS_T
newbuf_region(uint64_t device, uint32_t rid, uint64_t len, struct WMTBufferInfo *info, uint64_t *ret) {
  struct newbuf_params np = {*info, 0};
  sb_w *w = tw();
  sbw_reset(w, SB_OP_NEWBUF_REGION, &np, sizeof np);
  struct sb_msg *m = sbw_msg(w);
  m->aux[0] = device;
  m->aux[1] = rid;
  m->aux[2] = 0;
  m->aux[3] = len;
  NTSTATUS_T st = sync_call(w, 0);
  if (st)
    return st;
  *ret = np.ret;
  info->gpu_address = np.info.gpu_address;
  return ST_SUCCESS;
}

/* Proxy [a + off, a + off + len) shown at offset off of daemon wrap region
 * rid, one SB_CTL_REGION_REMAP per VM entry: a memory entry stops at the
 * first entry boundary, and Wine's VM_RemapPages leaves one guest buffer as
 * many entries (split-bridge-s2-smoke: kr=0, short size, black screen). A
 * reserved no-access stretch stays no access there (counted in *holes);
 * unmapped or read-only memory fails. KERN_SUCCESS or the first error. */
static kern_return_t
region_mirror(uint32_t rid, uint64_t a, uint64_t off, uint64_t len, uint64_t *holes) {
  while (len) {
    memory_object_size_t sz = len;
    mach_port_t entry = MACH_PORT_NULL;
    kern_return_t kr =
        mach_make_memory_entry_64(mach_task_self(), &sz, a + off, VM_PROT_READ | VM_PROT_WRITE, &entry, MACH_PORT_NULL);
    if (kr || !sz) {
      if (entry != MACH_PORT_NULL)
        mach_port_deallocate(mach_task_self(), entry);
      entry = MACH_PORT_NULL;
      mach_vm_address_t ra = a + off;
      mach_vm_size_t rs = 0;
      vm_region_basic_info_data_64_t bi;
      mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64;
      mach_port_t obj = MACH_PORT_NULL;
      if (mach_vm_region(mach_task_self(), &ra, &rs, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&bi, &cnt, &obj) ||
          ra > a + off || (bi.protection & (VM_PROT_READ | VM_PROT_WRITE)))
        return kr ? kr : KERN_INVALID_ADDRESS;
      sz = ra + rs - (a + off);
      if (holes)
        (*holes)++;
    }
    if (sz > len)
      sz = len;
    if (sz & (SB_PAGE - 1)) {
      if (entry != MACH_PORT_NULL)
        mach_port_deallocate(mach_task_self(), entry);
      return KERN_INVALID_ADDRESS;
    }
    sb_ctl_msg q;
    sb_ctl_rcv rr;
    sb_ctl_init(&q, SB_CTL_REGION_REMAP);
    q.a[0] = rid;
    q.a[1] = (int64_t)off;
    q.a[2] = (int64_t)sz;
    q.p[0].name = entry;
    kr = ctl_call(&q, &rr);
    if (entry != MACH_PORT_NULL)
      mach_port_deallocate(mach_task_self(), entry);
    if (kr)
      return kr;
    off += sz;
    len -= sz;
  }
  return KERN_SUCCESS;
}

/* Device::wrap's pages [a, a + length) as a daemon wrap region: its number,
 * or -1 (counted; the first few logged, a refused wrap is retried by the
 * title every frame). One VM entry maps whole; several go into one region
 * the daemon reserves, piece by piece, under region_lock so a concurrent
 * VM_RemapPages mirror lands after them. */
static int
wrap_export(uint64_t a, uint64_t length) {
  uint64_t len = (length + SB_PAGE - 1) & ~(uint64_t)(SB_PAGE - 1);
  memory_object_size_t sz = len;
  mach_port_t entry = MACH_PORT_NULL;
  kern_return_t kr = KERN_INVALID_ADDRESS;
  if (!(a & (SB_PAGE - 1)) && len)
    kr = mach_make_memory_entry_64(mach_task_self(), &sz, a, VM_PROT_READ | VM_PROT_WRITE, &entry, MACH_PORT_NULL);
  int whole = !kr && sz == len;
  if (!whole && entry != MACH_PORT_NULL) {
    mach_port_deallocate(mach_task_self(), entry);
    entry = MACH_PORT_NULL;
  }
  int rid = -1;
  uint64_t holes = 0;
  if (whole || (len && !(a & (SB_PAGE - 1)))) {
    os_unfair_lock_lock(&region_lock);
    regions_collect_locked();
    rid = region_alloc_locked();
    if (rid >= 0)
      pregions[rid] = (struct pregion){(uint8_t *)a, len, MACH_PORT_NULL, 3};
    if (rid >= 0 && whole) {
      os_unfair_lock_unlock(&region_lock);
      kr = region_map((uint32_t)rid, entry, len, 1) ? KERN_SUCCESS : KERN_FAILURE;
    } else if (rid >= 0) {
      /* entry NULL: the daemon reserves [va, va + len) with no access */
      kr = region_map((uint32_t)rid, MACH_PORT_NULL, len, 1) ? KERN_SUCCESS : KERN_FAILURE;
      int mapped = !kr;
      if (mapped)
        kr = region_mirror((uint32_t)rid, a, 0, len, &holes);
      os_unfair_lock_unlock(&region_lock);
      if (mapped && kr) {
        /* no device: the daemon unmaps the region and frees its number */
        struct WMTBufferInfo none = {0};
        uint64_t ret = 0;
        newbuf_region(0, (uint32_t)rid, len, &none, &ret);
        rid = -2;
      }
    } else {
      os_unfair_lock_unlock(&region_lock);
      kr = KERN_RESOURCE_SHORTAGE;
    }
    if (kr && rid >= 0)
      pregions[rid].state = 0; /* the daemon never mapped it */
  }
  if (entry != MACH_PORT_NULL)
    mach_port_deallocate(mach_task_self(), entry);
  if (kr || rid < 0) {
    atomic_fetch_add(&st_wrap_refused, 1);
    static _Atomic int warned;
    if (atomic_fetch_add(&warned, 1) < 16)
      LOG("wrap %#llx+%#llx: export kr=%d size %#llx: refused", (unsigned long long)a, (unsigned long long)length, kr,
          (unsigned long long)sz);
    return -1;
  }
  if (!whole) {
    atomic_fetch_add(&st_wrap_pieced, 1);
    atomic_fetch_add(&st_wrap_holes, holes);
  }
  return rid;
}

static NTSTATUS_T
newbuffer(struct unixcall_mtldevice_newbuffer *p) {
  struct WMTBufferInfo *info = p->info.ptr;
  uint64_t storage = (uint64_t)info->options & 0xf0;
  p->ret = 0;
  if (info->memory.ptr) {
    /* Device::wrap: export exactly these pages, per wrap (r-opus P1-5b) */
    atomic_fetch_add(&st_wrap, 1);
    int rid = wrap_export((uint64_t)info->memory.ptr, info->length);
    if (rid < 0)
      return ST_SUCCESS;
    NTSTATUS_T st = newbuf_region(p->device, (uint32_t)rid, info->length, info, &p->ret);
    cross(p->ret, SB_H_OUT_PLUS1);
    return st;
  }
  if (storage == WMTResourceStorageModePrivate || storage == WMTResourceStorageModeMemoryless) {
    struct unixcall_mtldevice_newbuffer *P = p;
    for (int attempt = 0; attempt < 2; attempt++) {
      BEGIN(18, P);
      HIN(P, device);
      sbw_ptr(w, PF(P, info), info, sizeof *info, SB_INOUT, &P->info.ptr);
      HOUT(P, ret, SB_H_OUT_PLUS1);
      NTSTATUS_T st = sync_sel(w, 18, attempt == 1);
      if (st || p->ret)
        return st;
    }
    return ST_SUCCESS;
  }
  /* Shared (or Managed) with ptr == 0: a shm region the proxy and the daemon
   * both map; slot reuse only after the daemon NoCopy deallocator (P1-5a) */
  uint64_t len = (info->length + SB_PAGE - 1) & ~(uint64_t)(SB_PAGE - 1);
  if (!len)
    len = SB_PAGE;
  os_unfair_lock_lock(&region_lock);
  regions_collect_locked();
  int rid = -1;
  for (uint32_t i = 0; pregions && i < pregion_n; i++)
    if (pregions[i].state == 2 && pregions[i].len == len) {
      rid = (int)i;
      break;
    }
  int fresh = rid < 0;
  if (fresh)
    rid = region_alloc_locked();
  if (rid >= 0)
    pregions[rid].state = 1;
  os_unfair_lock_unlock(&region_lock);
  if (rid < 0)
    return ST_NO_MEMORY;
  if (fresh) {
    mach_port_t entry;
    uint8_t *va = shm_create(len, &entry);
    if (!va || !region_map((uint32_t)rid, entry, len, 0)) {
      if (va)
        mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)va, len);
      pregions[rid].state = 0;
      return ST_NO_MEMORY;
    }
    pregions[rid].va = va;
    pregions[rid].len = len;
    pregions[rid].entry = entry;
    atomic_fetch_add(&st_shm_new, 1);
  } else {
    memset(pregions[rid].va, 0, len); /* newBufferWithLength: zero-filled */
    atomic_fetch_add(&st_shm_reuse, 1);
  }
  /* the whole page-rounded region: NoCopy refuses a length that is not a
   * page multiple, so small buffers came back nil (r-opus slice1b) */
  NTSTATUS_T st = newbuf_region(p->device, (uint32_t)rid, len, info, &p->ret);
  if (st || !p->ret) {
    pregions[rid].state = 2;
    return st;
  }
  info->memory.ptr = pregions[rid].va; /* the proxy's VA; gpu_address from the daemon */
  cross(p->ret, SB_H_OUT_PLUS1);
  return ST_SUCCESS;
}

/* ------------------------------------------------------- VM_ThreadQos */

/* Whether the daemon's table holds selector `sel` (178 or 179), not only
 * reaches it: the SB_HELLO_* bit its HELLO gives. A daemon that gives none
 * (before W12-211) is judged by its table length for 178 alone, which every
 * W12-200 daemon fills, and never holds 179. */
static int
daemon_holds(unsigned sel) {
  if (daemon_unix_count <= sel)
    return 0;
  if (!(daemon_selectors & SB_HELLO_SELECTORS))
    return sel == VM_UNIX_NEW_COMPUTE_PSO_TG_CAP;
  uint64_t bit = sel == VM_UNIX_NEW_COMPUTE_PSO_TG_CAP ? SB_HELLO_SEL_178
                 : sel == VM_UNIX_NEW_MESH_PSO_TG_CAP  ? SB_HELLO_SEL_179
                                                       : 0;
  return (daemon_selectors & bit) != 0;
}

/* Selector 170 (VM_ThreadQos) runs in process, but its
 * VM_THREAD_QOS_TG_CAP_E2E and VM_THREAD_QOS_MESH_TG_CAP_E2E bits answer for
 * the whole bridge: the PE side asks one before it calls selector 178 or 179
 * and before the run's failure fingerprint (pso-failed.txt) takes the cap in.
 * So a bit comes back only when the proxy's table (the in-process handler) and
 * the daemon's (daemon_holds: its HELLO's SB_HELLO_* bit, a2 alone for 178
 * from a daemon before W12-211) both hold its selector. Only a call that asks
 * starts the daemon; an ordinary QoS call, on any thread, stays in process. */
static NTSTATUS_T
thread_qos(void *params) {
  struct vm_thread_qos_params *p = params;
  const uint32_t bits = VM_THREAD_QOS_TG_CAP_E2E | VM_THREAD_QOS_MESH_TG_CAP_E2E;
  uint32_t ask = p->valid & bits;
  NTSTATUS_T st = sb_orig[170](params);
  if (st)
    return st;
  uint32_t keep = 0;
  if (ask && sb_ensure()) {
    if (daemon_holds(VM_UNIX_NEW_COMPUTE_PSO_TG_CAP))
      keep |= VM_THREAD_QOS_TG_CAP_E2E;
    if (SB_UNIX_COUNT > VM_UNIX_NEW_MESH_PSO_TG_CAP && daemon_holds(VM_UNIX_NEW_MESH_PSO_TG_CAP))
      keep |= VM_THREAD_QOS_MESH_TG_CAP_E2E;
  }
  p->valid &= ~(bits & ~(ask & keep));
  return st;
}

/* ----------------------------------------------------- VM_RemapPages */

/* r-opus slice1b: VM_RemapPages (sel 172) runs here, in the Wine process,
 * as before; then every replaced range that overlaps a wrap region the
 * daemon maps gets the same replacement there: a memory entry of the
 * proxy's pages as they are now (so the src pages, shared), mapped FIXED |
 * OVERWRITE over the daemon's copy, or no access for src 0 (native-ipc-ping
 * EXP3 mechanism). The proxy holds region_lock for the whole batch, so no
 * wrap region number is reused under it. Buffers the GPU already holds keep
 * their pages, as in process (SPEC 6.2: wrappers belong over the stable
 * alias, not over remapped VA). */
static NTSTATUS_T
remap_pages(struct vm_remap_pages_params *p) {
  NTSTATUS_T st = sb_orig[172](p);
  atomic_fetch_add(&st_remap_calls, 1);
  if (!ctl || sb_dead() || !p->done || !p->ranges)
    return st;
  const struct vm_remap_range *rg = (const struct vm_remap_range *)(uintptr_t)p->ranges;
  uint64_t lo = UINT64_MAX, hi = 0;
  for (uint32_t i = 0; i < p->done; i++) {
    if (rg[i].dst < lo)
      lo = rg[i].dst;
    if (rg[i].dst + rg[i].len > hi)
      hi = rg[i].dst + rg[i].len;
  }
  os_unfair_lock_lock(&region_lock);
  /* wrap regions inside the batch's span: one scan per batch */
  uint32_t nw = 0, capw = 0, *wraps = NULL;
  for (uint32_t i = 0; pregions && i < pregion_n; i++) {
    const struct pregion *r = &pregions[i];
    if (r->state != 3 || (uint64_t)r->va >= hi || (uint64_t)r->va + r->len <= lo)
      continue;
    if (nw == capw) {
      capw = capw ? capw * 2 : 16;
      uint32_t *n = realloc(wraps, capw * sizeof *n);
      if (!n)
        break;
      wraps = n;
    }
    wraps[nw++] = i;
  }
  for (uint32_t i = 0; i < p->done && nw; i++) {
    for (uint32_t k = 0; k < nw; k++) {
      const struct pregion *r = &pregions[wraps[k]];
      uint64_t a = (uint64_t)r->va, b = a + r->len;
      uint64_t s0 = rg[i].dst > a ? rg[i].dst : a, s1 = rg[i].dst + rg[i].len < b ? rg[i].dst + rg[i].len : b;
      if (s0 >= s1 || r->state != 3)
        continue;
      /* host pages (16 KiB) on both sides: the overlap is too */
      kern_return_t kr;
      if (rg[i].src) {
        kr = region_mirror(wraps[k], a, s0 - a, s1 - s0, NULL);
      } else {
        sb_ctl_msg q;
        sb_ctl_rcv rr;
        sb_ctl_init(&q, SB_CTL_REGION_REMAP);
        q.a[0] = wraps[k];
        q.a[1] = (int64_t)(s0 - a);
        q.a[2] = (int64_t)(s1 - s0);
        kr = ctl_call(&q, &rr);
      }
      if (kr) {
        atomic_fetch_add(&st_remap_failed, 1);
        static _Atomic int warned;
        if (atomic_fetch_add(&warned, 1) < 8)
          LOG("remap mirror %#llx+%#llx (region %u): kr=%d", (unsigned long long)s0, (unsigned long long)(s1 - s0),
              wraps[k], kr);
      } else {
        atomic_fetch_add(&st_remap_mirrored, 1);
      }
    }
  }
  os_unfair_lock_unlock(&region_lock);
  free(wraps);
  return st;
}

/* ----------------------------------------------------- VM_PoolHeapNew */

/* Slice 4: a pool section's heap and buffer are made in the daemon (sel 169,
 * sync); the buffer's contents, daemon memory, are then shown in the proxy so
 * xmem can VM_RemapPages them over the section's alias as in process. One
 * reservation, then one memory entry per daemon VM piece mapped over it
 * (SB_CTL_POOL_EXPORT; an entry stops at the first VM entry boundary). The
 * mapping lives until the buffer's last proxy reference goes (pool_unmap). */
#define POOL_MAPS 64u
#define POOL_ALIGN (64ull << 10) /* the title's pool page; HOST_PAGE would do */
struct pool_map {
  uint64_t buffer, va, len;
};
static os_unfair_lock poolmap_lock = OS_UNFAIR_LOCK_INIT;
static struct pool_map pool_maps[POOL_MAPS];

/* daemon [a, a + len) at a fresh proxy address, or 0 (*kr_out) */
static uint64_t
pool_map_in(uint64_t a, uint64_t len, kern_return_t *kr_out, uint32_t *pieces) {
  mach_vm_address_t base = 0;
  kern_return_t kr = mach_vm_map(mach_task_self(), &base, len, POOL_ALIGN - 1, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0,
                                 FALSE, VM_PROT_NONE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
  if (kr)
    base = 0;
  uint64_t off = 0;
  *pieces = 0;
  while (!kr && off < len) {
    sb_ctl_msg q;
    sb_ctl_rcv r;
    memset(&r, 0, sizeof r);
    sb_ctl_init(&q, SB_CTL_POOL_EXPORT);
    q.a[0] = (int64_t)(a + off);
    q.a[1] = (int64_t)(len - off);
    kr = ctl_call(&q, &r);
    mach_port_t entry = kr ? MACH_PORT_NULL : r.m.p[0].name;
    uint64_t got = (uint64_t)r.m.a[0];
    if (!kr && (entry == MACH_PORT_NULL || !got || got > len - off || (got & (SB_PAGE - 1))))
      kr = KERN_INVALID_ADDRESS;
    if (!kr) {
      mach_vm_address_t at = base + off;
      kr = mach_vm_map(mach_task_self(), &at, got, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, entry, 0, FALSE,
                       VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
      if (!kr && at != base + off)
        kr = KERN_INVALID_ADDRESS;
      if (!kr) {
        off += got;
        (*pieces)++;
      }
    }
    if (entry != MACH_PORT_NULL)
      mach_port_deallocate(mach_task_self(), entry);
  }
  *kr_out = kr;
  if (kr && base) {
    mach_vm_deallocate(mach_task_self(), base, len);
    base = 0;
  }
  return base;
}

static void
pool_unmap(uint64_t h) {
  uint64_t va = 0, len = 0;
  os_unfair_lock_lock(&poolmap_lock);
  for (unsigned i = 0; i < POOL_MAPS; i++)
    if (pool_maps[i].buffer == h && pool_maps[i].va) {
      va = pool_maps[i].va;
      len = pool_maps[i].len;
      pool_maps[i] = (struct pool_map){0};
      break;
    }
  os_unfair_lock_unlock(&poolmap_lock);
  if (va)
    mach_vm_deallocate(mach_task_self(), va, len);
}

static NTSTATUS_T
pool_heap_new(struct vm_pool_heap_params *P) {
  BEGIN(169, P);
  HIN(P, device);
  HOUT(P, heap, SB_H_OUT_PLUS1);
  HOUT(P, buffer, SB_H_OUT_PLUS1);
  NTSTATUS_T st = sync_sel(w, 169, 0);
  if (st || P->status != VM_POOL_HEAP_OK)
    return st; /* Rust counts the reason; no heap crossed */
  uint64_t daemon_va = P->contents;
  uint64_t len = (P->length + SB_PAGE - 1) & ~(uint64_t)(SB_PAGE - 1);
  kern_return_t kr = KERN_INVALID_ARGUMENT;
  uint32_t pieces = 0;
  uint64_t va = P->buffer && daemon_va && !(daemon_va & (SB_PAGE - 1)) ? pool_map_in(daemon_va, len, &kr, &pieces) : 0;
  if (va) {
    int kept = 0;
    os_unfair_lock_lock(&poolmap_lock);
    for (unsigned i = 0; i < POOL_MAPS && !kept; i++)
      if (!pool_maps[i].va) {
        pool_maps[i] = (struct pool_map){P->buffer, va, len};
        kept = 1;
      }
    os_unfair_lock_unlock(&poolmap_lock);
    if (!kept) {
      mach_vm_deallocate(mach_task_self(), va, len);
      va = 0;
      kr = KERN_RESOURCE_SHORTAGE;
    }
  }
  if (!va) {
    /* Rust falls back to anonymous memory for this section (NoContents) */
    atomic_fetch_add(&st_pool_refused, 1);
    static _Atomic int warned;
    if (atomic_fetch_add(&warned, 1) < 8)
      LOG("pool heap %llu MiB: daemon contents %#llx not mapped here (kr=%d): refused",
          (unsigned long long)(P->length >> 20), (unsigned long long)daemon_va, kr);
    release_handle(P->buffer);
    release_handle(P->heap);
    P->heap = P->buffer = P->contents = P->gpu_address = 0;
    P->status = VM_POOL_HEAP_NO_CONTENTS;
    return ST_SUCCESS;
  }
  P->contents = va;
  atomic_fetch_add(&st_pool_made, 1);
  atomic_fetch_add(&st_pool_pieces, pieces);
  atomic_fetch_add(&st_pool_bytes, len);
  LOG("pool heap %llu MiB: daemon %#llx shown at %#llx in %u piece(s), gpu %#llx", (unsigned long long)(len >> 20),
      (unsigned long long)daemon_va, (unsigned long long)va, pieces, (unsigned long long)P->gpu_address);
  return ST_SUCCESS;
}

/* ------------------------------------- command buffer terminal status */

/* Slice 4: waitUntilCompleted (sel 13) comes back with the buffer's status
 * (reply aux[1], aux[2] = 1); a Completed or Error status never changes, so
 * the status call right after it (sel 14, windows.rs) is answered here
 * instead of a fenced round trip. Dropped at the handle's final release (a
 * daemon address can name another buffer later; client handles never do). */
#define STATUS_SLOTS 1024u
struct status_ent {
  uint64_t h, status;
};
static os_unfair_lock status_lock = OS_UNFAIR_LOCK_INIT;
static struct status_ent status_cache[STATUS_SLOTS];

static uint32_t
status_slot(uint64_t h) {
  return (uint32_t)(ref_hash(h) & (STATUS_SLOTS - 1));
}

static void
status_put(uint64_t h, uint64_t status) {
  if (!h || status < WMTCommandBufferStatusCompleted || status > WMTCommandBufferStatusError)
    return;
  os_unfair_lock_lock(&status_lock);
  status_cache[status_slot(h)] = (struct status_ent){h, status};
  os_unfair_lock_unlock(&status_lock);
}

static int
status_get(uint64_t h, uint64_t *status) {
  int hit = 0;
  os_unfair_lock_lock(&status_lock);
  struct status_ent *e = &status_cache[status_slot(h)];
  if (h && e->h == h) {
    *status = e->status;
    hit = 1;
  }
  os_unfair_lock_unlock(&status_lock);
  return hit;
}

static void
status_forget(uint64_t h) {
  os_unfair_lock_lock(&status_lock);
  struct status_ent *e = &status_cache[status_slot(h)];
  if (e->h == h)
    *e = (struct status_ent){0};
  os_unfair_lock_unlock(&status_lock);
}

/* ------------------------------------------ currentAllocatedSize */

/* Slice 4: the daemon's last published reading (split_proto.h alloc_*),
 * when it is still current: same device, taken with every RELEASE appended
 * so far executed, and after the last sync creation. What a round trip
 * fenced on the last RELEASE would answer (r-opus slice1b P2), less the
 * creations still running on other threads, as in process. */
static int
alloc_cached(uint64_t device, uint64_t fence, uint64_t *out) {
  for (int tries = 0; tries < 4; tries++) {
    uint64_t s1 = atomic_load_explicit(&ctl->alloc_seq, memory_order_acquire);
    if (!s1)
      return 0; /* nothing published yet */
    if (s1 & 1)
      continue;
    uint64_t d = atomic_load_explicit(&ctl->alloc_device, memory_order_relaxed);
    uint64_t v = atomic_load_explicit(&ctl->alloc_value, memory_order_relaxed);
    uint64_t e = atomic_load_explicit(&ctl->alloc_exec, memory_order_relaxed);
    uint64_t g = atomic_load_explicit(&ctl->alloc_gen, memory_order_relaxed);
    atomic_thread_fence(memory_order_acquire);
    if (atomic_load_explicit(&ctl->alloc_seq, memory_order_relaxed) != s1)
      continue;
    if (d != device || e < fence || g != atomic_load_explicit(&ctl->create_done, memory_order_acquire))
      return 0;
    *out = v;
    return 1;
  }
  return 0;
}

/* ------------------------------------------------------- fence pool */

static os_unfair_lock fence_lock = OS_UNFAIR_LOCK_INIT;
static uint64_t fence_pool[64], fence_device;
static int fence_n;

static NTSTATUS_T
new_fence(struct unixcall_generic_obj_obj_ret *p) {
  /* r-opus P1-2: daemon handles from a pool, one RTT per 64 fences */
  os_unfair_lock_lock(&fence_lock);
  if (fence_device != p->handle)
    fence_n = 0; /* one device in practice; a new one starts a new pool */
  if (!fence_n) {
    uint64_t got[64] = {0};
    sb_w *w = tw();
    sbw_reset(w, SB_OP_NEW_FENCES, got, sizeof got);
    sbw_msg(w)->aux[0] = p->handle;
    NTSTATUS_T st = sync_call(w, 0);
    if (st) {
      os_unfair_lock_unlock(&fence_lock);
      return st;
    }
    for (int i = 63; i >= 0; i--)
      if (got[i])
        fence_pool[fence_n++] = got[i];
    fence_device = p->handle;
  }
  p->ret = fence_n ? fence_pool[--fence_n] : 0;
  os_unfair_lock_unlock(&fence_lock);
  cross(p->ret, SB_H_OUT_PLUS1);
  return ST_SUCCESS;
}

/* ----------------------------------------------------------- present */

struct pswap {
  uint64_t layer, device;
  CALayer *host;
  IOSurfaceRef surf[SB_SWAP_IMAGES];
  uint64_t tex[SB_SWAP_IMAGES];
  uint64_t submitted[SB_SWAP_IMAGES];
  int acquired[SB_SWAP_IMAGES];
  uint64_t w, h;
  uint32_t fmt;
  uint64_t mtl_format; /* what the daemon textures report */
  struct WMTLayerProps props;
  int has_props;
  uint64_t seen;
  uint64_t gen; /* bumped per swap_build: drawables of an older build are stale */
};
static struct pswap pswaps[SB_SWAPCHAINS];
static pthread_mutex_t present_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t present_cond = PTHREAD_COND_INITIALIZER;

static int
swap_for_layer(uint64_t layer, int create) {
  for (int i = 0; i < (int)SB_SWAPCHAINS; i++)
    if (pswaps[i].layer == layer)
      return i;
  if (create)
    for (int i = 0; i < (int)SB_SWAPCHAINS; i++)
      if (!pswaps[i].layer) {
        pswaps[i].layer = layer;
        return i;
      }
  return -1;
}

static void
on_main(dispatch_block_t b) {
  if ([NSThread isMainThread])
    b();
  else
    dispatch_async(dispatch_get_main_queue(), b);
}

/* (Re)makes the daemon IOSurfaces for this layer's drawable size. Caller
 * holds present_mutex. */
static int
swap_build(int sc) {
  struct pswap *s = &pswaps[sc];
  sb_ctl_msg q;
  sb_ctl_rcv r;
  sb_ctl_init(&q, SB_CTL_SWAPCHAIN);
  q.a[0] = sc;
  q.a[1] = (int64_t)s->props.drawable_width;
  q.a[2] = (int64_t)s->props.drawable_height;
  q.a[3] = s->props.pixel_format;
  q.a[4] = (int64_t)s->device;
  if (ctl_call(&q, &r)) {
    LOG("swapchain %d %llux%llu: daemon refused", sc, (unsigned long long)s->props.drawable_width,
        (unsigned long long)s->props.drawable_height);
    return 0;
  }
  for (unsigned i = 0; i < SB_SWAP_IMAGES; i++) {
    if (s->tex[i])
      release_handle(s->tex[i]); /* the swapchain's base reference */
    if (s->surf[i])
      CFRelease(s->surf[i]);
    s->surf[i] = IOSurfaceLookupFromMachPort(r.m.p[i].name);
    mach_port_deallocate(mach_task_self(), r.m.p[i].name);
    s->tex[i] = (uint64_t)r.m.a[i];
    cross(s->tex[i], SB_H_OUT_PLUS1); /* base reference: Rust's retains/releases never reach 0 */
    s->submitted[i] = atomic_load(&ctl->present[sc].img_done[i]);
    s->acquired[i] = 0;
  }
  s->gen++;
  s->w = s->props.drawable_width;
  s->h = s->props.drawable_height;
  s->mtl_format = (uint64_t)r.m.a[3];
  s->fmt = s->props.pixel_format;
  CALayer *host = s->host;
  uint32_t cv = (uint32_t)r.m.a[4];
  on_main(^{
    host.contentsFormat = cv == 'RGhA' ? kCAContentsFormatRGBA16Float : kCAContentsFormatRGBA8Uint;
  });
  return 1;
}

static void *
present_thread(void *arg) {
  (void)arg;
  pthread_setname_np("vm-split-present");
  uint64_t last[SB_SWAPCHAINS] = {0};
  uint64_t next_stats = sb_now_ns() + 5000000000ull;
  while (!sb_dead()) {
    if (sb_now_ns() >= next_stats) {
      sb_stats_line(0);
      next_stats += 5000000000ull;
    }
    mach_timespec_t ts = {0, SB_WAIT_MS * 1000000u};
    semaphore_timedwait(present_sem, ts);
    pthread_mutex_lock(&present_mutex);
    for (int sc = 0; sc < (int)SB_SWAPCHAINS; sc++) {
      struct pswap *s = &pswaps[sc];
      uint64_t c = atomic_load_explicit(&ctl->present[sc].done_ctr, memory_order_acquire);
      if (!s->layer || c == last[sc])
        continue;
      last[sc] = c;
      uint32_t img = atomic_load_explicit(&ctl->present[sc].done_image, memory_order_relaxed);
      if (img >= SB_SWAP_IMAGES || !s->surf[img])
        continue;
      IOSurfaceRef surf = (IOSurfaceRef)CFRetain(s->surf[img]);
      CALayer *host = s->host;
      on_main(^{
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        host.contents = (__bridge id)surf;
        [CATransaction commit];
        CFRelease(surf);
      });
    }
    pthread_cond_broadcast(&present_cond);
    pthread_mutex_unlock(&present_mutex);
  }
  pthread_mutex_lock(&present_mutex);
  pthread_cond_broadcast(&present_cond);
  pthread_mutex_unlock(&present_mutex);
  return NULL;
}

static NTSTATUS_T
layer_set_props(struct unixcall_generic_obj_constptr_noret *p) {
  const struct WMTLayerProps *props = p->arg.ptr;
  struct WMTLayerProps local = *props;
  local.device = 0; /* r-opus P2-2: a daemon pointer means nothing here */
  struct unixcall_generic_obj_constptr_noret lp = *p;
  lp.arg.ptr = &local;
  NTSTATUS_T st = sb_orig[70](&lp);
  pthread_mutex_lock(&present_mutex);
  int sc = swap_for_layer(p->handle, 1);
  if (sc < 0) {
    pthread_mutex_unlock(&present_mutex);
    LOG("more than %u layers", SB_SWAPCHAINS);
    return ST_NO_MEMORY;
  }
  struct pswap *s = &pswaps[sc];
  s->props = *props;
  s->has_props = 1;
  if (props->device)
    s->device = props->device;
  if (!s->host) {
    CAMetalLayer *layer = (CAMetalLayer *)p->handle;
    __block CALayer *host = nil;
    dispatch_block_t make = ^{
      host = [[CALayer layer] retain];
      host.frame = layer.bounds;
      host.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
      host.contentsGravity = kCAGravityResize;
      host.opaque = YES;
      [layer addSublayer:host];
    };
    if ([NSThread isMainThread])
      make();
    else
      dispatch_sync(dispatch_get_main_queue(), make);
    s->host = host;
  }
  if (s->device && props->drawable_width && props->drawable_height &&
      (s->w != props->drawable_width || s->h != props->drawable_height || s->fmt != props->pixel_format))
    swap_build(sc);
  pthread_mutex_unlock(&present_mutex);
  return st;
}

static NTSTATUS_T
layer_get_props(struct unixcall_generic_obj_ptr_noret *p) {
  NTSTATUS_T st = sb_orig[71](p);
  struct WMTLayerProps *props = p->arg.ptr;
  pthread_mutex_lock(&present_mutex);
  int sc = swap_for_layer(p->handle, 0);
  if (sc >= 0)
    props->device = pswaps[sc].device; /* mirror */
  pthread_mutex_unlock(&present_mutex);
  return st;
}

static NTSTATUS_T
next_drawable(struct unixcall_generic_obj_obj_ret *p) {
  p->ret = 0;
  pthread_mutex_lock(&present_mutex);
  int sc = swap_for_layer(p->handle, 0);
  if (sc < 0 || !pswaps[sc].surf[0]) {
    pthread_mutex_unlock(&present_mutex);
    return ST_SUCCESS; /* nil, as CAMetalLayer without a device */
  }
  struct pswap *s = &pswaps[sc];
  uint64_t deadline = sb_now_ns() + 1000000000ull; /* CAMetalLayer waits up to 1 s */
  int img = -1;
  while (img < 0 && !sb_dead()) {
    for (unsigned i = 0; i < SB_SWAP_IMAGES && img < 0; i++) {
      uint64_t done = atomic_load_explicit(&ctl->present[sc].img_done[i], memory_order_acquire);
      if (!s->acquired[i] && done >= s->submitted[i] && !IOSurfaceIsInUse(s->surf[i]))
        img = (int)i;
    }
    if (img >= 0 || sb_now_ns() > deadline)
      break;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_nsec += 2000000;
    if (ts.tv_nsec >= 1000000000) {
      ts.tv_sec++;
      ts.tv_nsec -= 1000000000;
    }
    pthread_cond_timedwait(&present_cond, &present_mutex, &ts);
  }
  if (img >= 0) {
    s->acquired[img] = 1;
    uint64_t t = token_new(TK_DRAWABLE);
    struct token *tk = token_get(t, TK_DRAWABLE);
    tk->swap = sc;
    tk->image = img;
    tk->gen = s->gen;
    p->ret = t;
  }
  pthread_mutex_unlock(&present_mutex);
  if (p->ret)
    pool_add(p->ret); /* autoreleased, as nextDrawable */
  return ST_SUCCESS;
}

/* r-opus slice1b: a drawable released without a present gives its image
 * back, as CAMetalLayer does; nextDrawable would otherwise wait 1 s and
 * return nil once every image was dropped. */
static void
drawable_dropped(int sc, int img, uint64_t gen) {
  if (sc < 0 || sc >= (int)SB_SWAPCHAINS || img < 0 || img >= (int)SB_SWAP_IMAGES)
    return;
  pthread_mutex_lock(&present_mutex);
  struct pswap *s = &pswaps[sc];
  if (s->gen == gen && s->acquired[img]) {
    s->acquired[img] = 0;
    atomic_fetch_add(&st_drawables_dropped, 1);
    pthread_cond_broadcast(&present_cond);
  }
  pthread_mutex_unlock(&present_mutex);
}

static NTSTATUS_T
present_drawable(uint64_t cmdbuf, uint64_t drawable, double after) {
  struct token *tk = token_get(drawable, TK_DRAWABLE);
  if (!tk)
    return ST_INVALID_HANDLE;
  int sc = tk->swap, img = tk->image;
  pthread_mutex_lock(&present_mutex);
  struct pswap *s = &pswaps[sc];
  int stale = tk->presented || tk->gen != s->gen;
  if (!stale) {
    tk->presented = 1;
    s->acquired[img] = 0;
    s->submitted[img]++;
  }
  pthread_mutex_unlock(&present_mutex);
  if (stale)
    return ST_SUCCESS; /* presented already, or a drawable of a swapchain rebuilt since: dropped */
  uint64_t none = 0;
  sb_w *w = tw();
  sbw_reset(w, SB_OP_PRESENT, &none, 8);
  struct sb_msg *m = sbw_msg(w);
  m->aux[0] = cmdbuf;
  m->aux[1] = (uint64_t)sc;
  m->aux[2] = (uint64_t)img;
  m->aux[3] = after > 0 ? (uint64_t)(after * 1e9) : 0;
  return ring_call(w);
}

/* A texture's pixel format: from the swapchain, the ref cache, or one
 * bypass query (immutable, so never fenced), cached on the ref. Call before
 * the caller starts its own message (tw() is the one writer per thread). */
static uint64_t
texture_format(uint64_t tex) {
  pthread_mutex_lock(&present_mutex);
  uint64_t f = 0;
  for (int sc = 0; sc < (int)SB_SWAPCHAINS && !f; sc++)
    for (unsigned i = 0; i < SB_SWAP_IMAGES && !f; i++)
      if (pswaps[sc].tex[i] && pswaps[sc].tex[i] == tex)
        f = pswaps[sc].mtl_format;
  pthread_mutex_unlock(&present_mutex);
  if (f)
    return f;
  os_unfair_lock_lock(&ref_lock);
  struct ref *r = ref_find_locked(tex, 0);
  f = r ? r->fmt : 0;
  os_unfair_lock_unlock(&ref_lock);
  if (f)
    return f;
  struct unixcall_generic_obj_uint64_ret q = {tex, 0};
  sb_w *w = tw();
  sbw_reset(w, 39, &q, sizeof q);
  sbw_handle(w, sbw_pf(w, offsetof(struct unixcall_generic_obj_uint64_ret, handle)), SB_H_IN, &q.handle);
  if (sync_call(w, SB_IS_CLIENT(tex)) || !q.ret)
    return 0;
  os_unfair_lock_lock(&ref_lock);
  r = ref_find_locked(tex, 0);
  if (r)
    r->fmt = q.ret;
  os_unfair_lock_unlock(&ref_lock);
  return q.ret;
}

/* ----------------------------------------------------------- MetalFX */

/* VM_FX_Call (sel 150): the descriptor or frame is copied with its texture,
 * scaler and compiler handles. Creation returns a +1 effect, released later
 * through NSObject_release. An encode with a command buffer is fenced: the
 * encoders the ring holds for that buffer come first. */
static NTSTATUS_T
metal_fx(struct vm_fx_unix_call *P) {
  static const struct {
    uint32_t len, nh;
    uint16_t h[6];
  } shape[] = {
    [VM_FX_CREATE_TEMPORAL] = {sizeof(struct vm_fx_temporal_desc), 0, {0}},
    [VM_FX_CREATE_TEMPORAL2] = {sizeof(struct vm_fx_temporal_desc2), 0, {0}},
    [VM_FX_CREATE_SPATIAL] = {sizeof(struct vm_fx_spatial_desc), 0, {0}},
    [VM_FX_CREATE_INTERPOLATOR] = {sizeof(struct vm_fx_interpolator_desc), 2,
                                   {offsetof(struct vm_fx_interpolator_desc, scaler),
                                    offsetof(struct vm_fx_interpolator_desc, compiler)}},
    [VM_FX_ENCODE_TEMPORAL] = {sizeof(struct vm_fx_temporal_frame), 6,
                               {offsetof(struct vm_fx_temporal_frame, color), offsetof(struct vm_fx_temporal_frame, depth),
                                offsetof(struct vm_fx_temporal_frame, motion),
                                offsetof(struct vm_fx_temporal_frame, exposure),
                                offsetof(struct vm_fx_temporal_frame, reactive),
                                offsetof(struct vm_fx_temporal_frame, output)}},
    [VM_FX_ENCODE_SPATIAL] = {sizeof(struct vm_fx_spatial_frame), 2,
                              {offsetof(struct vm_fx_spatial_frame, color), offsetof(struct vm_fx_spatial_frame, output)}},
    [VM_FX_ENCODE_INTERPOLATOR] = {sizeof(struct vm_fx_interpolator_frame), 6,
                                   {offsetof(struct vm_fx_interpolator_frame, color),
                                    offsetof(struct vm_fx_interpolator_frame, previous_color),
                                    offsetof(struct vm_fx_interpolator_frame, depth),
                                    offsetof(struct vm_fx_interpolator_frame, motion),
                                    offsetof(struct vm_fx_interpolator_frame, ui),
                                    offsetof(struct vm_fx_interpolator_frame, output)}},
  };
  if (P->op >= sizeof shape / sizeof shape[0] || !shape[P->op].len)
    return ST_NOT_IMPLEMENTED;
  int encode = P->op == VM_FX_ENCODE_TEMPORAL || P->op == VM_FX_ENCODE_SPATIAL || P->op == VM_FX_ENCODE_INTERPOLATOR;
  P->result = 0;
  BEGIN(150, P);
  HIN(P, object);
  HIN(P, command_buffer);
  uint32_t off = sbw_ptr(w, PF(P, params), (const void *)(uintptr_t)P->params, shape[P->op].len, SB_IN, &P->params);
  if (off)
    for (uint32_t i = 0; i < shape[P->op].nh; i++)
      sbw_handle(w, off + shape[P->op].h[i], SB_H_IN, NULL);
  if (!encode)
    HOUT(P, result, SB_H_OUT_PLUS1);
  return sync_sel(w, 150, encode && P->command_buffer);
}

/* ------------------------------------------- Slice 5: VM_GpuProfile (171) */

/* Bytes a CAPS/CALIBRATE/RESOLVE out buffer may carry through a slot (the
 * Rust pool resolves 2 + 2048 u64 = 16 KiB). Larger asks are clamped: the
 * daemon sees the clamped out_len, so it never writes past the blob. */
#define GP_OUT_MAX (1u << 20)

/* ENCODE: an ordered synchronous call (P1-2). Fenced, so it runs after
 * every record appended before it (the passes around it on this command
 * buffer); the reply carries what the daemon really made: ret (1 sampled)
 * and whether an encoder was made at all (reply aux[0]). A pass Metal
 * refused (no sampled and no plain encoder) answers encoder 0, so the PE
 * side never believes the pass, or the fence update at its end, was
 * issued. Profiling is diagnostic only: one round trip per profiled pass.
 *  - not run (local token, unknown chain type, client handle in the chain,
 *    the daemon's fence deadline passed, a bad handle): nonzero status; the
 *    PE thunk returns 0 and Rust encodes the plain pass, once
 *    (gpu_profile.rs encode_pass), behind everything this call saw;
 *  - sent but unanswered (P2-3 deadline, the daemon died or stalled):
 *    ST_SUCCESS with encoder 0 and ret 0, so Rust never encodes the pass a
 *    second time. */
static NTSTATUS_T
gpu_profile_encode(struct vm_gpu_profile_params *P) {
  struct vm_encode_pass_params *pass = (struct vm_encode_pass_params *)(uintptr_t)P->pass;
  P->ret = 0;
  sync_unanswered = 0; /* P2 (review v2): only this call's send may set it */
  int kind;
  switch (P->kind) {
  case VM_ENCODE_OP_COMPUTE:
    kind = SB_CHAIN_KIND_COMPUTE;
    break;
  case VM_ENCODE_OP_RENDER:
    kind = SB_CHAIN_KIND_RENDER;
    break;
  case VM_ENCODE_OP_BLIT:
    kind = SB_CHAIN_KIND_BLIT;
    break;
  default:
    return ST_SUCCESS; /* as the unix side: nothing encoded, the pass untouched */
  }
  if (!pass)
    return ST_SUCCESS;
  pass->encoder = 0;
  struct vm_gpu_profile_params q = *P, *Q = &q;
  q.out = 0;
  q.out_len = 0;
  q.ret = 0;
  BEGIN(171, Q);
  HIN(Q, object);
  uint32_t po = sbw_ptr(w, PF(Q, pass), pass, (uint32_t)sizeof *pass, SB_IN, NULL);
  if (!po)
    return ST_NO_MEMORY;
  sbw_handle(w, po + (uint32_t)offsetof(struct vm_encode_pass_params, cmdbuf), SB_H_IN, NULL);
  if (P->kind == VM_ENCODE_OP_RENDER) /* compute: info is the dispatch-type flag, blit: 0 */
    sbw_pass_info(w, po + (uint32_t)offsetof(struct vm_encode_pass_params, info), (const void *)(uintptr_t)pass->info);
  if (sbw_chain(w, kind, po + (uint32_t)offsetof(struct vm_encode_pass_params, cmd_head),
                (const void *)(uintptr_t)pass->cmd_head) < 0) {
    LOG("sel 171 encode: unknown command type in chain: call dropped");
    return ST_INVALID_PARAMETER;
  }
  sbw_label(w, po + (uint32_t)offsetof(struct vm_encode_pass_params, label),
            po + (uint32_t)offsetof(struct vm_encode_pass_params, label_length), pass->label, pass->label_length, NULL);
  NTSTATUS_T st = sync_sel_bounded(w, 171);
  if (st) {
    if (!sync_unanswered)
      return st; /* not run: the PE side encodes the plain pass */
    atomic_fetch_add(&st_gp_unknown, 1);
    return ST_SUCCESS; /* run or not, unknown: encoder 0, ret 0, no replay */
  }
  atomic_fetch_add_explicit(&st_gp_encodes, 1, memory_order_relaxed);
  /* the daemon's encoder is ended and its own: the PE side only tests it
   * for nonzero (SPEC §3.1), so a made one crosses as SB_CLIENT_BIT */
  int made = w->reply_aux[0] != 0;
  pass->encoder = made ? SB_CLIENT_BIT : 0;
  P->ret = made && q.ret == 1 ? 1 : 0;
  return ST_SUCCESS;
}

static NTSTATUS_T
gpu_profile(struct vm_gpu_profile_params *P) {
  struct vm_gpu_profile_params q = *P, *Q = &q;
  switch (P->op) {
  case VM_GPU_PROFILE_CAPS:
  case VM_GPU_PROFILE_CALIBRATE: {
    /* object: the device; nothing waits on the ring */
    P->ret = 0;
    q.pass = 0;
    q.ret = 0;
    q.out_len = P->out ? (P->out_len > GP_OUT_MAX ? GP_OUT_MAX : P->out_len) : 0;
    BEGIN(171, Q);
    HIN(Q, object);
    sbw_ptr(w, PF(Q, out), (const void *)(uintptr_t)P->out, (uint32_t)q.out_len, SB_OUT, &Q->out);
    NTSTATUS_T st = sync_sel(w, 171, 0);
    P->ret = st ? 0 : q.ret;
    /* VM_GPU_PROFILE_ENCODE_ACCEL does not cross the bridge (the default
     * case below answers it unrun): the PE side must not count on it, or
     * every acceleration structure pass spends a sample reservation on a
     * call that encodes nothing and the profile says accel=true while
     * a_ms stays 0. */
    if (P->op == VM_GPU_PROFILE_CAPS && P->ret == 1 && q.out_len >= sizeof(struct vm_gpu_profile_caps))
      ((struct vm_gpu_profile_caps *)(uintptr_t)P->out)->features &= ~(uint32_t)VM_GPU_PROFILE_FEATURE_ACCEL;
    return st;
  }
  case VM_GPU_PROFILE_NEW_BUFFER: {
    /* a +1 daemon sample buffer: one crossing, released through sel 1 */
    P->ret = 0;
    q.pass = 0;
    q.out = 0;
    q.out_len = 0;
    q.ret = 0;
    BEGIN(171, Q);
    HIN(Q, object);
    HOUT(Q, ret, SB_H_OUT_PLUS1);
    NTSTATUS_T st = sync_sel(w, 171, 0);
    P->ret = q.ret; /* crossed by sync_sel whenever it came back */
    return st;
  }
  case VM_GPU_PROFILE_ENCODE:
    return gpu_profile_encode(P);
  case VM_GPU_PROFILE_RESOLVE: {
    /* fenced: the buffer's ENCODEs (and their sample marks) ran.
     * out is copied both ways: what the daemon does not write keeps the
     * caller's MTLCounterErrorValue fill, as in process. */
    P->ret = 0;
    if (!P->out || P->out_len < 2 * sizeof(uint64_t))
      return ST_SUCCESS; /* as the unix side */
    q.ret = 0;
    q.out_len = (P->out_len > GP_OUT_MAX ? GP_OUT_MAX : P->out_len) & ~(uint64_t)7;
    BEGIN(171, Q);
    HIN(Q, object);
    HIN(Q, pass); /* the finished command buffer (a client handle) or 0 */
    sbw_ptr(w, PF(Q, out), (const void *)(uintptr_t)P->out, (uint32_t)q.out_len, SB_INOUT, &Q->out);
    NTSTATUS_T st = sync_sel_bounded(w, 171); /* P2-3: fence and reply under deadlines */
    P->ret = st ? 0 : q.ret;
    return st;
  }
  default:
    P->ret = 0;
    return ST_SUCCESS; /* as the unix side */
  }
}

/* ------------------------------------------------ Slice 5: native RT (165-167) */

#define RT_ITEMS_MAX 65536u   /* VM_RtPrepare items per call */
#define RT_OPS_MAX 65536u     /* VM_EncodeAccelerationStructurePass ops per call */
#define RT_USES_MAX 262144u   /* useResources handles per call */
#define RT_GEOMS_MAX 1048576u /* geometries per call, all items or ops together */

/* The vertex, index and transform buffers of n geometries at blob offset go */
static void
rt_geometry_handles(sb_w *w, uint32_t go, uint32_t n) {
  for (uint32_t k = 0; k < n; k++) {
    uint32_t g = go + k * (uint32_t)sizeof(struct vm_rt_geometry);
    sbw_handle(w, g + (uint32_t)offsetof(struct vm_rt_geometry, vertex_buffer), SB_H_IN, NULL);
    sbw_handle(w, g + (uint32_t)offsetof(struct vm_rt_geometry, index_buffer), SB_H_IN, NULL);
    sbw_handle(w, g + (uint32_t)offsetof(struct vm_rt_geometry, transform_buffer), SB_H_IN, NULL);
  }
}

static int
rt_blas_kind(uint16_t kind) {
  return kind == VM_RT_BLAS_TRIANGLES || kind == VM_RT_BLAS_BOXES;
}

/* VM_RtCaps: flat; a nil device or one without RT answers abi 1 and
 * supports_raytracing 0 (the Rust side then keeps RT off) */
static NTSTATUS_T
rt_caps(struct vm_rt_caps_params *P) {
  BEGIN(165, P);
  HIN(P, device);
  return sync_sel(w, 165, 0);
}

/* One VM_RtPrepare of items[0..count): the items cross both ways, the
 * geometries in. Every out_as the daemon made is +1: one crossing each,
 * released by the PE side through sel 1 (AccelerationStructure::take). */
static NTSTATUS_T
rt_prepare_call(const struct vm_rt_prepare_params *P, struct vm_rt_prepare_item *items, uint32_t count, int fenced,
                uint32_t *made) {
  *made = 0;
  struct vm_rt_prepare_params q = {P->device, P->heap, (uint64_t)(uintptr_t)items, count, 0}, *Q = &q;
  BEGIN(166, Q);
  HIN(Q, device);
  HIN(Q, heap);
  uint32_t io = sbw_ptr(w, PF(Q, items), items, count * (uint32_t)sizeof *items, SB_INOUT, &Q->items);
  if (!io)
    return ST_NO_MEMORY;
  for (uint32_t i = 0; i < count; i++) {
    const struct vm_rt_prepare_item *it = &items[i];
    uint32_t base = io + i * (uint32_t)sizeof *it;
    /* only a BLAS kind reads geometries (blas_descriptor); 0 geometries with
     * count 0 still gets an empty blob so no PE pointer reaches the daemon */
    if (rt_blas_kind(it->kind) && it->geometries) {
      uint32_t go = sbw_ptr(w, base + (uint32_t)offsetof(struct vm_rt_prepare_item, geometries),
                            (const void *)(uintptr_t)it->geometries, it->count * (uint32_t)sizeof(struct vm_rt_geometry),
                            SB_IN, NULL);
      if (it->count && !go)
        return ST_NO_MEMORY;
      rt_geometry_handles(w, go, it->count);
    }
    /* the message's out_as starts 0: a reply the daemon did not run (an
     * invalid handle, the fence deadline) copies back 0, never the
     * client's input as if it were a made structure */
    uint64_t zero = 0;
    memcpy(w->buf + base + offsetof(struct vm_rt_prepare_item, out_as), &zero, 8);
    sbw_handle(w, base + (uint32_t)offsetof(struct vm_rt_prepare_item, out_as), SB_H_OUT_PLUS1, NULL);
  }
  /* the retry is fenced: bounded on both sides (P2-3) */
  NTSTATUS_T st = fenced ? sync_sel_bounded(w, 166) : sync_sel(w, 166, 0);
  if (w->copied) {
    for (uint32_t i = 0; i < count; i++)
      if (items[i].out_as)
        cross(items[i].out_as, SB_H_OUT_PLUS1);
    *made = q.made <= count ? q.made : count;
  }
  return st;
}

/* VM_RtPrepare: sync. When a heap filled before every item was made, the
 * releases still in the ring may hold its room (as sel 142/164, r-opus P2-5):
 * once, fenced, the items from the first one not made. made stays a prefix. */
static NTSTATUS_T
rt_prepare(struct vm_rt_prepare_params *P) {
  struct vm_rt_prepare_item *items = (struct vm_rt_prepare_item *)(uintptr_t)P->items;
  P->made = 0;
  if (!P->count)
    return ST_SUCCESS;
  if (!items || P->count > RT_ITEMS_MAX)
    return ST_INVALID_PARAMETER;
  uint64_t geoms = 0;
  for (uint32_t i = 0; i < P->count; i++)
    if (rt_blas_kind(items[i].kind) && items[i].geometries)
      geoms += items[i].count;
  if (geoms > RT_GEOMS_MAX)
    return ST_INVALID_PARAMETER;
  uint32_t made = 0;
  NTSTATUS_T st = rt_prepare_call(P, items, P->count, 0, &made);
  P->made = made;
  if (!st && P->heap && made < P->count) {
    uint32_t more = 0;
    atomic_fetch_add(&st_rt_retry, 1);
    if (!rt_prepare_call(P, items + made, P->count - made, 1, &more))
      P->made = made + more;
  }
  return st;
}

/* encode_op's checks (rt_unix.m) that need no Metal call: the unix side
 * stops at the first op failing one, so done is predicted exactly except
 * for a nil encoder from Metal itself (counted by the daemon: rt_short) */
static int
rt_op_ok(const struct vm_rt_op *op, uint64_t fence) {
  switch (op->type) {
  case VM_RT_OP_BUILD_BLAS:
  case VM_RT_OP_REFIT_BLAS:
    return op->dst && op->scratch && (!op->count || op->desc);
  case VM_RT_OP_BUILD_TLAS:
  case VM_RT_OP_REFIT_TLAS:
    return op->dst && op->desc && op->scratch;
  case VM_RT_OP_COPY:
  case VM_RT_OP_COPY_COMPACT:
    return op->dst && op->src;
  case VM_RT_OP_WRITE_COMPACTED_SIZE:
    return op->dst && op->aux;
  case VM_RT_OP_SPLIT:
    return fence != 0;
  default:
    return 0;
  }
}

/* #5981 VICTORY_METAL_ASYNC_AS_ENCODE (as_async.h), read once: off unless
 * the switch is set and the daemon answers tickets (SB_HELLO_AS_STATUS). */
static uint32_t
as_mode(void) {
  static _Atomic int cached = -1;
  int m = atomic_load_explicit(&cached, memory_order_relaxed);
  if (m < 0) {
    m = (int)vm_as_parse_mode(getenv("VICTORY_METAL_ASYNC_AS_ENCODE"));
    if (m && !(daemon_selectors & SB_HELLO_AS_STATUS)) {
      LOG("VICTORY_METAL_ASYNC_AS_ENCODE: the daemon answers no tickets: off");
      m = VM_AS_OFF;
    }
    atomic_store_explicit(&cached, m, memory_order_relaxed);
  }
  return (uint32_t)m;
}

static _Atomic uint32_t as_tickets;
static __thread uint32_t as_looks;

static void
as_relax(void) {
  if (++as_looks < 64)
    sched_yield();
  else
    usleep(20);
}

/* The answer of a ticket (a query: cmdbuf 0, count 0, pad = ticket << 2 |
 * VM_AS_QUERY): done and VM_AS_* flags once its status word is there,
 * bounded as a fenced call; none (pad 0, done 0) past that or with the
 * daemon gone, and the PE side then publishes nothing of the pass. */
static NTSTATUS_T
as_query(struct vm_rt_encode_params *P) {
  uint32_t ticket = vm_as_ticket_of(P->pad), done = 0, flags = 0;
  P->pad = 0;
  as_looks = 0;
  if (ticket && vm_as_wait(ctl->as_status, ticket, sb_now_ns() + SB_BOUNDED_FENCE_NS, sb_now_ns, as_relax, sb_dead,
                           &done, &flags)) {
    P->done = done;
    P->pad = VM_AS_ANSWER | flags;
  }
  return ST_SUCCESS;
}

/* VM_EncodeAccelerationStructurePass: an ordered synchronous call (P1-1).
 * Fenced, so it runs after the command buffer's encoders appended before
 * it; done is the prefix the daemon really encoded (Rust publishes resource
 * IDs only for ops[0..done)), whatever the record's size. Only the ops
 * before the first one rt_op_ok refuses are sent. A nil command buffer
 * encodes nothing (the unix side makes no encoder). Not run, or run but
 * unanswered: nonzero status, done 0. */
static NTSTATUS_T
rt_encode(struct vm_rt_encode_params *P) {
  const struct vm_rt_op *ops = (const struct vm_rt_op *)(uintptr_t)P->ops;
  P->done = 0;
  if (!P->cmdbuf || !P->count || !ops) {
    if (as_mode() && vm_as_mode_of(P->pad) == VM_AS_QUERY)
      return as_query(P);
    return ST_SUCCESS;
  }
  if (P->count > RT_OPS_MAX || P->use_count > RT_USES_MAX)
    return ST_INVALID_PARAMETER;
  uint32_t n = 0;
  uint64_t geoms = 0;
  while (n < P->count && rt_op_ok(&ops[n], P->fence)) {
    if (ops[n].type == VM_RT_OP_BUILD_BLAS || ops[n].type == VM_RT_OP_REFIT_BLAS)
      geoms += ops[n].count;
    n++;
  }
  if (!n)
    return ST_SUCCESS;
  if (geoms > RT_GEOMS_MAX)
    return ST_INVALID_PARAMETER;
  struct vm_rt_encode_params q = *P, *Q = &q;
  q.count = n;
  q.done = 0;
  if (!q.uses || !q.use_count) {
    q.uses = 0;
    q.use_count = 0;
  }
  /* #5981: shadow and async passes carry a ticket the daemon answers in shm */
  uint32_t mode = as_mode(), ticket = 0;
  if (mode) {
    ticket = vm_as_next_ticket(&as_tickets);
    q.pad = vm_as_pad(ticket, mode);
  }
  BEGIN(167, Q);
  HIN(Q, cmdbuf);
  HIN(Q, fence);
  uint32_t oo = sbw_ptr(w, PF(Q, ops), ops, n * (uint32_t)sizeof *ops, SB_IN, NULL);
  if (!oo)
    return ST_NO_MEMORY;
  for (uint32_t i = 0; i < n; i++) {
    const struct vm_rt_op *op = &ops[i];
    uint32_t base = oo + i * (uint32_t)sizeof *op;
    sbw_handle(w, base + (uint32_t)offsetof(struct vm_rt_op, dst), SB_H_IN, NULL);
    sbw_handle(w, base + (uint32_t)offsetof(struct vm_rt_op, src), SB_H_IN, NULL);
    sbw_handle(w, base + (uint32_t)offsetof(struct vm_rt_op, scratch), SB_H_IN, NULL);
    sbw_handle(w, base + (uint32_t)offsetof(struct vm_rt_op, aux), SB_H_IN, NULL);
    if (op->type == VM_RT_OP_BUILD_BLAS || op->type == VM_RT_OP_REFIT_BLAS) {
      if (op->desc) { /* BLAS: the PE address of count geometries */
        uint32_t go = sbw_ptr(w, base + (uint32_t)offsetof(struct vm_rt_op, desc), (const void *)(uintptr_t)op->desc,
                              op->count * (uint32_t)sizeof(struct vm_rt_geometry), SB_IN, NULL);
        if (op->count && !go)
          return ST_NO_MEMORY;
        rt_geometry_handles(w, go, op->count);
      }
    } else if (op->type == VM_RT_OP_BUILD_TLAS || op->type == VM_RT_OP_REFIT_TLAS) {
      sbw_handle(w, base + (uint32_t)offsetof(struct vm_rt_op, desc), SB_H_IN, NULL); /* the instance buffer */
    }
  }
  if (q.uses) {
    uint32_t uo = sbw_ptr(w, PF(Q, uses), (const void *)(uintptr_t)q.uses, q.use_count * 8u, SB_IN, NULL);
    if (!uo)
      return ST_NO_MEMORY;
    for (uint32_t i = 0; i < q.use_count; i++)
      sbw_handle(w, uo + 8 * i, SB_H_IN, NULL);
  }
  if (q.label)
    sbw_cstr(w, PF(Q, label), (const char *)(uintptr_t)q.label, NULL);
  if (mode == VM_AS_ASYNC) {
    struct sb_msg *m = sbw_finish(w);
    if (!m)
      return ST_NO_MEMORY;
    if (sizeof(struct sb_rec) + sb_align16(m->bytes) <= ring_bytes / 4) {
      /* a ring record: done is the static prefix until the PE side reads the
       * ticket's answer at seal; not appended, no ticket (done 0) */
      NTSTATUS_T st = ring_sel(w, 167);
      if (st)
        return st;
      P->done = n;
      P->pad = vm_as_pad(ticket, VM_AS_ASYNC);
      return ST_SUCCESS;
    }
    /* too big for the ring (ring_call would make it an unbounded fenced
     * sync call): the base's bounded sync call, answered as shadow */
    mode = VM_AS_SHADOW;
    uint32_t pad = vm_as_pad(ticket, mode);
    memcpy((uint8_t *)m + m->params + offsetof(struct vm_rt_encode_params, pad), &pad, sizeof pad);
  }
  NTSTATUS_T st = sync_sel_bounded(w, 167);
  if (st) {
    if (sync_unanswered) {
      atomic_fetch_add(&st_rt_unknown, 1); /* sent, unanswered: done stays 0 */
      return ST_UNSUCCESSFUL;
    }
    return st;
  }
  uint32_t done = q.done <= n ? q.done : n; /* the daemon's prefix, never the prediction */
  P->done = done;
  if (mode)
    P->pad = vm_as_pad(ticket, mode); /* shadow: the PE side checks the answer at seal */
  atomic_fetch_add_explicit(&st_rt_ops, done, memory_order_relaxed);
  if (done < P->count)
    atomic_fetch_add_explicit(&st_rt_cut, 1, memory_order_relaxed);
  return ST_SUCCESS;
}

/* -------------------------------------------------------- dispatcher */

static NTSTATUS_T
not_impl(unsigned sel) {
  static _Atomic uint64_t warned[(SB_UNIX_COUNT + 63) / 64];
  if (!(atomic_fetch_or(&warned[sel / 64], 1ull << (sel % 64)) & (1ull << (sel % 64))))
    LOG("sel %u %s: not implemented in split mode (Slice 1)", sel, sb_sel[sel].name);
  return ST_NOT_IMPLEMENTED;
}

#define FLAT_SYNC(sel_, T, fenced_)                                                                                    \
  case sel_: {                                                                                                         \
    T *P = params;                                                                                                     \
    BEGIN(sel_, P);                                                                                                    \
    HIN(P, handle);                                                                                                    \
    return sync_sel(w, sel_, fenced_);                                                                                 \
  }

static void d_newsampler(sb_w *w, void *pv) {
  struct unixcall_mtldevice_newsamplerstate *P = pv;
  HIN(P, device);
  sbw_ptr(w, PF(P, info), P->info.ptr, sizeof(struct WMTSamplerInfo), SB_INOUT, &P->info.ptr);
  HOUT(P, ret, SB_H_OUT_PLUS1);
}
static void d_newdsso(sb_w *w, void *pv) {
  struct unixcall_mtldevice_newdepthstencilstate *P = pv;
  HIN(P, device);
  sbw_ptr(w, PF(P, info), P->info.ptr, sizeof(struct WMTDepthStencilInfo), SB_IN, &P->info.ptr);
  HOUT(P, ret, SB_H_OUT_PLUS1);
}
static void d_newtexture(sb_w *w, void *pv) {
  struct unixcall_mtldevice_newtexture *P = pv;
  HIN(P, device);
  sbw_ptr(w, PF(P, info), P->info.ptr, sizeof(struct WMTTextureInfo), SB_INOUT, &P->info.ptr);
  HOUT(P, ret, SB_H_OUT_PLUS1);
}
static void d_buffer_newtexture(sb_w *w, void *pv) {
  struct unixcall_mtlbuffer_newtexture *P = pv;
  HIN(P, buffer);
  sbw_ptr(w, PF(P, info), P->info.ptr, sizeof(struct WMTTextureInfo), SB_INOUT, &P->info.ptr);
  HOUT(P, ret, SB_H_OUT_PLUS1);
}
static void d_textureview(sb_w *w, void *pv) {
  struct unixcall_mtltexture_newtextureview *P = pv;
  HIN(P, texture);
  HOUT(P, ret, SB_H_OUT_PLUS1);
}
static void d_newheap(sb_w *w, void *pv) {
  struct unixcall_mtldevice_newheap *P = pv;
  HIN(P, device);
  sbw_ptr(w, PF(P, info), P->info.ptr, sizeof(struct WMTHeapInfo), SB_IN, &P->info.ptr);
  HOUT(P, ret, SB_H_OUT_PLUS1);
}
static void d_heap_newtexture(sb_w *w, void *pv) {
  struct unixcall_mtlheap_newtexture *P = pv;
  HIN(P, heap);
  sbw_ptr(w, PF(P, info), P->info.ptr, sizeof(struct WMTTextureInfo), SB_INOUT, &P->info.ptr);
  HOUT(P, ret, SB_H_OUT_PLUS1);
}
static void d_heap_fit(sb_w *w, void *pv) {
  struct vm_heap_new_texture_fit_params *P = pv;
  HIN(P, heap);
  sbw_ptr(w, PF(P, info), (void *)P->info, sizeof(struct WMTTextureInfo), SB_INOUT, &P->info);
  HOUT(P, texture, SB_H_OUT_PLUS1);
}

static void
archives(sb_w *w, uint32_t field_off, const void *arr, uint32_t n) {
  if (!arr || !n)
    return;
  const uint64_t *h = arr;
  for (uint32_t i = 0; i < n; i++)
    if (h[i] & (SB_CLIENT_BIT | SB_LOCAL_BIT))
      w->client_in_params++;
  sbw_ptr(w, field_off, arr, n * 8, SB_IN, NULL);
}

static void
d_mesh_info(sb_w *w, uint32_t field_off, const struct WMTMeshRenderPipelineInfo *info, void *client_field) {
  uint32_t off = sbw_ptr(w, field_off, info, sizeof *info, SB_IN, client_field);
  if (off)
    archives(w, off + (uint32_t)offsetof(struct WMTMeshRenderPipelineInfo, binary_archives_for_lookup),
             info->binary_archives_for_lookup.ptr, info->num_binary_archives_for_lookup);
}

/* r-opus P2-2: drawable texture properties answered from the proxy */
static int
swap_texture_prop(unsigned sel, struct unixcall_generic_obj_uint64_ret *p) {
  int hit = 0;
  pthread_mutex_lock(&present_mutex);
  for (int sc = 0; sc < (int)SB_SWAPCHAINS && !hit; sc++)
    for (unsigned i = 0; i < SB_SWAP_IMAGES && !hit; i++)
      if (pswaps[sc].tex[i] && pswaps[sc].tex[i] == p->handle) {
        struct pswap *s = &pswaps[sc];
        p->ret = sel == 39 ? s->mtl_format : sel == 40 ? s->w : sel == 41 ? s->h : 1;
        hit = 1;
      }
  pthread_mutex_unlock(&present_mutex);
  return hit;
}

static NTSTATUS_T sb_call_flat(unsigned sel, void *params);

/* device constants: answered from the cache after the first reading */
static int
const_call(unsigned sel, void *params, NTSTATUS_T *st) {
  int has_arg;
  if (!const_sel(sel, &has_arg))
    return 0;
  uint64_t *q = params; /* {handle, ret} or {handle, arg, ret} */
  uint64_t h = q[0], arg = has_arg ? q[1] : 0;
  uint64_t *ret = has_arg ? &q[2] : &q[1];
  if (!h || SB_IS_CLIENT(h))
    return 0;
  if (const_get(sel, h, arg, ret)) {
    atomic_fetch_add_explicit(&st_const_hits, 1, memory_order_relaxed);
    *st = ST_SUCCESS;
    return 1;
  }
  *st = sb_call_flat(sel, params);
  if (!*st)
    const_put(sel, h, arg, *ret);
  return 1;
}

static NTSTATUS_T
sb_call_inner(unsigned sel, void *params) {
  if (sel >= 39 && sel <= 44 && swap_texture_prop(sel, params))
    return ST_SUCCESS;
  NTSTATUS_T cst;
  if (const_call(sel, params, &cst))
    return cst;
  return sb_call_flat(sel, params);
}

static NTSTATUS_T
sb_call_flat(unsigned sel, void *params) {
  switch (sel) {
  case 0:
    retain_handle(*(uint64_t *)params);
    return ST_SUCCESS;
  case 1:
    release_handle(*(uint64_t *)params);
    return ST_SUCCESS;
  case 10: {
    struct unixcall_generic_obj_ret *P = params;
    uint64_t t = token_new(TK_POOL);
    struct token *tk = token_get(t, TK_POOL);
    tk->real_pool = objc_autoreleasePoolPush();
    tk->owner = pthread_self();
    pool_push(t);
    P->ret = t;
    return ST_SUCCESS;
  }
  case 60:
  case 61: {
    struct unixcall_nsstring_string *P = params;
    const char *s = P->buffer_ptr.ptr;
    uint64_t t = token_new(TK_STRING);
    struct token *tk = token_get(t, TK_STRING);
    tk->len = s ? strlen(s) : 0;
    tk->str = strndup(s ? s : "", tk->len);
    P->ret = t;
    if (sel == 60)
      pool_add(t);
    return ST_SUCCESS;
  }
  case 8: {
    struct unixcall_nsstring_getcstring *P = params;
    struct token *tk = token_get(P->str, TK_STRING);
    if (tk) {
      P->ret = tk->len + 1 <= P->max_length;
      if (P->ret)
        memcpy((void *)P->buffer_ptr, tk->str, tk->len + 1);
      return ST_SUCCESS;
    }
    BEGIN(8, P);
    HIN(P, str);
    sbw_ptr(w, PF(P, buffer_ptr), (void *)P->buffer_ptr, (uint32_t)P->max_length, SB_INOUT, &P->buffer_ptr);
    return sync_sel(w, 8, 0);
  }

    /* flat sync, no returned objects */
    FLAT_SYNC(3, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(5, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(16, struct unixcall_generic_obj_uint64_ret, 1)
    FLAT_SYNC(24, struct unixcall_generic_obj_uint64_uint64_ret, 0)
    FLAT_SYNC(27, struct unixcall_generic_obj_uint64_uint64_ret, 0)
    FLAT_SYNC(39, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(40, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(41, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(42, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(43, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(44, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(49, struct unixcall_generic_obj_uint64_uint64_ret, 0)
    FLAT_SYNC(50, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(51, struct unixcall_generic_obj_uint64_uint64_ret, 0)
    FLAT_SYNC(52, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(68, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(69, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(87, struct unixcall_generic_obj_uint64_noret, 0)
    FLAT_SYNC(125, struct unixcall_generic_obj_uint64_ret, 0)
    FLAT_SYNC(148, struct vm_resource_id_params, 0)
    FLAT_SYNC(151, struct vm_residency_params, 1)
    FLAT_SYNC(161, struct unixcall_generic_obj_uint64_uint64_ret, 0)
    FLAT_SYNC(162, struct unixcall_generic_obj_uint64_ret, 0)

  case 6: {
    /* currentAllocatedSize: creations are sync and already counted, so only
     * releases still in the ring can change it. Wait for the last RELEASE
     * record, not for everything appended (r-opus slice1b P2). */
    struct unixcall_generic_obj_uint64_ret *P = params;
    uint64_t fence = atomic_load_explicit(&release_end, memory_order_acquire);
    uint64_t cached;
    atomic_fetch_add(&st_alloc_reads, 1);
    if (!(P->handle & SB_TAGGED_BITS) && alloc_cached(P->handle, fence, &cached)) {
      P->ret = cached; /* Slice 4: no round trip */
      atomic_fetch_add_explicit(&st_alloc_cached, 1, memory_order_relaxed);
      return ST_SUCCESS;
    }
    BEGIN(6, P);
    HIN(P, handle);
    if (refuse_local_in_call(w, 6))
      return ST_INVALID_HANDLE;
    int wait = fence > atomic_load_explicit(&ctl->executed, memory_order_acquire);
    if (wait)
      atomic_fetch_add(&st_alloc_waits, 1);
    return sync_call_at(w, wait || w->client_in_params ? (w->client_in_params ? 1 : 2) : 0, fence);
  }
  case 13: {
    struct unixcall_generic_obj_noret *P = params;
    uint64_t h = P->handle;
    BEGIN(13, P);
    HIN(P, handle);
    NTSTATUS_T st = sync_sel(w, 13, 1);
    if (!st && w->reply_aux[2] == 1)
      status_put(h, w->reply_aux[1]);
    return st;
  }
  case 14: {
    struct unixcall_generic_obj_uint64_ret *P = params;
    uint64_t done;
    if (status_get(P->handle, &done)) {
      P->ret = done; /* terminal since waitUntilCompleted: no fenced round trip */
      atomic_fetch_add_explicit(&st_status_cached, 1, memory_order_relaxed);
      return ST_SUCCESS;
    }
    BEGIN(14, P);
    HIN(P, handle);
    NTSTATUS_T st = sync_sel(w, 14, 1);
    if (st == ST_INVALID_HANDLE)
      P->ret = WMTCommandBufferStatusError; /* the ring could not make this CB */
    return st;
  }
  case 126: {
    struct unixcall_mtlsharedevent_waituntilsignaledvalue *P = params;
    BEGIN(126, P);
    HIN(P, event);
    return sync_sel(w, 126, 1);
  }
  case 139: {
    struct unixcall_mtldevice_heapbuffersizeandalign *P = params;
    BEGIN(139, P);
    HIN(P, device);
    return sync_sel(w, 139, 0);
  }
  case 140: {
    struct unixcall_mtldevice_heaptexturesizeandalign *P = params;
    BEGIN(140, P);
    HIN(P, device);
    sbw_ptr(w, PF(P, info), P->info.ptr, sizeof(struct WMTTextureInfo), SB_INOUT, &P->info.ptr);
    return sync_sel(w, 140, 0);
  }
  case 156: {
    int32_t *P = params;
    BEGIN(156, P);
    return sync_sel(w, 156, 0);
  }
  case 157: {
    struct vm_frame_profile_stats *P = params;
    BEGIN(157, P);
    return sync_sel(w, 157, 1);
  }
  case 168: {
    struct vm_host_memory_params *P = params;
    BEGIN(168, P);
    HIN(P, device);
    return sync_sel(w, 168, 0);
  }

  /* objects out */
  case 2:
  case 7:
  case 9:
  case 15:
  case 28:
  case 89:
  case 106: {
    /* generic_obj_obj_ret and generic_obj_uint64_obj_ret both end in ret */
    int kind = sel == 2 ? SB_H_OUT_BORROWED : (sel == 7 || sel == 28 || sel == 89) ? SB_H_OUT_AUTORELEASED : SB_H_OUT_PLUS1;
    if (sel == 2 || sel == 9) {
      struct unixcall_generic_obj_uint64_obj_ret *P = params;
      BEGIN(sel, P);
      HIN(P, handle);
      HOUT(P, ret, kind);
      return sync_sel(w, sel, 0);
    }
    struct unixcall_generic_obj_obj_ret *P = params;
    BEGIN(sel, P);
    HIN(P, handle);
    HOUT(P, ret, kind);
    return sync_sel(w, sel, sel == 89);
  }
  case 4: {
    struct unixcall_generic_obj_ret *P = params;
    BEGIN(4, P);
    HOUT(P, ret, SB_H_OUT_PLUS1);
    return sync_sel(w, 4, 0);
  }
  case 18:
    return newbuffer(params);
  case 19:
    return sync_create(19, params, sizeof(struct unixcall_mtldevice_newsamplerstate), d_newsampler,
                       &((struct unixcall_mtldevice_newsamplerstate *)params)->ret);
  case 20:
    return sync_create(20, params, sizeof(struct unixcall_mtldevice_newdepthstencilstate), d_newdsso,
                       &((struct unixcall_mtldevice_newdepthstencilstate *)params)->ret);
  case 21:
    return sync_create(21, params, sizeof(struct unixcall_mtldevice_newtexture), d_newtexture,
                       &((struct unixcall_mtldevice_newtexture *)params)->ret);
  case 22:
    return sync_create(22, params, sizeof(struct unixcall_mtlbuffer_newtexture), d_buffer_newtexture,
                       &((struct unixcall_mtlbuffer_newtexture *)params)->ret);
  case 23:
    return sync_create(23, params, sizeof(struct unixcall_mtltexture_newtextureview), d_textureview,
                       &((struct unixcall_mtltexture_newtextureview *)params)->ret);
  case 138:
    return sync_create(138, params, sizeof(struct unixcall_mtldevice_newheap), d_newheap,
                       &((struct unixcall_mtldevice_newheap *)params)->ret);
  case 142:
    return sync_create(142, params, sizeof(struct unixcall_mtlheap_newtexture), d_heap_newtexture,
                       &((struct unixcall_mtlheap_newtexture *)params)->ret);
  case 164:
    return sync_create(164, params, sizeof(struct vm_heap_new_texture_fit_params), d_heap_fit,
                       &((struct vm_heap_new_texture_fit_params *)params)->texture);
  case 25: {
    struct unixcall_mtldevice_newlibrary *P = params;
    BEGIN(25, P);
    HIN(P, device);
    HIN(P, data);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    HOUT(P, ret_library, SB_H_OUT_PLUS1);
    return sync_sel(w, 25, 0);
  }
  case 26: {
    struct unixcall_generic_obj_uint64_obj_ret *P = params;
    BEGIN(26, P);
    HIN(P, handle);
    sbw_cstr(w, PF(P, arg), (const char *)P->arg, &P->arg);
    HOUT(P, ret, SB_H_OUT_PLUS1);
    return sync_sel(w, 26, 0);
  }
  case 29: {
    struct unixcall_mtldevice_newcomputepso *P = params;
    const struct WMTComputePipelineInfo *ci = P->info.ptr;
    BEGIN(29, P);
    HIN(P, device);
    uint32_t off = sbw_ptr(w, PF(P, info), ci, sizeof *ci, SB_IN, &P->info.ptr);
    if (off)
      archives(w, off + (uint32_t)offsetof(struct WMTComputePipelineInfo, binary_archives_for_lookup),
               ci->binary_archives_for_lookup.ptr, ci->num_binary_archives_for_lookup);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    HOUT(P, ret_pso, SB_H_OUT_PLUS1);
    return sync_sel(w, 29, 0);
  }
  case 178: {
    /* selector 29 with the threadgroup cap beside its unchanged 32-byte info */
    struct unixcall_vm_newcomputepso_tgcap *P = params;
    const struct WMTComputePipelineInfo *ci = P->info.ptr;
    if (!daemon_holds(178))
      return ST_NOT_IMPLEMENTED; /* an older daemon: the PE thunk makes it through 29 */
    BEGIN(178, P);
    HIN(P, device);
    uint32_t off = sbw_ptr(w, PF(P, info), ci, sizeof *ci, SB_IN, &P->info.ptr);
    if (off)
      archives(w, off + (uint32_t)offsetof(struct WMTComputePipelineInfo, binary_archives_for_lookup),
               ci->binary_archives_for_lookup.ptr, ci->num_binary_archives_for_lookup);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    HOUT(P, ret_pso, SB_H_OUT_PLUS1);
    return sync_sel(w, 178, 0);
  }
  case 179: {
    /* selector 35 with the two threadgroup caps beside its unchanged 176-byte info */
    struct unixcall_vm_newmeshpso_tgcap *P = params;
    if (!daemon_holds(179))
      return ST_NOT_IMPLEMENTED; /* an older daemon: the PE thunk makes it through 35 */
    BEGIN(179, P);
    HIN(P, device);
    d_mesh_info(w, PF(P, info), P->info.ptr, &P->info.ptr);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    HOUT(P, ret_pso, SB_H_OUT_PLUS1);
    return sync_sel(w, 179, 0);
  }
  case 34: {
    struct unixcall_mtldevice_newrenderpso *P = params;
    const struct WMTRenderPipelineInfo *ri = P->info.ptr;
    BEGIN(34, P);
    HIN(P, device);
    uint32_t off = sbw_ptr(w, PF(P, info), ri, sizeof *ri, SB_IN, &P->info.ptr);
    if (off)
      archives(w, off + (uint32_t)offsetof(struct WMTRenderPipelineInfo, binary_archives_for_lookup),
               ri->binary_archives_for_lookup.ptr, ri->num_binary_archives_for_lookup);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    HOUT(P, ret_pso, SB_H_OUT_PLUS1);
    return sync_sel(w, 34, 0);
  }
  case 35: {
    struct unixcall_mtldevice_newmeshrenderpso *P = params;
    BEGIN(35, P);
    HIN(P, device);
    d_mesh_info(w, PF(P, info), P->info.ptr, &P->info.ptr);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    HOUT(P, ret_pso, SB_H_OUT_PLUS1);
    return sync_sel(w, 35, 0);
  }
  case 154: {
    struct unixcall_geometry_pso *P = params;
    const struct WMTGeometryFunctions *gf = P->functions.ptr;
    BEGIN(154, P);
    HIN(P, pipeline.device);
    d_mesh_info(w, PF(P, pipeline.info), P->pipeline.info.ptr, &P->pipeline.info.ptr);
    uint32_t off = sbw_ptr(w, PF(P, functions), gf, sizeof *gf, SB_IN, &P->functions.ptr);
    if (off) {
      sbw_cstr(w, off + (uint32_t)offsetof(struct WMTGeometryFunctions, vertex_name), gf->vertex_name.ptr, NULL);
      sbw_cstr(w, off + (uint32_t)offsetof(struct WMTGeometryFunctions, geometry_name), gf->geometry_name.ptr, NULL);
    }
    HOUT(P, pipeline.ret_error, SB_H_OUT_PLUS1);
    HOUT(P, pipeline.ret_pso, SB_H_OUT_PLUS1);
    return sync_sel(w, 154, 0);
  }
  case 149: {
    struct vm_render_pso_params *P = params;
    BEGIN(149, P);
    HIN(P, device);
    HIN(P, vertex_function);
    HIN(P, fragment_function);
    HIN(P, archive);
    archives(w, PF(P, lookup_archives), P->lookup_archives, P->lookup_archive_count);
    HOUT(P, ret_pso, SB_H_OUT_PLUS1);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    return sync_sel(w, 149, 0);
  }
  case 112: {
    struct unixcall_mtldevice_newbinaryarchive *P = params;
    BEGIN(112, P);
    HIN(P, device);
    sbw_cstr(w, PF(P, url), P->url.ptr, &P->url.ptr);
    HOUT(P, ret_archive, SB_H_OUT_PLUS1);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    return sync_sel(w, 112, 0);
  }
  case 113: {
    struct unixcall_mtlbinaryarchive_serialize *P = params;
    BEGIN(113, P);
    HIN(P, archive);
    sbw_cstr(w, PF(P, url), P->url.ptr, &P->url.ptr);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    return sync_sel(w, 113, 1);
  }
  case 114: {
    struct unixcall_generic_obj_uint64_obj_ret *P = params;
    BEGIN(114, P);
    sbw_ptr(w, PF(P, handle), (void *)P->handle, (uint32_t)P->arg, SB_IN, &P->handle);
    HOUT(P, ret, SB_H_OUT_PLUS1);
    return sync_sel(w, 114, 0);
  }
  case 132: {
    struct unixcall_mtldevice_newresidencyset *P = params;
    BEGIN(132, P);
    HIN(P, device);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    HOUT(P, ret_set, SB_H_OUT_PLUS1);
    return sync_sel(w, 132, 0);
  }
  case 144: {
    struct unixcall_mtldevice_newlibrarywithsource *P = params;
    BEGIN(144, P);
    HIN(P, device);
    sbw_ptr(w, PF(P, source), P->source.ptr, (uint32_t)P->length, SB_IN, &P->source.ptr);
    HOUT(P, ret_error, SB_H_OUT_PLUS1);
    HOUT(P, ret_library, SB_H_OUT_PLUS1);
    return sync_sel(w, 144, 0);
  }
  case 145: {
    /* exact bytes, OUT only: nothing past them is written back */
    struct unixcall_mtltexture_replaceregion *P = params;
    uint64_t fmt = texture_format(P->texture);
    BEGIN(145, P);
    HIN(P, texture);
    sbw_ptr(w, PF(P, data), P->data.ptr, (uint32_t)region_bytes(P, fmt), SB_OUT, &P->data.ptr);
    return sync_sel(w, 145, 1);
  }
  case 105:
    return new_fence(params);
  case 141: {
    ((struct unixcall_mtlheap_newbuffer *)params)->ret = 0; /* no CPU-visible heap buffers in split mode */
    return ST_SUCCESS;
  }
  case 169:
    return pool_heap_new(params);

  /* ring */
  case 11: {
    struct unixcall_generic_obj_obj_ret *P = params;
    if (!P->handle && !P->ret) {
      P->handle = 1; /* VM_NativeSyncPools: the owned form is supported */
      return ST_SUCCESS;
    }
    int owned = !P->handle;
    uint64_t c = client_handle_new();
    struct unixcall_generic_obj_obj_ret rec = *P;
    BEGIN(11, &rec);
    struct unixcall_generic_obj_obj_ret *R = &rec;
    if (owned)
      HIN(R, ret);
    else
      HIN(R, handle);
    HOUT(R, ret, owned ? SB_H_BIND_CLIENT_PLUS1 : SB_H_BIND_CLIENT);
    sbw_msg(w)->aux[0] = c;
    NTSTATUS_T st = ring_sel(w, 11);
    if (st)
      return st;
    P->ret = c;
    if (owned)
      P->handle = 1;
    cross(c, owned ? SB_H_OUT_PLUS1 : SB_H_BIND_CLIENT);
    return ST_SUCCESS;
  }
  case 30:
  case 31:
  case 32: {
    struct unixcall_generic_obj_uint64_obj_ret *P = params;
    uint64_t c = client_handle_new();
    struct unixcall_generic_obj_uint64_obj_ret rec = {0};
    memcpy(&rec, P, sel == 30 ? sizeof(struct unixcall_generic_obj_obj_ret) : sizeof rec);
    struct unixcall_generic_obj_uint64_obj_ret *R = &rec;
    sb_w *w = tw();
    sbw_reset(w, sel, R, sel == 30 ? sizeof(struct unixcall_generic_obj_obj_ret) : sizeof *R);
    HIN(R, handle);
    if (sel == 32)
      sbw_pass_info(w, PF(R, arg), (const void *)P->arg);
    if (sel == 30)
      sbw_handle(w, sbw_pf(w, offsetof(struct unixcall_generic_obj_obj_ret, ret)), SB_H_BIND_CLIENT, NULL);
    else
      HOUT(R, ret, SB_H_BIND_CLIENT);
    sbw_msg(w)->aux[0] = c;
    NTSTATUS_T st = ring_sel(w, sel);
    if (st)
      return st;
    if (sel == 30)
      ((struct unixcall_generic_obj_obj_ret *)P)->ret = c;
    else
      P->ret = c;
    cross(c, SB_H_BIND_CLIENT);
    return ST_SUCCESS;
  }
  case 12:
  case 33:
  case 135:
  case 136: {
    struct unixcall_generic_obj_noret *P = params;
    BEGIN(sel, P);
    HIN(P, handle);
    return ring_sel(w, sel);
  }
  case 17:
  case 102: {
    struct unixcall_generic_obj_obj_uint64_noret *P = params;
    BEGIN(sel, P);
    HIN(P, handle);
    HIN(P, arg0);
    return ring_sel(w, sel);
  }
  case 103: {
    struct unixcall_generic_obj_uint64_noret *P = params;
    BEGIN(103, P);
    HIN(P, handle);
    return ring_sel(w, 103);
  }
  case 46: {
    struct unixcall_generic_obj_uint64_uint64_ret *P = params;
    BEGIN(46, P);
    HIN(P, handle);
    return ring_sel(w, 46);
  }
  case 137: {
    struct unixcall_generic_obj_obj_noret *P = params;
    BEGIN(137, P);
    HIN(P, handle);
    HIN(P, arg);
    return ring_sel(w, 137);
  }
  case 36:
  case 37:
  case 38: {
    struct unixcall_generic_obj_cmd_noret *P = params;
    BEGIN(sel, P);
    HIN(P, encoder);
    int kind = sel == 36 ? SB_CHAIN_KIND_BLIT : sel == 37 ? SB_CHAIN_KIND_COMPUTE : SB_CHAIN_KIND_RENDER;
    if (sbw_chain(w, kind, PF(P, cmd_head), P->cmd_head.ptr) < 0) {
      LOG("sel %u: unknown command type in chain: record dropped", sel);
      return ST_INVALID_PARAMETER;
    }
    return ring_sel(w, sel);
  }
  case 45: {
    struct unixcall_mtltexture_replaceregion *P = params;
    uint64_t fmt = texture_format(P->texture);
    BEGIN(45, P);
    HIN(P, texture);
    sbw_ptr(w, PF(P, data), P->data.ptr, (uint32_t)readable(P->data.ptr, region_bytes(P, fmt)), SB_IN, &P->data.ptr);
    return ring_sel(w, 45);
  }
  case 86: {
    struct unixcall_generic_obj_obj_noret *P = params;
    struct token *tk = token_get(P->arg, TK_STRING);
    if (tk) {
      /* r-opus P2-3: the record carries the bytes, never the proxy token */
      sb_w *w = tw();
      sbw_reset(w, SB_OP_SET_LABEL, tk->str, (uint32_t)tk->len);
      sbw_msg(w)->aux[0] = P->handle;
      return ring_call(w);
    }
    BEGIN(86, P);
    HIN(P, handle);
    HIN(P, arg);
    return ring_sel(w, 86);
  }
  case 133:
  case 134: {
    struct unixcall_mtlresidencyset_addallocations *P = params;
    BEGIN(sel, P);
    HIN(P, set);
    archives(w, PF(P, allocations), P->allocations.ptr, (uint32_t)P->count); /* r-opus P2-4: deep copy */
    return ring_sel(w, sel);
  }
  case 158:
  case 159:
  case 160: {
    struct vm_encode_pass_params *P = params;
    BEGIN(sel, P);
    HIN(P, cmdbuf);
    if (sel == 159)
      sbw_pass_info(w, PF(P, info), (const void *)P->info);
    int kind = sel == 158 ? SB_CHAIN_KIND_COMPUTE : sel == 159 ? SB_CHAIN_KIND_RENDER : SB_CHAIN_KIND_BLIT;
    if (sbw_chain(w, kind, PF(P, cmd_head), (const void *)P->cmd_head) < 0) {
      LOG("sel %u: unknown command type in chain: record dropped", sel);
      P->encoder = 0;
      return ST_INVALID_PARAMETER;
    }
    sbw_label(w, PF(P, label), PF(P, label_length), P->label, P->label_length, &P->label);
    NTSTATUS_T st = ring_sel(w, sel);
    /* optimistic: Rust checks != 0 (SPEC §3.1); failures surface at status */
    P->encoder = st ? 0 : SB_CLIENT_BIT;
    return st;
  }
  case 163: {
    struct vm_encode_passes_params *P = params;
    struct vm_encode_op *ops = (struct vm_encode_op *)P->ops;
    BEGIN(163, P);
    HIN(P, cmdbuf);
    uint32_t ob = sbw_ptr(w, PF(P, ops), ops, P->count * (uint32_t)sizeof *ops, SB_IN, &P->ops);
    for (uint32_t i = 0; i < P->count && ob; i++) {
      uint32_t base = ob + i * (uint32_t)sizeof *ops;
      const struct vm_encode_op *op = &ops[i];
      switch (op->kind) {
      case VM_ENCODE_OP_RENDER:
        sbw_pass_info(w, base + (uint32_t)offsetof(struct vm_encode_op, info), (const void *)op->info);
        /* fallthrough */
      case VM_ENCODE_OP_COMPUTE:
      case VM_ENCODE_OP_BLIT: {
        int kind = op->kind == VM_ENCODE_OP_RENDER    ? SB_CHAIN_KIND_RENDER
                   : op->kind == VM_ENCODE_OP_COMPUTE ? SB_CHAIN_KIND_COMPUTE
                                                      : SB_CHAIN_KIND_BLIT;
        if (sbw_chain(w, kind, base + (uint32_t)offsetof(struct vm_encode_op, cmd_head), (const void *)op->cmd_head) < 0) {
          LOG("sel 163 op %u: unknown command type in chain: batch dropped", i);
          return ST_INVALID_PARAMETER;
        }
        break;
      }
      case VM_ENCODE_OP_SIGNAL_EVENT:
      case VM_ENCODE_OP_WAIT_EVENT:
        sbw_handle(w, base + (uint32_t)offsetof(struct vm_encode_op, info), SB_H_IN, NULL);
        break;
      }
      sbw_label(w, base + (uint32_t)offsetof(struct vm_encode_op, label),
                base + (uint32_t)offsetof(struct vm_encode_op, label_length), op->label, op->label_length, NULL);
    }
    NTSTATUS_T st = ring_sel(w, 163);
    P->done = st ? 0 : P->count;
    P->failed = 0;
    for (uint32_t i = 0; i < P->count; i++)
      ops[i].status = st ? VM_ENCODE_OP_FAILED : VM_ENCODE_OP_DONE;
    return st;
  }

  /* window and present */
  case 47:
  case 48: {
    struct unixcall_generic_obj_obj_double_noret *P = params;
    return present_drawable(P->handle, P->arg0, sel == 48 ? P->arg1 : 0);
  }
  case 66: {
    struct unixcall_generic_obj_obj_ret *P = params;
    struct token *tk = token_get(P->handle, TK_DRAWABLE);
    P->ret = tk ? pswaps[tk->swap].tex[tk->image] : 0; /* borrowed: the swapchain keeps +1 */
    return ST_SUCCESS;
  }
  case 67:
    return next_drawable(params);
  case 70:
    return layer_set_props(params);
  case 71:
    return layer_get_props(params);
  case 72: {
    struct unixcall_create_metal_view_from_hwnd *P = params;
    struct unixcall_create_metal_view_from_hwnd lp = *P;
    lp.device = 0; /* r-opus P2-2 */
    NTSTATUS_T st = sb_orig[72](&lp);
    P->ret_view = lp.ret_view;
    P->ret_layer = lp.ret_layer;
    local_add(lp.ret_view);
    local_add(lp.ret_layer);
    /* The local layer has no device, and the presenter only reads one back
     * (getProps) to pass it to setProps. Keep the daemon device the view was
     * made for, or no swapchain is ever built and nextDrawable stays nil. */
    if (lp.ret_layer && P->device) {
      pthread_mutex_lock(&present_mutex);
      int sc = swap_for_layer(lp.ret_layer, 1);
      if (sc >= 0)
        pswaps[sc].device = P->device;
      pthread_mutex_unlock(&present_mutex);
    }
    return st;
  }
  case 93: {
    ((struct unixcall_generic_obj_uint64_uint64_ret *)params)->ret = 0; /* HDR: Slice 2 */
    return ST_SUCCESS;
  }
  case 150:
    return metal_fx(params);
  case 165:
    return rt_caps(params);
  case 166:
    return rt_prepare(params);
  case 167:
    return rt_encode(params);
  case 171:
    return gpu_profile(params);
  default:
    break;
  }
  if (sb_sel[sel].status == S_REFUSE)
    return ST_NOT_IMPLEMENTED;
  return not_impl(sel);
}

static NTSTATUS_T
sb_call(unsigned sel, void *params) {
  const struct sb_sel_info *si = &sb_sel[sel];
  if (sel == 172)
    return remap_pages(params); /* in process, then mirrored into the daemon's wraps */
  if (sel == 170)
    return thread_qos(params);
  if (si->cls == C_PROXY_LOCAL && sel != 0 && sel != 1 && sel != 10 && sel != 60 && sel != 61)
    return sb_orig[sel](params);
  if (sel == 73 || sel == 97 || sel == 101 || sel == 152)
    return sb_orig[sel](params); /* proxy-local layer and view */
  if (si->status == S_NOTIMPL)
    return not_impl(sel);
  if (si->status == S_REFUSE && sel != 93 && sel != 141)
    return ST_NOT_IMPLEMENTED; /* the PE thunk returns 0 */
  uint64_t t0 = sb_now_ns();
  if (!sb_ensure()) {
    atomic_fetch_add(&st_errors, 1);
    return ST_UNSUCCESSFUL;
  }
  NTSTATUS_T st = sb_call_inner(sel, params);
  if (st && st != ST_NOT_IMPLEMENTED)
    atomic_fetch_add_explicit(&st_errors, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&st_calls, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&st_by_sel[sel], 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&st_ns, sb_now_ns() - t0, memory_order_relaxed);
  return st;
}

#ifdef SB_IPC_TEST
/* split_ipc_test hooks (selftest.sh --ipc builds the proxy with
 * -DSB_IPC_TEST; never in victorymetal.so). */
static NTSTATUS_T
selftest_op(uint64_t which, uint64_t a1, uint64_t a2, uint64_t *out, uint32_t n, int out_handle) {
  if (!sb_ensure())
    return ST_UNSUCCESSFUL;
  sb_w *w = tw();
  sbw_reset(w, SB_OP_SELFTEST, out, n * 8);
  sbw_msg(w)->aux[0] = which;
  sbw_msg(w)->aux[1] = a1;
  sbw_msg(w)->aux[2] = a2;
  if (out_handle)
    sbw_handle(w, sbw_pf(w, 0), SB_H_OUT_AUTORELEASED, NULL);
  return sync_sel(w, 0, 0);
}
/* a tagged NSString from the daemon, as an autoreleased OUT handle */
int
sb_test_tagged(uint64_t *h) {
  *h = 0;
  return selftest_op(1, 0, 0, h, 1, 1);
}
/* the u64 at offset off of daemon region rid, and that page's protection */
int
sb_test_region_read(uint32_t rid, uint64_t off, uint64_t out[2]) {
  return selftest_op(2, rid, off, out, 2, 0);
}
/* exports [ptr, ptr + len) as a wrap region (no buffer); its number or -1 */
int
sb_test_wrap(void *ptr, uint64_t len) {
  if (!sb_ensure())
    return -1;
  return wrap_export((uint64_t)(uintptr_t)ptr, len);
}
/* wrap, wrap_refused, wrap_pieced, wrap_holes */
void
sb_test_wrap_counters(uint64_t out[4]) {
  out[0] = atomic_load(&st_wrap);
  out[1] = atomic_load(&st_wrap_refused);
  out[2] = atomic_load(&st_wrap_pieced);
  out[3] = atomic_load(&st_wrap_holes);
}
/* a swapchain of three small proxy IOSurfaces on `layer` (no daemon
 * textures): enough for nextDrawable and the drawable lifecycle */
void
sb_test_fake_swapchain(uint64_t layer) {
  pthread_mutex_lock(&present_mutex);
  int sc = swap_for_layer(layer, 1);
  struct pswap *s = &pswaps[sc];
  NSDictionary *props = @{
    (id)kIOSurfaceWidth : @16,
    (id)kIOSurfaceHeight : @16,
    (id)kIOSurfaceBytesPerElement : @4,
    (id)kIOSurfacePixelFormat : @((uint32_t)'BGRA'),
  };
  for (unsigned i = 0; i < SB_SWAP_IMAGES; i++) {
    if (!s->surf[i])
      s->surf[i] = IOSurfaceCreate((CFDictionaryRef)props);
    s->tex[i] = 0;
    s->acquired[i] = 0;
    s->submitted[i] = ctl ? atomic_load(&ctl->present[sc].img_done[i]) : 0;
  }
  s->gen++;
  pthread_mutex_unlock(&present_mutex);
}
int
sb_test_pool_depth(void) {
  return pool_depth;
}
/* fenced, drawables_dropped, remap_mirrored, daemon tagged_live */
void
sb_test_counters(uint64_t out[4]) {
  out[0] = atomic_load(&st_fenced);
  out[1] = atomic_load(&st_drawables_dropped);
  out[2] = atomic_load(&st_remap_mirrored);
  out[3] = ctl ? atomic_load(&ctl->tagged_live) : 0;
}
/* the daemon device kept for a proxy-local layer (0: none) */
uint64_t
sb_test_layer_device(uint64_t layer) {
  pthread_mutex_lock(&present_mutex);
  int sc = swap_for_layer(layer, 0);
  uint64_t d = sc >= 0 ? pswaps[sc].device : 0;
  pthread_mutex_unlock(&present_mutex);
  return d;
}
/* Slice 4: a new daemon test object (+1, an OUT_PLUS1 crossing): it answers
 * currentAllocatedSize (live test objects x 64 KiB), waitUntilCompleted,
 * status (Completed) and stands in for a VM_PoolHeapNew device */
int
sb_test_object(uint64_t *h) {
  *h = 0;
  if (!sb_ensure())
    return ST_UNSUCCESSFUL;
  sb_w *w = tw();
  sbw_reset(w, SB_OP_SELFTEST, h, 8);
  sbw_msg(w)->aux[0] = 5;
  sbw_handle(w, sbw_pf(w, 0), SB_H_OUT_PLUS1, NULL);
  return sync_sel(w, 0, 0);
}
/* the u64 at a daemon address inside a pool range */
int
sb_test_daemon_read(uint64_t a, uint64_t *v) {
  *v = 0;
  return selftest_op(4, a, 0, v, 1, 0);
}
/* alloc_reads, alloc_cached, create_done, alloc_samples, status_cached,
 * pool_made, pool_pieces, sync round trips of sel 14 */
void
sb_test_slice4_counters(uint64_t out[8]) {
  out[0] = atomic_load(&st_alloc_reads);
  out[1] = atomic_load(&st_alloc_cached);
  out[2] = ctl ? atomic_load(&ctl->create_done) : 0;
  out[3] = ctl ? atomic_load(&ctl->alloc_samples) : 0;
  out[4] = atomic_load(&st_status_cached);
  out[5] = atomic_load(&st_pool_made);
  out[6] = atomic_load(&st_pool_pieces);
  out[7] = atomic_load(&st_sync_by_sel[14]);
}
int
sb_test_status_cached(uint64_t h) {
  uint64_t s;
  return status_get(h, &s);
}
/* whether a pool mapping starts at va */
int
sb_test_pool_mapped(uint64_t va) {
  int hit = 0;
  os_unfair_lock_lock(&poolmap_lock);
  for (unsigned i = 0; i < POOL_MAPS; i++)
    hit |= va && pool_maps[i].va == va;
  os_unfair_lock_unlock(&poolmap_lock);
  return hit;
}
/* SB_CTL_POOL_EXPORT of any daemon range: the kern_return_t */
int
sb_test_pool_export(uint64_t a, uint64_t len) {
  kern_return_t kr = KERN_FAILURE;
  uint32_t pieces;
  uint64_t va = sb_ensure() ? pool_map_in(a, len, &kr, &pieces) : 0;
  if (va)
    mach_vm_deallocate(mach_task_self(), va, len);
  return kr;
}
/* Slice 5: daemon RT ops seen, geometry triangles seen, test objects found
 * behind translated handles, live test objects */
int
sb_test_rt_counters(uint64_t out[5]) {
  memset(out, 0, 5 * sizeof *out);
  return selftest_op(6, 0, 0, out, 5, 0);
}
static int
test_cb(uint64_t *h, uint64_t error) {
  *h = 0;
  if (!sb_ensure())
    return ST_UNSUCCESSFUL;
  sb_w *w = tw();
  sbw_reset(w, SB_OP_SELFTEST, h, 8);
  sbw_msg(w)->aux[0] = 7;
  sbw_msg(w)->aux[1] = error;
  sbw_handle(w, sbw_pf(w, 0), SB_H_OUT_PLUS1, NULL);
  return sync_sel(w, 0, 0);
}
/* Slice 5: a daemon command buffer that stays Scheduled (+1 crossing) */
int
sb_test_pending_cb(uint64_t *h) {
  return test_cb(h, 0);
}
/* Slice 5 (P2-4): a daemon command buffer in Error (+1 crossing) */
int
sb_test_error_cb(uint64_t *h) {
  return test_cb(h, 1);
}
/* Slice 5 (P2-3): a ring record that holds the executor for ms */
void
sb_test_ring_sleep(uint64_t ms) {
  if (sb_ensure())
    ring_simple(SB_OP_SELFTEST, 8, ms);
}
/* Slice 5: gp_encodes, gp_unknown, daemon gp_unsampled, gp_masked,
 * gp_unresolved, rt_ops, rt_cut, rt_retry, sync round trips of sel 171,
 * ring records, daemon fence_timeouts, daemons retired on a bounded call, daemon rt_short */
void
sb_test_slice5_counters(uint64_t out[13]) {
  out[10] = ctl ? atomic_load(&ctl->fence_timeouts) : 0;
  out[11] = atomic_load(&st_bounded_retired);
  out[12] = ctl ? atomic_load(&ctl->rt_short) : 0;
  out[0] = atomic_load(&st_gp_encodes);
  out[1] = atomic_load(&st_gp_unknown);
  out[2] = ctl ? atomic_load(&ctl->gp_unsampled) : 0;
  out[3] = ctl ? atomic_load(&ctl->gp_masked) : 0;
  out[4] = ctl ? atomic_load(&ctl->gp_unresolved) : 0;
  out[5] = atomic_load(&st_rt_ops);
  out[6] = atomic_load(&st_rt_cut);
  out[7] = atomic_load(&st_rt_retry);
  out[8] = atomic_load(&st_sync_by_sel[171]);
  out[9] = atomic_load(&st_ring);
}
/* local_in_call, chain_violations, sync round trips of sel 150 */
void
sb_test_fx_counters(uint64_t out[3]) {
  out[0] = atomic_load(&st_local_in_call);
  out[1] = atomic_load(&st_chain_violations);
  out[2] = atomic_load(&st_sync_by_sel[150]);
}
#endif

/* ------------------------------------------------------- installation */

#define SB_TRAMP(sel, name, cls, own, st)                                                                              \
  static NTSTATUS_T sb_t_##sel(void *p) { return sb_call(sel, p); }
SB_SELECTORS(SB_TRAMP)
#define SB_TRAMP_ROW(sel, name, cls, own, st) [sel] = sb_t_##sel,
static const sb_unix_fn sb_tramps[SB_UNIX_COUNT] = {SB_SELECTORS(SB_TRAMP_ROW)};

__attribute__((constructor)) static void
sb_install(void) {
  const char *e = getenv("VICTORY_METAL_SPLIT_BRIDGE");
  if (e && *e && strcmp(e, "1"))
    return; /* "0" (any value but "1"): nothing changes (S1-6) */
  if (!e || !*e) {
    /* on by default only where the daemon is: without it every call would fail */
    char path[PATH_MAX] = "?";
    if (!sb_daemon_path(path, sizeof path) || !sb_daemon_runnable(path)) {
      LOG("split bridge on by default, but no executable daemon (%s): off", path);
      return;
    }
  }
  mach_vm_address_t a = (mach_vm_address_t)__wine_unix_call_funcs & ~(mach_vm_address_t)(vm_page_size - 1);
  mach_vm_size_t len = ((mach_vm_address_t)(__wine_unix_call_funcs + SB_UNIX_COUNT) - a + vm_page_size - 1) &
                       ~(mach_vm_size_t)(vm_page_size - 1);
  /* restore exactly what was there: the table may share a page with
   * writable data (it does when the table is not const) */
  vm_prot_t was = VM_PROT_READ;
  {
    mach_vm_address_t ra = a;
    mach_vm_size_t rs = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t obj = MACH_PORT_NULL;
    if (!mach_vm_region(mach_task_self(), &ra, &rs, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &cnt, &obj) &&
        ra <= a && ra + rs >= a + len)
      was = info.protection;
    else
      was = VM_PROT_READ | VM_PROT_WRITE; /* spans regions: leave writable rather than break a neighbour */
  }
  kern_return_t kr = (was & VM_PROT_WRITE) ? KERN_SUCCESS
                                           : mach_vm_protect(mach_task_self(), a, len, FALSE, VM_PROT_READ | VM_PROT_WRITE);
  if (kr)
    kr = mach_vm_protect(mach_task_self(), a, len, FALSE, VM_PROT_READ | VM_PROT_WRITE | VM_PROT_COPY);
  if (kr) {
    LOG("FATAL cannot make the unix call table writable (kr=%d): split bridge off", kr);
    return;
  }
  const void **t = (const void **)__wine_unix_call_funcs;
  for (unsigned i = 0; i < SB_UNIX_COUNT; i++) {
    if (!sb_sel[i].present || !t[i])
      continue;
    sb_orig[i] = (sb_unix_fn)t[i];
    t[i] = (const void *)sb_tramps[i];
  }
  if (!(was & VM_PROT_WRITE))
    mach_vm_protect(mach_task_self(), a, len, FALSE, was);
  LOG("split bridge on (VICTORY_METAL_SPLIT_BRIDGE=%s): unix calls go to victorymetal-daemon (started on first use)",
      e && *e ? e : "unset");
}
