/* split bridge: the one wait both sides use (SPEC §4.1 hybrid wake, R9).
 * Spin SB_SPIN_NS, then Dekker (sleeping flag, seq_cst fence, re-check) and
 * semaphore_timedwait in SB_WAIT_MS steps, re-checking `dead` each step. */
#pragma once
#include "split_proto.h"
#include <mach/semaphore.h>
#include <time.h>

static inline uint64_t
sb_now_ns(void) {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline void
sb_cpu_relax(void) {
#if defined(__aarch64__)
  __asm__ volatile("yield");
#else
  __asm__ volatile("pause");
#endif
}

typedef int (*sb_ready_fn)(const void *arg);

/* 0: ready. -1: `dead & dead_mask` was set. -2: `stall` returned nonzero
 * (the caller's own liveness check, e.g. a peer heartbeat that stopped).
 * deadline (absolute sb_now_ns, 0: none) clamps each semaphore wait to the
 * time left, so the last one ends at the deadline rather than up to
 * SB_WAIT_MS past it; `stall` is what reports the deadline as passed. */
static inline int
sb_wait_until(sb_ready_fn ready, const void *arg, _Atomic uint32_t *sleeping, semaphore_t sem, _Atomic uint32_t *dead,
              uint32_t dead_mask, int (*stall)(void *), void *stall_arg, uint64_t deadline) {
  if (ready(arg))
    return 0;
  uint64_t t0 = sb_now_ns();
  while (sb_now_ns() - t0 < SB_SPIN_NS) {
    for (int i = 0; i < 64; i++)
      sb_cpu_relax();
    if (ready(arg))
      return 0;
  }
  for (;;) {
    if (atomic_load_explicit(dead, memory_order_acquire) & dead_mask)
      return -1;
    atomic_store_explicit(sleeping, 1, memory_order_seq_cst);
    atomic_thread_fence(memory_order_seq_cst);
    if (ready(arg)) {
      atomic_store_explicit(sleeping, 0, memory_order_relaxed);
      return 0;
    }
    uint64_t step = SB_WAIT_MS * 1000000ull;
    if (deadline) {
      uint64_t now = sb_now_ns();
      step = now >= deadline ? 0 : deadline - now < step ? deadline - now : step;
    }
    if (step) {
      mach_timespec_t ts = {0, (clock_res_t)step};
      semaphore_timedwait(sem, ts);
    }
    atomic_store_explicit(sleeping, 0, memory_order_relaxed);
    if (ready(arg))
      return 0;
    if (stall && stall(stall_arg))
      return -2;
  }
}

static inline int
sb_wait(sb_ready_fn ready, const void *arg, _Atomic uint32_t *sleeping, semaphore_t sem, _Atomic uint32_t *dead,
        uint32_t dead_mask, int (*stall)(void *), void *stall_arg) {
  return sb_wait_until(ready, arg, sleeping, sem, dead, dead_mask, stall, stall_arg, 0);
}

/* The waker's half of the Dekker pair: publish first, then look. */
static inline void
sb_wake(_Atomic uint32_t *sleeping, semaphore_t sem) {
  atomic_thread_fence(memory_order_seq_cst);
  if (atomic_load_explicit(sleeping, memory_order_relaxed))
    semaphore_signal(sem);
}
