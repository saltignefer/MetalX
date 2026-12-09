/* victorymetal: unix side of the opt-in frame profile (frame_profile.h). */
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <os/lock.h>
#include <stdint.h>
#include <string.h>
#include "../frame_profile.h"
#include "frame_profile_top.h"

typedef int NTSTATUS;

_Atomic(int) vm_frame_profile_on;

static _Atomic(uint64_t) committed_cbs;
static _Atomic(uint64_t) completed_cbs;
static _Atomic(uint64_t) failed_cbs;
static _Atomic(uint64_t) gpu_exec_ns;
static _Atomic(uint64_t) gpu_exec_max_ns;
static _Atomic(uint64_t) gpu_queue_delay_ns;
static _Atomic(uint64_t) gpu_first_start_ns = UINT64_MAX;
static _Atomic(uint64_t) gpu_last_end_ns;
static _Atomic(uint64_t) counters[VM_PROFILE_COUNTERS];
static _Atomic(uint64_t) encode_native_cpu_ns;
static _Atomic(uint64_t) encode_native_wall_ns;
static os_unfair_lock top_lock = OS_UNFAIR_LOCK_INIT;
static struct vm_top_cb top_cbs[VM_TOP_CBS];

static uint64_t
seconds_to_ns(CFTimeInterval seconds) {
  return seconds > 0 ? (uint64_t)(seconds * 1e9) : 0;
}

static void
store_max(_Atomic(uint64_t) *slot, uint64_t value) {
  uint64_t seen = atomic_load_explicit(slot, memory_order_relaxed);
  while (value > seen && !atomic_compare_exchange_weak_explicit(slot, &seen, value, memory_order_relaxed,
                                                                memory_order_relaxed)) {
  }
}

static void
store_min(_Atomic(uint64_t) *slot, uint64_t value) {
  uint64_t seen = atomic_load_explicit(slot, memory_order_relaxed);
  while (value < seen && !atomic_compare_exchange_weak_explicit(slot, &seen, value, memory_order_relaxed,
                                                                memory_order_relaxed)) {
  }
}

void
vm_frame_profile_count_slow(enum vm_frame_profile_counter counter) {
  atomic_fetch_add_explicit(&counters[counter], 1, memory_order_relaxed);
}

void
vm_frame_profile_add_encode_ns(uint64_t cpu_ns, uint64_t wall_ns) {
  atomic_fetch_add_explicit(&encode_native_cpu_ns, cpu_ns, memory_order_relaxed);
  atomic_fetch_add_explicit(&encode_native_wall_ns, wall_ns, memory_order_relaxed);
}

static void
completed(id<MTLCommandBuffer> cb) {
  if (cb.status != MTLCommandBufferStatusCompleted) {
    atomic_fetch_add_explicit(&failed_cbs, 1, memory_order_relaxed);
    return;
  }
  uint64_t kernel_start = seconds_to_ns(cb.kernelStartTime);
  uint64_t start = seconds_to_ns(cb.GPUStartTime);
  uint64_t end = seconds_to_ns(cb.GPUEndTime);
  os_unfair_lock_lock(&top_lock);
  atomic_fetch_add_explicit(&completed_cbs, 1, memory_order_relaxed);
  if (!start || end < start) {
    os_unfair_lock_unlock(&top_lock);
    return;
  }
  uint64_t exec = end - start;
  atomic_fetch_add_explicit(&gpu_exec_ns, exec, memory_order_relaxed);
  store_max(&gpu_exec_max_ns, exec);
  uint64_t queue = kernel_start && start > kernel_start ? start - kernel_start : 0;
  atomic_fetch_add_explicit(&gpu_queue_delay_ns, queue, memory_order_relaxed);
  store_min(&gpu_first_start_ns, start);
  store_max(&gpu_last_end_ns, end);
  @autoreleasepool {
    vm_top_cb_note(top_cbs, exec, queue, cb.label.UTF8String);
  }
  os_unfair_lock_unlock(&top_lock);
}

void
vm_frame_profile_commit_slow(void *cmdbuf) {
  atomic_fetch_add_explicit(&committed_cbs, 1, memory_order_relaxed);
  [(id<MTLCommandBuffer>)cmdbuf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    completed(cb);
  }];
}

NTSTATUS
_VM_FrameProfileEnable(void *args) {
  atomic_store_explicit(&vm_frame_profile_on, 1, memory_order_relaxed);
  *(int32_t *)args = 1;
  return 0;
}

NTSTATUS
_VM_FrameProfileTake(void *args) {
  struct vm_frame_profile_stats *out = args;
  memset(out, 0, sizeof(*out));
  if (!atomic_load_explicit(&vm_frame_profile_on, memory_order_relaxed))
    return 1;
  out->committed_cbs = atomic_exchange_explicit(&committed_cbs, 0, memory_order_relaxed);
  os_unfair_lock_lock(&top_lock);
  out->completed_cbs = atomic_exchange_explicit(&completed_cbs, 0, memory_order_relaxed);
  out->failed_cbs = atomic_exchange_explicit(&failed_cbs, 0, memory_order_relaxed);
  out->gpu_exec_ns = atomic_exchange_explicit(&gpu_exec_ns, 0, memory_order_relaxed);
  out->gpu_exec_max_ns = atomic_exchange_explicit(&gpu_exec_max_ns, 0, memory_order_relaxed);
  out->gpu_queue_delay_ns = atomic_exchange_explicit(&gpu_queue_delay_ns, 0, memory_order_relaxed);
  uint64_t first = atomic_exchange_explicit(&gpu_first_start_ns, UINT64_MAX, memory_order_relaxed);
  uint64_t last = atomic_exchange_explicit(&gpu_last_end_ns, 0, memory_order_relaxed);
  out->gpu_span_ns = last > first ? last - first : 0;
  struct vm_top_cb completed_top[VM_TOP_CBS];
  memcpy(completed_top, top_cbs, sizeof(completed_top));
  memset(top_cbs, 0, sizeof(top_cbs));
  os_unfair_lock_unlock(&top_lock);
  vm_top_cb_print(stderr, completed_top);
  out->render_encoders = atomic_exchange_explicit(&counters[VM_PROFILE_RENDER_ENCODER], 0, memory_order_relaxed);
  out->compute_encoders = atomic_exchange_explicit(&counters[VM_PROFILE_COMPUTE_ENCODER], 0, memory_order_relaxed);
  out->blit_encoders = atomic_exchange_explicit(&counters[VM_PROFILE_BLIT_ENCODER], 0, memory_order_relaxed);
  out->textures = atomic_exchange_explicit(&counters[VM_PROFILE_TEXTURE], 0, memory_order_relaxed);
  out->buffers = atomic_exchange_explicit(&counters[VM_PROFILE_BUFFER], 0, memory_order_relaxed);
  out->encode_native_cpu_ns = atomic_exchange_explicit(&encode_native_cpu_ns, 0, memory_order_relaxed);
  out->encode_native_wall_ns = atomic_exchange_explicit(&encode_native_wall_ns, 0, memory_order_relaxed);
  return 0;
}
