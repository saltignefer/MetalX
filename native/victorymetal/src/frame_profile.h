/* victorymetal: opt-in per-frame GPU timing and bridge counters
 * (VICTORY_METAL_FRAME_PROFILE=1, read by victory-gpu's metal_frame_profile).
 * Nothing here runs until VM_FrameProfileEnable: the unix side checks one
 * relaxed atomic per commit, encoder and allocation, and the PE side swaps
 * the unix call dispatcher for a counting one only once enabled. */
#ifndef VICTORYMETAL_FRAME_PROFILE_H
#define VICTORYMETAL_FRAME_PROFILE_H

#include <stdint.h>

#ifdef _WIN32
#define WINEMETAL_API __declspec(dllexport)
#else
#define WINEMETAL_API
#endif

#define VM_UNIX_FRAME_PROFILE_ENABLE 156
#define VM_UNIX_FRAME_PROFILE_TAKE 157

/* Totals since the previous take. GPU fields come from completion handlers,
 * so they cover command buffers that finished in the window, not those
 * committed in it. Layout is shared with victory-metal's frame_profile.rs. */
struct vm_frame_profile_stats {
  uint64_t committed_cbs;
  uint64_t completed_cbs;
  uint64_t failed_cbs;
  /* Sum of GPUEndTime - GPUStartTime. Overlapping buffers count twice. */
  uint64_t gpu_exec_ns;
  uint64_t gpu_exec_max_ns;
  /* Sum of GPUStartTime - kernelStartTime: commit to first GPU work. */
  uint64_t gpu_queue_delay_ns;
  /* Latest GPUEndTime minus earliest GPUStartTime among completed buffers. */
  uint64_t gpu_span_ns;
  uint64_t render_encoders;
  uint64_t compute_encoders;
  uint64_t blit_encoders;
  uint64_t textures;
  uint64_t buffers;
  /* PE->unix calls through the dispatcher, counted on the PE side. */
  uint64_t unix_calls;
  /* CLOCK_THREAD_CPUTIME_ID ns spent inside the VM_Encode*Pass thunks
   * (native work only, pass.h). */
  uint64_t encode_native_cpu_ns;
  /* CLOCK_UPTIME_RAW ns over the same spans (native wall). */
  uint64_t encode_native_wall_ns;
};

_Static_assert(sizeof(struct vm_frame_profile_stats) == 15 * 8, "frame profile stats layout");

/* Turns collection on for the process (idempotent). 1 when the unix side took it. */
WINEMETAL_API int32_t VM_FrameProfileEnable(void);
/* Reads and resets the totals. 0 when collection is off or the call failed. */
WINEMETAL_API int32_t VM_TakeGpuTimingStats(struct vm_frame_profile_stats *out);

/* Unix call numbers the PE side counts one by one (the dispatcher sees the
 * number of every call; all of victorymetal's are below this). */
#define VM_UNIX_CALL_CODES 256
/* Reads and resets the calls per unix call number into counts[0..capacity),
 * on the PE side (no unix call). The numbers written, 0 when collection is off. */
WINEMETAL_API uint32_t VM_TakeUnixCallHistogram(uint64_t *counts, uint32_t capacity);

#ifndef _WIN32
enum vm_frame_profile_counter {
  VM_PROFILE_RENDER_ENCODER,
  VM_PROFILE_COMPUTE_ENCODER,
  VM_PROFILE_BLIT_ENCODER,
  VM_PROFILE_TEXTURE,
  VM_PROFILE_BUFFER,
  VM_PROFILE_COUNTERS,
};

extern _Atomic(int) vm_frame_profile_on;
void vm_frame_profile_count_slow(enum vm_frame_profile_counter counter);
/* Called with the command buffer before it is committed. */
void vm_frame_profile_commit_slow(void *cmdbuf);
/* Adds one pass thunk's native thread CPU and wall time. */
void vm_frame_profile_add_encode_ns(uint64_t cpu_ns, uint64_t wall_ns);

#define VM_PROFILE_ON() __builtin_expect(atomic_load_explicit(&vm_frame_profile_on, memory_order_relaxed), 0)
#define VM_PROFILE_COUNT(counter)                                                                                      \
  do {                                                                                                                 \
    if (VM_PROFILE_ON())                                                                                               \
      vm_frame_profile_count_slow(counter);                                                                            \
  } while (0)
#endif

#endif
