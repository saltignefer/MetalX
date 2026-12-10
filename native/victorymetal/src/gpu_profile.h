/* victorymetal: per-encoder GPU timestamps (VM_GpuProfile, unix call 171).
 * MetalVI's own addition to the winemetal layer (not from dxmt).
 *
 * One entry point with sub-operations: what the device can sample, a
 * timestamp sample buffer, an encoder pass (pass.h) whose descriptor
 * samples into that buffer, the resolve of a finished command buffer's
 * samples, and a CPU/GPU clock calibration point. The PE side calls none
 * of them unless VICTORY_METAL_GPU_PROFILE is 1 or 2.
 * Layout is shared with victory-metal's gpu_profile.rs. */
#ifndef VICTORYMETAL_GPU_PROFILE_H
#define VICTORYMETAL_GPU_PROFILE_H

#include <stddef.h>
#include <stdint.h>

#ifndef WINEMETAL_API
#ifdef __WINE_PE_BUILD
#define WINEMETAL_API __declspec(dllexport)
#else
#define WINEMETAL_API
#endif
#endif

#define VM_UNIX_GPU_PROFILE 171

/* Bumped when an op's meaning changes. */
#define VM_GPU_PROFILE_ABI 1

enum vm_gpu_profile_op {
  /* object: the device; out: struct vm_gpu_profile_caps. */
  VM_GPU_PROFILE_CAPS = 1,
  /* object: the device; count: samples. ret: a +1 shared-storage
   * id<MTLCounterSampleBuffer> of the timestamp counter set, or 0. */
  VM_GPU_PROFILE_NEW_BUFFER = 2,
  /* kind: VM_ENCODE_OP_{COMPUTE,RENDER,BLIT} (pass.h); pass: a
   * struct vm_encode_pass_params *; object: the sample buffer; base: its
   * first sample index (render: base..base+3 are vertex start/end and
   * fragment start/end; compute and blit: base..base+1 are encoder
   * start/end). The pass is encoded exactly as VM_Encode*Pass does,
   * only its descriptor samples. ret: 1 when the encoder samples, 0 when
   * it was made without (the device refused the sampling descriptor);
   * pass->encoder is 0 only when no encoder could be made at all. */
  VM_GPU_PROFILE_ENCODE = 3,
  /* object: the sample buffer; base, count: the sample range; pass: the
   * finished command buffer, or 0. out: uint64_t[2 + count]: the command
   * buffer's GPUStartTime and GPUEndTime in ns (0 without one), then the
   * samples (MTLCounterResultTimestamp; MTLCounterErrorValue where the GPU
   * wrote none). out_len: bytes at out. ret: samples written. */
  VM_GPU_PROFILE_RESOLVE = 4,
  /* object: the device; out: struct vm_gpu_profile_calibration. */
  VM_GPU_PROFILE_CALIBRATE = 5,
  /* Only when CAPS answers VM_GPU_PROFILE_FEATURE_ACCEL. pass: a
   * struct vm_rt_encode_params * (rt.h); object: the sample buffer; base,
   * count: its sample range. The pass is encoded exactly as
   * VM_EncodeAccelerationStructurePass does (pass->done set), only encoder
   * k (the first, then one per VM_RT_OP_SPLIT) samples its start and end at
   * base + 2k and base + 2k + 1 while 2k + 2 <= count (k < 64), through an
   * MTLAccelerationStructurePassDescriptor. ret: bit k set when encoder k
   * samples. A side without the op leaves pass->done as it was: the PE side
   * presets it to ~0u and then encodes the plain pass itself. */
  VM_GPU_PROFILE_ENCODE_ACCEL = 6,
};

/* struct vm_gpu_profile_caps.sampling bits: supportsCounterSampling: */
#define VM_GPU_PROFILE_AT_STAGE 0x1
#define VM_GPU_PROFILE_AT_DRAW 0x2
#define VM_GPU_PROFILE_AT_DISPATCH 0x4
#define VM_GPU_PROFILE_AT_TILE 0x8
#define VM_GPU_PROFILE_AT_BLIT 0x10
/* The device lists MTLCommonCounterSetTimestamp in counterSets. */
#define VM_GPU_PROFILE_TIMESTAMP_SET 0x100

/* struct vm_gpu_profile_caps.features bits (0 from a side that predates
 * them): VM_GPU_PROFILE_ENCODE_ACCEL is there (macOS 13+). */
#define VM_GPU_PROFILE_FEATURE_ACCEL 0x1

struct vm_gpu_profile_params {
  uint32_t op;
  uint32_t kind;
  uint64_t object;
  uint64_t pass;
  uint32_t base;
  uint32_t count;
  uint64_t out;
  uint64_t out_len;
  uint64_t ret;
};

_Static_assert(sizeof(struct vm_gpu_profile_params) == 56, "gpu profile params layout");
_Static_assert(offsetof(struct vm_gpu_profile_params, object) == 8, "gpu profile params layout");
_Static_assert(offsetof(struct vm_gpu_profile_params, base) == 24, "gpu profile params layout");
_Static_assert(offsetof(struct vm_gpu_profile_params, out) == 32, "gpu profile params layout");
_Static_assert(offsetof(struct vm_gpu_profile_params, ret) == 48, "gpu profile params layout");

struct vm_gpu_profile_caps {
  uint32_t abi_version; /* VM_GPU_PROFILE_ABI */
  uint32_t sampling;    /* VM_GPU_PROFILE_AT_* | VM_GPU_PROFILE_TIMESTAMP_SET */
  uint32_t counter_sets; /* [device counterSets].count */
  uint32_t features;     /* VM_GPU_PROFILE_FEATURE_*; was reserved (0) */
};

_Static_assert(sizeof(struct vm_gpu_profile_caps) == 16, "gpu profile caps layout");

struct vm_gpu_profile_calibration {
  /* [device sampleTimestamps:gpuTimestamp:]: the CPU timestamp (ns) and the
   * GPU timestamp (ticks) taken together. */
  uint64_t cpu_ns;
  uint64_t gpu_ticks;
  /* clock_gettime_nsec_np(CLOCK_UPTIME_RAW) right after: the clock behind
   * GPUStartTime and GPUEndTime. */
  uint64_t uptime_ns;
};

_Static_assert(sizeof(struct vm_gpu_profile_calibration) == 24, "gpu profile calibration layout");

/* 1 and the op done (see ret), or 0: the unix side lacks the call. */
WINEMETAL_API int32_t VM_GpuProfile(struct vm_gpu_profile_params *params);

#endif
