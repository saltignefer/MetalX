/* victorymetal: unix side of the batched acceleration structure calls (rt.h). */
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <time.h>
#include "../as_async.h"
#include "../frame_profile.h"
#include "../rt.h"

typedef int NTSTATUS;

static MTLAccelerationStructureUsage
usage_of(uint16_t usage) {
  MTLAccelerationStructureUsage out = MTLAccelerationStructureUsageNone;
  if (usage & VM_RT_USAGE_REFIT)
    out |= MTLAccelerationStructureUsageRefit;
  if (usage & VM_RT_USAGE_FAST_BUILD)
    out |= MTLAccelerationStructureUsagePreferFastBuild;
  if (usage & VM_RT_USAGE_FAST_TRACE) {
    if (@available(macOS 26, *))
      out |= MTLAccelerationStructureUsagePreferFastIntersection;
  }
  return out;
}

static MTLAccelerationStructureGeometryDescriptor *
triangles(const struct vm_rt_geometry *g) {
  MTLAccelerationStructureTriangleGeometryDescriptor *d = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
  d.vertexBuffer = (id<MTLBuffer>)(uintptr_t)g->vertex_buffer;
  d.vertexBufferOffset = g->vertex_offset;
  d.vertexStride = g->vertex_stride;
  d.vertexFormat = (MTLAttributeFormat)g->vertex_format;
  if (g->index_type) {
    d.indexBuffer = (id<MTLBuffer>)(uintptr_t)g->index_buffer;
    d.indexBufferOffset = g->index_offset;
    d.indexType = g->index_type == 1 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
  }
  d.triangleCount = g->triangle_count;
  if (g->transform_buffer) {
    d.transformationMatrixBuffer = (id<MTLBuffer>)(uintptr_t)g->transform_buffer;
    d.transformationMatrixBufferOffset = g->transform_offset;
    if (@available(macOS 15, *))
      d.transformationMatrixLayout = MTLMatrixLayoutRowMajor;
  }
  d.opaque = g->opaque != 0;
  d.allowDuplicateIntersectionFunctionInvocation = !(g->flags & VM_RT_GEOMETRY_NO_DUPLICATE_ANYHIT);
  return d;
}

static MTLAccelerationStructureGeometryDescriptor *
boxes(const struct vm_rt_geometry *g) {
  MTLAccelerationStructureBoundingBoxGeometryDescriptor *d =
      [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
  d.boundingBoxBuffer = (id<MTLBuffer>)(uintptr_t)g->vertex_buffer;
  d.boundingBoxBufferOffset = g->vertex_offset;
  d.boundingBoxStride = g->vertex_stride;
  d.boundingBoxCount = g->triangle_count;
  d.opaque = g->opaque != 0;
  d.allowDuplicateIntersectionFunctionInvocation = !(g->flags & VM_RT_GEOMETRY_NO_DUPLICATE_ANYHIT);
  return d;
}

/* Autoreleased. Buffers may be 0 when only sizes are asked. */
static MTLPrimitiveAccelerationStructureDescriptor *
blas_descriptor(uint16_t kind, uint16_t usage, const struct vm_rt_geometry *geometries, uint32_t count) {
  if ((kind != VM_RT_BLAS_TRIANGLES && kind != VM_RT_BLAS_BOXES) || (count && !geometries))
    return nil;
  NSMutableArray *list = [NSMutableArray arrayWithCapacity:count];
  for (uint32_t i = 0; i < count; i++)
    [list addObject:kind == VM_RT_BLAS_TRIANGLES ? triangles(&geometries[i]) : boxes(&geometries[i])];
  MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
  d.geometryDescriptors = list;
  d.usage = usage_of(usage);
  return d;
}

/* A TLAS over 72-B MTLIndirectAccelerationStructureInstanceDescriptor
 * records naming their BLAS by MTLResourceID. With a count buffer
 * (indirect) it is an MTLIndirectInstanceAccelerationStructureDescriptor
 * whose instance count is the u32 read at build time, up to max_instances;
 * without one an MTLInstanceAccelerationStructureDescriptor of exactly
 * max_instances. Buffers may be 0 when only sizes are asked. Autoreleased. */
static MTLAccelerationStructureDescriptor *
tlas_descriptor(uint16_t usage, uint32_t max_instances, uint64_t instances, uint64_t instances_offset,
                uint64_t count_buffer, uint64_t count_offset, bool indirect) {
  /* Fable 5.4: a TLAS always prefers a fast build. */
  MTLAccelerationStructureUsage as_usage = usage_of(usage) | MTLAccelerationStructureUsagePreferFastBuild;
  if (!indirect) {
    MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
    d.instanceDescriptorBuffer = (id<MTLBuffer>)(uintptr_t)instances;
    d.instanceDescriptorBufferOffset = instances_offset;
    d.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
    d.instanceCount = max_instances;
    if (@available(macOS 15, *))
      d.instanceTransformationMatrixLayout = MTLMatrixLayoutRowMajor;
    d.usage = as_usage;
    return d;
  }
  MTLIndirectInstanceAccelerationStructureDescriptor *d = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
  d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
  d.instanceDescriptorBuffer = (id<MTLBuffer>)(uintptr_t)instances;
  d.instanceDescriptorBufferOffset = instances_offset;
  d.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
  d.maxInstanceCount = max_instances;
  d.instanceCountBuffer = (id<MTLBuffer>)(uintptr_t)count_buffer;
  d.instanceCountBufferOffset = count_offset;
  if (@available(macOS 15, *))
    d.instanceTransformationMatrixLayout = MTLMatrixLayoutRowMajor;
  d.usage = as_usage;
  return d;
}

static NSUInteger
max_size(NSUInteger a, NSUInteger b) {
  return a > b ? a : b;
}

/* Sizes, heap size and the AS (with a heap) of a TLAS. Whether its builds
 * and refits name a count buffer (indirect descriptor) or not (instance
 * descriptor) is only known at encode time, so the sizes are the
 * componentwise max of both and the AS is made by size: either fits. */
static bool
prepare_tlas(id<MTLDevice> device, id<MTLHeap> heap, struct vm_rt_prepare_item *item) {
  MTLAccelerationStructureDescriptor *indirect = tlas_descriptor(item->usage, item->count, 0, 0, 0, 0, true);
  MTLAccelerationStructureDescriptor *direct = tlas_descriptor(item->usage, item->count, 0, 0, 0, 0, false);
  if (!indirect || !direct)
    return false;
  MTLAccelerationStructureSizes a = [device accelerationStructureSizesWithDescriptor:indirect];
  MTLAccelerationStructureSizes b = [device accelerationStructureSizesWithDescriptor:direct];
  NSUInteger size = max_size(a.accelerationStructureSize, b.accelerationStructureSize);
  item->out_size = size;
  item->out_build_scratch = max_size(a.buildScratchBufferSize, b.buildScratchBufferSize);
  item->out_refit_scratch = max_size(a.refitScratchBufferSize, b.refitScratchBufferSize);
  item->out_heap_size = max_size([device heapAccelerationStructureSizeAndAlignWithSize:size].size,
                                 max_size([device heapAccelerationStructureSizeAndAlignWithDescriptor:indirect].size,
                                          [device heapAccelerationStructureSizeAndAlignWithDescriptor:direct].size));
  if (!heap)
    return true;
  id<MTLAccelerationStructure> as = [heap newAccelerationStructureWithSize:size];
  if (!as)
    return false;
  item->out_as = (uint64_t)(uintptr_t)as;
  item->out_resource_id = [as gpuResourceID]._impl;
  return true;
}

/* Sizes and (with a heap) the AS of a BLAS. */
static bool
prepare_blas(id<MTLDevice> device, id<MTLHeap> heap, struct vm_rt_prepare_item *item) {
  MTLAccelerationStructureDescriptor *desc = blas_descriptor(
      item->kind, item->usage, (const struct vm_rt_geometry *)(uintptr_t)item->geometries, item->count);
  if (!desc)
    return false;
  MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:desc];
  item->out_size = sizes.accelerationStructureSize;
  item->out_build_scratch = sizes.buildScratchBufferSize;
  item->out_refit_scratch = sizes.refitScratchBufferSize;
  item->out_heap_size = [device heapAccelerationStructureSizeAndAlignWithDescriptor:desc].size;
  if (!heap)
    return true;
  id<MTLAccelerationStructure> as = [heap newAccelerationStructureWithDescriptor:desc];
  if (!as)
    return false;
  item->out_as = (uint64_t)(uintptr_t)as;
  item->out_resource_id = [as gpuResourceID]._impl;
  return true;
}

NTSTATUS
_VM_RtCaps(void *args) {
  struct vm_rt_caps_params *p = args;
  id<MTLDevice> device = (id<MTLDevice>)(uintptr_t)p->device;
  @autoreleasepool {
    p->abi_version = VM_RT_ABI_VERSION;
    p->supports_raytracing = device && [device supportsRaytracing];
    /* Apple GPUs take any 4-byte aligned buffer offset; other Mac GPUs 256. */
    p->buffer_offset_alignment = device && [device supportsFamily:MTLGPUFamilyApple7] ? 4 : 256;
    p->heap_as_alignment = 0;
    if (p->supports_raytracing) {
      struct vm_rt_geometry one = {.vertex_stride = 12, .vertex_format = MTLAttributeFormatFloat3, .triangle_count = 1};
      MTLAccelerationStructureDescriptor *desc = blas_descriptor(VM_RT_BLAS_TRIANGLES, 0, &one, 1);
      p->heap_as_alignment = [device heapAccelerationStructureSizeAndAlignWithDescriptor:desc].align;
    }
    p->row_major_instances = 0;
    if (@available(macOS 15, *))
      p->row_major_instances = 1;
    p->pad = 0;
  }
  return 0;
}

NTSTATUS
_VM_RtPrepare(void *args) {
  struct vm_rt_prepare_params *p = args;
  struct vm_rt_prepare_item *items = (struct vm_rt_prepare_item *)(uintptr_t)p->items;
  id<MTLDevice> device = (id<MTLDevice>)(uintptr_t)p->device;
  id<MTLHeap> heap = (id<MTLHeap>)(uintptr_t)p->heap;
  uint32_t made = 0;
  @autoreleasepool {
    for (uint32_t i = 0; i < p->count; i++) {
      struct vm_rt_prepare_item *item = &items[i];
      item->out_as = 0;
      item->out_resource_id = 0;
      bool ok = item->kind == VM_RT_TLAS_INDIRECT ? prepare_tlas(device, heap, item) : prepare_blas(device, heap, item);
      if (!ok)
        break;
      if (heap)
        made++;
    }
  }
  p->made = made;
  return 0;
}

/* VM_GPU_PROFILE_ENCODE_ACCEL (gpu_profile.h): where encoder k of the pass
 * samples (base + 2k, while 2k + 2 <= count and k < 64), and the encoders
 * that do (bit k). NULL: no encoder samples. */
struct as_sampling {
  id<MTLCounterSampleBuffer> buffer;
  uint32_t base, count;
  uint32_t next; /* k of the next encoder */
  uint64_t mask;
};

/* Encoder k with a descriptor sampling its start and end, or nil (no room,
 * before macOS 13, or Metal refused it). */
static id<MTLAccelerationStructureCommandEncoder>
sampled_as_encoder(id<MTLCommandBuffer> cb, struct as_sampling *s) {
  uint32_t k = s->next++;
  if (!s->buffer || k >= 64 || 2 * (uint64_t)k + 2 > s->count)
    return nil;
  if (@available(macOS 13.0, *)) {
    MTLAccelerationStructurePassDescriptor *desc = [MTLAccelerationStructurePassDescriptor accelerationStructurePassDescriptor];
    MTLAccelerationStructurePassSampleBufferAttachmentDescriptor *at = desc.sampleBufferAttachments[0];
    at.sampleBuffer = s->buffer;
    at.startOfEncoderSampleIndex = s->base + 2 * k;
    at.endOfEncoderSampleIndex = s->base + 2 * k + 1;
    id<MTLAccelerationStructureCommandEncoder> encoder = [cb accelerationStructureCommandEncoderWithDescriptor:desc];
    if (encoder)
      s->mask |= 1ull << k;
    return encoder;
  }
  return nil;
}

static id<MTLAccelerationStructureCommandEncoder>
open_encoder(id<MTLCommandBuffer> cb, const struct vm_rt_encode_params *p, NSString *label, struct as_sampling *s) {
  id<MTLAccelerationStructureCommandEncoder> encoder = s ? sampled_as_encoder(cb, s) : nil;
  if (!encoder)
    encoder = [cb accelerationStructureCommandEncoder];
  if (!encoder)
    return nil;
  if (label)
    encoder.label = label;
  if (p->uses && p->use_count)
    [encoder useResources:(const id<MTLResource> *)(uintptr_t)p->uses count:p->use_count usage:MTLResourceUsageRead];
  return encoder;
}

/* One op into encoder; false when it cannot be encoded. SPLIT may replace
 * *encoder (nil when the new one could not be made). */
static bool
encode_op(id<MTLCommandBuffer> cb, id<MTLAccelerationStructureCommandEncoder> *encoder,
          const struct vm_rt_encode_params *p, NSString *label, const struct vm_rt_op *op, struct as_sampling *s) {
  id<MTLAccelerationStructureCommandEncoder> enc = *encoder;
  id<MTLAccelerationStructure> dst = (id<MTLAccelerationStructure>)(uintptr_t)op->dst;
  id<MTLAccelerationStructure> src = (id<MTLAccelerationStructure>)(uintptr_t)op->src;
  id<MTLBuffer> scratch = (id<MTLBuffer>)(uintptr_t)op->scratch;
  switch (op->type) {
  case VM_RT_OP_BUILD_BLAS:
  case VM_RT_OP_REFIT_BLAS: {
    MTLAccelerationStructureDescriptor *desc =
        blas_descriptor(VM_RT_BLAS_TRIANGLES, op->usage, (const struct vm_rt_geometry *)(uintptr_t)op->desc, op->count);
    if (!dst || !desc || !scratch)
      return false;
    if (op->type == VM_RT_OP_BUILD_BLAS) {
      [enc buildAccelerationStructure:dst descriptor:desc scratchBuffer:scratch scratchBufferOffset:op->scratch_offset];
    } else {
      /* src 0: in place. Fable 5.4: PERFORM_UPDATE refits vertex data. */
      [enc refitAccelerationStructure:src ? src : dst
                           descriptor:desc
                          destination:src ? dst : nil
                        scratchBuffer:scratch
                  scratchBufferOffset:op->scratch_offset
                              options:MTLAccelerationStructureRefitOptionVertexData];
    }
    return true;
  }
  case VM_RT_OP_BUILD_TLAS:
  case VM_RT_OP_REFIT_TLAS: {
    if (!dst || !op->desc)
      return false;
    MTLAccelerationStructureDescriptor *desc =
        tlas_descriptor(op->usage, op->count, op->desc, op->desc_offset, op->aux, op->aux_offset, op->aux != 0);
    if (!scratch)
      return false;
    if (op->type == VM_RT_OP_BUILD_TLAS) {
      [enc buildAccelerationStructure:dst descriptor:desc scratchBuffer:scratch scratchBufferOffset:op->scratch_offset];
    } else {
      [enc refitAccelerationStructure:src ? src : dst
                           descriptor:desc
                          destination:src ? dst : nil
                        scratchBuffer:scratch
                  scratchBufferOffset:op->scratch_offset];
    }
    return true;
  }
  case VM_RT_OP_COPY:
    if (!dst || !src)
      return false;
    [enc copyAccelerationStructure:src toAccelerationStructure:dst];
    return true;
  case VM_RT_OP_COPY_COMPACT:
    if (!dst || !src)
      return false;
    [enc copyAndCompactAccelerationStructure:src toAccelerationStructure:dst];
    return true;
  case VM_RT_OP_WRITE_COMPACTED_SIZE:
    if (!dst || !op->aux)
      return false;
    [enc writeCompactedAccelerationStructureSize:dst
                                        toBuffer:(id<MTLBuffer>)(uintptr_t)op->aux
                                          offset:op->aux_offset];
    return true;
  case VM_RT_OP_SPLIT: {
    id<MTLFence> fence = (id<MTLFence>)(uintptr_t)p->fence;
    if (!fence)
      return false;
    [enc updateFence:fence];
    [enc endEncoding];
    *encoder = enc = open_encoder(cb, p, label, s);
    if (!enc)
      return false;
    [enc waitForFence:fence];
    return true;
  }
  default:
    return false;
  }
}

/* VICTORY_METAL_ASYNC_AS_ENCODE (as_async.h): one pass under vm_as_run. */
struct as_pass {
  id<MTLCommandBuffer> cb;
  id<MTLAccelerationStructureCommandEncoder> encoder;
  const struct vm_rt_encode_params *p;
  const struct vm_rt_op *ops;
  NSString *label;
};

static int
as_encode(void *ctx, uint32_t i) {
  struct as_pass *a = ctx;
  return a->encoder && encode_op(a->cb, &a->encoder, a->p, a->label, &a->ops[i], NULL);
}

static int
as_is_top(void *ctx, uint32_t i) {
  const struct as_pass *a = ctx;
  return a->ops[i].type == VM_RT_OP_BUILD_TLAS || a->ops[i].type == VM_RT_OP_REFIT_TLAS;
}

/* A u32 zero for the stand-ins' instance count: made once, never written. */
static id<MTLBuffer>
as_zero_count(id<MTLDevice> device) {
  static id<MTLBuffer> zero;
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    zero = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
  });
  return zero;
}

/* An empty top level into op i's destination: a build of the op's
 * indirect-descriptor shape (prepare_tlas sized the AS for it) whose
 * instance count reads 0, in the op's own scratch range. A refit's range is
 * refit-sized unless the PE side marked it build-sized: then none. */
static int
as_standin(void *ctx, uint32_t i) {
  struct as_pass *a = ctx;
  const struct vm_rt_op *op = &a->ops[i];
  if (!vm_as_standin_fits(op->type == VM_RT_OP_REFIT_TLAS, op->reserved))
    return 0;
  id<MTLAccelerationStructure> dst = (id<MTLAccelerationStructure>)(uintptr_t)op->dst;
  id<MTLBuffer> scratch = (id<MTLBuffer>)(uintptr_t)op->scratch;
  id<MTLBuffer> zero = as_zero_count([a->cb device]);
  if (!dst || !scratch || !op->desc || !zero)
    return 0;
  if (!a->encoder)
    a->encoder = open_encoder(a->cb, a->p, a->label, NULL);
  if (!a->encoder)
    return 0;
  MTLAccelerationStructureDescriptor *desc =
      tlas_descriptor(op->usage, op->count, op->desc, op->desc_offset, (uint64_t)(uintptr_t)zero, 0, true);
  [a->encoder buildAccelerationStructure:dst descriptor:desc scratchBuffer:scratch scratchBufferOffset:op->scratch_offset];
  return 1;
}

/* The pass with a mode (shadow or async): the prefix as the base's loop
 * makes it, then the top levels after a failure (as_async.h vm_as_run).
 * The daemon publishes the result to the ticket's status word. */
static struct vm_as_result
encode_pass_as(struct vm_rt_encode_params *p, uint32_t mode) {
  struct vm_as_result r = {0, 0, 0, 0};
  @autoreleasepool {
    struct as_pass a = {
        .cb = (id<MTLCommandBuffer>)(uintptr_t)p->cmdbuf,
        .p = p,
        .ops = (const struct vm_rt_op *)(uintptr_t)p->ops,
        .label = p->label ? [NSString stringWithUTF8String:(const char *)(uintptr_t)p->label] : nil,
    };
    a.encoder = open_encoder(a.cb, p, a.label, NULL);
    struct vm_as_ops ops = {&a, as_encode, as_is_top, as_standin};
    r = vm_as_run(p->count, mode, &ops);
    if (a.encoder)
      [a.encoder endEncoding];
  }
  p->done = r.done;
  return r;
}

struct vm_as_result
vm_rt_encode_as(struct vm_rt_encode_params *p, uint32_t mode) {
  if (!VM_PROFILE_ON())
    return encode_pass_as(p, mode);
  uint64_t cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
  uint64_t wall = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  struct vm_as_result r = encode_pass_as(p, mode);
  vm_frame_profile_add_encode_ns(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu,
                                 clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - wall);
  return r;
}

static void
encode_pass(struct vm_rt_encode_params *p, struct as_sampling *s) {
  const struct vm_rt_op *ops = (const struct vm_rt_op *)(uintptr_t)p->ops;
  id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)(uintptr_t)p->cmdbuf;
  uint32_t done = 0;
  @autoreleasepool {
    NSString *label = p->label ? [NSString stringWithUTF8String:(const char *)(uintptr_t)p->label] : nil;
    id<MTLAccelerationStructureCommandEncoder> encoder = open_encoder(cb, p, label, s);
    if (encoder) {
      while (done < p->count && encode_op(cb, &encoder, p, label, &ops[done], s))
        done++;
      [encoder endEncoding];
    }
  }
  p->done = done;
}

/* With the frame profile on, native thread CPU and wall time go to
 * encode_native_{cpu,wall}_ns as for the VM_Encode*Pass calls. */
static void
profiled_encode_pass(struct vm_rt_encode_params *p, struct as_sampling *s) {
  if (!VM_PROFILE_ON()) {
    encode_pass(p, s);
    return;
  }
  uint64_t cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
  uint64_t wall = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  encode_pass(p, s);
  vm_frame_profile_add_encode_ns(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu,
                                 clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - wall);
}

NTSTATUS
_VM_EncodeAccelerationStructurePass(void *args) {
  profiled_encode_pass(args, NULL);
  return 0;
}

/* VM_GPU_PROFILE_ENCODE_ACCEL (gpu_profile.h, winemetal_unix.c): the pass
 * as above, its encoders sampling into buffer. The encoders that sample. */
uint64_t
vm_rt_encode_sampled(struct vm_rt_encode_params *p, obj_handle_t buffer, uint32_t base, uint32_t count) {
  struct as_sampling s = {.buffer = (id<MTLCounterSampleBuffer>)(uintptr_t)buffer, .base = base, .count = count};
  profiled_encode_pass(p, &s);
  return s.mask;
}
