/* victorymetal: small Metal queries and pipeline helpers winemetal lacks (msc.h). */
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <time.h>
#include "../msc.h"
#include "../winemetal_thunks.h"

typedef int NTSTATUS;

NTSTATUS _VM_GpuResourceID(void *args) {
  struct vm_resource_id_params *p = args;
  p->ret = 0;
  id obj = (id)p->handle;
  if ([obj conformsToProtocol:@protocol(MTLTexture)])
    p->ret = [(id<MTLTexture>)obj gpuResourceID]._impl;
  else if ([obj conformsToProtocol:@protocol(MTLSamplerState)])
    p->ret = [(id<MTLSamplerState>)obj gpuResourceID]._impl;
  return 0;
}

NTSTATUS _VM_ResidencyBytes(void *args) {
  struct vm_residency_params *p = args;
  p->bytes = [(id<MTLResidencySet>)p->handle allocatedSize];
  return 0;
}

NTSTATUS _VM_NewRenderPipelineWithVertex(void *args) {
  struct vm_render_pso_params *p = args;
  p->ret_pso = 0;
  p->ret_error = 0;
  id<MTLDevice> device = (id<MTLDevice>)p->device;
  MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
  for (unsigned i = 0; i < 8; i++) {
    desc.colorAttachments[i].pixelFormat = (MTLPixelFormat)p->colors[i].pixel_format;
    desc.colorAttachments[i].blendingEnabled = p->colors[i].blending_enabled != 0;
    desc.colorAttachments[i].sourceRGBBlendFactor = (MTLBlendFactor)p->colors[i].src_rgb;
    desc.colorAttachments[i].destinationRGBBlendFactor = (MTLBlendFactor)p->colors[i].dst_rgb;
    desc.colorAttachments[i].rgbBlendOperation = (MTLBlendOperation)p->colors[i].op_rgb;
    desc.colorAttachments[i].sourceAlphaBlendFactor = (MTLBlendFactor)p->colors[i].src_alpha;
    desc.colorAttachments[i].destinationAlphaBlendFactor = (MTLBlendFactor)p->colors[i].dst_alpha;
    desc.colorAttachments[i].alphaBlendOperation = (MTLBlendOperation)p->colors[i].op_alpha;
    desc.colorAttachments[i].writeMask = (MTLColorWriteMask)p->colors[i].write_mask;
  }
  desc.depthAttachmentPixelFormat = (MTLPixelFormat)p->depth_pixel_format;
  desc.stencilAttachmentPixelFormat = (MTLPixelFormat)p->stencil_pixel_format;
  desc.rasterSampleCount = p->sample_count ? p->sample_count : 1;
  desc.alphaToCoverageEnabled = p->alpha_to_coverage != 0;
  desc.rasterizationEnabled = p->rasterization_enabled != 0;
  desc.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)p->topology_class;
  desc.maxTessellationFactor = 64;
  desc.vertexFunction = (id<MTLFunction>)p->vertex_function;
  desc.fragmentFunction = (id<MTLFunction>)p->fragment_function;

  if (p->num_attrs > 0) {
    MTLVertexDescriptor *vd = [[MTLVertexDescriptor alloc] init];
    unsigned na = p->num_attrs > 32 ? 32 : p->num_attrs;
    for (unsigned i = 0; i < na; i++) {
      unsigned idx = p->attrs[i].attribute_index;
      if (idx >= 31)
        continue;
      vd.attributes[idx].format = (MTLVertexFormat)p->attrs[i].format;
      vd.attributes[idx].offset = p->attrs[i].offset;
      vd.attributes[idx].bufferIndex = p->attrs[i].buffer_index;
    }
    unsigned nl = p->num_layouts > 32 ? 32 : p->num_layouts;
    for (unsigned i = 0; i < nl; i++) {
      unsigned bi = p->layouts[i].buffer_index;
      if (bi >= 31)
        continue;
      vd.layouts[bi].stride = p->layouts[i].stride;
      vd.layouts[bi].stepFunction = (MTLVertexStepFunction)p->layouts[i].step_function;
      vd.layouts[bi].stepRate = p->layouts[i].step_rate ? p->layouts[i].step_rate : 1;
    }
    desc.vertexDescriptor = vd;
    [vd release];
  }

  NSError *err = nil;
  uint32_t archive_mode = p->archive_mode;
  p->archive_mode = VM_RENDER_ARCHIVE_NONE;
  MTLPipelineOption options = MTLPipelineOptionNone;
  if (@available(macOS 11, *)) {
    if (archive_mode == VM_RENDER_ARCHIVE_LOOKUP) {
      if (p->lookup_archive_count) {
        id<MTLBinaryArchive> archives[UINT8_MAX];
        for (unsigned i = 0; i < p->lookup_archive_count; i++)
          archives[i] = (id<MTLBinaryArchive>)p->lookup_archives[i];
        desc.binaryArchives = [NSArray arrayWithObjects:archives count:p->lookup_archive_count];
      } else if (p->archive) {
        desc.binaryArchives = @[(id<MTLBinaryArchive>)p->archive];
      }
      options = MTLPipelineOptionFailOnBinaryArchiveMiss;
    }
  }
  id<MTLRenderPipelineState> pso =
      [device newRenderPipelineStateWithDescriptor:desc options:options reflection:nil error:&err];
  if (@available(macOS 11, *)) {
    if (pso && archive_mode == VM_RENDER_ARCHIVE_LOOKUP) {
      p->archive_mode = VM_RENDER_ARCHIVE_HIT;
    } else if (pso && archive_mode == VM_RENDER_ARCHIVE_COLLECT) {
      id<MTLBinaryArchive> archive = (id<MTLBinaryArchive>)p->archive;
      if ([archive addRenderPipelineFunctionsWithDescriptor:desc error:NULL])
        p->archive_mode = VM_RENDER_ARCHIVE_ADDED;
    }
  }
  p->ret_pso = (uint64_t)pso;
  p->ret_error = (uint64_t)[err retain];
  [desc release];
  return 0;
}

/* VM_RemapPages (winemetal_thunks.h). */
NTSTATUS _VM_RemapPages(void *args) {
  struct vm_remap_pages_params *p = args;
  const struct vm_remap_range *ranges = (const struct vm_remap_range *)(uintptr_t)p->ranges;
  mach_port_t task = mach_task_self();
  p->done = 0;
  p->error = 0;
  for (uint32_t i = 0; i < p->count; i++) {
    const struct vm_remap_range *r = &ranges[i];
    if (r->src) {
      mach_vm_address_t at = r->dst;
      vm_prot_t cur = 0, max = 0;
      kern_return_t kr = mach_vm_remap(task, &at, r->len, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, task, r->src, FALSE,
                                       &cur, &max, VM_INHERIT_SHARE);
      if (kr != KERN_SUCCESS || at != r->dst) {
        p->error = kr != KERN_SUCCESS ? kr : KERN_INVALID_ADDRESS;
        return 0;
      }
    } else {
      /* No access now or after a VirtualProtect: Wine still believes the
       * page committed and would mprotect it readable. */
      mach_vm_address_t at = r->dst;
      kern_return_t kr = mach_vm_map(task, &at, r->len, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, MEMORY_OBJECT_NULL, 0,
                                     FALSE, VM_PROT_NONE, VM_PROT_NONE, VM_INHERIT_NONE);
      if (kr != KERN_SUCCESS || at != r->dst) {
        p->error = kr != KERN_SUCCESS ? kr : KERN_INVALID_ADDRESS;
        return 0;
      }
    }
    p->done = i + 1;
  }
  return 0;
}

static uint64_t pool_now_ns(void) {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

/* VM_PoolHeapNew (winemetal_thunks.h), as six-bets S10's heap_make. */
NTSTATUS _VM_PoolHeapNew(void *args) {
  struct vm_pool_heap_params *p = args;
  @autoreleasepool {
    id<MTLDevice> device = (id<MTLDevice>)p->device;
    p->max_buffer_length = [device maxBufferLength];
    if (!p->length || p->length > p->max_buffer_length) {
      p->status = VM_POOL_HEAP_TOO_LARGE;
      return 0;
    }
    MTLResourceOptions options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    MTLSizeAndAlign need = [device heapBufferSizeAndAlignWithLength:p->length options:options];
    MTLHeapDescriptor *desc = [[MTLHeapDescriptor alloc] init];
    desc.type = MTLHeapTypePlacement;
    desc.storageMode = MTLStorageModeShared;
    desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    desc.size = need.size;
    if (@available(macOS 15, *))
      desc.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize64;
    uint64_t start = pool_now_ns();
    id<MTLHeap> heap = [device newHeapWithDescriptor:desc];
    p->create_ns = pool_now_ns() - start;
    [desc release];
    if (!heap) {
      p->status = VM_POOL_HEAP_HEAP_REFUSED;
      return 0;
    }
    start = pool_now_ns();
    id<MTLBuffer> buffer = [heap newBufferWithLength:p->length options:options offset:0];
    p->backing_ns = pool_now_ns() - start;
    if (!buffer || ![buffer contents]) {
      p->status = buffer ? VM_POOL_HEAP_NO_CONTENTS : VM_POOL_HEAP_BUFFER_REFUSED;
      [buffer release];
      [heap release];
      return 0;
    }
    p->heap = (uint64_t)heap;
    p->buffer = (uint64_t)buffer;
    p->contents = (uint64_t)[buffer contents];
    p->gpu_address = [buffer gpuAddress];
    p->heap_size = [heap size];
    p->status = VM_POOL_HEAP_OK;
  }
  return 0;
}
