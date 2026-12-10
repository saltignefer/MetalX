#include <errno.h>
#include <stdio.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>
#include <pthread.h>
#import <Cocoa/Cocoa.h>
#import <ColorSync/ColorSync.h>
#import <CoreFoundation/CFRunLoop.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>
#include "objc/objc-runtime.h"
#include <bootstrap.h>
#include <mach/mach_port.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <libproc.h>
#include <unistd.h>
#define WINEMETAL_API
#include "../winemetal_thunks.h"
#include "../airconv_thunks.h"
#include "../metalfx.h"
#include "../msc.h"
#include "../frame_profile.h"
#include "../pass.h"
#include "../rt.h"
#include "../gpu_profile.h"
#include "gpu_clock.h"

typedef int NTSTATUS;
#define STATUS_SUCCESS 0
#define STATUS_UNSUCCESSFUL 0xC0000001

void
execute_on_main(dispatch_block_t block) {
  if ([NSThread isMainThread]) {
    block();
  } else {
    dispatch_sync(dispatch_get_main_queue(), block);
  }
}

static NTSTATUS
_NSObject_retain(NSObject **obj) {
  [*obj retain];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSObject_release(NSObject **obj) {
  [*obj release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSArray_object(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(NSArray *)params->handle objectAtIndex:params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSArray_count(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(NSArray *)params->handle count];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCopyAllDevices(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  params->ret = (obj_handle_t)MTLCopyAllDevices();
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_recommendedMaxWorkingSetSize(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle recommendedMaxWorkingSetSize];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_currentAllocatedSize(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle currentAllocatedSize];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_name(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle name];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSString_getCString(void *obj) {
  struct unixcall_nsstring_getcstring *params = obj;
  params->ret = (uint32_t)[(NSString *)params->str getCString:(char *)params->buffer_ptr
                                                    maxLength:params->max_length
                                                     encoding:params->encoding];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newCommandQueue(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle newCommandQueueWithMaxCommandBufferCount:params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSAutoreleasePool_alloc_init(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  params->ret = (obj_handle_t)[[NSAutoreleasePool alloc] init];
  return STATUS_SUCCESS;
}

static bool
gpu_fault_info_enabled(void) {
  static dispatch_once_t once;
  static int gpu_fault_info;
  dispatch_once(&once, ^{
    const char *value = getenv("VICTORY_METAL_GPU_FAULT_INFO");
    gpu_fault_info = value && strcmp(value, "1") == 0;
  });
  return gpu_fault_info;
}

/* VICTORY_METAL_BRIDGE_ENCODE_FAST=1: the render and compute chains skip the
 * Metal sends that would not change encoder state (encode_filter.h). */
static bool
encode_fast_enabled(void) {
  static dispatch_once_t once;
  static int fast;
  dispatch_once(&once, ^{
    const char *value = getenv("VICTORY_METAL_BRIDGE_ENCODE_FAST");
    fast = value && strcmp(value, "1") == 0;
  });
  return fast;
}

#include "encode_filter.h"

static NTSTATUS
_MTLCommandBuffer_commit(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  if (VM_PROFILE_ON())
    vm_frame_profile_commit_slow((void *)params->handle);
  vm_gpu_clock_commit((id<MTLCommandBuffer>)params->handle);
  [(id<MTLCommandBuffer>)params->handle commit];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_waitUntilCompleted(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  @autoreleasepool {
    [(id<MTLCommandBuffer>)params->handle waitUntilCompleted];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_status(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLCommandBuffer>)params->handle status];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newSharedEvent(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  @autoreleasepool {
    params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle newSharedEvent];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLSharedEvent_signaledValue(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLSharedEvent>)params->handle signaledValue];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_encodeSignalEvent(void *obj) {
  struct unixcall_generic_obj_obj_uint64_noret *params = obj;
  [(id<MTLCommandBuffer>)params->handle encodeSignalEvent:(id<MTLSharedEvent>)params->arg0 value:params->arg1];
  return STATUS_SUCCESS;
}

/* The +1 creators below (new*, heapTextureSizeAndAlign) drain a pool of
 * their own: whatever Metal autoreleases inside them goes here, and the PE
 * side needs no NSAutoreleasePool round trip around them (VM_NativePools,
 * winemetal_thunks.h). What they return is +1 and outlives the pool. */
static NTSTATUS
_MTLDevice_newBuffer(void *obj) {
  struct unixcall_mtldevice_newbuffer *params = obj;
  @autoreleasepool {
    id<MTLDevice> device = (id<MTLDevice>)params->device;
    struct WMTBufferInfo *info = params->info.ptr;
    id<MTLBuffer> buffer;
    if (info->memory.ptr) {
      buffer = [device newBufferWithBytesNoCopy:info->memory.ptr
                                         length:info->length
                                        options:(enum MTLResourceOptions)info->options
                                    deallocator:NULL];
    } else {
      buffer = [device newBufferWithLength:info->length options:(enum MTLResourceOptions)info->options];
      info->memory.ptr = [buffer storageMode] == MTLStorageModePrivate ? NULL : [buffer contents];
    }
    VM_PROFILE_COUNT(VM_PROFILE_BUFFER);
    params->ret = (obj_handle_t)buffer;
    info->gpu_address = [buffer gpuAddress];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newSamplerState(void *obj) {
  struct unixcall_mtldevice_newsamplerstate *params = obj;
  @autoreleasepool {
    id<MTLDevice> device = (id<MTLDevice>)params->device;
    struct WMTSamplerInfo *info = params->info.ptr;

    MTLSamplerDescriptor *sampler_desc = [[MTLSamplerDescriptor alloc] init];
    sampler_desc.borderColor = (MTLSamplerBorderColor)info->border_color;
    sampler_desc.rAddressMode = (MTLSamplerAddressMode)info->r_address_mode;
    sampler_desc.sAddressMode = (MTLSamplerAddressMode)info->s_address_mode;
    sampler_desc.tAddressMode = (MTLSamplerAddressMode)info->t_address_mode;
    sampler_desc.magFilter = (MTLSamplerMinMagFilter)info->mag_filter;
    sampler_desc.minFilter = (MTLSamplerMinMagFilter)info->min_filter;
    sampler_desc.mipFilter = (MTLSamplerMipFilter)info->mip_filter;
    sampler_desc.compareFunction = (MTLCompareFunction)info->compare_function;
    sampler_desc.lodMaxClamp = info->lod_max_clamp;
    sampler_desc.lodMinClamp = info->lod_min_clamp;
    sampler_desc.maxAnisotropy = info->max_anisotroy;
    sampler_desc.lodAverage = info->lod_average;
    sampler_desc.normalizedCoordinates = info->normalized_coords;
    sampler_desc.supportArgumentBuffers = info->support_argument_buffers;

    id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sampler_desc];
    info->gpu_resource_id = info->support_argument_buffers ? [sampler gpuResourceID]._impl : 0;
    params->ret = (obj_handle_t)sampler;
    [sampler_desc release];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newDepthStencilState(void *obj) {
  struct unixcall_mtldevice_newdepthstencilstate *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  const struct WMTDepthStencilInfo *info = params->info.ptr;

  MTLDepthStencilDescriptor *desc = [[MTLDepthStencilDescriptor alloc] init];
  desc.depthCompareFunction = (MTLCompareFunction)info->depth_compare_function;
  desc.depthWriteEnabled = info->depth_write_enabled;

  if (info->front_stencil.enabled) {
    desc.frontFaceStencil.depthStencilPassOperation = (MTLStencilOperation)info->front_stencil.depth_stencil_pass_op;
    desc.frontFaceStencil.depthFailureOperation = (MTLStencilOperation)info->front_stencil.depth_fail_op;
    desc.frontFaceStencil.stencilFailureOperation = (MTLStencilOperation)info->front_stencil.stencil_fail_op;
    desc.frontFaceStencil.stencilCompareFunction = (MTLCompareFunction)info->front_stencil.stencil_compare_function;
    desc.frontFaceStencil.writeMask = info->front_stencil.write_mask;
    desc.frontFaceStencil.readMask = info->front_stencil.read_mask;
  }

  if (info->back_stencil.enabled) {
    desc.backFaceStencil.depthStencilPassOperation = (MTLStencilOperation)info->back_stencil.depth_stencil_pass_op;
    desc.backFaceStencil.depthFailureOperation = (MTLStencilOperation)info->back_stencil.depth_fail_op;
    desc.backFaceStencil.stencilFailureOperation = (MTLStencilOperation)info->back_stencil.stencil_fail_op;
    desc.backFaceStencil.stencilCompareFunction = (MTLCompareFunction)info->back_stencil.stencil_compare_function;
    desc.backFaceStencil.writeMask = info->back_stencil.write_mask;
    desc.backFaceStencil.readMask = info->back_stencil.read_mask;
  }

  params->ret = (obj_handle_t)[device newDepthStencilStateWithDescriptor:desc];
  [desc release];
  return STATUS_SUCCESS;
}

MTLPixelFormat to_metal_pixel_format(enum WMTPixelFormat format) {
  return (MTLPixelFormat)ORIGINAL_FORMAT(format);
}

void
fill_texture_descriptor(MTLTextureDescriptor *desc, struct WMTTextureInfo *info) {
  desc.textureType = (MTLTextureType)info->type;
  desc.pixelFormat = to_metal_pixel_format(info->pixel_format);
  desc.width = info->width;
  desc.height = info->height;
  desc.depth = info->depth;
  desc.arrayLength = info->array_length;
  desc.mipmapLevelCount = info->mipmap_level_count;
  desc.sampleCount = info->sample_count;
  desc.usage = (MTLTextureUsage)info->usage;
  desc.resourceOptions = (MTLResourceOptions)info->options;
};

void
extract_texture_descriptor(id<MTLTexture> desc, struct WMTTextureInfo *info) {
  info->type = desc.textureType;
  info->pixel_format = desc.pixelFormat;
  info->width = desc.width;
  info->height = desc.height;
  info->depth = desc.depth;
  info->array_length = desc.arrayLength;
  info->mipmap_level_count = desc.mipmapLevelCount;
  info->sample_count = desc.sampleCount;
  info->usage = desc.usage;
  info->options = (enum WMTResourceOptions)desc.resourceOptions;
  info->reserved = 0;
};

static NTSTATUS
_MTLDevice_newTexture(void *obj) {
  struct unixcall_mtldevice_newtexture *params = obj;
  @autoreleasepool {
    id<MTLDevice> device = (id<MTLDevice>)params->device;
    struct WMTTextureInfo *info = params->info.ptr;
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    fill_texture_descriptor(desc, info);

    id<MTLTexture> ret = [device newTextureWithDescriptor:desc];
    VM_PROFILE_COUNT(VM_PROFILE_TEXTURE);
    params->ret = (obj_handle_t)ret;
    info->gpu_resource_id = [ret gpuResourceID]._impl;
    info->mach_port = 0;

    [desc release];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLBuffer_newTexture(void *obj) {
  struct unixcall_mtlbuffer_newtexture *params = obj;
  @autoreleasepool {
    id<MTLBuffer> buffer = (id<MTLBuffer>)params->buffer;
    struct WMTTextureInfo *info = params->info.ptr;
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    fill_texture_descriptor(desc, info);

    id<MTLTexture> ret = [buffer newTextureWithDescriptor:desc offset:params->offset bytesPerRow:params->bytes_per_row];
    VM_PROFILE_COUNT(VM_PROFILE_TEXTURE);
    params->ret = (obj_handle_t)ret;
    info->gpu_resource_id = [ret gpuResourceID]._impl;
    info->mach_port = 0;

    [desc release];
  }
  return STATUS_SUCCESS;
}

static inline MTLTextureSwizzleChannels
to_metal_swizzle(struct WMTTextureSwizzleChannels swizzle, enum WMTPixelFormat format) {
  return MTLTextureSwizzleChannelsMake(
      (MTLTextureSwizzle)DECODE_FORMAT_COMPONENT_SWIZZLE(format, 0, swizzle.r),
      (MTLTextureSwizzle)DECODE_FORMAT_COMPONENT_SWIZZLE(format, 1, swizzle.g),
      (MTLTextureSwizzle)DECODE_FORMAT_COMPONENT_SWIZZLE(format, 2, swizzle.b),
      (MTLTextureSwizzle)DECODE_FORMAT_COMPONENT_SWIZZLE(format, 3, swizzle.a)
  );
}

static NTSTATUS
_MTLTexture_newTextureView(void *obj) {
  struct unixcall_mtltexture_newtextureview *params = obj;
  @autoreleasepool {
    id<MTLTexture> texture = (id<MTLTexture>)params->texture;

    id<MTLTexture> ret = [texture
        newTextureViewWithPixelFormat:to_metal_pixel_format(params->format)
                          textureType:(MTLTextureType)params->texture_type
                               levels:NSMakeRange(params->level_start, params->level_count)
                               slices:NSMakeRange(params->slice_start, params->slice_count)
                              swizzle:to_metal_swizzle(params->swizzle, params->format)];
    params->ret = (obj_handle_t)ret;
    params->gpu_resource_id = [ret gpuResourceID]._impl;
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_minimumLinearTextureAlignmentForPixelFormat(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle minimumLinearTextureAlignmentForPixelFormat:to_metal_pixel_format(params->arg)];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newLibrary(void *obj) {
  struct unixcall_mtldevice_newlibrary *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  NSError *err = NULL;
  params->ret_library = (obj_handle_t)[device newLibraryWithData:(dispatch_data_t)params->data error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLLibrary_newFunction(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  id<MTLLibrary> library = (id<MTLLibrary>)params->handle;
  NSString *name = [[NSString alloc] initWithCString:(char *)params->arg encoding:NSUTF8StringEncoding];
  params->ret = (obj_handle_t)[library newFunctionWithName:name];
  [name release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSString_lengthOfBytesUsingEncoding(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  params->ret = (uint64_t)[(NSString *)params->handle lengthOfBytesUsingEncoding:(NSStringEncoding)params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSObject_description(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  NSObject *object = (NSObject *)params->handle;
  if (gpu_fault_info_enabled() && [object isKindOfClass:[NSError class]]) {
    NSError *error = (NSError *)object;
    NSArray<id<MTLCommandBufferEncoderInfo>> *encoders = error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    if (encoders.count) {
      static NSString *const states[] = {@"Unknown", @"Completed", @"Affected", @"Pending", @"Faulted"};
      NSMutableString *message = [NSMutableString stringWithFormat:@"Error Domain=%@ Code=%ld %@",
          error.domain, (long)error.code, error.localizedDescription];
      for (id<MTLCommandBufferEncoderInfo> encoder in encoders) {
        NSUInteger state = encoder.errorState;
        [message appendFormat:@" [label=%@ state=%@]", encoder.label ?: @"<unlabeled>",
            state < sizeof(states) / sizeof(states[0]) ? states[state] : states[0]];
      }
      params->ret = (obj_handle_t)message;
      return STATUS_SUCCESS;
    }
  }
  params->ret = (obj_handle_t)[object description];
  return STATUS_SUCCESS;
}

/* The compute pipeline of `info`; max_total_threads, when not 0, is the
 * descriptor's maxTotalThreadsPerThreadgroup (VICTORY_METAL_PSO_TG_CAP). Metal
 * may make that pipeline for fewer threads than asked (a function's own limit):
 * such a pipeline is released and never collected, *ret_max_total_threads says
 * how many it had, and *ret_pso and *ret_error stay 0, so the caller makes the
 * pipeline again without the cap. */
static void
new_compute_pso(id<MTLDevice> device, const struct WMTComputePipelineInfo *info, uint32_t max_total_threads,
                obj_handle_t *ret_pso, obj_handle_t *ret_error, uint32_t *ret_max_total_threads) {
  MTLComputePipelineDescriptor *descriptor = [[MTLComputePipelineDescriptor alloc] init];
  NSError *err = NULL;
  descriptor.computeFunction = (id<MTLFunction>)info->compute_function;
  descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = info->tgsize_is_multiple_of_sgwidth;
  descriptor.supportIndirectCommandBuffers = info->support_indirect_command_buffers;
  if (max_total_threads)
    descriptor.maxTotalThreadsPerThreadgroup = max_total_threads;
  for (unsigned i = 0; i < 31; i++) {
    if (info->immutable_buffers & (1 << i))
      descriptor.buffers[i].mutability = MTLMutabilityImmutable;
  }
  if (info->num_binary_archives_for_lookup && info->binary_archives_for_lookup.ptr)
    descriptor.binaryArchives = [NSArray arrayWithObjects:(id<MTLBinaryArchive> *)info->binary_archives_for_lookup.ptr
                                                    count:info->num_binary_archives_for_lookup];
  MTLPipelineOption options =
      info->fail_on_binary_archive_miss ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone;
  id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:descriptor
                                                                          options:options
                                                                       reflection:nil
                                                                            error:&err];
  *ret_max_total_threads = pso ? (uint32_t)pso.maxTotalThreadsPerThreadgroup : 0;
  if (pso && max_total_threads && pso.maxTotalThreadsPerThreadgroup < max_total_threads) {
    [pso release];
    *ret_pso = 0;
    *ret_error = 0;
    [descriptor release];
    return;
  }
  *ret_pso = (obj_handle_t)pso;
  *ret_error = (obj_handle_t)[err retain];
  if (!err && info->binary_archive_for_serialization) {
    [(id<MTLBinaryArchive>)info->binary_archive_for_serialization addComputePipelineFunctionsWithDescriptor:descriptor
                                                                                                      error:&err];
  }
  [descriptor release];
}

static NTSTATUS
_MTLDevice_newComputePipelineState(void *obj) {
  struct unixcall_mtldevice_newcomputepso *params = obj;
  uint32_t made = 0;
  new_compute_pso((id<MTLDevice>)params->device, params->info.ptr, 0, &params->ret_pso, &params->ret_error, &made);
  return STATUS_SUCCESS;
}

static NTSTATUS
_VM_NewComputePipelineTgCap(void *obj) {
  struct unixcall_vm_newcomputepso_tgcap *params = obj;
  new_compute_pso((id<MTLDevice>)params->device, params->info.ptr, params->max_total_threads, &params->ret_pso,
                  &params->ret_error, &params->ret_max_total_threads);
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_blitCommandEncoder(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLCommandBuffer>)params->handle blitCommandEncoder];
  VM_PROFILE_COUNT(VM_PROFILE_BLIT_ENCODER);
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_computeCommandEncoder(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  id<MTLComputeCommandEncoder> encoder = [(id<MTLCommandBuffer>)params->handle
      computeCommandEncoderWithDispatchType:params->arg ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
  if (gpu_fault_info_enabled())
    encoder.label = @"compute helper";
  VM_PROFILE_COUNT(VM_PROFILE_COMPUTE_ENCODER);
  params->ret = (obj_handle_t)encoder;
  return STATUS_SUCCESS;
}

/* The load and store actions are cast as they are; the clear values are
 * set only for a Clear load. */
_Static_assert((int)WMTLoadActionDontCare == (int)MTLLoadActionDontCare, "load action values");
_Static_assert((int)WMTLoadActionLoad == (int)MTLLoadActionLoad, "load action values");
_Static_assert((int)WMTLoadActionClear == (int)MTLLoadActionClear, "load action values");

#include "pass_unix.m"

static NTSTATUS
_MTLCommandEncoder_endEncoding(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  [(id<MTLCommandEncoder>)params->handle endEncoding];
  return STATUS_SUCCESS;
}

#ifndef DXMT_NO_PRIVATE_API

typedef NS_ENUM(NSUInteger, MTLLogicOperation) {
  MTLLogicOperationClear,
  MTLLogicOperationSet,
  MTLLogicOperationCopy,
  MTLLogicOperationCopyInverted,
  MTLLogicOperationNoop,
  MTLLogicOperationInvert,
  MTLLogicOperationAnd,
  MTLLogicOperationNand,
  MTLLogicOperationOr,
  MTLLogicOperationNor,
  MTLLogicOperationXor,
  MTLLogicOperationEquivalence,
  MTLLogicOperationAndReverse,
  MTLLogicOperationAndInverted,
  MTLLogicOperationOrReverse,
  MTLLogicOperationOrInverted,
};

@interface
MTLRenderPipelineDescriptor ()

- (void)setLogicOperationEnabled:(BOOL)enable;
- (void)setLogicOperation:(MTLLogicOperation)op;

@end

@interface
MTLMeshRenderPipelineDescriptor ()

- (void)setLogicOperationEnabled:(BOOL)enable;
- (void)setLogicOperation:(MTLLogicOperation)op;

@end

#endif

static NTSTATUS
_MTLDevice_newRenderPipelineState(void *obj) {
  struct unixcall_mtldevice_newrenderpso *params = obj;
  const struct WMTRenderPipelineInfo *info = params->info.ptr;
  MTLRenderPipelineDescriptor *descriptor = [[MTLRenderPipelineDescriptor alloc] init];

  for (unsigned i = 0; i < 8; i++) {
    descriptor.colorAttachments[i].pixelFormat = to_metal_pixel_format(info->colors[i].pixel_format);
    descriptor.colorAttachments[i].blendingEnabled = info->colors[i].blending_enabled;
    descriptor.colorAttachments[i].writeMask = (MTLColorWriteMask)info->colors[i].write_mask;

    descriptor.colorAttachments[i].alphaBlendOperation = (MTLBlendOperation)info->colors[i].alpha_blend_operation;
    descriptor.colorAttachments[i].rgbBlendOperation = (MTLBlendOperation)info->colors[i].rgb_blend_operation;

    descriptor.colorAttachments[i].sourceRGBBlendFactor = (MTLBlendFactor)info->colors[i].src_rgb_blend_factor;
    descriptor.colorAttachments[i].sourceAlphaBlendFactor = (MTLBlendFactor)info->colors[i].src_alpha_blend_factor;
    descriptor.colorAttachments[i].destinationRGBBlendFactor = (MTLBlendFactor)info->colors[i].dst_rgb_blend_factor;
    descriptor.colorAttachments[i].destinationAlphaBlendFactor = (MTLBlendFactor)info->colors[i].dst_alpha_blend_factor;
  }

  for (unsigned i = 0; i < 31; i++) {
    if (info->immutable_fragment_buffers & (1 << i))
      descriptor.fragmentBuffers[i].mutability = MTLMutabilityImmutable;
    if (info->immutable_vertex_buffers & (1 << i))
      descriptor.vertexBuffers[i].mutability = MTLMutabilityImmutable;
  }

#ifndef DXMT_NO_PRIVATE_API
  [descriptor setLogicOperationEnabled:info->logic_operation_enabled];
  [descriptor setLogicOperation:(MTLLogicOperation)info->logic_operation];
#endif
  descriptor.depthAttachmentPixelFormat = to_metal_pixel_format(info->depth_pixel_format);
  descriptor.stencilAttachmentPixelFormat = to_metal_pixel_format(info->stencil_pixel_format);
  descriptor.alphaToCoverageEnabled = info->alpha_to_coverage_enabled;
  descriptor.rasterizationEnabled = info->rasterization_enabled;
  descriptor.rasterSampleCount = info->raster_sample_count;
  descriptor.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)info->input_primitive_topology;
  descriptor.tessellationPartitionMode = (MTLTessellationPartitionMode)info->tessellation_partition_mode;
  descriptor.tessellationFactorStepFunction = (MTLTessellationFactorStepFunction)info->tessellation_factor_step;
  descriptor.tessellationOutputWindingOrder = (MTLWinding)info->tessellation_output_winding_order;
  descriptor.maxTessellationFactor = info->max_tessellation_factor;

  descriptor.vertexFunction = (id<MTLFunction>)info->vertex_function;
  descriptor.fragmentFunction = (id<MTLFunction>)info->fragment_function;
  descriptor.supportIndirectCommandBuffers = info->support_indirect_command_buffers;

  if (info->num_binary_archives_for_lookup && info->binary_archives_for_lookup.ptr)
    descriptor.binaryArchives = [NSArray arrayWithObjects:(id<MTLBinaryArchive> *)info->binary_archives_for_lookup.ptr
                                                    count:info->num_binary_archives_for_lookup];
  NSError *err = NULL;
  MTLPipelineOption options =
      info->fail_on_binary_archive_miss ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone;
  params->ret_pso = (obj_handle_t)[(id<MTLDevice>)params->device newRenderPipelineStateWithDescriptor:descriptor
                                                                                              options:options
                                                                                           reflection:nil
                                                                                                error:&err];
  /* Return a usable PSO even if collection fails, with the add error in ret_error. */
  if (params->ret_pso && !err && info->binary_archive_for_serialization) {
    NSError *add_err = NULL;
    if (![(id<MTLBinaryArchive>)info->binary_archive_for_serialization
            addRenderPipelineFunctionsWithDescriptor:descriptor error:&add_err]) {
      err = add_err ?: [NSError errorWithDomain:@"victorymetal.archive" code:1 userInfo:nil];
    }
  }
  params->ret_error = (obj_handle_t)[err retain];
  [descriptor release];
  return STATUS_SUCCESS;
}

/* The mesh pipeline of `info` into params->ret_pso and ret_error. max_mesh and
 * max_object, each when not 0, are the threads every draw dispatches per mesh and
 * object threadgroup (VICTORY_METAL_MESH_TG_CAP): the descriptor's
 * maxTotalThreadsPerMeshThreadgroup and maxTotalThreadsPerObjectThreadgroup when
 * set_caps, else Metal's defaults. Metal may make the pipeline for fewer threads
 * than that (a function's own limit, register pressure): such a pipeline is
 * released and never collected, *ret_mesh and *ret_object say how many it had,
 * and ret_pso and ret_error stay 0, so no draw of the full group ever uses it. */
static NTSTATUS
new_mesh_render_pipeline_capped(struct unixcall_mtldevice_newmeshrenderpso *params,
                                const struct WMTMeshRenderPipelineInfo *info, id<MTLFunction> stage_in,
                                uint32_t max_mesh, uint32_t max_object, BOOL set_caps, uint32_t *ret_mesh,
                                uint32_t *ret_object) {
  MTLMeshRenderPipelineDescriptor *descriptor = [[MTLMeshRenderPipelineDescriptor alloc] init];

  for (unsigned i = 0; i < 8; i++) {
    descriptor.colorAttachments[i].pixelFormat = to_metal_pixel_format(info->colors[i].pixel_format);
    descriptor.colorAttachments[i].blendingEnabled = info->colors[i].blending_enabled;
    descriptor.colorAttachments[i].writeMask = (MTLColorWriteMask)info->colors[i].write_mask;

    descriptor.colorAttachments[i].alphaBlendOperation = (MTLBlendOperation)info->colors[i].alpha_blend_operation;
    descriptor.colorAttachments[i].rgbBlendOperation = (MTLBlendOperation)info->colors[i].rgb_blend_operation;

    descriptor.colorAttachments[i].sourceRGBBlendFactor = (MTLBlendFactor)info->colors[i].src_rgb_blend_factor;
    descriptor.colorAttachments[i].sourceAlphaBlendFactor = (MTLBlendFactor)info->colors[i].src_alpha_blend_factor;
    descriptor.colorAttachments[i].destinationRGBBlendFactor = (MTLBlendFactor)info->colors[i].dst_rgb_blend_factor;
    descriptor.colorAttachments[i].destinationAlphaBlendFactor = (MTLBlendFactor)info->colors[i].dst_alpha_blend_factor;
  }

  for (unsigned i = 0; i < 31; i++) {
    if (info->immutable_fragment_buffers & (1 << i))
      descriptor.fragmentBuffers[i].mutability = MTLMutabilityImmutable;
    if (info->immutable_mesh_buffers & (1 << i))
      descriptor.meshBuffers[i].mutability = MTLMutabilityImmutable;
    if (info->immutable_object_buffers & (1 << i))
      descriptor.objectBuffers[i].mutability = MTLMutabilityImmutable;
  }

#ifndef DXMT_NO_PRIVATE_API
  [descriptor setLogicOperationEnabled:info->logic_operation_enabled];
  [descriptor setLogicOperation:(MTLLogicOperation)info->logic_operation];
#endif
  descriptor.depthAttachmentPixelFormat = to_metal_pixel_format(info->depth_pixel_format);
  descriptor.stencilAttachmentPixelFormat = to_metal_pixel_format(info->stencil_pixel_format);
  descriptor.alphaToCoverageEnabled = info->alpha_to_coverage_enabled;
  descriptor.rasterizationEnabled = info->rasterization_enabled;
  descriptor.rasterSampleCount = info->raster_sample_count;

  descriptor.objectFunction = (id<MTLFunction>)info->object_function;
  descriptor.meshFunction = (id<MTLFunction>)info->mesh_function;
  descriptor.fragmentFunction = (id<MTLFunction>)info->fragment_function;
  descriptor.payloadMemoryLength = info->payload_memory_length;
  if (stage_in) {
    MTLLinkedFunctions *linked = [[MTLLinkedFunctions alloc] init];
    linked.functions = @[stage_in];
    descriptor.objectLinkedFunctions = linked;
    [linked release];
  }

  descriptor.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = info->mesh_tgsize_is_multiple_of_sgwidth;
  descriptor.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth = info->object_tgsize_is_multiple_of_sgwidth;
  descriptor.supportIndirectCommandBuffers = info->support_indirect_command_buffers;
  if (set_caps && max_mesh)
    descriptor.maxTotalThreadsPerMeshThreadgroup = max_mesh;
  if (set_caps && max_object)
    descriptor.maxTotalThreadsPerObjectThreadgroup = max_object;

  MTLPipelineOption options = MTLPipelineOptionNone;
  BOOL archives_supported = NO;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15, *)) {
    archives_supported = YES;
    if (info->num_binary_archives_for_lookup && info->binary_archives_for_lookup.ptr)
      descriptor.binaryArchives = [NSArray arrayWithObjects:(id<MTLBinaryArchive> *)info->binary_archives_for_lookup.ptr
                                                      count:info->num_binary_archives_for_lookup];
    options = info->fail_on_binary_archive_miss ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone;
  }
#endif
  NSError *err = NULL;
  id<MTLRenderPipelineState> pso = [(id<MTLDevice>)params->device newRenderPipelineStateWithMeshDescriptor:descriptor
                                                                                                    options:options
                                                                                                 reflection:nil
                                                                                                      error:&err];
  *ret_mesh = pso ? (uint32_t)pso.maxTotalThreadsPerMeshThreadgroup : 0;
  *ret_object = pso ? (uint32_t)pso.maxTotalThreadsPerObjectThreadgroup : 0;
  if (pso && ((max_mesh && *ret_mesh < max_mesh) || (max_object && *ret_object < max_object))) {
    [pso release];
    params->ret_pso = 0;
    params->ret_error = 0;
    [descriptor release];
    return STATUS_SUCCESS;
  }
  params->ret_pso = (obj_handle_t)pso;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15, *)) {
    if (params->ret_pso && !err && info->binary_archive_for_serialization) {
      NSError *add_err = NULL;
      if (![(id<MTLBinaryArchive>)info->binary_archive_for_serialization
              addMeshRenderPipelineFunctionsWithDescriptor:descriptor error:&add_err]) {
        err = add_err ?: [NSError errorWithDomain:@"victorymetal.archive" code:1 userInfo:nil];
      }
    }
  }
#endif
  if (params->ret_pso && !err && !archives_supported &&
      (info->fail_on_binary_archive_miss || info->binary_archive_for_serialization)) {
    err = [NSError errorWithDomain:@"victorymetal.archive" code:2 userInfo:nil];
  }
  params->ret_error = (obj_handle_t)[err retain];
  [descriptor release];
  return STATUS_SUCCESS;
}

static NTSTATUS
new_mesh_render_pipeline(struct unixcall_mtldevice_newmeshrenderpso *params,
                         const struct WMTMeshRenderPipelineInfo *info, id<MTLFunction> stage_in) {
  uint32_t mesh = 0, object = 0;
  return new_mesh_render_pipeline_capped(params, info, stage_in, 0, 0, NO, &mesh, &object);
}

static NTSTATUS
_MTLDevice_newMeshRenderPipelineState(void *obj) {
  struct unixcall_mtldevice_newmeshrenderpso *params = obj;
  return new_mesh_render_pipeline(params, params->info.ptr, nil);
}

static NTSTATUS
_VM_NewMeshPipelineTgCap(void *obj) {
  struct unixcall_vm_newmeshpso_tgcap *params = obj;
  struct unixcall_mtldevice_newmeshrenderpso made = {.device = params->device, .info = params->info};
  NTSTATUS st = new_mesh_render_pipeline_capped(&made, params->info.ptr, nil, params->max_mesh_threads,
                                                params->max_object_threads,
                                                !(params->flags & VM_MESH_TG_CAP_UNCAPPED),
                                                &params->ret_max_mesh_threads, &params->ret_max_object_threads);
  params->ret_pso = made.ret_pso;
  params->ret_error = made.ret_error;
  return st;
}

static NTSTATUS
_VM_NewGeometryPipeline(void *obj) {
  struct unixcall_geometry_pso *params = obj;
  const struct WMTGeometryFunctions *f = params->functions.ptr;
  struct WMTMeshRenderPipelineInfo info = *(const struct WMTMeshRenderPipelineInfo *)params->pipeline.info.ptr;
  if (!f || !f->vertex_library || !f->geometry_library || !f->stage_in_library ||
      !f->vertex_name.ptr || !f->geometry_name.ptr) {
    params->pipeline.ret_pso = 0;
    params->pipeline.ret_error = (obj_handle_t)[[NSError alloc] initWithDomain:@"victorymetal.geometry" code:2 userInfo:
        @{NSLocalizedDescriptionKey: @"Invalid geometry pipeline function arguments"}];
    return STATUS_SUCCESS;
  }
  MTLFunctionConstantValues *values = [[MTLFunctionConstantValues alloc] init];
  BOOL tess = NO;
  [values setConstantValue:&tess type:MTLDataTypeBool withName:@"tessellationEnabled"];
  NSString *object_name = [NSString stringWithFormat:@"%s.dxil_irconverter_object_shader",
                           (const char *)f->vertex_name.ptr];
  NSError *err = nil;
  id<MTLFunction> object = [(id<MTLLibrary>)f->vertex_library newFunctionWithName:object_name
                                                             constantValues:values error:&err];
  id<MTLFunction> mesh = nil, helper = nil;
  if (object) {
    err = nil;
    [values setConstantValue:&f->vertex_output_size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    NSString *name = [NSString stringWithUTF8String:f->geometry_name.ptr];
    mesh = [(id<MTLLibrary>)f->geometry_library newFunctionWithName:name constantValues:values error:&err];
  }
  if (mesh) {
    id<MTLLibrary> lib = (id<MTLLibrary>)f->stage_in_library;
    NSString *name = lib.functionNames.firstObject;
    if (name)
      helper = [lib newFunctionWithName:name];
  }
  if (helper) {
    info.object_function = (obj_handle_t)object;
    info.mesh_function = (obj_handle_t)mesh;
    new_mesh_render_pipeline(&params->pipeline, &info, helper);
  } else {
    params->pipeline.ret_pso = 0;
    params->pipeline.ret_error = (obj_handle_t)(err ? [err retain] :
        [[NSError alloc] initWithDomain:@"victorymetal.geometry" code:1 userInfo:
         @{NSLocalizedDescriptionKey: @"Missing geometry-emulation shader or object stage-in"}]);
  }
  [helper release];
  [mesh release];
  [object release];
  [values release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLBlitCommandEncoder_encodeCommands(void *obj) {
  struct unixcall_generic_obj_cmd_noret *params = obj;
  const struct wmtcmd_base *next = params->cmd_head.ptr;
  id<MTLBlitCommandEncoder> encoder = (id<MTLBlitCommandEncoder>)params->encoder;
  while (next) {
    switch ((enum WMTBlitCommandType)next->type) {
    default:
      assert(!next->type && "unhandled blit command type");
      break;
    case WMTBlitCommandCopyFromBufferToBuffer: {
      struct wmtcmd_blit_copy_from_buffer_to_buffer *body = (struct wmtcmd_blit_copy_from_buffer_to_buffer *)next;
      [encoder copyFromBuffer:(id<MTLBuffer>)body->src
                 sourceOffset:body->src_offset
                     toBuffer:(id<MTLBuffer>)body->dst
            destinationOffset:body->dst_offset
                         size:body->copy_length];
      break;
    }
    case WMTBlitCommandCopyFromBufferToTexture: {
      struct wmtcmd_blit_copy_from_buffer_to_texture *body = (struct wmtcmd_blit_copy_from_buffer_to_texture *)next;
      [encoder copyFromBuffer:(id<MTLBuffer>)body->src
                 sourceOffset:body->src_offset
            sourceBytesPerRow:body->bytes_per_row
          sourceBytesPerImage:body->bytes_per_image
                   sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                    toTexture:(id<MTLTexture>)body->dst
             destinationSlice:body->slice
             destinationLevel:body->level
            destinationOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)];
      break;
    }
    case WMTBlitCommandCopyFromBufferToTextureWithBlitOption: {
      struct wmtcmd_blit_copy_from_buffer_to_texture_withblitoption *body =
          (struct wmtcmd_blit_copy_from_buffer_to_texture_withblitoption *)next;
      [encoder copyFromBuffer:(id<MTLBuffer>)body->src
                 sourceOffset:body->src_offset
            sourceBytesPerRow:body->bytes_per_row
          sourceBytesPerImage:body->bytes_per_image
                   sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                    toTexture:(id<MTLTexture>)body->dst
             destinationSlice:body->slice
             destinationLevel:body->level
            destinationOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)
                      options:(MTLBlitOption)body->options];
      break;
    }
    case WMTBlitCommandCopyFromTextureToBuffer: {
      struct wmtcmd_blit_copy_from_texture_to_buffer *body = (struct wmtcmd_blit_copy_from_texture_to_buffer *)next;
      [encoder copyFromTexture:(id<MTLTexture>)body->src
                       sourceSlice:body->slice
                       sourceLevel:body->level
                      sourceOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)
                        sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                          toBuffer:(id<MTLBuffer>)body->dst
                 destinationOffset:body->offset
            destinationBytesPerRow:body->bytes_per_row
          destinationBytesPerImage:body->bytes_per_image];
      break;
    }
    case WMTBlitCommandCopyFromTextureToBufferWithBlitOption: {
      struct wmtcmd_blit_copy_from_texture_to_buffer_withblitoption *body =
          (struct wmtcmd_blit_copy_from_texture_to_buffer_withblitoption *)next;
      [encoder copyFromTexture:(id<MTLTexture>)body->src
                       sourceSlice:body->slice
                       sourceLevel:body->level
                      sourceOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)
                        sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                          toBuffer:(id<MTLBuffer>)body->dst
                 destinationOffset:body->offset
            destinationBytesPerRow:body->bytes_per_row
          destinationBytesPerImage:body->bytes_per_image
                           options:(MTLBlitOption)body->options];
      break;
    }
    case WMTBlitCommandCopyFromTextureToTexture: {
      struct wmtcmd_blit_copy_from_texture_to_texture *body = (struct wmtcmd_blit_copy_from_texture_to_texture *)next;
      [encoder copyFromTexture:(id<MTLTexture>)body->src
                   sourceSlice:body->src_slice
                   sourceLevel:body->src_level
                  sourceOrigin:MTLOriginMake(body->src_origin.x, body->src_origin.y, body->src_origin.z)
                    sourceSize:MTLSizeMake(body->src_size.width, body->src_size.height, body->src_size.depth)
                     toTexture:(id<MTLTexture>)body->dst
              destinationSlice:body->dst_slice
              destinationLevel:body->dst_level
             destinationOrigin:MTLOriginMake(body->dst_origin.x, body->dst_origin.y, body->dst_origin.z)];
      break;
    }
    case WMTBlitCommandGenerateMipmaps: {
      struct wmtcmd_blit_generate_mipmaps *body = (struct wmtcmd_blit_generate_mipmaps *)next;
      [encoder generateMipmapsForTexture:(id<MTLTexture>)body->texture];
      break;
    }
    case WMTBlitCommandUpdateFence: {
      struct wmtcmd_blit_fence_op *body = (struct wmtcmd_blit_fence_op *)next;
      [encoder updateFence:(id<MTLFence>)body->fence];
      break;
    }
    case WMTBlitCommandWaitForFence: {
      struct wmtcmd_blit_fence_op *body = (struct wmtcmd_blit_fence_op *)next;
      [encoder waitForFence:(id<MTLFence>)body->fence];
      break;
    }
    case WMTBlitCommandFillBuffer: {
      struct wmtcmd_blit_fillbuffer *body = (struct wmtcmd_blit_fillbuffer *)next;
      [encoder fillBuffer:(id<MTLBuffer>)body->buffer range:NSMakeRange(body->offset, body->length) value:body->value];
      break;
    }
    case WMTBlitCommandResolveCounters: {
      struct wmtcmd_blit_resolvecounters *body = (struct wmtcmd_blit_resolvecounters *)next;
      [encoder resolveCounters:(id<MTLCounterSampleBuffer>)body->sample_buffer
                       inRange:NSMakeRange(body->start, body->len)
             destinationBuffer:(id<MTLBuffer>)body->dst_buffer
             destinationOffset:body->dst_offset];
      break;
    }
    case WMTBlitCommandResetCommandsInBuffer: {
      struct wmtcmd_blit_resetcommands *body = (struct wmtcmd_blit_resetcommands *)next;
      [encoder resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)body->indirect_command_buffer
                           withRange:NSMakeRange(body->location, body->length)];
      break;
    }
    case WMTBlitCommandCopyTexture: {
      struct wmtcmd_blit_copy_texture *body = (struct wmtcmd_blit_copy_texture *)next;
      [encoder copyFromTexture:(id<MTLTexture>)body->src toTexture:(id<MTLTexture>)body->dst];
      break;
    }
    }

    next = next->next.ptr;
  }
  return STATUS_SUCCESS;
}

/* One compute command, its sends gated by send (VM_EF_*). Inlined into both
 * loops; the default loop passes VM_EF_ALL, so its gates fold away. */
static inline __attribute__((always_inline)) void
encode_compute_command(id<MTLComputeCommandEncoder> encoder, const struct wmtcmd_base *next, uint32_t send,
                       MTLSize *threadgroup_size) {
  switch ((enum WMTComputeCommandType)next->type) {
  default:
    assert(!next->type && "unhandled compute command type");
    break;
  case WMTComputeCommandDispatch: {
    struct wmtcmd_compute_dispatch *body = (struct wmtcmd_compute_dispatch *)next;
    [encoder dispatchThreadgroups:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
            threadsPerThreadgroup:*threadgroup_size];
    break;
  }
  case WMTComputeCommandDispatchThreads: {
    struct wmtcmd_compute_dispatch *body = (struct wmtcmd_compute_dispatch *)next;
    [encoder dispatchThreads:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
        threadsPerThreadgroup:*threadgroup_size];
    break;
  }
  case WMTComputeCommandDispatchIndirect: {
    struct wmtcmd_compute_dispatch_indirect *body = (struct wmtcmd_compute_dispatch_indirect *)next;
    [encoder dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                               indirectBufferOffset:body->indirect_args_offset
                              threadsPerThreadgroup:*threadgroup_size];
    break;
  }
  case WMTComputeCommandSetPSO: {
    struct wmtcmd_compute_setpso *body = (struct wmtcmd_compute_setpso *)next;
    if (send)
      [encoder setComputePipelineState:(id<MTLComputePipelineState>)body->pso];
    threadgroup_size->width = body->threadgroup_size.width;
    threadgroup_size->height = body->threadgroup_size.height;
    threadgroup_size->depth = body->threadgroup_size.depth;
    break;
  }
  case WMTComputeCommandSetBuffer: {
    struct wmtcmd_compute_setbuffer *body = (struct wmtcmd_compute_setbuffer *)next;
    if (send)
      [encoder setBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
    break;
  }
  case WMTComputeCommandSetBufferOffset: {
    struct wmtcmd_compute_setbufferoffset *body = (struct wmtcmd_compute_setbufferoffset *)next;
    if (send)
      [encoder setBufferOffset:body->offset atIndex:body->index];
    break;
  }
  case WMTComputeCommandUseResource: {
    struct wmtcmd_compute_useresource *body = (struct wmtcmd_compute_useresource *)next;
    if (send)
      [encoder useResource:(id<MTLResource>)body->resource usage:(MTLResourceUsage)body->usage];
    break;
  }
  case WMTComputeCommandSetBytes: {
    struct wmtcmd_compute_setbytes *body = (struct wmtcmd_compute_setbytes *)next;
    [encoder setBytes:body->bytes.ptr length:body->length atIndex:body->index];
    break;
  }
  case WMTComputeCommandSetTexture: {
    struct wmtcmd_compute_settexture *body = (struct wmtcmd_compute_settexture *)next;
    if (send)
      [encoder setTexture:(id<MTLTexture>)body->texture atIndex:body->index];
    break;
  }
  case WMTComputeCommandUpdateFence: {
    struct wmtcmd_compute_fence_op *body = (struct wmtcmd_compute_fence_op *)next;
    [encoder updateFence:(id<MTLFence>)body->fence];
    break;
  }
  case WMTComputeCommandWaitForFence: {
    struct wmtcmd_compute_fence_op *body = (struct wmtcmd_compute_fence_op *)next;
    [encoder waitForFence:(id<MTLFence>)body->fence];
    break;
  }
  case WMTComputeCommandMemoryBarrier: {
    struct wmtcmd_compute_memory_barrier *body = (struct wmtcmd_compute_memory_barrier *)next;
    [encoder memoryBarrierWithScope:(MTLBarrierScope)body->scope];
    break;
  }    
  case WMTComputeCommandExecuteCommandsInBuffer: {
    struct wmtcmd_compute_executecommands *body = (struct wmtcmd_compute_executecommands *)next;
    [encoder executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)body->indirect_command_buffer
                           withRange:NSMakeRange(body->location, body->length)];
    break;
  }
  }
}

/* VICTORY_METAL_BRIDGE_ENCODE_FAST=1. Out of line, so the default loop keeps
 * no filter on its stack and tests nothing per command. */
static __attribute__((noinline)) void
encode_compute_filtered(id<MTLComputeCommandEncoder> encoder, const struct wmtcmd_base *next) {
  MTLSize threadgroup_size = {0, 0, 0};
  struct vm_compute_filter filter;
  vm_compute_filter_reset(&filter);
  while (next) {
    uint32_t send = vm_compute_filter_cmd(&filter, next);
    encode_compute_command(encoder, next, send, &threadgroup_size);
    next = next->next.ptr;
  }
}

static NTSTATUS
_MTLComputeCommandEncoder_encodeCommands(void *obj) {
  struct unixcall_generic_obj_cmd_noret *params = obj;
  const struct wmtcmd_base *next = params->cmd_head.ptr;
  id<MTLComputeCommandEncoder> encoder = (id<MTLComputeCommandEncoder>)params->encoder;
  if (encode_fast_enabled()) {
    encode_compute_filtered(encoder, next);
    return STATUS_SUCCESS;
  }
  MTLSize threadgroup_size = {0, 0, 0};
  while (next) {
    encode_compute_command(encoder, next, VM_EF_ALL, &threadgroup_size);
    next = next->next.ptr;
  }
  return STATUS_SUCCESS;
}

/* One render command, its sends gated by send (VM_EF_*). Inlined into both
 * loops; the default loop passes VM_EF_ALL, so its gates fold away. */
static inline __attribute__((always_inline)) void
encode_render_command(id<MTLRenderCommandEncoder> encoder, const struct wmtcmd_base *next, uint32_t send) {
  switch ((enum WMTRenderCommandType)next->type) {
  default:
    assert(!next->type && "unhandled render command type");
    break;
  case WMTRenderCommandNop:
    break;
  case WMTRenderCommandUseResource: {
    struct wmtcmd_render_useresource *body = (struct wmtcmd_render_useresource *)next;
    [encoder useResource:(id<MTLResource>)body->resource
                   usage:(MTLResourceUsage)body->usage
                  stages:(MTLRenderStages)body->stages];
    break;
  }
  case WMTRenderCommandSetVertexBuffer: {
    struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
    [encoder setVertexBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetVertexBufferOffset: {
    struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
    [encoder setVertexBufferOffset:body->offset atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetFragmentBuffer: {
    struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
    [encoder setFragmentBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetFragmentBufferOffset: {
    struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
    [encoder setFragmentBufferOffset:body->offset atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetMeshBuffer: {
    struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
    [encoder setMeshBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetMeshBufferOffset: {
    struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
    [encoder setMeshBufferOffset:body->offset atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetObjectBuffer: {
    struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
    [encoder setObjectBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetObjectBufferOffset: {
    struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
    [encoder setObjectBufferOffset:body->offset atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetFragmentBytes: {
    struct wmtcmd_render_setbytes *body = (struct wmtcmd_render_setbytes *)next;
    [encoder setFragmentBytes:body->bytes.ptr length:body->length atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetFragmentTexture: {
    struct wmtcmd_render_settexture *body = (struct wmtcmd_render_settexture *)next;
    [encoder setFragmentTexture:(id<MTLTexture>)body->texture atIndex:body->index];
    break;
  }
  case WMTRenderCommandSetRasterizerState: {
    struct wmtcmd_render_setrasterizerstate *body = (struct wmtcmd_render_setrasterizerstate *)next;
    if (send & VM_EF_FILL)
      [encoder setTriangleFillMode:(MTLTriangleFillMode)body->fill_mode];
    if (send & VM_EF_CULL)
      [encoder setCullMode:(MTLCullMode)body->cull_mode];
    if (send & VM_EF_CLIP)
      [encoder setDepthClipMode:(MTLDepthClipMode)body->depth_clip_mode];
    if (send & VM_EF_BIAS)
      [encoder setDepthBias:body->depth_bias slopeScale:body->scole_scale clamp:body->depth_bias_clamp];
    if (send & VM_EF_WINDING)
      [encoder setFrontFacingWinding:(MTLWinding)body->winding];
    break;
  }
  case WMTRenderCommandSetViewports: {
    struct wmtcmd_render_setviewports *body = (struct wmtcmd_render_setviewports *)next;
    [encoder setViewports:(const MTLViewport *)body->viewports.ptr count:body->viewport_count];
    break;
  }
  case WMTRenderCommandSetScissorRects: {
    struct wmtcmd_render_setscissorrects *body = (struct wmtcmd_render_setscissorrects *)next;
    [encoder setScissorRects:(const MTLScissorRect *)body->scissor_rects.ptr count:body->rect_count];
    break;
  }
  case WMTRenderCommandSetPSO: {
    struct wmtcmd_render_setpso *body = (struct wmtcmd_render_setpso *)next;
    [encoder setRenderPipelineState:(id<MTLRenderPipelineState>)body->pso];
    break;
  }
  case WMTRenderCommandSetDSSO: {
    struct wmtcmd_render_setdsso *body = (struct wmtcmd_render_setdsso *)next;
    if (send & VM_EF_STATE)
      [encoder setDepthStencilState:(id<MTLDepthStencilState>)body->dsso];
    if (send & VM_EF_STENCIL)
      [encoder setStencilReferenceValue:body->stencil_ref];
    break;
  }
  case WMTRenderCommandSetDepthStencilState: {
    struct wmtcmd_render_setdepthstencilstate *body = (struct wmtcmd_render_setdepthstencilstate *)next;
    [encoder setDepthStencilState:(id<MTLDepthStencilState>)body->depth_stencil_state];
    break;
  }
  case WMTRenderCommandSetBlendFactorAndStencilRef: {
    struct wmtcmd_render_setblendcolor *body = (struct wmtcmd_render_setblendcolor *)next;
    if (send & VM_EF_STATE)
      [encoder setBlendColorRed:body->red green:body->green blue:body->blue alpha:body->alpha];
    if (send & VM_EF_STENCIL)
      [encoder setStencilReferenceValue:body->stencil_ref];
    break;
  }
  case WMTRenderCommandSetBlendFactor: {
    struct wmtcmd_render_setblendcolor *body = (struct wmtcmd_render_setblendcolor *)next;
    [encoder setBlendColorRed:body->red green:body->green blue:body->blue alpha:body->alpha];
    break;
  }
  case WMTRenderCommandSetStencilRef: {
    struct wmtcmd_render_setstencilref *body = (struct wmtcmd_render_setstencilref *)next;
    [encoder setStencilReferenceValue:body->stencil_ref];
    break;
  }
  case WMTRenderCommandSetVisibilityMode: {
    struct wmtcmd_render_setvisibilitymode *body = (struct wmtcmd_render_setvisibilitymode *)next;
    [encoder setVisibilityResultMode:(MTLVisibilityResultMode)body->mode offset:body->offset];
    break;
  }
  case WMTRenderCommandDraw: {
    struct wmtcmd_render_draw *body = (struct wmtcmd_render_draw *)next;
    [encoder drawPrimitives:(MTLPrimitiveType)body->primitive_type
                vertexStart:body->vertex_start
                vertexCount:body->vertex_count
              instanceCount:body->instance_count
               baseInstance:body->base_instance];
    break;
  }
  case WMTRenderCommandDrawIndexed: {
    struct wmtcmd_render_draw_indexed *body = (struct wmtcmd_render_draw_indexed *)next;
    [encoder drawIndexedPrimitives:(MTLPrimitiveType)body->primitive_type
                        indexCount:body->index_count
                         indexType:(MTLIndexType)body->index_type
                       indexBuffer:(id<MTLBuffer>)body->index_buffer
                 indexBufferOffset:body->index_buffer_offset
                     instanceCount:body->instance_count
                        baseVertex:body->base_vertex
                      baseInstance:body->base_instance];
    break;
  }
  case WMTRenderCommandDrawIndirect: {
    struct wmtcmd_render_draw_indirect *body = (struct wmtcmd_render_draw_indirect *)next;
    [encoder drawPrimitives:(MTLPrimitiveType)body->primitive_type
              indirectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
        indirectBufferOffset:body->indirect_args_offset];
    break;
  }
  case WMTRenderCommandDrawIndexedIndirect: {
    struct wmtcmd_render_draw_indexed_indirect *body = (struct wmtcmd_render_draw_indexed_indirect *)next;
    [encoder drawIndexedPrimitives:(MTLPrimitiveType)body->primitive_type
                         indexType:(MTLIndexType)body->index_type
                       indexBuffer:(id<MTLBuffer>)body->index_buffer
                 indexBufferOffset:body->index_buffer_offset
                    indirectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
              indirectBufferOffset:body->indirect_args_offset];
    break;
  }
  case WMTRenderCommandDrawMeshThreadgroups: {
    struct wmtcmd_render_draw_meshthreadgroups *body = (struct wmtcmd_render_draw_meshthreadgroups *)next;
    [encoder drawMeshThreadgroups:MTLSizeMake(
                                      body->threadgroup_per_grid.width, body->threadgroup_per_grid.height,
                                      body->threadgroup_per_grid.depth
                                  )
        threadsPerObjectThreadgroup:MTLSizeMake(
                                        body->object_threadgroup_size.width, body->object_threadgroup_size.height,
                                        body->object_threadgroup_size.depth
                                    )
          threadsPerMeshThreadgroup:MTLSizeMake(
                                        body->mesh_threadgroup_size.width, body->mesh_threadgroup_size.height,
                                        body->mesh_threadgroup_size.depth
                                    )];
    break;
  }
  case WMTRenderCommandDrawMeshThreadgroupsIndirect: {
    struct wmtcmd_render_draw_meshthreadgroups_indirect *body =
        (struct wmtcmd_render_draw_meshthreadgroups_indirect *)next;
    [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                               indirectBufferOffset:body->indirect_args_offset
                        threadsPerObjectThreadgroup:MTLSizeMake(
                                                        body->object_threadgroup_size.width,
                                                        body->object_threadgroup_size.height,
                                                        body->object_threadgroup_size.depth
                                                    )
                          threadsPerMeshThreadgroup:MTLSizeMake(
                                                        body->mesh_threadgroup_size.width,
                                                        body->mesh_threadgroup_size.height,
                                                        body->mesh_threadgroup_size.depth
                                                    )];
    break;
  }
  case WMTRenderCommandMemoryBarrier: {
    struct wmtcmd_render_memory_barrier *body = (struct wmtcmd_render_memory_barrier *)next;
    [encoder memoryBarrierWithScope:(MTLBarrierScope)body->scope
                        afterStages:(MTLRenderStages)body->stages_after
                       beforeStages:(MTLRenderStages)body->stages_before];
    break;
  }
  case WMTRenderCommandDXMTGeometryDraw: {
    struct wmtcmd_render_dxmt_geometry_draw *body = (struct wmtcmd_render_dxmt_geometry_draw *)next;
    if (send & VM_EF_SET0)
      [encoder setObjectBufferOffset:body->draw_arguments_offset atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
    [encoder drawMeshThreadgroups:MTLSizeMake(body->warp_count, body->instance_count, 1)
        threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
          threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
    break;
  }
  case WMTRenderCommandDXMTGeometryDrawIndexed: {
    struct wmtcmd_render_dxmt_geometry_draw_indexed *body = (struct wmtcmd_render_dxmt_geometry_draw_indexed *)next;
    if (send & VM_EF_SET0)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->index_buffer
                        offset:body->index_buffer_offset
                       atIndex:SM50_BINDING_INDEX_INDEX_BUFFER];
    if (send & VM_EF_SET1)
      [encoder setObjectBufferOffset:body->draw_arguments_offset atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
    [encoder drawMeshThreadgroups:MTLSizeMake(body->warp_count, body->instance_count, 1)
        threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
          threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
    break;
  }
  case WMTRenderCommandDXMTGeometryDrawIndirect: {
    struct wmtcmd_render_dxmt_geometry_draw_indirect *body = (struct wmtcmd_render_dxmt_geometry_draw_indirect *)next;
    if (send & VM_EF_SET0)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                        offset:body->indirect_args_offset
                       atIndex:SM50_BINDING_INDEX_INDIRECT_ARGUMENTS];
    [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->dispatch_args_buffer
                               indirectBufferOffset:body->dispatch_args_offset
                        threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
                          threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
    if (send & VM_EF_SET1)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->imm_draw_arguments
                        offset:0
                       atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
    break;
  }
  case WMTRenderCommandDXMTGeometryDrawIndexedIndirect: {
    struct wmtcmd_render_dxmt_geometry_draw_indexed_indirect *body =
        (struct wmtcmd_render_dxmt_geometry_draw_indexed_indirect *)next;
    if (send & VM_EF_SET0)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->index_buffer
                        offset:body->index_buffer_offset
                       atIndex:SM50_BINDING_INDEX_INDEX_BUFFER];
    if (send & VM_EF_SET1)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                        offset:body->indirect_args_offset
                       atIndex:SM50_BINDING_INDEX_INDIRECT_ARGUMENTS];
    [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->dispatch_args_buffer
                               indirectBufferOffset:body->dispatch_args_offset
                        threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
                          threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
    if (send & VM_EF_SET2)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->imm_draw_arguments
                        offset:0
                       atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
    break;
  }
  case WMTRenderCommandDXMTTessellationMeshDraw: {
    struct wmtcmd_render_dxmt_tessellation_mesh_draw *body = (struct wmtcmd_render_dxmt_tessellation_mesh_draw *)next;
    if (send & VM_EF_SET0)
      [encoder setObjectBufferOffset:body->draw_arguments_offset atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
    [encoder drawMeshThreadgroups:MTLSizeMake(body->patch_per_mesh_instance, body->instance_count, 1)
        threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
          threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
    break;
  }
  case WMTRenderCommandDXMTTessellationMeshDrawIndexed: {
    struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed *body =
        (struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed *)next;
    if (send & VM_EF_SET0)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->index_buffer
                        offset:body->index_buffer_offset
                       atIndex:SM50_BINDING_INDEX_INDEX_BUFFER];
    if (send & VM_EF_SET1)
      [encoder setObjectBufferOffset:body->draw_arguments_offset atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
    [encoder drawMeshThreadgroups:MTLSizeMake(body->patch_per_mesh_instance, body->instance_count, 1)
        threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
          threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
    break;
  }

  case WMTRenderCommandDXMTTessellationMeshDrawIndirect: {
    struct wmtcmd_render_dxmt_tessellation_mesh_draw_indirect *body = (struct wmtcmd_render_dxmt_tessellation_mesh_draw_indirect *)next;
    if (send & VM_EF_SET0)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                        offset:body->indirect_args_offset
                       atIndex:SM50_BINDING_INDEX_INDIRECT_ARGUMENTS];
    [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->dispatch_args_buffer
                               indirectBufferOffset:body->dispatch_args_offset
                        threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
                          threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
    if (send & VM_EF_SET1)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->imm_draw_arguments
                        offset:0
                       atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
    break;
  }
  case WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect: {
    struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed_indirect *body =
        (struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed_indirect *)next;
    if (send & VM_EF_SET0)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->index_buffer
                        offset:body->index_buffer_offset
                       atIndex:SM50_BINDING_INDEX_INDEX_BUFFER];
    if (send & VM_EF_SET1)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                        offset:body->indirect_args_offset
                       atIndex:SM50_BINDING_INDEX_INDIRECT_ARGUMENTS];
    [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->dispatch_args_buffer
                               indirectBufferOffset:body->dispatch_args_offset
                        threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
                          threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
    if (send & VM_EF_SET2)
      [encoder setObjectBuffer:(id<MTLBuffer>)body->imm_draw_arguments
                        offset:0
                       atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
    break;
  }
  case WMTRenderCommandUpdateFence: {
    struct wmtcmd_render_fence_op *body = (struct wmtcmd_render_fence_op *)next;
    [encoder updateFence:(id<MTLFence>)body->fence afterStages:(MTLRenderStages)body->stages];
    break;
  }
  case WMTRenderCommandWaitForFence: {
    struct wmtcmd_render_fence_op *body = (struct wmtcmd_render_fence_op *)next;
    [encoder waitForFence:(id<MTLFence>)body->fence beforeStages:(MTLRenderStages)body->stages];
    break;
  }
  case WMTRenderCommandSetViewport: {
    struct wmtcmd_render_setviewport *body = (struct wmtcmd_render_setviewport *)next;
    union {
      struct WMTViewport src;
      MTLViewport dst;
    } u = {.src = body->viewport};
    [encoder setViewport:u.dst];
    break;
  }
  case WMTRenderCommandSetScissorRect: {
    struct wmtcmd_render_setscissorrect *body = (struct wmtcmd_render_setscissorrect *)next;
    union {
      struct WMTScissorRect src;
      MTLScissorRect dst;
    } u = {.src = body->scissor_rect};
    [encoder setScissorRect:u.dst];
    break;
  }
  case WMTRenderCommandDispatchThreadsPerTile: {
    struct wmtcmd_render_dispatch_threads_per_tile *body = (struct wmtcmd_render_dispatch_threads_per_tile *)next;
    [encoder dispatchThreadsPerTile:MTLSizeMake(body->width, body->height, 1)];
    break;
  }
  case WMTRenderCommandExecuteCommandsInBuffer: {
    struct wmtcmd_render_executecommands *body = (struct wmtcmd_render_executecommands *)next;
    [encoder executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)body->indirect_command_buffer
                           withRange:NSMakeRange(body->location, body->length)];
    break;
  }
  }
}

/* VICTORY_METAL_BRIDGE_ENCODE_FAST=1. Out of line, so the default loop keeps
 * no filter on its stack and tests nothing per command. */
static __attribute__((noinline)) void
encode_render_filtered(id<MTLRenderCommandEncoder> encoder, const struct wmtcmd_base *next) {
  struct vm_render_filter filter;
  vm_render_filter_reset(&filter);
  while (next) {
    uint32_t send = vm_render_filter_cmd(&filter, next);
    if (send)
      encode_render_command(encoder, next, send);
    next = next->next.ptr;
  }
}

static NTSTATUS
_MTLRenderCommandEncoder_encodeCommands(void *obj) {
  struct unixcall_generic_obj_cmd_noret *params = obj;
  const struct wmtcmd_base *next = params->cmd_head.ptr;
  id<MTLRenderCommandEncoder> encoder = (id<MTLRenderCommandEncoder>)params->encoder;
  if (encode_fast_enabled()) {
    encode_render_filtered(encoder, next);
    return STATUS_SUCCESS;
  }
  while (next) {
    encode_render_command(encoder, next, VM_EF_ALL);
    next = next->next.ptr;
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_pixelFormat(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle pixelFormat];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_width(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle width];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_height(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle height];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_depth(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle depth];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_arrayLength(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle arrayLength];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_mipmapLevelCount(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle mipmapLevelCount];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_replaceRegion(void *obj) {
  struct unixcall_mtltexture_replaceregion *params = obj;
  [(id<MTLTexture>)params->texture replaceRegion:MTLRegionMake3D(
                                                     params->origin.x, params->origin.y, params->origin.z,
                                                     params->size.width, params->size.height, params->size.depth
                                                 )
                                     mipmapLevel:params->level
                                           slice:params->slice
                                       withBytes:params->data.ptr
                                     bytesPerRow:params->bytes_per_row
                                   bytesPerImage:params->bytes_per_image];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLBuffer_didModifyRange(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  [(id<MTLBuffer>)params->handle didModifyRange:NSMakeRange(params->arg, params->ret)];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_presentDrawable(void *obj) {
  struct unixcall_generic_obj_obj_noret *params = obj;
  vm_gpu_clock_present((id<MTLCommandBuffer>)params->handle, (id<MTLDrawable>)params->arg);
  [(id<MTLCommandBuffer>)params->handle presentDrawable:(id<MTLDrawable>)params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_presentDrawableAfterMinimumDuration(void *obj) {
  struct unixcall_generic_obj_obj_double_noret *params = obj;
  vm_gpu_clock_present((id<MTLCommandBuffer>)params->handle, (id<MTLDrawable>)params->arg0);
  [(id<MTLCommandBuffer>)params->handle presentDrawable:(id<MTLDrawable>)params->arg0
                                   afterMinimumDuration:params->arg1];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsFamily(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle supportsFamily:(MTLGPUFamily)params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsBCTextureCompression(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle supportsBCTextureCompression];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsTextureSampleCount(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle supportsTextureSampleCount:params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_hasUnifiedMemory(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle hasUnifiedMemory];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCaptureManager_sharedCaptureManager(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  params->ret = (obj_handle_t)[MTLCaptureManager sharedCaptureManager];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCaptureManager_startCapture(void *obj) {
  struct unixcall_mtlcapturemanager_startcapture *params = obj;
  MTLCaptureDescriptor *desc = [[MTLCaptureDescriptor alloc] init];
  const struct WMTCaptureInfo *info = params->info.ptr;
  desc.destination = (MTLCaptureDestination)info->destination;
  desc.captureObject = (id)info->capture_object;
  NSString *path_str = [[NSString alloc] initWithCString:info->output_url.ptr encoding:NSUTF8StringEncoding];
  NSURL *url = [[NSURL alloc] initFileURLWithPath:path_str];
  desc.outputURL = url;
  [(MTLCaptureManager *)params->capture_manager startCaptureWithDescriptor:desc error:nil];
  [url release];
  [path_str release];
  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCaptureManager_stopCapture(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  [(MTLCaptureManager *)params->handle stopCapture];
  return STATUS_SUCCESS;
}

#include <signal.h>

void
temp_handler(int signum) {
  fprintf(stderr, "received signal %d in temp_handler(), and it may cause problem!\n", signum);
}

static const int SIGNALS[] = {
    SIGHUP,
    SIGINT,
    SIGTERM,
    SIGUSR2,
    SIGILL,
    SIGTRAP,
    SIGABRT,
    SIGFPE,
    SIGBUS,
    SIGSEGV,
    SIGQUIT
#ifdef SIGSYS
    ,
    SIGSYS
#endif
#ifdef SIGXCPU
    ,
    SIGXCPU
#endif
#ifdef SIGXFSZ
    ,
    SIGXFSZ
#endif
#ifdef SIGEMT
    ,
    SIGEMT
#endif
    ,
    SIGUSR1
#ifdef SIGINFO
    ,
    SIGINFO
#endif
};

static NTSTATUS
_MTLDevice_newTemporalScaler(void *obj) {
  struct unixcall_mtldevice_newfxtemporalscaler *params = obj;
  MTLFXTemporalScalerDescriptor *desc = [[MTLFXTemporalScalerDescriptor alloc] init];
  const struct WMTFXTemporalScalerInfo *info = params->info.ptr;
  desc.colorTextureFormat = to_metal_pixel_format(info->color_format);
  desc.outputTextureFormat = to_metal_pixel_format(info->output_format);
  desc.depthTextureFormat = to_metal_pixel_format(info->depth_format);
  desc.motionTextureFormat = to_metal_pixel_format(info->motion_format);
  desc.inputWidth = info->input_width;
  desc.inputHeight = info->input_height;
  desc.outputWidth = info->output_width;
  desc.outputHeight = info->output_height;
  desc.inputContentMaxScale = info->input_content_max_scale;
  desc.inputContentMinScale = info->input_content_min_scale;
  desc.inputContentPropertiesEnabled = info->input_content_properties_enabled;
  #if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15, *)) {
    desc.requiresSynchronousInitialization = info->requires_synchronous_initialization;
  }
  #endif
  desc.autoExposureEnabled = info->auto_exposure;

  struct sigaction old_action[sizeof(SIGNALS) / sizeof(int)], new_action;
  if (@available(macOS 16, *)) {} else {
    new_action.sa_handler = temp_handler;
    sigemptyset(&new_action.sa_mask);
    new_action.sa_flags = 0;
    for (unsigned int i = 0; i < sizeof(SIGNALS) / sizeof(int); i++)
      sigaction(SIGNALS[i], &new_action, &old_action[i]);
  }

  params->ret = (obj_handle_t)[desc newTemporalScalerWithDevice:(id<MTLDevice>)params->device];

  if (@available(macOS 16, *)) {} else {
    for (unsigned int i = 0; i < sizeof(SIGNALS) / sizeof(int); i++)
      sigaction(SIGNALS[i], &old_action[i], NULL);
  }

  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newSpatialScaler(void *obj) {
  struct unixcall_mtldevice_newfxspatialscaler *params = obj;
  MTLFXSpatialScalerDescriptor *desc = [[MTLFXSpatialScalerDescriptor alloc] init];
  const struct WMTFXSpatialScalerInfo *info = params->info.ptr;
  desc.colorTextureFormat = to_metal_pixel_format(info->color_format);
  desc.outputTextureFormat = to_metal_pixel_format(info->output_format);
  desc.inputWidth = info->input_width;
  desc.inputHeight = info->input_height;
  desc.outputWidth = info->output_width;
  desc.outputHeight = info->output_height;
  params->ret = (obj_handle_t)[desc newSpatialScalerWithDevice:(id<MTLDevice>)params->device];
  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_encodeTemporalScale(void *obj) {
  struct unixcall_mtlcommandbuffer_temporal_scale *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->cmdbuf;
  id<MTLFXTemporalScaler> scaler = (id<MTLFXTemporalScaler>)params->scaler;
  scaler.colorTexture = (id<MTLTexture>)params->color;
  scaler.outputTexture = (id<MTLTexture>)params->output;
  scaler.depthTexture = (id<MTLTexture>)params->depth;
  scaler.motionTexture = (id<MTLTexture>)params->motion;
  scaler.exposureTexture = (id<MTLTexture>)params->exposure;
  scaler.fence = (id<MTLFence>)params->fence;
  const struct WMTFXTemporalScalerProps *props = params->props.ptr;
  scaler.inputContentWidth = props->input_content_width;
  scaler.inputContentHeight = props->input_content_height;
  scaler.reset = props->reset;
  scaler.depthReversed = props->depth_reversed;
  scaler.motionVectorScaleX = props->motion_vector_scale_x;
  scaler.motionVectorScaleY = props->motion_vector_scale_y;
  scaler.jitterOffsetX = props->jitter_offset_x;
  scaler.jitterOffsetY = props->jitter_offset_y;
  scaler.preExposure = props->pre_exposure;
  [scaler encodeToCommandBuffer:cmdbuf];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_encodeSpatialScale(void *obj) {
  struct unixcall_mtlcommandbuffer_spatial_scale *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->cmdbuf;
  id<MTLFXSpatialScaler> scaler = (id<MTLFXSpatialScaler>)params->scaler;
  scaler.colorTexture = (id<MTLTexture>)params->color;
  scaler.outputTexture = (id<MTLTexture>)params->output;
  scaler.fence = (id<MTLFence>)params->fence;
  [scaler encodeToCommandBuffer:cmdbuf];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSString_string(void *obj) {
  struct unixcall_nsstring_string *params = obj;
  NSString *str = [NSString stringWithCString:params->buffer_ptr.ptr encoding:(NSStringEncoding)params->encoding];
  params->ret = (obj_handle_t)str;
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSString_alloc_init(void *obj) {
  struct unixcall_nsstring_string *params = obj;
  @autoreleasepool {
    params->ret = (obj_handle_t)[[NSString alloc] initWithCString:params->buffer_ptr.ptr encoding:(NSStringEncoding)params->encoding];
  }
  return STATUS_SUCCESS;
}

static bool
developer_hud_uses_metric_service(void) {
  NSOperatingSystemVersion version = [NSProcessInfo processInfo].operatingSystemVersion;
  return version.majorVersion >= 27;
}

static NTSTATUS
_DeveloperHUDProperties_instance(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  Class cls = objc_lookUpClass(
      developer_hud_uses_metric_service()
          ? "MTLHUDService"
          : "_CADeveloperHUDProperties"
  );
  params->ret =
      (obj_handle_t)((id(*)(id, SEL))objc_msgSend)((id)cls, @selector(instance));
  return STATUS_SUCCESS;
}

static NTSTATUS
_DeveloperHUDProperties_addLabel(void *obj) {
  struct unixcall_generic_obj_obj_obj_uint64_ret *params = obj;
  if (developer_hud_uses_metric_service()) {
    params->ret =
        ((bool (*)(id, SEL, id, id, id, id, uint32_t, uint32_t, uint32_t, uint64_t))objc_msgSend)(
            (id)params->handle,
            @selector(insertMetric:after:name:unit:nameColor:valueColor:visualType:options:),
            (id)params->arg0,
            (id)params->arg1,
            @"",
            @"",
            UINT32_MAX,
            UINT32_MAX,
            1u,
            0u
        );
  } else {
    params->ret =
        ((bool (*)(id, SEL, id, id))objc_msgSend)(
            (id)params->handle,
            @selector(addLabel:after:),
            (id)params->arg0,
            (id)params->arg1
        );
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_DeveloperHUDProperties_updateLabel(void *obj) {
  struct unixcall_generic_obj_obj_obj_noret *params = obj;
  ((void (*)(id, SEL, id, id)
  )objc_msgSend)((id)params->handle, @selector(updateLabel:value:), (id)params->arg0, (id)params->arg1);
  return STATUS_SUCCESS;
}

static NTSTATUS
_DeveloperHUDProperties_remove(void *obj) {
  struct unixcall_generic_obj_obj_noret *params = obj;
  ((void (*)(id, SEL, id))objc_msgSend)((id)params->handle, @selector(remove:), (id)params->arg);
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalDrawable_texture(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<CAMetalDrawable>)params->handle texture];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalLayer_nextDrawable(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(CAMetalLayer *)params->handle nextDrawable];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsFXSpatialScaler(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [MTLFXSpatialScalerDescriptor supportsDevice:(id<MTLDevice>)params->handle];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsFXTemporalScaler(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [MTLFXTemporalScalerDescriptor supportsDevice:(id<MTLDevice>)params->handle];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalLayer_setProps(void *obj) {
  struct unixcall_generic_obj_constptr_noret *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->handle;
  const struct WMTLayerProps *props = params->arg.ptr;
  execute_on_main(^{
    layer.device = (id<MTLDevice>)props->device;
    layer.opaque = props->opaque;
    layer.framebufferOnly = props->framebuffer_only;
    layer.contentsScale = props->contents_scale;
    layer.displaySyncEnabled = props->display_sync_enabled;
    layer.drawableSize = CGSizeMake(props->drawable_width, props->drawable_height);
    layer.pixelFormat = to_metal_pixel_format(props->pixel_format);
  });
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalLayer_getProps(void *obj) {
  struct unixcall_generic_obj_ptr_noret *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->handle;
  struct WMTLayerProps *props = params->arg.ptr;
  props->device = (obj_handle_t)layer.device;
  props->opaque = layer.opaque;
  props->framebuffer_only = layer.framebufferOnly;
  props->contents_scale = layer.contentsScale;
  props->display_sync_enabled = layer.displaySyncEnabled;
  props->drawable_height = layer.drawableSize.height;
  props->drawable_width = layer.drawableSize.width;
  props->pixel_format = layer.pixelFormat;
  return STATUS_SUCCESS;
}

typedef struct macdrv_opaque_metal_device *macdrv_metal_device;
typedef struct macdrv_opaque_metal_view *macdrv_metal_view;
typedef struct macdrv_opaque_metal_layer *macdrv_metal_layer;
typedef struct macdrv_opaque_view *macdrv_view;
typedef struct macdrv_opaque_window *macdrv_window;
typedef struct macdrv_opaque_window_data *macdrv_window_data;
typedef struct opaque_window_surface *window_surface;
typedef struct opaque_HWND *HWND;
struct macdrv_win_data {
  HWND hwnd; /* hwnd that this private data belongs to */
  macdrv_window cocoa_window;
  macdrv_view cocoa_view;
  macdrv_view client_cocoa_view;
};

struct macdrv_functions_t {
  void (*macdrv_init_display_devices)(BOOL);
  struct macdrv_win_data *(*get_win_data)(HWND hwnd);
  void (*release_win_data)(struct macdrv_win_data *data);
  macdrv_window (*macdrv_get_cocoa_window)(HWND hwnd, BOOL require_on_screen);
  macdrv_metal_device (*macdrv_create_metal_device)(void);
  void (*macdrv_release_metal_device)(macdrv_metal_device d);
  macdrv_metal_view (*macdrv_view_create_metal_view)(macdrv_view v, macdrv_metal_device d);
  macdrv_metal_layer (*macdrv_view_get_metal_layer)(macdrv_metal_view v);
  void (*macdrv_view_release_metal_view)(macdrv_metal_view v);
  void (*on_main_thread)(dispatch_block_t b);
};

static NTSTATUS
_CreateMetalViewFromHWND(void *obj) {
  struct unixcall_create_metal_view_from_hwnd *params = obj;

  struct macdrv_win_data *(*pfn_get_win_data)(HWND hwnd) = NULL;
  void (*pfn_release_win_data)(struct macdrv_win_data *data) = NULL;
  macdrv_metal_view (*pfn_macdrv_view_create_metal_view)(macdrv_view v, macdrv_metal_device d) = NULL;
  macdrv_metal_layer (*pfn_macdrv_view_get_metal_layer)(macdrv_metal_view v) = NULL;

  struct macdrv_functions_t *macdrv_functions;
  if ((macdrv_functions = dlsym(RTLD_DEFAULT, "macdrv_functions"))) {
    pfn_get_win_data = macdrv_functions->get_win_data;
    pfn_release_win_data = macdrv_functions->release_win_data;
    pfn_macdrv_view_create_metal_view = macdrv_functions->macdrv_view_create_metal_view;
    pfn_macdrv_view_get_metal_layer = macdrv_functions->macdrv_view_get_metal_layer;
  } else {
    pfn_get_win_data = dlsym(RTLD_DEFAULT, "get_win_data");
    pfn_release_win_data = dlsym(RTLD_DEFAULT, "release_win_data");
    pfn_macdrv_view_create_metal_view = dlsym(RTLD_DEFAULT, "macdrv_view_create_metal_view");
    pfn_macdrv_view_get_metal_layer = dlsym(RTLD_DEFAULT, "macdrv_view_get_metal_layer");
  }

  if (pfn_get_win_data && pfn_release_win_data && pfn_macdrv_view_create_metal_view &&
      pfn_macdrv_view_get_metal_layer) {
    struct macdrv_win_data *win_data = pfn_get_win_data((HWND)params->hwnd);
    macdrv_metal_view view =
        pfn_macdrv_view_create_metal_view(win_data->client_cocoa_view, (macdrv_metal_device)params->device);
    params->ret_view = (obj_handle_t)view;
    if (view) {
      params->ret_layer = (obj_handle_t)pfn_macdrv_view_get_metal_layer(view);
    }
    pfn_release_win_data(win_data);
  }

  return STATUS_SUCCESS;
}

static NTSTATUS
_ReleaseMetalView(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;

  void (*pfn_macdrv_view_release_metal_view)(macdrv_metal_view v) = NULL;

  struct macdrv_functions_t *macdrv_functions;
  if ((macdrv_functions = dlsym(RTLD_DEFAULT, "macdrv_functions"))) {
    pfn_macdrv_view_release_metal_view = macdrv_functions->macdrv_view_release_metal_view;
  } else {
    pfn_macdrv_view_release_metal_view = dlsym(RTLD_DEFAULT, "macdrv_view_release_metal_view");
  }

  if (pfn_macdrv_view_release_metal_view)
    pfn_macdrv_view_release_metal_view((macdrv_metal_view)params->handle);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50Initialize(void *args) {
  struct sm50_initialize_params *params = args;

  params->ret =
      SM50Initialize(params->bytecode, params->bytecode_size, params->shader, params->reflection, params->error);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50Destroy(void *args) {
  struct sm50_destroy_params *params = args;

  SM50Destroy(params->shader);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50Compile(void *args) {
  struct sm50_compile_params *params = args;

  params->ret = SM50Compile(params->shader, params->args, params->func_name, params->bitcode, params->error);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50GetCompiledBitcode(void *args) {
  struct sm50_get_compiled_bitcode_params *params = args;

  SM50GetCompiledBitcode(params->bitcode, params->data_out);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50DestroyBitcode(void *args) {
  struct sm50_destroy_bitcode_params *params = args;

  SM50DestroyBitcode(params->bitcode);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50GetErrorMessage(void *args) {
  struct sm50_get_error_message_params *params = args;

  params->ret_size = SM50GetErrorMessage(params->error, params->buffer, params->buffer_size);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50FreeError(void *args) {
  struct sm50_free_error_params *params = args;

  SM50FreeError(params->error);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50CompileTessellationPipelineHull(void *args) {
  struct sm50_compile_tessellation_pipeline_hull_params *params = args;

  params->ret = SM50CompileTessellationPipelineHull(
      params->vertex, params->hull, params->hull_args, params->func_name, params->bitcode, params->error
  );

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50CompileTessellationPipelineDomain(void *args) {
  struct sm50_compile_tessellation_pipeline_domain_params *params = args;

  params->ret = SM50CompileTessellationPipelineDomain(
      params->hull, params->domain, params->domain_args, params->func_name, params->bitcode, params->error
  );

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50CompileGeometryPipelineVertex(void *args) {
  struct sm50_compile_geometry_pipeline_vertex_params *params = args;

  params->ret = SM50CompileGeometryPipelineVertex(
      params->vertex, params->geometry, params->vertex_args, params->func_name, params->bitcode, params->error
  );

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50CompileGeometryPipelineGeometry(void *args) {
  struct sm50_compile_geometry_pipeline_geometry_params *params = args;

  params->ret = SM50CompileGeometryPipelineGeometry(
      params->vertex, params->geometry, params->geometry_args, params->func_name, params->bitcode, params->error
  );

  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandEncoder_setLabel(void *args) {
  struct unixcall_generic_obj_obj_noret *params = args;
  @autoreleasepool {
    [(id<MTLCommandEncoder>)params->handle setLabel:(NSString *)params->arg];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_setShouldMaximizeConcurrentCompilation(void *args) {
  struct unixcall_generic_obj_uint64_noret *params = args;
  [(id<MTLDevice>)params->handle setShouldMaximizeConcurrentCompilation:(BOOL)params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50GetArgumentsInfo(void *args) {
  struct sm50_get_arguments_info_params *params = args;
  SM50GetArgumentsInfo(params->shader, params->constant_buffers, params->arguments);
  return STATUS_SUCCESS;
}

static inline void *
UInt32ToPtr(uint32_t v) {
  return (void *)(uint64_t)v;
}

#ifndef DXMT_NATIVE

static NTSTATUS
thunk32_SM50Initialize(void *args) {
  struct sm50_initialize_params32 *params = args;

  params->ret = SM50Initialize(
      UInt32ToPtr(params->bytecode), params->bytecode_size, UInt32ToPtr(params->shader),
      UInt32ToPtr(params->reflection), UInt32ToPtr(params->error)
  );

  return STATUS_SUCCESS;
}

struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t num_output_slots;
  uint32_t num_elements;
  uint32_t strides[4];
  uint32_t elements;
};

struct SM50_SHADER_COMMON_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  enum SM50_SHADER_METAL_VERSION metal_version;
  enum SM50_SHADER_FLAG flag;
};

struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
};

struct SM50_SHADER_IA_INPUT_LAYOUT_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  enum SM50_INDEX_BUFFER_FORMAT index_buffer_format;
  uint32_t slot_mask;
  uint32_t num_elements;
  uint32_t elements;
};

struct SM50_SHADER_PSO_PIXEL_SHADER_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t sample_mask;
  bool dual_source_blending;
  bool disable_depth_output;
  uint32_t unorm_output_reg_mask;
  /** MTLPixelFormat */
  uint32_t pixel_formats[8];
};

struct SM50_SHADER_GS_PASS_THROUGH_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  union {
    struct MTL_GEOMETRY_SHADER_PASS_THROUGH Data;
    uint32_t DataEncoded;
  };
  bool RasterizationDisabled;
};

struct SM50_SHADER_PSO_GEOMETRY_SHADER_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  bool strip_topology;
};

struct SM50_SHADER_PSO_TESSELLATOR_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t max_potential_tess_factor;
};

struct SM50_SHADER_ROOT_SIGNATURE_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t bytecode;
  uint32_t bytecode_length;
};

void
sm50_compilation_argument32_convert(
    struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *first_arg, struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32
) {
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *last_arg = first_arg;

  first_arg->type = SM50_SHADER_ARGUMENT_TYPE_MAX;
  first_arg->next = NULL;

  while (args32) {
    switch (args32->type) {
    case SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT: {
      struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA32 *src = (void *)args32;
      struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA *data =
          malloc(sizeof(struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->num_output_slots = src->num_output_slots;
      data->num_elements = src->num_elements;
      data->strides[0] = src->strides[0];
      data->strides[1] = src->strides[1];
      data->strides[2] = src->strides[2];
      data->strides[3] = src->strides[3];
      data->elements = UInt32ToPtr(src->elements);
      break;
    }
    case SM50_SHADER_COMMON: {
      struct SM50_SHADER_COMMON_DATA32 *src = (void *)args32;
      struct SM50_SHADER_COMMON_DATA *data = malloc(sizeof(struct SM50_SHADER_COMMON_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->metal_version = src->metal_version;
      data->flags = src->flag;
      break;
    }
    case SM50_SHADER_PSO_PIXEL_SHADER: {
      struct SM50_SHADER_PSO_PIXEL_SHADER_DATA32 *src = (void *)args32;
      struct SM50_SHADER_PSO_PIXEL_SHADER_DATA *data = malloc(sizeof(struct SM50_SHADER_PSO_PIXEL_SHADER_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->unorm_output_reg_mask = src->unorm_output_reg_mask;
      data->disable_depth_output = src->disable_depth_output;
      data->sample_mask = src->sample_mask;
      data->dual_source_blending = src->dual_source_blending;
      memcpy(data->pixel_formats, src->pixel_formats, sizeof(data->pixel_formats));
      break;
    }
    case SM50_SHADER_IA_INPUT_LAYOUT: {
      struct SM50_SHADER_IA_INPUT_LAYOUT_DATA32 *src = (void *)args32;
      struct SM50_SHADER_IA_INPUT_LAYOUT_DATA *data = malloc(sizeof(struct SM50_SHADER_IA_INPUT_LAYOUT_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->slot_mask = src->slot_mask;
      data->index_buffer_format = src->index_buffer_format;
      data->num_elements = src->num_elements;
      data->elements = UInt32ToPtr(src->elements);
      break;
    }
    case SM50_SHADER_GS_PASS_THROUGH: {
      struct SM50_SHADER_GS_PASS_THROUGH_DATA32 *src = (void *)args32;
      struct SM50_SHADER_GS_PASS_THROUGH_DATA *data = malloc(sizeof(struct SM50_SHADER_GS_PASS_THROUGH_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->Data = src->Data;
      data->RasterizationDisabled = src->RasterizationDisabled;
      break;
    }
    case SM50_SHADER_PSO_GEOMETRY_SHADER: {
      struct SM50_SHADER_PSO_GEOMETRY_SHADER_DATA32 *src = (void *)args32;
      struct SM50_SHADER_PSO_GEOMETRY_SHADER_DATA *data = malloc(sizeof(struct SM50_SHADER_PSO_GEOMETRY_SHADER_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->strip_topology = src->strip_topology;
      break;
    }
    case SM50_SHADER_PSO_TESSELLATOR: {
      struct SM50_SHADER_PSO_TESSELLATOR_DATA32 *src = (void *)args32;
      struct SM50_SHADER_PSO_TESSELLATOR_DATA *data = malloc(sizeof(struct SM50_SHADER_PSO_TESSELLATOR_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->max_potential_tess_factor = src->max_potential_tess_factor;
      break;
    }
    case SM50_SHADER_ROOT_SIGNATURE:
    case SM50_SHADER_ROOT_SIGNATURE2: {
      struct SM50_SHADER_ROOT_SIGNATURE_DATA32 *src = (void *)args32;
      struct SM50_SHADER_ROOT_SIGNATURE_DATA *data = malloc(sizeof(struct SM50_SHADER_ROOT_SIGNATURE_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->bytecode = UInt32ToPtr(src->bytecode);
      data->bytecode_length = src->bytecode_length;
      break;
    }
    case SM50_SHADER_ARGUMENT_TYPE_MAX:
      break;
    }
    args32 = UInt32ToPtr(args32->next);
  }
}

void
sm50_compilation_argument32_free(struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *first_arg) {
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *arg = first_arg->next;

  while (arg) {
    struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *next = arg->next;
    free(arg);
    arg = next;
  }
}

static NTSTATUS
thunk32_SM50Compile(void *args) {
  struct sm50_compile_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  params->ret = SM50Compile(
      params->shader, &first_arg, UInt32ToPtr(params->func_name), UInt32ToPtr(params->bitcode),
      UInt32ToPtr(params->error)
  );

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50GetCompiledBitcode(void *args) {
  struct sm50_get_compiled_bitcode_params32 *params = args;

  SM50GetCompiledBitcode(params->bitcode, UInt32ToPtr(params->data_out));

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50GetErrorMessage(void *args) {
  struct sm50_get_error_message_params32 *params = args;

  params->ret_size = SM50GetErrorMessage(params->error, UInt32ToPtr(params->buffer), params->buffer_size);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50CompileTessellationPipelineHull(void *args) {
  struct sm50_compile_tessellation_pipeline_hull_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->hull_args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  params->ret = SM50CompileTessellationPipelineHull(
      params->vertex, params->hull, &first_arg, UInt32ToPtr(params->func_name), UInt32ToPtr(params->bitcode),
      UInt32ToPtr(params->error)
  );

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50CompileTessellationPipelineDomain(void *args) {
  struct sm50_compile_tessellation_pipeline_domain_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->domain_args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  params->ret = SM50CompileTessellationPipelineDomain(
      params->hull, params->domain, &first_arg, UInt32ToPtr(params->func_name), UInt32ToPtr(params->bitcode),
      UInt32ToPtr(params->error)
  );

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50CompileGeometryPipelineVertex(void *args) {
  struct sm50_compile_geometry_pipeline_vertex_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->vertex_args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  params->ret = SM50CompileGeometryPipelineVertex(
      params->vertex, params->geometry, &first_arg, UInt32ToPtr(params->func_name), UInt32ToPtr(params->bitcode),
      UInt32ToPtr(params->error)
  );

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50CompileGeometryPipelineGeometry(void *args) {
  struct sm50_compile_geometry_pipeline_geometry_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->geometry_args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  params->ret = SM50CompileGeometryPipelineGeometry(
      params->vertex, params->geometry, &first_arg, UInt32ToPtr(params->func_name), UInt32ToPtr(params->bitcode),
      UInt32ToPtr(params->error)
  );

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50GetArgumentsInfo(void *args) {
  struct sm50_get_arguments_info_params32 *params = args;

  SM50GetArgumentsInfo(params->shader, UInt32ToPtr(params->constant_buffers), UInt32ToPtr(params->arguments));

  return STATUS_SUCCESS;
}
#endif /* DXMT_NATIVE */

static NTSTATUS
_MTLCommandBuffer_error(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLCommandBuffer>)params->handle error];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_logs(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLCommandBuffer>)params->handle logs];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLLogContainer_enumerate(void *obj) {
  struct unixcall_enumerate *params = obj;
  uint64_t count = 0;
  uint64_t read = 0;
  id *buffer = params->buffer.ptr;
  for (id _ in (id<MTLLogContainer>)params->enumerable) {
    if (count >= params->start) {
      if (count < params->start + params->buffer_size) {
        buffer[count - params->start] = _;
        read++;
      } else {
        break;
      }
    }
    count++;
  }
  params->ret_read = read;
  return STATUS_SUCCESS;
}

CFStringRef
GetColorSpaceName(enum WMTColorSpace colorspace) {
  switch (colorspace) {
  case WMTColorSpaceSRGB:
    return kCGColorSpaceSRGB;
  case WMTColorSpaceSRGBLinear:
  case WMTColorSpaceHDR_scRGB:
    return kCGColorSpaceExtendedLinearSRGB;
  case WMTColorSpaceBT2020:
    return kCGColorSpaceITUR_2020_sRGBGamma;
  case WMTColorSpaceHDR_PQ:
    return kCGColorSpaceITUR_2100_PQ;
  default:
    return nil;
  }
}

static NTSTATUS
_CGColorSpace_checkColorSpaceSupported(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = false;
  CFStringRef name = GetColorSpaceName((enum WMTColorSpace)params->handle);
  if (!name)
    return STATUS_SUCCESS;
  CGColorSpaceRef ref = CGColorSpaceCreateWithName(name);
  if (!ref)
    return STATUS_SUCCESS;
  CGColorSpaceRelease(ref);
  params->ret = true;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalLayer_setColorSpace(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->handle;
  enum WMTColorSpace colorspace = params->arg;
  CFStringRef name = GetColorSpaceName(colorspace);
  params->ret = false;
  if (!name)
    return STATUS_SUCCESS;
  CGColorSpaceRef ref = CGColorSpaceCreateWithName(name);
  if (!ref)
    return STATUS_SUCCESS;
  execute_on_main(^{
    layer.colorspace = ref;
    layer.wantsExtendedDynamicRangeContent = WMT_COLORSPACE_IS_HDR(colorspace);
    CGColorSpaceRelease(ref);
  });
  params->ret = true;
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTGetPrimaryDisplayId(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  params->ret = CGMainDisplayID();
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTGetSecondaryDisplayId(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  params->ret = kCGNullDirectDisplay;

  uint32_t count = 0;
  CGGetOnlineDisplayList(0, NULL, &count);

  if (count == 0)
    return STATUS_SUCCESS;

  CGDirectDisplayID main_display = CGMainDisplayID();
  CGDirectDisplayID displays[count];
  CGGetOnlineDisplayList(count, displays, &count);

  for (uint32_t i = 0; i < count; i++) {
    CGDirectDisplayID id = displays[i];
    if (id == main_display)
      continue;
    if (CGDisplayMirrorsDisplay(id) != kCGNullDirectDisplay)
      continue;
    params->ret = id;
    break;
  }

  return STATUS_SUCCESS;
}

typedef struct icc_XYZ_t {
  uint32_t sig;      // 0x205a5958
  uint32_t reserved; // 0
  int32_t x;
  int32_t y;
  int32_t z;
} icc_XYZ_t;

bool
GetChromaticity_xy(ColorSyncProfileRef profile, CFStringRef tag, float *out_x, float *out_y) {
  CFDataRef tag_data = ColorSyncProfileCopyTag(profile, tag);
  if (!tag_data)
    return false;
  if (CFDataGetLength(tag_data) != sizeof(icc_XYZ_t)) {
    CFRelease(tag_data);
    return false;
  }
  icc_XYZ_t *data = (icc_XYZ_t *)CFDataGetBytePtr(tag_data);
  if (data->sig != 0x205a5958)
    return false;
  double X = (int32_t)__builtin_bswap32(data->x) / 65536.0;
  double Y = (int32_t)__builtin_bswap32(data->y) / 65536.0;
  double Z = (int32_t)__builtin_bswap32(data->z) / 65536.0;
  *out_x = X / (X + Y + Z);
  *out_y = Y / (X + Y + Z);
  CFRelease(tag_data);
  return true;
}

bool
GetDisplayColorGamut(ColorSyncProfileRef profile, struct WMTDisplayDescription *desc_out) {
  return GetChromaticity_xy(
             profile, kColorSyncSigMediaWhitePointTag, &desc_out->white_points[0], &desc_out->white_points[1]
         ) &&
         GetChromaticity_xy(
             profile, kColorSyncSigRedColorantTag, &desc_out->red_primaries[0], &desc_out->red_primaries[1]
         ) &&
         GetChromaticity_xy(
             profile, kColorSyncSigGreenColorantTag, &desc_out->green_primaries[0], &desc_out->green_primaries[1]
         ) &&
         GetChromaticity_xy(
             profile, kColorSyncSigBlueColorantTag, &desc_out->blue_primaries[0], &desc_out->blue_primaries[1]
         );
}

NSScreen *
GetNSScreenForDisplayID(CGDirectDisplayID display_id) {
  for (NSScreen *screen in [NSScreen screens]) {
    CGDirectDisplayID id = [[[screen deviceDescription] objectForKey:@"NSScreenNumber"] unsignedIntValue];
    if (id == display_id) {
      return screen;
    }
  }
  return nil;
}

static NTSTATUS
_WMTGetDisplayDescription(void *obj) {
  struct unixcall_generic_obj_ptr_noret *params = obj;
  CGDirectDisplayID display_id = params->handle;
  struct WMTDisplayDescription *desc_out = params->arg.ptr;
  ColorSyncProfileRef profile = ColorSyncProfileCreateWithDisplayID(display_id);
  ColorSyncProfileRef fallback = NULL;
  if (!profile || !GetDisplayColorGamut(profile, desc_out)) {
    fallback = ColorSyncProfileCreateWithName(kColorSyncGenericRGBProfile);
    if (fallback)
      GetDisplayColorGamut(fallback, desc_out);
  }
  @autoreleasepool {
  NSScreen *screen = GetNSScreenForDisplayID(display_id);
  if (screen) {
    desc_out->maximum_edr_color_component_value = [screen maximumExtendedDynamicRangeColorComponentValue];
    desc_out->maximum_reference_edr_color_component_value =
        [screen maximumReferenceExtendedDynamicRangeColorComponentValue];
    desc_out->maximum_potential_edr_color_component_value =
        [screen maximumPotentialExtendedDynamicRangeColorComponentValue];
  } else {
    desc_out->maximum_edr_color_component_value = 1.0;
    desc_out->maximum_reference_edr_color_component_value = 0.0;
    desc_out->maximum_potential_edr_color_component_value = 1.0;
  }
  }
  if (profile)
    CFRelease(profile);
  if (fallback)
    CFRelease(fallback);
  return STATUS_SUCCESS;
}

struct DisplaySetting {
  uint64_t version;
  enum WMTColorSpace colorspace;
  struct WMTHDRMetadata hdr_metadata;
};

struct DisplaySetting g_display_settings[2] = {{0, 0, {}}, {0, 0, {}}};

static NTSTATUS
_MetalLayer_getEDRValue(void *obj) {
  struct unixcall_generic_obj_ptr_noret *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->handle;
  struct WMTEDRValue *value = params->arg.ptr;
  value->maximum_edr_color_component_value = 1.0;
  value->maximum_potential_edr_color_component_value = 1.0;

  if (![layer.delegate isKindOfClass:NSView.class])
    return STATUS_SUCCESS;

  NSView *view = (NSView *)layer.delegate;
  if (!view.window)
    return STATUS_SUCCESS;

  if (!view.window.screen)
    return STATUS_SUCCESS;

  NSScreen *screen = view.window.screen;

  value->maximum_edr_color_component_value =
      layer.wantsExtendedDynamicRangeContent ? screen.maximumExtendedDynamicRangeColorComponentValue : 1.0;
  value->maximum_potential_edr_color_component_value = screen.maximumPotentialExtendedDynamicRangeColorComponentValue;

  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLLibrary_newFunctionWithConstants(void *obj) {
  struct unixcall_mtllibrary_newfunction_with_constants *params = obj;
  id<MTLLibrary> library = (id<MTLLibrary>)params->library;
  NSString *name = [[NSString alloc] initWithCString:(char *)params->name.ptr encoding:NSUTF8StringEncoding];
  struct WMTFunctionConstant *constants = (struct WMTFunctionConstant *)params->constants.ptr;
  NSError *err = NULL;
  MTLFunctionConstantValues *values = [[MTLFunctionConstantValues alloc] init];
  for (uint64_t i = 0; i < params->num_constants; i++)
    [values setConstantValue:constants[i].data.ptr type:(MTLDataType)constants[i].type atIndex:constants[i].index];

  params->ret = (obj_handle_t)[library newFunctionWithName:name constantValues:values error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  [name release];
  [values release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTQueryDisplaySetting(void *obj) {
  struct unixcall_query_display_setting *params = obj;
  CGDirectDisplayID display_id = params->display_id;
  struct WMTHDRMetadata *value = params->hdr_metadata.ptr;
  params->ret = false;
  struct DisplaySetting *setting = &g_display_settings[display_id == CGMainDisplayID()];
  if (setting->version) {
    *value = setting->hdr_metadata;
    params->colorspace = setting->colorspace;
    params->ret = true;
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTUpdateDisplaySetting(void *obj) {
  struct unixcall_update_display_setting *params = obj;
  CGDirectDisplayID display_id = params->display_id;
  const struct WMTHDRMetadata *value = params->hdr_metadata.ptr;
  struct DisplaySetting *setting = &g_display_settings[display_id == CGMainDisplayID()];
  if (value) {
    setting->hdr_metadata = *value;
    setting->colorspace = params->colorspace;
    setting->version++;
  } else {
    setting->version = 0;
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTQueryDisplaySettingForLayer(void *obj) {
  struct unixcall_query_display_setting_for_layer *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->layer;
  struct WMTHDRMetadata *hdr_metadata_out = params->hdr_metadata.ptr;

  @autoreleasepool {
  params->version = 0;
  if (![layer.delegate isKindOfClass:NSView.class])
    return STATUS_SUCCESS;

  NSView *view = (NSView *)layer.delegate;
  if (!view.window)
    return STATUS_SUCCESS;

  if (!view.window.screen)
    return STATUS_SUCCESS;

  NSScreen *screen = view.window.screen;
  CGDirectDisplayID id = [[[screen deviceDescription] objectForKey:@"NSScreenNumber"] unsignedIntValue];

  struct DisplaySetting *setting = &g_display_settings[id == CGMainDisplayID()];
  *hdr_metadata_out = setting->hdr_metadata;
  params->version = setting->version;
  params->colorspace = setting->colorspace;
  params->edr_value.maximum_edr_color_component_value =
      layer.wantsExtendedDynamicRangeContent ? screen.maximumExtendedDynamicRangeColorComponentValue : 1.0;
  params->edr_value.maximum_potential_edr_color_component_value =
      screen.maximumPotentialExtendedDynamicRangeColorComponentValue;
  }

  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_encodeWaitForEvent(void *obj) {
  struct unixcall_generic_obj_obj_uint64_noret *params = obj;
  [(id<MTLCommandBuffer>)params->handle encodeWaitForEvent:(id<MTLSharedEvent>)params->arg0 value:params->arg1];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLSharedEvent_signalValue(void *obj) {
  struct unixcall_generic_obj_uint64_noret *params = obj;
  [(id<MTLSharedEvent>)params->handle setSignaledValue:params->arg];
  return STATUS_SUCCESS;
}

#ifndef DXMT_NATIVE

typedef struct {
  _Atomic(CFRunLoopRef) runloop_ref;
  MTLSharedEventListener *shared_listener;
} *shared_event_listener_t;

extern NTSTATUS NtSetEvent(void *handle, void *prev_state);

static NTSTATUS
_MTLSharedEvent_setWin32EventAtValue(void *obj) {
  struct unixcall_mtlsharedevent_setevent *params = obj;
  void *nt_event_handle = (shared_event_listener_t)params->event_handle;
  shared_event_listener_t q = (shared_event_listener_t)params->shared_event_listener;
  [(id<MTLSharedEvent>)params->shared_event
      notifyListener:q->shared_listener
             atValue:params->value
               block:^(id<MTLSharedEvent> _e, uint64_t _v) {
                 // NOTE: must ensure no more notification comes after listener been destroyed.
                 while (!atomic_load_explicit(&q->runloop_ref, memory_order_acquire)) {
#if defined(__x86_64__)
                   _mm_pause();
#elif defined(__aarch64__)
          __asm__ __volatile__("yield");
#endif
                 }
                 CFRunLoopPerformBlock(q->runloop_ref, kCFRunLoopCommonModes, ^{
                   NtSetEvent(nt_event_handle, NULL);
                 });
                 CFRunLoopWakeUp(q->runloop_ref);
               }];
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_start(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  shared_event_listener_t q = (shared_event_listener_t)params->handle;
  CFRunLoopRef uninited = NULL;
  if (q && atomic_compare_exchange_strong(&q->runloop_ref, &uninited, CFRunLoopGetCurrent())) {
    /* Add a dummy source so the runloop stays running */
    CFRunLoopSourceContext source_context = {0};
    CFRunLoopSourceRef source = CFRunLoopSourceCreate(NULL, 0, &source_context);
    CFRunLoopAddSource(q->runloop_ref, source, kCFRunLoopCommonModes);
    CFRunLoopRun();
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_create(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  shared_event_listener_t q = malloc(sizeof(*q));
  if (q) {
    q->runloop_ref = NULL;
    q->shared_listener = [[MTLSharedEventListener alloc] init];
  }
  params->ret = (obj_handle_t)q;
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_destroy(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  shared_event_listener_t q = (shared_event_listener_t)params->handle;
  if (q && q->runloop_ref) {
    CFRunLoopStop(q->runloop_ref);
    q->runloop_ref = NULL;
    [q->shared_listener release];
    q->shared_listener = nil;
    free(q);
  }
  return STATUS_SUCCESS;
}

#else
static NTSTATUS
_MTLSharedEvent_setWin32EventAtValue(void *obj) {
  // nop
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_start(void *obj) {
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_create(void *obj) {
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_destroy(void *obj) {
  return STATUS_SUCCESS;
}

#endif

static NTSTATUS
_MTLDevice_newFence(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  @autoreleasepool {
    params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle newFence];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newEvent(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle newEvent];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLBuffer_updateContents(void *obj) {
  struct unixcall_mtlbuffer_updatecontents *params = obj;
  memcpy((void *)((char *)[(id<MTLBuffer>)params->buffer contents] + params->offset), params->data.ptr, params->length);
  if ([(id<MTLBuffer>)params->buffer storageMode] == MTLStorageModeManaged)
    [(id<MTLBuffer>)params->buffer didModifyRange:NSMakeRange(params->offset, params->length)];
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTGetOSVersion(void *obj) {
  struct unixcall_get_os_version *params = obj;
  NSOperatingSystemVersion version = [NSProcessInfo processInfo].operatingSystemVersion;
  params->ret_major = version.majorVersion;
  params->ret_minor = version.minorVersion;
  params->ret_patch = version.patchVersion;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newBinaryArchive(void *obj) {
  struct unixcall_mtldevice_newbinaryarchive *params = obj;
  NSString *path_str = NULL;
  NSURL *url = NULL;
  MTLBinaryArchiveDescriptor *desc = [[MTLBinaryArchiveDescriptor alloc] init];
  if (params->url.ptr != NULL) {
    path_str = [[NSString alloc] initWithCString:params->url.ptr encoding:NSUTF8StringEncoding];
    url = [[NSURL alloc] initFileURLWithPath:path_str];
    desc.url = url;
  }
  NSError *err = NULL;
  params->ret_archive = (obj_handle_t)[(id<MTLDevice>)params->device newBinaryArchiveWithDescriptor:desc error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  [desc release];
  if (url)
    [url release];
  if (path_str)
    [path_str release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLBinaryArchive_serialize(void *obj) {
  struct unixcall_mtlbinaryarchive_serialize *params = obj;
  NSString *path_str = [[NSString alloc] initWithCString:params->url.ptr encoding:NSUTF8StringEncoding];
  NSURL *url = [[NSURL alloc] initFileURLWithPath:path_str];
  NSError *err = NULL;
  [(id<MTLBinaryArchive>)params->archive serializeToURL:url error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  [url release];
  [path_str release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_DispatchData_alloc_init(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  params->ret = (obj_handle_t)dispatch_data_create((void *)params->handle, params->arg, NULL, NULL);
  return STATUS_SUCCESS;
}

@interface MTLSharedTextureHandle ()

- (MTLSharedTextureHandle *)initWithMachPort:(mach_port_t)port;
- (mach_port_t)createMachPort;

@end

static NTSTATUS
_MTLDevice_newSharedTexture(void *obj) {
  struct unixcall_mtldevice_newtexture *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  struct WMTTextureInfo *info = params->info.ptr;

  if (info->mach_port) {
    MTLSharedTextureHandle *handle = [[MTLSharedTextureHandle alloc] initWithMachPort:info->mach_port];
    id<MTLTexture> ret = [device newSharedTextureWithHandle:handle];
    extract_texture_descriptor(ret, info);
    params->ret = (obj_handle_t)ret;
    info->gpu_resource_id = [ret gpuResourceID]._impl;
    [handle release];
  } else {
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    fill_texture_descriptor(desc, info);
    id<MTLTexture> ret = [device newSharedTextureWithDescriptor:desc];
    VM_PROFILE_COUNT(VM_PROFILE_TEXTURE);
    MTLSharedTextureHandle *handle = [ret newSharedTextureHandle];
    params->ret = (obj_handle_t)ret;
    info->gpu_resource_id = [ret gpuResourceID]._impl;
    info->mach_port = [handle createMachPort]; // implicitly add ref to underlying IOSurface
    [handle release];
    [desc release];
  }

  return STATUS_SUCCESS;
}

/* Private API to register a mach port with the bootstrap server */
extern kern_return_t bootstrap_register2(mach_port_t bp, name_t service_name, mach_port_t sp, int flags);

static NTSTATUS
_WMTBootstrapRegister(void *obj) {
  struct unixcall_bootstrap *params = obj;
  mach_port_t rp = params->mach_port;
  mach_port_t bp;

  if (task_get_bootstrap_port(mach_task_self(), &bp) != KERN_SUCCESS)
    return STATUS_UNSUCCESSFUL;
  NTSTATUS ret = bootstrap_register2(bp, params->name, rp, 0) != KERN_SUCCESS ? STATUS_UNSUCCESSFUL : STATUS_SUCCESS;
  mach_port_deallocate(mach_task_self(), bp);
  return ret;
}

static NTSTATUS
_WMTBootstrapLookUp(void *obj) {
  struct unixcall_bootstrap *params = obj;
  mach_port_t rp = 0;
  mach_port_t bp;

  if (task_get_bootstrap_port(mach_task_self(), &bp) != KERN_SUCCESS)
    return STATUS_UNSUCCESSFUL;
  NTSTATUS ret = bootstrap_look_up(bp, params->name, &rp) != KERN_SUCCESS ? STATUS_UNSUCCESSFUL : STATUS_SUCCESS;
  mach_port_deallocate(mach_task_self(), bp);
  params->mach_port = rp;
  return ret;
}

@protocol MTLDeviceSPI <MTLDevice>

- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)machPort;

@end

@interface MTLSharedEventHandle ()

- (mach_port_t)eventPort;

@end

static NTSTATUS
_MTLSharedEvent_createMachPort(void *obj) {
  struct unixcall_mtlsharedevent_createmachport *params = obj;
  id<MTLSharedEvent> event = (id<MTLSharedEvent>)params->event;
  MTLSharedEventHandle *handle = [event newSharedEventHandle];
  mach_port_t port = [handle eventPort];
  
  // The eventPort method returns a send right that's owned by the handle.
  // We need to add our own send right since we're keeping the port but releasing the handle.
  // This increments the send right count so the port remains valid.
  mach_port_mod_refs(mach_task_self(), port, MACH_PORT_RIGHT_SEND, 1);
  
  params->ret_mach_port = port;
  [handle release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newSharedEventWithMachPort(void *obj) {
  struct unixcall_mtldevice_newsharedeventwithmachport *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  id<MTLDeviceSPI> deviceSPI = (id<MTLDeviceSPI>)device;
  params->ret_event = (obj_handle_t)[deviceSPI newSharedEventWithMachPort:params->mach_port];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_registryID(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle registryID];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLSharedEvent_waitUntilSignaledValue(void *obj) {
  struct unixcall_mtlsharedevent_waituntilsignaledvalue *params = obj;
  bool timeout = [(id<MTLSharedEvent>)params->event waitUntilSignaledValue:params->value timeoutMS:params->timeout_ms];
  params->ret_timeout = timeout;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCounterSampleBuffer_newTimestampBuffer(void *obj) {
  struct unixcall_mtlcountersamplebuffer_newtimestampbuffer *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;

  MTLCounterSampleBufferDescriptor *desc = [[MTLCounterSampleBufferDescriptor alloc] init];
  NSArray<id<MTLCounterSet>> *counter_sets = [device counterSets];
  id<MTLCounterSet> timestamp_counter_set = nil;
  for (id<MTLCounterSet> counterSet in counter_sets) {
    if ([counterSet.name isEqualToString:MTLCommonCounterSetTimestamp]) {
      timestamp_counter_set = counterSet;
      break;
    }
  }
  desc.counterSet = timestamp_counter_set;
  desc.sampleCount = params->sample_count;
  desc.storageMode = params->shared ? MTLStorageModeShared : MTLStorageModePrivate;

  NSError *error = nil;
  params->ret = (obj_handle_t)[device newCounterSampleBufferWithDescriptor:desc error:&error];

  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCounterSampleBuffer_resolveCounterRange(void *obj) {
  struct unixcall_mtlcountersamplebuffer_resolvecounterrange *params = obj;
  id<MTLCounterSampleBuffer> sample_buffer = (id<MTLCounterSampleBuffer>)params->sample_buffer;

  NSData *data = [sample_buffer resolveCounterRange:NSMakeRange(params->start, params->len)];
  if (data && params->data_out.ptr) {
    [data getBytes:params->data_out.ptr length:params->data_length];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_blitCommandEncoderWithSampleBuffers(void *obj) {
  struct unixcall_mtlcommandbuffer_blitcommandencoderwithsamplebuffers *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->cmdbuf;
  struct WMTSampleBufferAttachmentInfo *attachments = params->attachments.ptr;

  MTLBlitPassDescriptor *blit_desc = [[MTLBlitPassDescriptor alloc] init];
  for (uint64_t i = 0; i < params->num_attachments; i++) {
    MTLBlitPassSampleBufferAttachmentDescriptor *desc = blit_desc.sampleBufferAttachments[i];
    desc.sampleBuffer = (id<MTLCounterSampleBuffer>)attachments[i].sample_buffer;
    desc.startOfEncoderSampleIndex = attachments[i].start_of_encoder_sample_index;
    desc.endOfEncoderSampleIndex = attachments[i].end_of_encoder_sample_index;
  }

  params->ret = (obj_handle_t)[cmdbuf blitCommandEncoderWithDescriptor:blit_desc];
  VM_PROFILE_COUNT(VM_PROFILE_BLIT_ENCODER);

  [blit_desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_property(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->handle;
  double ns = 1000000000;
  switch (params->arg) {
  case WMTCommandBufferPropertyKernelStartTime:
    params->ret = (uint64_t)([cmdbuf kernelStartTime] * ns);
    break;
  case WMTCommandBufferPropertyKernelEndTime:
    params->ret = (uint64_t)([cmdbuf kernelEndTime] * ns);
    break;
  case WMTCommandBufferPropertyGPUStartTime:
    params->ret = (uint64_t)([cmdbuf GPUStartTime] * ns);
    break;
  case WMTCommandBufferPropertyGPUEndTime:
    params->ret = (uint64_t)([cmdbuf GPUEndTime] * ns);
    break;
  default:
    params->ret = 0;
    break;
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newTileRenderPipelineState(void *obj) {
  struct unixcall_mtldevice_newrenderpso *params = obj;
  const struct WMTTileRenderPipelineInfo *info = params->info.ptr;
  MTLTileRenderPipelineDescriptor *descriptor = [[MTLTileRenderPipelineDescriptor alloc] init];

  for (unsigned i = 0; i < 8; i++) {
    descriptor.colorAttachments[i].pixelFormat = to_metal_pixel_format(info->color_formats[i]);
  }

  for (unsigned i = 0; i < 31; i++) {
    if (info->immutable_tile_buffers & (1 << i))
      descriptor.tileBuffers[i].mutability = MTLMutabilityImmutable;
  }

  descriptor.rasterSampleCount = info->raster_sample_count;
  descriptor.threadgroupSizeMatchesTileSize = info->tgsize_matches_tile_size;


  descriptor.tileFunction = (id<MTLFunction>)info->tile_function;

  MTLPipelineOption options = MTLPipelineOptionNone;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15, *)) {
    if (info->num_binary_archives_for_lookup && info->binary_archives_for_lookup.ptr)
      descriptor.binaryArchives = [NSArray arrayWithObjects:(id<MTLBinaryArchive> *)info->binary_archives_for_lookup.ptr
                                                      count:info->num_binary_archives_for_lookup];
    options = info->fail_on_binary_archive_miss ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone;
  }
#endif
  NSError *err = NULL;
  params->ret_pso = (obj_handle_t)[(id<MTLDevice>)params->device newRenderPipelineStateWithTileDescriptor:descriptor
                                                                                                  options:options
                                                                                               reflection:nil
                                                                                                    error:&err];
  params->ret_error = (obj_handle_t)[err retain];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15, *)) {
    if (!err && info->binary_archive_for_serialization) {
      [(id<MTLBinaryArchive>)info->binary_archive_for_serialization
          addTileRenderPipelineFunctionsWithDescriptor:descriptor
                                                 error:&err];
    }
  }
#endif
  [descriptor release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newResidencySet(void *obj) {
  struct unixcall_mtldevice_newresidencyset *params = obj;
  NSError *err = NULL;
  MTLResidencySetDescriptor *descriptor = [[MTLResidencySetDescriptor alloc] init];
  descriptor.initialCapacity = params->init_capacity;
  params->ret_set = (obj_handle_t)[(id<MTLDevice>)params->device newResidencySetWithDescriptor:descriptor error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  [descriptor release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_addAllocations(void *obj) {
  struct unixcall_mtlresidencyset_addallocations *params = obj;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->set;
  /* victorymetal: only allocations. One object that is not (a sampler
   * state, say) made the whole call add nothing, and textures reached
   * through argument buffers then read 0. */
  id const *in = (id const *)params->allocations.ptr;
  uint64_t first = 0;
  for (uint64_t i = 0; i < params->count; i++) {
    if ([in[i] conformsToProtocol:@protocol(MTLAllocation)])
      continue;
    if (first < i)
      [set addAllocations:(id<MTLAllocation> const *)(in + first) count:i - first];
    first = i + 1;
  }
  if (first < params->count)
    [set addAllocations:(id<MTLAllocation> const *)(in + first) count:params->count - first];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_removeAllocations(void *obj) {
  struct unixcall_mtlresidencyset_addallocations *params = obj;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->set;
  [set removeAllocations:(id<MTLAllocation> const *)params->allocations.ptr count:params->count];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_removeAllAllocations(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->handle;
  [set removeAllAllocations];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_commit(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->handle;
  [set commit];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandQueue_addResidencySet(void *obj) {
  struct unixcall_generic_obj_obj_noret *params = obj;
  id<MTLCommandQueue> queue = (id<MTLCommandQueue>)params->handle;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->arg;
  [queue addResidencySet:set];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newHeap(void *obj) {
  struct unixcall_mtldevice_newheap *params = obj;
  @autoreleasepool {
    id<MTLDevice> device = (id<MTLDevice>)params->device;
    struct WMTHeapInfo const *info = params->info.ptr;
    MTLHeapDescriptor *desc = [[MTLHeapDescriptor alloc] init];
    desc.resourceOptions = (MTLResourceOptions)info->options;
    desc.type = (MTLHeapType)info->type;
    if (desc.type == MTLHeapTypeSparse)
      desc.sparsePageSize = (MTLSparsePageSize)info->sparse_page_size;
    desc.size = info->size;

    params->ret = (obj_handle_t)[device newHeapWithDescriptor:desc];

    [desc release];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_heapBufferSizeAndAlign(void *obj) {
  struct unixcall_mtldevice_heapbuffersizeandalign *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  MTLSizeAndAlign ret =
      [device heapBufferSizeAndAlignWithLength:params->length options:(MTLResourceOptions)params->options];
  params->ret_size = ret.size;
  params->ret_align = ret.align;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_heapTextureSizeAndAlign(void *obj) {
  struct unixcall_mtldevice_heaptexturesizeandalign *params = obj;
  @autoreleasepool {
    id<MTLDevice> device = (id<MTLDevice>)params->device;
    struct WMTTextureInfo *info = params->info.ptr;
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    fill_texture_descriptor(desc, info);
    MTLSizeAndAlign ret = [device heapTextureSizeAndAlignWithDescriptor:desc];
    params->ret_size = ret.size > UINT32_MAX ? UINT32_MAX : ret.size;
    params->ret_align = ret.align;
    [desc release];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLHeap_newBuffer(void *obj) {
  struct unixcall_mtlheap_newbuffer *params = obj;
  @autoreleasepool {
    id<MTLHeap> heap = (id<MTLHeap>)params->heap;
    struct WMTBufferInfo *info = params->info.ptr;
    id<MTLBuffer> buffer;
    if (~params->offset == 0)
      buffer = [heap newBufferWithLength:info->length options:(enum MTLResourceOptions)info->options];
    else
      buffer =
          [heap newBufferWithLength:info->length options:(enum MTLResourceOptions)info->options offset:params->offset];
    VM_PROFILE_COUNT(VM_PROFILE_BUFFER);
    info->memory.ptr = [heap storageMode] == MTLStorageModePrivate ? NULL : [buffer contents];

    params->ret = (obj_handle_t)buffer;
    info->gpu_address = [buffer gpuAddress];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLHeap_newTexture(void *obj) {
  struct unixcall_mtlheap_newtexture *params = obj;
  @autoreleasepool {
    id<MTLHeap> heap = (id<MTLHeap>)params->heap;
    struct WMTTextureInfo *info = params->info.ptr;
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    fill_texture_descriptor(desc, info);

    id<MTLTexture> ret;
    if (~params->offset == 0)
      ret = [heap newTextureWithDescriptor:desc];
    else
      ret = [heap newTextureWithDescriptor:desc offset:params->offset];
    VM_PROFILE_COUNT(VM_PROFILE_TEXTURE);
    params->ret = (obj_handle_t)ret;
    info->gpu_resource_id = [ret gpuResourceID]._impl;
    info->mach_port = 0;

    [desc release];
  }
  return STATUS_SUCCESS;
}

/* VM_HeapNewTextureFit (winemetal_thunks.h): the heap probe and the
 * automatic-placement texture of a heap texture allocation in one call. */
static NTSTATUS
_VM_HeapNewTextureFit(void *obj) {
  struct vm_heap_new_texture_fit_params *params = obj;
  struct WMTTextureInfo *info = (struct WMTTextureInfo *)(uintptr_t)params->info;
  params->texture = 0;
  @autoreleasepool {
    id<MTLHeap> heap = (id<MTLHeap>)params->heap;
    params->max_available = [heap maxAvailableSizeWithAlignment:params->align];
    if (params->max_available >= params->size) {
      MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
      fill_texture_descriptor(desc, info);
      id<MTLTexture> ret = [heap newTextureWithDescriptor:desc];
      [desc release];
      if (ret) {
        VM_PROFILE_COUNT(VM_PROFILE_TEXTURE);
        info->gpu_resource_id = [ret gpuResourceID]._impl;
        info->mach_port = 0;
        params->texture = (obj_handle_t)ret;
      }
    }
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLHeap_maxAvailableSizeWithAlignment(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  id<MTLHeap> heap = (id<MTLHeap>)params->handle;
  params->ret = [heap maxAvailableSizeWithAlignment:params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLHeap_usedSize(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  id<MTLHeap> heap = (id<MTLHeap>)params->handle;
  params->ret = [heap usedSize];
  return STATUS_SUCCESS;
}

/* IOKit, looked up at run time: the bridge links no IOKit, and a host
 * without it only loses the GPU-wide figure. io_object_t, io_iterator_t
 * and io_registry_entry_t are all mach_port_t. */
static struct {
  CFMutableDictionaryRef (*matching)(const char *name);
  kern_return_t (*services)(mach_port_t main_port, CFDictionaryRef matching, mach_port_t *iterator);
  mach_port_t (*next)(mach_port_t iterator);
  CFTypeRef (*property)(mach_port_t entry, CFStringRef key, CFAllocatorRef allocator, uint32_t options);
  kern_return_t (*release)(mach_port_t object);
} host_iokit;

static void
host_iokit_load(void) {
  void *iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY | RTLD_LOCAL);
  if (!iokit)
    return;
  host_iokit.matching = dlsym(iokit, "IOServiceMatching");
  host_iokit.services = dlsym(iokit, "IOServiceGetMatchingServices");
  host_iokit.next = dlsym(iokit, "IOIteratorNext");
  host_iokit.property = dlsym(iokit, "IORegistryEntryCreateCFProperty");
  host_iokit.release = dlsym(iokit, "IOObjectRelease");
  if (!host_iokit.matching || !host_iokit.services || !host_iokit.next || !host_iokit.property || !host_iokit.release)
    host_iokit.matching = NULL;
}

/* The most any IOAccelerator reports in use (PerformanceStatistics "In use
 * system memory": every process' GPU memory, ours included); 0 if unknown. */
static uint64_t
host_gpu_in_use(void) {
  static dispatch_once_t once;
  dispatch_once(&once, ^{ host_iokit_load(); });
  if (!host_iokit.matching)
    return 0;
  CFMutableDictionaryRef matching = host_iokit.matching("IOAccelerator");
  mach_port_t iterator = 0;
  /* Consumes `matching`. */
  if (!matching || host_iokit.services(MACH_PORT_NULL, matching, &iterator) != KERN_SUCCESS)
    return 0;
  uint64_t in_use = 0;
  mach_port_t entry;
  while ((entry = host_iokit.next(iterator))) {
    CFTypeRef stats = host_iokit.property(entry, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
    if (stats && CFGetTypeID(stats) == CFDictionaryGetTypeID()) {
      CFTypeRef value = CFDictionaryGetValue((CFDictionaryRef)stats, CFSTR("In use system memory"));
      int64_t bytes = 0;
      if (value && CFGetTypeID(value) == CFNumberGetTypeID() &&
          CFNumberGetValue((CFNumberRef)value, kCFNumberSInt64Type, &bytes) && bytes > 0 && (uint64_t)bytes > in_use)
        in_use = (uint64_t)bytes;
    }
    if (stats)
      CFRelease(stats);
    host_iokit.release(entry);
  }
  host_iokit.release(iterator);
  return in_use;
}

/* VM_HostMemory (winemetal_thunks.h). Counts are in the kernel's pages:
 * host_page_size gives 16 KiB under Rosetta too, where vm_page_size says
 * 4 KiB. */
static NTSTATUS
_VM_HostMemory(void *obj) {
  struct vm_host_memory_params *params = obj;
  uint64_t device = params->device;
  memset(params, 0, sizeof(*params));
  params->device = device;

  mach_port_t host = mach_host_self();
  vm_size_t page = 0;
  vm_statistics64_data_t vm;
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_page_size(host, &page) == KERN_SUCCESS && page != 0 &&
      host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS) {
    params->free = (uint64_t)vm.free_count * page;
    params->inactive = (uint64_t)vm.inactive_count * page;
    params->speculative = (uint64_t)vm.speculative_count * page;
    params->purgeable = (uint64_t)vm.purgeable_count * page;
    params->wired = (uint64_t)vm.wire_count * page;
    params->compressed = (uint64_t)vm.compressor_page_count * page;
    params->valid |= VM_HOST_VM;
  }
  mach_port_deallocate(mach_task_self(), host);

  uint64_t physical = 0;
  size_t len = sizeof(physical);
  if (sysctlbyname("hw.memsize", &physical, &len, NULL, 0) == 0 && len == sizeof(physical)) {
    params->physical = physical;
    params->valid |= VM_HOST_PHYSICAL;
  }
  struct xsw_usage swap;
  len = sizeof(swap);
  if (sysctlbyname("vm.swapusage", &swap, &len, NULL, 0) == 0 && len == sizeof(swap)) {
    params->swap_total = swap.xsu_total;
    params->swap_used = swap.xsu_used;
    params->valid |= VM_HOST_SWAP;
  }
  int level = 0, pressure = 0;
  size_t level_len = sizeof(level), pressure_len = sizeof(pressure);
  if (sysctlbyname("kern.memorystatus_level", &level, &level_len, NULL, 0) == 0 &&
      sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &pressure_len, NULL, 0) == 0 && level >= 0 &&
      pressure >= 0) {
    params->free_percent = (uint64_t)level;
    params->pressure_level = (uint64_t)pressure;
    params->valid |= VM_HOST_LEVEL;
  }
  if (device) {
    id<MTLDevice> dev = (id<MTLDevice>)device;
    params->gpu_allocated = [dev currentAllocatedSize];
    params->gpu_recommended = [dev recommendedMaxWorkingSetSize];
    params->valid |= VM_HOST_DEVICE;
  }
  params->gpu_in_use = host_gpu_in_use();
  if (params->gpu_in_use)
    params->valid |= VM_HOST_GPU_IN_USE;
  return STATUS_SUCCESS;
}

/* A Wine thread runs with no QoS class (wineserver sets its Mach tiers from
 * the Windows priority), so pthread_set_qos_class_self_np gives EPERM
 * (qos_eperm_probe.c, macOS 27). With VICTORY_METAL_THREAD_QOS_FALLBACK=1 the
 * class's latency and throughput tiers are set instead, from XNU's own table
 * of them (thread_policy.c). That changes neither the class nor the base
 * priority; a later SetThreadPriority's tiers replace them. No QoS override:
 * XNU ignores one on a thread without a class. Off, nothing but the EPERM. */
static bool
thread_qos_fallback_enabled(void) {
  static dispatch_once_t once;
  static int fallback;
  dispatch_once(&once, ^{
    const char *value = getenv("VICTORY_METAL_THREAD_QOS_FALLBACK");
    fallback = value == NULL || *value == 0 || strcmp(value, "1") == 0;
  });
  return fallback;
}

/* 1 when both tiers of `set_class` are set. */
static int
vm_thread_qos_tiers(pthread_t self, qos_class_t set_class) {
  integer_t latency, throughput;
  switch (set_class) {
  case QOS_CLASS_USER_INTERACTIVE: latency = LATENCY_QOS_TIER_0; throughput = THROUGHPUT_QOS_TIER_0; break;
  case QOS_CLASS_USER_INITIATED: latency = LATENCY_QOS_TIER_1; throughput = THROUGHPUT_QOS_TIER_1; break;
  case QOS_CLASS_DEFAULT: latency = LATENCY_QOS_TIER_1; throughput = THROUGHPUT_QOS_TIER_1; break;
  case QOS_CLASS_UTILITY: latency = LATENCY_QOS_TIER_3; throughput = THROUGHPUT_QOS_TIER_2; break;
  case QOS_CLASS_BACKGROUND: latency = LATENCY_QOS_TIER_3; throughput = THROUGHPUT_QOS_TIER_5; break;
  default: return 0;
  }
  thread_act_t thread = pthread_mach_thread_np(self);
  thread_latency_qos_policy_data_t lat = {.thread_latency_qos_tier = latency};
  thread_throughput_qos_policy_data_t thr = {.thread_throughput_qos_tier = throughput};
  return thread_policy_set(thread, THREAD_LATENCY_QOS_POLICY, (thread_policy_t)&lat,
                           THREAD_LATENCY_QOS_POLICY_COUNT) == KERN_SUCCESS &&
         thread_policy_set(thread, THREAD_THROUGHPUT_QOS_POLICY, (thread_policy_t)&thr,
                           THREAD_THROUGHPUT_QOS_POLICY_COUNT) == KERN_SUCCESS;
}

/* VM_ThreadQos (winemetal_thunks.h). Runs on the calling Wine thread, so
 * the pthread calls see that thread. */
static NTSTATUS
_VM_ThreadQos(void *obj) {
  struct vm_thread_qos_params *params = obj;
  uint32_t set_class = params->set_class;
  uint32_t ask = params->valid & (VM_THREAD_QOS_TG_CAP_E2E | VM_THREAD_QOS_MESH_TG_CAP_E2E);
  memset(params, 0, sizeof(*params));
  params->set_class = set_class;
  params->valid = ask; /* this table holds selectors 178 and 179 (winemetal_thunks.h) */
  pthread_t self = pthread_self();

  qos_class_t qos = QOS_CLASS_UNSPECIFIED;
  int relpri = 0;
  pthread_get_qos_class_np(self, &qos, &relpri);
  params->before = (uint32_t)qos;
  params->before_relpri = relpri;
  if (set_class) {
    params->set_error = pthread_set_qos_class_self_np((qos_class_t)set_class, 0);
    if (params->set_error == EPERM && thread_qos_fallback_enabled() &&
        vm_thread_qos_tiers(self, (qos_class_t)set_class))
      params->valid |= VM_THREAD_QOS_TIER_FALLBACK;
  }
  qos = QOS_CLASS_UNSPECIFIED;
  relpri = 0;
  pthread_get_qos_class_np(self, &qos, &relpri);
  params->after = (uint32_t)qos;
  params->after_relpri = relpri;

  int policy = 0;
  struct sched_param sched;
  if (pthread_getschedparam(self, &policy, &sched) == 0) {
    params->sched_policy = policy;
    params->sched_priority = sched.sched_priority;
    params->valid |= VM_THREAD_QOS_SCHED;
  }

  /* pthread_mach_thread_np: the thread's own port, no reference to drop. */
  thread_act_t thread = pthread_mach_thread_np(self);
  thread_latency_qos_policy_data_t latency = {0};
  thread_throughput_qos_policy_data_t throughput = {0};
  mach_msg_type_number_t latency_count = THREAD_LATENCY_QOS_POLICY_COUNT;
  mach_msg_type_number_t throughput_count = THREAD_THROUGHPUT_QOS_POLICY_COUNT;
  boolean_t latency_default = FALSE, throughput_default = FALSE;
  if (thread_policy_get(thread, THREAD_LATENCY_QOS_POLICY, (thread_policy_t)&latency, &latency_count,
                        &latency_default) == KERN_SUCCESS &&
      thread_policy_get(thread, THREAD_THROUGHPUT_QOS_POLICY, (thread_policy_t)&throughput, &throughput_count,
                        &throughput_default) == KERN_SUCCESS) {
    params->latency_tier = latency.thread_latency_qos_tier;
    params->throughput_tier = throughput.thread_throughput_qos_tier;
    params->valid |= VM_THREAD_QOS_TIERS;
  }

  task_category_policy_data_t category = {0};
  mach_msg_type_number_t category_count = TASK_CATEGORY_POLICY_COUNT;
  boolean_t category_default = FALSE;
  if (task_policy_get(mach_task_self(), TASK_CATEGORY_POLICY, (task_policy_t)&category, &category_count,
                      &category_default) == KERN_SUCCESS) {
    params->task_role = category.role;
    params->valid |= VM_THREAD_QOS_TASK_ROLE;
  }

  uint64_t tid = 0;
  if (pthread_threadid_np(NULL, &tid) == 0)
    params->thread_id = tid;
  return STATUS_SUCCESS;
}

/* VM_ThreadCounts (winemetal_thunks.h). PROC_PIDTHREADCOUNTS is not in the
 * public SDK: flavor 34 with a thread id; the reply is 8 bytes of header
 * (uint16_t number of levels, then padding) and per level five uint64_t:
 * instructions, cycles, user and system time (mach units), energy (nJ). */
#define VM_PROC_PIDTHREADCOUNTS 34
#define VM_THREAD_COUNTS_FIELDS 5

static NTSTATUS
_VM_ThreadCounts(void *obj) {
  struct vm_thread_counts_params *params = obj;
  uint64_t tid = params->thread_id;
  memset(params, 0, sizeof(*params));
  if (!tid && pthread_threadid_np(NULL, &tid) != 0) {
    params->error = EINVAL;
    return STATUS_SUCCESS;
  }
  params->thread_id = tid;
  uint64_t reply[1 + VM_THREAD_COUNTS_FIELDS * VM_THREAD_COUNTS_LEVELS] = {0};
  errno = 0;
  int got = proc_pidinfo(getpid(), VM_PROC_PIDTHREADCOUNTS, tid, reply, (int)sizeof(reply));
  if (got < 8) {
    params->error = errno ? errno : EIO;
    return STATUS_SUCCESS;
  }
  uint32_t levels = (uint32_t)(reply[0] & 0xffff);
  uint32_t room = (uint32_t)((got - 8) / (8 * VM_THREAD_COUNTS_FIELDS));
  if (levels > room)
    levels = room;
  if (levels > VM_THREAD_COUNTS_LEVELS)
    levels = VM_THREAD_COUNTS_LEVELS;
  for (uint32_t i = 0; i < levels; i++) {
    params->instructions[i] = reply[1 + i * VM_THREAD_COUNTS_FIELDS];
    params->cycles[i] = reply[2 + i * VM_THREAD_COUNTS_FIELDS];
  }
  /* CPU time from PROC_PIDTHREADID64INFO, which the kernel gives in
   * nanoseconds. The time fields of the reply above are in timebase ticks
   * (24 MHz on Apple Silicon), and mach_timebase_info cannot convert them
   * here: under Rosetta it answers 1/1 (bridge 74ec8d86 logged CPU time
   * 125/3 too small). */
  struct proc_threadinfo info;
  if (proc_pidinfo(getpid(), PROC_PIDTHREADID64INFO, tid, &info, (int)sizeof(info)) == (int)sizeof(info)) {
    params->user_ns = info.pth_user_time;
    params->system_ns = info.pth_system_time;
  }
  params->levels = levels;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newIndirectCommandBuffer(void *obj) {
  struct unixcall_mtldevice_newicb *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;

  struct WMTIndirectCommandBufferInfo *info = params->info.ptr;

  MTLIndirectCommandBufferDescriptor *desc = [[MTLIndirectCommandBufferDescriptor alloc] init];

  desc.commandTypes = (MTLIndirectCommandType)info->type;

  desc.maxFragmentBufferBindCount = info->max_fragment_buffer_binding;
  desc.maxKernelBufferBindCount = info->max_kernel_buffer_binding;
  desc.maxKernelThreadgroupMemoryBindCount = info->max_kernel_threadgroup_memory_binding;
  desc.maxMeshBufferBindCount = info->max_mesh_buffer_binding;
  desc.maxObjectBufferBindCount = info->max_object_buffer_binding;
  desc.maxObjectThreadgroupMemoryBindCount = info->max_object_threadgroup_memory_binding;
  desc.maxVertexBufferBindCount = info->max_vertex_buffer_binding;

  desc.inheritBuffers = info->inherit_buffers;
  desc.inheritPipelineState = info->inherit_pso;
  desc.supportDynamicAttributeStride = info->support_dynamic_attribute_stride;
  desc.supportRayTracing = info->support_ray_tracing;

#if 0 // needs macOS 26 SDK, and we don't really use it at the moment
  desc.inheritCullMode = info->inherit_cull_mode;
  desc.inheritDepthBias = info->inherit_depth_bias;
  desc.inheritDepthClipMode = info->inherit_depth_clip_mode;
  desc.inheritDepthStencilState = info->inherit_depth_stencil_state;
  desc.inheritFrontFacingWinding = info->inherit_front_facing;
  desc.inheritTriangleFillMode = info->inherit_fill_mode;
  desc.supportColorAttachmentMapping = info->support_color_attachment_mapping;
#endif

  id<MTLIndirectCommandBuffer> icb =
      [device newIndirectCommandBufferWithDescriptor:desc
                                     maxCommandCount:params->max_count
                                             options:(MTLResourceOptions)params->options];
  params->ret = (obj_handle_t)icb;
  info->gpu_resource_id = [icb gpuResourceID]._impl;
  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newLibraryWithSource(void *obj) {
  struct unixcall_mtldevice_newlibrarywithsource *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  NSString *source =
      [[NSString alloc] initWithBytes:params->source.ptr length:params->length encoding:NSASCIIStringEncoding];
  NSError *err = NULL;
  MTLCompileOptions * options = [[MTLCompileOptions alloc] init];
  // MSL 3.2 where the OS has it: its `#pragma METAL fp math_mode(...)` is how direct MSL
  // sources ask for safe math (earlier versions ignore the pragma and compile them fast;
  // a safe source refuses them with `#error`, so the program keeps MSC's pipeline).
  if (@available(macOS 15.0, *)) {
    options.languageVersion = MTLLanguageVersion3_2;
  } else {
    options.languageVersion = MTLLanguageVersion3_1;
  }
  params->ret_library = (obj_handle_t)[device newLibraryWithSource:source options:options error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  [source release];
  [options release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_getBytes(void *obj) {
  struct unixcall_mtltexture_replaceregion *params = obj;
  [(id<MTLTexture>)params->texture getBytes:params->data.ptr
                                bytesPerRow:params->bytes_per_row
                              bytesPerImage:params->bytes_per_image
                                 fromRegion:MTLRegionMake3D(
                                                params->origin.x, params->origin.y, params->origin.z,
                                                params->size.width, params->size.height, params->size.depth
                                            )
                                mipmapLevel:params->level
                                      slice:params->slice];
  return STATUS_SUCCESS;
}

WINEMETAL_API void
VM_SetShaderHud(obj_handle_t handle, const char *text_utf8, float progress, bool visible) {
  if (!handle)
    return;

  static char pill_key;
  struct { char bytes[256]; } text = {0};
  if (text_utf8)
    memcpy(text.bytes, text_utf8, strnlen(text_utf8, sizeof(text.bytes) - 1));
  CAMetalLayer *layer = [(CAMetalLayer *)handle retain];
  dispatch_async(dispatch_get_main_queue(), ^{
    @autoreleasepool {
      CALayer *pill = objc_getAssociatedObject(layer, &pill_key);
      if (!pill && !visible) {
        [layer release];
        return;
      }

      [CATransaction begin];
      [CATransaction setDisableActions:YES];
      if (!pill) {
        pill = [CALayer layer];
        pill.backgroundColor = [NSColor colorWithSRGBRed:12/255.0 green:14/255.0 blue:18/255.0 alpha:0.84].CGColor;
        pill.cornerRadius = 8.0;
        pill.borderWidth = 1.0;
        pill.borderColor = [NSColor colorWithWhite:1 alpha:0.16].CGColor;
        pill.zPosition = 1000.0;

        CATextLayer *label = [CATextLayer layer];
        label.font = (CFTypeRef)[NSFont monospacedSystemFontOfSize:11.5 weight:NSFontWeightRegular];
        label.fontSize = 11.5;
        label.foregroundColor = [NSColor colorWithSRGBRed:242/255.0 green:244/255.0 blue:248/255.0 alpha:1].CGColor;
        label.truncationMode = kCATruncationEnd;
        [pill addSublayer:label];

        CALayer *track = [CALayer layer];
        track.backgroundColor = [NSColor colorWithWhite:1 alpha:0.16].CGColor;
        track.cornerRadius = 1.5;
        CALayer *fill = [CALayer layer];
        fill.backgroundColor = [NSColor colorWithSRGBRed:86/255.0 green:182/255.0 blue:1 alpha:0.95].CGColor;
        fill.cornerRadius = 1.5;
        [track addSublayer:fill];
        [pill addSublayer:track];
        objc_setAssociatedObject(layer, &pill_key, pill, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
      }

      if (!visible) {
        pill.hidden = YES;
        if (pill.superlayer)
          [pill removeFromSuperlayer];
      } else {
        if (pill.superlayer != layer)
          [layer addSublayer:pill];
        pill.hidden = NO;
        CGRect bounds = layer.bounds;
        const CGFloat pill_h = 34;
        const CGFloat pill_w = fmin(340, fmax(200, bounds.size.width - 28));
        const CGFloat track_w = pill_w - 20;
        const bool flipped = layer.geometryFlipped;
        pill.frame = CGRectMake(CGRectGetMinX(bounds) + 14,
                                flipped ? CGRectGetMaxY(bounds) - 14 - pill_h : CGRectGetMinY(bounds) + 14,
                                pill_w, pill_h);
        pill.autoresizingMask = kCALayerMaxXMargin | (flipped ? kCALayerMinYMargin : kCALayerMaxYMargin);
        CATextLayer *label = (CATextLayer *)pill.sublayers[0];
        label.frame = CGRectMake(10, flipped ? 13 : 5, track_w, 15);
        label.contentsScale = fmax(layer.contentsScale, 2);
        label.string = [NSString stringWithUTF8String:text.bytes] ?: @"";
        CALayer *track = pill.sublayers[1];
        track.frame = CGRectMake(10, flipped ? 7 : 25, track_w, 3);
        CALayer *fill = track.sublayers[0];
        fill.frame = CGRectMake(0, 0, track_w * fmin(1, fmax(0, progress)), 3);
      }
      [CATransaction commit];
      [layer release];
    }
  });
}

NTSTATUS
_VM_SetShaderHud(void *obj) {
  struct unixcall_vm_shader_hud *params = obj;
  VM_SetShaderHud(params->layer, params->text_utf8.ptr, params->progress, params->visible);
  return STATUS_SUCCESS;
}

static NTSTATUS
_VM_PublishArchiveExclusive(void *obj) {
  struct unixcall_vm_publish_archive *params = obj;
  if (renamex_np(params->staging.ptr, params->destination.ptr, RENAME_EXCL) == 0)
    params->result = 0;
  else
    params->result = errno == EEXIST ? 1 : -errno;
  return STATUS_SUCCESS;
}

/* One unix call per encoder pass (pass.h): the same steps as the separate
 * winemetal calls, so encoders count, get their helper label and encode
 * their chain exactly as before. */
static void
label_pass_encoder(obj_handle_t encoder, const struct vm_encode_pass_params *params) {
  if (!params->label || !params->label_length)
    return;
  NSString *label = [[NSString alloc] initWithBytes:(const void *)(uintptr_t)params->label
                                             length:params->label_length
                                           encoding:NSUTF8StringEncoding];
  [(id<MTLCommandEncoder>)encoder setLabel:label];
  [label release];
}

static void
finish_pass(obj_handle_t encoder, const struct vm_encode_pass_params *params, NTSTATUS (*encode)(void *)) {
  label_pass_encoder(encoder, params);
  if (params->cmd_head) {
    struct unixcall_generic_obj_cmd_noret chain = {
        .encoder = encoder, .cmd_head = {.ptr = (const void *)(uintptr_t)params->cmd_head}};
    encode(&chain);
  }
  [(id<MTLCommandEncoder>)encoder endEncoding];
}

static NTSTATUS
encode_compute_pass(void *obj) {
  struct vm_encode_pass_params *params = obj;
  params->encoder = 0;
  @autoreleasepool {
    struct unixcall_generic_obj_uint64_obj_ret create = {.handle = params->cmdbuf, .arg = params->info};
    _MTLCommandBuffer_computeCommandEncoder(&create);
    if (create.ret) {
      finish_pass(create.ret, params, _MTLComputeCommandEncoder_encodeCommands);
      params->encoder = create.ret;
    }
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
encode_render_pass(void *obj) {
  struct vm_encode_pass_params *params = obj;
  params->encoder = 0;
  @autoreleasepool {
    struct unixcall_generic_obj_uint64_obj_ret create = {.handle = params->cmdbuf, .arg = params->info};
    _MTLCommandBuffer_renderCommandEncoder(&create);
    if (create.ret) {
      finish_pass(create.ret, params, _MTLRenderCommandEncoder_encodeCommands);
      params->encoder = create.ret;
    }
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
encode_blit_pass(void *obj) {
  struct vm_encode_pass_params *params = obj;
  params->encoder = 0;
  @autoreleasepool {
    struct unixcall_generic_obj_obj_ret create = {.handle = params->cmdbuf};
    _MTLCommandBuffer_blitCommandEncoder(&create);
    if (create.ret) {
      finish_pass(create.ret, params, _MTLBlitCommandEncoder_encodeCommands);
      params->encoder = create.ret;
    }
  }
  return STATUS_SUCCESS;
}

/* With the frame profile on, the pass's native thread CPU and wall time go
 * to encode_native_{cpu,wall}_ns (frame_profile.h). */
static NTSTATUS
profiled_pass(NTSTATUS (*pass)(void *), void *obj) {
  if (!VM_PROFILE_ON())
    return pass(obj);
  thread_port_t thread = pthread_mach_thread_np(pthread_self());
  uint64_t cpu = thread_cpu_ns(thread);
  uint64_t wall = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  NTSTATUS status = pass(obj);
  wall = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - wall;
  uint64_t end = thread_cpu_ns(thread);
  vm_frame_profile_add_encode_ns(end != UINT64_MAX && end >= cpu ? end - cpu : 0, wall);
  return status;
}

static NTSTATUS
_VM_EncodeComputePass(void *obj) {
  return profiled_pass(encode_compute_pass, obj);
}

static NTSTATUS
_VM_EncodeRenderPass(void *obj) {
  return profiled_pass(encode_render_pass, obj);
}

static NTSTATUS
_VM_EncodeBlitPass(void *obj) {
  return profiled_pass(encode_blit_pass, obj);
}

/* VM_GpuProfile (gpu_profile.h): per-encoder timestamps, only called with
 * VICTORY_METAL_GPU_PROFILE on. Objects made here are +1 to the caller
 * (the sample buffer) or autoreleased in a pool of the op's own. */
static id<MTLCounterSet>
timestamp_counter_set(id<MTLDevice> device) {
  for (id<MTLCounterSet> set in [device counterSets]) {
    if ([set.name isEqualToString:MTLCommonCounterSetTimestamp])
      return set;
  }
  return nil;
}

static void
gpu_profile_caps(struct vm_gpu_profile_params *params) {
  static const struct {
    MTLCounterSamplingPoint point;
    uint32_t bit;
  } points[] = {
      {MTLCounterSamplingPointAtStageBoundary, VM_GPU_PROFILE_AT_STAGE},
      {MTLCounterSamplingPointAtDrawBoundary, VM_GPU_PROFILE_AT_DRAW},
      {MTLCounterSamplingPointAtDispatchBoundary, VM_GPU_PROFILE_AT_DISPATCH},
      {MTLCounterSamplingPointAtTileDispatchBoundary, VM_GPU_PROFILE_AT_TILE},
      {MTLCounterSamplingPointAtBlitBoundary, VM_GPU_PROFILE_AT_BLIT},
  };
  struct vm_gpu_profile_caps caps = {.abi_version = VM_GPU_PROFILE_ABI};
  id<MTLDevice> device = (id<MTLDevice>)params->object;
  if (device) {
    @autoreleasepool {
      for (unsigned i = 0; i < sizeof(points) / sizeof(points[0]); i++) {
        if ([device supportsCounterSampling:points[i].point])
          caps.sampling |= points[i].bit;
      }
      caps.counter_sets = (uint32_t)[device counterSets].count;
      if (timestamp_counter_set(device))
        caps.sampling |= VM_GPU_PROFILE_TIMESTAMP_SET;
      if (@available(macOS 13.0, *))
        caps.features |= VM_GPU_PROFILE_FEATURE_ACCEL;
    }
  }
  params->ret = 0;
  if (params->out && params->out_len >= sizeof(caps)) {
    memcpy((void *)(uintptr_t)params->out, &caps, sizeof(caps));
    params->ret = 1;
  }
}

static void
gpu_profile_new_buffer(struct vm_gpu_profile_params *params) {
  params->ret = 0;
  id<MTLDevice> device = (id<MTLDevice>)params->object;
  if (!device || !params->count)
    return;
  @autoreleasepool {
    id<MTLCounterSet> set = timestamp_counter_set(device);
    if (set) {
      MTLCounterSampleBufferDescriptor *desc = [[MTLCounterSampleBufferDescriptor alloc] init];
      desc.counterSet = set;
      desc.sampleCount = params->count;
      desc.storageMode = MTLStorageModeShared;
      desc.label = @"victorymetal gpu profile";
      NSError *error = nil;
      params->ret = (obj_handle_t)[device newCounterSampleBufferWithDescriptor:desc error:&error];
      [desc release];
    }
  }
}

/* The encoder of pass sampling into params->object at params->base, or nil
 * when Metal refused the descriptor. Counted and helper-labelled as the
 * _MTLCommandBuffer_*CommandEncoder calls do. Autoreleased. */
static id<MTLCommandEncoder>
sampled_encoder(const struct vm_gpu_profile_params *params, const struct vm_encode_pass_params *pass) {
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)pass->cmdbuf;
  id<MTLCounterSampleBuffer> buffer = (id<MTLCounterSampleBuffer>)params->object;
  NSUInteger base = params->base;
  switch (params->kind) {
  case VM_ENCODE_OP_COMPUTE: {
    MTLComputePassDescriptor *desc = [[MTLComputePassDescriptor alloc] init];
    desc.dispatchType = pass->info ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
    MTLComputePassSampleBufferAttachmentDescriptor *at = desc.sampleBufferAttachments[0];
    at.sampleBuffer = buffer;
    at.startOfEncoderSampleIndex = base;
    at.endOfEncoderSampleIndex = base + 1;
    id<MTLComputeCommandEncoder> encoder = [cmdbuf computeCommandEncoderWithDescriptor:desc];
    [desc release];
    if (encoder) {
      if (gpu_fault_info_enabled())
        encoder.label = @"compute helper";
      VM_PROFILE_COUNT(VM_PROFILE_COMPUTE_ENCODER);
    }
    return encoder;
  }
  case VM_ENCODE_OP_RENDER: {
    const struct WMTRenderPassInfo *info = (const struct WMTRenderPassInfo *)pass->info;
    MTLRenderPassDescriptor *desc = new_render_descriptor(info);
    bind_render_targets(desc, info, true);
    MTLRenderPassSampleBufferAttachmentDescriptor *at = desc.sampleBufferAttachments[0];
    at.sampleBuffer = buffer;
    at.startOfVertexSampleIndex = base;
    at.endOfVertexSampleIndex = base + 1;
    at.startOfFragmentSampleIndex = base + 2;
    at.endOfFragmentSampleIndex = base + 3;
    id<MTLRenderCommandEncoder> encoder = [cmdbuf renderCommandEncoderWithDescriptor:desc];
    [desc release];
    if (encoder) {
      if (gpu_fault_info_enabled())
        encoder.label = @"render helper";
      VM_PROFILE_COUNT(VM_PROFILE_RENDER_ENCODER);
    }
    return encoder;
  }
  case VM_ENCODE_OP_BLIT: {
    MTLBlitPassDescriptor *desc = [[MTLBlitPassDescriptor alloc] init];
    MTLBlitPassSampleBufferAttachmentDescriptor *at = desc.sampleBufferAttachments[0];
    at.sampleBuffer = buffer;
    at.startOfEncoderSampleIndex = base;
    at.endOfEncoderSampleIndex = base + 1;
    id<MTLBlitCommandEncoder> encoder = [cmdbuf blitCommandEncoderWithDescriptor:desc];
    [desc release];
    if (encoder)
      VM_PROFILE_COUNT(VM_PROFILE_BLIT_ENCODER);
    return encoder;
  }
  default:
    return nil;
  }
}

/* The pass with a sampling descriptor; without one (refused, or no sample
 * buffer) exactly the VM_Encode*Pass path, so the submission never loses
 * the pass to the profile. */
static NTSTATUS
gpu_profile_encode(void *obj) {
  struct vm_gpu_profile_params *params = obj;
  struct vm_encode_pass_params *pass = (struct vm_encode_pass_params *)(uintptr_t)params->pass;
  NTSTATUS (*plain)(void *);
  NTSTATUS (*chain)(void *);
  params->ret = 0;
  switch (params->kind) {
  case VM_ENCODE_OP_COMPUTE:
    plain = encode_compute_pass;
    chain = _MTLComputeCommandEncoder_encodeCommands;
    break;
  case VM_ENCODE_OP_RENDER:
    plain = encode_render_pass;
    chain = _MTLRenderCommandEncoder_encodeCommands;
    break;
  case VM_ENCODE_OP_BLIT:
    plain = encode_blit_pass;
    chain = _MTLBlitCommandEncoder_encodeCommands;
    break;
  default:
    return STATUS_SUCCESS;
  }
  if (!pass)
    return STATUS_SUCCESS;
  pass->encoder = 0;
  if (params->object) {
    @autoreleasepool {
      id<MTLCommandEncoder> encoder = sampled_encoder(params, pass);
      if (encoder) {
        finish_pass((obj_handle_t)encoder, pass, chain);
        pass->encoder = (obj_handle_t)encoder;
        params->ret = 1;
      }
    }
  }
  if (!pass->encoder)
    plain(pass);
  return STATUS_SUCCESS;
}

static void
gpu_profile_resolve(struct vm_gpu_profile_params *params) {
  uint64_t *out = (uint64_t *)(uintptr_t)params->out;
  params->ret = 0;
  if (!out || params->out_len < 2 * sizeof(uint64_t))
    return;
  uint64_t room = params->out_len / sizeof(uint64_t) - 2;
  out[0] = 0;
  out[1] = 0;
  @autoreleasepool {
    id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->pass;
    if (cmdbuf) {
      out[0] = (uint64_t)([cmdbuf GPUStartTime] * 1e9);
      out[1] = (uint64_t)([cmdbuf GPUEndTime] * 1e9);
    }
    id<MTLCounterSampleBuffer> buffer = (id<MTLCounterSampleBuffer>)params->object;
    uint64_t count = params->count < room ? params->count : room;
    /* resolveCounterRange: raises for a range past the buffer. */
    if (buffer && count && (uint64_t)params->base + count <= buffer.sampleCount) {
      NSData *data = [buffer resolveCounterRange:NSMakeRange(params->base, count)];
      if (data) {
        uint64_t got = data.length / sizeof(MTLCounterResultTimestamp);
        if (got > count)
          got = count;
        [data getBytes:out + 2 length:got * sizeof(MTLCounterResultTimestamp)];
        params->ret = got;
      }
    }
  }
}

static void
gpu_profile_calibrate(struct vm_gpu_profile_params *params) {
  struct vm_gpu_profile_calibration point = {0};
  id<MTLDevice> device = (id<MTLDevice>)params->object;
  params->ret = 0;
  if (!device || !params->out || params->out_len < sizeof(point))
    return;
  MTLTimestamp cpu = 0, gpu = 0;
  [device sampleTimestamps:&cpu gpuTimestamp:&gpu];
  point.cpu_ns = cpu;
  point.gpu_ticks = gpu;
  point.uptime_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  memcpy((void *)(uintptr_t)params->out, &point, sizeof(point));
  params->ret = cpu && gpu;
}

/* rt_unix.m: VM_GPU_PROFILE_ENCODE_ACCEL. */
extern uint64_t vm_rt_encode_sampled(struct vm_rt_encode_params *p, obj_handle_t buffer, uint32_t base, uint32_t count);

static NTSTATUS
_VM_GpuProfile(void *obj) {
  struct vm_gpu_profile_params *params = obj;
  switch (params->op) {
  case VM_GPU_PROFILE_CAPS:
    gpu_profile_caps(params);
    break;
  case VM_GPU_PROFILE_NEW_BUFFER:
    gpu_profile_new_buffer(params);
    break;
  case VM_GPU_PROFILE_ENCODE:
    /* The pass's encode time stays comparable with VM_Encode*Pass. */
    return profiled_pass(gpu_profile_encode, obj);
  case VM_GPU_PROFILE_RESOLVE:
    gpu_profile_resolve(params);
    break;
  case VM_GPU_PROFILE_CALIBRATE:
    gpu_profile_calibrate(params);
    break;
  case VM_GPU_PROFILE_ENCODE_ACCEL:
    params->ret = 0;
    if (params->pass)
      params->ret = vm_rt_encode_sampled((struct vm_rt_encode_params *)(uintptr_t)params->pass, params->object,
                                         params->base, params->count);
    break;
  default:
    params->ret = 0;
    break;
  }
  return STATUS_SUCCESS;
}

/* The fence commands of an op whose encoder could not be made, in a blit
 * encoder of their own: compute, render and blit chains all put the wait
 * first and the update last, so the next encoder's wait is still satisfied
 * (pass.h, VM_ENCODE_OP_STANDIN). False when a stand-in was needed and
 * Metal refused that blit encoder too. */
static bool
encode_fence_standin(id<MTLCommandBuffer> cb, const struct vm_encode_op *op) {
  id<MTLBlitCommandEncoder> blit = nil;
  for (const struct wmtcmd_base *c = (const void *)(uintptr_t)op->cmd_head; c; c = c->next.ptr) {
    obj_handle_t fence = 0;
    bool update = false;
    switch (op->kind) {
    case VM_ENCODE_OP_COMPUTE:
      if (c->type == WMTComputeCommandWaitForFence || c->type == WMTComputeCommandUpdateFence) {
        fence = ((const struct wmtcmd_compute_fence_op *)c)->fence;
        update = c->type == WMTComputeCommandUpdateFence;
      }
      break;
    case VM_ENCODE_OP_RENDER:
      if (c->type == WMTRenderCommandWaitForFence || c->type == WMTRenderCommandUpdateFence) {
        fence = ((const struct wmtcmd_render_fence_op *)c)->fence;
        update = c->type == WMTRenderCommandUpdateFence;
      }
      break;
    case VM_ENCODE_OP_BLIT:
      if (c->type == WMTBlitCommandWaitForFence || c->type == WMTBlitCommandUpdateFence) {
        fence = ((const struct wmtcmd_blit_fence_op *)c)->fence;
        update = c->type == WMTBlitCommandUpdateFence;
      }
      break;
    }
    if (!fence)
      continue;
    if (!blit && !(blit = [cb blitCommandEncoder]))
      return false;
    if (update)
      [blit updateFence:(id<MTLFence>)fence];
    else
      [blit waitForFence:(id<MTLFence>)fence];
  }
  [blit endEncoding];
  return true;
}

/* Every op of the run in order, under one autorelease pool: the passes go
 * through the same helpers as VM_Encode*Pass, so encoders count, get their
 * label and encode their chain exactly as one call per pass would. */
static NTSTATUS
encode_passes(void *obj) {
  struct vm_encode_passes_params *params = obj;
  struct vm_encode_op *ops = (struct vm_encode_op *)(uintptr_t)params->ops;
  id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)params->cmdbuf;
  uint32_t done = 0, failed = 0;
  @autoreleasepool {
    for (uint32_t i = 0; i < params->count; i++) {
      struct vm_encode_op *op = &ops[i];
      struct vm_encode_pass_params one = {
          .cmdbuf = params->cmdbuf,
          .info = op->info,
          .cmd_head = op->cmd_head,
          .label = op->label,
          .label_length = op->label_length,
      };
      obj_handle_t encoder = 0;
      switch (op->kind) {
      case VM_ENCODE_OP_SIGNAL_EVENT:
        [cb encodeSignalEvent:(id<MTLSharedEvent>)op->info value:op->cmd_head];
        op->status = VM_ENCODE_OP_DONE;
        done++;
        continue;
      case VM_ENCODE_OP_WAIT_EVENT:
        [cb encodeWaitForEvent:(id<MTLSharedEvent>)op->info value:op->cmd_head];
        op->status = VM_ENCODE_OP_DONE;
        done++;
        continue;
      case VM_ENCODE_OP_COMPUTE: {
        struct unixcall_generic_obj_uint64_obj_ret create = {
            .handle = params->cmdbuf, .arg = op->flags & VM_ENCODE_OP_CONCURRENT};
        _MTLCommandBuffer_computeCommandEncoder(&create);
        if ((encoder = create.ret))
          finish_pass(encoder, &one, _MTLComputeCommandEncoder_encodeCommands);
        break;
      }
      case VM_ENCODE_OP_RENDER: {
        struct unixcall_generic_obj_uint64_obj_ret create = {.handle = params->cmdbuf, .arg = op->info};
        _MTLCommandBuffer_renderCommandEncoder(&create);
        if ((encoder = create.ret))
          finish_pass(encoder, &one, _MTLRenderCommandEncoder_encodeCommands);
        break;
      }
      case VM_ENCODE_OP_BLIT: {
        struct unixcall_generic_obj_obj_ret create = {.handle = params->cmdbuf};
        _MTLCommandBuffer_blitCommandEncoder(&create);
        if ((encoder = create.ret))
          finish_pass(encoder, &one, _MTLBlitCommandEncoder_encodeCommands);
        break;
      }
      default:
        op->status = VM_ENCODE_OP_FAILED;
        failed++;
        continue;
      }
      if (encoder) {
        op->status = VM_ENCODE_OP_DONE;
        done++;
        continue;
      }
      op->status = encode_fence_standin(cb, op) ? VM_ENCODE_OP_STANDIN : VM_ENCODE_OP_FAILED;
      failed++;
    }
  }
  params->done = done;
  params->failed = failed;
  return STATUS_SUCCESS;
}

static NTSTATUS
_VM_EncodePasses(void *obj) {
  return profiled_pass(encode_passes, obj);
}

/*
 * Definition from cache.c
 */

NTSTATUS _CacheReader_alloc_init(void *obj);
NTSTATUS _CacheReader_get(void *obj);
NTSTATUS _CacheWriter_alloc_init(void *obj);
NTSTATUS _CacheWriter_set(void *obj);
NTSTATUS _WMTSetMetalShaderCachePath(void *obj);

extern NTSTATUS _MSC_Compile(void *args);
extern NTSTATUS _MSC_CompileGeometry(void *args);
extern NTSTATUS _MSC_Free(void *args);
extern NTSTATUS _VM_GpuResourceID(void *args);
extern NTSTATUS _VM_NewRenderPipelineWithVertex(void *args);
extern NTSTATUS _VM_FX_Call(void *args);
extern NTSTATUS _VM_ResidencyBytes(void *args);
extern NTSTATUS _VM_FrameProfileEnable(void *args);
extern NTSTATUS _VM_FrameProfileTake(void *args);
extern NTSTATUS _VM_RtCaps(void *args);
extern NTSTATUS _VM_RtPrepare(void *args);
extern NTSTATUS _VM_EncodeAccelerationStructurePass(void *args);
extern NTSTATUS _VM_RemapPages(void *args);
extern NTSTATUS _VM_PoolHeapNew(void *args);

const void *__wine_unix_call_funcs[] = {
    &_NSObject_retain,
    &_NSObject_release,
    &_NSArray_object,
    &_NSArray_count,
    &_MTLCopyAllDevices,
    &_MTLDevice_recommendedMaxWorkingSetSize,
    &_MTLDevice_currentAllocatedSize,
    &_MTLDevice_name,
    &_NSString_getCString,
    &_MTLDevice_newCommandQueue,
    &_NSAutoreleasePool_alloc_init,
    &_MTLCommandQueue_commandBuffer,
    &_MTLCommandBuffer_commit,
    &_MTLCommandBuffer_waitUntilCompleted,
    &_MTLCommandBuffer_status,
    &_MTLDevice_newSharedEvent,
    &_MTLSharedEvent_signaledValue,
    &_MTLCommandBuffer_encodeSignalEvent,
    &_MTLDevice_newBuffer,
    &_MTLDevice_newSamplerState,
    &_MTLDevice_newDepthStencilState,
    &_MTLDevice_newTexture,
    &_MTLBuffer_newTexture,
    &_MTLTexture_newTextureView,
    &_MTLDevice_minimumLinearTextureAlignmentForPixelFormat,
    &_MTLDevice_newLibrary,
    &_MTLLibrary_newFunction,
    &_NSString_lengthOfBytesUsingEncoding,
    &_NSObject_description,
    &_MTLDevice_newComputePipelineState,
    &_MTLCommandBuffer_blitCommandEncoder,
    &_MTLCommandBuffer_computeCommandEncoder,
    &_MTLCommandBuffer_renderCommandEncoder,
    &_MTLCommandEncoder_endEncoding,
    &_MTLDevice_newRenderPipelineState,
    &_MTLDevice_newMeshRenderPipelineState,
    &_MTLBlitCommandEncoder_encodeCommands,
    &_MTLComputeCommandEncoder_encodeCommands,
    &_MTLRenderCommandEncoder_encodeCommands,
    &_MTLTexture_pixelFormat,
    &_MTLTexture_width,
    &_MTLTexture_height,
    &_MTLTexture_depth,
    &_MTLTexture_arrayLength,
    &_MTLTexture_mipmapLevelCount,
    &_MTLTexture_replaceRegion,
    &_MTLBuffer_didModifyRange,
    &_MTLCommandBuffer_presentDrawable,
    &_MTLCommandBuffer_presentDrawableAfterMinimumDuration,
    &_MTLDevice_supportsFamily,
    &_MTLDevice_supportsBCTextureCompression,
    &_MTLDevice_supportsTextureSampleCount,
    &_MTLDevice_hasUnifiedMemory,
    &_MTLCaptureManager_sharedCaptureManager,
    &_MTLCaptureManager_startCapture,
    &_MTLCaptureManager_stopCapture,
    &_MTLDevice_newTemporalScaler,
    &_MTLDevice_newSpatialScaler,
    &_MTLCommandBuffer_encodeTemporalScale,
    &_MTLCommandBuffer_encodeSpatialScale,
    &_NSString_string,
    &_NSString_alloc_init,
    &_DeveloperHUDProperties_instance,
    &_DeveloperHUDProperties_addLabel,
    &_DeveloperHUDProperties_updateLabel,
    &_DeveloperHUDProperties_remove,
    &_MetalDrawable_texture,
    &_MetalLayer_nextDrawable,
    &_MTLDevice_supportsFXSpatialScaler,
    &_MTLDevice_supportsFXTemporalScaler,
    &_MetalLayer_setProps,
    &_MetalLayer_getProps,
    &_CreateMetalViewFromHWND,
    &_ReleaseMetalView,
    &thunk_SM50Initialize,
    &thunk_SM50Destroy,
    &thunk_SM50Compile,
    &thunk_SM50GetCompiledBitcode,
    &thunk_SM50DestroyBitcode,
    &thunk_SM50GetErrorMessage,
    &thunk_SM50FreeError,
    &thunk_SM50CompileGeometryPipelineVertex,
    &thunk_SM50CompileGeometryPipelineGeometry,
    NULL,
    &thunk_SM50CompileTessellationPipelineHull,
    &thunk_SM50CompileTessellationPipelineDomain,
    &_MTLCommandEncoder_setLabel,
    &_MTLDevice_setShouldMaximizeConcurrentCompilation,
    &thunk_SM50GetArgumentsInfo,
    &_MTLCommandBuffer_error,
    &_MTLCommandBuffer_logs,
    &_MTLLogContainer_enumerate,
    &_CGColorSpace_checkColorSpaceSupported,
    &_MetalLayer_setColorSpace,
    &_WMTGetPrimaryDisplayId,
    &_WMTGetSecondaryDisplayId,
    &_WMTGetDisplayDescription,
    &_MetalLayer_getEDRValue,
    &_MTLLibrary_newFunctionWithConstants,
    &_WMTQueryDisplaySetting,
    &_WMTUpdateDisplaySetting,
    &_WMTQueryDisplaySettingForLayer,
    &_MTLCommandBuffer_encodeWaitForEvent,
    &_MTLSharedEvent_signalValue,
    &_MTLSharedEvent_setWin32EventAtValue,
    &_MTLDevice_newFence,
    &_MTLDevice_newEvent,
    &_MTLBuffer_updateContents,
    &_SharedEventListener_create,
    &_SharedEventListener_start,
    &_SharedEventListener_destroy,
    &_WMTGetOSVersion,
    &_MTLDevice_newBinaryArchive,
    &_MTLBinaryArchive_serialize,
    &_DispatchData_alloc_init,
    &_CacheReader_alloc_init,
    &_CacheReader_get,
    &_CacheWriter_alloc_init,
    &_CacheWriter_set,
    &_WMTSetMetalShaderCachePath,
    &_MTLDevice_newSharedTexture,
    &_WMTBootstrapRegister,
    &_WMTBootstrapLookUp,
    &_MTLSharedEvent_createMachPort,
    &_MTLDevice_newSharedEventWithMachPort,
    &_MTLDevice_registryID,
    &_MTLSharedEvent_waitUntilSignaledValue,
    &_MTLCounterSampleBuffer_newTimestampBuffer,
    &_MTLCounterSampleBuffer_resolveCounterRange,
    &_MTLCommandBuffer_blitCommandEncoderWithSampleBuffers,
    &_MTLCommandBuffer_property,
    &_MTLDevice_newTileRenderPipelineState,
    &_MTLDevice_newResidencySet,
    &_MTLResidencySet_addAllocations,
    &_MTLResidencySet_removeAllocations,
    &_MTLResidencySet_removeAllAllocations,
    &_MTLResidencySet_commit,
    &_MTLCommandQueue_addResidencySet,
    &_MTLDevice_newHeap,
    &_MTLDevice_heapBufferSizeAndAlign,
    &_MTLDevice_heapTextureSizeAndAlign,
    &_MTLHeap_newBuffer,
    &_MTLHeap_newTexture,
    &_MTLDevice_newIndirectCommandBuffer,
    &_MTLDevice_newLibraryWithSource,
    &_MTLTexture_getBytes,
    /* victorymetal additions (msc.h) */
    &_MSC_Compile,
    &_MSC_Free,
    &_VM_GpuResourceID,
    &_VM_NewRenderPipelineWithVertex,
    [VM_FX_UNIX_CALL] = &_VM_FX_Call,
    [VM_UNIX_RESIDENCY_BYTES] = &_VM_ResidencyBytes,
    [VM_UNIX_SHADER_HUD] = &_VM_SetShaderHud,
    [MSC_UNIX_COMPILE_GEOMETRY] = &_MSC_CompileGeometry,
    [VM_UNIX_RENDER_PIPELINE_GEOMETRY] = &_VM_NewGeometryPipeline,
    [VM_UNIX_PUBLISH_ARCHIVE_EXCLUSIVE] = &_VM_PublishArchiveExclusive,
    [VM_UNIX_FRAME_PROFILE_ENABLE] = &_VM_FrameProfileEnable,
    [VM_UNIX_FRAME_PROFILE_TAKE] = &_VM_FrameProfileTake,
    [VM_UNIX_ENCODE_COMPUTE_PASS] = &_VM_EncodeComputePass,
    [VM_UNIX_ENCODE_RENDER_PASS] = &_VM_EncodeRenderPass,
    [VM_UNIX_ENCODE_BLIT_PASS] = &_VM_EncodeBlitPass,
    [VM_UNIX_HEAP_MAX_AVAILABLE_SIZE] = &_MTLHeap_maxAvailableSizeWithAlignment,
    [VM_UNIX_HEAP_USED_SIZE] = &_MTLHeap_usedSize,
    [VM_UNIX_ENCODE_PASSES] = &_VM_EncodePasses,
    [VM_UNIX_HEAP_NEW_TEXTURE_FIT] = &_VM_HeapNewTextureFit,
    [VM_UNIX_RT_CAPS] = &_VM_RtCaps,
    [VM_UNIX_RT_PREPARE] = &_VM_RtPrepare,
    [VM_UNIX_ENCODE_ACCEL_PASS] = &_VM_EncodeAccelerationStructurePass,
    [VM_UNIX_HOST_MEMORY] = &_VM_HostMemory,
    [VM_UNIX_POOL_HEAP_NEW] = &_VM_PoolHeapNew,
    [VM_UNIX_GPU_PROFILE] = &_VM_GpuProfile,
    [VM_UNIX_REMAP_PAGES] = &_VM_RemapPages,
    [VM_UNIX_THREAD_QOS] = &_VM_ThreadQos,
    [VM_UNIX_THREAD_COUNTS] = &_VM_ThreadCounts,
    [VM_UNIX_NEW_COMPUTE_PSO_TG_CAP] = &_VM_NewComputePipelineTgCap,
    [VM_UNIX_NEW_MESH_PSO_TG_CAP] = &_VM_NewMeshPipelineTgCap,
};

#ifndef DXMT_NATIVE
const void *__wine_unix_call_wow64_funcs[] = {
    &_NSObject_retain,
    &_NSObject_release,
    &_NSArray_object,
    &_NSArray_count,
    &_MTLCopyAllDevices,
    &_MTLDevice_recommendedMaxWorkingSetSize,
    &_MTLDevice_currentAllocatedSize,
    &_MTLDevice_name,
    &_NSString_getCString,
    &_MTLDevice_newCommandQueue,
    &_NSAutoreleasePool_alloc_init,
    &_MTLCommandQueue_commandBuffer,
    &_MTLCommandBuffer_commit,
    &_MTLCommandBuffer_waitUntilCompleted,
    &_MTLCommandBuffer_status,
    &_MTLDevice_newSharedEvent,
    &_MTLSharedEvent_signaledValue,
    &_MTLCommandBuffer_encodeSignalEvent,
    &_MTLDevice_newBuffer,
    &_MTLDevice_newSamplerState,
    &_MTLDevice_newDepthStencilState,
    &_MTLDevice_newTexture,
    &_MTLBuffer_newTexture,
    &_MTLTexture_newTextureView,
    &_MTLDevice_minimumLinearTextureAlignmentForPixelFormat,
    &_MTLDevice_newLibrary,
    &_MTLLibrary_newFunction,
    &_NSString_lengthOfBytesUsingEncoding,
    &_NSObject_description,
    &_MTLDevice_newComputePipelineState,
    &_MTLCommandBuffer_blitCommandEncoder,
    &_MTLCommandBuffer_computeCommandEncoder,
    &_MTLCommandBuffer_renderCommandEncoder,
    &_MTLCommandEncoder_endEncoding,
    &_MTLDevice_newRenderPipelineState,
    &_MTLDevice_newMeshRenderPipelineState,
    &_MTLBlitCommandEncoder_encodeCommands,
    &_MTLComputeCommandEncoder_encodeCommands,
    &_MTLRenderCommandEncoder_encodeCommands,
    &_MTLTexture_pixelFormat,
    &_MTLTexture_width,
    &_MTLTexture_height,
    &_MTLTexture_depth,
    &_MTLTexture_arrayLength,
    &_MTLTexture_mipmapLevelCount,
    &_MTLTexture_replaceRegion,
    &_MTLBuffer_didModifyRange,
    &_MTLCommandBuffer_presentDrawable,
    &_MTLCommandBuffer_presentDrawableAfterMinimumDuration,
    &_MTLDevice_supportsFamily,
    &_MTLDevice_supportsBCTextureCompression,
    &_MTLDevice_supportsTextureSampleCount,
    &_MTLDevice_hasUnifiedMemory,
    &_MTLCaptureManager_sharedCaptureManager,
    &_MTLCaptureManager_startCapture,
    &_MTLCaptureManager_stopCapture,
    &_MTLDevice_newTemporalScaler,
    &_MTLDevice_newSpatialScaler,
    &_MTLCommandBuffer_encodeTemporalScale,
    &_MTLCommandBuffer_encodeSpatialScale,
    &_NSString_string,
    &_NSString_alloc_init,
    &_DeveloperHUDProperties_instance,
    &_DeveloperHUDProperties_addLabel,
    &_DeveloperHUDProperties_updateLabel,
    &_DeveloperHUDProperties_remove,
    &_MetalDrawable_texture,
    &_MetalLayer_nextDrawable,
    &_MTLDevice_supportsFXSpatialScaler,
    &_MTLDevice_supportsFXTemporalScaler,
    &_MetalLayer_setProps,
    &_MetalLayer_getProps,
    &_CreateMetalViewFromHWND,
    &_ReleaseMetalView,
    &thunk32_SM50Initialize,
    &thunk_SM50Destroy,
    &thunk32_SM50Compile,
    &thunk32_SM50GetCompiledBitcode,
    &thunk_SM50DestroyBitcode,
    &thunk32_SM50GetErrorMessage,
    &thunk_SM50FreeError,
    &thunk32_SM50CompileGeometryPipelineVertex,
    &thunk32_SM50CompileGeometryPipelineGeometry,
    NULL,
    &thunk32_SM50CompileTessellationPipelineHull,
    &thunk32_SM50CompileTessellationPipelineDomain,
    &_MTLCommandEncoder_setLabel,
    &_MTLDevice_setShouldMaximizeConcurrentCompilation,
    &thunk32_SM50GetArgumentsInfo,
    &_MTLCommandBuffer_error,
    &_MTLCommandBuffer_logs,
    &_MTLLogContainer_enumerate,
    &_CGColorSpace_checkColorSpaceSupported,
    &_MetalLayer_setColorSpace,
    &_WMTGetPrimaryDisplayId,
    &_WMTGetSecondaryDisplayId,
    &_WMTGetDisplayDescription,
    &_MetalLayer_getEDRValue,
    &_MTLLibrary_newFunctionWithConstants,
    &_WMTQueryDisplaySetting,
    &_WMTUpdateDisplaySetting,
    &_WMTQueryDisplaySettingForLayer,
    &_MTLCommandBuffer_encodeWaitForEvent,
    &_MTLSharedEvent_signalValue,
    &_MTLSharedEvent_setWin32EventAtValue,
    &_MTLDevice_newFence,
    &_MTLDevice_newEvent,
    &_MTLBuffer_updateContents,
    &_SharedEventListener_create,
    &_SharedEventListener_start,
    &_SharedEventListener_destroy,
    &_WMTGetOSVersion,
    &_MTLDevice_newBinaryArchive,
    &_MTLBinaryArchive_serialize,
    &_DispatchData_alloc_init,
    &_CacheReader_alloc_init,
    &_CacheReader_get,
    &_CacheWriter_alloc_init,
    &_CacheWriter_set,
    &_WMTSetMetalShaderCachePath,
    &_MTLDevice_newSharedTexture,
    &_WMTBootstrapRegister,
    &_WMTBootstrapLookUp,
    &_MTLSharedEvent_createMachPort,
    &_MTLDevice_newSharedEventWithMachPort,
    &_MTLDevice_registryID,
    &_MTLSharedEvent_waitUntilSignaledValue,
    &_MTLCounterSampleBuffer_newTimestampBuffer,
    &_MTLCounterSampleBuffer_resolveCounterRange,
    &_MTLCommandBuffer_blitCommandEncoderWithSampleBuffers,
    &_MTLCommandBuffer_property,
    &_MTLDevice_newTileRenderPipelineState,
    &_MTLDevice_newResidencySet,
    &_MTLResidencySet_addAllocations,
    &_MTLResidencySet_removeAllocations,
    &_MTLResidencySet_removeAllAllocations,
    &_MTLResidencySet_commit,
    &_MTLCommandQueue_addResidencySet,
    &_MTLDevice_newHeap,
    &_MTLDevice_heapBufferSizeAndAlign,
    &_MTLDevice_heapTextureSizeAndAlign,
    &_MTLHeap_newBuffer,
    &_MTLHeap_newTexture,
    &_MTLDevice_newIndirectCommandBuffer,
    &_MTLDevice_newLibraryWithSource,
    &_MTLTexture_getBytes,
    &_MSC_Compile,
    &_MSC_Free,
    &_VM_GpuResourceID,
    &_VM_NewRenderPipelineWithVertex,
    [VM_FX_UNIX_CALL] = &_VM_FX_Call,
    [VM_UNIX_RESIDENCY_BYTES] = &_VM_ResidencyBytes,
    [VM_UNIX_SHADER_HUD] = &_VM_SetShaderHud,
    [MSC_UNIX_COMPILE_GEOMETRY] = &_MSC_CompileGeometry,
    [VM_UNIX_RENDER_PIPELINE_GEOMETRY] = &_VM_NewGeometryPipeline,
    [VM_UNIX_PUBLISH_ARCHIVE_EXCLUSIVE] = &_VM_PublishArchiveExclusive,
    [VM_UNIX_FRAME_PROFILE_ENABLE] = &_VM_FrameProfileEnable,
    [VM_UNIX_FRAME_PROFILE_TAKE] = &_VM_FrameProfileTake,
    [VM_UNIX_ENCODE_COMPUTE_PASS] = &_VM_EncodeComputePass,
    [VM_UNIX_ENCODE_RENDER_PASS] = &_VM_EncodeRenderPass,
    [VM_UNIX_ENCODE_BLIT_PASS] = &_VM_EncodeBlitPass,
    [VM_UNIX_HEAP_MAX_AVAILABLE_SIZE] = &_MTLHeap_maxAvailableSizeWithAlignment,
    [VM_UNIX_HEAP_USED_SIZE] = &_MTLHeap_usedSize,
    [VM_UNIX_ENCODE_PASSES] = &_VM_EncodePasses,
    [VM_UNIX_HEAP_NEW_TEXTURE_FIT] = &_VM_HeapNewTextureFit,
    [VM_UNIX_RT_CAPS] = &_VM_RtCaps,
    [VM_UNIX_RT_PREPARE] = &_VM_RtPrepare,
    [VM_UNIX_ENCODE_ACCEL_PASS] = &_VM_EncodeAccelerationStructurePass,
    [VM_UNIX_HOST_MEMORY] = &_VM_HostMemory,
    [VM_UNIX_POOL_HEAP_NEW] = &_VM_PoolHeapNew,
    [VM_UNIX_GPU_PROFILE] = &_VM_GpuProfile,
    [VM_UNIX_REMAP_PAGES] = &_VM_RemapPages,
    [VM_UNIX_THREAD_QOS] = &_VM_ThreadQos,
    [VM_UNIX_THREAD_COUNTS] = &_VM_ThreadCounts,
    [VM_UNIX_NEW_COMPUTE_PSO_TG_CAP] = &_VM_NewComputePipelineTgCap,
    [VM_UNIX_NEW_MESH_PSO_TG_CAP] = &_VM_NewMeshPipelineTgCap,
};
#endif
