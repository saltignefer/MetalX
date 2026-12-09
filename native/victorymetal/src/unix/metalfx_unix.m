#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <MetalFX/MTL4FXFrameInterpolator.h>

#include <math.h>

#include "../metalfx.h"

static BOOL valid_images(const struct vm_fx_images *images) {
  return images->input_width && images->input_height && images->output_width &&
         images->output_height && images->color_format && images->output_format;
}

static BOOL matches_texture(id<MTLTexture> texture, id<MTLDevice> device,
                            MTLPixelFormat format, MTLTextureUsage usage,
                            NSUInteger width, NSUInteger height) {
  return texture && texture.device == device && texture.textureType == MTLTextureType2D &&
         texture.pixelFormat == format && texture.width == width && texture.height == height &&
         (texture.usage & usage) == usage;
}

static BOOL fits_content(uint32_t width, uint32_t height, NSUInteger max_width,
                         NSUInteger max_height) {
  return width && height && width <= max_width && height <= max_height;
}

static uint64_t create_temporal(uint64_t device, const struct vm_fx_temporal_desc *config,
                                BOOL dynamic_content) {
  if (@available(macOS 13.0, *)) {
    id<MTLDevice> gpu = (id<MTLDevice>)device;
    if (!gpu || !config || !valid_images(&config->images) ||
        ![MTLFXTemporalScalerDescriptor supportsDevice:gpu] ||
        (config->exposure_format && config->exposure_format != MTLPixelFormatR16Float))
      return 0;

    @autoreleasepool {
      MTLFXTemporalScalerDescriptor *desc = [[[MTLFXTemporalScalerDescriptor alloc] init] autorelease];
      desc.inputWidth = config->images.input_width;
      desc.inputHeight = config->images.input_height;
      desc.outputWidth = config->images.output_width;
      desc.outputHeight = config->images.output_height;
      desc.colorTextureFormat = config->images.color_format;
      desc.outputTextureFormat = config->images.output_format;
      desc.depthTextureFormat = config->depth_format;
      desc.motionTextureFormat = config->motion_format;
      desc.autoExposureEnabled = !config->exposure_format;
      if (@available(macOS 14.0, *)) {
        desc.inputContentPropertiesEnabled = dynamic_content;
        if (dynamic_content) {
          desc.inputContentMinScale = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:gpu];
          desc.inputContentMaxScale = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:gpu];
        }
      }
      if (@available(macOS 14.4, *)) {
        desc.reactiveMaskTextureEnabled = config->reactive_format != 0;
        desc.reactiveMaskTextureFormat = config->reactive_format;
      } else if (config->reactive_format) {
        return 0;
      }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
      if (@available(macOS 27.0, *)) {
        desc.outputResolutionMotionVectorsEnabled = config->output_resolution_motion;
        desc.jitteredMotionVectorsEnabled = config->jittered_motion;
      } else
#endif
      if (config->output_resolution_motion || config->jittered_motion) {
        return 0;
      }
      return (uint64_t)[desc newTemporalScalerWithDevice:gpu];
    }
  }
  return 0;
}

uint64_t VM_FX_CreateTemporal(uint64_t device, const struct vm_fx_temporal_desc *config) {
  return create_temporal(device, config, YES);
}

uint64_t VM_FX_CreateTemporal2(uint64_t device, const struct vm_fx_temporal_desc2 *config) {
  return config ? create_temporal(device, &config->base, config->dynamic_content != 0) : 0;
}

uint64_t VM_FX_CreateSpatial(uint64_t device, const struct vm_fx_spatial_desc *config) {
  if (@available(macOS 13.0, *)) {
    id<MTLDevice> gpu = (id<MTLDevice>)device;
    if (!gpu || !config || !valid_images(&config->images) ||
        ![MTLFXSpatialScalerDescriptor supportsDevice:gpu] || config->color_mode > VM_FX_HDR)
      return 0;

    @autoreleasepool {
      MTLFXSpatialScalerDescriptor *desc = [[[MTLFXSpatialScalerDescriptor alloc] init] autorelease];
      desc.inputWidth = config->images.input_width;
      desc.inputHeight = config->images.input_height;
      desc.outputWidth = config->images.output_width;
      desc.outputHeight = config->images.output_height;
      desc.colorTextureFormat = config->images.color_format;
      desc.outputTextureFormat = config->images.output_format;
      desc.colorProcessingMode = config->color_mode;
      return (uint64_t)[desc newSpatialScalerWithDevice:gpu];
    }
  }
  return 0;
}

uint64_t VM_FX_CreateInterpolator(uint64_t device, const struct vm_fx_interpolator_desc *config) {
  if (@available(macOS 26.0, *)) {
    id<MTLDevice> gpu = (id<MTLDevice>)device;
    if (!gpu || !config || !valid_images(&config->images))
      return 0;

    @autoreleasepool {
      MTLFXFrameInterpolatorDescriptor *desc = [[[MTLFXFrameInterpolatorDescriptor alloc] init] autorelease];
      desc.inputWidth = config->images.input_width;
      desc.inputHeight = config->images.input_height;
      desc.outputWidth = config->images.output_width;
      desc.outputHeight = config->images.output_height;
      desc.colorTextureFormat = config->images.color_format;
      desc.outputTextureFormat = config->images.output_format;
      desc.depthTextureFormat = config->depth_format;
      desc.motionTextureFormat = config->motion_format;
      desc.uiTextureFormat = config->ui_format;
      desc.scaler = (id<MTLFXFrameInterpolatableScaler>)config->scaler;
      if (config->compiler) {
        if (![MTLFXFrameInterpolatorDescriptor supportsMetal4FX:gpu])
          return 0;
        return (uint64_t)[desc newFrameInterpolatorWithDevice:gpu
                                                   compiler:(id<MTL4Compiler>)config->compiler];
      }
      if (![MTLFXFrameInterpolatorDescriptor supportsDevice:gpu])
        return 0;
      return (uint64_t)[desc newFrameInterpolatorWithDevice:gpu];
    }
  }
  return 0;
}

uint32_t VM_FX_EncodeTemporal(uint64_t scaler, uint64_t command_buffer,
                              const struct vm_fx_temporal_frame *frame) {
  if (@available(macOS 13.0, *)) {
    if (!scaler || !frame)
      return 0;

    id<MTLFXTemporalScaler> fx = (id<MTLFXTemporalScaler>)scaler;
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)command_buffer;
    id<MTLTexture> color = (id<MTLTexture>)frame->color;
    id<MTLDevice> gpu = cb ? cb.device : color.device;
    id<MTLTexture> output = (id<MTLTexture>)frame->output;
    id<MTLTexture> depth = (id<MTLTexture>)frame->depth;
    id<MTLTexture> motion = (id<MTLTexture>)frame->motion;
    id<MTLTexture> exposure = (id<MTLTexture>)frame->exposure;
    id<MTLTexture> reactive = (id<MTLTexture>)frame->reactive;
    NSUInteger motion_width = fx.inputWidth, motion_height = fx.inputHeight;
    if (@available(macOS 27.0, *)) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
      // The descriptor has no matching getter on the effect. MetalFX checks
      // that the dimensions match the mode used at creation.
      if (motion.width == fx.outputWidth && motion.height == fx.outputHeight) {
        motion_width = fx.outputWidth;
        motion_height = fx.outputHeight;
      }
#endif
    }
    if (!fits_content(frame->content_width, frame->content_height, fx.inputWidth, fx.inputHeight) ||
        !matches_texture(color, gpu, fx.colorTextureFormat, fx.colorTextureUsage, fx.inputWidth, fx.inputHeight) ||
        !matches_texture(depth, gpu, fx.depthTextureFormat, fx.depthTextureUsage, fx.inputWidth, fx.inputHeight) ||
        !matches_texture(motion, gpu, fx.motionTextureFormat, fx.motionTextureUsage, motion_width, motion_height) ||
        !matches_texture(output, gpu, fx.outputTextureFormat, fx.outputTextureUsage, fx.outputWidth, fx.outputHeight) ||
        color == output || output.storageMode != MTLStorageModePrivate ||
        (exposure && !matches_texture(exposure, gpu, MTLPixelFormatR16Float, MTLTextureUsageShaderRead, 1, 1)) ||
        !isfinite(frame->pre_exposure) || frame->pre_exposure <= 0)
      return 0;

    // The whole input is always valid content; a part of it needs a scaler
    // made for dynamic content, whose scale range covers it.
    BOOL whole = frame->content_width == fx.inputWidth && frame->content_height == fx.inputHeight;
    if (@available(macOS 14.0, *)) {
      float scale_x = (float)fx.outputWidth / frame->content_width;
      float scale_y = (float)fx.outputHeight / frame->content_height;
      if (!whole && (scale_x < fx.inputContentMinScale || scale_x > fx.inputContentMaxScale ||
                     scale_y < fx.inputContentMinScale || scale_y > fx.inputContentMaxScale))
        return 0;
    } else if (!whole) {
      return 0;
    }
    if (@available(macOS 14.4, *)) {
      MTLPixelFormat format = fx.reactiveMaskTextureFormat;
      MTLTextureUsage usage = MTLTextureUsageShaderRead;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
      if (@available(macOS 27.0, *))
        usage = fx.reactiveMaskTextureUsage;
#endif
      if (format ? !matches_texture(reactive, gpu, format, usage, fx.inputWidth, fx.inputHeight) : reactive != nil)
        return 0;
    } else if (reactive) {
      return 0;
    }

    if (!cb)
      return 1; // Validate without changing the effect or recording work.

    @autoreleasepool {
      fx.colorTexture = color;
      fx.depthTexture = depth;
      fx.motionTexture = motion;
      fx.exposureTexture = exposure;
      if (@available(macOS 14.4, *))
        fx.reactiveMaskTexture = reactive;
      fx.outputTexture = output;
      fx.inputContentWidth = frame->content_width;
      fx.inputContentHeight = frame->content_height;
      fx.jitterOffsetX = frame->jitter_x;
      fx.jitterOffsetY = frame->jitter_y;
      fx.motionVectorScaleX = frame->motion_scale_x;
      fx.motionVectorScaleY = frame->motion_scale_y;
      fx.preExposure = frame->pre_exposure;
      fx.depthReversed = frame->depth_reversed;
      fx.reset = frame->reset;
      [fx encodeToCommandBuffer:cb];
    }
    return 1;
  }
  return 0;
}

uint32_t VM_FX_EncodeSpatial(uint64_t scaler, uint64_t command_buffer,
                             const struct vm_fx_spatial_frame *frame) {
  if (@available(macOS 13.0, *)) {
    if (!scaler || !frame)
      return 0;

    id<MTLFXSpatialScaler> fx = (id<MTLFXSpatialScaler>)scaler;
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)command_buffer;
    id<MTLTexture> color = (id<MTLTexture>)frame->color;
    id<MTLDevice> gpu = cb ? cb.device : color.device;
    id<MTLTexture> output = (id<MTLTexture>)frame->output;
    if (!fits_content(frame->content_width, frame->content_height, fx.inputWidth, fx.inputHeight) ||
        !matches_texture(color, gpu, fx.colorTextureFormat, fx.colorTextureUsage, fx.inputWidth, fx.inputHeight) ||
        !matches_texture(output, gpu, fx.outputTextureFormat, fx.outputTextureUsage, fx.outputWidth, fx.outputHeight) ||
        color == output || output.storageMode != MTLStorageModePrivate)
      return 0;

    if (!cb)
      return 1; // Validate without changing the effect or recording work.

    @autoreleasepool {
      fx.colorTexture = color;
      fx.outputTexture = output;
      fx.inputContentWidth = frame->content_width;
      fx.inputContentHeight = frame->content_height;
      [fx encodeToCommandBuffer:cb];
    }
    return 1;
  }
  return 0;
}

uint32_t VM_FX_EncodeInterpolator(uint64_t interpolator, uint64_t command_buffer,
                                  const struct vm_fx_interpolator_frame *frame) {
  if (@available(macOS 26.0, *)) {
    if (!interpolator || !command_buffer || !frame)
      return 0;

    id<MTLFXFrameInterpolatorBase> fx = (id<MTLFXFrameInterpolatorBase>)interpolator;
    id cb = (id)command_buffer;
    BOOL metal4 = [cb conformsToProtocol:@protocol(MTL4CommandBuffer)];
    if (![fx conformsToProtocol:metal4 ? @protocol(MTL4FXFrameInterpolator) : @protocol(MTLFXFrameInterpolator)])
      return 0;

    id<MTLDevice> gpu = metal4 ? [(id<MTL4CommandBuffer>)cb device] : [(id<MTLCommandBuffer>)cb device];
    id<MTLTexture> color = (id<MTLTexture>)frame->color;
    id<MTLTexture> previous = (id<MTLTexture>)frame->previous_color;
    id<MTLTexture> depth = (id<MTLTexture>)frame->depth;
    id<MTLTexture> motion = (id<MTLTexture>)frame->motion;
    id<MTLTexture> ui = (id<MTLTexture>)frame->ui;
    id<MTLTexture> output = (id<MTLTexture>)frame->output;
    if (!fits_content(frame->content_width, frame->content_height, fx.inputWidth, fx.inputHeight) ||
        !matches_texture(color, gpu, fx.colorTextureFormat, fx.colorTextureUsage, fx.outputWidth, fx.outputHeight) ||
        !matches_texture(previous, gpu, fx.colorTextureFormat, fx.colorTextureUsage, fx.outputWidth, fx.outputHeight) ||
        !matches_texture(depth, gpu, fx.depthTextureFormat, fx.depthTextureUsage, fx.inputWidth, fx.inputHeight) ||
        !matches_texture(motion, gpu, fx.motionTextureFormat, fx.motionTextureUsage, fx.inputWidth, fx.inputHeight) ||
        (ui && !matches_texture(ui, gpu, fx.uiTextureFormat, fx.uiTextureUsage, fx.outputWidth, fx.outputHeight)) ||
        !matches_texture(output, gpu, fx.outputTextureFormat, fx.outputTextureUsage, fx.outputWidth, fx.outputHeight) ||
        color == output || previous == output || ui == output || output.storageMode != MTLStorageModePrivate ||
        !isfinite(frame->delta_time) || frame->delta_time <= 0 ||
        !isfinite(frame->near_plane) || frame->near_plane <= 0 || !(frame->far_plane > frame->near_plane) ||
        !isfinite(frame->field_of_view) || !(frame->field_of_view > 0 && frame->field_of_view < 180) ||
        !isfinite(frame->aspect_ratio) || frame->aspect_ratio <= 0)
      return 0;

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    if (@available(macOS 27.0, *)) {
      fx.contentWidth = frame->content_width;
      fx.contentHeight = frame->content_height;
    } else
#endif
    if (frame->content_width != fx.inputWidth || frame->content_height != fx.inputHeight) {
      return 0;
    }

    @autoreleasepool {
      fx.colorTexture = color;
      fx.prevColorTexture = previous;
      fx.depthTexture = depth;
      fx.motionTexture = motion;
      fx.uiTexture = ui;
      fx.uiTextureComposited = frame->ui_composited;
      fx.outputTexture = output;
      fx.depthReversed = frame->depth_reversed;
      fx.shouldResetHistory = frame->reset;
      fx.jitterOffsetX = frame->jitter_x;
      fx.jitterOffsetY = frame->jitter_y;
      fx.motionVectorScaleX = frame->motion_scale_x;
      fx.motionVectorScaleY = frame->motion_scale_y;
      fx.deltaTime = frame->delta_time;
      fx.nearPlane = frame->near_plane;
      fx.farPlane = frame->far_plane;
      fx.fieldOfView = frame->field_of_view;
      fx.aspectRatio = frame->aspect_ratio;
      if (metal4)
        [(id<MTL4FXFrameInterpolator>)fx encodeToCommandBuffer:cb];
      else
        [(id<MTLFXFrameInterpolator>)fx encodeToCommandBuffer:cb];
    }
    return 1;
  }
  return 0;
}

int _VM_FX_Call(void *args) {
  struct vm_fx_unix_call *call = args;
  const void *params = (const void *)(uintptr_t)call->params;
  switch (call->op) {
    case VM_FX_CREATE_TEMPORAL: call->result = VM_FX_CreateTemporal(call->object, params); break;
    case VM_FX_CREATE_SPATIAL: call->result = VM_FX_CreateSpatial(call->object, params); break;
    case VM_FX_CREATE_INTERPOLATOR: call->result = VM_FX_CreateInterpolator(call->object, params); break;
    case VM_FX_ENCODE_TEMPORAL: call->result = VM_FX_EncodeTemporal(call->object, call->command_buffer, params); break;
    case VM_FX_ENCODE_SPATIAL: call->result = VM_FX_EncodeSpatial(call->object, call->command_buffer, params); break;
    case VM_FX_ENCODE_INTERPOLATOR: call->result = VM_FX_EncodeInterpolator(call->object, call->command_buffer, params); break;
    case VM_FX_CREATE_TEMPORAL2: call->result = VM_FX_CreateTemporal2(call->object, params); break;
    default: return (int)0xC0000001;
  }
  return 0;
}
