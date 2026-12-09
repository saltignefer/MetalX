/* From the repository root, build for Apple Silicon:
 * clang -arch arm64 -fblocks -mmacosx-version-min=26.0 \
 *   native/victorymetal/tests/metalfx_smoke.m native/victorymetal/src/unix/metalfx_unix.m \
 *   -framework Metal -framework MetalFX -framework Foundation -o target/metalfx_smoke
 * MTL_DEBUG_LAYER=1 target/metalfx_smoke
 */
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <dispatch/dispatch.h>

#include "../src/metalfx.h"

enum { in_w = 1280, in_h = 720, out_w = 1920, out_h = 1080 };

static void require(BOOL success, NSString *error) {
  if (!success) {
    fprintf(stderr, "%s\n", error.UTF8String);
    exit(1);
  }
}

static id<MTLTexture> texture(id<MTLDevice> device, MTLPixelFormat format,
                             unsigned width, unsigned height, BOOL output) {
  MTLTextureDescriptor *desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                        width:width height:height mipmapped:NO];
  desc.usage = output ? MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                         MTLTextureUsageRenderTarget : MTLTextureUsageShaderRead;
  desc.storageMode = output ? MTLStorageModePrivate : MTLStorageModeShared;
  id<MTLTexture> result = [[device newTextureWithDescriptor:desc] autorelease];
  require(result != nil, @"texture allocation failed");
  return result;
}

static void upload(id<MTLTexture> dst, const void *data, unsigned bytes_per_pixel) {
  [dst replaceRegion:MTLRegionMake2D(0, 0, dst.width, dst.height)
         mipmapLevel:0 withBytes:data bytesPerRow:dst.width * bytes_per_pixel];
}

static id<MTLTexture> color(id<MTLDevice> device, unsigned width, unsigned height,
                            unsigned frame, BOOL ui) {
  id<MTLTexture> result = texture(device, MTLPixelFormatRGBA8Unorm, width, height, NO);
  uint8_t *rgba = calloc((size_t)width * height, 4);
  require(rgba != NULL, @"color fixture allocation failed");
  for (unsigned y = 0; y < height; ++y) {
    for (unsigned x = 0; x < width; ++x) {
      uint8_t *pixel = rgba + ((size_t)y * width + x) * 4;
      if (ui) {
        if (x >= 16 && x < 80 && y >= 16 && y < 80) {
          pixel[1] = 255;
          pixel[3] = 255;
        }
      } else {
        pixel[0] = 40 + (x + frame * 12) % 128;
        pixel[1] = 50 + y % 48;
        pixel[2] = 170 - y % 96;
        pixel[3] = 255;
      }
    }
  }
  upload(result, rgba, 4);
  free(rgba);
  return result;
}

static void submit_and_wait(id<MTLCommandBuffer> cb) {
  [cb commit];
  [cb waitUntilCompleted];
  require(cb.status == MTLCommandBufferStatusCompleted && !cb.error,
          [NSString stringWithFormat:@"GPU command failed: %@", cb.error]);
}

static void measure(id<MTLCommandQueue> queue, id<MTLTexture> output,
                    const char *label, BOOL check_ui) {
  const unsigned row = out_w * 4;
  id<MTLBuffer> buffer = [[queue.device newBufferWithLength:row * out_h
                                                   options:MTLResourceStorageModeShared] autorelease];
  require(buffer != nil, @"readback allocation failed");
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromTexture:output sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(out_w, out_h, 1) toBuffer:buffer destinationOffset:0
      destinationBytesPerRow:row destinationBytesPerImage:row * out_h];
  [blit endEncoding];
  submit_and_wait(cb);

  const uint8_t *rgba = buffer.contents;
  unsigned nonzero = 0, green_ui = 0;
  uint64_t rgb_sum = 0;
  for (unsigned y = 0; y < out_h; ++y) {
    for (unsigned x = 0; x < out_w; ++x) {
      const uint8_t *pixel = rgba + (size_t)y * row + x * 4;
      unsigned sum = pixel[0] + pixel[1] + pixel[2];
      rgb_sum += sum;
      nonzero += sum != 0;
      if (x >= 16 && x < 80 && y >= 16 && y < 80)
        green_ui += pixel[1] >= 240 && pixel[0] <= 16 && pixel[2] <= 16;
    }
  }
  require(nonzero == out_w * out_h, @"readback contains black RGB pixels");
  require(!check_ui || green_ui == 64 * 64, @"frame interpolation lost or changed the UI overlay");
  printf("%s %ux%u nonzero_rgb=%u rgb_sum=%llu overlay_pixels=%u errors=0\n",
         label, out_w, out_h, nonzero, (unsigned long long)rgb_sum, green_ui);
}

static void encode_metal4(id<MTLDevice> device, id<MTL4CommandQueue> queue,
                          uint64_t fx, struct vm_fx_interpolator_frame *frame) {
  id<MTL4CommandAllocator> allocator = [[device newCommandAllocator] autorelease];
  id<MTL4CommandBuffer> cb = [[device newCommandBuffer] autorelease];
  require(queue && allocator && cb, @"Metal 4 command allocation failed");

  [cb beginCommandBufferWithAllocator:allocator];
  require(VM_FX_EncodeInterpolator(fx, (uint64_t)cb, frame), @"Metal 4 interpolator rejected frame");
  [cb endCommandBuffer];

  MTL4CommitOptions *options = [[[MTL4CommitOptions alloc] init] autorelease];
  dispatch_semaphore_t completed = dispatch_semaphore_create(0);
  __block NSError *failure = nil;
  [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
    failure = [feedback.error retain];
    dispatch_semaphore_signal(completed);
  }];
  [queue commit:&cb count:1 options:options];
  require(dispatch_semaphore_wait(completed, dispatch_time(DISPATCH_TIME_NOW, 15 * NSEC_PER_SEC)) == 0,
          @"Metal 4 GPU submission timed out");
  require(!failure, [NSString stringWithFormat:@"Metal 4 command failed: %@", failure]);
  dispatch_release(completed);
}

static void interpolate(id<MTLDevice> device, id<MTLCommandQueue> queue,
                        id<MTLTexture> depth, id<MTLTexture> motion, BOOL metal4,
                        uint64_t temporal, const struct vm_fx_temporal_frame *scale_frame) {
  id<MTLTexture> prev = temporal
      ? texture(device, MTLPixelFormatRGBA8Unorm, out_w, out_h, YES)
      : color(device, out_w, out_h, 0, NO);
  id<MTLTexture> next = temporal
      ? texture(device, MTLPixelFormatRGBA8Unorm, out_w, out_h, YES)
      : color(device, out_w, out_h, 1, NO);
  id<MTLTexture> ui = color(device, out_w, out_h, 0, YES);
  id<MTLTexture> prime = texture(device, MTLPixelFormatRGBA8Unorm, out_w, out_h, YES);
  id<MTLTexture> output = texture(device, MTLPixelFormatRGBA8Unorm, out_w, out_h, YES);
  id<MTL4Compiler> compiler = nil;
  id<MTL4CommandQueue> queue4 = nil;
  id<MTLResidencySet> residency = nil;
  if (metal4) {
    NSError *error = nil;
    compiler = [[device newCompilerWithDescriptor:[[[MTL4CompilerDescriptor alloc] init] autorelease]
                                            error:&error] autorelease];
    require(compiler != nil, [NSString stringWithFormat:@"Metal 4 compiler: %@", error]);
    queue4 = [[device newMTL4CommandQueue] autorelease];
    require(queue4 != nil, @"Metal 4 queue allocation failed");
    residency = [[device newResidencySetWithDescriptor:[[[MTLResidencySetDescriptor alloc] init] autorelease]
                                                error:&error] autorelease];
    require(residency != nil, [NSString stringWithFormat:@"Metal 4 residency set: %@", error]);
    for (id<MTLTexture> item in @[prev, next, ui, depth, motion, prime, output])
      [residency addAllocation:item];
    [residency commit];
    [queue4 addResidencySet:residency];
  }
  struct vm_fx_interpolator_desc config = {
    .images = {in_w, in_h, out_w, out_h, MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm},
    .depth_format = depth.pixelFormat, .motion_format = motion.pixelFormat,
    .ui_format = ui.pixelFormat, .scaler = temporal, .compiler = (uint64_t)compiler,
  };
  uint64_t fx = VM_FX_CreateInterpolator((uint64_t)device, &config);
  require(fx != 0, @"frame interpolator creation failed");
  struct vm_fx_interpolator_frame frame = {
    .color = (uint64_t)prev, .previous_color = (uint64_t)prev, .depth = (uint64_t)depth,
    .motion = (uint64_t)motion, .ui = (uint64_t)ui, .output = (uint64_t)prime,
    .content_width = in_w, .content_height = in_h, .reset = 1,
    .motion_scale_x = 1.0f, .motion_scale_y = 1.0f,
    .delta_time = 1.0f / 60.0f, .near_plane = 0.1f, .far_plane = 100.0f,
    .field_of_view = 60.0f, .aspect_ratio = (float)out_w / out_h,
  };
  for (unsigned i = 0; i < 2; ++i) {
    if (metal4) {
      encode_metal4(device, queue4, fx, &frame);
    } else {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (temporal) {
        struct vm_fx_temporal_frame scale = *scale_frame;
        scale.color = (uint64_t)color(device, in_w, in_h, i, NO);
        scale.output = frame.color;
        scale.reset = frame.reset;
        require(VM_FX_EncodeTemporal(temporal, (uint64_t)cb, &scale), @"linked temporal scaler rejected frame");
      }
      require(VM_FX_EncodeInterpolator(fx, (uint64_t)cb, &frame), @"frame interpolator rejected frame");
      submit_and_wait(cb);
    }
    frame.color = (uint64_t)next;
    frame.output = (uint64_t)output;
    frame.reset = 0;
  }
  const char *label = metal4 ? "MTL4FXFrameInterpolator" :
      temporal ? "MTLFXFrameInterpolator+Temporal" : "MTLFXFrameInterpolator";
  measure(queue, output, label, YES);
  [(id)fx release];
}

int main(void) {
  @autoreleasepool {
    id<MTLDevice> device = [MTLCreateSystemDefaultDevice() autorelease];
    require(device != nil, @"no Metal device");
    id<MTLCommandQueue> queue = [[device newCommandQueue] autorelease];
    require(queue != nil, @"queue allocation failed");
    printf("device=%s input=%ux%u output=%ux%u\n", device.name.UTF8String, in_w, in_h, out_w, out_h);
    id<MTLTexture> src = color(device, in_w, in_h, 0, NO);
    id<MTLTexture> depth = texture(device, MTLPixelFormatR32Float, in_w, in_h, NO);
    id<MTLTexture> motion = texture(device, MTLPixelFormatRG16Float, in_w, in_h, NO);
    id<MTLTexture> reactive = texture(device, MTLPixelFormatR8Unorm, in_w, in_h, NO);
    id<MTLTexture> exposure = texture(device, MTLPixelFormatR16Float, 1, 1, NO);
    const uint16_t half_one = 0x3c00;
    upload(exposure, &half_one, sizeof(half_one));

    float *data = calloc(in_w * in_h, sizeof(float));
    require(data != NULL, @"auxiliary fixture allocation failed");
    upload(motion, data, 4);
    upload(reactive, data, 1);
    for (unsigned i = 0; i < in_w * in_h; ++i)
      data[i] = 0.5f;
    upload(depth, data, sizeof(float));
    free(data);

    struct vm_fx_images images = {
      in_w, in_h, out_w, out_h, MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm
    };
    struct vm_fx_temporal_desc td = {
      .images = images, .depth_format = depth.pixelFormat, .motion_format = motion.pixelFormat,
      .reactive_format = reactive.pixelFormat, .exposure_format = exposure.pixelFormat,
    };
    struct vm_fx_spatial_desc sd = {.images = images, .color_mode = VM_FX_LINEAR};
    uint64_t temporal = VM_FX_CreateTemporal((uint64_t)device, &td);
    uint64_t spatial = VM_FX_CreateSpatial((uint64_t)device, &sd);
    require(temporal && spatial, @"upscaler creation failed");

    id<MTLTexture> temporal_output = texture(device, MTLPixelFormatRGBA8Unorm, out_w, out_h, YES);
    struct vm_fx_temporal_frame tf = {
      .color = (uint64_t)src, .depth = (uint64_t)depth, .motion = (uint64_t)motion,
      .exposure = (uint64_t)exposure, .reactive = (uint64_t)reactive,
      .output = (uint64_t)temporal_output, .content_width = in_w, .content_height = in_h,
      .reset = 1, .motion_scale_x = 1, .motion_scale_y = 1, .pre_exposure = 1,
    };
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    require(VM_FX_EncodeTemporal(temporal, (uint64_t)cb, &tf), @"temporal scaler rejected frame");
    submit_and_wait(cb);
    measure(queue, temporal_output, "MTLFXTemporalScaler", NO);

    id<MTLTexture> spatial_output = texture(device, MTLPixelFormatRGBA8Unorm, out_w, out_h, YES);
    struct vm_fx_spatial_frame sf = {(uint64_t)src, (uint64_t)spatial_output, in_w, in_h};
    cb = [queue commandBuffer];
    require(VM_FX_EncodeSpatial(spatial, (uint64_t)cb, &sf), @"spatial scaler rejected frame");
    submit_and_wait(cb);
    measure(queue, spatial_output, "MTLFXSpatialScaler", NO);

    tf.content_width = 1152;
    tf.content_height = 648;
    cb = [queue commandBuffer];
    require(VM_FX_EncodeTemporal(temporal, (uint64_t)cb, &tf), @"temporal scaler rejected dynamic input");
    submit_and_wait(cb);
    measure(queue, temporal_output, "MTLFXTemporalScaler(dynamic 1152x648)", NO);
    tf.content_width = in_w;
    tf.content_height = in_h;

    struct vm_fx_temporal_desc2 fixed_desc = {.base = td, .dynamic_content = 0};
    uint64_t fixed = VM_FX_CreateTemporal2((uint64_t)device, &fixed_desc);
    require(fixed, @"fixed-scale temporal scaler creation failed");
    cb = [queue commandBuffer];
    require(VM_FX_EncodeTemporal(fixed, (uint64_t)cb, &tf), @"fixed-scale temporal scaler rejected frame");
    submit_and_wait(cb);
    measure(queue, temporal_output, "MTLFXTemporalScaler(fixed scale)", NO);
    [(id)fixed release];

    interpolate(device, queue, depth, motion, NO, 0, NULL);
    interpolate(device, queue, depth, motion, NO, temporal, &tf);
    interpolate(device, queue, depth, motion, YES, 0, NULL);
    [(id)spatial release];
    [(id)temporal release];
  }
  return 0;
}
