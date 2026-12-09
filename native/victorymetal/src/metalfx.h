/* MetalFX ABI. Object handles are Objective-C pointers in the Wine process.
 * Creation returns a retained object or zero. Encodes return 1 when recorded,
 * 0 when the textures or properties cannot be used by the effect. */
#ifndef VICTORYMETAL_METALFX_H
#define VICTORYMETAL_METALFX_H

#include <stdint.h>

#if defined(__WINE_PE_BUILD)
#define VM_FX_API __declspec(dllexport)
#else
#define VM_FX_API
#endif

struct vm_fx_images {
  uint32_t input_width, input_height, output_width, output_height;
  uint32_t color_format, output_format;
};

struct vm_fx_temporal_desc {
  struct vm_fx_images images;
  uint32_t depth_format, motion_format, reactive_format;
  /* Optional exposure is a 1x1 R16Float texture. Zero selects auto exposure. */
  uint32_t exposure_format;
  uint32_t output_resolution_motion, jittered_motion;
};

/* VM_FX_CreateTemporal2: dynamic_content zero makes a fixed-scale scaler
 * (content is the whole input texture); nonzero accepts a smaller content
 * size, as VM_FX_CreateTemporal always does. */
struct vm_fx_temporal_desc2 {
  struct vm_fx_temporal_desc base;
  uint32_t dynamic_content, reserved;
};

enum vm_fx_color_mode { VM_FX_PERCEPTUAL, VM_FX_LINEAR, VM_FX_HDR };

struct vm_fx_spatial_desc {
  struct vm_fx_images images;
  uint32_t color_mode;
};

struct vm_fx_interpolator_desc {
  /* Input dimensions describe depth and motion, output dimensions describe
   * both color frames, UI and output. */
  struct vm_fx_images images;
  uint32_t depth_format, motion_format, ui_format, reserved;
  uint64_t scaler;
  /* Optional Metal 4 compiler. With one, encode takes an MTL4CommandBuffer
   * and scaler (if supplied) must be compatible with Metal 4. */
  uint64_t compiler;
};

struct vm_fx_temporal_frame {
  uint64_t color, depth, motion, exposure, reactive, output;
  uint32_t content_width, content_height, depth_reversed, reset;
  float jitter_x, jitter_y, motion_scale_x, motion_scale_y, pre_exposure;
  uint32_t reserved;
};

struct vm_fx_spatial_frame {
  uint64_t color, output;
  uint32_t content_width, content_height;
};

struct vm_fx_interpolator_frame {
  uint64_t color, previous_color, depth, motion, ui, output;
  uint32_t content_width, content_height, depth_reversed, reset;
  float jitter_x, jitter_y, motion_scale_x, motion_scale_y;
  float delta_time, near_plane, far_plane, field_of_view, aspect_ratio;
  uint32_t ui_composited;
};

VM_FX_API uint64_t VM_FX_CreateTemporal(uint64_t device, const struct vm_fx_temporal_desc *desc);
VM_FX_API uint64_t VM_FX_CreateTemporal2(uint64_t device, const struct vm_fx_temporal_desc2 *desc);
VM_FX_API uint64_t VM_FX_CreateSpatial(uint64_t device, const struct vm_fx_spatial_desc *desc);
VM_FX_API uint64_t VM_FX_CreateInterpolator(uint64_t device, const struct vm_fx_interpolator_desc *desc);
/* Null command buffer validates temporal and spatial input before interception. */
VM_FX_API uint32_t VM_FX_EncodeTemporal(uint64_t scaler, uint64_t command_buffer, const struct vm_fx_temporal_frame *frame);
VM_FX_API uint32_t VM_FX_EncodeSpatial(uint64_t scaler, uint64_t command_buffer, const struct vm_fx_spatial_frame *frame);
VM_FX_API uint32_t VM_FX_EncodeInterpolator(uint64_t interpolator, uint64_t command_buffer, const struct vm_fx_interpolator_frame *frame);

/* One Wine slot, appended after the shader converter, resource ID, and vertex PSO calls. */
#define VM_FX_UNIX_CALL 150
enum vm_fx_operation {
  VM_FX_CREATE_TEMPORAL, VM_FX_CREATE_SPATIAL, VM_FX_CREATE_INTERPOLATOR,
  VM_FX_ENCODE_TEMPORAL, VM_FX_ENCODE_SPATIAL, VM_FX_ENCODE_INTERPOLATOR,
  VM_FX_CREATE_TEMPORAL2,
};
struct vm_fx_unix_call {
  uint32_t op, reserved;
  uint64_t object, command_buffer, params, result;
};

_Static_assert(sizeof(struct vm_fx_temporal_desc) == 48, "temporal descriptor ABI");
_Static_assert(sizeof(struct vm_fx_temporal_desc2) == 56, "temporal descriptor 2 ABI");
_Static_assert(sizeof(struct vm_fx_spatial_desc) == 28, "spatial descriptor ABI");
_Static_assert(sizeof(struct vm_fx_interpolator_desc) == 56, "interpolator descriptor ABI");
_Static_assert(sizeof(struct vm_fx_temporal_frame) == 88, "temporal frame ABI");
_Static_assert(sizeof(struct vm_fx_spatial_frame) == 24, "spatial frame ABI");
_Static_assert(sizeof(struct vm_fx_interpolator_frame) == 104, "interpolator frame ABI");

#endif
