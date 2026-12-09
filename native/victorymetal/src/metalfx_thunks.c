#include "wineunixlib.h"
#include "metalfx.h"

static uint64_t call_metal_fx(uint32_t op, uint64_t object, uint64_t command_buffer,
                              const void *params) {
  struct vm_fx_unix_call args = {op, 0, object, command_buffer, (uintptr_t)params, 0};
  return WINE_UNIX_CALL(VM_FX_UNIX_CALL, &args) ? 0 : args.result;
}

uint64_t VM_FX_CreateTemporal(uint64_t device, const struct vm_fx_temporal_desc *desc) {
  return call_metal_fx(VM_FX_CREATE_TEMPORAL, device, 0, desc);
}

uint64_t VM_FX_CreateTemporal2(uint64_t device, const struct vm_fx_temporal_desc2 *desc) {
  return call_metal_fx(VM_FX_CREATE_TEMPORAL2, device, 0, desc);
}

uint64_t VM_FX_CreateSpatial(uint64_t device, const struct vm_fx_spatial_desc *desc) {
  return call_metal_fx(VM_FX_CREATE_SPATIAL, device, 0, desc);
}

uint64_t VM_FX_CreateInterpolator(uint64_t device, const struct vm_fx_interpolator_desc *desc) {
  return call_metal_fx(VM_FX_CREATE_INTERPOLATOR, device, 0, desc);
}

uint32_t VM_FX_EncodeTemporal(uint64_t scaler, uint64_t cb, const struct vm_fx_temporal_frame *frame) {
  return call_metal_fx(VM_FX_ENCODE_TEMPORAL, scaler, cb, frame);
}

uint32_t VM_FX_EncodeSpatial(uint64_t scaler, uint64_t cb, const struct vm_fx_spatial_frame *frame) {
  return call_metal_fx(VM_FX_ENCODE_SPATIAL, scaler, cb, frame);
}

uint32_t VM_FX_EncodeInterpolator(uint64_t interpolator, uint64_t cb,
                                  const struct vm_fx_interpolator_frame *frame) {
  return call_metal_fx(VM_FX_ENCODE_INTERPOLATOR, interpolator, cb, frame);
}
