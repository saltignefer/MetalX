/* victorymetal: PE side of the batched acceleration structure calls (rt.h). */
#include "wineunixlib.h"
#include "rt.h"

int32_t
VM_RtCaps(struct vm_rt_caps_params *params) {
  params->abi_version = 0;
  params->supports_raytracing = 0;
  params->buffer_offset_alignment = 0;
  params->heap_as_alignment = 0;
  params->row_major_instances = 0;
  params->pad = 0;
  if (WINE_UNIX_CALL(VM_UNIX_RT_CAPS, params))
    return 0;
  return params->abi_version != 0;
}

uint32_t
VM_RtPrepare(struct vm_rt_prepare_params *params) {
  struct vm_rt_prepare_item *items = (struct vm_rt_prepare_item *)(uintptr_t)params->items;
  for (uint32_t i = 0; i < params->count; i++) {
    items[i].out_as = 0;
    items[i].out_resource_id = 0;
    items[i].out_size = 0;
    items[i].out_build_scratch = 0;
    items[i].out_refit_scratch = 0;
    items[i].out_heap_size = 0;
  }
  params->made = 0;
  if (WINE_UNIX_CALL(VM_UNIX_RT_PREPARE, params))
    return 0;
  return params->made;
}

uint32_t
VM_EncodeAccelerationStructurePass(struct vm_rt_encode_params *params) {
  params->done = 0;
  if (WINE_UNIX_CALL(VM_UNIX_ENCODE_ACCEL_PASS, params))
    return 0;
  return params->done;
}
