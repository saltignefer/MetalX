/* victorymetal: PE side of the one-call encoder passes (pass.h) and of
 * their GPU profile (gpu_profile.h). */
#include "wineunixlib.h"
#include "pass.h"
#include "gpu_profile.h"

static int32_t
encode_pass(unsigned int code, struct vm_encode_pass_params *params) {
  params->encoder = 0;
  if (WINE_UNIX_CALL(code, params))
    return 0;
  return params->encoder != 0;
}

int32_t
VM_EncodeComputePass(struct vm_encode_pass_params *params) {
  return encode_pass(VM_UNIX_ENCODE_COMPUTE_PASS, params);
}

int32_t
VM_EncodeRenderPass(struct vm_encode_pass_params *params) {
  return encode_pass(VM_UNIX_ENCODE_RENDER_PASS, params);
}

int32_t
VM_EncodeBlitPass(struct vm_encode_pass_params *params) {
  return encode_pass(VM_UNIX_ENCODE_BLIT_PASS, params);
}

uint32_t
VM_EncodePasses(struct vm_encode_passes_params *params) {
  params->done = 0;
  params->failed = 0;
  if (WINE_UNIX_CALL(VM_UNIX_ENCODE_PASSES, params))
    return 0;
  return params->done;
}

int32_t
VM_GpuProfile(struct vm_gpu_profile_params *params) {
  params->ret = 0;
  if (WINE_UNIX_CALL(VM_UNIX_GPU_PROFILE, params))
    return 0;
  return 1;
}
