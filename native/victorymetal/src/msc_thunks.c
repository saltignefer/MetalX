/* victorymetal: PE side of the Metal Shader Converter calls (msc.h). */
#include "wineunixlib.h"
#include "msc.h"

int MSC_Compile(struct msc_compile_params *params) {
  params->ret = -1;
  params->error[0] = 0;
  if (WINE_UNIX_CALL(MSC_UNIX_COMPILE, params))
    return -1;
  return params->ret;
}

void MSC_Free(void *ptr) {
  struct msc_free_params params = {ptr};
  WINE_UNIX_CALL(MSC_UNIX_FREE, &params);
}

int MSC_CompileGeometry(struct msc_geometry_params *params) {
  struct msc_compile_params *compile = params->stage_in.compile;
  compile->ret = -1;
  compile->error[0] = 0;
  if (WINE_UNIX_CALL(MSC_UNIX_COMPILE_GEOMETRY, params))
    return -1;
  return compile->ret;
}

uint64_t VM_GpuResourceID(uint64_t handle) {
  struct vm_resource_id_params params = {handle, 0};
  if (WINE_UNIX_CALL(VM_UNIX_GPU_RESOURCE_ID, &params))
    return 0;
  return params.ret;
}

int VM_ResidencyBytes(uint64_t handle, uint64_t *bytes) {
  struct vm_residency_params params = {handle, 0};
  if (WINE_UNIX_CALL(VM_UNIX_RESIDENCY_BYTES, &params))
    return 0;
  *bytes = params.bytes;
  return 1;
}

uint64_t VM_NewRenderPipelineWithVertex(struct vm_render_pso_params *params) {
  params->ret_pso = 0;
  params->ret_error = 0;
  if (WINE_UNIX_CALL(VM_UNIX_NEW_RENDER_PSO, params))
    return 0;
  return params->ret_pso;
}
