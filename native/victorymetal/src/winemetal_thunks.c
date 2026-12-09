#ifdef _WIN32
#define WINEMETAL_API __declspec(dllexport)
#else
#define WINEMETAL_API
#endif

#include "winemetal_thunks.h"
#include "../include/victorymetal/command_buffer.h"
#include <wineunixlib.h>
#include "assert.h"
#include "string.h"

#ifdef NDEBUG
#define UNIX_CALL(code, params) WINE_UNIX_CALL(code, params)
#else
#define UNIX_CALL(code, params)                                                                                        \
  {                                                                                                                    \
    NTSTATUS status = WINE_UNIX_CALL(code, params);                                                                    \
    assert(!status && "unix call failed");                                                                             \
  }
#endif

#define PtrToUInt64(v) ((uint64_t)(uintptr_t)(v))

WINEMETAL_API void
NSObject_retain(obj_handle_t obj) {
  UNIX_CALL(0, &obj);
}

WINEMETAL_API void
NSObject_release(obj_handle_t obj) {
  UNIX_CALL(1, &obj);
}

WINEMETAL_API obj_handle_t
NSArray_object(obj_handle_t array, uint64_t index) {
  struct unixcall_generic_obj_uint64_obj_ret params;
  params.handle = array;
  params.arg = index;
  params.ret = 0;
  UNIX_CALL(2, &params);
  return params.ret;
}

WINEMETAL_API uint64_t
NSArray_count(obj_handle_t array) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = array;
  params.ret = 0;
  UNIX_CALL(3, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
WMTCopyAllDevices() {
  struct unixcall_generic_obj_ret params;
  params.ret = 0;
  UNIX_CALL(4, &params);
  return params.ret;
}

WINEMETAL_API uint64_t
MTLDevice_recommendedMaxWorkingSetSize(obj_handle_t device) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(5, &params);
  return params.ret;
}

WINEMETAL_API uint64_t
MTLDevice_currentAllocatedSize(obj_handle_t device) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(6, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_name(obj_handle_t device) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(7, &params);
  return params.ret;
}

WINEMETAL_API uint32_t
NSString_getCString(obj_handle_t str, char *buffer, uint64_t maxLength, enum WMTStringEncoding encoding) {
  struct unixcall_nsstring_getcstring params;
  params.str = str;
  params.buffer_ptr = PtrToUInt64(buffer);
  params.max_length = maxLength;
  params.encoding = encoding;
  UNIX_CALL(8, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newCommandQueue(obj_handle_t device, uint64_t maxCommandBufferCount) {
  struct unixcall_generic_obj_uint64_obj_ret params;
  params.handle = device;
  params.arg = maxCommandBufferCount;
  params.ret = 0;
  UNIX_CALL(9, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
NSAutoreleasePool_alloc_init() {
  struct unixcall_generic_obj_ret params;
  params.ret = 0;
  UNIX_CALL(10, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLCommandQueue_commandBuffer(obj_handle_t queue) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = queue;
  params.ret = 0;
  UNIX_CALL(11, &params);
  return params.ret;
}

/* Same packet as commandBuffer. The nil legacy receiver lets old unixlibs
 * decline the owned form safely. Success transfers exactly one +1. */
WINEMETAL_API int32_t
VM_NewCommandBuffer(obj_handle_t queue, obj_handle_t *owned) {
  struct unixcall_generic_obj_obj_ret params = {.handle = 0, .ret = queue};
  *owned = 0;
  if (WINE_UNIX_CALL(11, &params) || !params.handle)
    return 0;
  *owned = params.ret;
  return 1;
}

WINEMETAL_API void
MTLCommandBuffer_commit(obj_handle_t cmdbuf) {
  struct unixcall_generic_obj_noret params;
  params.handle = cmdbuf;
  UNIX_CALL(12, &params);
  return;
}

WINEMETAL_API void
MTLCommandBuffer_waitUntilCompleted(obj_handle_t cmdbuf) {
  struct unixcall_generic_obj_noret params;
  params.handle = cmdbuf;
  UNIX_CALL(13, &params);
  return;
}

WINEMETAL_API enum WMTCommandBufferStatus
MTLCommandBuffer_status(obj_handle_t cmdbuf) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = cmdbuf;
  params.ret = 0;
  UNIX_CALL(14, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newSharedEvent(obj_handle_t device) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(15, &params);
  return params.ret;
}

WINEMETAL_API uint64_t
MTLSharedEvent_signaledValue(obj_handle_t event) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = event;
  params.ret = 0;
  UNIX_CALL(16, &params);
  return params.ret;
}

WINEMETAL_API void
MTLCommandBuffer_encodeSignalEvent(obj_handle_t cmdbuf, obj_handle_t event, uint64_t value) {
  struct unixcall_generic_obj_obj_uint64_noret params;
  params.handle = cmdbuf;
  params.arg0 = event;
  params.arg1 = value;
  UNIX_CALL(17, &params);
  return;
}

WINEMETAL_API obj_handle_t
MTLDevice_newBuffer(obj_handle_t device, struct WMTBufferInfo *info) {
  struct unixcall_mtldevice_newbuffer params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(18, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newSamplerState(obj_handle_t device, struct WMTSamplerInfo *info) {
  struct unixcall_mtldevice_newsamplerstate params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(19, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newDepthStencilState(obj_handle_t device, const struct WMTDepthStencilInfo *info) {
  struct unixcall_mtldevice_newdepthstencilstate params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(20, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newTexture(obj_handle_t device, struct WMTTextureInfo *info) {
  struct unixcall_mtldevice_newtexture params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(21, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLBuffer_newTexture(obj_handle_t buffer, struct WMTTextureInfo *info, uint64_t offset, uint64_t bytes_per_row) {
  struct unixcall_mtlbuffer_newtexture params;
  params.buffer = buffer;
  WMT_MEMPTR_SET(params.info, info);
  params.offset = offset;
  params.bytes_per_row = bytes_per_row;
  UNIX_CALL(22, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLTexture_newTextureView(
    obj_handle_t texture, enum WMTPixelFormat format, enum WMTTextureType texture_type, uint16_t level_start,
    uint16_t level_count, uint16_t slice_start, uint16_t slice_count, struct WMTTextureSwizzleChannels swizzle,
    uint64_t *out_gpu_resource_id
) {
  struct unixcall_mtltexture_newtextureview params;
  params.texture = texture;
  params.format = format;
  params.texture_type = texture_type;
  params.level_start = level_start;
  params.level_count = level_count;
  params.slice_start = slice_start;
  params.slice_count = slice_count;
  params.swizzle = swizzle;
  UNIX_CALL(23, &params);
  *out_gpu_resource_id = params.gpu_resource_id;
  return params.ret;
}

WINEMETAL_API uint64_t
MTLDevice_minimumLinearTextureAlignmentForPixelFormat(obj_handle_t device, enum WMTPixelFormat format) {
  struct unixcall_generic_obj_uint64_uint64_ret params;
  params.handle = device;
  params.arg = (uint64_t)format;
  params.ret = 0;
  UNIX_CALL(24, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newLibrary(
    obj_handle_t device, obj_handle_t data, obj_handle_t *err_out
) {
  struct unixcall_mtldevice_newlibrary params;
  params.device = device;
  params.data = data;
  params.ret_error = 0;
  params.ret_library = 0;
  UNIX_CALL(25, &params);
  if (err_out)
    *err_out = params.ret_error;
  return params.ret_library;
}

WINEMETAL_API obj_handle_t
MTLLibrary_newFunction(obj_handle_t library, const char *name) {
  struct unixcall_generic_obj_uint64_obj_ret params;
  params.handle = library;
  params.arg = PtrToUInt64(name);
  params.ret = 0;
  UNIX_CALL(26, &params);
  return params.ret;
}

WINEMETAL_API uint64_t
NSString_lengthOfBytesUsingEncoding(obj_handle_t str, enum WMTStringEncoding encoding) {
  struct unixcall_generic_obj_uint64_uint64_ret params;
  params.handle = str;
  params.arg = (uint64_t)(encoding);
  params.ret = 0;
  UNIX_CALL(27, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
NSObject_description(obj_handle_t nserror) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = nserror;
  UNIX_CALL(28, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newComputePipelineState(
    obj_handle_t device, const struct WMTComputePipelineInfo *info, obj_handle_t *err_out
) {
  struct unixcall_mtldevice_newcomputepso params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  params.ret_error = 0;
  params.ret_pso = 0;
  UNIX_CALL(29, &params);
  if (err_out)
    *err_out = params.ret_error;
  return params.ret_pso;
}

/* 0 not asked yet, 1 the unix table holds VM_UNIX_NEW_COMPUTE_PSO_TG_CAP, -1 not.
 * Racing first callers ask the same question and store the same answer. */
static int32_t tg_cap_call;

WINEMETAL_API int32_t
VM_ComputePipelineTgCapSupported(void) {
  int32_t known = __atomic_load_n(&tg_cap_call, __ATOMIC_ACQUIRE);
  if (!known) {
    /* selector 170 exists in every table that could lack 178 */
    struct vm_thread_qos_params qos = {.valid = VM_THREAD_QOS_TG_CAP_E2E};
    known = !WINE_UNIX_CALL(VM_UNIX_THREAD_QOS, &qos) && (qos.valid & VM_THREAD_QOS_TG_CAP_E2E) ? 1 : -1;
    __atomic_store_n(&tg_cap_call, known, __ATOMIC_RELEASE);
  }
  return known > 0;
}

WINEMETAL_API int32_t
VM_NewComputePipelineTgCap2(
    obj_handle_t device, const struct WMTComputePipelineInfo *info, uint32_t max_total_threads,
    obj_handle_t *pso_out, uint32_t *max_total_threads_out, obj_handle_t *err_out
) {
  struct unixcall_vm_newcomputepso_tgcap params = {0};
  *pso_out = 0;
  *max_total_threads_out = 0;
  *err_out = 0;
  if (!VM_ComputePipelineTgCapSupported())
    return 0;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  params.max_total_threads = max_total_threads;
  /* not UNIX_CALL: an older split daemon's STATUS_NOT_IMPLEMENTED is an answer */
  if (WINE_UNIX_CALL(VM_UNIX_NEW_COMPUTE_PSO_TG_CAP, &params))
    return 0;
  *pso_out = params.ret_pso;
  *max_total_threads_out = params.ret_max_total_threads;
  *err_out = params.ret_error;
  return 1;
}

WINEMETAL_API obj_handle_t
MTLCommandBuffer_blitCommandEncoder(obj_handle_t cmdbuf) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = cmdbuf;
  params.ret = 0;
  UNIX_CALL(30, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLCommandBuffer_computeCommandEncoder(obj_handle_t cmdbuf, bool concurrent) {
  struct unixcall_generic_obj_uint64_obj_ret params;
  params.handle = cmdbuf;
  params.arg = concurrent;
  params.ret = 0;
  UNIX_CALL(31, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLCommandBuffer_renderCommandEncoder(obj_handle_t cmdbuf, struct WMTRenderPassInfo *info) {
  struct unixcall_generic_obj_uint64_obj_ret params;
  params.handle = cmdbuf;
  params.arg = PtrToUInt64(info);
  params.ret = 0;
  UNIX_CALL(32, &params);
  return params.ret;
}

WINEMETAL_API void
MTLCommandEncoder_endEncoding(obj_handle_t encoder) {
  struct unixcall_generic_obj_noret params;
  params.handle = encoder;
  UNIX_CALL(33, &params);
  return;
}

WINEMETAL_API obj_handle_t
MTLDevice_newRenderPipelineState(obj_handle_t device, const struct WMTRenderPipelineInfo *info, obj_handle_t *err_out) {
  struct unixcall_mtldevice_newrenderpso params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  params.ret_error = 0;
  params.ret_pso = 0;
  UNIX_CALL(34, &params);
  if (err_out)
    *err_out = params.ret_error;
  else if (params.ret_error)
    NSObject_release(params.ret_error);
  return params.ret_pso;
}

WINEMETAL_API obj_handle_t
MTLDevice_newMeshRenderPipelineState(
    obj_handle_t device, const struct WMTMeshRenderPipelineInfo *info, obj_handle_t *err_out
) {
  struct unixcall_mtldevice_newmeshrenderpso params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  params.ret_error = 0;
  params.ret_pso = 0;
  UNIX_CALL(35, &params);
  if (err_out)
    *err_out = params.ret_error;
  else if (params.ret_error)
    NSObject_release(params.ret_error);
  return params.ret_pso;
}

/* 0 not asked yet, 1 every table holds VM_UNIX_NEW_MESH_PSO_TG_CAP, -1 not.
 * Racing first callers ask the same question and store the same answer. */
static int32_t mesh_tg_cap_call;

WINEMETAL_API int32_t
VM_MeshPipelineTgCapSupported(void) {
  int32_t known = __atomic_load_n(&mesh_tg_cap_call, __ATOMIC_ACQUIRE);
  if (!known) {
    /* selector 170 exists in every table that could lack 179 */
    struct vm_thread_qos_params qos = {.valid = VM_THREAD_QOS_MESH_TG_CAP_E2E};
    known = !WINE_UNIX_CALL(VM_UNIX_THREAD_QOS, &qos) && (qos.valid & VM_THREAD_QOS_MESH_TG_CAP_E2E) ? 1 : -1;
    __atomic_store_n(&mesh_tg_cap_call, known, __ATOMIC_RELEASE);
  }
  return known > 0;
}

WINEMETAL_API int32_t
VM_NewMeshPipelineTgCap2(
    obj_handle_t device, const struct WMTMeshRenderPipelineInfo *info, uint32_t max_mesh_threads,
    uint32_t max_object_threads, uint32_t flags, obj_handle_t *pso_out, uint32_t *mesh_threads_out,
    uint32_t *object_threads_out, obj_handle_t *err_out
) {
  struct unixcall_vm_newmeshpso_tgcap params = {0};
  *pso_out = 0;
  *mesh_threads_out = 0;
  *object_threads_out = 0;
  *err_out = 0;
  if (!VM_MeshPipelineTgCapSupported())
    return 0;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  params.max_mesh_threads = max_mesh_threads;
  params.max_object_threads = max_object_threads;
  params.flags = flags;
  /* not UNIX_CALL: an older split daemon's STATUS_NOT_IMPLEMENTED is an answer */
  if (WINE_UNIX_CALL(VM_UNIX_NEW_MESH_PSO_TG_CAP, &params))
    return 0;
  *pso_out = params.ret_pso;
  *mesh_threads_out = params.ret_max_mesh_threads;
  *object_threads_out = params.ret_max_object_threads;
  *err_out = params.ret_error;
  return 1;
}

WINEMETAL_API void
MTLBlitCommandEncoder_encodeCommands(obj_handle_t encoder, const struct wmtcmd_base *cmd_head) {
  struct unixcall_generic_obj_cmd_noret params;
  params.encoder = encoder;
  WMT_MEMPTR_SET(params.cmd_head, cmd_head);
  UNIX_CALL(36, &params);
}

WINEMETAL_API obj_handle_t
VM_NewGeometryPipeline(obj_handle_t device, const struct WMTMeshRenderPipelineInfo *info,
                       const struct WMTGeometryFunctions *functions, obj_handle_t *err_out) {
  struct unixcall_geometry_pso params = {0};
  params.pipeline.device = device;
  WMT_MEMPTR_SET(params.pipeline.info, info);
  WMT_MEMPTR_SET(params.functions, functions);
  UNIX_CALL(VM_UNIX_RENDER_PIPELINE_GEOMETRY, &params);
  if (err_out)
    *err_out = params.pipeline.ret_error;
  return params.pipeline.ret_pso;
}

WINEMETAL_API void
MTLComputeCommandEncoder_encodeCommands(obj_handle_t encoder, const struct wmtcmd_base *cmd_head) {
  struct unixcall_generic_obj_cmd_noret params;
  params.encoder = encoder;
  WMT_MEMPTR_SET(params.cmd_head, cmd_head);
  UNIX_CALL(37, &params);
}

WINEMETAL_API void
MTLRenderCommandEncoder_encodeCommands(obj_handle_t encoder, const struct wmtcmd_base *cmd_head) {
  struct unixcall_generic_obj_cmd_noret params;
  params.encoder = encoder;
  WMT_MEMPTR_SET(params.cmd_head, cmd_head);
  UNIX_CALL(38, &params);
}

WINEMETAL_API enum WMTPixelFormat
MTLTexture_pixelFormat(obj_handle_t texture) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = texture;
  params.ret = 0;
  UNIX_CALL(39, &params);
  return (enum WMTPixelFormat)params.ret;
}

WINEMETAL_API uint64_t
MTLTexture_width(obj_handle_t texture) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = texture;
  params.ret = 0;
  UNIX_CALL(40, &params);
  return params.ret;
}
WINEMETAL_API uint64_t
MTLTexture_height(obj_handle_t texture) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = texture;
  params.ret = 0;
  UNIX_CALL(41, &params);
  return params.ret;
}
WINEMETAL_API uint64_t
MTLTexture_depth(obj_handle_t texture) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = texture;
  params.ret = 0;
  UNIX_CALL(42, &params);
  return params.ret;
}
WINEMETAL_API uint64_t
MTLTexture_arrayLength(obj_handle_t texture) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = texture;
  params.ret = 0;
  UNIX_CALL(43, &params);
  return params.ret;
}
WINEMETAL_API uint64_t
MTLTexture_mipmapLevelCount(obj_handle_t texture) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = texture;
  params.ret = 0;
  UNIX_CALL(44, &params);
  return params.ret;
}
WINEMETAL_API void
MTLTexture_replaceRegion(
    obj_handle_t texture, struct WMTOrigin origin, struct WMTSize size, uint64_t level, uint64_t slice,
    struct WMTMemoryPointer data, uint64_t bytes_per_row, uint64_t bytes_per_image
) {
  struct unixcall_mtltexture_replaceregion params;
  params.texture = texture;
  params.origin = origin;
  params.size = size;
  params.level = level;
  params.slice = slice;
  params.data = data;
  params.bytes_per_row = bytes_per_row;
  params.bytes_per_image = bytes_per_image;
  UNIX_CALL(45, &params);
}

WINEMETAL_API void
MTLBuffer_didModifyRange(obj_handle_t buffer, uint64_t start, uint64_t length) {
  struct unixcall_generic_obj_uint64_uint64_ret params;
  params.handle = buffer;
  params.arg = start;
  params.ret = length;
  UNIX_CALL(46, &params);
}

WINEMETAL_API void
MTLCommandBuffer_presentDrawable(obj_handle_t cmdbuf, obj_handle_t drawable) {
  struct unixcall_generic_obj_obj_noret params;
  params.handle = cmdbuf;
  params.arg = drawable;
  UNIX_CALL(47, &params);
};

WINEMETAL_API void
MTLCommandBuffer_presentDrawableAfterMinimumDuration(obj_handle_t cmdbuf, obj_handle_t drawable, double after) {
  struct unixcall_generic_obj_obj_double_noret params;
  params.handle = cmdbuf;
  params.arg0 = drawable;
  params.arg1 = after;
  UNIX_CALL(48, &params);
};

WINEMETAL_API bool
MTLDevice_supportsFamily(obj_handle_t device, enum WMTGPUFamily gpu_family) {
  struct unixcall_generic_obj_uint64_uint64_ret params;
  params.handle = device;
  params.arg = gpu_family;
  params.ret = 0;
  UNIX_CALL(49, &params);
  return params.ret;
}

WINEMETAL_API bool
MTLDevice_supportsBCTextureCompression(obj_handle_t device) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(50, &params);
  return params.ret;
};

WINEMETAL_API bool
MTLDevice_supportsTextureSampleCount(obj_handle_t device, uint8_t sample_count) {
  struct unixcall_generic_obj_uint64_uint64_ret params;
  params.handle = device;
  params.arg = sample_count;
  params.ret = 0;
  UNIX_CALL(51, &params);
  return params.ret;
}

WINEMETAL_API bool
MTLDevice_hasUnifiedMemory(obj_handle_t device) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(52, &params);
  return params.ret;
};

WINEMETAL_API obj_handle_t
MTLCaptureManager_sharedCaptureManager() {
  struct unixcall_generic_obj_ret params;
  params.ret = NULL_OBJECT_HANDLE;
  UNIX_CALL(53, &params);
  return params.ret;
}

WINEMETAL_API bool
MTLCaptureManager_startCapture(obj_handle_t mgr, struct WMTCaptureInfo *info) {
  struct unixcall_mtlcapturemanager_startcapture params;
  params.capture_manager = mgr;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(54, &params);
  return params.ret;
}

WINEMETAL_API void
MTLCaptureManager_stopCapture(obj_handle_t mgr) {
  struct unixcall_generic_obj_noret params;
  params.handle = mgr;
  UNIX_CALL(55, &params);
}

WINEMETAL_API obj_handle_t
MTLDevice_newTemporalScaler(obj_handle_t device, const struct WMTFXTemporalScalerInfo *info) {
  struct unixcall_mtldevice_newfxtemporalscaler params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(56, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newSpatialScaler(obj_handle_t device, const struct WMTFXSpatialScalerInfo *info) {
  struct unixcall_mtldevice_newfxspatialscaler params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(57, &params);
  return params.ret;
}

WINEMETAL_API void
MTLCommandBuffer_encodeTemporalScale(
    obj_handle_t cmdbuf, obj_handle_t scaler, obj_handle_t color, obj_handle_t output, obj_handle_t depth,
    obj_handle_t motion, obj_handle_t exposure, obj_handle_t fence, const struct WMTFXTemporalScalerProps *props
) {
  struct unixcall_mtlcommandbuffer_temporal_scale params;
  params.cmdbuf = cmdbuf;
  params.scaler = scaler;
  params.color = color;
  params.output = output;
  params.depth = depth;
  params.motion = motion;
  params.exposure = exposure;
  params.fence = fence;
  WMT_MEMPTR_SET(params.props, props);
  UNIX_CALL(58, &params);
}

WINEMETAL_API void
MTLCommandBuffer_encodeSpatialScale(
    obj_handle_t cmdbuf, obj_handle_t scaler, obj_handle_t color, obj_handle_t output, obj_handle_t fence
) {
  struct unixcall_mtlcommandbuffer_spatial_scale params;
  params.cmdbuf = cmdbuf;
  params.scaler = scaler;
  params.color = color;
  params.output = output;
  params.fence = fence;
  UNIX_CALL(59, &params);
}

WINEMETAL_API obj_handle_t
NSString_string(const char *data, enum WMTStringEncoding encoding) {
  struct unixcall_nsstring_string params;
  WMT_MEMPTR_SET(params.buffer_ptr, data);
  params.encoding = encoding;
  params.ret = NULL_OBJECT_HANDLE;
  UNIX_CALL(60, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
NSString_alloc_init(const char *data, enum WMTStringEncoding encoding) {
  struct unixcall_nsstring_string params;
  WMT_MEMPTR_SET(params.buffer_ptr, data);
  params.encoding = encoding;
  params.ret = NULL_OBJECT_HANDLE;
  UNIX_CALL(61, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
DeveloperHUDProperties_instance() {
  struct unixcall_generic_obj_ret params;
  params.ret = NULL_OBJECT_HANDLE;
  UNIX_CALL(62, &params);
  return params.ret;
}

WINEMETAL_API bool
DeveloperHUDProperties_addLabel(obj_handle_t obj, obj_handle_t label, obj_handle_t after) {
  struct unixcall_generic_obj_obj_obj_uint64_ret params;
  params.handle = obj;
  params.arg0 = label;
  params.arg1 = after;
  params.ret = 0;
  UNIX_CALL(63, &params);
  return params.ret;
}

WINEMETAL_API void
DeveloperHUDProperties_updateLabel(obj_handle_t obj, obj_handle_t label, obj_handle_t value) {
  struct unixcall_generic_obj_obj_obj_noret params;
  params.handle = obj;
  params.arg0 = label;
  params.arg1 = value;
  UNIX_CALL(64, &params);
}

WINEMETAL_API void
DeveloperHUDProperties_remove(obj_handle_t obj, obj_handle_t label) {
  struct unixcall_generic_obj_obj_noret params;
  params.handle = obj;
  params.arg = label;
  UNIX_CALL(65, &params);
}

WINEMETAL_API obj_handle_t
MetalDrawable_texture(obj_handle_t drawable) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = drawable;
  params.ret = NULL_OBJECT_HANDLE;
  UNIX_CALL(66, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MetalLayer_nextDrawable(obj_handle_t layer) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = layer;
  params.ret = NULL_OBJECT_HANDLE;
  UNIX_CALL(67, &params);
  return params.ret;
}

WINEMETAL_API bool
MTLDevice_supportsFXSpatialScaler(obj_handle_t device) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(68, &params);
  return params.ret;
};

WINEMETAL_API bool
MTLDevice_supportsFXTemporalScaler(obj_handle_t device) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(69, &params);
  return params.ret;
};

WINEMETAL_API void
MetalLayer_setProps(obj_handle_t layer, const struct WMTLayerProps *props) {
  struct unixcall_generic_obj_constptr_noret params;
  params.handle = layer;
  WMT_MEMPTR_SET(params.arg, props);
  UNIX_CALL(70, &params);
}

WINEMETAL_API void
MetalLayer_getProps(obj_handle_t layer, struct WMTLayerProps *props) {
  struct unixcall_generic_obj_ptr_noret params;
  params.handle = layer;
  WMT_MEMPTR_SET(params.arg, props);
  UNIX_CALL(71, &params);
}

WINEMETAL_API obj_handle_t
CreateMetalViewFromHWND(intptr_t hwnd, obj_handle_t device, obj_handle_t *layer) {
  struct unixcall_create_metal_view_from_hwnd params;
  params.hwnd = (uint64_t)(uintptr_t)hwnd;
  params.device = device;
  params.ret_layer = NULL_OBJECT_HANDLE;
  params.ret_view = NULL_OBJECT_HANDLE;
  UNIX_CALL(72, &params);
  *layer = params.ret_layer;
  return params.ret_view;
}

WINEMETAL_API void
ReleaseMetalView(obj_handle_t view) {
  struct unixcall_generic_obj_noret params;
  params.handle = view;
  UNIX_CALL(73, &params);
}

WINEMETAL_API void
MTLCommandEncoder_setLabel(obj_handle_t encoder, obj_handle_t label) {
  struct unixcall_generic_obj_obj_noret params;
  params.handle = encoder;
  params.arg = label;
  UNIX_CALL(86, &params);
}

WINEMETAL_API void
MTLDevice_setShouldMaximizeConcurrentCompilation(obj_handle_t device, bool value) {
  struct unixcall_generic_obj_uint64_noret params;
  params.handle = device;
  params.arg = value;
  UNIX_CALL(87, &params);
}

WINEMETAL_API obj_handle_t
MTLCommandBuffer_error(obj_handle_t cmdbuf) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = cmdbuf;
  params.ret = NULL_OBJECT_HANDLE;
  UNIX_CALL(89, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLCommandBuffer_logs(obj_handle_t cmdbuf) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = cmdbuf;
  params.ret = NULL_OBJECT_HANDLE;
  UNIX_CALL(90, &params);
  return params.ret;
}

WINEMETAL_API uint64_t
MTLLogContainer_enumerate(obj_handle_t logs, uint64_t start, uint64_t buffer_size, obj_handle_t *buffer) {
  struct unixcall_enumerate params;
  params.enumerable = logs;
  params.start = start;
  params.buffer_size = buffer_size;
  WMT_MEMPTR_SET(params.buffer, buffer);
  params.ret_read = 0;
  UNIX_CALL(91, &params);
  return params.ret_read;
}

WINEMETAL_API bool
CGColorSpace_checkColorSpaceSupported(enum WMTColorSpace colorspace) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = colorspace;
  params.ret = 0;
  UNIX_CALL(92, &params);
  return params.ret;
}

WINEMETAL_API bool
MetalLayer_setColorSpace(obj_handle_t layer, enum WMTColorSpace colorspace) {
  struct unixcall_generic_obj_uint64_uint64_ret params;
  params.handle = layer;
  params.arg = colorspace;
  params.ret = 0;
  UNIX_CALL(93, &params);
  return params.ret;
}

WINEMETAL_API uint32_t
WMTGetPrimaryDisplayId() {
  struct unixcall_generic_obj_ret params;
  params.ret = 0;
  UNIX_CALL(94, &params);
  return params.ret;
}

WINEMETAL_API uint32_t
WMTGetSecondaryDisplayId() {
  struct unixcall_generic_obj_ret params;
  params.ret = 0;
  UNIX_CALL(95, &params);
  return params.ret;
}

WINEMETAL_API void
WMTGetDisplayDescription(uint32_t display_id, struct WMTDisplayDescription *desc) {
  struct unixcall_generic_obj_ptr_noret params;
  params.handle = display_id;
  WMT_MEMPTR_SET(params.arg, desc);
  UNIX_CALL(96, &params);
}

WINEMETAL_API void
MetalLayer_getEDRValue(obj_handle_t layer, struct WMTEDRValue *value) {
  struct unixcall_generic_obj_constptr_noret params;
  params.handle = layer;
  WMT_MEMPTR_SET(params.arg, value);
  UNIX_CALL(97, &params);
}

WINEMETAL_API obj_handle_t
MTLLibrary_newFunctionWithConstants(
    obj_handle_t library, const char *name, const struct WMTFunctionConstant *constants, uint32_t num_constants,
    obj_handle_t *err_out
) {
  struct unixcall_mtllibrary_newfunction_with_constants params;
  params.library = library;
  WMT_MEMPTR_SET(params.name, name);
  WMT_MEMPTR_SET(params.constants, constants);
  params.num_constants = num_constants;
  params.ret = 0;
  params.ret_error = 0;
  UNIX_CALL(98, &params);
  if (err_out)
    *err_out = params.ret_error;
  return params.ret;
}

WINEMETAL_API bool
WMTQueryDisplaySetting(uint32_t display_id, enum WMTColorSpace *colorspace, struct WMTHDRMetadata *metadata) {
  struct unixcall_query_display_setting params;
  params.display_id = display_id;
  WMT_MEMPTR_SET(params.hdr_metadata, metadata);
  UNIX_CALL(99, &params);
  *colorspace = params.colorspace;
  return params.ret;
}

WINEMETAL_API void
WMTUpdateDisplaySetting(uint32_t display_id, enum WMTColorSpace colorspace, const struct WMTHDRMetadata *metadata) {
  struct unixcall_update_display_setting params;
  params.display_id = display_id;
  params.colorspace = colorspace;
  WMT_MEMPTR_SET(params.hdr_metadata, metadata);
  UNIX_CALL(100, &params);
}

WINEMETAL_API void
WMTQueryDisplaySettingForLayer(
    obj_handle_t layer, uint64_t *version, enum WMTColorSpace *colorspace, struct WMTHDRMetadata *metadata,
    struct WMTEDRValue *edr_value
) {
  struct unixcall_query_display_setting_for_layer params;
  params.layer = layer;
  WMT_MEMPTR_SET(params.hdr_metadata, metadata);
  UNIX_CALL(101, &params);
  *version = params.version;
  *colorspace = params.colorspace;
  *edr_value = params.edr_value;
}

WINEMETAL_API void
MTLCommandBuffer_encodeWaitForEvent(obj_handle_t cmdbuf, obj_handle_t event, uint64_t value) {
  struct unixcall_generic_obj_obj_uint64_noret params;
  params.handle = cmdbuf;
  params.arg0 = event;
  params.arg1 = value;
  UNIX_CALL(102, &params);
  return;
}

WINEMETAL_API void
MTLSharedEvent_signalValue(obj_handle_t event, uint64_t value) {
  struct unixcall_generic_obj_uint64_noret params;
  params.handle = event;
  params.arg = value;
  UNIX_CALL(103, &params);
}

WINEMETAL_API void
MTLSharedEvent_setWin32EventAtValue(
    obj_handle_t event, obj_handle_t shared_event_listener, void *nt_event_handle, uint64_t at_value
) {
  struct unixcall_mtlsharedevent_setevent params;
  params.shared_event = event;
  params.shared_event_listener = shared_event_listener;
  params.event_handle = (obj_handle_t)PtrToUInt64(nt_event_handle);
  params.value = at_value;
  UNIX_CALL(104, &params);
}

WINEMETAL_API obj_handle_t
MTLDevice_newFence(obj_handle_t device) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(105, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newEvent(obj_handle_t device) {
  struct unixcall_generic_obj_obj_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(106, &params);
  return params.ret;
}

WINEMETAL_API void
MTLBuffer_updateContents(obj_handle_t buffer, uint64_t offset, struct WMTConstMemoryPointer data, uint64_t length) {
  struct unixcall_mtlbuffer_updatecontents params;
  params.buffer = buffer;
  params.offset = offset;
  params.data = data;
  params.length = length;
  UNIX_CALL(107, &params);
}

WINEMETAL_API obj_handle_t
SharedEventListener_create() {
  struct unixcall_generic_obj_ret params;
  UNIX_CALL(108, &params);
  return params.ret;
}

WINEMETAL_API void
SharedEventListener_start(obj_handle_t event_queue) {
  struct unixcall_generic_obj_noret params;
  params.handle = event_queue;
  UNIX_CALL(109, &params);
}

WINEMETAL_API void
SharedEventListener_destroy(obj_handle_t event_queue) {
  struct unixcall_generic_obj_noret params;
  params.handle = event_queue;
  UNIX_CALL(110, &params);
}

WINEMETAL_API void
WMTGetOSVersion(uint64_t *major, uint64_t *minor, uint64_t *patch) {
  struct unixcall_get_os_version params;
  UNIX_CALL(111, &params);
  if (major)
    *major = params.ret_major;
  if (minor)
    *minor = params.ret_minor;
  if (patch)
    *patch = params.ret_patch;
}

WINEMETAL_API obj_handle_t
MTLDevice_newBinaryArchive(obj_handle_t device, const char *url, obj_handle_t *err_out) {
  struct unixcall_mtldevice_newbinaryarchive params;
  params.device = device;
  WMT_MEMPTR_SET(params.url, url);
  params.ret_archive = 0;
  params.ret_error = 0;
  UNIX_CALL(112, &params);
  if (err_out)
    *err_out = params.ret_error;
  return params.ret_archive;
}

WINEMETAL_API void
MTLBinaryArchive_serialize(obj_handle_t archive, const char *url, obj_handle_t *err_out) {
  struct unixcall_mtlbinaryarchive_serialize params;
  params.archive = archive;
  WMT_MEMPTR_SET(params.url, url);
  UNIX_CALL(113, &params);
  if (err_out)
    *err_out = params.ret_error;
}

WINEMETAL_API obj_handle_t
DispatchData_alloc_init(uint64_t native_ptr, uint64_t length) {
  struct unixcall_generic_obj_uint64_obj_ret params;
  params.handle = native_ptr;
  params.arg = length;
  UNIX_CALL(114, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
CacheReader_alloc_init(const char *path, uint64_t version) {
  struct unixcall_cache_alloc_init params;
  WMT_MEMPTR_SET(params.path, path);
  params.version = version;
  UNIX_CALL(115, &params);
  return params.ret_cache;
}

WINEMETAL_API obj_handle_t
CacheReader_get(obj_handle_t reader, const void *key, uint64_t length) {
  struct unixcall_cache_get params;
  params.cache = reader;
  WMT_MEMPTR_SET(params.key, key);
  params.key_length = length;
  UNIX_CALL(116, &params);
  return params.ret_data;
}

WINEMETAL_API obj_handle_t
CacheWriter_alloc_init(const char *path, uint64_t version) {
  struct unixcall_cache_alloc_init params;
  WMT_MEMPTR_SET(params.path, path);
  params.version = version;
  UNIX_CALL(117, &params);
  return params.ret_cache;
}

WINEMETAL_API void
CacheWriter_set(
    obj_handle_t writer, const void *key, uint64_t key_length, obj_handle_t value
) {
  struct unixcall_cache_set params;
  params.cache = writer;
  WMT_MEMPTR_SET(params.key, key);
  params.key_length = key_length;
  params.value_data = value;
  UNIX_CALL(118, &params);
}

WINEMETAL_API bool
WMTSetMetalShaderCachePath(const char *path) {
  struct unixcall_setmetalcachepath params;
  WMT_MEMPTR_SET(params.path, path);
  params.ret_success = 0;
  UNIX_CALL(119, &params);
  return params.ret_success;
}

WINEMETAL_API obj_handle_t
MTLDevice_newSharedTexture(obj_handle_t device, struct WMTTextureInfo *info) {
  struct unixcall_mtldevice_newtexture params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(120, &params);
  return params.ret;
}

WINEMETAL_API bool
WMTBootstrapRegister(const char *name, mach_port_t mach_port) {
  struct unixcall_bootstrap params;
  strncpy(params.name, name, sizeof(params.name) - 1);
  params.name[sizeof(params.name) - 1] = '\0';
  params.mach_port = mach_port;
  NTSTATUS ret = WINE_UNIX_CALL(121, &params);
  return !ret;
}

WINEMETAL_API bool
WMTBootstrapLookUp(const char *name, mach_port_t *mach_port) {
  struct unixcall_bootstrap params;
  strncpy(params.name, name, sizeof(params.name) - 1);
  params.name[sizeof(params.name) - 1] = '\0';
  params.mach_port = 0;
  NTSTATUS ret = WINE_UNIX_CALL(122, &params);
  *mach_port = params.mach_port;
  return !ret;
}

WINEMETAL_API mach_port_t
MTLSharedEvent_createMachPort(obj_handle_t event) {
  struct unixcall_mtlsharedevent_createmachport params;
  params.event = event;
  params.ret_mach_port = 0;
  UNIX_CALL(123, &params);
  return params.ret_mach_port;
}

WINEMETAL_API obj_handle_t
MTLDevice_newSharedEventWithMachPort(obj_handle_t device, mach_port_t mach_port) {
  struct unixcall_mtldevice_newsharedeventwithmachport params;
  params.device = device;
  params.mach_port = mach_port;
  params.ret_event = 0;
  UNIX_CALL(124, &params);
  return params.ret_event;
}

WINEMETAL_API uint64_t
MTLDevice_registryID(obj_handle_t device) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = device;
  params.ret = 0;
  UNIX_CALL(125, &params);
  return params.ret;
}

WINEMETAL_API bool
MTLSharedEvent_waitUntilSignaledValue(obj_handle_t event, uint64_t value, uint64_t timeout) {
  struct unixcall_mtlsharedevent_waituntilsignaledvalue params;
  params.event = event;
  params.value = value;
  params.timeout_ms = timeout;
  params.ret_timeout = 0;
  UNIX_CALL(126, &params);
  return params.ret_timeout;
}

WINEMETAL_API obj_handle_t
MTLCounterSampleBuffer_newTimestampBuffer(obj_handle_t device, uint32_t sample_count, bool shared) {
  struct unixcall_mtlcountersamplebuffer_newtimestampbuffer params;
  params.device = device;
  params.sample_count = sample_count;
  params.shared = shared;
  params.ret = 0;
  UNIX_CALL(127, &params);
  return params.ret;
}

WINEMETAL_API void
MTLCounterSampleBuffer_resolveCounterRange(
    obj_handle_t sample_buffer, uint32_t start, uint32_t len, void *data_out, uint64_t data_length
) {
  struct unixcall_mtlcountersamplebuffer_resolvecounterrange params;
  params.sample_buffer = sample_buffer;
  params.start = start;
  params.len = len;
  params.data_length = data_length;
  WMT_MEMPTR_SET(params.data_out, data_out);
  UNIX_CALL(128, &params);
}

WINEMETAL_API obj_handle_t
MTLCommandBuffer_blitCommandEncoderWithSampleBuffers(
    obj_handle_t cmdbuf, struct WMTSampleBufferAttachmentInfo *sample_buffer_attachments,
    uint64_t num_sample_buffer_attachments) {
  struct unixcall_mtlcommandbuffer_blitcommandencoderwithsamplebuffers params;
  params.cmdbuf = cmdbuf;
  WMT_MEMPTR_SET(params.attachments, sample_buffer_attachments);
  params.num_attachments = num_sample_buffer_attachments;
  params.ret = 0;
  UNIX_CALL(129, &params);
  return params.ret;
}

WINEMETAL_API uint64_t
MTLCommandBuffer_property(obj_handle_t cmdbuf, enum WMTCommandBufferProperty prop) {
  struct unixcall_generic_obj_uint64_uint64_ret params;
  params.handle = cmdbuf;
  params.arg = prop;
  UNIX_CALL(130, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newTileRenderPipelineState(
    obj_handle_t device, const struct WMTTileRenderPipelineInfo *info, obj_handle_t *err_out
) {
  struct unixcall_mtldevice_newrenderpso params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  params.ret_error = 0;
  params.ret_pso = 0;
  UNIX_CALL(131, &params);
  if (err_out)
    *err_out = params.ret_error;
  return params.ret_pso;
}

WINEMETAL_API obj_handle_t
MTLDevice_newResidencySet(obj_handle_t device, uint64_t init_capacity, obj_handle_t *err_out) {
  struct unixcall_mtldevice_newresidencyset params;
  params.device = device;
  params.init_capacity = init_capacity;
  params.ret_error = 0;
  params.ret_set = 0;
  UNIX_CALL(132, &params);
  if (err_out)
    *err_out = params.ret_error;
  return params.ret_set;
}

WINEMETAL_API void
MTLResidencySet_addAllocations(obj_handle_t residency_set, const obj_handle_t *allocations, uint64_t count) {
  struct unixcall_mtlresidencyset_addallocations params;
  params.set = residency_set;
  WMT_MEMPTR_SET(params.allocations, allocations);
  params.count = count;
  UNIX_CALL(133, &params);
}

WINEMETAL_API void
MTLResidencySet_removeAllocations(obj_handle_t residency_set, const obj_handle_t *allocations, uint64_t count) {
  struct unixcall_mtlresidencyset_addallocations params;
  params.set = residency_set;
  WMT_MEMPTR_SET(params.allocations, allocations);
  params.count = count;
  UNIX_CALL(134, &params);
}

WINEMETAL_API void
MTLResidencySet_removeAllAllocations(obj_handle_t residency_set) {
  struct unixcall_generic_obj_noret params;
  params.handle = residency_set;
  UNIX_CALL(135, &params);
}

WINEMETAL_API void
MTLResidencySet_commit(obj_handle_t residency_set) {
  struct unixcall_generic_obj_noret params;
  params.handle = residency_set;
  UNIX_CALL(136, &params);
}

WINEMETAL_API void
MTLCommandQueue_addResidencySet(obj_handle_t queue, obj_handle_t residency_set) {
  struct unixcall_generic_obj_obj_noret params;
  params.handle = queue;
  params.arg = residency_set;
  UNIX_CALL(137, &params);
}

WINEMETAL_API obj_handle_t
MTLDevice_newHeap(obj_handle_t device, const struct WMTHeapInfo *info) {
  struct unixcall_mtldevice_newheap params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(138, &params);
  return params.ret;
}

WINEMETAL_API struct WMTSizeAndAlign
MTLDevice_heapBufferSizeAndAlign(obj_handle_t device, uint64_t length, enum WMTResourceOptions options) {
  struct unixcall_mtldevice_heapbuffersizeandalign params;
  params.device = device;
  params.length = length;
  params.options = options;
  UNIX_CALL(139, &params);
  struct WMTSizeAndAlign ret;
  ret.size = params.ret_size;
  ret.align = params.ret_align;
  return ret;
}

WINEMETAL_API struct WMTSizeAndAlign
MTLDevice_heapTextureSizeAndAlign(obj_handle_t device, struct WMTTextureInfo *info) {
  struct unixcall_mtldevice_heaptexturesizeandalign params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  UNIX_CALL(140, &params);
  struct WMTSizeAndAlign ret;
  ret.size = params.ret_size;
  ret.align = params.ret_align;
  return ret;
}

WINEMETAL_API obj_handle_t
MTLHeap_newBuffer(obj_handle_t heap, struct WMTBufferInfo *info, uint64_t offset) {
  struct unixcall_mtlheap_newbuffer params;
  params.heap = heap;
  WMT_MEMPTR_SET(params.info, info);
  params.offset = offset;
  UNIX_CALL(141, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLHeap_newTexture(obj_handle_t heap, struct WMTTextureInfo *info, uint64_t offset) {
  struct unixcall_mtlheap_newtexture params;
  params.heap = heap;
  WMT_MEMPTR_SET(params.info, info);
  params.offset = offset;
  UNIX_CALL(142, &params);
  return params.ret;
}

WINEMETAL_API uint64_t
MTLHeap_maxAvailableSizeWithAlignment(obj_handle_t heap, uint64_t alignment) {
  struct unixcall_generic_obj_uint64_uint64_ret params;
  params.handle = heap;
  params.arg = alignment;
  UNIX_CALL(VM_UNIX_HEAP_MAX_AVAILABLE_SIZE, &params);
  return params.ret;
}

WINEMETAL_API uint64_t
MTLHeap_usedSize(obj_handle_t heap) {
  struct unixcall_generic_obj_uint64_ret params;
  params.handle = heap;
  UNIX_CALL(VM_UNIX_HEAP_USED_SIZE, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
VM_HeapNewTextureFit(struct vm_heap_new_texture_fit_params *params) {
  params->texture = 0;
  params->max_available = 0;
  if (WINE_UNIX_CALL(VM_UNIX_HEAP_NEW_TEXTURE_FIT, params))
    return 0;
  return params->texture;
}

WINEMETAL_API int32_t
VM_HostMemory(struct vm_host_memory_params *params) {
  uint64_t device = params->device;
  memset(params, 0, sizeof(*params));
  params->device = device;
  if (WINE_UNIX_CALL(VM_UNIX_HOST_MEMORY, params))
    return 0;
  return 1;
}

WINEMETAL_API int32_t
VM_RemapPages(struct vm_remap_pages_params *params) {
  params->done = 0;
  params->error = 0;
  if (WINE_UNIX_CALL(VM_UNIX_REMAP_PAGES, params))
    return 0;
  return params->done == params->count;
}

WINEMETAL_API int32_t
VM_PoolHeapNew(struct vm_pool_heap_params *params) {
  uint64_t device = params->device, length = params->length;
  memset(params, 0, sizeof(*params));
  params->device = device;
  params->length = length;
  if (WINE_UNIX_CALL(VM_UNIX_POOL_HEAP_NEW, params))
    return 0;
  return 1;
}

/* An empty owned request checks the unix side too, for mismatched installs. */
WINEMETAL_API int32_t
VM_NativeSyncPools(void) {
  obj_handle_t unused;
  return VM_NewCommandBuffer(0, &unused);
}

WINEMETAL_API int32_t
VM_NativePools(void) {
  return 1;
}

WINEMETAL_API int32_t
VM_ThreadQos(struct vm_thread_qos_params *params) {
  uint32_t set_class = params->set_class;
  memset(params, 0, sizeof(*params));
  params->set_class = set_class;
  if (WINE_UNIX_CALL(VM_UNIX_THREAD_QOS, params))
    return 0;
  return 1;
}

WINEMETAL_API int32_t
VM_ThreadCounts(struct vm_thread_counts_params *params) {
  uint64_t thread_id = params->thread_id;
  memset(params, 0, sizeof(*params));
  params->thread_id = thread_id;
  if (WINE_UNIX_CALL(VM_UNIX_THREAD_COUNTS, params))
    return 0;
  return 1;
}

WINEMETAL_API obj_handle_t
MTLDevice_newIndirectCommandBuffer(
    obj_handle_t device, struct WMTIndirectCommandBufferInfo *info, uint64_t max_count, enum WMTResourceOptions options
) {
  struct unixcall_mtldevice_newicb params;
  params.device = device;
  WMT_MEMPTR_SET(params.info, info);
  params.max_count = max_count;
  params.options = options;
  UNIX_CALL(143, &params);
  return params.ret;
}

WINEMETAL_API obj_handle_t
MTLDevice_newLibraryWithSource(obj_handle_t device, const char *source, uint64_t length, obj_handle_t *err_out) {
  struct unixcall_mtldevice_newlibrarywithsource params;
  params.device = device;
  WMT_MEMPTR_SET(params.source, source);
  params.length = length;
  params.ret_error = 0;
  params.ret_library = 0;
  UNIX_CALL(144, &params);
  if (err_out)
    *err_out = params.ret_error;
  return params.ret_library;
}

WINEMETAL_API void
MTLTexture_getBytes(
    obj_handle_t texture, struct WMTOrigin origin, struct WMTSize size, uint64_t level, uint64_t slice,
    struct WMTMemoryPointer data, uint64_t bytes_per_row, uint64_t bytes_per_image
) {
  // use compatible struct
  struct unixcall_mtltexture_replaceregion params;
  params.texture = texture;
  params.origin = origin;
  params.size = size;
  params.level = level;
  params.slice = slice;
  params.data = data;
  params.bytes_per_row = bytes_per_row;
  params.bytes_per_image = bytes_per_image;
  UNIX_CALL(145, &params);
}

WINEMETAL_API void
VM_SetShaderHud(obj_handle_t layer, const char *text_utf8, float progress, bool visible) {
  struct unixcall_vm_shader_hud params = {0};
  params.layer = layer;
  WMT_MEMPTR_SET(params.text_utf8, text_utf8);
  params.progress = progress;
  params.visible = visible;
  UNIX_CALL(VM_UNIX_SHADER_HUD, &params);
}

WINEMETAL_API int32_t
VM_PublishArchiveExclusive(const char *staging, const char *destination) {
  struct unixcall_vm_publish_archive params;
  WMT_MEMPTR_SET(params.staging, staging);
  WMT_MEMPTR_SET(params.destination, destination);
  if (WINE_UNIX_CALL(VM_UNIX_PUBLISH_ARCHIVE_EXCLUSIVE, &params))
    return INT32_MIN;
  return params.result;
}
