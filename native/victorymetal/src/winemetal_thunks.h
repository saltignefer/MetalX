
#ifndef __WINEMETAL_THUNKS_H
#define __WINEMETAL_THUNKS_H

#include "winemetal.h"

#define VM_UNIX_HEAP_MAX_AVAILABLE_SIZE 161
#define VM_UNIX_HEAP_USED_SIZE 162
/* 163 is VM_UNIX_ENCODE_PASSES (pass.h). */
#define VM_UNIX_HEAP_NEW_TEXTURE_FIT 164
/* 165-167 are VM_UNIX_RT_CAPS, VM_UNIX_RT_PREPARE and
 * VM_UNIX_ENCODE_ACCEL_PASS (rt.h). */
#define VM_UNIX_HOST_MEMORY 168
#define VM_UNIX_POOL_HEAP_NEW 169
/* The second U1 reservation: U1 (t3/a-on-main) takes 169 alone. */
#define VM_UNIX_THREAD_QOS 170
/* 171 is VM_UNIX_GPU_PROFILE (gpu_profile.h). */
#define VM_UNIX_REMAP_PAGES 172
/* 173 and 174 are taken on other lines: VM_UNIX_COMPUTE_PSO_LIMITS
 * (t3/a-u1-metal-pool) and VM_UNIX_THREAD_TIERS (t3/thread-tiers). */
#define VM_UNIX_THREAD_COUNTS 175
/* 176 is VM_UNIX_HOST_REGION and 177 VM_UNIX_RELEASE_OBJECTS on other lines. */
#define VM_UNIX_NEW_COMPUTE_PSO_TG_CAP 178
#define VM_UNIX_NEW_MESH_PSO_TG_CAP 179

#pragma pack(push, 8)

struct unixcall_generic_obj_ret {
  obj_handle_t ret;
};

struct unixcall_generic_obj_noret {
  obj_handle_t handle;
};

struct unixcall_generic_obj_obj_ret {
  obj_handle_t handle;
  obj_handle_t ret;
};

struct unixcall_generic_obj_uint64_obj_ret {
  obj_handle_t handle;
  uint64_t arg;
  obj_handle_t ret;
};

struct unixcall_generic_obj_uint64_ret {
  obj_handle_t handle;
  uint64_t ret;
};

struct unixcall_generic_obj_uint64_noret {
  obj_handle_t handle;
  uint64_t arg;
};

struct unixcall_generic_obj_ptr_noret {
  obj_handle_t handle;
  struct WMTMemoryPointer arg;
};

struct unixcall_generic_obj_constptr_noret {
  obj_handle_t handle;
  struct WMTConstMemoryPointer arg;
};

struct unixcall_generic_obj_obj_uint64_noret {
  obj_handle_t handle;
  obj_handle_t arg0;
  uint64_t arg1;
};

struct unixcall_generic_obj_uint64_uint64_ret {
  obj_handle_t handle;
  uint64_t arg;
  uint64_t ret;
};

struct unixcall_nsstring_getcstring {
  obj_handle_t str;
  uint64_t buffer_ptr;
  uint64_t max_length;
  enum WMTStringEncoding encoding;
  uint32_t ret;
};

struct unixcall_mtldevice_newbuffer {
  obj_handle_t device;
  struct WMTMemoryPointer info;
  obj_handle_t ret;
};

struct unixcall_mtldevice_newsamplerstate {
  obj_handle_t device;
  struct WMTMemoryPointer info;
  obj_handle_t ret;
};

struct unixcall_mtldevice_newdepthstencilstate {
  obj_handle_t device;
  struct WMTConstMemoryPointer info;
  obj_handle_t ret;
};

struct unixcall_mtldevice_newtexture {
  obj_handle_t device;
  struct WMTMemoryPointer info;
  obj_handle_t ret;
};

struct unixcall_mtlbuffer_newtexture {
  obj_handle_t buffer;
  struct WMTMemoryPointer info;
  uint64_t offset;
  uint64_t bytes_per_row;
  obj_handle_t ret;
};

struct unixcall_mtltexture_newtextureview {
  obj_handle_t texture;
  enum WMTPixelFormat format;
  enum WMTTextureType texture_type;
  uint16_t level_start;
  uint16_t level_count;
  uint16_t slice_start;
  uint16_t slice_count;
  struct WMTTextureSwizzleChannels swizzle;
  obj_handle_t ret;
  uint64_t gpu_resource_id;
};

struct unixcall_mtldevice_newlibrary {
  obj_handle_t device;
  obj_handle_t data;
  obj_handle_t ret_error;
  obj_handle_t ret_library;
};

struct unixcall_mtldevice_newlibrarywithsource {
  obj_handle_t device;
  struct WMTConstMemoryPointer source;
  uint64_t length;
  obj_handle_t ret_error;
  obj_handle_t ret_library;
};

struct unixcall_mtldevice_newcomputepso {
  obj_handle_t device;
  struct WMTConstMemoryPointer info;
  obj_handle_t ret_error;
  obj_handle_t ret_pso;
};

/* Selector 29 reads exactly these 32 bytes of WMTComputePipelineInfo: an EXE and a
 * victorymetal of different builds agree on them. */
_Static_assert(sizeof(struct WMTComputePipelineInfo) == 32, "selector 29 ABI");

/* VM_UNIX_NEW_COMPUTE_PSO_TG_CAP: selector 29's call with the threadgroup cap
 * beside the info (VM_NewComputePipelineTgCap2). */
struct unixcall_vm_newcomputepso_tgcap {
  obj_handle_t device;
  struct WMTConstMemoryPointer info;
  uint32_t max_total_threads;
  /* out: the made pipeline's maxTotalThreadsPerThreadgroup, 0 when none was made */
  uint32_t ret_max_total_threads;
  obj_handle_t ret_error;
  obj_handle_t ret_pso;
};
_Static_assert(sizeof(struct unixcall_vm_newcomputepso_tgcap) == 40, "tg cap params ABI");

struct unixcall_mtldevice_newrenderpso {
  obj_handle_t device;
  struct WMTConstMemoryPointer info;
  obj_handle_t ret_error;
  obj_handle_t ret_pso;
};

struct unixcall_mtldevice_newmeshrenderpso {
  obj_handle_t device;
  struct WMTConstMemoryPointer info;
  obj_handle_t ret_error;
  obj_handle_t ret_pso;
};

struct unixcall_geometry_pso {
  struct unixcall_mtldevice_newmeshrenderpso pipeline;
  struct WMTConstMemoryPointer functions;
};

/* Selectors 35 and 154 read exactly these bytes in every build: an EXE and a
 * victorymetal of different builds agree on them. */
_Static_assert(sizeof(struct WMTMeshRenderPipelineInfo) == 176, "selector 35 ABI");
_Static_assert(sizeof(struct unixcall_mtldevice_newmeshrenderpso) == 32, "selector 35 params ABI");
_Static_assert(sizeof(struct unixcall_geometry_pso) == 40, "selector 154 params ABI");

/* VM_NewMeshPipelineTgCap2's flags: the descriptor keeps Metal's default limits
 * (no maxTotalThreads...), but the made pipeline must still hold max_mesh_threads
 * and max_object_threads, else it is released and never collected. The retry of
 * a pipeline the caps could not make. */
#define VM_MESH_TG_CAP_UNCAPPED 0x1

/* VM_UNIX_NEW_MESH_PSO_TG_CAP: selector 35's call with the mesh and object
 * threadgroup caps beside the info (VM_NewMeshPipelineTgCap2). */
struct unixcall_vm_newmeshpso_tgcap {
  obj_handle_t device;
  struct WMTConstMemoryPointer info;
  /* the threads each draw dispatches per mesh / object group, 0 for no bound:
   * the descriptor's maxTotalThreadsPerMeshThreadgroup / ...ObjectThreadgroup
   * unless flags holds VM_MESH_TG_CAP_UNCAPPED, and in either case the least a
   * made pipeline must hold to be kept */
  uint32_t max_mesh_threads;
  uint32_t max_object_threads;
  uint32_t flags; /* VM_MESH_TG_CAP_* */
  uint32_t reserved;
  /* out: the made pipeline's own two limits, 0 when none was made */
  uint32_t ret_max_mesh_threads;
  uint32_t ret_max_object_threads;
  obj_handle_t ret_error;
  obj_handle_t ret_pso;
};
/* bf57bfe3's selector 179 took 48 bytes (no flags) under the export
 * VM_NewMeshPipelineTgCap and the probe bit 0x400: the 56-byte call has its own
 * export (VM_NewMeshPipelineTgCap2), probe bit (VM_THREAD_QOS_MESH_TG_CAP_E2E)
 * and HELLO bit (SB_HELLO_SEL_179), and a split daemon refuses any other length. */
_Static_assert(sizeof(struct unixcall_vm_newmeshpso_tgcap) == 56, "mesh tg cap params ABI");

struct unixcall_generic_obj_cmd_noret {
  obj_handle_t encoder;
  struct WMTConstMemoryPointer cmd_head;
};

struct unixcall_mtltexture_replaceregion {
  obj_handle_t texture;
  struct WMTOrigin origin;
  struct WMTSize size;
  uint64_t level;
  uint64_t slice;
  struct WMTMemoryPointer data;
  uint64_t bytes_per_row;
  uint64_t bytes_per_image;
};

struct unixcall_generic_obj_obj_noret {
  obj_handle_t handle;
  obj_handle_t arg;
};

struct unixcall_generic_obj_obj_obj_noret {
  obj_handle_t handle;
  obj_handle_t arg0;
  obj_handle_t arg1;
};

struct unixcall_generic_obj_obj_obj_uint64_ret {
  obj_handle_t handle;
  obj_handle_t arg0;
  obj_handle_t arg1;
  uint64_t ret;
};

struct unixcall_generic_obj_obj_double_noret {
  obj_handle_t handle;
  obj_handle_t arg0;
  double arg1;
};

struct unixcall_mtlcapturemanager_startcapture {
  obj_handle_t capture_manager;
  struct WMTMemoryPointer info;
  bool ret;
};

struct unixcall_mtldevice_newfxtemporalscaler {
  obj_handle_t device;
  struct WMTConstMemoryPointer info;
  obj_handle_t ret;
};

struct unixcall_mtldevice_newfxspatialscaler {
  obj_handle_t device;
  struct WMTConstMemoryPointer info;
  obj_handle_t ret;
};

struct unixcall_mtlcommandbuffer_temporal_scale {
  obj_handle_t cmdbuf;
  obj_handle_t scaler;
  obj_handle_t color;
  obj_handle_t output;
  obj_handle_t depth;
  obj_handle_t motion;
  obj_handle_t exposure;
  obj_handle_t fence;
  struct WMTConstMemoryPointer props;
};

struct unixcall_mtlcommandbuffer_spatial_scale {
  obj_handle_t cmdbuf;
  obj_handle_t scaler;
  obj_handle_t color;
  obj_handle_t output;
  obj_handle_t fence;
};

struct unixcall_nsstring_string {
  struct WMTConstMemoryPointer buffer_ptr;
  enum WMTStringEncoding encoding;
  obj_handle_t ret;
};

struct unixcall_create_metal_view_from_hwnd {
  uint64_t hwnd;
  obj_handle_t device;
  obj_handle_t ret_view;
  obj_handle_t ret_layer;
};

struct unixcall_enumerate {
  obj_handle_t enumerable;
  uint64_t start;
  uint64_t buffer_size;
  struct WMTMemoryPointer buffer;
  uint64_t ret_read;
};

struct unixcall_mtllibrary_newfunction_with_constants {
  obj_handle_t library;
  struct WMTConstMemoryPointer name;
  struct WMTConstMemoryPointer constants;
  uint64_t num_constants;
  obj_handle_t ret;
  obj_handle_t ret_error;
};

struct unixcall_query_display_setting {
  uint64_t display_id;
  enum WMTColorSpace colorspace;
  struct WMTMemoryPointer hdr_metadata;
  bool ret;
};

struct unixcall_update_display_setting {
  uint64_t display_id;
  enum WMTColorSpace colorspace;
  struct WMTConstMemoryPointer hdr_metadata;
};

struct unixcall_query_display_setting_for_layer {
  obj_handle_t layer;
  uint64_t version;
  enum WMTColorSpace colorspace;
  struct WMTMemoryPointer hdr_metadata;
  struct WMTEDRValue edr_value;
};

struct unixcall_mtlbuffer_updatecontents {
  obj_handle_t buffer;
  uint64_t offset;
  struct WMTConstMemoryPointer data;
  uint64_t length;
};

struct unixcall_mtlsharedevent_setevent {
  obj_handle_t shared_event;
  obj_handle_t event_handle;
  obj_handle_t shared_event_listener;
  uint64_t value;
};

struct unixcall_mtlsharedevent_createmachport {
  obj_handle_t event;
  uint32_t ret_mach_port;
};

struct unixcall_mtldevice_newsharedeventwithmachport {
  obj_handle_t device;
  uint32_t mach_port;
  obj_handle_t ret_event;
};

struct unixcall_get_os_version {
  uint64_t ret_major;
  uint64_t ret_minor;
  uint64_t ret_patch;
};

struct unixcall_mtldevice_newbinaryarchive {
  obj_handle_t device;
  struct WMTConstMemoryPointer url;
  obj_handle_t ret_archive;
  obj_handle_t ret_error;
};

struct unixcall_mtlbinaryarchive_serialize {
  obj_handle_t archive;
  struct WMTConstMemoryPointer url;
  obj_handle_t ret_error;
};

struct unixcall_cache_alloc_init {
  struct WMTConstMemoryPointer path;
  uint64_t version;
  obj_handle_t ret_cache;
};

struct unixcall_cache_get {
  obj_handle_t cache;
  struct WMTConstMemoryPointer key;
  uint64_t key_length;
  obj_handle_t ret_data;
};

struct unixcall_cache_set {
  obj_handle_t cache;
  struct WMTConstMemoryPointer key;
  uint64_t key_length;
  obj_handle_t value_data;
};

struct unixcall_setmetalcachepath {
  struct WMTConstMemoryPointer path;
  uint64_t ret_success;
};

struct unixcall_bootstrap {
  char name[128];
  uint32_t mach_port;
  uint32_t reserved;
};

struct unixcall_mtlsharedevent_waituntilsignaledvalue {
  obj_handle_t event;
  uint64_t value;
  uint64_t timeout_ms;
  bool ret_timeout;
};

struct unixcall_mtlcountersamplebuffer_newtimestampbuffer {
  obj_handle_t device;
  uint32_t sample_count;
  uint32_t shared;
  obj_handle_t ret;
};

struct unixcall_mtlcountersamplebuffer_resolvecounterrange {
  obj_handle_t sample_buffer;
  uint32_t start;
  uint32_t len;
  struct WMTMemoryPointer data_out;
  uint64_t data_length;
};

struct unixcall_mtlcommandbuffer_blitcommandencoderwithsamplebuffers {
  obj_handle_t cmdbuf;
  struct WMTMemoryPointer attachments;
  uint64_t num_attachments;
  obj_handle_t ret;
};

struct unixcall_mtldevice_newresidencyset {
  obj_handle_t device;
  uint64_t init_capacity;
  obj_handle_t ret_error;
  obj_handle_t ret_set;
};

struct unixcall_mtlresidencyset_addallocations {
  obj_handle_t set;
  struct WMTConstMemoryPointer allocations;
  uint64_t count;
};

struct unixcall_mtldevice_newheap {
  obj_handle_t device;
  struct WMTConstMemoryPointer info;
  obj_handle_t ret;
};

struct unixcall_mtldevice_heapbuffersizeandalign {
  obj_handle_t device;
  uint64_t length;
  enum WMTResourceOptions options;
  uint32_t ret_size;
  uint32_t ret_align;
};

struct unixcall_mtldevice_heaptexturesizeandalign {
  obj_handle_t device;
  struct WMTMemoryPointer info;
  uint32_t ret_size;
  uint32_t ret_align;
};

struct unixcall_mtlheap_newbuffer {
  obj_handle_t heap;
  struct WMTMemoryPointer info;
  uint64_t offset;
  obj_handle_t ret;
};

struct unixcall_mtlheap_newtexture {
  obj_handle_t heap;
  struct WMTMemoryPointer info;
  uint64_t offset;
  obj_handle_t ret;
};

struct unixcall_mtldevice_newicb {
  obj_handle_t device;
  struct WMTMemoryPointer info;
  uint64_t max_count;
  uint64_t options;
  obj_handle_t ret;
};

#define VM_UNIX_SHADER_HUD 152
#define VM_UNIX_RENDER_PIPELINE_GEOMETRY 154
#define VM_UNIX_PUBLISH_ARCHIVE_EXCLUSIVE 155

struct unixcall_vm_publish_archive {
  struct WMTConstMemoryPointer staging;
  struct WMTConstMemoryPointer destination;
  int32_t result;
};

WINEMETAL_API int32_t VM_PublishArchiveExclusive(const char *staging, const char *destination);

struct unixcall_vm_shader_hud {
  obj_handle_t layer;
  struct WMTConstMemoryPointer text_utf8;
  float progress;
  bool visible;
};

/* maxAvailableSizeWithAlignment: and, when the texture fits, newTexture
 * on the heap with automatic placement, in one unix call. Layout is shared
 * with victory-metal's heap_fit.rs. */
struct vm_heap_new_texture_fit_params {
  /* in: the heap. */
  uint64_t heap;
  /* in/out: struct WMTTextureInfo * (gpu_resource_id written back). */
  uint64_t info;
  /* in: the texture's size and (power of two) alignment, from
   * heapTextureSizeAndAlign. */
  uint64_t size;
  uint64_t align;
  /* out: the +1 texture, or 0. */
  uint64_t texture;
  /* out: maxAvailableSizeWithAlignment:align before allocating. */
  uint64_t max_available;
};

_Static_assert(sizeof(struct vm_heap_new_texture_fit_params) == 48, "heap fit params layout");

/* The texture (+1) or 0; params->max_available says whether it fit. */
WINEMETAL_API obj_handle_t VM_HeapNewTextureFit(struct vm_heap_new_texture_fit_params *params);

/* VM_HostMemory: what the host has left for memory the GPU pins, from
 * public Mach, sysctl, Metal and IORegistry queries. Bytes throughout; a
 * field whose VM_HOST_* bit is clear in `valid` could not be read. */
#define VM_HOST_VM 1         /* host_statistics64(HOST_VM_INFO64) fields */
#define VM_HOST_PHYSICAL 2   /* hw.memsize */
#define VM_HOST_SWAP 4       /* vm.swapusage */
#define VM_HOST_LEVEL 8      /* kern.memorystatus_level, kern.memorystatus_vm_pressure_level */
#define VM_HOST_DEVICE 16    /* the device's allocated size and working set */
#define VM_HOST_GPU_IN_USE 32 /* IOAccelerator PerformanceStatistics "In use system memory" */

struct vm_host_memory_params {
  /* in: the MTLDevice, or 0. */
  uint64_t device;
  /* out: VM_HOST_* bits. */
  uint64_t valid;
  uint64_t physical;
  uint64_t free;
  uint64_t inactive;
  uint64_t speculative;
  uint64_t purgeable;
  uint64_t wired;
  /* Memory the compressor occupies. */
  uint64_t compressed;
  uint64_t swap_total;
  uint64_t swap_used;
  /* kern.memorystatus_level: percent of memory available. */
  uint64_t free_percent;
  /* kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical. */
  uint64_t pressure_level;
  /* The device's currentAllocatedSize and recommendedMaxWorkingSetSize. */
  uint64_t gpu_allocated;
  uint64_t gpu_recommended;
  /* What the GPU has in use for every process, this one included. */
  uint64_t gpu_in_use;
};

_Static_assert(sizeof(struct vm_host_memory_params) == 128, "host memory params layout");

/* 1 and *params filled in, or 0 (the unix side lacks the call). */
WINEMETAL_API int32_t VM_HostMemory(struct vm_host_memory_params *params);

/* VM_RemapPages: replaces what ranges of this process show without Wine
 * (no view of its own, no wineserver request, no virtual-memory lock), one
 * PE->unix call for the batch. Each range is replaced in one step: shared
 * with the same bytes of `src` (mach_vm_remap, copy = FALSE,
 * VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE), or with no access when `src` is 0
 * (anonymous memory whose maximum protection is none, so no mprotect opens
 * it). Addresses and lengths are host pages (16 KiB) at least. Wine still
 * believes what it mapped there. */
struct vm_remap_range {
  uint64_t dst;
  uint64_t src;
  uint64_t len;
};

_Static_assert(sizeof(struct vm_remap_range) == 24, "remap range layout");

struct vm_remap_pages_params {
  /* in: `count` struct vm_remap_range, done in order. */
  uint64_t ranges;
  uint32_t count;
  /* out: ranges replaced; the first that fails stops the batch. */
  uint32_t done;
  /* out: the failing range's kern_return_t, else 0. */
  int32_t error;
  uint32_t pad;
};

_Static_assert(sizeof(struct vm_remap_pages_params) == 24, "remap params layout");

/* 1 if every range was replaced; 0 if one failed (params->done before it,
 * params->error). */
WINEMETAL_API int32_t VM_RemapPages(struct vm_remap_pages_params *params);

/* VM_PoolHeapNew: memory for a section of the title's physical page pool
 * (xmem, VICTORY_XMEM_METAL_POOL=1). A Shared placement heap of at least
 * `length` bytes (untracked, maxCompatiblePlacementSparsePageSize 64 KiB
 * where the system has it) and one buffer over all of it from offset 0:
 * the buffer's contents are the pool's pages, its gpuAddress their GPU
 * address. Both are +1, for the caller to release. */
#define VM_POOL_HEAP_OK 0
#define VM_POOL_HEAP_TOO_LARGE 1      /* 0, or over maxBufferLength */
#define VM_POOL_HEAP_HEAP_REFUSED 2   /* newHeapWithDescriptor: nil */
#define VM_POOL_HEAP_BUFFER_REFUSED 3 /* newBufferWithLength:options:offset: nil */
#define VM_POOL_HEAP_NO_CONTENTS 4    /* the buffer has no CPU address */

struct vm_pool_heap_params {
  /* in: the MTLDevice and the bytes wanted. */
  uint64_t device;
  uint64_t length;
  /* out: the MTLHeap and its buffer (0 unless status is VM_POOL_HEAP_OK). */
  uint64_t heap;
  uint64_t buffer;
  uint64_t contents;
  uint64_t gpu_address;
  /* out: heap.size, and the device's maxBufferLength. */
  uint64_t heap_size;
  uint64_t max_buffer_length;
  /* out: nanoseconds in newHeapWithDescriptor and in the buffer's creation. */
  uint64_t create_ns;
  uint64_t backing_ns;
  /* out: VM_POOL_HEAP_*. */
  uint32_t status;
  uint32_t pad;
};

_Static_assert(sizeof(struct vm_pool_heap_params) == 88, "pool heap params layout");

/* 1 and *params filled in, or 0 (the unix side lacks the call). */
WINEMETAL_API int32_t VM_PoolHeapNew(struct vm_pool_heap_params *params);

/* 1: the unix side drains an autorelease pool of its own around every +1
 * creator (newTexture, newTextureView, newBuffer, newHeap, newSamplerState,
 * heapTextureSizeAndAlign), so the PE side needs none around them. */
WINEMETAL_API int32_t VM_NativePools(void);

/* VM_ThreadQos: the calling thread's macOS scheduling, read and optionally
 * set (pthread_set_qos_class_self_np), with what the process's role is
 * (TASK_CATEGORY_POLICY: 1 frontmost application, 2 a UI application that
 * is not frontmost, ...). No AppKit. Fields whose VM_THREAD_QOS_* bit is
 * clear in `valid` could not be read. */
#define VM_THREAD_QOS_SCHED 1      /* pthread_getschedparam */
#define VM_THREAD_QOS_TIERS 2      /* THREAD_LATENCY_QOS_POLICY, THREAD_THROUGHPUT_QOS_POLICY */
#define VM_THREAD_QOS_TASK_ROLE 4  /* TASK_CATEGORY_POLICY */
/* set_error is EPERM and the class's Mach tiers were set instead
 * (VICTORY_METAL_THREAD_QOS_FALLBACK=1); the tiers read back are those. */
#define VM_THREAD_QOS_TIER_FALLBACK 8
/* Not a reading, and the one bit `valid` also carries in: asked (set on the
 * way in), it comes back set only when every unix call table this process's
 * selector 178 goes through holds VM_UNIX_NEW_COMPUTE_PSO_TG_CAP. A table
 * without it (176 entries, before W12-200) never sets the bit, and calling
 * past its end would jump through whatever follows it, so
 * VM_NewComputePipelineTgCap2 asks here first. Under the split bridge
 * VM_ThreadQos runs in the proxy, which keeps the bit only when the daemon's
 * table holds the selector too (SB_CTL_HELLO a2, split_proxy.m thread_qos),
 * starting the daemon if it is not up yet; a call that does not ask never
 * reaches the daemon. 0x100 is retired: a4289334 set it from the proxy's own
 * table alone. */
#define VM_THREAD_QOS_TG_CAP_E2E 0x200
/* The same question for selector 179 (VM_UNIX_NEW_MESH_PSO_TG_CAP,
 * VM_NewMeshPipelineTgCap2) with its 56-byte params: set only when every table
 * the call goes through holds that 179 (a split daemon's SB_CTL_HELLO
 * SB_HELLO_SEL_179). Asked on its own; only a call asking 0x200 or 0x800
 * reaches the daemon. 0x400 is retired: bf57bfe3 answered it for a 48-byte 179
 * (no flags), which this table's handler would read and write past. */
#define VM_THREAD_QOS_MESH_TG_CAP_E2E 0x800

struct vm_thread_qos_params {
  /* in: a QOS_CLASS_* to set, or 0 to read only. */
  uint32_t set_class;
  /* out: pthread_get_qos_class_np before and after, with their relative
   * priorities. */
  uint32_t before;
  int32_t before_relpri;
  uint32_t after;
  int32_t after_relpri;
  /* out: pthread_set_qos_class_self_np's result (an errno), 0 if not asked;
   * an EPERM with VM_THREAD_QOS_TIER_FALLBACK set in `valid` had the tiers
   * set instead. */
  int32_t set_error;
  /* out: pthread_getschedparam after the change. */
  int32_t sched_policy;
  int32_t sched_priority;
  /* out: the Mach tiers Wine's server sets from the Windows priority
   * (LATENCY_QOS_TIER_* and THROUGHPUT_QOS_TIER_* as integer_t). */
  int32_t latency_tier;
  int32_t throughput_tier;
  /* out: task_role_t. */
  int32_t task_role;
  /* out: VM_THREAD_QOS_* bits. */
  uint32_t valid;
  /* out: pthread_threadid_np, the id `ps -M` and spindump show. */
  uint64_t thread_id;
};

_Static_assert(sizeof(struct vm_thread_qos_params) == 56, "thread QoS params layout");

/* 1 and *params filled in, or 0 (the unix side lacks the call). */
WINEMETAL_API int32_t VM_ThreadQos(struct vm_thread_qos_params *params);

/* VM_ThreadCounts: a thread's CPU counters per performance level, cumulative
 * since it started (proc_pidinfo PROC_PIDTHREADCOUNTS on this process; level
 * 0 is the performance cluster). One syscall, any thread of the process: the
 * A/B switch reads the submit thread's at every 3D present (VICTORY_AB). */
#define VM_THREAD_COUNTS_LEVELS 4

struct vm_thread_counts_params {
  /* in: the thread (pthread_threadid_np), or 0 for the calling thread;
   * out: the thread read. */
  uint64_t thread_id;
  /* out: levels filled in; 0 if the read failed (see `error`). */
  uint32_t levels;
  /* out: the errno of the failed read, else 0. */
  int32_t error;
  uint64_t instructions[VM_THREAD_COUNTS_LEVELS];
  uint64_t cycles[VM_THREAD_COUNTS_LEVELS];
  /* out: CPU time, user and system, in nanoseconds (PROC_PIDTHREADID64INFO;
   * 0 if that read failed). */
  uint64_t user_ns;
  uint64_t system_ns;
};

_Static_assert(sizeof(struct vm_thread_counts_params) == 96, "thread counts params layout");

/* 1 and *params filled in (check `levels`), or 0 (the unix side lacks the call). */
WINEMETAL_API int32_t VM_ThreadCounts(struct vm_thread_counts_params *params);

#pragma pack(pop)

#endif
