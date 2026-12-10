/* victorymetal: Metal Shader Converter (DXIL -> metallib) across the unixlib.
 * MetalVI's own addition to the winemetal layer (not from dxmt). */
#ifndef VICTORYMETAL_MSC_H
#define VICTORYMETAL_MSC_H

#include <stddef.h>
#include <stdint.h>

#ifndef WINEMETAL_API
#ifdef __WINE_PE_BUILD
#define WINEMETAL_API __declspec(dllexport)
#else
#define WINEMETAL_API
#endif
#endif

/* Unix call numbers, appended after winemetal's 146 (0..145). */
#define MSC_UNIX_COMPILE 146
#define MSC_UNIX_FREE 147
#define VM_UNIX_GPU_RESOURCE_ID 148
#define VM_UNIX_NEW_RENDER_PSO 149
#define VM_UNIX_RESIDENCY_BYTES 151
#define MSC_UNIX_COMPILE_GEOMETRY 153

/* One root parameter of the root signature victory builds per pipeline
 * (pipeline/host.rs): 32-bit constants or a root descriptor. Heaps are
 * directly indexed (SM 6.6), so there are no tables. */
/* MSC_TABLE_SRV/UAV: a descriptor table of one view at the register (how
 * root SRVs/UAVs get bounds, as the D3D12 path's one-view tables). */
enum msc_param_kind { MSC_CONSTANTS = 0, MSC_CBV = 1, MSC_SRV = 2, MSC_UAV = 3, MSC_TABLE_SRV = 4, MSC_TABLE_UAV = 5 };

struct msc_root_param {
  uint32_t kind;
  uint32_t shader_register;
  uint32_t space;
  uint32_t num_32bit_values; /* constants only */
};

/* A static sampler (D3D12_STATIC_SAMPLER_DESC's fields, as numbers). */
struct msc_static_sampler {
  uint32_t filter, address_u, address_v, address_w;
  float mip_lod_bias;
  uint32_t max_anisotropy, comparison_func, border_color;
  float min_lod, max_lod;
  uint32_t shader_register, register_space;
};

/* Where a root parameter lives in the top-level argument buffer
 * (IRResourceLocation: type is IRResourceType numbering). */
struct msc_location {
  uint32_t type, space, slot, offset;
  uint64_t size;
};
#define MSC_MAX_LOCATIONS 64
#define MSC_MAX_VERTEX_INPUTS 32

struct msc_vertex_input {
  char name[64];
  uint8_t attribute_index;
  uint8_t pad[3];
};

#define MSC_COMPAT_OVERRIDE 0x80000000u

/* stage: IRShaderStage numbering (metal_irconverter.h). */
struct msc_compile_params {
  const void *dxil;
  uint64_t dxil_len;
  const struct msc_root_param *params;
  uint32_t num_params;
  uint32_t num_samplers;
  const struct msc_static_sampler *samplers;
  uint32_t stage;
  uint32_t reserved;
  /* out: metallib bytes (unix malloc, give back with MSC_Free) */
  void *metallib;
  uint64_t metallib_len;
  /* out: compute or mesh threadgroup size from the reflection */
  uint32_t threadgroup[3];
  /* out: the metallib's entry point name */
  char entry[256];
  /* out: the top-level argument buffer layout of the root signature */
  uint32_t num_locations;
  uint32_t top_level_size;
  struct msc_location locations[MSC_MAX_LOCATIONS];
  /* out: vertex/mesh reflection extras */
  uint32_t needs_draw_params;
  uint32_t payload_memory_length;
  uint32_t num_vertex_inputs;
  /* in: MSC_COMPAT_OVERRIDE | an IRCompatibilityFlags mask for this compile
   * only (VICTORY_AB), else 0 for VICTORY_MSC_COMPAT_FLAGS; out: 0 once applied */
  uint32_t compat_override;
  struct msc_vertex_input vertex_inputs[MSC_MAX_VERTEX_INPUTS];
  /* out: 0 on success; otherwise error holds a message */
  int32_t ret;
  char error[1024];
};

struct msc_free_params {
  void *ptr;
};

struct msc_input_element {
  const char *semantic;
  uint32_t semantic_index, format, slot, offset, per_instance, step_rate;
};

struct msc_stage_in_params {
  struct msc_compile_params *compile;
  const struct msc_input_element *elements;
  uint32_t count;
  void *metallib;
  uint64_t metallib_len;
};

struct msc_geometry_params {
  struct msc_stage_in_params stage_in;
  uint32_t vertex_output_size;
  uint32_t max_input_primitives;
  uint32_t max_payload_size;
  uint32_t gs_instances;
};

/* gpuResourceID of a texture or sampler state (argument-buffer capable),
 * for descriptor entries; 0 for anything else. */
struct vm_resource_id_params {
  uint64_t handle;
  uint64_t ret;
};

struct vm_color_attachment {
  uint32_t pixel_format;
  uint8_t blending_enabled;
  uint8_t src_rgb;
  uint8_t dst_rgb;
  uint8_t op_rgb;
  uint8_t src_alpha;
  uint8_t dst_alpha;
  uint8_t op_alpha;
  uint8_t write_mask;
};

struct vm_vertex_attr {
  uint32_t attribute_index;
  uint32_t format;
  uint32_t offset;
  uint32_t buffer_index;
};

struct vm_vertex_layout {
  uint32_t buffer_index;
  uint32_t stride;
  uint32_t step_function;
  uint32_t step_rate;
};

enum vm_render_archive_mode {
  VM_RENDER_ARCHIVE_NONE = 0,
  VM_RENDER_ARCHIVE_LOOKUP = 1,
  VM_RENDER_ARCHIVE_COLLECT = 2,
  VM_RENDER_ARCHIVE_HIT = 3,
  VM_RENDER_ARCHIVE_ADDED = 4,
};

struct vm_render_pso_params {
  uint64_t device;
  uint64_t vertex_function;
  uint64_t fragment_function;
  struct vm_color_attachment colors[8];
  uint32_t depth_pixel_format;
  uint32_t stencil_pixel_format;
  uint32_t topology_class;
  uint32_t archive_mode; /* formerly zero padding; replaced with the outcome */
  uint8_t sample_count;
  uint8_t alpha_to_coverage;
  uint8_t rasterization_enabled;
  uint8_t num_attrs;
  uint8_t num_layouts;
  uint8_t lookup_archive_count; /* zero for callers with only a single archive handle */
  uint8_t pad1[2];
  struct vm_vertex_attr attrs[32];
  struct vm_vertex_layout layouts[32];
  uint64_t ret_pso;
  uint64_t ret_error;
  uint64_t archive; /* collector or first lookup handle for older bridges */
  const uint64_t *lookup_archives;
};

#ifndef __cplusplus
_Static_assert(_Alignof(struct vm_render_pso_params) == 8, "render PSO parameter alignment");
_Static_assert(sizeof(struct vm_render_pso_params) == 1200, "render PSO parameter size");
_Static_assert(offsetof(struct vm_render_pso_params, archive_mode) == 132, "render PSO archive mode");
_Static_assert(offsetof(struct vm_render_pso_params, lookup_archive_count) == 141, "render PSO lookup count");
_Static_assert(offsetof(struct vm_render_pso_params, attrs) == 144, "render PSO vertex attributes");
_Static_assert(offsetof(struct vm_render_pso_params, layouts) == 656, "render PSO vertex layouts");
_Static_assert(offsetof(struct vm_render_pso_params, ret_pso) == 1168, "render PSO result");
_Static_assert(offsetof(struct vm_render_pso_params, ret_error) == 1176, "render PSO error");
_Static_assert(offsetof(struct vm_render_pso_params, archive) == 1184, "render PSO archive handle");
_Static_assert(offsetof(struct vm_render_pso_params, lookup_archives) == 1192, "render PSO lookup handles");
#endif

struct vm_residency_params {
  uint64_t handle;
  uint64_t bytes;
};

WINEMETAL_API uint64_t VM_GpuResourceID(uint64_t handle);
WINEMETAL_API int VM_ResidencyBytes(uint64_t handle, uint64_t *bytes);
WINEMETAL_API uint64_t VM_NewRenderPipelineWithVertex(struct vm_render_pso_params *params);

WINEMETAL_API int MSC_Compile(struct msc_compile_params *params);
WINEMETAL_API int MSC_CompileGeometry(struct msc_geometry_params *params);
WINEMETAL_API void MSC_Free(void *ptr);

#endif
