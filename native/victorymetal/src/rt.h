/* victorymetal: Metal acceleration structures in three batched unix calls
 * (native RT, M0 contract C1). MetalVI's own addition to the winemetal
 * layer (not from dxmt).
 *
 * Every unix call is a Wine and Rosetta round trip, so each entry point
 * takes a whole batch: VM_RtPrepare sizes and makes N acceleration
 * structures in one MTLHeap, VM_EncodeAccelerationStructurePass encodes a
 * frame's builds (BLAS, split, TLAS) into one command buffer. Layout is
 * shared with victory-metal's accel.rs. */
#ifndef VICTORYMETAL_RT_H
#define VICTORYMETAL_RT_H

#include <stddef.h>
#include <stdint.h>

#ifndef WINEMETAL_API
#ifdef __WINE_PE_BUILD
#define WINEMETAL_API __declspec(dllexport)
#else
#define WINEMETAL_API
#endif
#endif

typedef uint64_t obj_handle_t; /* winemetal.h */

/* 163 VM_EncodePasses (pass.h), 164 VM_HeapNewTextureFit (winemetal_thunks.h) */
#define VM_UNIX_RT_CAPS 165
#define VM_UNIX_RT_PREPARE 166
#define VM_UNIX_ENCODE_ACCEL_PASS 167
#define VM_RT_ABI_VERSION 1

#pragma pack(push, 8)

struct vm_rt_caps_params {          /* 40 B */
  obj_handle_t device;              /* in */
  uint32_t abi_version;             /* out: VM_RT_ABI_VERSION */
  uint32_t supports_raytracing;     /* out: [device supportsRaytracing] */
  uint64_t buffer_offset_alignment; /* out: what vertexBufferOffset must honour */
  uint64_t heap_as_alignment;       /* out: heapAccelerationStructureSizeAndAlign of a 1-triangle BLAS */
  uint32_t row_major_instances;     /* out: instanceTransformationMatrixLayout available (macOS 15+) */
  uint32_t pad;
};

enum vm_rt_kind { VM_RT_BLAS_TRIANGLES = 1, VM_RT_BLAS_BOXES = 2, VM_RT_TLAS_INDIRECT = 3 };
enum vm_rt_usage { VM_RT_USAGE_REFIT = 1, VM_RT_USAGE_FAST_BUILD = 2, VM_RT_USAGE_FAST_TRACE = 4 };

/* VM_RT_BLAS_BOXES reads the same record: vertex_buffer/vertex_offset are
 * the MTLAxisAlignedBoundingBox array (D3D12_RAYTRACING_AABB, 24 B),
 * vertex_stride its stride and triangle_count the box count; the index and
 * transform fields and vertex_format are ignored. */
struct vm_rt_geometry {                        /* 64 B */
  uint64_t vertex_buffer, vertex_offset;       /* MTLBuffer handle + byte offset */
  uint64_t index_buffer, index_offset;         /* 0 = non-indexed */
  uint64_t transform_buffer, transform_offset; /* 0 = none; 3x4 float, row-major */
  uint32_t vertex_stride;
  uint32_t vertex_format; /* MTLAttributeFormat: Float3, Half3 (from 4 halves), Short3Normalized */
  uint32_t triangle_count; /* 0 allowed: keeps geometry_id order */
  uint16_t index_type;     /* 0 none, 1 u16, 2 u32 */
  uint8_t opaque;          /* D3D12 GEOMETRY_FLAG_OPAQUE */
  uint8_t flags;           /* bit0 NO_DUPLICATE_ANYHIT */
};

#define VM_RT_GEOMETRY_NO_DUPLICATE_ANYHIT 0x1

/* A TLAS item's sizes are the max of its instance and indirect-instance
 * descriptors, so its builds and refits fit with or without a count buffer. */
struct vm_rt_prepare_item { /* 64 B */
  uint16_t kind, usage;
  uint32_t count;             /* BLAS: geometries; TLAS: max instances */
  uint64_t geometries;        /* BLAS: PE ptr to vm_rt_geometry[count]; TLAS: 0 */
  uint64_t out_as;            /* out: retained id<MTLAccelerationStructure> (0 if not made) */
  uint64_t out_resource_id;   /* out: gpuResourceID._impl */
  uint64_t out_size;          /* out: accelerationStructureSize */
  uint64_t out_build_scratch; /* out: buildScratchBufferSize */
  uint64_t out_refit_scratch; /* out: refitScratchBufferSize */
  uint64_t out_heap_size;     /* out: heapAccelerationStructureSizeAndAlign.size */
};

struct vm_rt_prepare_params { /* 32 B */
  obj_handle_t device, heap;  /* heap 0: sizes only, nothing made */
  uint64_t items;             /* PE ptr to vm_rt_prepare_item[count] */
  uint32_t count;
  uint32_t made;              /* out: items made before the heap filled */
};

enum vm_rt_op_type {
  VM_RT_OP_BUILD_BLAS = 1,
  VM_RT_OP_REFIT_BLAS = 2,
  VM_RT_OP_BUILD_TLAS = 3,
  VM_RT_OP_REFIT_TLAS = 4,
  VM_RT_OP_COPY = 5,
  VM_RT_OP_COPY_COMPACT = 6,
  VM_RT_OP_WRITE_COMPACTED_SIZE = 7,
  VM_RT_OP_SPLIT = 8 /* updateFence; endEncoding; new encoder; waitForFence */
};

struct vm_rt_op { /* 80 B */
  uint16_t type, usage;
  uint32_t count;
  uint64_t dst;         /* AS handle (WRITE_COMPACTED_SIZE: source AS) */
  uint64_t src;         /* refit/copy source AS; 0 = in place */
  uint64_t desc;        /* BLAS: PE ptr vm_rt_geometry[count]; TLAS: instance buffer handle */
  uint64_t desc_offset; /* TLAS: offset of 72-B MTLIndirectAccelerationStructureInstanceDescriptor[] */
  uint64_t scratch, scratch_offset;
  uint64_t aux, aux_offset; /* TLAS: u32 instance-count buffer; WRITE_COMPACTED_SIZE: u32 dst buffer */
  uint64_t reserved;        /* 0; REFIT_TLAS: VM_RT_OP_STANDIN_SCRATCH (as_async.h) */
};

struct vm_rt_encode_params { /* 56 B */
  obj_handle_t cmdbuf;
  uint64_t ops;   /* PE ptr to vm_rt_op[count] */
  uint32_t count;
  uint32_t done;  /* out: ops encoded */
  uint64_t uses;      /* PE ptr to obj_handle_t[use_count]: useResource:Read on every encoder */
  uint32_t use_count;
  uint32_t pad;
  obj_handle_t fence; /* for VM_RT_OP_SPLIT; 0 = no split allowed */
  uint64_t label;     /* const char * or 0 */
};

#pragma pack(pop)

_Static_assert(sizeof(struct vm_rt_caps_params) == 40, "rt caps layout");
_Static_assert(offsetof(struct vm_rt_caps_params, device) == 0, "rt caps layout");
_Static_assert(offsetof(struct vm_rt_caps_params, abi_version) == 8, "rt caps layout");
_Static_assert(offsetof(struct vm_rt_caps_params, supports_raytracing) == 12, "rt caps layout");
_Static_assert(offsetof(struct vm_rt_caps_params, buffer_offset_alignment) == 16, "rt caps layout");
_Static_assert(offsetof(struct vm_rt_caps_params, heap_as_alignment) == 24, "rt caps layout");
_Static_assert(offsetof(struct vm_rt_caps_params, row_major_instances) == 32, "rt caps layout");
_Static_assert(offsetof(struct vm_rt_caps_params, pad) == 36, "rt caps layout");

_Static_assert(sizeof(struct vm_rt_geometry) == 64, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, vertex_buffer) == 0, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, vertex_offset) == 8, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, index_buffer) == 16, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, index_offset) == 24, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, transform_buffer) == 32, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, transform_offset) == 40, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, vertex_stride) == 48, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, vertex_format) == 52, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, triangle_count) == 56, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, index_type) == 60, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, opaque) == 62, "rt geometry layout");
_Static_assert(offsetof(struct vm_rt_geometry, flags) == 63, "rt geometry layout");

_Static_assert(sizeof(struct vm_rt_prepare_item) == 64, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, kind) == 0, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, usage) == 2, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, count) == 4, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, geometries) == 8, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, out_as) == 16, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, out_resource_id) == 24, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, out_size) == 32, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, out_build_scratch) == 40, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, out_refit_scratch) == 48, "rt prepare item layout");
_Static_assert(offsetof(struct vm_rt_prepare_item, out_heap_size) == 56, "rt prepare item layout");

_Static_assert(sizeof(struct vm_rt_prepare_params) == 32, "rt prepare params layout");
_Static_assert(offsetof(struct vm_rt_prepare_params, device) == 0, "rt prepare params layout");
_Static_assert(offsetof(struct vm_rt_prepare_params, heap) == 8, "rt prepare params layout");
_Static_assert(offsetof(struct vm_rt_prepare_params, items) == 16, "rt prepare params layout");
_Static_assert(offsetof(struct vm_rt_prepare_params, count) == 24, "rt prepare params layout");
_Static_assert(offsetof(struct vm_rt_prepare_params, made) == 28, "rt prepare params layout");

_Static_assert(sizeof(struct vm_rt_op) == 80, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, type) == 0, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, usage) == 2, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, count) == 4, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, dst) == 8, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, src) == 16, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, desc) == 24, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, desc_offset) == 32, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, scratch) == 40, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, scratch_offset) == 48, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, aux) == 56, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, aux_offset) == 64, "rt op layout");
_Static_assert(offsetof(struct vm_rt_op, reserved) == 72, "rt op layout");

_Static_assert(sizeof(struct vm_rt_encode_params) == 56, "rt encode params layout");
_Static_assert(offsetof(struct vm_rt_encode_params, cmdbuf) == 0, "rt encode params layout");
_Static_assert(offsetof(struct vm_rt_encode_params, ops) == 8, "rt encode params layout");
_Static_assert(offsetof(struct vm_rt_encode_params, count) == 16, "rt encode params layout");
_Static_assert(offsetof(struct vm_rt_encode_params, done) == 20, "rt encode params layout");
_Static_assert(offsetof(struct vm_rt_encode_params, uses) == 24, "rt encode params layout");
_Static_assert(offsetof(struct vm_rt_encode_params, use_count) == 32, "rt encode params layout");
_Static_assert(offsetof(struct vm_rt_encode_params, pad) == 36, "rt encode params layout");
_Static_assert(offsetof(struct vm_rt_encode_params, fence) == 40, "rt encode params layout");
_Static_assert(offsetof(struct vm_rt_encode_params, label) == 48, "rt encode params layout");

/* Fills the caps of params->device. 1 when the unix side answered (even if
 * the device has no ray tracing), 0 when the call failed. */
WINEMETAL_API int32_t VM_RtCaps(struct vm_rt_caps_params *params);
/* Sizes every item and, with a heap, makes its acceleration structure
 * there, stopping at the first one the heap cannot hold. Returns made. */
WINEMETAL_API uint32_t VM_RtPrepare(struct vm_rt_prepare_params *params);
/* Encodes ops[0..count) in order into one acceleration structure encoder
 * (two or more with VM_RT_OP_SPLIT), stopping at the first op that cannot
 * be encoded, all inside one autorelease pool. Returns done. */
WINEMETAL_API uint32_t VM_EncodeAccelerationStructurePass(struct vm_rt_encode_params *params);

#endif
