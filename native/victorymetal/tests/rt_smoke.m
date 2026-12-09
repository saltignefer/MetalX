/* Acceleration structure smoke test for rt.h: calls rt_unix.m directly,
 * without Wine. build.sh builds it (x86_64, as the unixlib runs under
 * Rosetta) into build/rt_smoke. Run it by hand on a GPU worker only,
 * holding .gpu-worker.lock, never next to a running Wine; it takes under
 * 5 s:
 *   native/victorymetal/build/rt_smoke
 *
 * Heap of 64 MiB -> prepare a BLAS (2 triangles) and a TLAS (2 indirect
 * instances) -> encode BUILD_BLAS, SPLIT, BUILD_TLAS -> an MSL kernel with
 * intersection_query<instancing, triangle_data> that reaches the TLAS
 * through an IRRaytracingAccelerationStructureGPUHeader-shaped buffer (MSC's
 * indirection) -> check primitive_id, instance_id, user_id and t. Then
 * REFIT_BLAS with moved vertices (new t), WRITE_COMPACTED_SIZE +
 * COPY_COMPACT (same hit), a heap that holds one BLAS out of three
 * (made == 1), and a vertex_offset that is not a multiple of vertex_stride
 * (result only recorded, Fable risk 3). Exit status 0 when every check
 * passed. */
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/rt.h"

typedef int NTSTATUS;
extern NTSTATUS _VM_RtCaps(void *args);
extern NTSTATUS _VM_RtPrepare(void *args);
extern NTSTATUS _VM_EncodeAccelerationStructurePass(void *args);

static int failures;

static void
check(bool ok, const char *what) {
  printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok)
    failures++;
}

static void
require(bool ok, const char *what) {
  if (!ok) {
    printf("FAIL %s (cannot continue)\n", what);
    exit(1);
  }
}

static uint64_t
H(id object) {
  return (uint64_t)(uintptr_t)object;
}

static const char *kernel_source =
    "#include <metal_stdlib>\n"
    "#include <metal_raytracing>\n"
    "using namespace metal;\n"
    "using namespace raytracing;\n"
    "struct Header {\n"
    "  instance_acceleration_structure as;\n"
    "  device const uint *contributions;\n"
    "  ulong pad[6];\n"
    "};\n"
    "struct Hit { uint hit, primitive_id, instance_id, user_id; float t; uint pad[3]; };\n"
    "kernel void trace(constant Header &header [[buffer(0)]], device Hit *out [[buffer(1)]],\n"
    "                  constant packed_float3 *origins [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
    "  ray r(float3(origins[tid]), float3(0, 0, 1), 0.0f, 100.0f);\n"
    "  intersection_params params;\n"
    "  params.force_opacity(forced_opacity::non_opaque);\n"
    "  intersection_query<instancing, triangle_data> q;\n"
    "  q.reset(r, header.as, 0xff, params);\n"
    "  while (q.next()) {\n"
    "    if (q.get_candidate_intersection_type() == intersection_type::triangle)\n"
    "      q.commit_triangle_intersection();\n"
    "  }\n"
    "  Hit hit = {};\n"
    "  if (q.get_committed_intersection_type() == intersection_type::triangle) {\n"
    "    hit.hit = 1;\n"
    "    hit.primitive_id = q.get_committed_primitive_id();\n"
    "    hit.instance_id = q.get_committed_instance_id();\n"
    "    hit.user_id = q.get_committed_user_instance_id();\n"
    "    hit.t = q.get_committed_distance();\n"
    "  }\n"
    "  out[tid] = hit;\n"
    "}\n";

struct hit {
  uint32_t hit, primitive_id, instance_id, user_id;
  float t;
  uint32_t pad[3];
};

/* Two triangles in z = 0: 0 is the lower-left half of the unit square, 1 the upper-right. */
static const float triangle_vertices[2][3][3] = {
    {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
    {{1, 1, 0}, {0, 1, 0}, {1, 0, 0}},
};
/* Ray origins: instance 0 triangle 0, instance 1 (x + 10) triangle 1, a miss. */
static const float origins[3][3] = {{0.25f, 0.25f, -1}, {10.75f, 0.75f, -1}, {5, 5, -1}};
enum { RAYS = 3 };

struct scene {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLHeap> heap;
  id<MTLFence> fence;
  id<MTLComputePipelineState> pso;
  id<MTLBuffer> vertices, instances, count, scratch, header, hits, origins;
  struct vm_rt_geometry geometry;
  uint64_t blas, tlas, blas_id;
  uint64_t blas_scratch, tlas_scratch;
  bool row_major;
};

static void
write_instance(struct scene *s, unsigned i, uint64_t blas_id, float x, uint32_t user_id) {
  MTLIndirectAccelerationStructureInstanceDescriptor *d =
      (MTLIndirectAccelerationStructureInstanceDescriptor *)[s->instances contents] + i;
  memset(d, 0, sizeof(*d));
  /* Row-major 3x4 when the TLAS takes it (rt.h), else Metal's column-major 4x3. */
  float rows[3][4] = {{1, 0, 0, x}, {0, 1, 0, 0}, {0, 0, 1, 0}};
  float cols[4][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {x, 0, 0}};
  if (s->row_major)
    memcpy(&d->transformationMatrix, rows, sizeof(rows));
  else
    memcpy(&d->transformationMatrix, cols, sizeof(cols));
  d->options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
  d->mask = 0xff;
  d->userID = user_id;
  d->accelerationStructureID._impl = blas_id;
}

static uint32_t
encode(struct scene *s, struct vm_rt_op *ops, uint32_t count, const uint64_t *uses, uint32_t use_count) {
  id<MTLCommandBuffer> cb = [s->queue commandBuffer];
  struct vm_rt_encode_params params = {
      .cmdbuf = H(cb),
      .ops = (uint64_t)(uintptr_t)ops,
      .count = count,
      .uses = (uint64_t)(uintptr_t)uses,
      .use_count = use_count,
      .fence = H(s->fence),
      .label = (uint64_t)(uintptr_t) "rt_smoke",
  };
  _VM_EncodeAccelerationStructurePass(&params);
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted)
    printf("     command buffer status %ld: %s\n", (long)cb.status, cb.error.localizedDescription.UTF8String ?: "");
  return params.done;
}

static struct vm_rt_op
build_tlas_op(struct scene *s) {
  return (struct vm_rt_op){
      .type = VM_RT_OP_BUILD_TLAS,
      .count = 2,
      .dst = s->tlas,
      .desc = H(s->instances),
      .scratch = H(s->scratch),
      .scratch_offset = s->blas_scratch,
      .aux = H(s->count),
  };
}

static void
trace(struct scene *s, const uint64_t *uses, unsigned use_count, struct hit out[RAYS]) {
  memset([s->hits contents], 0xee, sizeof(struct hit) * RAYS);
  id<MTLCommandBuffer> cb = [s->queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:s->pso];
  [enc setBuffer:s->header offset:0 atIndex:0];
  [enc setBuffer:s->hits offset:0 atIndex:1];
  [enc setBuffer:s->origins offset:0 atIndex:2];
  for (unsigned i = 0; i < use_count; i++)
    [enc useResource:(id<MTLResource>)(uintptr_t)uses[i] usage:MTLResourceUsageRead];
  [enc dispatchThreads:MTLSizeMake(RAYS, 1, 1) threadsPerThreadgroup:MTLSizeMake(RAYS, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  memcpy(out, [s->hits contents], sizeof(struct hit) * RAYS);
}

static void
check_hits(const struct hit h[RAYS], float t, const char *stage) {
  char what[160];
  snprintf(what, sizeof(what), "%s: ray 0 hits instance 0 (user 7) triangle 0 at t=%.2f (got hit=%u inst=%u user=%u prim=%u t=%.3f)",
           stage, t, h[0].hit, h[0].instance_id, h[0].user_id, h[0].primitive_id, h[0].t);
  check(h[0].hit == 1 && h[0].instance_id == 0 && h[0].user_id == 7 && h[0].primitive_id == 0 && fabsf(h[0].t - t) < 1e-3f,
        what);
  snprintf(what, sizeof(what), "%s: ray 1 hits instance 1 (user 9) triangle 1 at t=%.2f (got hit=%u inst=%u user=%u prim=%u t=%.3f)",
           stage, t, h[1].hit, h[1].instance_id, h[1].user_id, h[1].primitive_id, h[1].t);
  check(h[1].hit == 1 && h[1].instance_id == 1 && h[1].user_id == 9 && h[1].primitive_id == 1 && fabsf(h[1].t - t) < 1e-3f,
        what);
  snprintf(what, sizeof(what), "%s: ray 2 misses (got hit=%u)", stage, h[2].hit);
  check(h[2].hit == 0, what);
}

static id<MTLHeap>
new_heap(id<MTLDevice> device, uint64_t size) {
  MTLHeapDescriptor *desc = [[MTLHeapDescriptor new] autorelease];
  desc.size = size;
  desc.storageMode = MTLStorageModePrivate;
  desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
  desc.type = MTLHeapTypeAutomatic;
  return [[device newHeapWithDescriptor:desc] autorelease];
}

static void
heap_fills(struct scene *s) {
  /* Big enough that heap rounding cannot fit a second one. */
  struct vm_rt_geometry big = {.vertex_stride = 12, .vertex_format = MTLAttributeFormatFloat3, .triangle_count = 4096};
  struct vm_rt_prepare_item items[3];
  for (unsigned i = 0; i < 3; i++)
    items[i] = (struct vm_rt_prepare_item){.kind = VM_RT_BLAS_TRIANGLES, .count = 1, .geometries = (uint64_t)(uintptr_t)&big};
  struct vm_rt_prepare_params sizes = {.device = H(s->device), .items = (uint64_t)(uintptr_t)items, .count = 1};
  _VM_RtPrepare(&sizes);
  check(sizes.made == 0 && items[0].out_as == 0 && items[0].out_heap_size != 0, "prepare without a heap only sizes");
  id<MTLHeap> small = new_heap(s->device, items[0].out_heap_size + items[0].out_heap_size / 2);
  require(small != nil, "small heap");
  struct vm_rt_prepare_params params = {
      .device = H(s->device), .heap = H(small), .items = (uint64_t)(uintptr_t)items, .count = 3};
  _VM_RtPrepare(&params);
  char what[96];
  snprintf(what, sizeof(what), "a heap for one BLAS makes 1 of 3 (made %u)", params.made);
  check(params.made == 1 && items[0].out_as && !items[1].out_as && !items[2].out_as, what);
  for (unsigned i = 0; i < 3; i++)
    [(id)(uintptr_t)items[i].out_as release];
}

static void
unaligned_vertex_offset(struct scene *s) {
  /* Fable risk 3: the title's vertex offsets need not be multiples of the
   * stride. Recorded, not judged: a failure here is information. */
  id<MTLBuffer> shifted = [[s->device newBufferWithLength:sizeof(triangle_vertices) + 4
                                                   options:MTLResourceStorageModeShared] autorelease];
  memcpy((char *)[shifted contents] + 4, triangle_vertices, sizeof(triangle_vertices));
  struct vm_rt_geometry g = s->geometry;
  g.vertex_buffer = H(shifted);
  g.vertex_offset = 4;
  struct vm_rt_prepare_item item = {.kind = VM_RT_BLAS_TRIANGLES, .count = 1, .geometries = (uint64_t)(uintptr_t)&g};
  struct vm_rt_prepare_params params = {.device = H(s->device), .heap = H(s->heap), .items = (uint64_t)(uintptr_t)&item, .count = 1};
  _VM_RtPrepare(&params);
  if (!params.made) {
    printf("info unaligned vertex_offset: no BLAS made\n");
    return;
  }
  struct vm_rt_op ops[3] = {
      {.type = VM_RT_OP_BUILD_BLAS, .count = 1, .dst = item.out_as, .desc = (uint64_t)(uintptr_t)&g, .scratch = H(s->scratch)},
      {.type = VM_RT_OP_SPLIT},
      build_tlas_op(s),
  };
  write_instance(s, 0, item.out_resource_id, 0, 7);
  write_instance(s, 1, item.out_resource_id, 10, 9);
  uint64_t uses[] = {item.out_as};
  uint32_t done = encode(s, ops, 3, uses, 1);
  struct hit h[RAYS];
  uint64_t trace_uses[] = {s->tlas, item.out_as};
  trace(s, trace_uses, 2, h);
  printf("info unaligned vertex_offset=4 stride=12: done=%u ray0 hit=%u prim=%u t=%.3f ray1 hit=%u prim=%u t=%.3f\n", done,
         h[0].hit, h[0].primitive_id, h[0].t, h[1].hit, h[1].primitive_id, h[1].t);
  [(id)(uintptr_t)item.out_as release];
}

int
main(void) {
  @autoreleasepool {
    struct scene scene = {0}, *s = &scene;
    s->device = MTLCreateSystemDefaultDevice();
    require(s->device != nil, "a Metal device");
    printf("device %s\n", s->device.name.UTF8String);

    struct vm_rt_caps_params caps = {.device = H(s->device)};
    _VM_RtCaps(&caps);
    printf("caps abi=%u rt=%u offset_align=%llu heap_as_align=%llu row_major=%u\n", caps.abi_version,
           caps.supports_raytracing, (unsigned long long)caps.buffer_offset_alignment,
           (unsigned long long)caps.heap_as_alignment, caps.row_major_instances);
    check(caps.abi_version == VM_RT_ABI_VERSION, "caps abi version");
    require(caps.supports_raytracing, "device supports ray tracing");
    check(caps.heap_as_alignment != 0, "caps heap AS alignment");
    s->row_major = caps.row_major_instances != 0;

    s->queue = [[s->device newCommandQueue] autorelease];
    s->heap = new_heap(s->device, 64 << 20);
    s->fence = [[s->device newFence] autorelease];
    require(s->queue && s->heap && s->fence, "queue, 64 MiB heap and fence");

    NSError *error = nil;
    MTLCompileOptions *options = [[MTLCompileOptions new] autorelease];
    options.languageVersion = MTLLanguageVersion3_1;
    id<MTLLibrary> library = [[s->device newLibraryWithSource:[NSString stringWithUTF8String:kernel_source]
                                                      options:options
                                                        error:&error] autorelease];
    if (!library)
      printf("%s\n", error.localizedDescription.UTF8String);
    require(library != nil, "MSL kernel compiles");
    id<MTLFunction> function = [[library newFunctionWithName:@"trace"] autorelease];
    s->pso = [[s->device newComputePipelineStateWithFunction:function error:&error] autorelease];
    require(s->pso != nil, "compute pipeline");

    MTLResourceOptions shared = MTLResourceStorageModeShared;
    s->vertices = [[s->device newBufferWithBytes:triangle_vertices length:sizeof(triangle_vertices) options:shared] autorelease];
    s->instances = [[s->device newBufferWithLength:2 * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor)
                                           options:shared] autorelease];
    s->count = [[s->device newBufferWithLength:16 options:shared] autorelease];
    *(uint32_t *)[s->count contents] = 2;
    s->header = [[s->device newBufferWithLength:64 options:shared] autorelease];
    s->hits = [[s->device newBufferWithLength:sizeof(struct hit) * RAYS options:shared] autorelease];
    s->origins = [[s->device newBufferWithBytes:origins length:sizeof(origins) options:shared] autorelease];

    /* Prepare: one BLAS (refittable) and one TLAS in the heap, one crossing. */
    s->geometry = (struct vm_rt_geometry){
        .vertex_buffer = H(s->vertices),
        .vertex_stride = 12,
        .vertex_format = MTLAttributeFormatFloat3,
        .triangle_count = 2,
        .opaque = 1,
    };
    struct vm_rt_prepare_item items[2] = {
        {.kind = VM_RT_BLAS_TRIANGLES, .usage = VM_RT_USAGE_REFIT, .count = 1, .geometries = (uint64_t)(uintptr_t)&s->geometry},
        {.kind = VM_RT_TLAS_INDIRECT, .count = 2},
    };
    struct vm_rt_prepare_params prepare = {
        .device = H(s->device), .heap = H(s->heap), .items = (uint64_t)(uintptr_t)items, .count = 2};
    _VM_RtPrepare(&prepare);
    printf("prepare made=%u blas size=%llu scratch=%llu/%llu heap=%llu, tlas size=%llu scratch=%llu heap=%llu\n",
           prepare.made, (unsigned long long)items[0].out_size, (unsigned long long)items[0].out_build_scratch,
           (unsigned long long)items[0].out_refit_scratch, (unsigned long long)items[0].out_heap_size,
           (unsigned long long)items[1].out_size, (unsigned long long)items[1].out_build_scratch,
           (unsigned long long)items[1].out_heap_size);
    require(prepare.made == 2 && items[0].out_as && items[1].out_as, "prepare makes the BLAS and the TLAS");
    check(items[0].out_resource_id != 0 && items[1].out_resource_id != 0, "prepare returns resource ids");
    s->blas = items[0].out_as;
    s->tlas = items[1].out_as;
    s->blas_id = items[0].out_resource_id;
    s->blas_scratch = (items[0].out_build_scratch > items[0].out_refit_scratch ? items[0].out_build_scratch
                                                                               : items[0].out_refit_scratch);
    s->blas_scratch = (s->blas_scratch + 255) & ~255ull;
    s->tlas_scratch = items[1].out_build_scratch;
    s->scratch = [[s->device newBufferWithLength:s->blas_scratch + s->tlas_scratch + 256
                                         options:MTLResourceStorageModePrivate] autorelease];

    /* The MSC indirection: the shader reads the TLAS from a 64-B header. */
    uint64_t *header = [s->header contents];
    memset(header, 0, 64);
    header[0] = items[1].out_resource_id;

    /* Build: BLAS, split, TLAS in one call. */
    write_instance(s, 0, s->blas_id, 0, 7);
    write_instance(s, 1, s->blas_id, 10, 9);
    struct vm_rt_op build[3] = {
        {.type = VM_RT_OP_BUILD_BLAS, .usage = VM_RT_USAGE_REFIT, .count = 1, .dst = s->blas,
         .desc = (uint64_t)(uintptr_t)&s->geometry, .scratch = H(s->scratch)},
        {.type = VM_RT_OP_SPLIT},
        build_tlas_op(s),
    };
    uint64_t blas_uses[] = {s->blas};
    check(encode(s, build, 3, blas_uses, 1) == 3, "encode BUILD_BLAS, SPLIT, BUILD_TLAS: done 3");
    uint64_t trace_uses[] = {s->tlas, s->blas};
    struct hit h[RAYS];
    trace(s, trace_uses, 2, h);
    check_hits(h, 1.0f, "build");

    /* Refit: the triangles move 0.5 away. */
    float *v = [s->vertices contents];
    for (unsigned i = 0; i < 6; i++)
      v[i * 3 + 2] = 0.5f;
    struct vm_rt_op refit[3] = {
        {.type = VM_RT_OP_REFIT_BLAS, .usage = VM_RT_USAGE_REFIT, .count = 1, .dst = s->blas,
         .desc = (uint64_t)(uintptr_t)&s->geometry, .scratch = H(s->scratch)},
        {.type = VM_RT_OP_SPLIT},
        build_tlas_op(s),
    };
    check(encode(s, refit, 3, blas_uses, 1) == 3, "encode REFIT_BLAS, SPLIT, BUILD_TLAS: done 3");
    trace(s, trace_uses, 2, h);
    check_hits(h, 1.5f, "refit");

    /* Compaction: the size, then a copy into an AS of that size. */
    id<MTLBuffer> compacted_size = [[s->device newBufferWithLength:16 options:shared] autorelease];
    struct vm_rt_op size_op = {.type = VM_RT_OP_WRITE_COMPACTED_SIZE, .dst = s->blas, .aux = H(compacted_size)};
    check(encode(s, &size_op, 1, NULL, 0) == 1, "encode WRITE_COMPACTED_SIZE: done 1");
    uint32_t size = *(uint32_t *)[compacted_size contents];
    printf("compacted size %u of %llu\n", size, (unsigned long long)items[0].out_size);
    check(size != 0 && size <= items[0].out_size, "compacted size is in (0, size]");
    id<MTLAccelerationStructure> compact = [[s->heap newAccelerationStructureWithSize:size] autorelease];
    require(compact != nil, "compact BLAS in the heap");
    struct vm_rt_op copy[3] = {
        {.type = VM_RT_OP_COPY_COMPACT, .dst = H(compact), .src = s->blas},
        {.type = VM_RT_OP_SPLIT},
        build_tlas_op(s),
    };
    write_instance(s, 0, [compact gpuResourceID]._impl, 0, 7);
    write_instance(s, 1, [compact gpuResourceID]._impl, 10, 9);
    uint64_t compact_uses[] = {s->blas, H(compact)};
    check(encode(s, copy, 3, compact_uses, 2) == 3, "encode COPY_COMPACT, SPLIT, BUILD_TLAS: done 3");
    uint64_t compact_trace_uses[] = {s->tlas, H(compact)};
    trace(s, compact_trace_uses, 2, h);
    check_hits(h, 1.5f, "compact");

    /* A split without a fence is refused, and nothing after it is encoded. */
    struct vm_rt_op no_fence[2] = {{.type = VM_RT_OP_WRITE_COMPACTED_SIZE, .dst = s->blas, .aux = H(compacted_size)},
                                   {.type = VM_RT_OP_SPLIT}};
    id<MTLFence> fence = s->fence;
    s->fence = nil;
    check(encode(s, no_fence, 2, NULL, 0) == 1, "SPLIT without a fence stops the pass: done 1");
    s->fence = fence;

    heap_fills(s);
    unaligned_vertex_offset(s);

    [(id)(uintptr_t)s->blas release];
    [(id)(uintptr_t)s->tlas release];
    printf("%s (%d failed)\n", failures ? "FAIL" : "PASS", failures);
  }
  return failures ? 1 : 0;
}
