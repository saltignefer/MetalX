// W12-312: Standalone Native Apple Silicon Metal Inter-CB Bubble & Dual-Queue Overlap Benchmark
//
// Build & run on macOS (Apple Silicon / M3 Max, ~2 seconds):
//   clang -O2 -fobjc-arc -framework Metal -framework Foundation \
//     scripts/macos/benchmarks/cb_overlap_bench.m -o /tmp/cb_overlap_bench && /tmp/cb_overlap_bench
//
// Measures directly with Metal hardware GPU timestamps (GPUStartTime / GPUEndTime):
//   1. Inter-CB GPU bubble: 28 serial MTLCommandBuffers (256 encoders, matching GTA VI
//      live telemetry cb_commits=14..29) vs coalesced 2-CB / 4-CB submissions.
//   2. True dual-queue compute/render overlap: single serial MTLCommandQueue (overlap ~1.000x)
//      vs dual MTLCommandQueue (graphicsQueue + asyncComputeQueue) synchronized via exact
//      MTLEvent signal/wait pairs (overlap > 1.000x), with bit-exact UAV & RT verification!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NSString *const kBenchmarkMSL = @"\n"
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct Params {\n"
    "    uint count;\n"
    "    uint seed;\n"
    "    uint iters;\n"
    "};\n"
    "\n"
    "// Deterministic compute pass reading shared input + writing disjoint UAV buffer.\n"
    "kernel void cs_work(\n"
    "    device const uint *in_buf   [[buffer(0)]],\n"
    "    device uint       *out_buf  [[buffer(1)]],\n"
    "    constant Params   &p        [[buffer(2)]],\n"
    "    uint gid                    [[thread_position_in_grid]]\n"
    ") {\n"
    "    if (gid >= p.count) return;\n"
    "    uint v = in_buf[gid] ^ p.seed ^ (gid * 2654435761u);\n"
    "    for (uint i = 0; i < p.iters; ++i) {\n"
    "        v = (v ^ (v >> 16)) * 2246822519u + i;\n"
    "    }\n"
    "    out_buf[gid] = v;\n"
    "}\n"
    "\n"
    "// Deterministic join pass reading BOTH graphics RT-copy and async-compute UAV.\n"
    "kernel void cs_join(\n"
    "    device const uint *gfx_buf  [[buffer(0)]],\n"
    "    device const uint *cmp_buf  [[buffer(1)]],\n"
    "    device uint       *dst_buf  [[buffer(2)]],\n"
    "    constant Params   &p        [[buffer(3)]],\n"
    "    uint gid                    [[thread_position_in_grid]]\n"
    ") {\n"
    "    if (gid >= p.count) return;\n"
    "    uint a = gfx_buf[gid];\n"
    "    uint b = cmp_buf[gid];\n"
    "    uint v = (a ^ (b * 1664525u + 1013904223u)) ^ p.seed;\n"
    "    dst_buf[gid] = v;\n"
    "}\n"
    "\n"
    "// Offscreen fullscreen graphics pass (writes deterministic RGBA8UNorm RT).\n"
    "struct VsOut {\n"
    "    float4 pos [[position]];\n"
    "    float2 uv;\n"
    "};\n"
    "\n"
    "vertex VsOut vs_quad(uint vid [[vertex_id]]) {\n"
    "    float2 pts[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n"
    "    VsOut o;\n"
    "    o.pos = float4(pts[vid], 0.0, 1.0);\n"
    "    o.uv = pts[vid] * 0.5 + 0.5;\n"
    "    return o;\n"
    "}\n"
    "\n"
    "fragment uint4 fs_render(\n"
    "    VsOut in [[stage_in]],\n"
    "    device const uint *in_buf [[buffer(0)]],\n"
    "    constant Params   &p      [[buffer(1)]]\n"
    ") {\n"
    "    uint x = uint(in.pos.x);\n"
    "    uint y = uint(in.pos.y);\n"
    "    uint idx = (y * 1024u + x) & (p.count - 1u);\n"
    "    uint v = in_buf[idx] ^ p.seed ^ (x * 73856093u) ^ (y * 19349663u);\n"
    "    for (uint i = 0; i < p.iters; ++i) {\n"
    "        v = (v ^ (v >> 13)) * 1274126177u + i;\n"
    "    }\n"
    "    return uint4(v & 0xFFu, (v >> 8) & 0xFFu, (v >> 16) & 0xFFu, (v >> 24) & 0xFFu);\n"
    "}\n";

typedef struct {
    uint32_t count;
    uint32_t seed;
    uint32_t iters;
} Params;

typedef struct {
    double gpu_exec_ms;
    double gpu_span_ms;
    double bubble_ms;
    double overlap;
} RunStats;

static RunStats measure_cbs(NSArray<id<MTLCommandBuffer>> *cbs) {
    double min_start = 1e30;
    double max_end = 0.0;
    double exec_sum = 0.0;
    for (id<MTLCommandBuffer> cb in cbs) {
        [cb waitUntilCompleted];
        double s = cb.GPUStartTime;
        double e = cb.GPUEndTime;
        if (s > 0.0 && e >= s) {
            if (s < min_start) min_start = s;
            if (e > max_end) max_end = e;
            exec_sum += (e - s);
        }
    }
    double span = (max_end > min_start) ? (max_end - min_start) : exec_sum;
    RunStats st;
    st.gpu_exec_ms = exec_sum * 1000.0;
    st.gpu_span_ms = span * 1000.0;
    st.bubble_ms = (span > exec_sum) ? (span - exec_sum) * 1000.0 : 0.0;
    st.overlap = (span > 1e-9) ? (exec_sum / span) : 1.0;
    return st;
}

static uint64_t fnv1a_64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void encode_compute_pass(
    id<MTLCommandBuffer> cb,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> in_buf,
    id<MTLBuffer> out_buf,
    Params params
) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_buf offset:0 atIndex:0];
    [enc setBuffer:out_buf offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize grid = MTLSizeMake(params.count, 1, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
}

static void encode_render_pass(
    id<MTLCommandBuffer> cb,
    id<MTLRenderPipelineState> rpso,
    id<MTLTexture> rt,
    id<MTLBuffer> in_buf,
    Params params
) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:rpso];
    [enc setFragmentBuffer:in_buf offset:0 atIndex:0];
    [enc setFragmentBytes:&params length:sizeof(params) atIndex:1];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
}

static RunStats run_bubble_bench(
    id<MTLCommandQueue> queue,
    id<MTLEvent> order_event,
    uint64_t *event_val,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> in_buf,
    id<MTLBuffer> out_buf,
    uint32_t total_encoders,
    uint32_t num_cbs,
    uint32_t count
) {
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:num_cbs];
    uint32_t base_per_cb = total_encoders / num_cbs;
    uint32_t rem = total_encoders % num_cbs;
    uint32_t enc_idx = 0;

    for (uint32_t c = 0; c < num_cbs; ++c) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (*event_val > 0) {
            [cb encodeWaitForEvent:order_event value:*event_val];
        }
        uint32_t n_enc = base_per_cb + (c < rem ? 1u : 0u);
        for (uint32_t e = 0; e < n_enc; ++e) {
            Params p = { count, 0x1000u + enc_idx, 16u };
            encode_compute_pass(cb, pso, (enc_idx & 1u) ? out_buf : in_buf, (enc_idx & 1u) ? in_buf : out_buf, p);
            enc_idx++;
        }
        *event_val += 1;
        [cb encodeSignalEvent:order_event value:*event_val];
        [cb commit];
        [cbs addObject:cb];
    }
    return measure_cbs(cbs);
}

static RunStats run_overlap_bench(
    id<MTLCommandQueue> gfx_queue,
    id<MTLCommandQueue> cmp_queue,
    BOOL dual_queue,
    id<MTLEvent> gfx_ev,
    id<MTLEvent> cmp_ev,
    uint64_t *gfx_val,
    uint64_t *cmp_val,
    id<MTLComputePipelineState> cs_work,
    id<MTLComputePipelineState> cs_join,
    id<MTLRenderPipelineState> rpso,
    id<MTLTexture> rt_tex,
    id<MTLBuffer> shared_in,
    id<MTLBuffer> rt_copy_buf,
    id<MTLBuffer> cmp_uav,
    id<MTLBuffer> final_out,
    uint32_t count
) {
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:8];
    id<MTLCommandQueue> q_async = dual_queue ? cmp_queue : gfx_queue;

    // 1. Graphics CB: 6 offscreen render passes writing rt_tex + blit copy to rt_copy_buf.
    id<MTLCommandBuffer> cb_gfx = [gfx_queue commandBuffer];
    for (uint32_t i = 0; i < 6; ++i) {
        Params rp = { count, 0xA000u + i, 48u };
        encode_render_pass(cb_gfx, rpso, rt_tex, shared_in, rp);
    }
    {
        id<MTLBlitCommandEncoder> blit = [cb_gfx blitCommandEncoder];
        [blit copyFromTexture:rt_tex
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(1024, 1024, 1)
                     toBuffer:rt_copy_buf
            destinationOffset:0
       destinationBytesPerRow:1024 * 4
     destinationBytesPerImage:1024 * 1024 * 4];
        [blit endEncoding];
    }
    *gfx_val += 1;
    uint64_t gfx_done = *gfx_val;
    [cb_gfx encodeSignalEvent:gfx_ev value:gfx_done];

    // 2. Independent AsyncCompute CB: reads shared_in (read-only!), writes disjoint cmp_uav.
    //    NO wait on gfx_ev! Runs concurrently with cb_gfx on dual queues!
    id<MTLCommandBuffer> cb_cmp = [q_async commandBuffer];
    for (uint32_t i = 0; i < 8; ++i) {
        Params cp = { count, 0xC000u + i, 96u };
        encode_compute_pass(cb_cmp, cs_work, (i == 0) ? shared_in : cmp_uav, cmp_uav, cp);
    }
    *cmp_val += 1;
    uint64_t cmp_done = *cmp_val;
    [cb_cmp encodeSignalEvent:cmp_ev value:cmp_done];

    // 3. Join CB on Graphics: waits on BOTH gfx_ev (same queue) AND cmp_ev (exact RAW MTLEvent)!
    id<MTLCommandBuffer> cb_join = [gfx_queue commandBuffer];
    [cb_join encodeWaitForEvent:gfx_ev value:gfx_done];
    [cb_join encodeWaitForEvent:cmp_ev value:cmp_done];
    {
        Params jp = { count, 0xF00Du, 1u };
        id<MTLComputeCommandEncoder> enc = [cb_join computeCommandEncoder];
        [enc setComputePipelineState:cs_join];
        [enc setBuffer:rt_copy_buf offset:0 atIndex:0];
        [enc setBuffer:cmp_uav offset:0 atIndex:1];
        [enc setBuffer:final_out offset:0 atIndex:2];
        [enc setBytes:&jp length:sizeof(jp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    // Commit both independent producers BEFORE join consumer (strict commit-rank DAG!).
    [cb_gfx commit];
    [cb_cmp commit];
    [cb_join commit];
    [cbs addObject:cb_gfx];
    [cbs addObject:cb_cmp];
    [cbs addObject:cb_join];

    return measure_cbs(cbs);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "ERROR: no Metal device available\n");
            return 1;
        }
        printf("Device: %s\n", device.name.UTF8String);

        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kBenchmarkMSL options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "ERROR: MSL compile failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLFunction> fn_work = [lib newFunctionWithName:@"cs_work"];
        id<MTLFunction> fn_join = [lib newFunctionWithName:@"cs_join"];
        id<MTLFunction> fn_vs = [lib newFunctionWithName:@"vs_quad"];
        id<MTLFunction> fn_fs = [lib newFunctionWithName:@"fs_render"];

        id<MTLComputePipelineState> pso_work = [device newComputePipelineStateWithFunction:fn_work error:&err];
        id<MTLComputePipelineState> pso_join = [device newComputePipelineStateWithFunction:fn_join error:&err];
        MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = fn_vs;
        rpd.fragmentFunction = fn_fs;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Uint;
        id<MTLRenderPipelineState> rpso = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (!pso_work || !pso_join || !rpso) {
            fprintf(stderr, "ERROR: pipeline creation failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        id<MTLCommandQueue> gfx_q = [device newCommandQueueWithMaxCommandBufferCount:64];
        id<MTLCommandQueue> cmp_q = [device newCommandQueueWithMaxCommandBufferCount:64];
        id<MTLEvent> order_ev = [device newEvent];
        id<MTLEvent> gfx_ev = [device newEvent];
        id<MTLEvent> cmp_ev = [device newEvent];

        const uint32_t count = 1024u * 1024u;
        const size_t bytes = (size_t)count * sizeof(uint32_t);
        id<MTLBuffer> shared_in = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> scratch_b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> rt_copy = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> cmp_uav = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_serial = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_dual = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];

        uint32_t *init_ptr = (uint32_t *)shared_in.contents;
        for (uint32_t i = 0; i < count; ++i) {
            init_ptr[i] = i * 747796405u + 2891336453u;
        }

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Uint
                                                                                      width:1024
                                                                                     height:1024
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> rt_tex = [device newTextureWithDescriptor:td];

        uint64_t ev_order = 0, ev_gfx = 0, ev_cmp = 0;

        // Warmup
        run_bubble_bench(gfx_q, order_ev, &ev_order, pso_work, shared_in, scratch_b, 256, 4, count);
        run_overlap_bench(gfx_q, cmp_q, YES, gfx_ev, cmp_ev, &ev_gfx, &ev_cmp,
                          pso_work, pso_join, rpso, rt_tex, shared_in, rt_copy, cmp_uav, out_dual, count);

        // --- Benchmark 1: Inter-CB Bubble (28 CBs vs 2 CBs, 256 encoders) ---
        const int trials = 5;
        RunStats b28 = {0}, b2 = {0};
        for (int t = 0; t < trials; ++t) {
            RunStats s28 = run_bubble_bench(gfx_q, order_ev, &ev_order, pso_work, shared_in, scratch_b, 256, 28, count);
            RunStats s2  = run_bubble_bench(gfx_q, order_ev, &ev_order, pso_work, shared_in, scratch_b, 256, 2, count);
            b28.gpu_exec_ms += s28.gpu_exec_ms / trials;
            b28.gpu_span_ms += s28.gpu_span_ms / trials;
            b28.bubble_ms   += s28.bubble_ms / trials;
            b2.gpu_exec_ms  += s2.gpu_exec_ms / trials;
            b2.gpu_span_ms  += s2.gpu_span_ms / trials;
            b2.bubble_ms    += s2.bubble_ms / trials;
        }
        printf("\n=== Benchmark 1: Inter-CB GPU Bubble (256 encoders, %d-trial avg) ===\n", trials);
        printf("28 CBs (serial):    exec=%.3fms  span=%.3fms  bubble=%.3fms\n",
               b28.gpu_exec_ms, b28.gpu_span_ms, b28.bubble_ms);
        printf(" 2 CBs (coalesced): exec=%.3fms  span=%.3fms  bubble=%.3fms  (saved=%.3fms)\n",
               b2.gpu_exec_ms, b2.gpu_span_ms, b2.bubble_ms, b28.bubble_ms - b2.bubble_ms);

        // --- Benchmark 2: Single-Queue Serial vs Dual-Queue Overlap + Bit-Exact Verify ---
        RunStats ser = {0}, dual = {0};
        for (int t = 0; t < trials; ++t) {
            RunStats ss = run_overlap_bench(gfx_q, cmp_q, NO, gfx_ev, cmp_ev, &ev_gfx, &ev_cmp,
                                            pso_work, pso_join, rpso, rt_tex, shared_in, rt_copy, cmp_uav, out_serial, count);
            RunStats sd = run_overlap_bench(gfx_q, cmp_q, YES, gfx_ev, cmp_ev, &ev_gfx, &ev_cmp,
                                            pso_work, pso_join, rpso, rt_tex, shared_in, rt_copy, cmp_uav, out_dual, count);
            ser.gpu_exec_ms  += ss.gpu_exec_ms / trials;
            ser.gpu_span_ms  += ss.gpu_span_ms / trials;
            ser.overlap      += ss.overlap / trials;
            dual.gpu_exec_ms += sd.gpu_exec_ms / trials;
            dual.gpu_span_ms += sd.gpu_span_ms / trials;
            dual.overlap     += sd.overlap / trials;
        }

        int diff = memcmp(out_serial.contents, out_dual.contents, bytes);
        uint64_t h_ser = fnv1a_64(out_serial.contents, bytes);
        uint64_t h_dual = fnv1a_64(out_dual.contents, bytes);

        printf("\n=== Benchmark 2: Single-Queue vs Dual-Queue Render+Compute Overlap ===\n");
        printf("1-Queue (serial): exec=%.3fms  span=%.3fms  overlap=%.3fx  hash=%016llx\n",
               ser.gpu_exec_ms, ser.gpu_span_ms, ser.overlap, (unsigned long long)h_ser);
        printf("2-Queue (async):  exec=%.3fms  span=%.3fms  overlap=%.3fx  hash=%016llx\n",
               dual.gpu_exec_ms, dual.gpu_span_ms, dual.overlap, (unsigned long long)h_dual);
        printf("Bit-exact UAV+RT verification: %s\n", (diff == 0 && h_ser == h_dual) ? "PASS (0 mismatches)" : "FAIL");

        return (diff == 0 && h_ser == h_dual) ? 0 : 2;
    }
}
