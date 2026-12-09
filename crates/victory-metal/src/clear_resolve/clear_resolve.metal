#include <metal_stdlib>
using namespace metal;

struct ClearVertex {
    float4 position [[position]];
};

vertex ClearVertex clear_vs(uint id [[vertex_id]]) {
    return {float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0.0, 1.0)};
}

fragment float4 clear_fs_float(constant float4 &color [[buffer(0)]]) {
    return color;
}

fragment uint4 clear_fs_uint(constant uint4 &color [[buffer(0)]]) {
    return color;
}

fragment int4 clear_fs_sint(constant int4 &color [[buffer(0)]]) {
    return color;
}

struct DepthOut {
    float depth [[depth(any)]];
};

fragment DepthOut clear_fs_depth(constant float &depth [[buffer(0)]]) {
    return {depth};
}

fragment DepthOut resolve_depth_fs(
    float4 pos [[position]],
    depth2d_ms<float, access::read> src [[texture(0)]])
{
    uint count = src.get_num_samples();
    float sum = 0.0;
    for (uint s = 0; s < count; ++s) {
        sum += src.read(uint2(pos.xy), s);
    }
    return {sum / float(count)};
}

kernel void resolve_avg_float(
    texture2d_ms<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 xy [[thread_position_in_grid]])
{
    if (xy.x >= dst.get_width() || xy.y >= dst.get_height()) {
        return;
    }
    uint count = src.get_num_samples();
    float4 sum = float4(0.0);
    for (uint s = 0; s < count; ++s) {
        sum += src.read(xy, s);
    }
    dst.write(sum / float(count), xy);
}

kernel void resolve_sample0_uint(
    texture2d_ms<uint, access::read> src [[texture(0)]],
    texture2d<uint, access::write> dst [[texture(1)]],
    uint2 xy [[thread_position_in_grid]])
{
    if (xy.x < dst.get_width() && xy.y < dst.get_height()) {
        dst.write(src.read(xy, 0), xy);
    }
}

kernel void resolve_sample0_sint(
    texture2d_ms<int, access::read> src [[texture(0)]],
    texture2d<int, access::write> dst [[texture(1)]],
    uint2 xy [[thread_position_in_grid]])
{
    if (xy.x < dst.get_width() && xy.y < dst.get_height()) {
        dst.write(src.read(xy, 0), xy);
    }
}
