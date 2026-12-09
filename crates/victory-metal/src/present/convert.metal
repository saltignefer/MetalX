#include <metal_stdlib>
using namespace metal;

struct Vertex {
    float4 position [[position]];
    float2 uv;
};

vertex Vertex vs_present(uint id [[vertex_id]]) {
    float2 uv = float2((id << 1) & 2, id & 2);
    return {float4(uv * float2(2, -2) + float2(-1, 1), 0, 1), uv};
}

float3 encode_srgb(float3 linear) {
    return select(1.055 * pow(linear, float3(1.0 / 2.4)) - 0.055,
                  12.92 * linear, linear <= 0.0031308);
}

struct Transfer {
    uint mode;
    float highlight_knee;
    float sharpen;
};

// Contrast-adaptive sharpening after AMD FidelityFX CAS (MIT): the centre is
// pushed away from its four neighbours with a weight that falls where the
// neighbourhood already spans much of [0, 1], so flat areas gain detail and
// edges get no halo. The result stays inside the neighbourhood's range.
float3 sharpened(texture2d<float> source, sampler filter, float2 uv, float3 centre, float strength) {
    float2 texel = 1.0 / float2(source.get_width(), source.get_height());
    float3 l = source.sample(filter, uv - float2(texel.x, 0)).rgb;
    float3 r = source.sample(filter, uv + float2(texel.x, 0)).rgb;
    float3 u = source.sample(filter, uv - float2(0, texel.y)).rgb;
    float3 d = source.sample(filter, uv + float2(0, texel.y)).rgb;
    float3 lo = min(centre, min(min(l, r), min(u, d)));
    float3 hi = max(centre, max(max(l, r), max(u, d)));
    float3 amp = sqrt(saturate(min(lo, 1.0 - hi) / max(hi, 1e-4)));
    float3 w = -amp * mix(0.125, 0.2, saturate(strength));
    return clamp((centre + (l + r + u + d) * w) / (1.0 + 4.0 * w), lo, hi);
}

fragment float4 ps_present(Vertex in [[stage_in]], texture2d<float> source [[texture(0)]],
                           constant Transfer &transfer [[buffer(0)]]) {
    constexpr sampler filter(filter::linear, address::clamp_to_edge);
    float4 color = source.sample(filter, in.uv);
    // Display-range sources only: CAS's weight assumes values in [0, 1].
    if (transfer.sharpen > 0.0 && transfer.mode != 2) {
        color.rgb = sharpened(source, filter, in.uv, color.rgb, transfer.sharpen);
    }
    if (transfer.mode == 0) {
        return color;
    }
    float3 rgb = color.rgb;
    if (transfer.mode == 2) {
        // By the bits (fast math may fold isnan/isinf): NaN shows black and
        // +Inf the brightest FP16 value, so the gain below stays finite.
        uint3 bits = as_type<uint3>(rgb);
        bool3 special = (bits & 0x7f800000u) == 0x7f800000u;
        bool3 bright = bits == 0x7f800000u;
        rgb = select(rgb, select(float3(0.0), float3(65504.0), bright), special);
        rgb = max(rgb, 0.0);
        float peak = max(rgb.r, max(rgb.g, rgb.b));
        if (peak > transfer.highlight_knee) {
            // Scale by the peak channel to fit the SDR gamut with one gain.
            // knee + headroom * excess / (headroom + excess), written so a
            // huge excess gives 1 rather than inf / inf.
            float headroom = 1.0 - transfer.highlight_knee;
            float excess = peak - transfer.highlight_knee;
            float mapped = 1.0 - (headroom * headroom) / (headroom + excess);
            rgb *= mapped / peak;
        }
    }
    return float4(encode_srgb(clamp(rgb, 0.0, 1.0)), color.a);
}
