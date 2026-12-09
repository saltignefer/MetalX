use std::ffi::CString;

use victory_game::pso_state::{GraphicsDesc, StencilFace, TargetBlend};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::GraphicsState;

/// Convert a decoded record to the state the Metal render map consumes.
pub(crate) fn state_of(d: &GraphicsDesc) -> GraphicsState {
    let mut g = GraphicsState::default();
    let target = |t: &TargetBlend| D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: t.blend.into(),
        LogicOpEnable: t.logic_op_enable.into(),
        SrcBlend: D3D12_BLEND(t.src as i32),
        DestBlend: D3D12_BLEND(t.dst as i32),
        BlendOp: D3D12_BLEND_OP(t.op as i32),
        SrcBlendAlpha: D3D12_BLEND(t.src_alpha as i32),
        DestBlendAlpha: D3D12_BLEND(t.dst_alpha as i32),
        BlendOpAlpha: D3D12_BLEND_OP(t.op_alpha as i32),
        LogicOp: D3D12_LOGIC_OP(t.logic_op as i32),
        RenderTargetWriteMask: t.write_mask,
    };
    g.blend = D3D12_BLEND_DESC {
        AlphaToCoverageEnable: d.alpha_to_coverage.into(),
        IndependentBlendEnable: d.independent_blend.into(),
        RenderTarget: d.targets_blend.each_ref().map(target),
    };
    g.sample_mask = d.sample_mask;
    g.rasterizer = D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE(d.fill_mode as i32),
        CullMode: D3D12_CULL_MODE(d.cull_mode as i32),
        FrontCounterClockwise: d.front_ccw.into(),
        DepthBias: d.depth_bias,
        DepthBiasClamp: d.depth_bias_clamp,
        SlopeScaledDepthBias: d.slope_scaled_depth_bias,
        DepthClipEnable: d.depth_clip.into(),
        MultisampleEnable: d.multisample_enable.into(),
        AntialiasedLineEnable: d.antialiased_line_enable.into(),
        ForcedSampleCount: d.forced_sample_count,
        ConservativeRaster: if d.conservative_raster {
            D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON
        } else {
            D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF
        },
    };
    let face = |f: &StencilFace| D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP(f.fail as i32),
        StencilDepthFailOp: D3D12_STENCIL_OP(f.depth_fail as i32),
        StencilPassOp: D3D12_STENCIL_OP(f.pass as i32),
        StencilFunc: D3D12_COMPARISON_FUNC(f.func as i32),
    };
    g.depth = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: d.depth_enable.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK(d.depth_write as i32),
        DepthFunc: D3D12_COMPARISON_FUNC(d.depth_func as i32),
        StencilEnable: d.stencil_enable.into(),
        StencilReadMask: d.stencil_read_mask,
        StencilWriteMask: d.stencil_write_mask,
        FrontFace: face(&d.front),
        BackFace: face(&d.back),
    };
    g.depth_bounds = d.depth_bounds;
    g.names = d
        .inputs
        .iter()
        .map(|e| CString::new(e.name.as_str()).unwrap_or_default())
        .collect();
    g.inputs = d
        .inputs
        .iter()
        .zip(&g.names)
        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: e.index,
            Format: DXGI_FORMAT(crate::resource::pc_format(e.format) as i32),
            InputSlot: e.slot,
            AlignedByteOffset: e.offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(e.class as i32),
            InstanceDataStepRate: e.step_rate,
        })
        .collect();
    g.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(d.strip_cut as i32);
    g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(d.topology as i32);
    g.targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d
            .target_formats
            .map(|f| DXGI_FORMAT(crate::resource::pc_format(f) as i32)),
        NumRenderTargets: d.num_targets,
    };
    g.depth_format = DXGI_FORMAT(crate::resource::pc_format(d.depth_format) as i32);
    g.samples = DXGI_SAMPLE_DESC {
        Count: d.sample_count,
        Quality: d.sample_quality,
    };
    g
}

#[cfg(test)]
#[test]
fn precompiled_rasterizer_state_and_runtime_have_the_same_pso_key() {
    use crate::pipeline::{graphics_pso_key, shader};
    use victory_game::pso_state::{ANCHOR, decode};

    let mut registers = [0u32; 29 + 46];
    registers[1] = 4;
    registers[29] = ANCHOR;
    registers[29 + 2] = 0xcc << 16;
    registers[29 + 11] = 2;
    registers[29 + 22] = u32::MAX;
    registers[29 + 43] = 0x0010_0000;
    let registers: Vec<_> = registers.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut description = [0u8; 0x50];
    description[0x10] = 28;
    description[0x1c..0x20].copy_from_slice(&u32::MAX.to_le_bytes());
    description[0x25] = 1;
    description[0x26] = 3;
    description[0x28] = 1;
    description[0x38] = 4;
    description[0x3c] = 12;
    let mut desc = decode(&registers, &description).unwrap();

    // The original D3D12 line and forced-sampling flags cannot be recovered
    // from verified register images, but are available on live streams.
    let warm = state_of(&desc).metal_input();
    let mut runtime = state_of(&desc);
    runtime.rasterizer.MultisampleEnable = true.into();
    runtime.rasterizer.AntialiasedLineEnable = true.into();
    runtime.rasterizer.ForcedSampleCount = 4;
    let live = runtime.metal_input();
    let shaders = [
        shader("vertex", b"precompiled raster test vertex"),
        shader("pixel", b"precompiled raster test pixel"),
    ];
    assert_eq!(
        graphics_pso_key(&shaders, &warm, ()),
        graphics_pso_key(&shaders, &live, ()),
    );

    // If the decoded description supplies the flags, retain them when
    // converting to the D3D12 state as well.
    desc.multisample_enable = true;
    desc.antialiased_line_enable = true;
    desc.forced_sample_count = 4;
    assert_eq!(state_of(&desc).metal_input(), live);
}
