use super::*;

fn draw_state() -> [RenderStateKey; 10] {
    [
        RenderStateKey::Pipeline(1),
        RenderStateKey::DepthStencil(2),
        RenderStateKey::Rasterizer([0; 7]),
        RenderStateKey::Viewport([0; 6]),
        RenderStateKey::Scissor([0, 0, 1920, 1080]),
        RenderStateKey::BlendFactor([0; 4]),
        RenderStateKey::StencilRef(0),
        RenderStateKey::PrimaryBuffer(RenderStage::Vertex, 0, (3, 0)),
        RenderStateKey::FragmentBuffer(0, (3, 0)),
        RenderStateKey::PrimaryBuffer(RenderStage::Vertex, 2, (4, 16)),
    ]
}

#[test]
fn consecutive_draws_emit_only_changed_state() {
    let mut state = RenderPassState::default();
    state.begin_draw(RenderStage::Vertex);
    // Blend color and stencil reference zero are a new encoder's own values.
    assert_eq!(draw_state().into_iter().filter(|key| state.changed(*key)).count(), 8);
    state.begin_draw(RenderStage::Vertex);
    assert_eq!(draw_state().into_iter().filter(|key| state.changed(*key)).count(), 0);

    let mut next = draw_state();
    next[9] = RenderStateKey::PrimaryBuffer(RenderStage::Vertex, 2, (4, 32));
    assert_eq!(next.into_iter().filter(|key| state.changed(*key)).count(), 1);

    // All first-draw commands are needed again when opening a new encoder.
    let mut state = RenderPassState::default();
    state.begin_draw(RenderStage::Vertex);
    assert_eq!(draw_state().into_iter().filter(|key| state.changed(*key)).count(), 8);
}

#[test]
fn changed_raster_fields_and_blend_color_are_emitted() {
    let mut state = RenderPassState::default();
    let mut steps = Vec::new();
    let raster = |clip, winding| Render::Rasterizer {
        fill_mode: sys::WMTTriangleFillMode::WMTTriangleFillModeFill,
        cull_mode: sys::WMTCullMode::WMTCullModeNone,
        depth_clip_mode: clip,
        winding,
        depth_bias: 0.0,
        slope_scale: 0.0,
        depth_bias_clamp: 0.0,
    };
    let clip = sys::WMTDepthClipMode::WMTDepthClipModeClip;
    let clamp = sys::WMTDepthClipMode::WMTDepthClipModeClamp;
    let cw = sys::WMTWinding::WMTWindingClockwise;
    let ccw = sys::WMTWinding::WMTWindingCounterClockwise;
    state.push(&mut steps, raster(clip, cw));
    state.push(&mut steps, raster(clip, cw));
    state.push(&mut steps, raster(clamp, cw));
    state.push(&mut steps, raster(clamp, ccw));
    state.push(&mut steps, Render::BlendFactor([0.0; 4]));
    state.push(&mut steps, Render::BlendFactor([0.0; 4]));
    state.push(&mut steps, Render::BlendFactor([1.0; 4]));
    assert_eq!(steps.len(), 4);
}

/// Astra P1 (W12-194): list 0's draw sets stencil reference 7 and a blend
/// color, list 1's draw sets neither and shares the pass (a barrier the
/// lever crossed, or none). The second draw sets both back to zero.
#[test]
fn a_later_lists_draw_resets_stencil_reference_and_blend_color() {
    let mut state = RenderPassState::default();
    let mut steps = Vec::new();
    let draw = |state: &mut RenderPassState, steps: &mut Vec<Render<'static>>, blend, stencil| {
        let before = steps.len();
        for step in list_dynamic_state(blend, stencil) {
            state.push(steps, step);
        }
        steps[before..].iter().map(|step| match step {
            Render::BlendFactor(value) => format!("blend={value:?}"),
            Render::StencilRef(value) => format!("stencil={value}"),
            _ => unreachable!(),
        }).collect::<Vec<_>>()
    };
    assert_eq!(draw(&mut state, &mut steps, Some([0.5; 4]), Some(7)), ["blend=[0.5, 0.5, 0.5, 0.5]", "stencil=7"]);
    assert_eq!(draw(&mut state, &mut steps, Some([0.5; 4]), Some(7)), Vec::<String>::new());
    assert_eq!(draw(&mut state, &mut steps, None, None), ["blend=[0.0, 0.0, 0.0, 0.0]", "stencil=0"]);
    assert_eq!(draw(&mut state, &mut steps, None, None), Vec::<String>::new());
}

/// Astra P2 #1 (W12-194b): a new encoder already has blend color zero and
/// stencil reference zero, so a draw that sets neither adds no command. A
/// draw with stencil 7 and a later one with none still encode 7, then 0.
#[test]
fn a_new_encoder_takes_no_unset_blend_color_or_stencil_reference() {
    let draw = |state: &mut RenderPassState, blend, stencil| {
        let mut steps = Vec::new();
        for step in list_dynamic_state(blend, stencil) {
            state.push(&mut steps, step);
        }
        steps.iter().map(|step| match step {
            Render::BlendFactor(value) => format!("blend={value:?}"),
            Render::StencilRef(value) => format!("stencil={value}"),
            _ => unreachable!(),
        }).collect::<Vec<_>>()
    };
    for offset_rebind in [false, true] {
        let mut state = RenderPassState { offset_rebind, ..Default::default() };
        assert_eq!(draw(&mut state, None, None), Vec::<String>::new());
        assert_eq!(draw(&mut state, None, Some(7)), ["stencil=7"]);
        assert_eq!(draw(&mut state, None, None), ["stencil=0"]);
        // A reopened encoder starts from the same defaults.
        let mut state = RenderPassState { offset_rebind, ..Default::default() };
        assert_eq!(draw(&mut state, None, None), Vec::<String>::new());
    }
}

#[test]
fn switching_primary_stage_rebinds_primary_buffers() {
    let mut state = RenderPassState::default();
    let vertex = RenderStateKey::PrimaryBuffer(RenderStage::Vertex, 0, (7, 0));
    let mesh = RenderStateKey::PrimaryBuffer(RenderStage::Mesh, 0, (7, 0));
    let object = RenderStateKey::PrimaryBuffer(RenderStage::Object, 0, (7, 0));
    let fragment = RenderStateKey::FragmentBuffer(0, (7, 0));
    state.begin_draw(RenderStage::Vertex);
    assert!(state.changed(vertex));
    assert!(state.changed(fragment));
    state.begin_draw(RenderStage::Mesh);
    assert!(state.changed(mesh));
    assert!(!state.changed(fragment));
    state.begin_draw(RenderStage::Object);
    assert!(state.changed(object));
    assert!(state.changed(mesh));
    assert!(!state.changed(mesh));
    state.begin_draw(RenderStage::Vertex);
    assert!(state.changed(vertex));
    assert!(!state.changed(fragment));
}

#[test]
fn helper_compaction_preserves_dispatch_order_and_untouched_bindings() {
    for concurrent in [false, true] {
        let mut state = ComputePassState::default();
        let binding = ComputeBinding::Buffer((2, 16));
        assert!(state.binding_changed(0, binding));
        assert!(state.binding_changed(4, binding));
        let mut steps = vec![
            Compute::Dispatch { groups: [1, 1, 1] },
            Compute::Barrier,
            Compute::Barrier,
            Compute::Bytes { bytes: &[7], index: 0 },
            Compute::Dispatch { groups: [2, 1, 1] },
        ];
        state.compact_helper_steps(&mut steps, 1, concurrent);
        assert_eq!(steps.iter().filter(|step| matches!(step, Compute::Barrier)).count(), usize::from(concurrent));
        assert_eq!(steps.iter().filter_map(|step| match step {
            Compute::Dispatch { groups } => Some(*groups),
            _ => None,
        }).collect::<Vec<_>>(), [[1, 1, 1], [2, 1, 1]]);
        assert!(state.binding_changed(0, binding));
        assert!(!state.binding_changed(4, binding));
    }
}

#[test]
fn dispatches_rebind_after_translation_and_new_encoder() {
    let mut state = ComputePassState::default();
    let dispatch = |state: &mut ComputePassState| {
        let pipeline = usize::from(state.pipeline_changed(1, [8, 8, 1]));
        let bindings = (0..=4).filter(|&index| {
            state.binding_changed(index, ComputeBinding::Buffer((2, u64::from(index) * 16)))
        }).count();
        pipeline + bindings
    };
    assert_eq!(dispatch(&mut state), 6);
    assert_eq!(dispatch(&mut state), 0);
    // A translator changes the pipeline and most slots. The clamp counter
    // at slot 4 can stay bound across the next title dispatch.
    assert!(state.pipeline_changed(3, [64, 1, 1]));
    for index in 0..4 {
        state.invalidate_binding(index);
    }
    assert_eq!(dispatch(&mut state), 5);
    assert_eq!(dispatch(&mut ComputePassState::default()), 6);
    assert!(state.pipeline_changed(1, [4, 4, 1]));
    assert!(state.binding_changed(0, ComputeBinding::Empty));
    assert!(!state.binding_changed(0, ComputeBinding::Empty));
    state.invalidate_binding(0);
    assert!(state.binding_changed(0, ComputeBinding::Empty));
}

/// `VICTORY_METAL_COMPUTE_WRITE_FOLD`: a value write helper ahead of a title
/// dispatch and the hoisted draw translation after a trailing write share
/// the title's buffer slots. The title dispatch after a helper rebinds
/// exactly the slots the helper changed, and keeps the others.
#[test]
fn edge_write_helpers_and_translations_never_leak_into_title_bindings() {
    use crate::backend::metal_write_in_cs::{DST_INDEX, PARAMS_INDEX};
    let heap = ComputeBinding::Buffer((10, 0));
    let sampler = ComputeBinding::Buffer((11, 0));
    let top = ComputeBinding::Buffer((12, 256));
    let title = |state: &mut ComputePassState| -> Vec<u8> {
        [(msc::DESCRIPTOR_HEAP_BIND_POINT, heap), (msc::SAMPLER_HEAP_BIND_POINT, sampler), (msc::ARGUMENT_BUFFER_BIND_POINT, top)]
            .into_iter().filter(|&(index, binding)| state.binding_changed(index, binding)).map(|(index, _)| index).collect()
    };
    for concurrent in [false, true] {
        let mut state = ComputePassState::default();
        // A leading write: its destination and `setBytes` list.
        assert!(state.binding_changed(DST_INDEX, ComputeBinding::Buffer((20, 0))));
        let mut steps = vec![Compute::Bytes { bytes: &[1, 2, 3, 4], index: PARAMS_INDEX }, Compute::Dispatch { groups: [1, 1, 1] }];
        state.compact_helper_steps(&mut steps, 0, concurrent);
        assert_eq!(steps.len(), 2);
        // The first title dispatch binds all of its slots ...
        assert_eq!(title(&mut state), [0, 1, 2]);
        assert_eq!(title(&mut state), Vec::<u8>::new());
        // ... a trailing write touches two of them ...
        assert!(state.binding_changed(DST_INDEX, ComputeBinding::Buffer((21, 64))));
        let mut steps = vec![Compute::Bytes { bytes: &[5; 16], index: PARAMS_INDEX }, Compute::Dispatch { groups: [1, 1, 1] }];
        state.compact_helper_steps(&mut steps, 0, concurrent);
        assert_eq!(title(&mut state), [0, 1]);
        // ... and a translation (records, count, output, options, clamp
        // counter) all three; the title's argument buffer is rebound too.
        for (index, handle) in [(0, 30), (1, 31), (2, 32), (4, 33)] {
            assert!(state.binding_changed(index, ComputeBinding::Buffer((handle, 0))));
        }
        let mut steps = vec![Compute::Bytes { bytes: &[0; 8], index: 3 }, Compute::Dispatch { groups: [4, 1, 1] }];
        state.compact_helper_steps(&mut steps, 0, concurrent);
        assert_eq!(title(&mut state), [0, 1, 2]);
        // The clamp counter at slot 4 survives a title dispatch.
        assert!(!state.binding_changed(4, ComputeBinding::Buffer((33, 0))));
    }
}

#[test]
fn offset_rebind_moves_a_bound_buffer_by_offset_within_one_encoder() {
    let vertex = |offset| RenderStateKey::PrimaryBuffer(RenderStage::Vertex, 1, (9, offset));
    let fragment = |offset| RenderStateKey::FragmentBuffer(1, (9, offset));
    let mut state = RenderPassState { offset_rebind: true, ..Default::default() };
    state.begin_draw(RenderStage::Vertex);
    assert_eq!(state.rebind(vertex(0)), Rebind::Full);
    assert_eq!(state.rebind(vertex(0)), Rebind::Keep);
    assert_eq!(state.rebind(vertex(64)), Rebind::Offset);
    assert_eq!(state.rebind(RenderStateKey::PrimaryBuffer(RenderStage::Vertex, 1, (10, 64))), Rebind::Full, "another buffer");
    assert_eq!(state.rebind(fragment(64)), Rebind::Full, "the fragment table is its own");
    assert_eq!(state.rebind(fragment(128)), Rebind::Offset);
    state.push(&mut Vec::new(), Render::FragmentBytes { bytes: &[1], index: 1 });
    assert_eq!(state.rebind(fragment(192)), Rebind::Full, "bytes replaced the buffer");
    assert_eq!(state.rebind(RenderStateKey::Pipeline(3)), Rebind::Full);
    assert_eq!(state.rebind(RenderStateKey::Pipeline(3)), Rebind::Keep);
    assert_eq!(state.rebind(fragment(192)), Rebind::Full, "a new pipeline forgets the fragment table");
    state.begin_draw(RenderStage::Mesh);
    assert_eq!(state.rebind(RenderStateKey::PrimaryBuffer(RenderStage::Mesh, 1, (9, 0))), Rebind::Full);
    assert_eq!(state.rebind(RenderStateKey::PrimaryBuffer(RenderStage::Mesh, 1, (9, 256))), Rebind::Offset, "mesh argument buffer");
    state.begin_draw(RenderStage::Vertex);
    assert_eq!(state.rebind(vertex(128)), Rebind::Full, "a stage switch forgets the primary table");
    assert_eq!(state.rebind(fragment(256)), Rebind::Offset, "but not the fragment one");
    assert_eq!(state.rebind(RenderStateKey::PrimaryBuffer(RenderStage::Vertex, 40, (9, 0))), Rebind::Full, "untracked slot");
    assert_eq!(state.rebind(RenderStateKey::PrimaryBuffer(RenderStage::Vertex, 40, (9, 64))), Rebind::Full);
    let mut fresh = RenderPassState { offset_rebind: true, ..Default::default() };
    fresh.begin_draw(RenderStage::Vertex);
    assert_eq!(fresh.rebind(vertex(256)), Rebind::Full, "a new encoder knows nothing");
    let mut off = RenderPassState::default();
    off.begin_draw(RenderStage::Vertex);
    assert_eq!(off.rebind(vertex(0)), Rebind::Full);
    assert_eq!(off.rebind(vertex(64)), Rebind::Full, "switch off: as before");

    let mut compute = ComputePassState { offset_rebind: true, ..Default::default() };
    let buffer = |offset| ComputeBinding::Buffer((5, offset));
    assert_eq!(compute.binding_rebind(0, buffer(0)), Rebind::Full);
    assert_eq!(compute.binding_rebind(0, buffer(16)), Rebind::Offset);
    assert_eq!(compute.binding_rebind(0, buffer(16)), Rebind::Keep);
    assert_eq!(compute.binding_rebind(0, ComputeBinding::Empty), Rebind::Full);
    assert_eq!(compute.binding_rebind(0, buffer(32)), Rebind::Full, "after setBytes the slot holds no buffer");
    compute.invalidate_binding(0);
    assert_eq!(compute.binding_rebind(0, buffer(48)), Rebind::Full);
    assert_eq!(compute.binding_rebind(7, buffer(0)), Rebind::Full, "untracked slot");
    assert_eq!(compute.binding_rebind(7, buffer(16)), Rebind::Full);
    let mut off = ComputePassState::default();
    assert_eq!(off.binding_rebind(0, buffer(0)), Rebind::Full);
    assert_eq!(off.binding_rebind(0, buffer(16)), Rebind::Full);
}

#[test]
fn offset_rebind_does_not_cross_a_pipeline_change() {
    for stage in [RenderStage::Vertex, RenderStage::Mesh, RenderStage::Object] {
        let primary = |offset| RenderStateKey::PrimaryBuffer(stage, 2, (11, offset));
        let fragment = |offset| RenderStateKey::FragmentBuffer(2, (11, offset));
        let mut state = RenderPassState { offset_rebind: true, ..Default::default() };
        state.begin_draw(stage);
        assert_eq!(state.rebind(RenderStateKey::Pipeline(1)), Rebind::Full);
        assert_eq!(state.rebind(primary(0)), Rebind::Full);
        assert_eq!(state.rebind(fragment(0)), Rebind::Full);
        assert_eq!(state.rebind(RenderStateKey::Pipeline(2)), Rebind::Full, "another pipeline");
        assert_eq!(state.rebind(primary(256)), Rebind::Full, "{stage:?}: a full rebind, not offset-only");
        assert_eq!(state.rebind(fragment(256)), Rebind::Full, "fragment: a full rebind, not offset-only");
        // Under the same pipeline the offset form still follows a full bind.
        assert_eq!(state.rebind(primary(512)), Rebind::Offset);
        assert_eq!(state.rebind(fragment(512)), Rebind::Offset);
        assert_eq!(state.rebind(RenderStateKey::Pipeline(2)), Rebind::Keep);
        assert_eq!(state.rebind(primary(768)), Rebind::Offset, "the same pipeline again keeps the table");
    }

    let buffer = |offset| ComputeBinding::Buffer((11, offset));
    let mut compute = ComputePassState { offset_rebind: true, ..Default::default() };
    assert!(compute.pipeline_changed(1, [8, 8, 1]));
    assert_eq!(compute.binding_rebind(0, buffer(0)), Rebind::Full);
    assert!(compute.pipeline_changed(2, [8, 8, 1]), "another pipeline");
    assert_eq!(compute.binding_rebind(0, buffer(256)), Rebind::Full, "compute: a full rebind, not offset-only");
    assert_eq!(compute.binding_rebind(0, buffer(512)), Rebind::Offset);
    assert!(!compute.pipeline_changed(2, [8, 8, 1]));
    assert_eq!(compute.binding_rebind(0, buffer(768)), Rebind::Offset, "the same pipeline again keeps the table");

    // Off, the tables outlive a pipeline change as before.
    let mut off = ComputePassState::default();
    assert!(off.pipeline_changed(1, [8, 8, 1]));
    assert!(off.binding_changed(0, buffer(0)));
    assert!(off.pipeline_changed(2, [8, 8, 1]));
    assert!(!off.binding_changed(0, buffer(0)));
}
