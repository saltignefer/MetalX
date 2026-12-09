//! Tests of `metal_render`'s barrier-merge (TBDR) bookkeeping and its
//! pipeline-descriptor fixups, kept beside the module to hold it under the
//! asset-policy size cap.

use super::*;
use super::super::metal_submit_plan::barrier_merge;

#[test]
fn tbdr_line_logs_blocks_without_runs() {
    // The first count and each power of two; no runs is no crossing.
    assert!(crossed_power_of_two(0, 1) && crossed_power_of_two(3, 4) && crossed_power_of_two(5, 9));
    assert!(!crossed_power_of_two(0, 0) && !crossed_power_of_two(4, 7) && !crossed_power_of_two(9, 9));
    let mut blocked = [0; TBDR_BLOCKS];
    blocked[TbdrBlock::HeadDepthImagesUnknown as usize] = 7;
    blocked[TbdrBlock::DiffTargets as usize] = 2;
    blocked[TbdrBlock::AttachmentBarrier as usize] = 1;
    let totals = TbdrRuns { bytes: 3 << 20, ..TbdrRuns::default() };
    assert_eq!(tbdr_line(ReadOnlyRuns::Strict, totals, &blocked, [0; TBDR_DWR], 0, 0),
        "tbdr_merged_uav=0 tbdr_merged_same_att=0 tbdr_saved_load_store_mb=3 tbdr_blocked=3 \
         tbdr_blocked_reason=diff_targets:2,other_op:0,depth_images_unknown:0,depth_images_nonempty:0,uav_boundary:0,writes:0,attachment_barrier:1,no_follower:0,depth_write_read:0 \
         tbdr_head_reason=not_indirect_head:0,depth_images_unknown:7,depth_images_nonempty:0,uav_boundary:0,writes:0,merge_off:0 \
         tbdr_mode=strict tbdr_merged_direct_head=0 tbdr_merged_depth_images=0 tbdr_render_depth_conflicts=0 \
         tbdr_dwr_unknown_heap_has_z=0 tbdr_dwr_known_samples_z=0 tbdr_dwr_heap_absent=0 tbdr_legal_excused=0");
    // `2`'s runs: those a direct draw heads, those with depth images, and
    // the passes the encoder split again on a depth conflict.
    let totals = TbdrRuns { runs: 5, barriers: 9, bytes: 7 << 20, direct_heads: 2, depth_images: 4 };
    let mut blocked = [0; TBDR_BLOCKS];
    blocked[TbdrBlock::DepthWriteRead as usize] = 6;
    let line = tbdr_line(ReadOnlyRuns::DepthChecked, totals, &blocked, [4, 2, 1], 3, 0);
    assert!(line.starts_with("tbdr_merged_uav=9 tbdr_merged_same_att=5 tbdr_saved_load_store_mb=7 tbdr_blocked=6 "), "{line}");
    assert!(line.contains(",no_follower:0,depth_write_read:6 tbdr_head_reason="), "{line}");
    // `depth_write_read` split by its sampler, appended last.
    assert!(line.ends_with(" tbdr_mode=depth_checked tbdr_merged_direct_head=2 tbdr_merged_depth_images=4 tbdr_render_depth_conflicts=3 \
        tbdr_dwr_unknown_heap_has_z=4 tbdr_dwr_known_samples_z=2 tbdr_dwr_heap_absent=1 tbdr_legal_excused=0"), "{line}");
    // `3`'s excused writers, appended last.
    let line = tbdr_line(ReadOnlyRuns::AttachmentLegal, totals, &blocked, [0; TBDR_DWR], 0, 11);
    assert!(line.contains(" tbdr_mode=attachment_legal ") && line.ends_with(" tbdr_legal_excused=11"), "{line}");
    assert_eq!(TbdrBlock::DepthWriteRead as usize + 1, TBDR_BLOCKS);
    assert_eq!(TbdrBlock::DiffTargets as usize, TBDR_HEAD_BLOCKS);
}

#[test]
fn a_read_only_head_with_the_rule_off_is_not_a_writer() {
    use ReadOnlyRuns::{DepthChecked, Off, Strict};
    let ro_indirect = MergeDraw { read_only: true, ..MergeDraw::default() };
    for (runs, draw, why) in [(Off, ro_indirect, TbdrBlock::HeadMergeOff), (Strict, MergeDraw::default(), TbdrBlock::HeadWrites),
        (Off, MergeDraw::default(), TbdrBlock::HeadWrites), (DepthChecked, MergeDraw::default(), TbdrBlock::HeadWrites)] {
        assert!(barrier_merge(draw, draw, runs).is_err());
        assert_eq!(tbdr_head_block(runs, draw.read_only), why, "{runs:?} {draw:?}");
    }
    for runs in [Strict, DepthChecked] {
        assert_eq!(barrier_merge(ro_indirect, ro_indirect, runs), Ok(BarrierMerge::ReadOnly));
    }
}

/// Astra P1/P2: a read-only draw with no view heap bound that may name image
/// slots (a fixed-slot comparison sample, say) reads the heap the previous
/// draw of the merged pass left bound, which may hold a view of Z; and an
/// attachment whose texture the depth views do not track cannot be checked.
/// Both may sample the attachment, so the barrier against a writer of Z
/// stays.
#[test]
fn a_heapless_or_untracked_draw_may_sample_its_attachment() {
    use super::super::metal_submit_plan::barrier_merge_in_run;
    use ReadOnlyRuns::DepthChecked;
    let never = || -> bool { panic!("resolved without a heap or a tracked attachment") };
    // No heap, image slots unknown or listed: it may sample Z.
    assert!(attachment_sampled(true, true, false, true, never));
    // No heap and no image slots at all: nothing to sample.
    assert!(!attachment_sampled(true, true, false, false, never));
    // An attachment the depth views do not track: whatever its heap.
    for heap_bound in [false, true] {
        for depth_images in [false, true] {
            assert!(attachment_sampled(true, false, heap_bound, depth_images, never));
        }
    }
    // No attachment: nothing of it to sample.
    assert!(!attachment_sampled(false, false, false, true, never));
    // A tracked attachment and a bound heap: the resolution decides.
    assert!(attachment_sampled(true, true, true, true, || true));
    assert!(!attachment_sampled(true, true, true, true, || false));
    // The heapless sampler keeps the barrier against a writer of Z, in
    // either order.
    let ro = MergeDraw { read_only: true, ..MergeDraw::default() };
    let writer = MergeDraw { writes_depth: true, depth_images: true, ..ro };
    let heapless = MergeDraw {
        depth_images: true,
        samples_attachment: attachment_sampled(true, true, false, true, never),
        ..ro
    };
    let mut prior = RunDepth::default();
    prior.record(writer);
    assert_eq!(barrier_merge_in_run(writer, heapless, prior, DepthChecked), Err(MergeBlock::DepthWriteRead));
    let mut prior = RunDepth::default();
    prior.record(heapless);
    assert_eq!(barrier_merge_in_run(heapless, writer, prior, DepthChecked), Err(MergeBlock::DepthWriteRead));
    // Counted as `tbdr_dwr_heap_absent`, ahead of the run's other samplers.
    let mut run = PlanRunDepth::default();
    run.note_sampler(DwrSampler::KnownSamplesZ);
    run.note_sampler(DwrSampler::HeapAbsent);
    run.note_sampler(DwrSampler::UnknownHeapHasZ);
    assert_eq!(run.sampler, Some(DwrSampler::HeapAbsent));
}

#[test]
fn dual_source_requires_two_written_outputs_and_an_active_factor() {
    use sys::WMTBlendFactor as F;
    let mut desc = RenderPipelineDesc::default();
    desc.colors[0] = victory_metal::render::ColorDesc {
        pixel_format: sys::WMTPixelFormat::WMTPixelFormatRGBA8Unorm.0,
        blending: true,
        src_rgb: F::WMTBlendFactorSource1Color.0,
        dst_rgb: F::WMTBlendFactorOneMinusSource1Color.0,
        write_mask: 0xf,
        ..Default::default()
    };
    desc.colors[1] = desc.colors[0];
    let mut dual = desc;
    assert_eq!(fragment_stage(&mut dual, Some(0b11)), Stage::FragmentDualSource);
    assert_eq!(dual.colors[0], desc.colors[0]);
    assert_eq!(dual.colors[1].write_mask, 0);
    let mut single = desc;
    assert_eq!(fragment_stage(&mut single, Some(0b1)), Stage::Fragment);
    assert_eq!(single.colors[0].src_rgb, F::WMTBlendFactorZero.0);
    assert_eq!(single.colors[0].dst_rgb, F::WMTBlendFactorOne.0);
    assert!(single.colors[0].blending);
    desc.colors[0].write_mask = 1; // alpha only
    assert_eq!(fragment_stage(&mut desc, Some(0b11)), Stage::Fragment);
}

#[test]
fn bound_integer_target_bypasses_blending_after_format_override() {
    use sys::WMTPixelFormat as F;
    let mut desc = RenderPipelineDesc::default();
    let unorm = F::WMTPixelFormatRGBA8Unorm.0;
    let integer = F::WMTPixelFormatR8Uint.0;
    desc.colors[..2].fill(victory_metal::render::ColorDesc {
        pixel_format: unorm,
        blending: true,
        write_mask: 3,
        ..Default::default()
    });
    let bound = GraphicsVariant { colors: [integer, unorm, 0, 0, 0, 0, 0, 0], strides: [0; 32], depth: 0, stencil: 0, rects: false };
    apply_bound_formats(&mut desc, &bound);
    assert_eq!(desc.colors[0].pixel_format, integer);
    assert!(!desc.colors[0].blending);
    assert_eq!(desc.colors[0].write_mask, 3);
    assert!(desc.colors[1].blending);
}

#[test]
fn attachmentless_pso_clears_declared_formats_and_keeps_the_fragment_stage() {
    let mut desc = RenderPipelineDesc {
        depth_format: sys::WMTPixelFormat::WMTPixelFormatDepth32Float_Stencil8.0,
        stencil_format: sys::WMTPixelFormat::WMTPixelFormatDepth32Float_Stencil8.0,
        sample_count: 4,
        ..Default::default()
    };
    desc.colors[0].pixel_format = sys::WMTPixelFormat::WMTPixelFormatRGBA8Unorm.0;
    desc.colors[0].blending = true;
    let bound = GraphicsVariant { colors: [0; 8], depth: 0, stencil: 0, strides: [0; 32], rects: false };
    apply_bound_formats(&mut desc, &bound);
    assert_eq!(fragment_stage(&mut desc, Some(0)), Stage::Fragment);
    assert!(desc.colors.iter().all(|c| c.pixel_format == 0 && !c.blending && c.write_mask == 0));
    assert_eq!((desc.depth_format, desc.stencil_format, desc.sample_count), (0, 0, 4));
}

#[test]
fn graphics_uav_binding_with_empty_om_records_a_pass_and_keeps_its_bounds() {
    use windows::Win32::{Foundation::RECT, Graphics::Direct3D12::D3D12_VIEWPORT};

    let mut state = crate::draw::State::default();
    // The graphics root UAV set by SetGraphicsRootUnorderedAccessView.
    let buffer = [0u32; 16];
    state.set_view(false, 0, buffer.as_ptr() as u64);
    state.metal_set_targets(&[], 0);
    state.metal_set_viewports(&[D3D12_VIEWPORT { Width: 128.0, Height: 64.0, MaxDepth: 1.0, ..Default::default() }]);
    state.metal_set_scissors(&[RECT { left: 4, top: 8, right: 100, bottom: 62 }]);
    let recorded = state.record_draw_raster(false).unwrap();
    assert_eq!(recorded.grid.pass_extent(None, 1), Some((128, 64, 1)));
    assert_eq!(recorded.scissor, Some([4, 8, 96, 54]));

    // Rebinding an unresolved descriptor must not inherit that empty OM.
    let empty_slot = [0u64; 16];
    let handle = empty_slot.as_ptr() as u64;
    state.metal_set_targets(&[handle], 0);
    assert_eq!(state.record_draw_raster(false).unwrap_err(), "attachments unavailable");
    state.metal_set_targets(&[], handle);
    assert_eq!(state.record_draw_raster(false).unwrap_err(), "attachments unavailable");
    assert_eq!(recorded.viewport, Some([0.0, 0.0, 128.0, 64.0, 0.0, 1.0]));
}
