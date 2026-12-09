//! Render-pass merge planning: inline resolves, TBDR run merging and clear folding.

use super::*;

/// The resolve right after the draw pass of `draws` (which ends before op
/// `end`), moved into the store of the pass's attachment it resolves: its
/// store action is set, and the destination returned. The source is kept
/// stored unless a full clear or discard overwrites it before it is read.
pub(super) fn inline_resolve(tiles: &TilePlan<'_>, end: usize, draws: &[&MetalOp], pass: &mut RenderPassDesc) -> Option<(ColorResolve, usize)> {
    let Some(MetalOp::ResolveUnread { draws: unread }) = tiles.ops.get(end).copied() else { return None };
    let Some(MetalOp::Resolve { src, dst, dst_resource, plan }) = tiles.ops.get(end + 1).copied() else { return None };
    let Some(MetalOp::Draw(first)) = draws.first() else { return None };
    let writes = draws.iter().any(|op| matches!(op, MetalOp::Draw(d) if d.pso.writes_shader_memory || d.writes_image()));
    let fit = ResolveFit {
        src: (src.texture.handle(), plan.src_slice()),
        dst: dst.texture.handle(),
        whole: whole_hardware_resolve(src, dst, plan, pass),
        // The pass's draws run right before the hint, so they are its last.
        unread: draws.len() <= *unread,
    };
    let colors: Vec<_> = first.targets.iter().map(|target| target.as_ref().map(|target| target.plane(0))).collect();
    let slot = inline_resolve_slot(&colors, first.depth.as_ref().map(|depth| depth.texture.texture.handle()), &fit, writes)?;
    let target = first.targets[slot].as_ref()?;
    // A hardware resolve needs the source attachment in the destination's format.
    if target.format_view.is_some() {
        return None;
    }
    // A slot the pass binds nothing for (one it trimmed too) keeps its resolve as its own op.
    let color = super::super::metal_tbdr_trim_color::resolve_store(&mut pass.colors, slot)?;
    color.store_action = if tiles.store(target, 0, end + 2) == sys::WMTStoreAction::WMTStoreActionDontCare {
        sys::WMTStoreAction::WMTStoreActionMultisampleResolve
    } else {
        sys::WMTStoreAction::WMTStoreActionStoreAndMultisampleResolve
    };
    let (level, slice) = plan.dst_subresource();
    Some((ColorResolve { slot, texture: dst.texture.handle(), level, slice }, *dst_resource))
}

/// Whether `plan` resolves all of `src` onto a whole subresource of `dst`
/// in hardware, in the format of both textures (no views), at the size and
/// sample count of `pass`: what a pass's resolve store does.
pub(super) fn whole_hardware_resolve(src: &MetalTexture, dst: &MetalTexture, plan: &ResolvePlan, pass: &RenderPassDesc) -> bool {
    let format = src.texture.pixel_format();
    // One encoder without depth reads is the hardware path.
    if dst.texture.pixel_format() != format || plan.encoders() != 1 || plan.depth_reads().is_some() {
        return false;
    }
    let size = |texture: &MetalTexture| [texture.desc.width as u32, texture.desc.height.max(1)];
    if size(src) != [pass.width, pass.height] || src.desc.sample_count.max(1) != u32::from(pass.sample_count) {
        return false;
    }
    let info = |texture: &MetalTexture| ResolveTexture {
        size: size(texture),
        mips: texture.mips,
        slices: texture.slices,
        samples: texture.desc.sample_count.max(1),
        format: texture.pixel.0,
        renderable: texture.desc.flags & 3 != 0,
    };
    let (level, slice) = plan.dst_subresource();
    let dst_sub = u32::from(level) + u32::from(slice) * dst.mips;
    // The same plan in the source's own format resolves the same texels.
    ResolvePlan::new(info(src), plan.src_slice().into(), info(dst), dst_sub, format.0) == Some(*plan)
}

pub(super) fn note_inline_resolve() {
    static INLINE_RESOLVES: AtomicU64 = AtomicU64::new(0);
    let resolves = INLINE_RESOLVES.fetch_add(1, Ordering::Relaxed) + 1;
    if resolves.is_power_of_two() {
        tracing::info!(resolves, "Metal resolve ran in its render pass's store");
    }
}

pub(super) fn same_targets(a: &MetalDrawCmd, b: &MetalDrawCmd, normalize: bool) -> bool {
    if !a.raster.grid.same_grid(a.pso.sample_count, b.raster.grid, b.pso.sample_count) {
        return false;
    }
    if !normalize {
        let key = |t: &Option<MetalTargetRef>| t.as_ref().map(MetalTargetRef::key);
        return key(&a.depth) == key(&b.depth) && a.targets.iter().map(key).eq(b.targets.iter().map(key));
    }
    let slots = |draw: &MetalDrawCmd| attachment_slots(&draw.targets).len();
    let key = |t: &Option<MetalTargetRef>| t.as_ref().map(|t| (t.key(), t.texture.texture.handle()));
    slots(a) == slots(b) && key(&a.depth) == key(&b.depth)
        && a.targets[..slots(a)].iter().map(key).eq(b.targets[..slots(b)].iter().map(key))
}

pub(super) fn no_depth_views(heap: Option<&Buffer>, slots: &DepthImageSlots) -> bool {
    heap.is_none() || (slots.reads.as_ref().is_some_and(Vec::is_empty) && slots.writes.as_ref().is_some_and(Vec::is_empty))
}

// Attachment keys say nothing about descriptors, root GPU addresses or
// vertex/index fetches. Only a direct draw with none of those inputs has
// a complete attachment-only footprint.
pub(super) fn attachment_only(draw: &MetalDrawCmd) -> bool {
    matches!(draw.call, MetalDrawCall::Draw { .. } | MetalDrawCall::DrawMesh { .. })
        && !draw.pso.writes_shader_memory && draw.heap.is_none()
        && draw.pso.primary_translation.used.is_empty()
        && draw.pso.pixel_translation.as_ref().is_none_or(|t| t.used.is_empty())
        && draw.primary_top.is_empty() && draw.pixel_top.is_empty()
        && draw.primary_tables.is_empty() && draw.pixel_tables.is_empty()
        && draw.vertex_buffers.is_empty() && draw.geometry_vertices.is_none()
        && draw.primary_guest_roots.is_empty() && draw.pixel_guest_roots.is_empty()
}

/// `VICTORY_METAL_TBDR_MERGE_INDIRECT` (`3`, attachment-legal, unless `0`,
/// `1` or `2`):
/// read-only draws of identical attachments share one pass across guest
/// barriers that do not name an attachment ([`barrier_merge`],
/// [`ReadOnlyRuns`]).
pub(super) fn tbdr_merge_indirect() -> ReadOnlyRuns {
    static RUNS: OnceLock<ReadOnlyRuns> = OnceLock::new();
    *RUNS.get_or_init(|| {
        let runs = ReadOnlyRuns::parse(std::env::var("VICTORY_METAL_TBDR_MERGE_INDIRECT").ok().as_deref());
        tracing::info!(mode = runs.key(), "Metal read-only passes merge across guest barriers (VICTORY_METAL_TBDR_MERGE_INDIRECT)");
        runs
    })
}

/// Whether `VICTORY_METAL_TBDR_MERGE_INDIRECT=2` (`DepthChecked`) or `3`
/// (`AttachmentLegal`) is active.
pub(in crate::backend) fn tbdr_depth_checked() -> bool {
    tbdr_merge_indirect().checks_depth()
}

/// Why a draw does not head a read-only run (`tbdr_head_reason`), and
/// what ended or stopped a read-only run merged across barriers
/// (`tbdr_blocked_reason`), as `[vm-tbdr]` counts them. Diagnostic only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum TbdrBlock {
    /// Heads: a draw the direct rule takes, not counted as a run (with
    /// `VICTORY_METAL_TBDR_MERGE_INDIRECT=2`, a direct draw that writes).
    HeadNotIndirect,
    /// Heads: its depth images are not known, or it names some (never with
    /// `VICTORY_METAL_TBDR_MERGE_INDIRECT=2`: such a head writes, counted as
    /// `HeadWrites`).
    HeadDepthImagesUnknown,
    HeadDepthImagesNonempty,
    /// Heads: an attachmentless UAV raster.
    HeadUavBoundary,
    /// Heads: an indirect draw that writes memory (with `2`, any draw that
    /// writes memory and names depth images).
    HeadWrites,
    /// Heads: a read-only indirect draw with read-only runs off
    /// (`VICTORY_METAL_TBDR_MERGE_INDIRECT=0`).
    HeadMergeOff,
    /// After a read-only head: a draw of other attachments.
    DiffTargets,
    /// After a read-only head: neither a draw nor a barrier.
    OtherOp,
    /// After a read-only head: a draw whose depth images are not known, or
    /// that names some.
    DepthImagesUnknown,
    DepthImagesNonempty,
    /// After a read-only head: an attachmentless UAV raster.
    UavBoundary,
    /// After a read-only head: a draw that writes memory.
    Writes,
    /// A barrier that names an attachment of a read-only run.
    AttachmentBarrier,
    /// A read-only head that reached the end of the submission (past
    /// trailing barriers, if any) with no draw to merge.
    NoFollower,
    /// After a read-only run's draw that writes its depth-stencil
    /// attachment, a draw that may sample it; or after one that may sample
    /// it, a draw that writes it (`MergeBlock::DepthWriteRead`,
    /// `MergeDraw::samples_attachment`). Last: keys only append.
    DepthWriteRead,
}

pub(super) const TBDR_BLOCKS: usize = 15;
/// Of [`TbdrBlock`], the head reasons come first.
pub(super) const TBDR_HEAD_BLOCKS: usize = 6;
pub(super) const TBDR_BLOCK_KEYS: [&str; TBDR_BLOCKS] = [
    "not_indirect_head", "depth_images_unknown", "depth_images_nonempty", "uav_boundary", "writes", "merge_off",
    "diff_targets", "other_op", "depth_images_unknown", "depth_images_nonempty", "uav_boundary", "writes", "attachment_barrier",
    "no_follower", "depth_write_read",
];
pub(super) static TBDR_MERGED_RUNS: AtomicU64 = AtomicU64::new(0);
pub(super) static TBDR_MERGED_BARRIERS: AtomicU64 = AtomicU64::new(0);
pub(super) static TBDR_SAVED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static TBDR_DIRECT_HEADS: AtomicU64 = AtomicU64::new(0);
pub(super) static TBDR_DEPTH_RUNS: AtomicU64 = AtomicU64::new(0);
pub(super) static TBDR_BLOCKED: [AtomicU64; TBDR_BLOCKS] = [const { AtomicU64::new(0) }; TBDR_BLOCKS];
/// `depth_write_read` by its sampler ([`TbdrStats::dwr`]), as
/// `tbdr_dwr_unknown_heap_has_z`, `tbdr_dwr_known_samples_z` and
/// `tbdr_dwr_heap_absent` ([`DwrSampler`]).
pub(super) const TBDR_DWR: usize = 3;

/// Of a `depth_write_read` block, the draw that may sample the attachment
/// (`tbdr_dwr_*`, diagnostic only). Indexes [`TbdrStats::dwr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DwrSampler {
    /// It lists no read slots and its heap has a depth view of the attachment.
    UnknownHeapHasZ = 0,
    /// It lists a read slot of the attachment.
    KnownSamplesZ = 1,
    /// It binds no view heap but may name image slots: the encoder leaves the
    /// previous draw's heap bound, so it is taken to sample the attachment.
    HeapAbsent = 2,
}
pub(super) static TBDR_DWR_BLOCKED: [AtomicU64; TBDR_DWR] = [const { AtomicU64::new(0) }; TBDR_DWR];
/// `VICTORY_METAL_TBDR_MERGE_INDIRECT=3`: read-only draws `2` would take to
/// sample their attachment whose every view of it is a plane they write of
/// the subresource they bind ([`WrittenAttachment`]), so not samplers
/// (`tbdr_legal_excused`).
pub(super) static TBDR_LEGAL_EXCUSED: AtomicU64 = AtomicU64::new(0);
/// Render passes split on a depth conflict (`Split::RenderDepthConflict`),
/// merged runs or not: their growth over a `1` run is what `2` plans and
/// the encoder splits again.
pub(super) static TBDR_DEPTH_CONFLICTS: AtomicU64 = AtomicU64::new(0);

/// Read-only runs merged across barriers: one submission's, or the totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TbdrRuns {
    pub(super) runs: u64,
    pub(super) barriers: u64,
    /// Modelled load plus store bytes saved.
    pub(super) bytes: u64,
    /// Runs a direct draw heads (only `VICTORY_METAL_TBDR_MERGE_INDIRECT=2`).
    pub(super) direct_heads: u64,
    /// Runs with a draw whose depth images are not known or not empty (only `2`).
    pub(super) depth_images: u64,
}

/// One submission's planned read-only runs and blocks, noted once its
/// encoding has counted the passes it split again on a depth conflict
/// ([`note_tbdr_merges`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct TbdrStats {
    pub(super) mode: ReadOnlyRuns,
    pub(super) runs: TbdrRuns,
    pub(super) blocked: [u64; TBDR_BLOCKS],
    /// Of `TbdrBlock::DepthWriteRead`, by the draw that may sample the
    /// attachment ([`DwrSampler`]).
    pub(super) dwr: [u64; TBDR_DWR],
    /// Draws `3` excused from sampling their attachment (only `3`).
    pub(super) excused: u64,
}

/// Load plus store bytes of one pass of `draw`'s attachments, per plane.
pub(super) fn attachment_bytes(draw: &MetalDrawCmd) -> u64 {
    let plane = |target: &MetalTargetRef, aspect: u8| {
        let (width, height, samples) = target.raster_extent();
        u64::from(width) * u64::from(height) * u64::from(samples)
            * u64::from(gpu_profile::plane_bytes(target.texture.pixel.0, aspect))
    };
    draw.targets.iter().flatten().map(|target| plane(target, gpu_profile::COLOR)).sum::<u64>()
        + draw.depth.iter().map(|target| plane(target, gpu_profile::DEPTH) + plane(target, gpu_profile::STENCIL)).sum::<u64>()
}

/// Whether a total that went from `before` to `after` crossed a power of
/// two (the first one counted included).
pub(super) fn crossed_power_of_two(before: u64, after: u64) -> bool {
    after > before && (before + 1).next_power_of_two() <= after
}

/// The `[vm-tbdr]` line of the totals. Fields only append: run tables
/// read the line by key.
pub(super) fn tbdr_line(mode: ReadOnlyRuns, totals: TbdrRuns, blocked: &[u64; TBDR_BLOCKS], dwr: [u64; TBDR_DWR], depth_conflicts: u64,
    excused: u64) -> String {
    let reasons = |range: std::ops::Range<usize>| range.map(|i| format!("{}:{}", TBDR_BLOCK_KEYS[i], blocked[i])).collect::<Vec<_>>().join(",");
    format!(
        "tbdr_merged_uav={} tbdr_merged_same_att={} tbdr_saved_load_store_mb={} tbdr_blocked={} \
         tbdr_blocked_reason={} tbdr_head_reason={} tbdr_mode={} tbdr_merged_direct_head={} \
         tbdr_merged_depth_images={} tbdr_render_depth_conflicts={depth_conflicts} \
         tbdr_dwr_unknown_heap_has_z={} tbdr_dwr_known_samples_z={} tbdr_dwr_heap_absent={} \
         tbdr_legal_excused={excused}",
        totals.barriers,
        totals.runs,
        totals.bytes >> 20,
        blocked[TBDR_HEAD_BLOCKS..].iter().sum::<u64>(),
        reasons(TBDR_HEAD_BLOCKS..TBDR_BLOCKS),
        reasons(0..TBDR_HEAD_BLOCKS),
        mode.key(),
        totals.direct_heads,
        totals.depth_images,
        dwr[DwrSampler::UnknownHeapHasZ as usize],
        dwr[DwrSampler::KnownSamplesZ as usize],
        dwr[DwrSampler::HeapAbsent as usize],
    )
}

/// Adds one submission's read-only merges and blocks, after its encoding;
/// logs the totals as `[vm-tbdr]` when the runs or the blocks (head reasons
/// included) cross a power of two, so a submission stream with no merged run
/// still shows why.
pub(super) fn note_tbdr_merges(TbdrStats { mode, runs, blocked, dwr, excused }: TbdrStats) {
    // The other counts come with runs only.
    let blocked_total = blocked.iter().sum::<u64>();
    if excused != 0 {
        TBDR_LEGAL_EXCUSED.fetch_add(excused, Ordering::Relaxed);
    }
    if runs.runs == 0 && blocked_total == 0 {
        return;
    }
    // The total after adding `count`.
    let add = |total: &AtomicU64, count: u64| {
        count + if count != 0 { total.fetch_add(count, Ordering::Relaxed) } else { total.load(Ordering::Relaxed) }
    };
    let blocks_after = TBDR_BLOCKED.iter().zip(blocked).map(|(total, count)| add(total, count)).sum::<u64>();
    for (total, count) in TBDR_DWR_BLOCKED.iter().zip(dwr) {
        add(total, count);
    }
    let totals = TbdrRuns {
        runs: add(&TBDR_MERGED_RUNS, runs.runs),
        barriers: add(&TBDR_MERGED_BARRIERS, runs.barriers),
        bytes: add(&TBDR_SAVED_BYTES, runs.bytes),
        direct_heads: add(&TBDR_DIRECT_HEADS, runs.direct_heads),
        depth_images: add(&TBDR_DEPTH_RUNS, runs.depth_images),
    };
    if crossed_power_of_two(totals.runs - runs.runs, totals.runs)
        || crossed_power_of_two(blocks_after - blocked_total, blocks_after) {
        let blocked = TBDR_BLOCKED.each_ref().map(|count| count.load(Ordering::Relaxed));
        let dwr = TBDR_DWR_BLOCKED.each_ref().map(|count| count.load(Ordering::Relaxed));
        tracing::info!("[vm-tbdr] {}{}", tbdr_line(mode, totals, &blocked, dwr, TBDR_DEPTH_CONFLICTS.load(Ordering::Relaxed),
            TBDR_LEGAL_EXCUSED.load(Ordering::Relaxed)), metal_render_merge::v2_telemetry(mode, totals.runs, totals.barriers,
                totals.bytes, blocked[TbdrBlock::DepthWriteRead as usize]));
    }
}

/// Why an indirect draw (`read_only`: writing nothing but its
/// attachments) heads no read-only run: it writes, or the rule is off.
pub(super) fn tbdr_head_block(runs: ReadOnlyRuns, read_only: bool) -> TbdrBlock {
    if read_only && runs == ReadOnlyRuns::Off { TbdrBlock::HeadMergeOff } else { TbdrBlock::HeadWrites }
}

/// Whether `draw`'s shaders' depth images are listed (empty or not).
pub(super) fn depth_images_known(draw: &MetalDrawCmd) -> bool {
    draw.depth_images.reads.is_some() && draw.depth_images.writes.is_some()
}

/// What `d` brings to a pass merged across guest barriers, but
/// `samples_attachment` ([`samples_attachment`]).
pub(super) fn merge_draw(d: &MetalDrawCmd) -> MergeDraw {
    MergeDraw {
        direct: !d.call.reads_indirect_args(),
        read_only: !d.pso.writes_shader_memory && d.pso.read_only_stages && !d.writes_image(),
        depth_images: !(d.depth_images.reads.as_ref().is_some_and(Vec::is_empty)
            && d.depth_images.writes.as_ref().is_some_and(Vec::is_empty)),
        uav_boundary: d.raster.grid.requires_uav_boundary(),
        writes_depth: d.depth.is_some() && (d.pso.depth_write || d.pso.stencil_write),
        samples_attachment: false,
        samples_color: false,
        image_free: !d.pso.primary_translation.image_stores && d.pso.pixel_translation.as_ref().is_none_or(|t| !t.image_stores),
        stores: d.pso.writes_shader_memory,
    }
}

/// The rule of [`samples_attachment`], its depth views resolved by
/// `resolved` (asked only when they decide):
/// - no depth attachment: nothing to sample;
/// - an attachment whose texture is no depth texture to the depth machinery
///   (`MetalTexture::is_depth`): its views are not in `DepthHeapViews`, so
///   the resolution cannot see them: it may be sampled;
/// - no view heap bound, but image slots that may be named (`depth_images`):
///   the encoder binds no heap for it (`d.heap` is `None`), so it reads the
///   heap the run's previous draw left bound, which may hold the attachment:
///   it may be sampled;
/// - else whether a depth view its shaders may name is of the attachment.
pub(super) fn attachment_sampled(attached: bool, depth_texture: bool, heap_bound: bool, depth_images: bool,
    resolved: impl FnOnce() -> bool) -> bool {
    match (attached, depth_texture, heap_bound) {
        (false, _, _) => false,
        (true, false, _) => true,
        (true, true, false) => depth_images,
        (true, true, true) => resolved(),
    }
}

/// [`MergeDraw::samples_attachment`] of `draw`: whether a depth view its
/// shaders may name (natively or through the shadow copy, read or written)
/// is of its depth attachment's texture or another wrapper over the
/// attachment's guest resource. Unknown read slots name every depth view of
/// the draw's heap (`DepthReads::of`); a heap without a depth view binds no
/// texture to sample. A draw without a heap that may name image slots
/// samples whatever heap stays bound, and an attachment the depth views do
/// not track is taken to be sampled ([`attachment_sampled`]). With
/// `written` (`VICTORY_METAL_TBDR_MERGE_INDIRECT=3`), the views of the
/// planes the draw writes of the subresource it binds are not samples
/// ([`WrittenAttachment::excuses`]). Resolved through the submission's
/// `resolution`, which the encoding goes on to use; `memo` keeps one answer
/// per resolved access, attachment and written planes.
///
/// Returns whether it may sample the attachment, and whether only `written`
/// made it not (`tbdr_legal_excused`).
pub(super) fn samples_attachment<'k, 'a>(
    resolution: &mut part_cache::Resolution<'k, 'a>,
    depth_heaps: &'a HashMap<u64, Arc<DepthHeapViews>>,
    memo: &mut HashMap<(DepthAccessId, AttachmentDepth, Option<WrittenAttachment>), (bool, bool), PlanHash>,
    draw: &'k MetalDrawCmd,
    depth_images: bool,
    written: Option<WrittenAttachment>,
) -> (bool, bool) {
    let Some(target) = draw.depth.as_ref() else { return (false, false) };
    let mut excused = false;
    let sampled = attachment_sampled(true, target.texture.tracks_depth_views(), draw.heap.is_some(), depth_images, || {
        let attachment = AttachmentDepth { texture: target.texture.texture.handle(), resource: target.resource };
        let id = resolve_depth(resolution, depth_heaps, draw.depth_binding());
        let (sampled, was_excused) = *memo.entry((id, attachment, written)).or_insert_with(|| {
            let mut named = false;
            let sampled = resolution.access(id, None, None).names_any(|key, view| {
                attachment.named_by(key.texture, view.resource_key) && {
                    named = true;
                    !written.is_some_and(|w| w.excuses(key.texture, key.level, key.slice, key.plane))
                }
            });
            (sampled, !sampled && named)
        });
        excused = was_excused;
        sampled
    });
    (sampled, excused)
}

/// The planes `draw` writes of the subresource its depth-stencil view binds
/// ([`WrittenAttachment`]): depth if its pipeline writes depth and the
/// format has a depth plane, stencil likewise. The pipeline's flags are the
/// guest's depth-stencil state (`depth_enable && depth_write_mask`, a
/// stencil face with a write mask and an op but `KEEP`), only ever cleared
/// (`VICTORY_NO_DEPTH_WRITE`), so a written plane here is one the guest
/// writes through its view, unless the view makes that plane read-only
/// (`dsv_read_only`: `READ_ONLY_DEPTH` / `READ_ONLY_STENCIL`), which leaves
/// it in a state shaders may read. None for a texture allocated from a later mip
/// (`alloc_first_mip`): its depth views count guest levels, so only a
/// texture with all its levels compares them with the attachment's.
pub(super) fn written_attachment(draw: &MetalDrawCmd) -> Option<WrittenAttachment> {
    let target = draw.depth.as_ref()?;
    if target.texture.alloc_first_mip != 0 {
        return None;
    }
    let pixel = target.texture.pixel;
    WrittenAttachment::through_view(target.texture.texture.handle(), target.level, target.slice, draw.dsv_read_only,
        draw.pso.depth_write && pixel != sys::WMTPixelFormat::WMTPixelFormatStencil8,
        draw.pso.stencil_write && has_stencil(pixel))
}

/// Of a draw that may sample its attachment, which kind of sampler it is
/// ([`DwrSampler`]).
pub(super) fn dwr_sampler(draw: &MetalDrawCmd) -> DwrSampler {
    if draw.heap.is_none() {
        DwrSampler::HeapAbsent
    } else if draw.depth_images.reads.is_none() {
        DwrSampler::UnknownHeapHasZ
    } else {
        DwrSampler::KnownSamplesZ
    }
}

/// A read-only run's depth use as `plan_merge_order` follows it: the rule's
/// [`RunDepth`], and the least known sampler of the attachment among its
/// draws (`tbdr_dwr_*`, diagnostic only).
#[derive(Clone, Copy, Default)]
pub(super) struct PlanRunDepth {
    pub(super) depth: RunDepth,
    pub(super) sampler: Option<DwrSampler>,
}

impl PlanRunDepth {
    /// The kind a `depth_write_read` block counts when a writer meets the
    /// run's sampler: the heap absent before unknown slots before known.
    pub(super) fn note_sampler(&mut self, sampler: DwrSampler) {
        let rank = |s: DwrSampler| match s {
            DwrSampler::KnownSamplesZ => 0,
            DwrSampler::UnknownHeapHasZ => 1,
            DwrSampler::HeapAbsent => 2,
        };
        if self.sampler.is_none_or(|old| rank(sampler) > rank(old)) {
            self.sampler = Some(sampler);
        }
    }
}

/// `VICTORY_METAL_TBDR_HOIST_OTHER` ([`metal_tbdr_defer`]): moves value
/// writes behind the draws of the same attachments after them (`On`), or
/// counts the moves on a copy (`Shadow`). A crossed draw stores to no
/// buffer and no image; an indirect one's argument and count bytes provably
/// miss every write of the block ([`metal_tbdr_defer::args_disjoint`]).
fn defer_value_writes(ops: &[&MetalOp], order: &mut [usize], mode: metal_tbdr_defer::Mode) {
    use metal_tbdr_defer::{DeferOp, Refusal, TitleBytes};
    let title = |(start, end): (u64, u64)| TitleBytes {
        start, end, private: crate::backend::title_memory::title_memory_private(start, end - start),
    };
    let kind = |i: usize| match ops[i] {
        MetalOp::Draw(_) => DeferOp::Draw,
        MetalOp::WriteBuffer { .. } => DeferOp::ValueWrite,
        MetalOp::UavBarrier(_) => DeferOp::Barrier,
        _ => DeferOp::Other,
    };
    let same = |a: usize, b: usize| matches!((ops[a], ops[b]), (MetalOp::Draw(a), MetalOp::Draw(b)) if same_targets(a, b, true));
    let member = |b: usize, block: &[usize]| {
        let MetalOp::Draw(draw) = ops[b] else { unreachable!("a draw") };
        if draw_may_write_buffer(draw) || draw.writes_image() {
            return Err(Refusal::Writes);
        }
        let Some(reads) = draw.call.indirect_title_ranges() else { return Ok(false) };
        let reads = reads.ok_or(Refusal::Args)?;
        for &w in block {
            let MetalOp::WriteBuffer { address, bytes, .. } = ops[w] else { unreachable!("a value write") };
            let write = title((*address, address + *bytes as u64));
            if !reads.iter().all(|&read| metal_tbdr_defer::args_disjoint(write, title(read))) {
                return Err(Refusal::Args);
            }
        }
        Ok(true)
    };
    let pass_bytes = |p: usize| match ops[p] {
        MetalOp::Draw(draw) => 2 * attachment_bytes(draw),
        _ => 0,
    };
    let stats = if mode == metal_tbdr_defer::Mode::On {
        metal_tbdr_defer::defer_value_writes(order, kind, same, member, pass_bytes)
    } else {
        metal_tbdr_defer::defer_value_writes(&mut order.to_vec(), kind, same, member, pass_bytes)
    };
    metal_tbdr_defer::note(mode, stats);
}

/// The new order of `ops`, if it changed, and the read-only runs it
/// planned, for [`note_tbdr_merges`] once the submission is encoded. With
/// `VICTORY_METAL_TBDR_MERGE_INDIRECT=2` the depth access of read-only draws
/// is resolved through `resolution` against `depth_heaps`, the snapshot and
/// resolver the encoding uses.
pub(super) fn plan_merge_order<'op: 'k, 'k, 'a>(
    ops: &[&'op MetalOp],
    options: MergeOptions,
    resolution: &mut part_cache::Resolution<'k, 'a>,
    depth_heaps: &'a HashMap<u64, Arc<DepthHeapViews>>,
    list_starts: &[usize],
    mut exact_slots: Option<&mut native_depth::SubmissionExactDrawSlots>,
) -> (Option<Vec<PlannedOp<'op>>>, Option<TbdrStats>) {
    if options.level == 0 { return (None, None); }
    let has_clear_or_barrier = ops.iter().any(|op| {
        matches!(op, MetalOp::ClearRtv { .. } | MetalOp::ClearDsv { .. } | MetalOp::DepthToNative { .. })
            || matches!(op, MetalOp::UavBarrier(_))
    });
    let defer = metal_tbdr_defer::mode();
    let defer_writes = defer != metal_tbdr_defer::Mode::Off && ops.iter().any(|op| matches!(op, MetalOp::WriteBuffer { .. }));
    if options.level <= 1 && !has_clear_or_barrier && !defer_writes
        && !(tracing::enabled!(tracing::Level::INFO) && ops.iter().any(|op| matches!(op, MetalOp::Draw(_))))
    {
        return (None, None);
    }
    // Nothing for the planners to move, merge or count.
    if op_plan_fast() && !ops.iter().any(|op| matches!(op, MetalOp::Draw(_) | MetalOp::ClearRtv { .. } | MetalOp::ClearDsv { .. })) {
        let (runs, blocked, dwr) = (TbdrRuns::default(), [0; TBDR_BLOCKS], [0; TBDR_DWR]);
        return (None, Some(TbdrStats { mode: tbdr_merge_indirect(), runs, blocked, dwr, excused: 0 }));
    }
    // Kept across submissions with VICTORY_METAL_PLAN_SCRATCH_FAST, fresh otherwise.
    let fast = plan_scratch::enabled();
    let mut bufs = plan_scratch::take(fast);
    let mut order = std::mem::take(&mut bufs.order);
    let clear_lap = plan_scratch::lap(FrameCounter::PlanCensusClearOrderNs);
    if options.level <= 1 && !has_clear_or_barrier {
        order.extend(0..ops.len());
    } else {
        let classify = |op: &MetalOp| match op {
            MetalOp::ClearRtv { target, .. } if options.level > 0 => ScheduleOp::Clear(target.plane(0), 1),
            MetalOp::ClearDsv { target, clear_depth, clear_stencil } if options.level > 0 =>
                ScheduleOp::Clear(target.plane(0), u8::from(clear_depth.is_some()) | (u8::from(clear_stencil.is_some()) << 1)),
            MetalOp::Discard { resource, texture, subresource } =>
                ScheduleOp::Discard(DiscardScope { resource: *resource, texture: texture.texture.handle(), sub: *subresource }),
            MetalOp::Draw(_) => ScheduleOp::Draw,
            _ => ScheduleOp::Boundary,
        };
        clear_order_into(ops.iter().copied().map(classify), options.level >= 2, |i, plane| {
            let MetalOp::Draw(d) = ops[i] else { unreachable!() };
            let mut targets = d.targets.iter().flatten().chain(d.depth.iter());
            if targets.clone().any(|t| t.plane(0) == plane) { ClearUse::Attach }
            else if targets.any(|t| t.plane(0).touches(&plane)) || !attachment_only(d) { ClearUse::MayRead }
            else { ClearUse::Unrelated }
        }, &mut order, &mut bufs.pending, &mut bufs.fold);
    }
    drop(clear_lap);

    if defer_writes {
        let _lap = plan_scratch::lap(FrameCounter::PlanCensusDeferNs);
        defer_value_writes(ops, &mut order, defer);
    }
    // Identical attachments may stay on tile across a guest UAV barrier
    // if neither shader can sample or store a depth image and neither draw
    // needs a translation encoder: buffer accesses are ordered inside the
    // pass. Or, with `VICTORY_METAL_TBDR_MERGE_INDIRECT`, if no draw of the
    // run writes anything but its attachments ([`barrier_merge`]); with `2`
    // depth images too, but none after a draw that writes the depth-stencil
    // attachment ([`barrier_merge_in_run`]), the pass's depth batch
    // splitting what still conflicts (`join_draw_depth`).
    if options.level >= 2 {
        let _lap = plan_scratch::lap(FrameCounter::PlanCensusHoistNs);
        let pass = |i: usize| matches!(ops[i], MetalOp::Draw(d) if attachment_only(d));
        hoist_windows(&mut order, pass, |a, b| pass(b) && matches!((ops[a], ops[b]),
            (MetalOp::Draw(a), MetalOp::Draw(b)) if same_targets(a, b, true)), |p, x| {
            let MetalOp::Draw(draw) = ops[p] else { unreachable!() };
            let mut attachments = draw.targets.iter().flatten().chain(draw.depth.iter());
            let blit = match ops[x] {
                MetalOp::ClearRtv { target, .. } | MetalOp::ClearDsv { target, .. } | MetalOp::ClearRects { target, .. } =>
                    PassBlit::Texture { touches: attachments.any(|a| a.plane(0).touches(&target.plane(0))) },
                MetalOp::CopyTexture { src, dst, .. } => PassBlit::Texture {
                    touches: attachments.any(|a| [src, dst].iter().any(|t| t.texture.handle() == a.texture.texture.handle() || t.resource_key == a.resource)),
                },
                // Guest value writes and copies may signal completion to the CPU.
                MetalOp::WriteBuffer { .. } | MetalOp::CopyBuffer { .. } => PassBlit::GuestBuffer,
                _ => PassBlit::Other,
            };
            blit_crosses_pass(blit)
        });
    }
    let mut tbdr = None;
    let mut synthetic = Default::default();
    if options.level > 0 {
        let read_only_runs = tbdr_merge_indirect();
        // Only `2` and `3` read `samples_attachment`, and only of read-only
        // draws (of all with `VICTORY_METAL_SAME_ATTACH_MERGE=1`): one `MergeDraw` per draw, kept, and one resolution per draw,
        // shared with the encoding. `0` and `1` allocate nothing: each
        // `MergeDraw` comes from its draw when asked. `3` excuses a writer
        // the planes it writes of its bound subresource.
        let depth_checked = read_only_runs.checks_depth();
        let legal = read_only_runs == ReadOnlyRuns::AttachmentLegal;
        let writers = metal_render_merge::writers_apply(read_only_runs, metal_render_merge::same_attach_writers());
        let v2 = writers && metal_render_merge::same_attach_v2();
        let v3 = v2 && metal_render_merge::same_attach_v3();
        let blocked_bytes = std::cell::Cell::new(metal_render_merge::BlockedBytes::default());
        let mut memo = HashMap::with_hasher(PlanHash::default());
        let mut excused = 0u64;
        let mut draws = std::mem::take(&mut bufs.draws);
        let exact_enabled = exact_slots.as_deref().is_some_and(|e| e.is_enabled());
        let exact_on = exact_slots.as_deref().is_some_and(|e| e.is_on());
        let exact_shadow = exact_slots.as_deref().is_some_and(|e| e.is_shadow());
        let mut exact_stats = exact_slots
            .as_deref()
            .filter(|e| e.is_enabled())
            .map_or_else(Default::default, |e| {
                super::super::metal_tbdr_exact_slots::SubmissionStats {
                    draws_checked: e.draws_checked,
                    draws_resolved: e.draws_resolved,
                    draws_kept_unknown: e.draws_kept_unknown,
                    ..Default::default()
                }
            });
        let mut exact_disproved = if exact_on { vec![false; ops.len()] } else { Vec::new() };
        let mut exact_shadow_draws: Vec<Option<MergeDraw>> = if exact_shadow { Vec::with_capacity(ops.len()) } else { Vec::new() };
        let mut exact_mismatched_ops: Vec<usize> = Vec::new();
        let draws_lap = plan_scratch::lap(FrameCounter::PlanCensusDrawsNs);
        if depth_checked {
            let exact_ref = exact_slots.as_deref().filter(|e| e.is_enabled());
            draws.extend(ops.iter().enumerate().map(|(op_idx, &op)| match op {
                MetalOp::Draw(d) => {
                    let mut draw = merge_draw(d);
                    let mut shadow_draw = None;
                    if draw.read_only || writers {
                        let written = if legal && (!v2 || metal_render_merge::allow_legal_excuse(d)) { written_attachment(d) } else { None };
                        let (sampled, was_excused) =
                            samples_attachment(resolution, depth_heaps, &mut memo, d, draw.depth_images, written);
                        draw.samples_attachment = sampled;
                        if v2 {
                            let heap_written = if legal && v3 { written_attachment(d) } else { None };
                            draw.samples_attachment = metal_render_merge::refine_depth_sample(d, depth_heaps, draw, heap_written);
                            draw.writes_depth = metal_render_merge::writes_bound_depth(d, d.pso.depth_write, d.pso.stencil_write);
                        }
                        if let Some(exact) = exact_ref {
                            let mut candidate = draw;
                            if let Some(entry) = exact.entry_at(op_idx) {
                                use super::super::metal_tbdr_exact_slots as ex;
                                let views = d.heap.as_ref().and_then(|h| depth_heaps.get(&h.handle()));
                                let depth_att = d.depth.as_ref().map(|t| native_depth::target_footprint(t, true));
                                let views_known = views.is_some() && d.depth.as_ref().is_none_or(|t| t.texture.tracks_depth_views());
                                let color_targets: Vec<ex::AttachmentFootprint> =
                                    d.targets.iter().flatten().map(|t| native_depth::target_footprint(t, false)).collect();
                                let verdict = ex::decide_exact_sample(
                                    exact.mode(),
                                    draw.samples_attachment,
                                    views_known,
                                    Some(&entry.resolved),
                                    d.depth_images.reads.as_deref(),
                                    d.depth_images.writes.as_deref(),
                                    d.heap_slots.as_deref(),
                                    |slot| {
                                        let Some(ref att) = depth_att else { return false };
                                        let depth_view_hit = views.and_then(|vs| vs.get(&slot)).is_some_and(|view| {
                                            let tex = view.texture();
                                            let (_, handle, plane, levels, slices) = view.part_sig();
                                            ex::depth_view_aliases_attachment(
                                                att,
                                                handle,
                                                tex.resource_key,
                                                tex.alias_address(),
                                                tex.byte_range(),
                                                tex.alloc_first_mip,
                                                plane,
                                                levels,
                                                slices,
                                            )
                                        });
                                        let fp_hit = entry
                                            .slot_footprints
                                            .iter()
                                            .find(|&&(s, _)| s == slot)
                                            .is_some_and(|(_, fp)| ex::slot_aliases_attachment(att, fp));
                                        depth_view_hit || fp_hit
                                    },
                                    |slot| {
                                        entry.samples_color_attachment
                                            && entry
                                                .slot_footprints
                                                .iter()
                                                .find(|&&(s, _)| s == slot)
                                                .is_some_and(|(_, fp)| {
                                                    color_targets.iter().any(|att| ex::slot_aliases_attachment(att, fp))
                                                })
                                    },
                                );
                                if verdict.mismatch {
                                    exact_stats.hazard_mismatches += 1;
                                    ex::note_unknown_why(ex::UnresolvedWhy::CrossCheckMismatch);
                                    exact_mismatched_ops.push(op_idx);
                                } else {
                                    if verdict.real_hazard {
                                        exact_stats.blocked_real_hazard += 1;
                                    }
                                    if verdict.disproved_depth_sample {
                                        exact_stats.draws_disproved_dwr += 1;
                                    }
                                    candidate.samples_attachment = verdict.samples_depth;
                                    candidate.samples_color = verdict.samples_color;
                                    candidate.writes_depth = metal_render_merge::writes_bound_depth(
                                        d,
                                        d.pso.depth_write,
                                        d.pso.stencil_write,
                                    );
                                    if exact_on {
                                        draw = candidate;
                                        if verdict.disproved_depth_sample {
                                            exact_disproved[op_idx] = true;
                                        }
                                    }
                                }
                            }
                            if exact_shadow {
                                shadow_draw = Some(candidate);
                            }
                        }
                        excused += u64::from(was_excused);
                    }
                    if exact_shadow {
                        exact_shadow_draws.push(Some(shadow_draw.unwrap_or(draw)));
                    }
                    Some(draw)
                }
                _ => {
                    if exact_shadow {
                        exact_shadow_draws.push(None);
                    }
                    None
                }
            }));
            if let Some(exact) = exact_slots.as_deref_mut() {
                for op_idx in exact_mismatched_ops {
                    exact.suppress(op_idx);
                }
            }
        }
        let exact_active = exact_slots.as_deref().filter(|e| e.is_enabled());
        drop(draws_lap);
        let draw_of = |i: usize| if depth_checked {
            draws[i]
        } else if let MetalOp::Draw(d) = ops[i] {
            Some(merge_draw(d))
        } else {
            None
        };
        let draw_at = |i: usize| draw_of(i).expect("a draw");
        // `prior`: O(1) running depth-write / attachment-sample summary of
        // the run ahead of `b` (`RunDepth::default()` when `b` is `a`).
        let rule = |a: usize, b: usize, prior: &RunDepth| match (ops[a], ops[b]) {
            (MetalOp::Draw(da), MetalOp::Draw(db)) if same_targets(da, db, true) => {
                Some(metal_render_merge::merge_in_run(draw_at(a), draw_at(b), *prior, read_only_runs, writers))
            }
            _ => None,
        };
        let read_only_head = |head: usize| matches!(rule(head, head, &RunDepth::default()),
            Some(Ok(BarrierMerge::ReadOnly | BarrierMerge::BufferWrites)));
        let blocked = std::cell::Cell::new([0u64; TBDR_BLOCKS]);
        let block = |reason: TbdrBlock| {
            let mut counts = blocked.get();
            counts[reason as usize] += 1;
            blocked.set(counts);
        };
        // `depth_write_read` blocks by the sampler of the attachment
        // ([`DwrSampler`]).
        let dwr = std::cell::Cell::new([0u64; TBDR_DWR]);
        let sampler = |op: usize| match ops[op] {
            MetalOp::Draw(d) => dwr_sampler(d),
            _ => DwrSampler::KnownSamplesZ,
        };
        // Counting only: the merge decision is `rule`'s alone.
        let depth = |i: usize, unknown: TbdrBlock, nonempty: TbdrBlock| match ops[i] {
            MetalOp::Draw(d) if !depth_images_known(d) => unknown,
            _ => nonempty,
        };
        let mut merged_runs = TbdrRuns::default();
        let mut planned = std::mem::take(&mut bufs.planned);
        // The base rule: a read-only run passes no barrier that may order its attachments.
        let named = |head: usize, barrier: usize| match (ops[head], ops[barrier]) {
            (MetalOp::Draw(draw), MetalOp::UavBarrier(scope)) if read_only_head(head) => Some((
                draw.targets.iter().flatten().chain(draw.depth.iter()).any(|target| scope.names_attachment(target.resource)),
                scope,
            )),
            (MetalOp::Draw(_), MetalOp::UavBarrier(scope)) => Some((false, scope)),
            _ => None,
        };
        let base_crosses = |head: usize, barrier: usize| named(head, barrier).is_some_and(|(named, _)| !named);
        // `VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS`: also a named barrier, for
        // the heads whose run of a scratch plan with it passes the
        // reference check (`approved[head]`: that run's length).
        let uav_mode = if depth_checked && !writers { uav_in_pass::mode() } else { uav_in_pass::Mode::Off };
        let mut approved = Vec::new();
        let mut uav_tally = None;
        if uav_mode != uav_in_pass::Mode::Off {
            let kept_whole = std::cell::Cell::new(0u64);
            let mut before = vec![usize::MAX; ops.len()];
            for pair in order.windows(2) {
                before[pair[1]] = pair[0];
            }
            let list_of = |op: usize| list_starts.partition_point(|&start| start <= op);
            let attachments = |draw: &'op MetalDrawCmd| draw.targets.iter().flatten().chain(draw.depth.iter());
            // Read again from the ops, apart from the planner's `draws`.
            let mut memo = HashMap::with_hasher(PlanHash::default());
            let run_op = |head: usize, op: usize| match (ops[head], ops[op]) {
                (MetalOp::Draw(h), MetalOp::Draw(d)) => {
                    let fresh = merge_draw(d);
                    let written = if legal { written_attachment(d) } else { None };
                    let (sampled, _) = samples_attachment(resolution, depth_heaps, &mut memo, d, fresh.depth_images, written);
                    uav_in_pass::RunOp::Draw { list: list_of(op), same_targets: same_targets(h, d, true),
                        read_only: !d.pso.writes_shader_memory && d.pso.read_only_stages && !d.writes_image(),
                        writes_depth: d.depth.is_some() && (d.pso.depth_write || d.pso.stencil_write),
                        samples_attachment: sampled }
                }
                (MetalOp::Draw(h), MetalOp::UavBarrier(scope)) => uav_in_pass::RunOp::Barrier { list: list_of(op),
                    named_only: scope.named_only(),
                    names_attachment: attachments(h).any(|target| scope.names_attachment(target.resource)) },
                _ => uav_in_pass::RunOp::Other,
            };
            approved = vec![0u32; ops.len()];
            let mut tally = uav_in_pass::plan(&order,
                |a, b, prior: &RunDepth| matches!(rule(a, b, prior), Some(Ok(_))),
                |prior, op| if let Some(draw) = draw_of(op) { prior.record(draw) },
                uav_in_pass::Rules {
                    is_barrier: |i: usize| matches!(ops[i], MetalOp::UavBarrier(_)),
                    crosses: |head: usize, barrier: usize| match named(head, barrier) {
                        Some((false, _)) => true,
                        Some((true, scope)) => {
                            kept_whole.set(kept_whole.get() + u64::from(!uav_in_pass::lifts(scope)));
                            uav_in_pass::lifts(scope)
                        }
                        None => false,
                    },
                    base_crosses,
                    list_of,
                    // The barrier hoisted before the run parts the head from
                    // the clears right before it: those that fold into its
                    // pass in the base plan take passes of their own. With
                    // `VICTORY_METAL_CLEAR_FOLD_BARRIERS` they include those
                    // behind disjoint markers, as the encoder schedules them.
                    unfolded_passes: |head: usize| {
                        if !matches!(ops[head], MetalOp::Draw(_)) {
                            return 0;
                        }
                        let mut window = vec![ops[head]];
                        let mut at = before[head];
                        while let Some(&op) = ops.get(at) && (clear_target(op).is_some() || matches!(op, MetalOp::UavBarrier(_))) {
                            window.push(op);
                            at = before[at];
                        }
                        window.reverse();
                        let mut parted = clear_batch::clears_next_to(&window);
                        if parted.is_empty() {
                            return 0;
                        }
                        let clears = plan_clear_run(&parted, 0, 0).members;
                        parted.push(ops[head]);
                        let standalone = plan_clear_run(&parted, 0, 0).members.len();
                        uav_in_pass::unfolded_clear_passes(&clears, standalone, clear_batch::mode() == clear_batch::Mode::On)
                    },
                    pass_bytes: |head: usize| match ops[head] { MetalOp::Draw(draw) => attachment_bytes(draw), _ => 0 },
                },
                run_op, &mut planned, &mut approved);
            tally.kept_whole = kept_whole.get();
            // Every approved head must head its run, of its length, in a
            // real plan crossing named barriers for the approved heads alone.
            uav_in_pass::settle(uav_mode, &mut tally, &mut approved, |approved| {
                let mut live = uav_in_pass::LiveRuns::new(approved);
                enclose_readonly_draws_refusing_into(&order, |i| matches!(ops[i], MetalOp::UavBarrier(_)),
                    |a, b, prior: &RunDepth| matches!(rule(a, b, prior), Some(Ok(_))),
                    |prior, op| if let Some(draw) = draw_of(op) { prior.record(draw) },
                    |head, barrier| named(head, barrier).is_some_and(|(named, scope)|
                        !named || (approved[head] != 0 && uav_in_pass::lifts(scope))),
                    |head, _, _, run| live.run(approved, head, run.len()), |_| {}, |_, _, _| {}, &mut planned);
                planned.clear();
                live.diverged()
            });
            uav_tally = Some(tally);
        }
        let lifted = |head: usize| approved.get(head).is_some_and(|&len| len != 0);
        let enclose_lap = plan_scratch::lap(FrameCounter::PlanCensusEncloseNs);
        let enclosed = enclose_readonly_draws_refusing_into(&order, |i| matches!(ops[i], MetalOp::UavBarrier(_)), |a, b, prior: &PlanRunDepth| {
            let merge = rule(a, b, &prior.depth);
            if a == b {
                // A run candidate: why it heads no read-only run.
                match merge {
                    Some(Ok(BarrierMerge::Direct)) => block(TbdrBlock::HeadNotIndirect),
                    // Under `2` every read-only head takes the depth-checked
                    // rule: only a head that writes meets its depth images.
                    Some(Err(MergeBlock::DepthImages)) if read_only_runs.checks_depth() =>
                        block(TbdrBlock::HeadWrites),
                    Some(Err(MergeBlock::DepthImages)) =>
                        block(depth(a, TbdrBlock::HeadDepthImagesUnknown, TbdrBlock::HeadDepthImagesNonempty)),
                    Some(Err(MergeBlock::UavBoundary)) => block(TbdrBlock::HeadUavBoundary),
                    Some(Err(MergeBlock::Writes | MergeBlock::Indirect)) =>
                        block(tbdr_head_block(read_only_runs, draw_of(a).is_some_and(|d| d.read_only))),
                    // Asked with no draw before it: never.
                    Some(Err(MergeBlock::DepthWriteRead)) | Some(Ok(BarrierMerge::ReadOnly | BarrierMerge::BufferWrites)) | None => {}
                }
            } else if !matches!(merge, Some(Ok(_))) && read_only_head(a) {
                match (merge, ops[b]) {
                    (_, MetalOp::UavBarrier(_)) => {}
                    (None, MetalOp::Draw(_)) => block(TbdrBlock::DiffTargets),
                    (None, _) => block(TbdrBlock::OtherOp),
                    // The head lists no depth image: the member's.
                    (Some(Err(MergeBlock::DepthImages)), _) =>
                        block(depth(b, TbdrBlock::DepthImagesUnknown, TbdrBlock::DepthImagesNonempty)),
                    (Some(Err(MergeBlock::UavBoundary)), _) => block(TbdrBlock::UavBoundary),
                    (Some(Err(MergeBlock::Writes | MergeBlock::Indirect)), _) => block(TbdrBlock::Writes),
                    (Some(Err(MergeBlock::DepthWriteRead)), _) => {
                        block(TbdrBlock::DepthWriteRead);
                        // The member samples after a write, or writes after
                        // a draw of the run sampled.
                        let kind = if draw_at(b).samples_attachment && prior.depth.wrote {
                            sampler(b)
                        } else {
                            prior.sampler.unwrap_or(DwrSampler::KnownSamplesZ)
                        };
                        let mut counts = dwr.get();
                        counts[kind as usize] += 1;
                        dwr.set(counts);
                    }
                    (Some(Ok(_)), _) => {}
                }
            }
            matches!(merge, Some(Ok(_)))
        }, |prior, op| {
            if let Some(draw) = draw_of(op) {
                prior.depth.record(draw);
                if draw.samples_attachment {
                    prior.note_sampler(sampler(op));
                }
            }
        }, |head, barrier| {
            let Some((named, scope)) = named(head, barrier) else { return false };
            if named && !(lifted(head) && uav_in_pass::lifts(scope)) {
                block(TbdrBlock::AttachmentBarrier);
                return false;
            }
            true
        }, |head, barriers, _, run| {
            if let MetalOp::Draw(draw) = ops[head] && read_only_head(head) {
                merged_runs.runs += 1;
                merged_runs.barriers += barriers as u64;
                let saved = barriers as u64 * 2 * attachment_bytes(draw);
                merged_runs.bytes += saved;
                merged_runs.direct_heads += u64::from(draw_at(head).direct);
                merged_runs.depth_images += u64::from(run.iter().any(|&j| draw_of(j).is_some_and(|d| d.depth_images)));
                if exact_on && run.iter().any(|&j| exact_disproved.get(j).copied().unwrap_or(false)) {
                    exact_stats.merges += barriers as u64;
                    exact_stats.bytes_saved += saved;
                }
            }
        }, |head| {
            if read_only_head(head) {
                block(TbdrBlock::NoFollower);
            }
        }, |head, member, prior| {
            // Only a refused barrier crossing reopens the pass.
            if let (true, MetalOp::Draw(draw)) = (v2, ops[head]) && read_only_head(head) {
                let mut bytes = blocked_bytes.get();
                bytes.note_crossing(rule(head, member, &prior.depth), attachment_bytes(draw));
                blocked_bytes.set(bytes);
            }
        }, &mut planned);
        drop(enclose_lap);
        blocked_bytes.get().add_to_totals();
        if exact_shadow && depth_checked && let Some(exact) = exact_active {
            // Run exact merge eligibility on a scratch copy alongside a ground-truth
            // full-scan attachment-alias oracle; live `planned` stays identical to `Off`.
            let s_draw = |i: usize| exact_shadow_draws[i];
            let s_rule = |a: usize, b: usize, prior: &RunDepth| match (ops[a], ops[b]) {
                (MetalOp::Draw(da), MetalOp::Draw(db)) if same_targets(da, db, true) => {
                    Some(metal_render_merge::merge_in_run(
                        s_draw(a).expect("a draw"),
                        s_draw(b).expect("a draw"),
                        *prior,
                        read_only_runs,
                        writers,
                    ))
                }
                _ => None,
            };
            let s_head = |head: usize| matches!(
                s_rule(head, head, &RunDepth::default()),
                Some(Ok(BarrierMerge::ReadOnly | BarrierMerge::BufferWrites))
            );
            let mut s_planned = Vec::new();
            let mut s_barriers = 0u64;
            let mut s_bytes = 0u64;
            let mut s_mismatches = 0u64;
            enclose_readonly_draws_refusing_into(
                &order,
                |i| matches!(ops[i], MetalOp::UavBarrier(_)),
                |a, b, prior: &RunDepth| matches!(s_rule(a, b, prior), Some(Ok(_))),
                |prior, op| {
                    if let Some(d) = s_draw(op) {
                        prior.record(d);
                    }
                },
                |head, barrier| match (ops[head], ops[barrier]) {
                    (MetalOp::Draw(draw), MetalOp::UavBarrier(scope)) if s_head(head) => {
                        !draw.targets.iter().flatten().chain(draw.depth.iter()).any(|t| scope.names_attachment(t.resource))
                    }
                    (MetalOp::Draw(_), MetalOp::UavBarrier(_)) => true,
                    _ => false,
                },
                |head, barriers, _, run| {
                    if let MetalOp::Draw(head_draw) = ops[head] && s_head(head) {
                        s_barriers += barriers as u64;
                        s_bytes += barriers as u64 * 2 * attachment_bytes(head_draw);
                        // Ground-truth full-scan oracle verification over the entire merged run.
                        use super::super::metal_tbdr_exact_slots as ex;
                        let depth_att = head_draw.depth.as_ref().map(|t| native_depth::target_footprint(t, true));
                        let color_atts: Vec<ex::AttachmentFootprint> = head_draw
                            .targets
                            .iter()
                            .flatten()
                            .map(|t| native_depth::target_footprint(t, false))
                            .collect();
                        // Order-aware full-scan verification over the merged run:
                        // a hazard occurs iff a later draw samples depth after a prior draw wrote depth,
                        // OR a later draw writes depth after a prior draw sampled depth (matching baseline
                        // RunDepth: a single head draw that legally writes stencil while sampling depth
                        // is NOT a cross-draw hazard).
                        let mut prior_writes_depth = false;
                        let mut prior_samples_depth = false;
                        let mut hazard_found = false;
                        for &op_idx in run {
                            match ops[op_idx] {
                                MetalOp::UavBarrier(scope) => {
                                    if head_draw.targets.iter().flatten().chain(head_draw.depth.iter()).any(|t| scope.names_attachment(t.resource)) {
                                        hazard_found = true;
                                    }
                                }
                                MetalOp::Draw(d) => {
                                    if !same_targets(head_draw, d, true) {
                                        hazard_found = true;
                                        continue;
                                    }
                                    let w_z = metal_render_merge::writes_bound_depth(d, d.pso.depth_write, d.pso.stencil_write);
                                    let views = d.heap.as_ref().and_then(|h| depth_heaps.get(&h.handle()));
                                    let entry = exact.entry_at(op_idx);
                                    // Full-scan every explicit + resolved slot against depth & color attachments.
                                    let mut all_slots: Vec<u32> = Vec::new();
                                    if let Some(e) = entry {
                                        all_slots.extend_from_slice(&e.resolved.reads);
                                        all_slots.extend_from_slice(&e.resolved.writes);
                                    }
                                    if let Some(r) = d.depth_images.reads.as_deref() {
                                        all_slots.extend_from_slice(r);
                                    }
                                    if let Some(w) = d.depth_images.writes.as_deref() {
                                        all_slots.extend_from_slice(w);
                                    }
                                    let base_sampled = draw_of(op_idx).is_none_or(|md| md.samples_attachment);
                                    let hits_depth = if let Some(ref att) = depth_att && base_sampled {
                                        all_slots.iter().any(|&slot| {
                                            let dv = views.and_then(|vs| vs.get(&slot)).is_some_and(|view| {
                                                let tex = view.texture();
                                                let (_, handle, plane, levels, slices) = view.part_sig();
                                                ex::depth_view_aliases_attachment(
                                                    att,
                                                    handle,
                                                    tex.resource_key,
                                                    tex.alias_address(),
                                                    tex.byte_range(),
                                                    tex.alloc_first_mip,
                                                    plane,
                                                    levels,
                                                    slices,
                                                )
                                            });
                                            let fp = entry.is_some_and(|e| {
                                                e.slot_footprints
                                                    .iter()
                                                    .find(|&&(s, _)| s == slot)
                                                    .is_some_and(|(_, fp)| ex::slot_aliases_attachment(att, fp))
                                            });
                                            dv || fp
                                        })
                                    } else {
                                        false
                                    };
                                    if (prior_writes_depth && hits_depth) || (prior_samples_depth && w_z) {
                                        hazard_found = true;
                                    }
                                    prior_writes_depth |= w_z;
                                    prior_samples_depth |= hits_depth;
                                    if let Some(e) = entry
                                        && e.slot_footprints.iter().any(|(_, fp)| {
                                            color_atts.iter().any(|att| ex::slot_aliases_attachment(att, fp))
                                        })
                                    {
                                        hazard_found = true;
                                    }
                                }
                                _ => {
                                    hazard_found = true;
                                }
                            }
                        }
                        if hazard_found {
                            s_mismatches += 1;
                        }
                    }
                },
                |_| {},
                |_, _, _| {},
                &mut s_planned,
            );
            exact_stats.merges += s_barriers.saturating_sub(merged_runs.barriers);
            exact_stats.bytes_saved += s_bytes.saturating_sub(merged_runs.bytes);
            exact_stats.hazard_mismatches += s_mismatches;
        }
        if exact_enabled {
            super::super::metal_tbdr_exact_slots::note_submission(exact_stats);
        }
        if v2 {
            let _lap = plan_scratch::lap(FrameCounter::PlanCensusWriterGapsNs);
            // Image-writer heads a barrier separates from a draw of the same
            // attachments: each pair reopens the pass (diagnostic only). The
            // encoder's depth batch of the pass, as `join_draw_depth` builds
            // it (without its census or the `MetalLeanMerge` counters), or
            // with `VICTORY_METAL_MERGE_PLAN_FAST` its decisions alone.
            let fast = crate::backend::metal_merge_plan_fast::mode();
            let mut pass_depth = fast.reference().then(DepthBatch::silent);
            let mut probe = fast.probe().then(crate::backend::metal_depth_access::DepthJoinProbe::default);
            let (mut compared, mut mismatch) = (0u64, 0u64);
            let join_depth = |op: usize, new_pass: bool| {
                let MetalOp::Draw(draw) = ops[op] else { return false };
                if new_pass {
                    if let Some(batch) = pass_depth.as_mut() { *batch = DepthBatch::silent(); }
                    if let Some(probe) = probe.as_mut() { *probe = Default::default(); }
                }
                let binding = draw.depth_binding();
                let id = resolve_depth(resolution, depth_heaps, binding);
                let access = resolution.access(id, binding.attachment, None);
                let fast = probe.as_mut().map(|probe| probe.try_extend(access));
                let Some(batch) = pass_depth.as_mut() else { return fast.unwrap_or(false) };
                let joined = batch.try_extend(access);
                if let Some(fast) = fast {
                    compared += 1;
                    mismatch += u64::from(fast != joined);
                }
                joined
            };
            metal_render_merge::WriterHeadGaps::scan(&order, |i| matches!(ops[i], MetalOp::UavBarrier(_)),
                |head| matches!(rule(head, head, &RunDepth::default()), Some(Ok(_))),
                |head| matches!(rule(head, head, &RunDepth::default()), Some(Err(MergeBlock::Writes))),
                |head, member| match (ops[head], ops[member]) {
                    (MetalOp::Draw(h), MetalOp::Draw(m)) if same_targets(h, m, true) =>
                        Some((draw_at(head), draw_at(member), attachment_bytes(h))),
                    _ => None,
                },
                |head, barrier| matches!((ops[head], ops[barrier]), (MetalOp::Draw(draw), MetalOp::UavBarrier(scope))
                    if draw.targets.iter().flatten().chain(draw.depth.iter()).any(|target| scope.names_attachment(target.resource))),
                join_depth,
            ).add_to_totals();
            crate::backend::metal_merge_plan_fast::note(compared, mismatch);
        }
        tbdr = Some(TbdrStats { mode: read_only_runs, runs: merged_runs, blocked: blocked.get(), dwr: dwr.get(), excused });
        if let Some(tally) = uav_tally {
            uav_in_pass::note(uav_mode, tally);
        }
        if enclosed {
            if clear_batch::barrier_folding() { synthetic = clear_batch::synthetic_fences(&planned); }
            std::mem::swap(&mut order, &mut planned);
        }
        bufs.planned = planned;
        bufs.draws = draws;
    }
    let _collect_lap = plan_scratch::lap(FrameCounter::PlanCensusCollectNs);
    let changed = order.len() != ops.len() || order.iter().enumerate().any(|(i, &j)| i != j);
    let planned = changed.then(|| order.iter().map(|&i| {
        if let MetalOp::UavBarrier(scope) = ops[i] && synthetic.contains(&i) {
            let mut scope = scope.clone();
            scope.block_clear_folding();
            PlannedOp::Owned(Box::new(MetalOp::UavBarrier(scope)))
        } else {
            PlannedOp::Borrowed(ops[i])
        }
    }).collect());
    bufs.order = order;
    plan_scratch::give(fast, bufs);
    (planned, tbdr)
}

pub(super) fn memory_blit_run(ops: &[&MetalOp], fenced: bool) -> usize {
    use victory_metal::pass::{BlitRange, BufferBlit, buffer_blit_run};

    // Byte copies are compute passes of their own.
    let range = |buffer: &Buffer, offset, len| BlitRange { buffer: buffer.handle(), offset, len };
    buffer_blit_run(ops.iter().map_while(|op| match op {
        MetalOp::UavBarrier(_) if fenced => Some(BufferBlit::Barrier),
        MetalOp::WriteBuffer { dst, offset, bytes, .. } => Some(BufferBlit::Write(range(dst, *offset, *bytes as u64))),
        MetalOp::CopyBuffer { src, src_offset, dst, dst_offset, len, byte_copy: false, .. } =>
            Some(BufferBlit::Copy { src: range(src, *src_offset, *len), dst: range(dst, *dst_offset, *len) }),
        _ => None,
    }))
}

pub(in crate::backend) fn fold_draw_clears(ops: &[&MetalOp]) -> FoldedClears {
    let key = |target: &MetalTargetRef| (target.key(), target.texture.texture.handle());
    let extent = MetalTargetRef::raster_extent;
    fold_clear_prefix(ops.iter().map(|op| match op {
        MetalOp::ClearRtv { target, color } => ClearFoldOp::Color(key(target), *color),
        MetalOp::ClearDsv { target, clear_depth, clear_stencil } => ClearFoldOp::Depth(key(target), *clear_depth, *clear_stencil),
        MetalOp::Draw(draw) => {
            // A draw's render area is taken from its first color/depth attachment.
            // Full clears of differently sized attachments must stay standalone.
            let size = draw.targets.iter().flatten().next().or(draw.depth.as_ref()).map(extent);
            ClearFoldOp::Draw {
                colors: draw.targets.iter().map(|t| t.as_ref().filter(|t| Some(extent(t)) == size).map(key)).collect(),
                depth: draw.depth.as_ref().filter(|t| Some(extent(t)) == size).map(key),
            }
        }
        _ => ClearFoldOp::Other,
    }))
}

pub(super) fn clear_target(op: &MetalOp) -> Option<&MetalTargetRef> {
    match op {
        MetalOp::ClearRtv { target, .. } | MetalOp::ClearDsv { target, .. } => Some(target),
        _ => None,
    }
}

/// The standalone clears of the run of clears from op `at` on, as
/// `VICTORY_METAL_FOLD_CLEAR_PASS` plans their passes; none folds into a
/// draw before op `no_fold_before`.
pub(super) fn plan_clear_run(ops: &[&MetalOp], at: usize, no_fold_before: usize) -> clear_batch::Run {
    let run: Vec<ClearMember> = ops[at..].iter().map_while(|op| {
        let target = clear_target(op)?;
        let depth = matches!(op, MetalOp::ClearDsv { .. });
        let extent = target.raster_extent();
        let color_bytes = if depth { 0 } else { gpu_profile::plane_bytes(target.texture.pixel.0, gpu_profile::COLOR) * u32::from(extent.2) };
        // The Metal texture holds the level and slice: a guest MSAA array
        // is one `Type2DMultisample` slice (`texture_shape`).
        let texture = &target.texture;
        let representable = texture.alloc_first_mip == 0
            && u32::from(target.level) < texture.mips
            && u32::from(target.slice) < texture.slices;
        Some(ClearMember { depth, plane: target.plane(0), key: texture.resource_key, extent, color_bytes, representable })
    }).collect();
    let next = match ops.get(at + run.len()).copied() {
        None => ClearNext::End,
        Some(MetalOp::Draw(_)) => ClearNext::Draw,
        Some(MetalOp::Compute(_)) => ClearNext::Compute,
        Some(MetalOp::CopyBuffer { .. } | MetalOp::CopyTexture { .. } | MetalOp::WriteBuffer { .. } | MetalOp::Resolve { .. }) => ClearNext::Copy,
        Some(MetalOp::UavBarrier(_)) => ClearNext::Barrier,
        Some(MetalOp::Discard { .. }) => ClearNext::Discard,
        Some(MetalOp::ClearRects { .. }) => ClearNext::ClearRects,
        Some(_) => ClearNext::Other,
    };
    // Only a draw right after the run takes a fold.
    let draw_follows = next == ClearNext::Draw;
    clear_batch::Run::plan(&run, |k| draw_follows && at + k >= no_fold_before && fold_draw_clears(&ops[at + k..]).count > 0, next)
}
