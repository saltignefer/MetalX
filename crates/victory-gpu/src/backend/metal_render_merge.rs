//! `VICTORY_METAL_SAME_ATTACH_MERGE=1` or `2` (off by default; needs
//! `VICTORY_METAL_TBDR_MERGE_INDIRECT=2` or `3`): runs of identical
//! attachments merged across guest barriers also take draws that write
//! buffers, not only read-only draws ([`writer_merge`]).
//!
//! Why: with `=3` the plan merged no run at all (`[vm-tbdr]
//! tbdr_merged_uav=0`, run `fhd-q-w81bcl-w8clean1`): 52,905 heads were
//! refused as writers (`tbdr_head_reason=writes`), so every guest UAV
//! barrier between draws of one target set reopened the pass
//! (`RenderNext.UavBarrier`, then `SameAttachments`).
//!
//! What keeps such a run correct, in one Metal render pass:
//! - Buffer stores: the encoder puts a render memory barrier (buffers and
//!   textures, vertex/fragment/object/mesh stages) before every draw that
//!   follows a storing draw and before every storing draw but the first
//!   (`Render::Barrier`), which is what the dropped guest UAV barrier asks.
//!   The direct rule ([`BarrierMerge::Direct`]) already relies on it. With
//!   writer runs on, a draw with a root UAV counts as storing there too
//!   ([`fenced_store`]): the translator's `SLOT_FAULTS` store of a read of
//!   title memory leaves `writes_shader_memory` false.
//! - Images: a member writes none ([`MergeDraw::image_free`]), so no depth
//!   image (shadow copy) changes inside the run and the one depth sync
//!   before the pass serves every draw, as for read-only runs.
//! - Indirect arguments: they are translated or fetched ahead of the pass,
//!   so a draw that reads them never follows a draw of the run that stores
//!   (`MergeBlock::Indirect`).
//! - The depth-stencil attachment: no draw that writes it shares the run
//!   with one that may sample it, in either order, as under `2`
//!   (`MergeBlock::DepthWriteRead`); a barrier naming an attachment still
//!   ends the run (the plan's `crosses`, as for read-only heads).
//! - Attachmentless UAV rasters keep a pass per barrier.
//!
//! `=2` also uses the independently recorded exact view-heap slots to
//! disprove a conservative attachment sample. A depth test is an attachment
//! access, not a shader sample: consecutive attachment-only depth writes
//! and tests can stay on tile. Unknown slots that cannot be bounded and
//! explicit attachment samples still participate in the symmetric run check.
//!
//! `=3` is `=2`, and with `VICTORY_METAL_TBDR_MERGE_INDIRECT=3`
//! (`AttachmentLegal`) the exact heap-slot bound also takes the legal excuse
//! the unbounded case already has: a view covering only planes the draw's
//! pipeline writes through a writable depth-stencil view of the subresource
//! it binds ([`WrittenAttachment`]) is no sample. Such a plane is in
//! `DEPTH_WRITE`, which admits no shader read. A writable view alone does
//! not excuse a plane: with the pipeline's depth write off the guest may keep
//! it in `DEPTH_READ | PIXEL_SHADER_RESOURCE` and sample it in the same draw
//! (D3D12_RESOURCE_STATES). Explicit image slots stay samples.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_submit_plan::{BarrierMerge, MergeBlock, MergeDraw, ReadOnlyRuns, RunDepth, WrittenAttachment, barrier_merge_in_run};

/// Whether `VICTORY_METAL_SAME_ATTACH_MERGE` asks for writer runs.
pub(super) fn parse_switch(value: Option<&str>) -> bool {
    matches!(value, Some("1" | "2" | "3"))
}

fn parse_v2(value: Option<&str>) -> bool {
    matches!(value, Some("2" | "3"))
}

fn parse_v3(value: Option<&str>) -> bool {
    value == Some("3")
}

fn mode() -> Option<&'static str> {
    static MODE: OnceLock<Option<String>> = OnceLock::new();
    MODE.get_or_init(|| std::env::var("VICTORY_METAL_SAME_ATTACH_MERGE").ok()).as_deref()
}

/// `VICTORY_METAL_SAME_ATTACH_MERGE=1` or `2`, read once.
pub(super) fn same_attach_writers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_switch(mode());
        tracing::info!(on, v2 = same_attach_v2(), "Metal passes of identical attachments merge buffer writers across guest barriers (VICTORY_METAL_SAME_ATTACH_MERGE)");
        on
    })
}

pub(super) fn same_attach_v2() -> bool {
    parse_v2(mode())
}

/// `VICTORY_METAL_SAME_ATTACH_MERGE=3`: the legal excuse on exact heap slots.
pub(super) fn same_attach_v3() -> bool {
    parse_v3(mode())
}

/// An exact list of all reachable heap slots can bound an unknown image
/// slot list. Keep any independently known image slots in the proof too.
/// Without the bound, the original conservative answer stands.
/// `heap_names` judges the bound's slots, `names` the explicit image slots
/// (`=3` excuses legally unreadable views in the bound only).
fn refine_sampled(sampled: bool, no_images: bool, exact_slots: Option<&[u32]>,
    reads: Option<&[u32]>, writes: Option<&[u32]>, mut heap_names: impl FnMut(u32) -> bool,
    mut names: impl FnMut(u32) -> bool) -> bool {
    !no_images && exact_slots.map_or(sampled, |slots| {
        slots.iter().copied().any(&mut heap_names)
            || reads.into_iter().flatten().chain(writes.into_iter().flatten()).copied().any(&mut names)
    })
}

/// Whether a depth view of `texture` (`plane`, `levels` and `slices` as
/// `(first, count)`) covers only planes `written` makes unreadable to the draw.
fn view_excused(written: Option<WrittenAttachment>, texture: u64, plane: usize, levels: (u32, u32), slices: (u32, u32)) -> bool {
    let Some(written) = written else { return false };
    let (Ok(level), Ok(slice)) = (u16::try_from(levels.0), u16::try_from(slices.0)) else { return false };
    levels.1 == 1 && slices.1 == 1 && written.excuses(texture, level, slice, plane)
}

/// Exact heap slots `=3` excused, and rejected same-attachment merge pairs
/// with their modelled load plus store bytes (`=2`, `=3`), all and those
/// refused as `depth_write_read`.
static V3_HEAP_EXCUSED: AtomicU64 = AtomicU64::new(0);
static BLOCKED_PAIRS: AtomicU64 = AtomicU64::new(0);
static BLOCKED_BYTES: AtomicU64 = AtomicU64::new(0);
static BLOCKED_DWR_BYTES: AtomicU64 = AtomicU64::new(0);

/// One submission's rejected merge pairs (`same_att_v2_blocked_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BlockedBytes {
    pub(super) pairs: u64,
    pub(super) bytes: u64,
    pub(super) dwr_bytes: u64,
}

impl BlockedBytes {
    /// A rejected barrier crossing between draws of the run of a read-only
    /// head with attachments of `attachment_bytes` per load plus store:
    /// `merge`, the run rule on the draw after the barriers, refused it
    /// (`Err`), or accepted it (`Ok`) and a barrier naming the attachment
    /// stopped the run. Draws of other attachments (`None`) reopen no pass
    /// of these.
    pub(super) fn note_crossing(&mut self, merge: Option<Result<BarrierMerge, MergeBlock>>, attachment_bytes: u64) {
        let Some(merge) = merge else { return };
        let bytes = 2 * attachment_bytes;
        self.pairs += 1;
        self.bytes += bytes;
        if merge == Err(MergeBlock::DepthWriteRead) {
            self.dwr_bytes += bytes;
        }
    }

    pub(super) fn add_to_totals(self) {
        if self.pairs != 0 {
            BLOCKED_PAIRS.fetch_add(self.pairs, Ordering::Relaxed);
            BLOCKED_BYTES.fetch_add(self.bytes, Ordering::Relaxed);
            BLOCKED_DWR_BYTES.fetch_add(self.dwr_bytes, Ordering::Relaxed);
        }
    }
}

/// Totals of [`WriterHeadGaps`] (`same_att_v2_writer_head_*`).
static WRITER_HEAD_GAPS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// One submission's image-writer gaps: a draw refused as a run head because
/// it stores to an image (`tbdr_head_reason=writes` under `2`/`3`), then
/// only guest barriers, then a draw of identical attachments. Each such pair
/// reopens the pass; `bytes` is its load plus store traffic, by the blocker
/// that would remain if image stores were let into writer runs
/// ([`WriterGap`]). Diagnostic only: the ceiling of that lever (W12-126).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WriterHeadGaps {
    pub(super) pairs: u64,
    pub(super) bytes: u64,
    pub(super) named_bytes: u64,
    pub(super) boundary_bytes: u64,
    pub(super) indirect_bytes: u64,
    pub(super) dwr_bytes: u64,
}

/// What still refuses an image-writer gap with the image gate lifted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WriterGap {
    /// A barrier of the gap names an attachment (the plan's `crosses`).
    Named,
    /// The member is an attachmentless UAV raster.
    Boundary,
    /// The member reads indirect arguments after a storing head.
    Indirect,
    /// The member samples a depth attachment the head writes, or the reverse.
    DepthWriteRead,
}

/// [`WriterGap`] of `member` after the draws `prior` sums (the run of an
/// image-writer head, `head` its last draw) across a barrier-only gap
/// (`named`: a barrier names an attachment), or `None` when only the image
/// gate refuses the pair. The planner's order: its run rule
/// (`same_readonly`: a UAV raster, then [`run_block`]) before the barriers'
/// scope (`crosses`).
pub(super) fn writer_gap(head: MergeDraw, member: MergeDraw, named: bool, prior: RunDepth) -> Option<WriterGap> {
    if head.uav_boundary || member.uav_boundary {
        return Some(WriterGap::Boundary);
    }
    match run_block(member, prior) {
        Some(MergeBlock::Indirect) => return Some(WriterGap::Indirect),
        Some(_) => return Some(WriterGap::DepthWriteRead),
        None => {}
    }
    named.then_some(WriterGap::Named)
}

/// The run [`WriterHeadGaps::scan`] follows with the image gate lifted.
struct GapRun {
    /// Its last accepted draw.
    last: usize,
    /// The planner's summary of its draws; `fresh` until the head is in it.
    depth: RunDepth,
    fresh: bool,
    /// Barriers since `last`, and whether one names an attachment.
    barriers: usize,
    named: bool,
}

impl WriterHeadGaps {
    /// Scans `order` once, following each run the planner would follow with
    /// the image gate lifted: from a draw it heads (`heads`, such as a direct
    /// depth writer) or an image-writer (`head_writes`) draw. Every
    /// `head_writes` draw of a run followed by at least one barrier and then a
    /// draw `pair` accepts (identical attachments: the two `MergeDraw`s and
    /// the bytes of one pass's attachment planes) is one pair. The run
    /// carries the planner's [`RunDepth`] through its draws, so a draw that
    /// samples the attachment after any earlier depth writer of the run is
    /// refused, also a write by a non-writer head before the first image
    /// writer. `names(draw, barrier)`: the barrier names an attachment of
    /// `draw`. `join_depth(draw, new_pass)`: with `new_pass` starts the
    /// encoder's depth batch at `draw`, otherwise whether `draw` joins it
    /// (`DepthBatch::try_extend`); a pair the planner takes but the batch
    /// refuses (a native read of a depth shadow the run wrote) reopens the
    /// pass, charged as depth blocked.
    pub(super) fn scan(order: &[usize], is_barrier: impl Fn(usize) -> bool, heads: impl Fn(usize) -> bool,
        head_writes: impl Fn(usize) -> bool,
        pair: impl Fn(usize, usize) -> Option<(MergeDraw, MergeDraw, u64)>, names: impl Fn(usize, usize) -> bool,
        mut join_depth: impl FnMut(usize, bool) -> bool) -> Self {
        let mut gaps = Self::default();
        let mut run: Option<GapRun> = None;
        for &op in order {
            if is_barrier(op) {
                if let Some(run) = run.as_mut() {
                    run.barriers += 1;
                    run.named |= names(run.last, op);
                }
                continue;
            }
            if let Some(mut current) = run.take()
                && let Some((h, m, attachment_bytes)) = pair(current.last, op)
            {
                if current.fresh {
                    current.depth.record(h);
                    current.fresh = false;
                    join_depth(current.last, true);
                }
                let refused = writer_gap(h, m, current.named, current.depth);
                let split = refused.is_none() && !join_depth(op, false);
                if current.barriers != 0 && head_writes(current.last) {
                    gaps.note(refused.or(split.then_some(WriterGap::DepthWriteRead)), attachment_bytes);
                }
                if refused.is_none() {
                    // The planner keeps the run; a split pass starts its own batch.
                    if split {
                        join_depth(op, true);
                    }
                    current.depth.record(m);
                    run = Some(GapRun { last: op, barriers: 0, named: false, ..current });
                    continue;
                }
            }
            if heads(op) || head_writes(op) {
                run = Some(GapRun { last: op, depth: RunDepth::default(), fresh: true, barriers: 0, named: false });
            }
        }
        gaps
    }

    fn note(&mut self, gap: Option<WriterGap>, attachment_bytes: u64) {
        let bytes = 2 * attachment_bytes;
        self.pairs += 1;
        self.bytes += bytes;
        match gap {
            Some(WriterGap::Named) => self.named_bytes += bytes,
            Some(WriterGap::Boundary) => self.boundary_bytes += bytes,
            Some(WriterGap::Indirect) => self.indirect_bytes += bytes,
            Some(WriterGap::DepthWriteRead) => self.dwr_bytes += bytes,
            None => {}
        }
    }

    fn fields(self) -> [u64; 6] {
        [self.pairs, self.bytes, self.named_bytes, self.boundary_bytes, self.indirect_bytes, self.dwr_bytes]
    }

    pub(super) fn add_to_totals(self) {
        if self.pairs != 0 {
            for (total, value) in WRITER_HEAD_GAPS.iter().zip(self.fields()) {
                total.fetch_add(value, Ordering::Relaxed);
            }
        }
    }

    fn totals() -> Self {
        let [pairs, bytes, named_bytes, boundary_bytes, indirect_bytes, dwr_bytes] =
            WRITER_HEAD_GAPS.each_ref().map(|total| total.load(Ordering::Relaxed));
        Self { pairs, bytes, named_bytes, boundary_bytes, indirect_bytes, dwr_bytes }
    }

    /// `free_mb`: the pairs only the image gate refuses.
    fn telemetry(self) -> String {
        let free = self.bytes.saturating_sub(self.named_bytes).saturating_sub(self.boundary_bytes)
            .saturating_sub(self.indirect_bytes).saturating_sub(self.dwr_bytes);
        format!(" same_att_v2_writer_head_pairs={} same_att_v2_writer_head_mb={} same_att_v2_writer_head_named_mb={} \
            same_att_v2_writer_head_boundary_mb={} same_att_v2_writer_head_indirect_mb={} same_att_v2_writer_head_dwr_mb={} \
            same_att_v2_writer_head_free_mb={}",
            self.pairs, self.bytes >> 20, self.named_bytes >> 20, self.boundary_bytes >> 20, self.indirect_bytes >> 20,
            self.dwr_bytes >> 20, free >> 20)
    }
}

/// Only unbound descriptor indexing can use the guest-state exemption of
/// AttachmentLegal. An explicit or exactly bounded slot naming the depth
/// texture must remain a potential sample, even if the PSO writes depth.
#[cfg(windows)]
pub(super) fn allow_legal_excuse(draw: &super::metal_render::MetalDrawCmd) -> bool {
    draw.depth_images.reads.is_none() && draw.heap_slots.is_none()
}

/// Refine the planner's classification using the same heap snapshot as
/// depth synchronization. No heap bound can mean inherited Metal state;
/// a missing or untracked view map cannot prove absence of an image.
/// `written` (`=3` only) excuses heap-bound views of planes the draw writes
/// through its writable depth-stencil view ([`view_excused`]).
#[cfg(windows)]
pub(super) fn refine_depth_sample(draw: &super::metal_render::MetalDrawCmd,
    depth_heaps: &std::collections::HashMap<u64, std::sync::Arc<super::metal_texture::DepthHeapViews>>,
    info: MergeDraw, written: Option<WrittenAttachment>) -> bool {
    use super::metal_submit_plan::AttachmentDepth;

    let Some(target) = &draw.depth else { return false };
    let views = draw.heap.as_ref().and_then(|heap| depth_heaps.get(&heap.handle()));
    let exact = draw.heap_slots.as_deref().filter(|_| target.texture.tracks_depth_views() && views.is_some());
    let attachment = AttachmentDepth { texture: target.texture.texture.handle(), resource: target.resource };
    let names = |slot: u32, written: Option<WrittenAttachment>| views.and_then(|views| views.get(&slot)).is_some_and(|view| {
        let texture = view.texture();
        let (_, handle, plane, levels, slices) = view.part_sig();
        attachment.named_by(texture.texture.handle(), texture.resource_key) && !view_excused(written, handle, plane, levels, slices)
    });
    let refine = |written| refine_sampled(info.samples_attachment, !info.depth_images, exact,
        draw.depth_images.reads.as_deref(), draw.depth_images.writes.as_deref(), |slot| names(slot, written), |slot| names(slot, None));
    let sampled = refine(written);
    if written.is_some() && !sampled && refine(None) {
        V3_HEAP_EXCUSED.fetch_add(1, Ordering::Relaxed);
    }
    sampled
}

fn writes_present_plane(writes_depth: bool, writes_stencil: bool, has_depth: bool, has_stencil: bool) -> bool {
    (writes_depth && has_depth) || (writes_stencil && has_stencil)
}

/// Count effective PSO writes to planes that physically exist in the render
/// attachment. The guest DSV flags alone cannot override the encoded PSO.
#[cfg(windows)]
pub(super) fn writes_bound_depth(draw: &super::metal_render::MetalDrawCmd, depth: bool, stencil: bool) -> bool {
    draw.depth.as_ref().is_some_and(|target| {
        let pixel = target.texture.pixel;
        writes_present_plane(depth, stencil, pixel != victory_metal::sys::WMTPixelFormat::WMTPixelFormatStencil8,
            super::metal_render::has_stencil_fmt(pixel))
    })
}

/// Append the cumulative planned counts to the existing `[vm-tbdr]` line
/// only for V2. The original fields and remaining block reasons stay intact.
pub(super) fn v2_telemetry(runs: ReadOnlyRuns, merged: u64, barriers: u64, bytes: u64, depth_write_read: u64) -> String {
    if !runs.checks_depth() || !same_attach_v2() { return String::new(); }
    format!(" same_att_v2_merged={} same_att_v2_merged_barriers={} same_att_v2_saved_load_store_mb={} same_att_v2_blocked_depth_write_read={}{}{}",
        merged, barriers, bytes >> 20, depth_write_read, blocked_telemetry(same_attach_v3(), BlockedBytes {
            pairs: BLOCKED_PAIRS.load(Ordering::Relaxed),
            bytes: BLOCKED_BYTES.load(Ordering::Relaxed),
            dwr_bytes: BLOCKED_DWR_BYTES.load(Ordering::Relaxed),
        }, V3_HEAP_EXCUSED.load(Ordering::Relaxed)), WriterHeadGaps::totals().telemetry())
}

/// The remaining TBDR traffic of rejected merge pairs; `=3` adds its excuses.
fn blocked_telemetry(v3: bool, blocked: BlockedBytes, heap_excused: u64) -> String {
    let mut line = format!(" same_att_v2_blocked_pairs={} same_att_v2_blocked_load_store_mb={} same_att_v2_blocked_dwr_load_store_mb={}",
        blocked.pairs, blocked.bytes >> 20, blocked.dwr_bytes >> 20);
    if v3 {
        line += &format!(" same_att_v3_heap_excused={heap_excused}");
    }
    line
}

/// Whether writer runs apply under `runs`: only with the depth-checked
/// rules (`2`, `3`), whose attachment check they reuse.
pub(super) fn writers_apply(runs: ReadOnlyRuns, writers: bool) -> bool {
    writers && runs.checks_depth()
}

/// Whether the encoder orders a draw's memory writes with the in-pass
/// render barrier (`Render::Barrier` after it and before it, unless first):
/// its shaders store (`writes_shader_memory`), or, with writer runs on
/// (`writers`), its stages are not read-only (a root UAV such as the
/// translator's `SLOT_FAULTS`, which no `stores` flag shows) and the run may
/// have dropped the guest barrier between it and its neighbours.
pub(super) fn fenced_store(writes_shader_memory: bool, read_only_stages: bool, writers: bool) -> bool {
    writes_shader_memory || (writers && !read_only_stages)
}

/// What no draw of a run allows `member` after the draws `prior` sums,
/// whichever rule takes it: an indirect draw after a store (its arguments
/// are read ahead of the pass), or a writer of the depth-stencil attachment
/// with a draw that may sample it, in either order.
fn run_block(member: MergeDraw, prior: RunDepth) -> Option<MergeBlock> {
    if !member.direct && prior.stored {
        return Some(MergeBlock::Indirect);
    }
    if member.samples_color || (member.samples_attachment && prior.wrote) || (member.writes_depth && prior.sampled_attachment) {
        return Some(MergeBlock::DepthWriteRead);
    }
    None
}

/// The writer rule alone: whether `member` may follow the draws of the run
/// `head` starts (`prior` summarizing them, the head included) across guest
/// barriers. Both bind identical attachments.
pub(super) fn writer_merge(head: MergeDraw, member: MergeDraw, prior: RunDepth) -> Result<BarrierMerge, MergeBlock> {
    if head.uav_boundary || member.uav_boundary {
        return Err(MergeBlock::UavBoundary);
    }
    if head.samples_color || member.samples_color {
        return Err(MergeBlock::DepthWriteRead);
    }
    if !head.image_free || !member.image_free {
        return Err(MergeBlock::Writes);
    }
    if let Some(block) = run_block(member, prior) {
        return Err(block);
    }
    Ok(if head.read_only && member.read_only && !prior.stored { BarrierMerge::ReadOnly } else { BarrierMerge::BufferWrites })
}

/// [`barrier_merge_in_run`], and with `writers` (under `2` or `3`) the
/// writer rule first. A draw it refuses for an image store or a UAV raster
/// keeps the old rule's answer (the direct rule of draws that name no depth
/// image) unless [`run_block`] refuses it; a draw it refuses for the run
/// ([`MergeBlock::Indirect`], [`MergeBlock::DepthWriteRead`]) stays refused:
/// the old rule judges head and member alone, not the writer draws between.
pub(super) fn merge_in_run(head: MergeDraw, member: MergeDraw, prior: RunDepth, runs: ReadOnlyRuns, writers: bool)
    -> Result<BarrierMerge, MergeBlock> {
    if !writers_apply(runs, writers) {
        return barrier_merge_in_run(head, member, prior, runs);
    }
    match writer_merge(head, member, prior) {
        Ok(merge) => Ok(merge),
        Err(block @ (MergeBlock::Indirect | MergeBlock::DepthWriteRead)) => Err(block),
        Err(block) => match barrier_merge_in_run(head, member, prior, runs) {
            Ok(merge) => run_block(member, prior).map_or(Ok(merge), Err),
            // The writer rule's reason: the more specific one.
            Err(_) => Err(block),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::metal_submit_plan::{enclose_readonly_draws, enclose_readonly_draws_refusing};
    use ReadOnlyRuns::{AttachmentLegal, DepthChecked, Off, Strict};

    fn ro() -> MergeDraw {
        MergeDraw { read_only: true, image_free: true, ..MergeDraw::default() }
    }

    /// An indirect draw that stores to buffers (a visibility or counter
    /// write) and names unknown depth images: refused as a head by `3`.
    fn buffer_writer() -> MergeDraw {
        MergeDraw { image_free: true, stores: true, depth_images: true, ..MergeDraw::default() }
    }

    /// A draw with root UAVs but no store in its code: not read-only, no
    /// store either.
    fn root_uav_reader() -> MergeDraw {
        MergeDraw { image_free: true, depth_images: true, ..MergeDraw::default() }
    }

    fn after(draws: &[MergeDraw]) -> RunDepth {
        let mut prior = RunDepth::default();
        for &draw in draws {
            prior.record(draw);
        }
        prior
    }

    #[test]
    fn the_switch_selects_one_or_two() {
        for (value, on) in [(None, false), (Some(""), false), (Some("0"), false), (Some("2"), true), (Some("on"), false),
            (Some("1"), true), (Some(" 1\n"), false), (Some("1 "), false), (Some("2 "), false), (Some("3"), true),
            (Some("3 "), false), (Some("4"), false)] {
            assert_eq!(parse_switch(value), on, "{value:?}");
            assert_eq!(parse_v2(value), matches!(value, Some("2" | "3")), "{value:?}");
            assert_eq!(parse_v3(value), value == Some("3"), "{value:?}");
        }
        for runs in [Off, Strict] {
            assert!(!writers_apply(runs, true), "{runs:?}");
        }
        for runs in [DepthChecked, AttachmentLegal] {
            assert!(writers_apply(runs, true));
            assert!(!writers_apply(runs, false));
        }
    }

    #[test]
    fn v2_exact_slots_disprove_whole_heap_samples() {
        // The unresolved image list was expanded to a heap containing depth
        // in slot 7. Exact all-resource slots prove that this draw names only
        // other resources. Its ordinary depth test never names an SRV slot.
        let names_z = |slot| slot == 7;
        assert!(!refine_sampled(true, false, Some(&[2, 3]), None, Some(&[]), names_z, names_z));
        assert!(!refine_sampled(true, false, Some(&[]), None, Some(&[]), names_z, names_z));
        assert!(!refine_sampled(true, true, None, Some(&[]), Some(&[]), names_z, names_z));
        assert!(refine_sampled(true, false, None, None, Some(&[]), names_z, names_z));
        assert!(refine_sampled(true, false, Some(&[2, 7]), None, Some(&[]), names_z, names_z));
        assert!(refine_sampled(false, false, Some(&[7]), None, Some(&[]), names_z, names_z));
        // A known image slot is part of the proof even if it is missing
        // from the independent exact-slot list.
        assert!(refine_sampled(true, false, Some(&[2]), Some(&[7]), Some(&[]), names_z, names_z));
        assert!(refine_sampled(true, false, Some(&[2]), None, Some(&[7]), names_z, names_z));
    }

    #[test]
    fn v3_excuses_only_written_planes_of_the_bound_subresource() {
        use super::super::metal_submit_plan::DsvReadOnly;
        const Z: u64 = 0x50;
        // A pipeline that writes depth and stencil through a writable view of
        // mip 1, slice 2.
        let both = WrittenAttachment::through_view(Z, 1, 2, DsvReadOnly::default(), true, true);
        assert!(view_excused(both, Z, 0, (1, 1), (2, 1)));
        assert!(view_excused(both, Z, 1, (1, 1), (2, 1)));
        // Other mips, slices, ranges, textures and unknown planes stay samples.
        assert!(!view_excused(both, Z, 0, (0, 1), (2, 1)));
        assert!(!view_excused(both, Z, 0, (1, 1), (3, 1)));
        assert!(!view_excused(both, Z, 0, (1, 2), (2, 1)));
        assert!(!view_excused(both, Z, 0, (1, 1), (2, 2)));
        assert!(!view_excused(both, Z + 1, 0, (1, 1), (2, 1)));
        assert!(!view_excused(both, Z, 2, (1, 1), (2, 1)));
        assert!(!view_excused(None, Z, 0, (1, 1), (2, 1)));
        assert!(!view_excused(both, Z, 0, (u32::from(u16::MAX) + 2, 1), (2, 1)));
        // A read-only DSV plane is never excused, split by plane.
        let ro_depth = WrittenAttachment::through_view(Z, 1, 2, DsvReadOnly { depth: true, stencil: false }, true, true);
        assert!(!view_excused(ro_depth, Z, 0, (1, 1), (2, 1)));
        assert!(view_excused(ro_depth, Z, 1, (1, 1), (2, 1)));
        let ro_stencil = WrittenAttachment::through_view(Z, 1, 2, DsvReadOnly { depth: false, stencil: true }, true, true);
        assert!(view_excused(ro_stencil, Z, 0, (1, 1), (2, 1)));
        assert!(!view_excused(ro_stencil, Z, 1, (1, 1), (2, 1)));
        assert_eq!(WrittenAttachment::through_view(Z, 1, 2, DsvReadOnly { depth: true, stencil: true }, true, true), None);
        // A writable view whose pipeline writes no depth: `DEPTH_READ` with
        // a shader read is legal, so the plane stays a sample.
        let no_write = WrittenAttachment::through_view(Z, 1, 2, DsvReadOnly::default(), false, true);
        assert!(!view_excused(no_write, Z, 0, (1, 1), (2, 1)));
        assert_eq!(WrittenAttachment::through_view(Z, 1, 2, DsvReadOnly::default(), false, false), None);
    }

    #[test]
    fn v3_excuses_heap_bound_slots_but_never_explicit_image_slots() {
        // Slot 7 is the written depth plane of the attachment, slot 8 a
        // view of it the draw may legally read.
        let names = |slot| slot == 7 || slot == 8;
        let excused = |slot| slot == 8;
        // Off (`heap_names == names`): the baseline answer.
        assert!(refine_sampled(false, false, Some(&[7]), None, Some(&[]), names, names));
        // `=3`: the heap bound's slot 7 is excused, slot 8 is not.
        assert!(!refine_sampled(true, false, Some(&[2, 7]), None, Some(&[]), excused, names));
        assert!(refine_sampled(true, false, Some(&[7, 8]), None, Some(&[]), excused, names));
        // An explicit read or write of slot 7 stays a sample.
        assert!(refine_sampled(true, false, Some(&[7]), Some(&[7]), Some(&[]), excused, names));
        assert!(refine_sampled(true, false, Some(&[7]), None, Some(&[7]), excused, names));
        // Without the bound the conservative answer stands either way.
        assert!(refine_sampled(true, false, None, None, None, excused, names));
        assert!(!refine_sampled(false, false, None, None, None, excused, names));
    }

    /// An indirect draw that stores to an image and names unknown depth
    /// images: `tbdr_head_reason=writes` under `3`.
    fn image_writer() -> MergeDraw {
        MergeDraw { image_free: false, stores: true, depth_images: true, ..MergeDraw::default() }
    }

    /// `ops`: `Some(draw, target)` or `None` for a barrier; `named` the
    /// barriers that name the attachment. 1 MiB per pass of attachments.
    fn writer_gaps(ops: &[Option<(MergeDraw, u8)>], named: &[usize]) -> WriterHeadGaps {
        writer_gaps_split(ops, named, &[])
    }

    /// [`writer_gaps`] whose pass depth batch refuses the draws `splits`.
    fn writer_gaps_split(ops: &[Option<(MergeDraw, u8)>], named: &[usize], splits: &[usize]) -> WriterHeadGaps {
        let order: Vec<usize> = (0..ops.len()).collect();
        let head = |i: usize| ops[i].map(|(draw, _)| merge_in_run(draw, draw, RunDepth::default(), AttachmentLegal, true));
        WriterHeadGaps::scan(&order, |i| ops[i].is_none(), |i| matches!(head(i), Some(Ok(_))),
            |i| matches!(head(i), Some(Err(MergeBlock::Writes))),
            |a, b| match (ops[a], ops[b]) {
                (Some((h, ht)), Some((m, mt))) if ht == mt => Some((h, m, 1 << 20)),
                _ => None,
            },
            |_, barrier| named.contains(&barrier),
            |draw, new_pass| new_pass || !splits.contains(&draw))
    }

    /// The run summary of `head` alone.
    fn alone(head: MergeDraw) -> RunDepth {
        let mut prior = RunDepth::default();
        prior.record(head);
        prior
    }

    const MIB2: u64 = 2 << 20;

    // Z3 `tbdr_head_writes_merge_z.py` (W12-126): each test pins the
    // counterexample of one mutation.

    #[test]
    fn z3_free_pair_charges_load_and_store() {
        // ReachFree / MutSingleBytes: one pass of load plus store, free.
        let ro_direct = MergeDraw { direct: true, ..ro() };
        let gaps = writer_gaps(&[Some((image_writer(), 0)), None, Some((ro_direct, 0))], &[]);
        assert_eq!(gaps, WriterHeadGaps { pairs: 1, bytes: MIB2, ..WriterHeadGaps::default() });
        assert!(gaps.telemetry().ends_with(" same_att_v2_writer_head_free_mb=2"), "{}", gaps.telemetry());
    }

    #[test]
    fn z3_adjacent_pair_is_not_charged() {
        // MutNoBarrierNeeded: without a barrier the encoder keeps the pass.
        let ro_direct = MergeDraw { direct: true, ..ro() };
        assert_eq!(writer_gaps(&[Some((image_writer(), 0)), Some((ro_direct, 0))], &[]), WriterHeadGaps::default());
    }

    #[test]
    fn z3_other_targets_or_other_op_are_not_charged() {
        // MutDiffTargets: a draw of other attachments reopens nothing.
        let ro_direct = MergeDraw { direct: true, ..ro() };
        assert_eq!(writer_gaps(&[Some((image_writer(), 0)), None, Some((ro_direct, 1))], &[]), WriterHeadGaps::default());
        // Trailing barriers with no draw after them.
        assert_eq!(writer_gaps(&[Some((image_writer(), 0)), None, None], &[]), WriterHeadGaps::default());
    }

    #[test]
    fn z3_any_named_barrier_of_the_gap_refuses() {
        // MutFirstBarrierOnly / MutIgnoreNamed: the second barrier names it.
        let ro_direct = MergeDraw { direct: true, ..ro() };
        let gaps = writer_gaps(&[Some((image_writer(), 0)), None, None, Some((ro_direct, 0))], &[2]);
        assert_eq!(gaps, WriterHeadGaps { pairs: 1, bytes: MIB2, named_bytes: MIB2, ..WriterHeadGaps::default() });
    }

    #[test]
    fn z3_indirect_member_after_a_storing_head_refuses() {
        // MutIgnoreIndirect: `ro()` is indirect (`direct: false`).
        let gaps = writer_gaps(&[Some((image_writer(), 0)), None, Some((ro(), 0))], &[]);
        assert_eq!(gaps, WriterHeadGaps { pairs: 1, bytes: MIB2, indirect_bytes: MIB2, ..WriterHeadGaps::default() });
    }

    #[test]
    fn z3_depth_write_read_refuses_both_ways() {
        // MutOneWayDwr: head writes depth and member samples it, or the reverse.
        let z_head = MergeDraw { writes_depth: true, ..image_writer() };
        let sampler = MergeDraw { direct: true, samples_attachment: true, ..ro() };
        assert_eq!(writer_gap(z_head, sampler, false, alone(z_head)), Some(WriterGap::DepthWriteRead));
        let s_head = MergeDraw { samples_attachment: true, ..image_writer() };
        let z_member = MergeDraw { direct: true, writes_depth: true, ..ro() };
        assert_eq!(writer_gap(s_head, z_member, false, alone(s_head)), Some(WriterGap::DepthWriteRead));
        assert_eq!(writer_gap(s_head, MergeDraw { direct: true, ..ro() }, false, alone(s_head)), None);
    }

    #[test]
    fn z3_uav_raster_member_refuses() {
        // MutBoundaryFree.
        let raster = MergeDraw { direct: true, uav_boundary: true, ..ro() };
        assert_eq!(writer_gap(image_writer(), raster, false, alone(image_writer())), Some(WriterGap::Boundary));
    }

    #[test]
    fn z3_only_image_writer_heads_are_counted() {
        // MutCountReadOnlyHeads / MutCountBufferHeads: those heads' crossings
        // are `same_att_v2_blocked_*` already (no double count).
        let ro_direct = MergeDraw { direct: true, ..ro() };
        for head in [ro(), buffer_writer(), MergeDraw { uav_boundary: true, ..image_writer() }] {
            assert_eq!(writer_gaps(&[Some((head, 0)), None, Some((ro_direct, 0))], &[]), WriterHeadGaps::default(), "{head:?}");
        }
    }

    #[test]
    fn z3_partition_sums_to_the_total() {
        // MutPartitionLeak: every charged byte lands in exactly one class.
        let ro_direct = MergeDraw { direct: true, ..ro() };
        let ops = [Some((image_writer(), 0)), None, Some((ro(), 0)), Some((image_writer(), 0)), None,
            Some((ro_direct, 0)), Some((image_writer(), 0)), None, Some((ro_direct, 0))];
        let gaps = writer_gaps(&ops, &[7]);
        assert_eq!(gaps.pairs, 3);
        assert_eq!((gaps.indirect_bytes, gaps.named_bytes, gaps.bytes), (MIB2, MIB2, 3 * MIB2));
        assert!(gaps.telemetry().ends_with(" same_att_v2_writer_head_free_mb=2"), "{}", gaps.telemetry());
    }

    #[test]
    fn z3_run_carries_an_earlier_depth_write() {
        // Draw 1 writes depth, draw 2 leaves it, draw 3 samples it: the
        // planner's run still holds draw 1's write, so only one gap is free.
        let direct_writer = MergeDraw { direct: true, ..image_writer() };
        let z_head = MergeDraw { writes_depth: true, ..direct_writer };
        let sampler = MergeDraw { direct: true, samples_attachment: true, ..ro() };
        let gaps = writer_gaps(&[Some((z_head, 0)), None, Some((direct_writer, 0)), None, Some((sampler, 0))], &[]);
        assert_eq!(gaps, WriterHeadGaps { pairs: 2, bytes: 2 * MIB2, dwr_bytes: MIB2, ..WriterHeadGaps::default() });
        assert!(gaps.telemetry().ends_with(" same_att_v2_writer_head_free_mb=2"), "{}", gaps.telemetry());
        // A refused gap ends the run: the next head starts a fresh summary.
        let gaps = writer_gaps(&[Some((z_head, 0)), None, Some((sampler, 0)), Some((direct_writer, 0)), None,
            Some((sampler, 0))], &[]);
        assert_eq!(gaps, WriterHeadGaps { pairs: 2, bytes: 2 * MIB2, dwr_bytes: MIB2, ..WriterHeadGaps::default() });
    }

    #[test]
    fn z3_non_writer_head_carries_its_depth_write() {
        // A direct draw A writes depth and heads the planner's run, B (an
        // image writer) joins it, then an unnamed barrier and C samples
        // depth: the planner refuses C for A's write, so B's gap is depth
        // blocked, not free.
        let z_head = MergeDraw { direct: true, writes_depth: true, ..ro() };
        assert!(merge_in_run(z_head, z_head, RunDepth::default(), AttachmentLegal, true).is_ok(), "A heads a run");
        let direct_writer = MergeDraw { direct: true, ..image_writer() };
        let sampler = MergeDraw { direct: true, samples_attachment: true, ..ro() };
        let gaps = writer_gaps(&[Some((z_head, 0)), Some((direct_writer, 0)), None, Some((sampler, 0))], &[]);
        assert_eq!(gaps, WriterHeadGaps { pairs: 1, bytes: MIB2, dwr_bytes: MIB2, ..WriterHeadGaps::default() });
        // Without A's write the same gap is free.
        let gaps = writer_gaps(&[Some((direct_writer, 0)), None, Some((sampler, 0))], &[]);
        assert_eq!(gaps, WriterHeadGaps { pairs: 1, bytes: MIB2, ..WriterHeadGaps::default() });
    }

    #[test]
    fn z3_native_read_of_a_shadow_write_is_depth_blocked() {
        // The planner takes the member, the pass depth batch refuses it (a
        // native read of the depth shadow the head wrote): depth blocked.
        let direct_writer = MergeDraw { direct: true, ..image_writer() };
        let ro_direct = MergeDraw { direct: true, ..ro() };
        let gaps = writer_gaps_split(&[Some((direct_writer, 0)), None, Some((ro_direct, 0))], &[], &[2]);
        assert_eq!(gaps, WriterHeadGaps { pairs: 1, bytes: MIB2, dwr_bytes: MIB2, ..WriterHeadGaps::default() });
        assert!(gaps.telemetry().ends_with(" same_att_v2_writer_head_free_mb=0"), "{}", gaps.telemetry());
        // A split with no barrier before it is the encoder's in any plan.
        assert_eq!(writer_gaps_split(&[Some((direct_writer, 0)), Some((ro_direct, 0))], &[], &[1]), WriterHeadGaps::default());
    }

    #[test]
    fn z3_indirect_member_outranks_a_named_barrier() {
        // The planner's run rule refuses before the barriers' scope.
        let gaps = writer_gaps(&[Some((image_writer(), 0)), None, Some((ro(), 0))], &[1]);
        assert_eq!(gaps, WriterHeadGaps { pairs: 1, bytes: MIB2, indirect_bytes: MIB2, ..WriterHeadGaps::default() });
        assert_eq!(writer_gap(image_writer(), ro(), true, alone(image_writer())), Some(WriterGap::Indirect));
    }

    #[test]
    fn free_bytes_saturate_when_classes_wrap_past_the_total() {
        // Cumulative totals wrap independently: the free share floors at 0.
        let gaps = WriterHeadGaps { pairs: 1, bytes: 1 << 20, named_bytes: 3 << 20, dwr_bytes: u64::MAX, ..WriterHeadGaps::default() };
        assert!(gaps.telemetry().ends_with(" same_att_v2_writer_head_free_mb=0"), "{}", gaps.telemetry());
    }

    #[test]
    fn blocked_pairs_count_load_and_store_bytes() {
        let mut blocked = BlockedBytes::default();
        blocked.note_crossing(Some(Err(MergeBlock::DepthWriteRead)), 3 << 20);
        blocked.note_crossing(Some(Err(MergeBlock::Writes)), 1 << 20);
        blocked.note_crossing(None, 5 << 20);
        assert_eq!(blocked, BlockedBytes { pairs: 2, bytes: 8 << 20, dwr_bytes: 6 << 20 });
        assert_eq!(blocked_telemetry(false, blocked, 9),
            " same_att_v2_blocked_pairs=2 same_att_v2_blocked_load_store_mb=8 same_att_v2_blocked_dwr_load_store_mb=6");
        assert!(blocked_telemetry(true, blocked, 9).ends_with(" same_att_v3_heap_excused=9"));
    }

    #[test]
    fn blocked_bytes_count_only_rejected_barrier_crossings() {
        // [buffer writer head, depth sampler, depth writer], all direct and
        // of one attachment; `None` a barrier, `named` the one naming it.
        let head = MergeDraw { direct: true, depth_images: false, ..buffer_writer() };
        let sampler = MergeDraw { samples_attachment: true, ..head };
        let z_writer = MergeDraw { writes_depth: true, ..head };
        let blocked = |ops: &[Option<MergeDraw>], named: Option<usize>| {
            let order: Vec<usize> = (0..ops.len()).collect();
            let merge = |a: usize, b: usize, prior: &RunDepth| match (ops[a], ops[b]) {
                (Some(a), Some(b)) => Some(merge_in_run(a, b, *prior, AttachmentLegal, true)),
                _ => None,
            };
            let mut bytes = BlockedBytes::default();
            enclose_readonly_draws_refusing(&order, |i| ops[i].is_none(), |a, b, prior: &RunDepth| matches!(merge(a, b, prior), Some(Ok(_))),
                |prior, i| if let Some(draw) = ops[i] { prior.record(draw) }, |_, barrier| Some(barrier) != named,
                |_, _, _, _| {}, |_| {}, |a, b, prior| bytes.note_crossing(merge(a, b, prior), 1 << 20));
            bytes
        };
        // Adjacent: the depth writer is refused, but the encoder keeps it in
        // the pass, so nothing is charged.
        assert_eq!(blocked(&[Some(head), Some(sampler), Some(z_writer)], None), BlockedBytes::default());
        // Across a barrier the refusal reopens the pass.
        assert_eq!(blocked(&[Some(head), Some(sampler), None, Some(z_writer)], None),
            BlockedBytes { pairs: 1, bytes: 2 << 20, dwr_bytes: 2 << 20 });
        // A barrier naming the attachment stops a run the rule accepts.
        assert_eq!(blocked(&[Some(head), None, Some(sampler)], None), BlockedBytes::default());
        assert_eq!(blocked(&[Some(head), None, Some(sampler)], Some(1)), BlockedBytes { pairs: 1, bytes: 2 << 20, dwr_bytes: 0 });
        // Trailing barriers with no draw after them: no crossing.
        assert_eq!(blocked(&[Some(head), None], Some(1)), BlockedBytes::default());
    }

    #[test]
    fn v2_attachment_depth_tests_join_writers_but_srv_reads_do_not() {
        let z_writer = MergeDraw { direct: true, writes_depth: true, ..buffer_writer() };
        let legacy = MergeDraw { direct: true, samples_attachment: true, depth_images: true, ..ro() };
        let classify = |mode, slots: Option<&[u32]>| MergeDraw {
            samples_attachment: if parse_v2(mode) {
                refine_sampled(legacy.samples_attachment, false, slots, None, Some(&[]), |slot| slot == 7, |slot| slot == 7)
            } else { legacy.samples_attachment },
            ..legacy
        };
        let attach_test = classify(Some("2"), Some(&[2]));
        let srv_sample = classify(Some("2"), Some(&[7]));
        for runs in [DepthChecked, AttachmentLegal] {
            for mode in [None, Some("0"), Some("1")] {
                assert_eq!(classify(mode, Some(&[2])), legacy);
            }
            assert_eq!(merge_in_run(z_writer, legacy, after(&[z_writer]), runs, true), Err(MergeBlock::DepthWriteRead));
            assert_eq!(merge_in_run(z_writer, attach_test, after(&[z_writer]), runs, true), Ok(BarrierMerge::BufferWrites));
            assert_eq!(merge_in_run(attach_test, z_writer, after(&[attach_test]), runs, true), Ok(BarrierMerge::BufferWrites));
            assert_eq!(merge_in_run(attach_test, attach_test, after(&[attach_test]), runs, true), Ok(BarrierMerge::ReadOnly));
            assert_eq!(merge_in_run(z_writer, srv_sample, after(&[z_writer, attach_test]), runs, true), Err(MergeBlock::DepthWriteRead));
            assert_eq!(merge_in_run(srv_sample, z_writer, after(&[srv_sample, attach_test]), runs, true), Err(MergeBlock::DepthWriteRead));
        }
        assert_eq!(plan(&[Some(z_writer), None, Some(legacy)], true), (None, vec![]));
        assert_eq!(plan(&[Some(z_writer), None, Some(attach_test)], true), (Some(vec![1, 0, 2, 1]), vec![(0, 1, 2)]));
        assert_eq!(plan(&[Some(z_writer), None, Some(srv_sample)], true), (None, vec![]));
    }

    #[test]
    fn v2_counts_writes_only_to_present_planes() {
        assert!(!writes_present_plane(false, false, true, true));
        assert!(!writes_present_plane(false, true, true, false));
        assert!(!writes_present_plane(true, false, false, true));
        assert!(writes_present_plane(true, false, true, false));
        assert!(writes_present_plane(false, true, false, true));
        assert!(writes_present_plane(true, true, true, true));
        let read_only = MergeDraw { direct: true, writes_depth: writes_present_plane(false, true, true, false), ..ro() };
        let sample = MergeDraw { samples_attachment: true, ..read_only };
        let legacy_writer = MergeDraw { writes_depth: true, ..read_only };
        assert_eq!(merge_in_run(legacy_writer, sample, after(&[legacy_writer]), AttachmentLegal, true), Err(MergeBlock::DepthWriteRead));
        assert_eq!(merge_in_run(read_only, sample, after(&[read_only]), AttachmentLegal, true), Ok(BarrierMerge::ReadOnly));
    }

    #[test]
    fn buffer_writers_merge_where_depth_checked_refused_them() {
        let w = buffer_writer();
        for runs in [DepthChecked, AttachmentLegal] {
            // `3` alone: the head writes, so no run.
            assert!(merge_in_run(w, w, RunDepth::default(), runs, false).is_err());
            assert_eq!(merge_in_run(w, w, RunDepth::default(), runs, true), Ok(BarrierMerge::BufferWrites));
            // A direct or indirect writer after a writer: stores stay ordered by
            // the in-pass barrier.
            let direct = MergeDraw { direct: true, ..w };
            assert_eq!(merge_in_run(w, direct, after(&[w]), runs, true), Ok(BarrierMerge::BufferWrites));
            // Read-only draws after a writer, and a writer after read-only draws.
            assert_eq!(merge_in_run(w, MergeDraw { direct: true, ..ro() }, after(&[w]), runs, true), Ok(BarrierMerge::BufferWrites));
            assert_eq!(merge_in_run(ro(), w, after(&[ro()]), runs, true), Ok(BarrierMerge::BufferWrites));
            // Root UAVs without stores: indirect members may follow.
            let r = root_uav_reader();
            assert_eq!(merge_in_run(r, r, after(&[r]), runs, true), Ok(BarrierMerge::BufferWrites));
        }
    }

    #[test]
    fn read_only_runs_merge_exactly_as_before() {
        let flags = |bits: u8| MergeDraw {
            direct: bits & 1 != 0,
            read_only: true,
            image_free: true,
            depth_images: bits & 2 != 0,
            uav_boundary: bits & 4 != 0,
            writes_depth: bits & 8 != 0,
            samples_attachment: bits & 16 != 0,
            samples_color: false,
            stores: false,
        };
        for runs in [DepthChecked, AttachmentLegal] {
            for head in (0..32).map(flags) {
                for member in (0..32).map(flags) {
                    for (wrote, sampled_attachment) in [(false, false), (false, true), (true, false), (true, true)] {
                        let prior = RunDepth { wrote, sampled_attachment, stored: false };
                        assert_eq!(merge_in_run(head, member, prior, runs, true),
                            barrier_merge_in_run(head, member, prior, runs), "{head:?} {member:?} {prior:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn off_keeps_every_mode_unchanged() {
        let w = buffer_writer();
        for runs in [Off, Strict, DepthChecked, AttachmentLegal] {
            for (head, member) in [(w, w), (ro(), w), (w, ro()), (ro(), ro())] {
                for prior in [RunDepth::default(), after(&[w])] {
                    assert_eq!(merge_in_run(head, member, prior, runs, false), barrier_merge_in_run(head, member, prior, runs));
                }
            }
        }
        // `0` and `1` ignore the switch.
        for runs in [Off, Strict] {
            assert_eq!(merge_in_run(w, w, RunDepth::default(), runs, true), barrier_merge_in_run(w, w, RunDepth::default(), runs));
        }
    }

    #[test]
    fn an_indirect_draw_never_follows_a_store_of_the_run() {
        let w = buffer_writer();
        let indirect_reader = MergeDraw { depth_images: true, ..ro() };
        for runs in [DepthChecked, AttachmentLegal] {
            // Its arguments are translated or fetched ahead of the pass.
            assert_eq!(merge_in_run(w, indirect_reader, after(&[w]), runs, true), Err(MergeBlock::Indirect));
            assert_eq!(merge_in_run(w, w, after(&[w]), runs, true), Err(MergeBlock::Indirect));
            // A store later in the run than the indirect draw is fine.
            assert_eq!(merge_in_run(indirect_reader, w, after(&[indirect_reader]), runs, true), Ok(BarrierMerge::BufferWrites));
            // Head itself: it may consume its own arguments.
            assert_eq!(merge_in_run(w, w, RunDepth::default(), runs, true), Ok(BarrierMerge::BufferWrites));
        }
    }

    #[test]
    fn image_writers_and_uav_rasters_are_refused() {
        let w = buffer_writer();
        let image_writer = MergeDraw { image_free: false, ..w };
        let raster = MergeDraw { uav_boundary: true, ..w };
        for runs in [DepthChecked, AttachmentLegal] {
            for (head, member) in [(w, image_writer), (image_writer, w), (image_writer, image_writer)] {
                assert_eq!(writer_merge(head, member, after(&[head])), Err(MergeBlock::Writes));
                // Depth images named: the old rule refuses them too.
                assert!(merge_in_run(head, member, after(&[head]), runs, true).is_err(), "{head:?} {member:?}");
            }
            for (head, member) in [(w, raster), (raster, w), (ro(), raster)] {
                assert_eq!(merge_in_run(head, member, after(&[head]), runs, true), Err(MergeBlock::UavBoundary));
            }
        }
    }

    #[test]
    fn depth_writers_and_attachment_samplers_never_share_a_writer_run() {
        let w = buffer_writer();
        // Direct, so the order of their stores and argument reads never decides.
        let z_writer = MergeDraw { writes_depth: true, direct: true, ..w };
        let z_sampler = MergeDraw { samples_attachment: true, direct: true, ..w };
        for runs in [DepthChecked, AttachmentLegal] {
            assert_eq!(merge_in_run(z_writer, z_sampler, after(&[z_writer]), runs, true), Err(MergeBlock::DepthWriteRead));
            assert_eq!(merge_in_run(z_sampler, z_writer, after(&[z_sampler]), runs, true), Err(MergeBlock::DepthWriteRead));
            // Through a draw in between that does neither.
            let plain = MergeDraw { direct: true, ..w };
            assert_eq!(merge_in_run(z_writer, z_sampler, after(&[z_writer, plain]), runs, true), Err(MergeBlock::DepthWriteRead));
            // Writers of Z alone, or samplers alone, merge.
            assert_eq!(merge_in_run(z_writer, z_writer, after(&[z_writer]), runs, true), Ok(BarrierMerge::BufferWrites));
            assert_eq!(merge_in_run(z_sampler, z_sampler, after(&[z_sampler]), runs, true), Ok(BarrierMerge::BufferWrites));
        }
    }

    #[test]
    fn an_indirect_reader_after_a_writer_is_refused_whatever_the_old_rule_says() {
        // [read-only head, buffer writer, read-only indirect draw]: the old
        // rule judges head and member alone (both read-only) and would take it.
        let head = MergeDraw { direct: true, ..ro() };
        let writer = MergeDraw { direct: true, ..buffer_writer() };
        let indirect = ro();
        for runs in [DepthChecked, AttachmentLegal] {
            assert_eq!(merge_in_run(head, writer, after(&[head]), runs, true), Ok(BarrierMerge::BufferWrites));
            assert!(barrier_merge_in_run(head, indirect, after(&[head, writer]), runs).is_ok());
            assert_eq!(merge_in_run(head, indirect, after(&[head, writer]), runs, true), Err(MergeBlock::Indirect));
        }
        // Through the plan: the indirect draw opens the next pass.
        let ops = [Some(head), None, Some(writer), None, Some(indirect)];
        let (_, runs) = plan(&ops, true);
        assert_eq!(runs, [(0, 1, 2)]);
    }

    #[test]
    fn a_depth_writer_after_a_sampler_is_refused_whatever_the_old_rule_says() {
        // [buffer writer, depth sampler, depth writer], all direct, no depth
        // image named: the old direct rule judges head and member alone.
        let head = MergeDraw { direct: true, depth_images: false, ..buffer_writer() };
        let sampler = MergeDraw { samples_attachment: true, ..head };
        let z_writer = MergeDraw { writes_depth: true, ..head };
        for runs in [DepthChecked, AttachmentLegal] {
            assert_eq!(merge_in_run(head, sampler, after(&[head]), runs, true), Ok(BarrierMerge::BufferWrites));
            assert_eq!(barrier_merge_in_run(head, z_writer, after(&[head, sampler]), runs), Ok(BarrierMerge::Direct));
            assert_eq!(merge_in_run(head, z_writer, after(&[head, sampler]), runs, true), Err(MergeBlock::DepthWriteRead));
            // An image-writing depth writer the writer rule refuses as `Writes`:
            // the old rule's `Direct` still meets the run check.
            let image_z_writer = MergeDraw { image_free: false, ..z_writer };
            assert_eq!(barrier_merge_in_run(head, image_z_writer, after(&[head, sampler]), runs), Ok(BarrierMerge::Direct));
            assert_eq!(merge_in_run(head, image_z_writer, after(&[head, sampler]), runs, true), Err(MergeBlock::DepthWriteRead));
        }
    }

    #[test]
    fn root_uav_draws_are_fenced_only_with_writer_runs() {
        // `writes_shader_memory`, read-only stages, writers.
        assert!(fenced_store(true, false, false));
        assert!(fenced_store(true, true, true));
        assert!(!fenced_store(false, true, true));
        // A `SLOT_FAULTS` root UAV and no store in the guest code.
        assert!(!fenced_store(false, false, false));
        assert!(fenced_store(false, false, true));
    }

    /// Plans draws (`Some`) and barriers (`None`) the way `plan_merge_order`
    /// does, every draw of identical attachments and no barrier naming one.
    fn plan(ops: &[Option<MergeDraw>], writers: bool) -> (Option<Vec<usize>>, Vec<(usize, usize, usize)>) {
        let order: Vec<usize> = (0..ops.len()).collect();
        let mut runs = Vec::new();
        let planned = enclose_readonly_draws(&order, |i| ops[i].is_none(), |a, b, prior: &RunDepth| {
            matches!((ops[a], ops[b]), (Some(a), Some(b)) if merge_in_run(a, b, *prior, AttachmentLegal, writers).is_ok())
        }, |prior, i| {
            if let Some(draw) = ops[i] {
                prior.record(draw);
            }
        }, |_, _| true, |head, barriers, draws, _| runs.push((head, barriers, draws)), |_| {});
        (planned, runs)
    }

    #[test]
    fn a_writer_run_takes_one_pass_across_its_barriers() {
        let w = buffer_writer();
        let direct = MergeDraw { direct: true, ..w };
        let ops = [Some(w), None, Some(direct), None, Some(MergeDraw { direct: true, ..ro() })];
        assert_eq!(plan(&ops, false), (None, vec![]));
        let (planned, runs) = plan(&ops, true);
        assert_eq!(planned, Some(vec![3, 0, 2, 4, 3]));
        assert_eq!(runs, [(0, 2, 3)]);
    }

    #[test]
    fn a_writer_run_ends_before_an_indirect_draw_after_its_store() {
        let w = buffer_writer();
        let indirect = MergeDraw { depth_images: true, ..ro() };
        // w | w(direct) | indirect: the indirect draw opens the next pass.
        let ops = [Some(w), None, Some(MergeDraw { direct: true, ..w }), None, Some(indirect), None, Some(indirect)];
        let (planned, runs) = plan(&ops, true);
        assert_eq!(planned, Some(vec![1, 0, 2, 1, 3, 5, 4, 6, 5]));
        assert_eq!(runs, [(0, 1, 2), (4, 1, 2)]);
    }
}
