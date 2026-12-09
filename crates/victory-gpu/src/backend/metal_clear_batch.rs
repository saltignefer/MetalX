//! `VICTORY_METAL_FOLD_CLEAR_PASS=0|shadow|1` (default `1` since the Wave 8
//! Series S ABBA `wave8-1b-ss-clean-pack-abba`; `0`, `off` or `false`
//! turns it off): clears that do
//! not fold into the next draw's pass share one render pass.
//!
//! A full `ClearRtv`/`ClearDsv` becomes the `loadAction=Clear` of the draw
//! pass right after it when that draw binds the cleared plane
//! (`fold_clear_prefix`). Every other clear is a pass of its own: one
//! render encoder that only clears and stores (`EncoderClass::Clear`), with
//! a `ClearDsv` right after a `ClearRtv` of the same size as its only
//! company. Such a clear stays standalone because the op after its run is
//! a compute dispatch, a copy, a barrier, the end of the submission, or a
//! draw that does not bind it (`clear_order` flushes it before a draw that
//! may sample it), or because the draw pass refused the fold (it samples
//! the cleared depth, its depth sync failed).
//!
//! Under `1` the standalone clears of one run share one pass: up to
//! [`MAX_COLORS`] colors and one depth-stencil target of the same size and
//! sample count, each stored as before. The run is cut where the rest of it
//! folds into the next draw (so a `ClearDsv` the draw takes is no longer
//! swallowed by the color clear before it, which stored the depth only for
//! the draw to load it again), at a second depth target, at a target the
//! batch already holds, and past [`COLOR_BYTES_CAP`] tile bytes. A target
//! whose level or slice the Metal texture lacks (a guest MSAA array is one
//! `Type2DMultisample` slice) and a color wider than the cap are a pass of
//! their own: Metal rejects a pass with a bad attachment, and every clear in
//! it. A depth clear whose depth sync fails ends the pass before it.
//!
//! Exactness: a batch holds only consecutive clears, so no other op sees an
//! order that differs. Inside it the clears write at once, which is the
//! sequential result as long as no two of them share memory. Two members
//! never share a Metal texture, a guest resource (views of one resource) or
//! a texture cache key; distinct resources that alias memory need a guest
//! aliasing barrier between their uses, and a barrier ends the run.
//!
//! `shadow` plans the same batches and counts them, and encodes as `0`.
//! Each run is planned and its `0` passes estimated once, over the whole
//! run; `1` counts the passes and clears it encodes. A run's counts join
//! the totals together when the run ends ([`RunTally`]), so the estimate
//! and the passes always cover the same runs. Every mode but `0` logs
//! `[vm-clear-fold]` when the passes cross a power of two.
//!
//! `VICTORY_METAL_CLEAR_FOLD_BARRIERS=1` also schedules full clears after
//! consecutive named barrier markers with proven disjoint dedicated allocation
//! spans. It retains every marker and keeps global, aliasing and unknown
//! scopes as boundaries. Draw folding and standalone batching then use the
//! same consecutive-clear paths above. Default off.
//!
//! `VICTORY_METAL_CLEAR_FOLD_BARRIERS=2` schedules exactly as `1` and counts
//! why a marker kept a clear in place (`[vm-clear-barrier-fold-reasons]`,
//! [`FoldRefusal`]). A placed resource has no proven range: its heap may be
//! title memory that XMem maps page by page, so another heap, placed range or
//! committed allocation can share its pages and a heap offset proves nothing
//! (`Backing::dedicated_range`). Nor does the marker's kind: a named marker
//! may be a transition that activates an aliased resource (enhanced barriers
//! discard by layout, not with an aliasing barrier), and the scope keeps no
//! kind. So `2` moves nothing `1` does not.

use std::sync::{Mutex, OnceLock};

use super::metal_submit_plan::{BarrierScope, Plane};

fn parse_barrier_folding(value: Option<&std::ffi::OsStr>) -> (bool, bool) {
    match value.and_then(std::ffi::OsStr::to_str) {
        Some("1") => (true, false),
        Some("2") => (true, true),
        _ => (false, false),
    }
}

fn barrier_mode() -> (bool, bool) {
    static MODE: OnceLock<(bool, bool)> = OnceLock::new();
    *MODE.get_or_init(|| parse_barrier_folding(std::env::var_os("VICTORY_METAL_CLEAR_FOLD_BARRIERS").as_deref()))
}

/// Opt-in scheduling of full clears across disjoint guest barrier markers.
pub(super) fn barrier_folding() -> bool {
    barrier_mode().0
}

/// `VICTORY_METAL_CLEAR_FOLD_BARRIERS=2`: also count the refusals.
fn barrier_fold_reasons() -> bool {
    barrier_mode().1
}

#[cfg(windows)]
pub(crate) fn barrier_resource_range(resource: usize) -> Option<(usize, usize)> {
    if !barrier_folding() { return None; }
    crate::resource::dedicated_allocation_range(resource as crate::object::This)
}

/// The draw planner emits each synthetic fence twice, once at each end of
/// an enclosed run. Its marker may represent other barriers in that run.
pub(super) fn synthetic_fences(order: &[usize]) -> std::collections::HashSet<usize> {
    let mut seen = std::collections::HashSet::new();
    order.iter().copied().filter(|&index| !seen.insert(index)).collect()
}

#[derive(Clone, Copy)]
struct ClearResource {
    resource: usize,
    key: usize,
    range: Option<(usize, usize)>,
}

/// Why a barrier marker keeps a clear before it (`=2` counts these).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FoldRefusal {
    /// The clear's view is another resource wrapper over the texture.
    Wrapper,
    /// The marker names the cleared resource.
    NamesTarget,
    /// The cleared resource has no dedicated range (placed, address-backed
    /// or remappable backing).
    ClearUnproven,
    /// The marker has no ranges: global UAV, aliasing, synthetic, unknown,
    /// or a named resource without a dedicated range.
    BarrierUnproven,
    /// The marker's ranges overlap the clear's.
    Overlap,
}

const FOLD_REFUSALS: usize = 5;
const FOLD_REFUSAL_KEYS: [&str; FOLD_REFUSALS] = ["wrapper", "names_target", "clear_unproven", "barrier_unproven", "overlap"];

impl ClearResource {
    fn refusal(self, scope: &BarrierScope) -> Option<FoldRefusal> {
        // A different resource wrapper over the texture has no captured
        // allocation of its own. Keep its original order.
        if self.resource != self.key {
            return Some(FoldRefusal::Wrapper);
        }
        if scope.names_attachment(self.resource) {
            return Some(FoldRefusal::NamesTarget);
        }
        let Some((start, end)) = self.range else { return Some(FoldRefusal::ClearUnproven) };
        let Some(ranges) = scope.clear_fold_ranges() else { return Some(FoldRefusal::BarrierUnproven) };
        (!ranges.iter().all(|&(a, b)| end <= a || b <= start)).then_some(FoldRefusal::Overlap)
    }

    fn crosses(self, scope: &BarrierScope) -> bool {
        self.refusal(scope).is_none()
    }
}

/// Of each marker met in a window of clears and markers that some clear
/// before it refuses, the first refusal, as [`barrier_order`] scans: a
/// refused marker ends the window, and a draw or any other op ends it too.
fn barrier_refusals(ops: &[BarrierOp<'_>]) -> [u64; FOLD_REFUSALS] {
    let mut refused = [0; FOLD_REFUSALS];
    let mut clears = Vec::new();
    for op in ops {
        match *op {
            BarrierOp::Clear(target) => clears.push(target),
            BarrierOp::Barrier(scope) if !clears.is_empty() => {
                if let Some(reason) = clears.iter().find_map(|target| target.refusal(scope)) {
                    refused[reason as usize] += 1;
                    clears.clear();
                }
            }
            _ => clears.clear(),
        }
    }
    refused
}

/// The markers `order` (from [`barrier_order`]) moves ahead of a clear. A
/// marker every clear crosses but the schedule leaves after them, such as a
/// trailing one no draw follows, is not counted.
fn reordered_markers(ops: &[BarrierOp<'_>], order: Option<&[usize]>) -> u64 {
    order.map_or(0, |order| order.iter().enumerate()
        .filter(|&(position, &index)| position != index && matches!(ops[index], BarrierOp::Barrier(_))).count() as u64)
}

fn note_refusals(crossed: u64, refused: [u64; FOLD_REFUSALS]) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static CROSSED: AtomicU64 = AtomicU64::new(0);
    static REFUSED: [AtomicU64; FOLD_REFUSALS] = [const { AtomicU64::new(0) }; FOLD_REFUSALS];
    let added = crossed + refused.iter().sum::<u64>();
    if added == 0 {
        return;
    }
    let crossed = CROSSED.fetch_add(crossed, Relaxed) + crossed;
    let totals: [u64; FOLD_REFUSALS] = std::array::from_fn(|i| REFUSED[i].fetch_add(refused[i], Relaxed) + refused[i]);
    let after = crossed + totals.iter().sum::<u64>();
    if (after - added + 1).next_power_of_two() <= after {
        let reasons = FOLD_REFUSAL_KEYS.iter().zip(&totals).map(|(key, n)| format!("{key}:{n}")).collect::<Vec<_>>().join(",");
        tracing::info!("[vm-clear-barrier-fold-reasons] clear_barrier_crossed={crossed} clear_barrier_refused={reasons}");
    }
}

#[derive(Clone, Copy)]
enum BarrierOp<'a> {
    Clear(ClearResource),
    Barrier(&'a BarrierScope),
    Draw,
    Other,
}

/// Stable partition of a clear/barrier window. Keep every barrier marker,
/// in its original order, before the clears it can commute with. The normal
/// encoder then sees consecutive clears and uses its existing fold, batch,
/// load/store planning and failure retry paths. No draw or other operation
/// moves. A barrier with unknown scope or overlapping memory ends the window.
fn barrier_order(enabled: bool, ops: &[BarrierOp<'_>], draw_accepts: impl Fn(usize, usize) -> bool) -> Option<(Vec<usize>, Vec<bool>)> {
    if !enabled { return None; }
    let mut order = (0..ops.len()).collect::<Vec<_>>();
    let mut crossed = vec![false; ops.len()];
    let mut clears = Vec::<(usize, ClearResource)>::new();
    let mut barriers = Vec::new();
    let mut start = 0;
    let mut changed = false;
    while start < ops.len() {
        if !matches!(ops[start], BarrierOp::Clear(_)) {
            start += 1;
            continue;
        }
        clears.clear();
        barriers.clear();
        let mut end = start;
        while let Some(op) = ops.get(end) {
            match *op {
                BarrierOp::Clear(target) => clears.push((end, target)),
                BarrierOp::Barrier(scope) if clears.iter().all(|(_, target)| target.crosses(scope)) => barriers.push(end),
                _ => break,
            }
            end += 1;
        }
        // A trailing barrier only helps when a draw follows; otherwise keep
        // it after the last clear. Internal markers may enable batching.
        let last_clear = clears.last().unwrap().0;
        if end > last_clear + 1 && (!matches!(ops.get(end), Some(BarrierOp::Draw)) || !draw_accepts(last_clear, end)) {
            end = last_clear + 1;
            barriers.retain(|&index| index < end);
        }
        if let Some(&last_barrier) = barriers.last() {
            changed = true;
            let ordered = barriers.iter().copied().chain(clears.iter().map(|&(index, _)| index));
            for (position, original) in (start..end).zip(ordered) {
                order[position] = original;
                crossed[position] = original < last_barrier && matches!(ops[original], BarrierOp::Clear(_));
            }
        }
        start = end;
    }
    changed.then_some((order, crossed))
}

/// Of a window of clears and barrier markers before a draw (`ops`, the
/// draw last), the clears [`barrier_order`] leaves right before the draw,
/// in their order: those that may fold into its pass.
fn clears_next_to_draw(enabled: bool, ops: &[BarrierOp<'_>], draw_accepts: impl Fn(usize, usize) -> bool) -> Vec<usize> {
    let order = barrier_order(enabled, ops, draw_accepts).map_or_else(|| (0..ops.len()).collect(), |(order, _)| order);
    let Some((_, before)) = order.split_last() else { return Vec::new() };
    let start = before.iter().rposition(|&index| !matches!(ops[index], BarrierOp::Clear(_))).map_or(0, |at| at + 1);
    before[start..].to_vec()
}

#[cfg(windows)]
fn classify<'a>(ops: &[&'a super::metal_render::MetalOp]) -> Vec<BarrierOp<'a>> {
    use super::metal_render::MetalOp;
    ops.iter().map(|op| match op {
        MetalOp::ClearRtv { target, .. } | MetalOp::ClearDsv { target, .. } => BarrierOp::Clear(ClearResource {
            resource: target.resource,
            key: target.texture.resource_key,
            range: target.texture.clear_fold_range,
        }),
        MetalOp::UavBarrier(scope) => BarrierOp::Barrier(scope),
        MetalOp::Draw(_) => BarrierOp::Draw,
        _ => BarrierOp::Other,
    }).collect()
}

/// The clears of `ops` (clears and barrier markers, then a draw) that sit
/// right before the draw once [`plan_barriers`] schedules them.
#[cfg(windows)]
pub(super) fn clears_next_to<'a>(ops: &[&'a super::metal_render::MetalOp]) -> Vec<&'a super::metal_render::MetalOp> {
    clears_next_to_draw(barrier_folding(), &classify(ops), |clear, draw| {
        super::metal_render::fold_draw_clears(&[ops[clear], ops[draw]]).count != 0
    }).into_iter().map(|index| ops[index]).collect()
}

/// Count only clears in successfully encoded passes, including when a
/// refused draw is retried as standalone clears. Original indices let us
/// distinguish a standalone batch spanning a barrier from an ordinary one.
#[derive(Default)]
pub(super) struct BarrierTally {
    order: Vec<usize>,
    crossed: Vec<bool>,
    folded: u64,
    coalesced: u64,
}

impl BarrierTally {
    pub(super) fn draw(&mut self, start: usize, end: usize) {
        if let Some(crossed) = self.crossed.get(start..end) {
            self.folded += crossed.iter().filter(|&&moved| moved).count() as u64;
        }
    }

    pub(super) fn batch(&mut self, start: usize, end: usize) {
        if let Some(indices) = self.order.get(start..end) {
            if let Some(gap) = indices.windows(2).rposition(|pair| pair[1] != pair[0] + 1) {
                self.coalesced += (gap + 1) as u64;
            }
        }
    }
}

impl Drop for BarrierTally {
    fn drop(&mut self) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static FOLDED: AtomicU64 = AtomicU64::new(0);
        static COALESCED: AtomicU64 = AtomicU64::new(0);
        if self.folded != 0 || self.coalesced != 0 {
            let folded = FOLDED.fetch_add(self.folded, Relaxed) + self.folded;
            let coalesced = COALESCED.fetch_add(self.coalesced, Relaxed) + self.coalesced;
            tracing::info!("[vm-clear-barrier-fold] clear_folded_past_barrier={folded} clear_coalesced_past_barrier={coalesced}");
        }
    }
}

#[cfg(windows)]
pub(super) fn plan_barriers<'a>(ops: &[&'a super::metal_render::MetalOp]) -> (Option<Vec<&'a super::metal_render::MetalOp>>, BarrierTally) {
    use super::metal_render::MetalOp;
    if !barrier_folding() || !ops.windows(2).any(|pair| {
        matches!(pair[0], MetalOp::ClearRtv { .. } | MetalOp::ClearDsv { .. })
            && matches!(pair[1], MetalOp::UavBarrier(_))
    }) {
        return (None, BarrierTally::default());
    }
    let classified = classify(ops);
    let planned = barrier_order(true, &classified, |clear, draw| {
        super::metal_render::fold_draw_clears(&[ops[clear], ops[draw]]).count != 0
    });
    if barrier_fold_reasons() {
        note_refusals(reordered_markers(&classified, planned.as_ref().map(|(order, _)| &order[..])), barrier_refusals(&classified));
    }
    let Some((order, crossed)) = planned else {
        return (None, BarrierTally::default());
    };
    let planned = order.iter().map(|&index| ops[index]).collect();
    (Some(planned), BarrierTally { order, crossed, folded: 0, coalesced: 0 })
}

/// Color attachments of one Metal render pass.
pub(super) const MAX_COLORS: usize = 8;
/// Color bytes per pixel (all samples) one batch may hold: half the 64
/// bytes Apple GPUs give a pass's color attachments, so slot alignment can
/// never exceed it.
pub(super) const COLOR_BYTES_CAP: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Shadow,
    On,
}

impl Mode {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "off" | "false") => Self::Off,
            Some("shadow") => Self::Shadow,
            _ => Self::On,
        }
    }

    pub(super) fn key(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Shadow => "shadow",
            Self::On => "1",
        }
    }
}

/// The mode of the submission being encoded: `VICTORY_AB` side when it
/// switches the lever, else the environment variable.
pub(super) fn mode() -> Mode {
    if let Some(value) = crate::ab::value(crate::ab::Lever::FoldClearPass) {
        return Mode::parse(Some(value));
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var("VICTORY_METAL_FOLD_CLEAR_PASS").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(mode = mode.key(), "Metal standalone clears share render passes (VICTORY_METAL_FOLD_CLEAR_PASS)");
        }
        mode
    })
}

/// One `ClearRtv` or `ClearDsv` as a batch sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClearMember {
    pub(super) depth: bool,
    /// Plane 0 of the target: its Metal texture, guest resource, level, slice.
    pub(super) plane: Plane,
    /// The texture cache key of the target's texture.
    pub(super) key: usize,
    /// Width, height and sample count of the cleared level.
    pub(super) extent: (u32, u32, u8),
    /// Color bytes per pixel, all samples; 0 for a depth-stencil target.
    pub(super) color_bytes: u32,
    /// The level and slice exist in the Metal texture (a guest MSAA array
    /// is made a single-slice `Type2DMultisample`). Metal rejects a pass
    /// with any attachment that does not, and with it every clear it holds.
    pub(super) representable: bool,
}

impl ClearMember {
    fn shares_target(&self, other: &Self) -> bool {
        self.plane.texture == other.plane.texture || self.plane.resource == other.plane.resource || self.key == other.key
    }

    /// Never shares a pass: an attachment Metal may reject, or a color
    /// wider than the cap alone.
    fn alone(&self) -> bool {
        !self.representable || self.color_bytes > COLOR_BYTES_CAP
    }
}

/// How many clears from the start of `run` one pass takes; 0 for an empty
/// run. `run`: consecutive standalone clears, in op order (none of them
/// folds into the draw after).
pub(super) fn batch_len(run: &[ClearMember]) -> usize {
    let Some(first) = run.first() else { return 0 };
    if first.alone() {
        return 1;
    }
    let mut colors = usize::from(!first.depth);
    let mut bytes = first.color_bytes;
    let mut depth = first.depth;
    for (k, member) in run.iter().enumerate().skip(1) {
        if member.alone() || member.extent != first.extent || run[..k].iter().any(|taken| taken.shares_target(member)) {
            return k;
        }
        if member.depth {
            if depth {
                return k;
            }
            depth = true;
        } else {
            if colors == MAX_COLORS || bytes + member.color_bytes > COLOR_BYTES_CAP {
                return k;
            }
            colors += 1;
            bytes += member.color_bytes;
        }
    }
    run.len()
}

/// The passes the encoder without the lever makes of `clears`: one each,
/// a color clear taking a depth clear of the same size right after it.
pub(super) fn legacy_passes(clears: &[ClearMember]) -> usize {
    let (mut passes, mut i) = (0, 0);
    while i < clears.len() {
        let pairs = !clears[i].depth && clears.get(i + 1).is_some_and(|next| next.depth && next.extent == clears[i].extent);
        i += 1 + usize::from(pairs);
        passes += 1;
    }
    passes
}

/// What follows the clears of a standalone pass, as the reason they did
/// not fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClearNext {
    /// The end of the submission.
    End,
    /// A draw that does not bind them, or whose pass refused the fold.
    Draw,
    Compute,
    /// A copy, a buffer write or a resolve.
    Copy,
    /// A guest barrier.
    Barrier,
    Discard,
    /// A rectangle clear.
    ClearRects,
    Other,
}

const NEXT_KEYS: [&str; 8] = ["end", "draw", "compute", "copy", "barrier", "discard", "clear_rects", "other"];

/// One planned standalone clear pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Batch {
    pub(super) len: usize,
    pub(super) depth: bool,
}

/// The standalone clears of one run of consecutive clears, planned once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Run {
    /// Its standalone clears: the run up to where its rest folds into the
    /// draw after it.
    pub(super) members: Vec<ClearMember>,
    /// The passes `0` makes of them.
    pub(super) legacy_passes: usize,
    /// `0` would make the last color clear take the depth clear right
    /// after them, which folds into the next draw instead: a depth plane
    /// stored and loaded again.
    pub(super) dsv_unswallowed: bool,
    /// Why they did not fold.
    pub(super) next: ClearNext,
}

impl Run {
    /// `run`: the whole run. `folds_at(k)`: the clears from `run[k]` on fold
    /// into the draw after them. `next`: the op after the whole run.
    pub(super) fn plan(run: &[ClearMember], mut folds_at: impl FnMut(usize) -> bool, next: ClearNext) -> Self {
        let standalone = (0..run.len()).find(|&k| folds_at(k)).unwrap_or(run.len());
        let members = run[..standalone].to_vec();
        let dsv_unswallowed = standalone < run.len()
            && members.last().is_some_and(|last| !last.depth && run[standalone].depth && run[standalone].extent == last.extent);
        Self {
            legacy_passes: legacy_passes(&members),
            dsv_unswallowed,
            next: if standalone < run.len() { ClearNext::Draw } else { next },
            members,
        }
    }

    /// The pass at member `k`.
    pub(super) fn batch_at(&self, k: usize) -> Batch {
        let rest = &self.members[k.min(self.members.len())..];
        let len = batch_len(rest);
        Batch { len, depth: rest[..len].iter().any(|member| member.depth) }
    }

    /// The passes the lever plans, in order.
    pub(super) fn batches(&self) -> impl Iterator<Item = Batch> + '_ {
        let mut k = 0;
        std::iter::from_fn(move || {
            let batch = self.batch_at(k);
            k += batch.len;
            (batch.len > 0).then_some(batch)
        })
    }
}

/// Totals of the planned passes, for the `[vm-clear-fold]` line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Totals {
    pub(super) passes: u64,
    pub(super) clears: u64,
    pub(super) batched_passes: u64,
    pub(super) batched_clears: u64,
    pub(super) legacy_passes: u64,
    pub(super) dsv_unswallowed: u64,
    /// Clears by [`ClearNext`].
    pub(super) next: [u64; NEXT_KEYS.len()],
}

impl Totals {
    const ZERO: Self = Self {
        passes: 0,
        clears: 0,
        batched_passes: 0,
        batched_clears: 0,
        legacy_passes: 0,
        dsv_unswallowed: 0,
        next: [0; NEXT_KEYS.len()],
    };

    /// What `0` would make of `run`, before any pass of it.
    fn of_run(run: &Run) -> Self {
        Self { legacy_passes: run.legacy_passes as u64, dsv_unswallowed: u64::from(run.dsv_unswallowed), ..Self::ZERO }
    }

    /// One pass of `clears` clears.
    fn pass(&mut self, clears: usize, next: ClearNext) {
        let len = clears as u64;
        self.passes += 1;
        self.clears += len;
        if clears > 1 {
            self.batched_passes += 1;
            self.batched_clears += len;
        }
        self.next[next as usize] += len;
    }

    fn add(&mut self, other: &Self) {
        self.passes += other.passes;
        self.clears += other.clears;
        self.batched_passes += other.batched_passes;
        self.batched_clears += other.batched_clears;
        self.legacy_passes += other.legacy_passes;
        self.dsv_unswallowed += other.dsv_unswallowed;
        for (total, count) in self.next.iter_mut().zip(other.next) {
            *total += count;
        }
    }
}

/// The `[vm-clear-fold]` line. Fields only append.
pub(super) fn line(mode: Mode, totals: &Totals) -> String {
    let next = NEXT_KEYS.iter().zip(totals.next).map(|(key, count)| format!("{key}:{count}")).collect::<Vec<_>>().join(",");
    format!(
        "clear_fold_mode={} clear_passes={} clears={} batched_passes={} batched_clears={} legacy_passes_est={} \
         passes_saved_est={} dsv_unswallowed={} clear_next={next}",
        mode.key(),
        totals.passes,
        totals.clears,
        totals.batched_passes,
        totals.batched_clears,
        totals.legacy_passes,
        totals.legacy_passes.saturating_sub(totals.passes),
        totals.dsv_unswallowed,
    )
}

/// Completed runs only: a run joins them whole, so the `0` estimate and
/// the passes always cover the same runs.
static TOTALS: Mutex<Totals> = Mutex::new(Totals::ZERO);

/// Adds one completed run to `totals`; the new totals when their passes
/// crossed a power of two.
fn merge(totals: &mut Totals, run: &Totals) -> Option<Totals> {
    let before = totals.passes;
    totals.add(run);
    let after = totals.passes;
    (after > before && (before == 0 || after.ilog2() > before.ilog2())).then_some(*totals)
}

/// The counts of one run of clears: what `0` would make of it and the
/// passes planned (`shadow`) or encoded (`1`) for it. They join the totals
/// when it drops only if every member of the run has been accounted for;
/// an interrupted run (e.g. shutdown or early return mid-run) is discarded
/// so `legacy_passes_est` and `clear_passes` always cover the exact same clears.
pub(super) struct RunTally {
    mode: Mode,
    expected_clears: u64,
    totals: Totals,
}

impl RunTally {
    pub(super) fn new(mode: Mode, run: &Run) -> Self {
        Self { mode, expected_clears: run.members.len() as u64, totals: Totals::of_run(run) }
    }

    pub(super) fn mode(&self) -> Mode {
        self.mode
    }

    /// One pass of `clears` clears of the run.
    pub(super) fn note_pass(&mut self, clears: usize, next: ClearNext) {
        self.totals.pass(clears, next);
    }

    /// Counts to merge when every member clear of the run has been noted;
    /// `None` if the run was interrupted mid-way.
    fn completed_totals(&self) -> Option<&Totals> {
        (self.expected_clears > 0 && self.totals.clears == self.expected_clears).then_some(&self.totals)
    }
}

impl Drop for RunTally {
    fn drop(&mut self) {
        let Some(run_totals) = self.completed_totals() else {
            return;
        };
        let snapshot = merge(&mut TOTALS.lock().unwrap_or_else(|poisoned| poisoned.into_inner()), run_totals);
        if let Some(totals) = snapshot {
            tracing::info!("[vm-clear-fold] {}", line(self.mode, &totals));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::metal_submit_plan::{BarrierTarget, ClearFoldOp, fold_clear_prefix};
    use std::collections::{BTreeMap, BTreeSet};

    fn clear(resource: usize, range: (usize, usize)) -> BarrierOp<'static> {
        BarrierOp::Clear(ClearResource { resource, key: resource, range: Some(range) })
    }

    fn named(resource: usize, range: (usize, usize)) -> BarrierScope {
        BarrierScope::of_with_ranges([BarrierTarget::Resource(resource)], |_| Some(range))
    }

    fn order(enabled: bool, ops: &[BarrierOp<'_>]) -> Option<(Vec<usize>, Vec<bool>)> {
        barrier_order(enabled, ops, |_, _| true)
    }

    /// Exercise the actual schedule and the existing full-clear prefix
    /// matcher together: the clear only folds if the barrier is moved.
    #[test]
    fn unrelated_transition_folds_only_when_enabled() {
        let unrelated = named(2, (200, 300));
        let ops = [clear(1, (100, 200)), BarrierOp::Barrier(&unrelated), BarrierOp::Draw];
        let count = |enabled| {
            let indices = order(enabled, &ops).map_or_else(|| (0..ops.len()).collect(), |(order, _)| order);
            let first = indices.iter().position(|&index| matches!(ops[index], BarrierOp::Clear(_))).unwrap();
            fold_clear_prefix(indices[first..].iter().map(|&index| match ops[index] {
                BarrierOp::Clear(target) => ClearFoldOp::Color(target.resource, [0.; 4]),
                BarrierOp::Draw => ClearFoldOp::Draw { colors: vec![Some(1)], depth: None },
                _ => ClearFoldOp::Other,
            })).count
        };
        assert_eq!(count(false), 0);
        assert_eq!(count(true), 1);
        assert_eq!(order(true, &ops), Some((vec![1, 0, 2], vec![false, true, false])));
        assert!(barrier_order(true, &ops, |_, _| false).is_none());
    }

    #[test]
    fn target_transition_and_aliases_block_folding() {
        // Includes every transition on T (e.g. RT -> SRV, RT -> COPY_SOURCE)
        // and every overlap, including a different resource ID on T's bytes.
        for scope in [named(1, (100, 200)), named(1, (900, 1000)), named(2, (50, 101)), named(3, (150, 250)), named(4, (100, 200))] {
            assert!(order(true, &[clear(1, (100, 200)), BarrierOp::Barrier(&scope), BarrierOp::Draw]).is_none());
        }
        let unrelated = named(2, (200, 300));
        for target in [ClearResource { resource: 1, key: 2, range: Some((100, 200)) }, ClearResource { resource: 1, key: 1, range: None }] {
            assert!(order(true, &[BarrierOp::Clear(target), BarrierOp::Barrier(&unrelated), BarrierOp::Draw]).is_none());
        }
    }

    #[test]
    fn the_switch_selects_folding_and_reasons() {
        use std::ffi::OsStr;
        for (value, mode) in [(None, (false, false)), (Some("0"), (false, false)), (Some("1"), (true, false)),
            (Some("2"), (true, true)), (Some(" 2"), (false, false)), (Some("3"), (false, false)), (Some("on"), (false, false))] {
            assert_eq!(parse_barrier_folding(value.map(OsStr::new)), mode, "{value:?}");
        }
    }

    #[test]
    fn refusals_name_why_a_marker_keeps_a_clear() {
        let unrelated = named(2, (200, 300));
        let target = named(1, (900, 1000));
        let overlap = named(3, (150, 250));
        let global = BarrierScope::of([BarrierTarget::AnyUav]);
        let aliasing = BarrierScope::of_with_ranges([BarrierTarget::Any], |_| Some((5000, 6000)));
        let placed = ClearResource { resource: 1, key: 1, range: None };
        let wrapper = ClearResource { resource: 1, key: 2, range: Some((100, 200)) };
        let committed = ClearResource { resource: 1, key: 1, range: Some((100, 200)) };
        assert_eq!(committed.refusal(&unrelated), None);
        assert_eq!(wrapper.refusal(&unrelated), Some(FoldRefusal::Wrapper));
        assert_eq!(committed.refusal(&target), Some(FoldRefusal::NamesTarget));
        assert_eq!(placed.refusal(&target), Some(FoldRefusal::NamesTarget));
        assert_eq!(placed.refusal(&unrelated), Some(FoldRefusal::ClearUnproven));
        assert_eq!(committed.refusal(&global), Some(FoldRefusal::BarrierUnproven));
        // An aliasing barrier is never crossed, ranges or not.
        assert_eq!(committed.refusal(&aliasing), Some(FoldRefusal::NamesTarget));
        assert_eq!(committed.refusal(&overlap), Some(FoldRefusal::Overlap));
        // A placed clear is not crossed, so `2` orders exactly as `1`.
        for scope in [&unrelated, &global, &aliasing] {
            let ops = [BarrierOp::Clear(placed), BarrierOp::Barrier(scope), BarrierOp::Draw];
            assert!(order(true, &ops).is_none());
        }
        // The scan follows the window: crossed, then refused (ends it), then
        // a marker after a draw, which no clear precedes.
        let ops = [clear(1, (100, 200)), BarrierOp::Barrier(&unrelated), BarrierOp::Clear(placed), BarrierOp::Barrier(&unrelated),
            BarrierOp::Barrier(&global), BarrierOp::Draw, BarrierOp::Barrier(&unrelated)];
        let mut refused = [0; FOLD_REFUSALS];
        refused[FoldRefusal::ClearUnproven as usize] = 1;
        assert_eq!(barrier_refusals(&ops), refused);
        let planned = order(true, &ops).map(|(order, _)| order);
        assert_eq!(reordered_markers(&ops, planned.as_deref()), 1);
    }

    #[test]
    fn crossed_counts_only_markers_the_schedule_moves() {
        let unrelated = named(2, (200, 300));
        let crossed = |ops: &[BarrierOp<'_>], draw_accepts: bool| {
            let planned = barrier_order(true, ops, |_, _| draw_accepts).map(|(order, _)| order);
            (reordered_markers(ops, planned.as_deref()), barrier_refusals(ops))
        };
        let none = [0; FOLD_REFUSALS];
        // A full clear, then a disjoint marker ending the submission: it
        // stays after the clear, so nothing crossed and nothing refused.
        assert_eq!(crossed(&[clear(1, (100, 200)), BarrierOp::Barrier(&unrelated)], true), (0, none));
        // Before a draw that takes no clear, it stays too.
        let ops = [clear(1, (100, 200)), BarrierOp::Barrier(&unrelated), BarrierOp::Draw];
        assert_eq!(crossed(&ops, false), (0, none));
        // Before a draw that folds the clear, it moves.
        assert_eq!(crossed(&ops, true), (1, none));
        // An internal marker between two clears moves even with no draw after.
        let ops = [clear(1, (100, 200)), BarrierOp::Barrier(&unrelated), clear(3, (300, 400)), BarrierOp::Barrier(&unrelated)];
        assert_eq!(crossed(&ops, false), (1, none));
    }

    #[test]
    fn unproven_backing_on_either_side_blocks_folding() {
        let unrelated = named(2, (200, 300));
        let unknown = BarrierScope::of_with_ranges([BarrierTarget::Resource(2), BarrierTarget::Resource(3)],
            |resource| (resource == 2).then_some((200, 300)));
        // Remappable, address-backed and placed resources supply no
        // dedicated range, even when their virtual addresses are distinct.
        let target = ClearResource { resource: 1, key: 1, range: None };
        assert!(order(true, &[BarrierOp::Clear(target), BarrierOp::Barrier(&unrelated), BarrierOp::Draw]).is_none());
        assert!(order(true, &[clear(1, (100, 200)), BarrierOp::Barrier(&unknown), BarrierOp::Draw]).is_none());
    }

    #[test]
    fn synthetic_fence_enclosing_global_and_named_barriers_blocks_folding() {
        use super::super::metal_submit_plan::enclose_readonly_draws;
        let global = BarrierScope::of([BarrierTarget::AnyUav]);
        let unrelated = named(2, (200, 300));
        let scopes = [None, None, Some(&global), None, Some(&unrelated), None];
        let is_draw = |i| [1, 3, 5].contains(&i);
        let indices = enclose_readonly_draws(&[0, 1, 2, 3, 4, 5], |i| scopes[i].is_some(),
            |a, b, _: &()| is_draw(a) && is_draw(b), |_, _| {},
            |_, i| !scopes[i].unwrap().names_attachment(1), |_, _, _, _| {}, |_| {}).unwrap();
        assert_eq!(indices, [0, 4, 1, 3, 5, 4]);
        let synthetic = synthetic_fences(&indices);
        let planned_scopes: Vec<_> = indices.iter().map(|&i| scopes[i].cloned().map(|mut scope| {
            if synthetic.contains(&i) { scope.block_clear_folding(); }
            scope
        })).collect();
        let planned: Vec<_> = indices.iter().zip(&planned_scopes).map(|(&i, scope)| match scope {
            Some(scope) => BarrierOp::Barrier(scope),
            None if i == 0 => clear(1, (100, 200)),
            None => BarrierOp::Draw,
        }).collect();
        assert!(order(true, &planned).is_none());
    }

    #[test]
    fn global_aliasing_and_unknown_scopes_block_folding_even_after_join() {
        let global_uav = BarrierScope::of_with_ranges([BarrierTarget::AnyUav], |_| Some((200, 300)));
        let alias = BarrierScope::of_with_ranges([BarrierTarget::Any], |_| Some((200, 300)));
        let mixed = BarrierScope::of_with_ranges([BarrierTarget::Resource(2), BarrierTarget::AnyUav], |_| Some((200, 300)));
        let mut joined = named(2, (200, 300));
        joined.join(&global_uav);
        let unknown = BarrierScope::of([BarrierTarget::Resource(2)]);
        for scope in [global_uav, alias, mixed, joined, unknown, BarrierScope::all()] {
            assert!(order(true, &[clear(1, (100, 200)), BarrierOp::Barrier(&scope), BarrierOp::Draw]).is_none());
        }
        let mut joined = named(2, (200, 300));
        joined.join(&named(3, (300, 400)));
        assert!(order(true, &[clear(1, (100, 200)), BarrierOp::Barrier(&joined), BarrierOp::Draw]).is_some());
        joined.join(&named(4, (90, 110)));
        assert!(order(true, &[clear(1, (100, 200)), BarrierOp::Barrier(&joined), BarrierOp::Draw]).is_none());
    }

    /// Astra P2 #5 (W12-194): three RTV clears, a disjoint marker, then the
    /// head. With `CLEAR_FOLD_BARRIERS` all three reach the head's pass, so
    /// a barrier hoisted before the head unfolds all three.
    #[test]
    fn clears_next_to_a_draw_look_past_disjoint_markers() {
        let unrelated = named(9, (900, 1000));
        let overlap = named(9, (250, 350));
        let ops = [clear(1, (100, 200)), clear(2, (200, 300)), clear(3, (300, 400)), BarrierOp::Barrier(&unrelated), BarrierOp::Draw];
        assert_eq!(clears_next_to_draw(true, &ops, |_, _| true), [0, 1, 2]);
        assert!(clears_next_to_draw(false, &ops, |_, _| true).is_empty());
        // A draw that takes no clear keeps the marker after them.
        assert!(clears_next_to_draw(true, &ops, |_, _| false).is_empty());
        // A marker clear 3 refuses ends the window: only the clear after it.
        let ops = [clear(1, (100, 200)), clear(2, (200, 300)), clear(3, (300, 400)), BarrierOp::Barrier(&overlap),
            clear(4, (400, 500)), BarrierOp::Draw];
        assert_eq!(clears_next_to_draw(true, &ops, |_, _| true), [4]);
        assert_eq!(clears_next_to_draw(false, &ops, |_, _| true), [4]);
    }

    #[test]
    fn intervening_work_keeps_its_order() {
        let unrelated = named(2, (200, 300));
        // Copy, dispatch, discard and every other potentially accessing op
        // classify as Other; an intervening draw is itself a boundary.
        for boundary in [BarrierOp::Other, BarrierOp::Draw] {
            let ops = [clear(1, (100, 200)), BarrierOp::Barrier(&unrelated), boundary, BarrierOp::Draw];
            assert!(barrier_order(true, &ops, |_, draw| draw == 3).is_none());
        }
    }

    #[test]
    fn clears_across_multiple_disjoint_barriers_share_a_prefix() {
        let a = named(8, (800, 900));
        let b = named(9, (900, 1000));
        let ops = [clear(1, (100, 200)), BarrierOp::Barrier(&a), clear(2, (200, 300)), BarrierOp::Barrier(&b), clear(3, (300, 400)), BarrierOp::Draw];
        let (indices, crossed) = order(true, &ops).unwrap();
        assert_eq!(indices, [1, 3, 0, 2, 4, 5]);
        assert_eq!(crossed, [false, false, true, true, false, false]);
        let plan = fold_clear_prefix(indices[2..].iter().map(|&index| match ops[index] {
            BarrierOp::Clear(target) => ClearFoldOp::Color(target.resource, [target.resource as f64; 4]),
            BarrierOp::Draw => ClearFoldOp::Draw { colors: vec![Some(1), Some(2), Some(3)], depth: None },
            _ => ClearFoldOp::Other,
        }));
        assert_eq!(plan.count, 3);
        assert_eq!(plan.colors, [Some([1.; 4]), Some([2.; 4]), Some([3.; 4])]);
        let mut tally = BarrierTally { order: indices, crossed, folded: 0, coalesced: 0 };
        tally.draw(2, 5);
        assert_eq!(tally.folded, 2);
        tally.folded = 0;
        tally.batch(2, 5);
        assert_eq!(tally.coalesced, 2);
        tally.coalesced = 0;
        // No consuming draw: the internal barriers still allow standalone
        // batching, but a trailing marker stays after the last clear.
        let standalone = [ops[0], ops[1], ops[2], ops[3], BarrierOp::Other];
        assert_eq!(order(true, &standalone).unwrap().0, [1, 0, 2, 3, 4]);
        let all = BarrierScope::all();
        let blocked = [ops[0], ops[1], ops[2], BarrierOp::Barrier(&all), ops[4], BarrierOp::Draw];
        assert_eq!(order(true, &blocked).unwrap().0, [1, 0, 2, 3, 4, 5]);
    }

    fn member(texture: u64, resource: usize, depth: bool, extent: (u32, u32, u8), color_bytes: u32) -> ClearMember {
        ClearMember {
            depth,
            plane: Plane { texture, resource, level: 0, slice: 0, plane: 0 },
            key: resource + 1000,
            extent,
            color_bytes: if depth { 0 } else { color_bytes },
            representable: true,
        }
    }

    const FULL: (u32, u32, u8) = (1920, 1080, 1);

    #[test]
    fn mode_parses() {
        assert_eq!(Mode::parse(None), Mode::On, "on by default");
        assert_eq!(Mode::parse(Some("")), Mode::On);
        assert_eq!(Mode::parse(Some("bogus")), Mode::On);
        assert_eq!(Mode::parse(Some(" 1")), Mode::On);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some(" off ")), Mode::Off);
        assert_eq!(Mode::parse(Some("false")), Mode::Off);
        assert_eq!(Mode::parse(Some("shadow")), Mode::Shadow);
    }

    #[test]
    fn batches_disjoint_clears_of_one_size() {
        let run = [member(1, 1, false, FULL, 4), member(2, 2, false, FULL, 8), member(3, 3, true, FULL, 0), member(4, 4, false, FULL, 4)];
        assert_eq!(batch_len(&run), 4);
        let planned = Run::plan(&run, |_| false, ClearNext::Compute);
        assert_eq!((planned.legacy_passes, planned.dsv_unswallowed, planned.next), (3, false, ClearNext::Compute));
        assert_eq!(planned.batches().collect::<Vec<_>>(), [Batch { len: 4, depth: true }]);
    }

    #[test]
    fn stops_at_size_depth_shared_target_and_caps() {
        let half = (960, 540, 1);
        assert_eq!(batch_len(&[member(1, 1, false, FULL, 4), member(2, 2, false, half, 4)]), 1);
        assert_eq!(batch_len(&[member(1, 1, false, FULL, 4), member(2, 2, false, (1920, 1080, 4), 4)]), 1);
        assert_eq!(batch_len(&[member(1, 1, true, FULL, 0), member(2, 2, true, FULL, 0)]), 1);
        // Same texture, same resource (a view), same cache key.
        assert_eq!(batch_len(&[member(1, 1, false, FULL, 4), member(1, 2, false, FULL, 4)]), 1);
        assert_eq!(batch_len(&[member(1, 1, false, FULL, 4), member(2, 1, false, FULL, 4)]), 1);
        let mut keyed = member(2, 2, false, FULL, 4);
        keyed.key = 1001;
        assert_eq!(batch_len(&[member(1, 1, false, FULL, 4), keyed]), 1);
        let nine: Vec<_> = (0..9).map(|n| member(n, n as usize, false, FULL, 1)).collect();
        assert_eq!(batch_len(&nine), MAX_COLORS);
        let wide: Vec<_> = (0..4).map(|n| member(n, n as usize, false, FULL, 16)).collect();
        assert_eq!(batch_len(&wide), 2);
        // The depth target does not count toward the color bytes.
        let run = [member(1, 1, false, FULL, 16), member(2, 2, false, FULL, 16), member(3, 3, true, FULL, 0)];
        assert_eq!(batch_len(&run), 3);
    }

    /// A guest MSAA array is a single-slice `Type2DMultisample`: its slice
    /// 1 (or a level past the texture's) would make Metal reject the pass
    /// and every clear in it, so it never shares one.
    #[test]
    fn unrepresentable_targets_stay_alone() {
        let mut bad = member(9, 9, false, FULL, 4);
        bad.plane.slice = 1;
        bad.representable = false;
        let mut bad_depth = member(8, 8, true, FULL, 0);
        bad_depth.representable = false;
        let (c1, c2, d) = (member(1, 1, false, FULL, 4), member(2, 2, false, FULL, 4), member(3, 3, true, FULL, 0));
        assert_eq!(batch_len(&[c1, bad, c2]), 1);
        assert_eq!(batch_len(&[bad, c1, c2]), 1);
        assert_eq!(batch_len(&[c1, bad_depth, c2]), 1);
        assert_eq!(batch_len(&[bad_depth, c1]), 1);
        let planned = Run::plan(&[c1, c2, bad, d, bad_depth, c1], |_| false, ClearNext::End);
        let lens: Vec<_> = planned.batches().map(|batch| batch.len).collect();
        assert_eq!(lens, [2, 1, 1, 1, 1]);
        let mut k = 0;
        for batch in planned.batches() {
            let members = &planned.members[k..k + batch.len];
            assert!(members.len() == 1 || members.iter().all(|m| m.representable));
            k += batch.len;
        }
    }

    /// A color wider than the cap is a pass of its own: no depth target
    /// joins it either.
    #[test]
    fn oversized_first_color_takes_no_depth() {
        let wide = member(1, 1, false, FULL, 64);
        let d = member(2, 2, true, FULL, 0);
        assert_eq!(batch_len(&[wide, d]), 1);
        assert_eq!(batch_len(&[d, wide]), 1);
        assert_eq!(batch_len(&[wide, member(3, 3, false, FULL, 4)]), 1);
        let planned = Run::plan(&[wide, d], |_| false, ClearNext::Compute);
        assert_eq!(planned.batches().collect::<Vec<_>>(), [Batch { len: 1, depth: false }, Batch { len: 1, depth: true }]);
        // `0` pairs them: no pass saved, one more made.
        assert_eq!(planned.legacy_passes, 1);
    }

    /// `[D1, C1, D2, C2]`: `0` makes `[D1], [C1, D2], [C2]`, the lever
    /// `[D1, C1], [D2, C2]`; the run is planned once and counts every clear.
    #[test]
    fn plans_the_whole_run_once() {
        let (d1, c1, d2, c2) =
            (member(1, 1, true, FULL, 0), member(2, 2, false, FULL, 4), member(3, 3, true, FULL, 0), member(4, 4, false, FULL, 4));
        let planned = Run::plan(&[d1, c1, d2, c2], |_| false, ClearNext::Compute);
        assert_eq!(planned.members.len(), 4);
        assert_eq!(planned.legacy_passes, 3);
        let batches: Vec<_> = planned.batches().collect();
        assert_eq!(batches, [Batch { len: 2, depth: true }, Batch { len: 2, depth: true }]);
        assert_eq!(batches.iter().map(|batch| batch.len).sum::<usize>(), 4);
        assert_eq!(planned.legacy_passes - batches.len(), 1);
    }

    #[test]
    fn leaves_the_folding_suffix_to_the_draw() {
        // A color clear the next draw does not bind, then the depth clear it takes.
        let run = [member(1, 1, false, FULL, 4), member(2, 2, true, FULL, 0)];
        let planned = Run::plan(&run, |k| k == 1, ClearNext::Other);
        assert_eq!(planned.members, run[..1]);
        assert_eq!((planned.legacy_passes, planned.dsv_unswallowed, planned.next), (1, true, ClearNext::Draw));
        assert_eq!(planned.batches().collect::<Vec<_>>(), [Batch { len: 1, depth: false }]);
        let planned = Run::plan(&run[..1], |_| false, ClearNext::End);
        assert_eq!((planned.legacy_passes, planned.dsv_unswallowed, planned.next), (1, false, ClearNext::End));
    }

    #[test]
    fn legacy_pairs_a_color_with_the_next_depth() {
        let (c, d) = (member(1, 1, false, FULL, 4), member(2, 2, true, FULL, 0));
        assert_eq!(legacy_passes(&[c, d]), 1);
        assert_eq!(legacy_passes(&[d, c]), 2);
        assert_eq!(legacy_passes(&[c, c, d, c]), 3);
        assert_eq!(legacy_passes(&[c, member(2, 2, true, (8, 8, 1), 0)]), 2);
    }

    #[test]
    fn line_appends_fields() {
        let mut totals = Totals { passes: 4, clears: 9, batched_passes: 3, batched_clears: 8, legacy_passes: 7, dsv_unswallowed: 1, ..Totals::default() };
        totals.next[ClearNext::Compute as usize] = 5;
        totals.next[ClearNext::Draw as usize] = 4;
        assert_eq!(line(Mode::Shadow, &totals),
            "clear_fold_mode=shadow clear_passes=4 clears=9 batched_passes=3 batched_clears=8 legacy_passes_est=7 \
             passes_saved_est=3 dsv_unswallowed=1 clear_next=end:0,draw:4,compute:5,copy:0,barrier:0,discard:0,clear_rects:0,other:0");
    }

    /// Three depth clears in a row are three passes under both modes: no
    /// line, mid-run or after, may claim a saved pass. Crediting the run's
    /// `0` estimate before its passes logged `passes_saved_est=2` at pass 1
    /// and `=1` at pass 2.
    #[test]
    fn dsv_runs_log_no_saved_pass() {
        let run: Vec<_> = (0..3).map(|n| member(n, n as usize, true, FULL, 0)).collect();
        let planned = Run::plan(&run, |_| false, ClearNext::Compute);
        assert_eq!(planned.legacy_passes, 3);
        let mut totals = Totals::default();
        let mut snapshots = Vec::new();
        for _ in 0..6 {
            let mut tally = Totals::of_run(&planned);
            for batch in planned.batches() {
                tally.pass(batch.len, planned.next);
            }
            assert_eq!(tally.passes, 3);
            snapshots.extend(merge(&mut totals, &tally));
        }
        assert_eq!(snapshots.iter().map(|totals| totals.passes).collect::<Vec<_>>(), [3, 6, 9, 18]);
        for snapshot in &snapshots {
            assert_eq!(snapshot.legacy_passes, snapshot.passes);
            assert!(line(Mode::Shadow, snapshot).contains(" passes_saved_est=0 "), "{}", line(Mode::Shadow, snapshot));
        }
    }

    #[test]
    fn merge_logs_when_passes_cross_a_power_of_two() {
        let one = |passes| Totals { passes, ..Totals::default() };
        let mut totals = Totals::default();
        assert_eq!(merge(&mut totals, &one(0)), None);
        assert_eq!(merge(&mut totals, &one(1)).map(|t| t.passes), Some(1));
        assert_eq!(merge(&mut totals, &one(2)).map(|t| t.passes), Some(3));
        assert_eq!(merge(&mut totals, &one(1)).map(|t| t.passes), Some(4));
        assert_eq!(merge(&mut totals, &one(3)), None);
        assert_eq!(merge(&mut totals, &one(1)).map(|t| t.passes), Some(8));
    }

    /// A command stream over a few targets, some sharing a Metal texture or
    /// a guest resource, and the memory they write.
    #[derive(Clone, Debug)]
    enum Op {
        /// Clears target `t` to the value `op index`.
        Clear(usize),
        /// A draw binding these targets; it may read any memory.
        Draw(Vec<usize>),
        /// A dispatch, copy, barrier or discard: reads any memory.
        Other,
    }

    struct Target {
        member: ClearMember,
        /// The memory it writes (an aliasing class).
        cell: usize,
    }

    /// Tiny deterministic generator (xorshift).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn targets(rng: &mut Rng) -> Vec<Target> {
        let extents = [FULL, (960, 540, 1), (1920, 1080, 4)];
        let count = 6 + rng.below(8);
        let mut out: Vec<Target> = Vec::new();
        for n in 0..count {
            let depth = rng.below(4) == 0;
            let mut member = member(100 + n as u64, n, depth, extents[rng.below(extents.len())], [4, 8, 16, 64][rng.below(4)]);
            member.key = 500 + n;
            member.representable = rng.below(8) != 0;
            let mut cell = n;
            // Some share a Metal texture with an earlier target (another
            // resource on it), some a guest resource (a view of it), some
            // a texture cache key: all three share its memory.
            if n > 0 && rng.below(4) == 0 {
                let other = &out[rng.below(n)];
                match rng.below(3) {
                    0 => member.plane.texture = other.member.plane.texture,
                    1 => member.plane.resource = other.member.plane.resource,
                    _ => member.key = other.member.key,
                }
                member.depth = other.member.depth;
                member.extent = other.member.extent;
                member.color_bytes = other.member.color_bytes;
                member.representable = other.member.representable;
                cell = other.cell;
            }
            out.push(Target { member, cell });
        }
        out
    }

    /// A legal guest stream: a clear of a target whose memory another
    /// resource of the same clear run wrote follows an aliasing barrier.
    fn stream(rng: &mut Rng, targets: &[Target], len: usize) -> Vec<Op> {
        let mut ops = Vec::new();
        let mut run: Vec<usize> = Vec::new();
        while ops.len() < len {
            match rng.below(10) {
                0..=5 => {
                    let t = rng.below(targets.len());
                    let aliased = run.iter().any(|&o| targets[o].cell == targets[t].cell
                        && targets[o].member.plane.resource != targets[t].member.plane.resource);
                    if aliased {
                        ops.push(Op::Other);
                        run.clear();
                    }
                    run.push(t);
                    ops.push(Op::Clear(t));
                }
                6..=8 => {
                    let mut bound: Vec<usize> = (0..1 + rng.below(3)).map(|_| rng.below(targets.len())).collect();
                    bound.sort_unstable();
                    bound.dedup();
                    ops.push(Op::Draw(bound));
                    run.clear();
                }
                _ => {
                    ops.push(Op::Other);
                    run.clear();
                }
            }
        }
        ops
    }

    /// The model of `fold_clear_prefix`: the clears `ops[k..]` up to the
    /// next op fold if it is a draw binding every one at the size of its
    /// first target.
    fn folds(ops: &[Op], targets: &[Target], k: usize) -> bool {
        let end = k + ops[k..].iter().take_while(|op| matches!(op, Op::Clear(_))).count();
        let Some(Op::Draw(bound)) = ops.get(end) else { return false };
        let size = bound.first().map(|&t| targets[t].member.extent);
        end > k && ops[k..end].iter().all(|op| {
            let Op::Clear(t) = op else { unreachable!() };
            bound.contains(t) && Some(targets[*t].member.extent) == size
        })
    }

    type Memory = BTreeMap<usize, usize>;

    /// Runs `ops` as the encoder with the lever does. Returns the memory
    /// every non-clear op sees, and at the end.
    fn encode(ops: &[Op], targets: &[Target]) -> (Vec<Memory>, Memory, usize) {
        let mut memory = Memory::new();
        let mut seen = Vec::new();
        let mut passes = 0;
        let mut i = 0;
        while i < ops.len() {
            match &ops[i] {
                Op::Clear(_) if folds(ops, targets, i) => {
                    // The draw pass's loadAction=Clear: before the draw reads.
                    while let Op::Clear(t) = &ops[i] {
                        memory.insert(targets[*t].cell, i);
                        i += 1;
                    }
                }
                Op::Clear(_) => {
                    let mut run: Vec<ClearMember> = ops[i..].iter().map_while(|op| match op {
                        Op::Clear(t) => Some(targets[*t].member),
                        _ => None,
                    }).collect();
                    let planned = Run::plan(&run, |k| folds(ops, targets, i + k), ClearNext::Other);
                    assert!(!planned.members.is_empty());
                    // No member is one the draw after would fold.
                    for k in 1..planned.members.len() {
                        assert!(!folds(ops, targets, i + k), "run took a folding clear at {}", i + k);
                    }
                    for batch in planned.batches() {
                        let members = &run[..batch.len];
                        // Pass rules.
                        assert!(members.iter().all(|m| m.extent == members[0].extent));
                        assert!(members.iter().filter(|m| m.depth).count() <= 1);
                        assert!(members.iter().filter(|m| !m.depth).count() <= MAX_COLORS);
                        assert_eq!(batch.depth, members.iter().any(|m| m.depth));
                        assert!(members.len() == 1 || members.iter().map(|m| m.color_bytes).sum::<u32>() <= COLOR_BYTES_CAP);
                        assert!(members.len() == 1 || members.iter().all(|m| m.representable));
                        let distinct = |f: fn(&ClearMember) -> u64| members.iter().map(f).collect::<BTreeSet<_>>().len() == members.len();
                        assert!(distinct(|m| m.plane.texture) && distinct(|m| m.plane.resource as u64) && distinct(|m| m.key as u64));
                        // One pass writes all at once: apply in reverse to
                        // catch any order the batch would depend on.
                        for k in (0..batch.len).rev() {
                            let Op::Clear(t) = &ops[i + k] else { unreachable!() };
                            let previous = memory.insert(targets[*t].cell, i + k);
                            if let Some(previous) = previous {
                                assert!(previous < i || previous >= i + batch.len, "two members of one pass share memory");
                            }
                        }
                        passes += 1;
                        i += batch.len;
                        run.drain(..batch.len);
                    }
                }
                Op::Draw(_) | Op::Other => {
                    seen.push(memory.clone());
                    i += 1;
                }
            }
        }
        (seen, memory, passes)
    }

    fn sequential(ops: &[Op], targets: &[Target]) -> (Vec<Memory>, Memory) {
        let mut memory = Memory::new();
        let mut seen = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            match op {
                Op::Clear(t) => { memory.insert(targets[*t].cell, i); }
                _ => seen.push(memory.clone()),
            }
        }
        (seen, memory)
    }

    fn legacy_count(ops: &[Op], targets: &[Target]) -> usize {
        let mut passes = 0;
        let mut i = 0;
        while i < ops.len() {
            if let Op::Clear(_) = ops[i] {
                if folds(ops, targets, i) {
                    while matches!(ops[i], Op::Clear(_)) { i += 1; }
                    continue;
                }
                let run: Vec<ClearMember> = ops[i..].iter().map_while(|op| match op {
                    Op::Clear(t) => Some(targets[*t].member),
                    _ => None,
                }).collect();
                i += 1 + usize::from(legacy_passes(&run[..run.len().min(2)]) == 1 && run.len() >= 2);
                passes += 1;
            } else {
                i += 1;
            }
        }
        passes
    }

    /// Every clear is folded into the draw right after it or written by a
    /// standalone pass before the next op that is not a clear: what every
    /// draw, dispatch, copy, barrier and the end of the stream see equals
    /// the sequential stream, with each pass's clears applied in any order.
    #[test]
    fn random_streams_equal_the_sequential_stream() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let (mut batched, mut legacy) = (0, 0);
        for round in 0..3000 {
            let targets = targets(&mut rng);
            let len = if round % 100 == 0 { 5000 } else { 8 + rng.below(64) };
            let ops = stream(&mut rng, &targets, len);
            let (seen, end, passes) = encode(&ops, &targets);
            let (expected_seen, expected_end) = sequential(&ops, &targets);
            assert_eq!(seen, expected_seen, "round {round}: an op saw other memory");
            assert_eq!(end, expected_end, "round {round}: final memory differs");
            batched += passes;
            legacy += legacy_count(&ops, &targets);
        }
        assert!(batched < legacy, "batching saved no pass: {batched} vs {legacy}");
    }

    /// The rule that two members share no target is what keeps the
    /// result exact: without it the reverse application differs.
    #[test]
    fn shared_targets_would_break_the_order() {
        let targets = [
            Target { member: member(1, 1, false, FULL, 4), cell: 0 },
            Target { member: member(1, 2, false, FULL, 4), cell: 0 },
        ];
        let ops = [Op::Clear(0), Op::Clear(1), Op::Other];
        let run = [targets[0].member, targets[1].member];
        assert_eq!(batch_len(&run), 1);
        let (seen, end, passes) = encode(&ops, &targets);
        assert_eq!((seen, end, passes), {
            let (seen, end) = sequential(&ops, &targets);
            (seen, end, 2)
        });
    }

    #[test]
    fn interrupted_run_tally_is_discarded_while_complete_publishes() {
        let members = [
            member(1, 1, true, FULL, 0),
            member(2, 2, true, FULL, 0),
            member(3, 3, true, FULL, 0),
        ];
        let run = Run::plan(&members, |_| false, ClearNext::Compute);
        let mut partial = RunTally::new(Mode::On, &run);
        partial.note_pass(1, ClearNext::Compute);
        assert!(partial.completed_totals().is_none(), "1 of 3 clears must not publish");
        let mut local = Totals::ZERO;
        if let Some(t) = partial.completed_totals() {
            merge(&mut local, t);
        }
        drop(partial);
        assert_eq!(local.passes, 0);
        assert_eq!(local.legacy_passes, 0);

        let mut complete = RunTally::new(Mode::On, &run);
        for _ in 0..3 {
            complete.note_pass(1, ClearNext::Compute);
        }
        let published = *complete.completed_totals().expect("3 of 3 clears must publish");
        assert_eq!(published.passes, 3);
        assert_eq!(published.legacy_passes, 3);
        assert_eq!(published.clears, 3);
        let snap = merge(&mut local, &published).expect("first completed run emits snapshot");
        assert_eq!(snap.legacy_passes.saturating_sub(snap.passes), 0);
        drop(complete);
    }
}
