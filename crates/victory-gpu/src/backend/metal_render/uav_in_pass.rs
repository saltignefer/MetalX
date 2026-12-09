//! `VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS=1|shadow` (off by default): a
//! read-only run of identical attachments ([`super::merge_plan`]) also
//! crosses a guest barrier that names one of its attachments, when the
//! barrier names resources (no aliasing barrier, list join or console sync).
//!
//! Why: the run's crossing rule (`crosses`) refuses every barrier naming an
//! attachment (`tbdr_blocked_reason=attachment_barrier`), so the pass ends
//! (`RenderNext.UavBarrier`) and reopens on the same targets
//! (`SameAttachments`), storing and loading every attachment plane.
//!
//! What keeps a crossing sound:
//! - Every draw of the run writes nothing but its attachments
//!   (`BarrierMerge::ReadOnly`), so the barrier orders no store of the run
//!   against a later draw of it. The planner hoists one barrier before the
//!   run and keeps one after it, so work before and after stays ordered.
//! - Color: every draw of the run binds the same subresource as a render
//!   target, which D3D12 keeps in `RENDER_TARGET` at each of them, a state
//!   no shader may read. A barrier naming the resource can transition only
//!   another subresource, which no draw of the run renders to, or round-trip
//!   this one with nothing between.
//! - Depth: a transition of the attachment between a draw that writes it
//!   and one that samples it, in either order, is what the run's
//!   depth-write/read rule already refuses (`MergeBlock::DepthWriteRead`,
//!   from the conservative `samples_attachment`), barriers or not. Stencil
//!   counts as a write; a draw that writes stencil and samples read-only
//!   depth is a pass of its own in the base encoding already, so only a
//!   second draw that writes or samples ends its run.
//! - A barrier that names no resource in particular, alone or batched with
//!   named ones ([`BarrierScope::named_only`]: an aliasing barrier, a UAV
//!   barrier without a resource) may stand for any memory: an attachment's
//!   may become another resource a later draw reads. It still ends the run.
//! - A lifted run stays inside one command list, head to last draw: the
//!   hoisted barrier and the one kept after the run never pass a draw of
//!   another list, and draws of a later list start from the list's default
//!   dynamic state (the encoder also resets stencil reference and blend
//!   color a draw leaves unset).
//! - The hoisted barrier unfolds the clears right before the head: a run
//!   that saves no pass net of the passes they take alone is not lifted.
//! - Only without `VICTORY_METAL_SAME_ATTACH_MERGE` writer runs, and only
//!   under the depth-checked read-only rule (`TBDR_MERGE_INDIRECT=2|3`,
//!   `3` the default).
//!
//! `shadow` plans the submission's order as before and plans it again with
//! the lever on a scratch copy, counting what `1` would save. Both modes
//! check every run that crosses such a barrier against [`reference_sound`]
//! and its place in the scratch order against [`reference_placement`],
//! written apart from the planner from the ops themselves; with `1` the
//! real plan lifts only the runs that pass (`approved`), each of them
//! alone: a failure counts `mismatch` and leaves that run to the base rule.
//! An op outside the lifted runs that the scratch order moved lifts none,
//! and so does a real plan whose lifted runs are not exactly the approved
//! ones ([`LiveRuns`]).
//!
//! TLA+ model, mutations and verdicts: `scripts/formal/tbdr_uav_color_diet/`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::metal_clear_batch::{ClearMember, ClearNext, Run, legacy_passes};
use super::super::metal_submit_plan::BarrierScope;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) enum Mode {
    Off,
    /// Plans a scratch copy with the lever and counts it; the order stays.
    Shadow,
    On,
}

pub(in crate::backend) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

pub(in crate::backend) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS").ok().as_deref());
        tracing::info!(?mode, "Metal read-only passes cross guest barriers naming their attachments (VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS)");
        mode
    })
}

/// Whether the lever may cross `scope`, a barrier the base rule refuses
/// because it names an attachment of the run: it names its resources and
/// nothing else.
pub(in crate::backend) fn lifts(scope: &BarrierScope) -> bool {
    scope.named_only()
}

/// The barrier gaps of a merged run as the planner sees them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::backend) struct Gaps {
    /// Gaps the base rule would not cross: each saves one pass.
    pub(in crate::backend) lifted: u64,
    /// Barriers only the lever crosses.
    pub(in crate::backend) barriers: u64,
    /// The run has a lifted gap and spans a command-list boundary.
    pub(in crate::backend) crosses_list: bool,
    /// The run's first gap is one the base rule crosses: the base plan
    /// hoists a barrier before the head too.
    pub(in crate::backend) base_first: bool,
}

/// Scans a merged `run` (op indices in planned order, its barriers
/// included); `list_of(op)`: the command list of an op.
pub(in crate::backend) fn scan_gaps(run: &[usize], is_barrier: impl Fn(usize) -> bool,
    base_crosses: impl Fn(usize) -> bool, list_of: impl Fn(usize) -> usize) -> Gaps {
    let mut gaps = Gaps::default();
    let head_list = run.first().map(|&head| list_of(head));
    let mut one_list = true;
    let (mut lifted_in_gap, mut in_gap, mut first_gap) = (0u64, false, true);
    for &op in run {
        // The hoisted barrier lands before the head, so every op from the
        // head on must share its list, not only those of a lifted gap.
        one_list &= Some(list_of(op)) == head_list;
        if is_barrier(op) {
            lifted_in_gap += u64::from(!base_crosses(op));
            in_gap = true;
            continue;
        }
        if in_gap {
            if lifted_in_gap != 0 {
                gaps.lifted += 1;
                gaps.barriers += lifted_in_gap;
            } else if first_gap {
                gaps.base_first = true;
            }
            first_gap = false;
        }
        (lifted_in_gap, in_gap) = (0, false);
    }
    gaps.barriers += lifted_in_gap;
    gaps.crosses_list = gaps.lifted != 0 && !one_list;
    gaps
}

/// One op of a run, as [`reference_sound`] sees it: facts read from the op
/// itself, not from the planner's summaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) enum RunOp {
    Draw {
        /// Its command list in the submission.
        list: usize,
        /// It binds the head's attachments.
        same_targets: bool,
        /// It writes no memory and no image.
        read_only: bool,
        /// It writes depth or stencil of its depth-stencil attachment.
        writes_depth: bool,
        /// It may sample its depth-stencil attachment (conservative).
        samples_attachment: bool,
    },
    Barrier {
        list: usize,
        /// It names resources and nothing else.
        named_only: bool,
        /// It may order an attachment of the head.
        names_attachment: bool,
    },
    Other,
}

/// Whether a run of draws and barriers may share one pass once its barriers
/// leave it: draws and barriers only, every draw of the head's attachments
/// writing only them; a barrier ordering an attachment only if it names
/// its resources and nothing else, and then every op of the run in one
/// command list; and no draw that may sample the depth-stencil
/// attachment in one pass with another draw that writes it (Metal forbids
/// it in either order; a draw that writes stencil and samples depth alone
/// is the base encoding's own pass). Written apart from the planner's rule.
pub(in crate::backend) fn reference_sound(run: impl IntoIterator<Item = RunOp>) -> bool {
    let (mut writers, mut samplers, mut both) = (0u64, 0u64, 0u64);
    let mut first_list = None;
    // A barrier orders an attachment; an op is of another list than the first.
    let (mut orders, mut mixed) = (false, false);
    for op in run {
        let list = match op {
            RunOp::Other | RunOp::Barrier { named_only: false, names_attachment: true, .. } => return false,
            RunOp::Barrier { list, names_attachment, .. } => {
                orders |= names_attachment;
                list
            }
            RunOp::Draw { list, same_targets, read_only, writes_depth, samples_attachment } => {
                if !same_targets || !read_only {
                    return false;
                }
                writers += u64::from(writes_depth);
                samplers += u64::from(samples_attachment);
                both += u64::from(writes_depth && samples_attachment);
                // Pairs of two draws, one writing and the other sampling.
                if writers * samplers > both {
                    return false;
                }
                list
            }
        };
        mixed |= *first_list.get_or_insert(list) != list;
    }
    !(orders && mixed)
}

/// Whether `segment`, the planned ops that replace `run` (old order, its
/// barriers included), is one barrier of the run, the run's other ops in
/// their old order, and the same barrier again.
pub(in crate::backend) fn reference_placement(run: &[usize], segment: &[usize], is_barrier: impl Fn(usize) -> bool) -> bool {
    let (Some(&first), Some(&last)) = (segment.first(), segment.last()) else { return false };
    segment.len() >= 2 && first == last && is_barrier(first) && run.contains(&first)
        && segment[1..segment.len() - 1].iter().copied().eq(run.iter().copied().filter(|&op| !is_barrier(op)))
}

/// One submission's counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::backend) struct Tally {
    /// Runs lifted (or, with `shadow`, that would be).
    pub(in crate::backend) runs: u64,
    /// Passes the lever saves: one per gap only it crosses, less a clear
    /// the hoisted barrier unfolds.
    pub(in crate::backend) encoders_saved: u64,
    pub(in crate::backend) barriers_crossed: u64,
    /// Modelled attachment store plus load bytes of those passes.
    pub(in crate::backend) bytes: u64,
    /// Runs [`reference_sound`] or [`reference_placement`] rejects, or real
    /// plans that left the scratch plan's runs (the base order is kept).
    pub(in crate::backend) mismatch: u64,
    /// Crossings the lever still refuses: a barrier naming an attachment
    /// and no resource in particular.
    pub(in crate::backend) kept_whole: u64,
    /// Runs not lifted: a lifted gap spans a command-list boundary.
    pub(in crate::backend) kept_list: u64,
    /// Runs not lifted: the barrier hoisted before the head unfolds a clear,
    /// so the run saves no pass.
    pub(in crate::backend) kept_clear: u64,
}

impl Tally {
    pub(in crate::backend) fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Nothing lifted after all: the counts of lifted runs go.
    pub(in crate::backend) fn drop_savings(&mut self) {
        (self.runs, self.encoders_saved, self.barriers_crossed, self.bytes) = (0, 0, 0, 0);
    }

    /// Counts one merged run headed by a draw whose attachments move
    /// `pass_bytes` per load or store; `unfolded`: the passes the clears
    /// right before the head add once a barrier parts them from its pass
    /// ([`unfolded_clear_passes`]). Whether the lever may lift it: the
    /// planner's rule and `reference`.
    pub(in crate::backend) fn run(&mut self, gaps: Gaps, unfolded: u64, pass_bytes: u64,
        reference: impl FnOnce() -> bool) -> bool {
        if gaps.lifted == 0 {
            return false;
        }
        if gaps.crosses_list {
            self.kept_list += 1;
            return false;
        }
        // The base plan hoists a barrier before the head too: no new pass.
        let unfolded = if gaps.base_first { 0 } else { unfolded };
        let Some(saved) = gaps.lifted.checked_sub(unfolded).filter(|&saved| saved != 0) else {
            self.kept_clear += 1;
            return false;
        };
        if !reference() {
            self.mismatch += 1;
            return false;
        }
        self.runs += 1;
        self.encoders_saved += saved;
        self.barriers_crossed += gaps.barriers;
        self.bytes += saved * 2 * pass_bytes;
        true
    }
}

const FIELDS: usize = 9;

struct Totals([AtomicU64; FIELDS]);

static TOTALS: Totals = Totals([const { AtomicU64::new(0) }; FIELDS]);

/// Adds one submission's counts, and logs the totals when submissions with
/// counts, saved passes or mismatches cross a power of two.
pub(in crate::backend) fn note(mode: Mode, tally: Tally) {
    if tally.is_empty() {
        return;
    }
    let fields = [1, tally.runs, tally.encoders_saved, tally.barriers_crossed, tally.bytes, tally.mismatch,
        tally.kept_whole, tally.kept_list, tally.kept_clear];
    let mut after = [0u64; FIELDS];
    for ((total, add), out) in TOTALS.0.iter().zip(fields).zip(&mut after) {
        *out = total.fetch_add(add, Ordering::Relaxed) + add;
    }
    let crossed = |i: usize| super::crossed_power_of_two(after[i] - fields[i], after[i]);
    if tally.mismatch != 0 {
        tracing::warn!(mismatch = tally.mismatch, "[vm-tbdr-uav-in-pass] a crossed run failed the reference check; the base rule plans it");
    }
    if crossed(0) || crossed(2) || crossed(5) {
        tracing::info!("[vm-tbdr-uav-in-pass] {}", line(mode, &after));
    }
}

/// Passes the barrier hoisted before a head adds: `clears`, the clears
/// right before it in op order, each standalone once the barrier parts them
/// from the head, against the base plan where only the first `standalone`
/// of them are and the rest fold into the head's pass. `batched`:
/// `VICTORY_METAL_FOLD_CLEAR_PASS=1` batches standalone clears; otherwise
/// each takes a pass, a color clear with a depth clear right after it.
pub(in crate::backend) fn unfolded_clear_passes(clears: &[ClearMember], standalone: usize, batched: bool) -> u64 {
    let passes = |members: &[ClearMember]| if batched {
        Run::plan(members, |_| false, ClearNext::Barrier).batches().count()
    } else {
        legacy_passes(members)
    };
    let base = passes(&clears[..standalone.min(clears.len())]);
    u64::try_from(passes(clears).saturating_sub(base)).unwrap_or(u64::MAX)
}

/// The real plan's runs against the heads the scratch plan approved: each
/// approved head must head a run of the real plan, of its approved length.
pub(in crate::backend) struct LiveRuns {
    approved: usize,
    matched: usize,
    diverged: bool,
}

impl LiveRuns {
    pub(in crate::backend) fn new(approved: &[u32]) -> Self {
        Self { approved: approved.iter().filter(|&&len| len != 0).count(), matched: 0, diverged: false }
    }

    /// A run of the real plan: `head`, its `len` ops (barriers included).
    pub(in crate::backend) fn run(&mut self, approved: &[u32], head: usize, len: usize) {
        match approved.get(head) {
            Some(&want) if want != 0 && want as usize == len => self.matched += 1,
            Some(&want) if want != 0 => self.diverged = true,
            _ => {}
        }
    }

    /// Whether the real plan left the approved runs: one of a different
    /// length, or an approved head absorbed or never heading a run.
    pub(in crate::backend) fn diverged(&self) -> bool {
        self.diverged || self.matched != self.approved
    }
}

/// Settles the scratch plan's `approved` runs before the real plan, alike in
/// both modes: `diverged(approved)` plans the order crossing named barriers
/// for those heads alone and checks it with [`LiveRuns`]. A plan that left
/// them lifts nothing and counts a mismatch. Only `1` keeps the approvals;
/// without them the real plan is the base one, as with the lever off.
pub(in crate::backend) fn settle(mode: Mode, tally: &mut Tally, approved: &mut Vec<u32>,
    diverged: impl FnOnce(&[u32]) -> bool) {
    if tally.runs != 0 && diverged(approved) {
        tally.mismatch += 1;
        tally.drop_savings();
        approved.clear();
    }
    if mode != Mode::On || tally.runs == 0 {
        approved.clear();
    }
}

fn line(mode: Mode, t: &[u64; FIELDS]) -> String {
    format!("mode={} submissions={} runs={} encoders_saved={} barriers_crossed={} saved_mb={:.1} mismatch={} kept_whole={} kept_list={} kept_clear={}",
        match mode { Mode::Off => "0", Mode::Shadow => "shadow", Mode::On => "1" },
        t[0], t[1], t[2], t[3], t[4] as f64 / (1024.0 * 1024.0), t[5], t[6], t[7], t[8])
}

/// The rules [`plan`] reads, each of op indices of the submission.
pub(in crate::backend) struct Rules<IsBarrier, Crosses, BaseCrosses, ListOf, Unfolds, Bytes> {
    pub(in crate::backend) is_barrier: IsBarrier,
    /// `crosses(head, barrier)`: the lever's crossing rule.
    pub(in crate::backend) crosses: Crosses,
    /// The base rule's.
    pub(in crate::backend) base_crosses: BaseCrosses,
    /// The command list of an op.
    pub(in crate::backend) list_of: ListOf,
    /// Passes the clears right before `head` add once a barrier parts them
    /// from its pass ([`unfolded_clear_passes`]).
    pub(in crate::backend) unfolded_passes: Unfolds,
    /// Load or store bytes of one pass of a head's attachments.
    pub(in crate::backend) pass_bytes: Bytes,
}

/// Plans `order` with the lever into `scratch` and counts what it saves.
/// `joins(a, b, prior)`: whether `b` joins the run `a` heads after the
/// run's draws summarized by `prior` (`record` adds one); `run_op`: an op
/// of the run as [`reference_sound`] sees it. `approved[head]` (sized to
/// the submission) gets the length of each run the lever may lift; a real
/// plan crossing named barriers for those heads alone plans them as here.
pub(in crate::backend) fn plan<S: Default>(
    order: &[usize],
    joins: impl Fn(usize, usize, &S) -> bool,
    record: impl FnMut(&mut S, usize),
    rules: Rules<impl Fn(usize) -> bool, impl Fn(usize, usize) -> bool, impl Fn(usize, usize) -> bool,
        impl Fn(usize) -> usize, impl Fn(usize) -> u64, impl Fn(usize) -> u64>,
    run_op: impl FnMut(usize, usize) -> RunOp,
    scratch: &mut Vec<usize>,
    approved: &mut [u32],
) -> Tally {
    // Each enclosed run: (start, end) in `order`.
    let mut runs = Vec::new();
    scratch.clear();
    let base = order.as_ptr() as usize;
    super::super::metal_submit_plan::enclose_readonly_draws_refusing_into(order, &rules.is_barrier, joins, record, &rules.crosses,
        |_, _, _, run| {
            let start = (run.as_ptr() as usize - base) / std::mem::size_of::<usize>();
            runs.push((start, start + run.len()));
        }, |_| {}, |_, _, _| {}, scratch);
    let tally = count(order, &runs, scratch, &rules, run_op, approved);
    scratch.clear();
    tally
}

/// Counts the scratch order `scratch` (empty: no run) that replaced `runs`
/// of `order`, approving the runs the lever may lift ([`plan`]). Any op
/// outside the lifted runs out of place, before a run lifted or not or
/// after the last, lifts none.
fn count<IsBarrier: Fn(usize) -> bool, Crosses, BaseCrosses: Fn(usize, usize) -> bool, ListOf: Fn(usize) -> usize,
    Unfolds: Fn(usize) -> u64, Bytes: Fn(usize) -> u64>(
    order: &[usize],
    runs: &[(usize, usize)],
    scratch: &[usize],
    rules: &Rules<IsBarrier, Crosses, BaseCrosses, ListOf, Unfolds, Bytes>,
    mut run_op: impl FnMut(usize, usize) -> RunOp,
    approved: &mut [u32],
) -> Tally {
    let Rules { is_barrier, base_crosses, list_of, unfolded_passes, pass_bytes, .. } = rules;
    let mut tally = Tally::default();
    // Walk the scratch order against `order`: ops outside runs in place,
    // each run replaced by its segment.
    let (mut at, mut from) = (0, 0);
    let mut in_place = true;
    for &(start, end) in runs {
        let run = &order[start..end];
        let head = run[0];
        let before = start - from;
        in_place &= scratch.get(at..at + before) == Some(&order[from..start]);
        at += before;
        let len = run.iter().filter(|&&op| !is_barrier(op)).count() + 2;
        let segment = scratch.get(at..at + len).unwrap_or_default();
        at += len;
        from = end;
        let placed = reference_placement(run, segment, is_barrier);
        let gaps = scan_gaps(run, is_barrier, |barrier| base_crosses(head, barrier), list_of);
        let lifted = tally.run(gaps, unfolded_passes(head), pass_bytes(head), || {
            placed && reference_sound(run.iter().map(|&op| run_op(head, op)))
        });
        if lifted && let Some(slot) = approved.get_mut(head) {
            *slot = u32::try_from(run.len()).unwrap_or(0);
        }
        // A run left to the base rule is outside the lifted runs too.
        in_place &= lifted || placed;
    }
    if !runs.is_empty() && !(in_place && scratch.get(at..) == Some(&order[from..])) {
        // An op outside every lifted run moved: lift nothing.
        tally.mismatch += 1;
        approved.fill(0);
        tally.drop_savings();
    }
    tally
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::metal_submit_plan::BarrierTarget;

    fn draw(read_only: bool, writes_depth: bool, samples_attachment: bool) -> RunOp {
        RunOp::Draw { list: 0, same_targets: true, read_only, writes_depth, samples_attachment }
    }

    const NAMED: RunOp = RunOp::Barrier { list: 0, named_only: true, names_attachment: true };

    #[test]
    fn parses_switch() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some(" shadow ")), Mode::Shadow);
        assert_eq!(parse(Some("2")), Mode::Off);
    }

    #[test]
    fn lifts_named_only_barriers() {
        assert!(lifts(&BarrierScope::of([BarrierTarget::Resource(3)])));
        assert!(lifts(&BarrierScope::of([BarrierTarget::Resource(3), BarrierTarget::Resource(4)])));
        // A UAV barrier without a resource batched with a named one (Astra P2).
        assert!(!lifts(&BarrierScope::of([BarrierTarget::Resource(3), BarrierTarget::AnyUav])));
        let mut joined = BarrierScope::of([BarrierTarget::Resource(3)]);
        joined.join(&BarrierScope::of([BarrierTarget::AnyUav]));
        assert!(!lifts(&joined));
        assert!(!lifts(&BarrierScope::all()));
        assert!(!lifts(&BarrierScope::of([BarrierTarget::Resource(3), BarrierTarget::Any])));
        assert!(!lifts(&BarrierScope::of((0..65).map(BarrierTarget::Resource))));
    }

    #[test]
    fn scans_gaps() {
        // draws 0, 3, 6; barriers 1, 2 (gap one) and 4, 5 (gap two).
        let barrier = |op: usize| matches!(op, 1 | 2 | 4 | 5);
        let one_list = |_: usize| 0;
        let run = [0, 1, 2, 3, 4, 5, 6];
        assert_eq!(scan_gaps(&run, barrier, |op| op != 2, one_list),
            Gaps { lifted: 1, barriers: 1, crosses_list: false, base_first: false });
        assert_eq!(scan_gaps(&run, barrier, |op| op == 4, one_list),
            Gaps { lifted: 2, barriers: 3, crosses_list: false, base_first: false });
        assert_eq!(scan_gaps(&run, barrier, |op| op != 4, one_list),
            Gaps { lifted: 1, barriers: 1, crosses_list: false, base_first: true });
        assert_eq!(scan_gaps(&[0, 1, 2, 3], barrier, |_| true, one_list), Gaps { base_first: true, ..Gaps::default() });
        // A lifted gap whose draw after it opens list 1, or whose barrier does.
        assert!(scan_gaps(&run, barrier, |op| op != 2, |op| usize::from(op >= 3)).crosses_list);
        assert!(scan_gaps(&run, barrier, |op| op != 2, |op| usize::from(op >= 2)).crosses_list);
        // A list boundary in a gap only the base rule crosses: the barrier
        // hoisted before the head would still leave list 1 (Astra P2 #2).
        assert!(scan_gaps(&run, barrier, |op| op != 5, |op| usize::from(op >= 3)).crosses_list);
        // No lifted gap: the base rule's reach, lists or not.
        assert!(!scan_gaps(&run, barrier, |_| true, |op| usize::from(op >= 3)).crosses_list);
    }

    #[test]
    fn reference_refuses_hazards() {
        let whole = RunOp::Barrier { list: 0, named_only: false, names_attachment: true };
        let unnamed = RunOp::Barrier { list: 0, named_only: false, names_attachment: false };
        assert!(reference_sound([draw(true, true, false), NAMED, draw(true, true, false)]));
        assert!(reference_sound([draw(true, false, true), NAMED, draw(true, false, true)]));
        assert!(!reference_sound([draw(true, true, false), NAMED, draw(true, false, true)]));
        assert!(!reference_sound([draw(true, false, true), NAMED, draw(true, true, false)]));
        assert!(!reference_sound([draw(true, false, false), NAMED, draw(false, false, false)]));
        assert!(!reference_sound([draw(true, false, false), whole, draw(true, false, false)]));
        assert!(reference_sound([draw(true, false, false), unnamed, draw(true, false, false)]));
        assert!(!reference_sound([draw(true, false, false), RunOp::Other, draw(true, false, false)]));
        assert!(!reference_sound([draw(true, false, false), NAMED,
            RunOp::Draw { list: 0, same_targets: false, read_only: true, writes_depth: false, samples_attachment: false }]));
    }

    /// A draw that writes stencil and samples read-only depth is its own
    /// base pass: plain draws may join it, writers or samplers may not
    /// (Astra P2, the planner's rule).
    #[test]
    fn reference_takes_a_stencil_writer_sampling_depth_alone() {
        let both = draw(true, true, true);
        assert!(reference_sound([both, NAMED, draw(true, false, false)]));
        assert!(reference_sound([draw(true, false, false), NAMED, both]));
        assert!(!reference_sound([both, NAMED, both]));
        assert!(!reference_sound([both, NAMED, draw(true, false, true)]));
        assert!(!reference_sound([draw(true, true, false), NAMED, both]));
    }

    /// Astra P1: list 0 sets stencil reference 7, list 1 draws with the
    /// default behind a barrier naming the attachment. The run may not cross.
    #[test]
    fn reference_keeps_lifted_gaps_inside_a_list() {
        let at = |list| RunOp::Draw { list, same_targets: true, read_only: true, writes_depth: false, samples_attachment: false };
        let named = |list| RunOp::Barrier { list, named_only: true, names_attachment: true };
        let base = |list| RunOp::Barrier { list, named_only: true, names_attachment: false };
        assert!(reference_sound([at(0), named(0), at(0)]));
        assert!(!reference_sound([at(0), named(0), at(1)]));
        assert!(!reference_sound([at(0), named(1), at(1)]));
        assert!(!reference_sound([at(1), base(1), named(0), at(1)]));
        // Astra P2 #2: D0 | D1 B D2, the boundary before the lifted gap.
        assert!(!reference_sound([at(0), at(1), named(1), at(1)]));
        assert!(!reference_sound([at(0), base(0), at(1), named(1), at(1)]));
        // A run with no barrier naming an attachment keeps its old reach.
        assert!(reference_sound([at(0), base(0), at(1)]));
    }

    #[test]
    fn placement_is_one_barrier_around_the_draws() {
        let barrier = |op: usize| matches!(op, 1 | 2);
        assert!(reference_placement(&[0, 1, 2, 3], &[1, 0, 3, 1], barrier));
        assert!(reference_placement(&[0, 1, 2, 3], &[2, 0, 3, 2], barrier));
        assert!(!reference_placement(&[0, 1, 2, 3], &[1, 0, 3, 2], barrier));
        assert!(!reference_placement(&[0, 1, 2, 3], &[1, 3, 0, 1], barrier));
        assert!(!reference_placement(&[0, 1, 2, 3], &[1, 0, 1], barrier));
        assert!(!reference_placement(&[0, 1, 2, 3], &[0, 1, 3, 0], barrier));
        assert!(!reference_placement(&[0, 1, 3], &[9, 0, 3, 9], |op| matches!(op, 1 | 9)));
    }

    #[test]
    fn tally_counts_bytes_mismatch_and_kept_runs() {
        let mut tally = Tally::default();
        let gap = Gaps { lifted: 1, barriers: 1, ..Gaps::default() };
        assert!(tally.run(gap, 0, 10, || true));
        assert!(!tally.run(gap, 0, 10, || false));
        assert!(!tally.run(Gaps::default(), 0, 10, || unreachable!()));
        assert!(!tally.run(Gaps { crosses_list: true, ..gap }, 0, 10, || unreachable!()));
        // Astra P2: ClearRtv(A) Draw(A) Barrier(A) Draw(A) keeps two passes.
        assert!(!tally.run(gap, 1, 10, || unreachable!()));
        // The base plan unfolds that clear anyway; two lifted gaps net one.
        assert!(tally.run(Gaps { base_first: true, ..gap }, 1, 10, || true));
        assert!(tally.run(Gaps { lifted: 2, barriers: 2, ..gap }, 1, 10, || true));
        // Astra P2 #5: three clears unfolded against two lifted gaps.
        assert!(!tally.run(Gaps { lifted: 2, barriers: 2, ..gap }, 3, 10, || unreachable!()));
        assert_eq!(tally, Tally { runs: 3, encoders_saved: 3, barriers_crossed: 4, bytes: 60, mismatch: 1, kept_list: 1,
            kept_clear: 2, ..Tally::default() });
    }

    /// Ops of a synthetic submission.
    #[derive(Clone, Copy)]
    enum Op {
        /// Writes depth (or stencil), may sample it, command list.
        Draw(bool, bool, usize),
        /// Names the attachment, names any resource, command list.
        Barrier(bool, bool, usize),
        Copy,
        /// A clear of the draws' attachment.
        Clear,
    }

    fn plan_ops(ops: &[Op]) -> (Tally, Vec<u32>) {
        plan_ops_seen(ops, |_| false)
    }

    /// The planner's rules over `ops`; with `VICTORY_METAL_FOLD_CLEAR_PASS=0`
    /// each clear right before a head takes a pass of its own once parted.
    fn rules_of(ops: &[Op]) -> Rules<impl Fn(usize) -> bool + '_, impl Fn(usize, usize) -> bool + '_,
        impl Fn(usize, usize) -> bool + '_, impl Fn(usize) -> usize + '_, impl Fn(usize) -> u64 + '_, impl Fn(usize) -> u64> {
        let base = move |_: usize, b: usize| matches!(ops[b], Op::Barrier(false, ..));
        Rules {
            is_barrier: move |i: usize| matches!(ops[i], Op::Barrier(..)),
            crosses: move |h: usize, b: usize| base(h, b) || matches!(ops[b], Op::Barrier(true, false, _)),
            base_crosses: base,
            list_of: move |i: usize| match ops[i] { Op::Draw(.., l) | Op::Barrier(.., l) => l, _ => 0 },
            unfolded_passes: move |h: usize| ops[..h].iter().rev().take_while(|op| matches!(op, Op::Clear)).count() as u64,
            pass_bytes: |_| 5,
        }
    }

    /// The planner's depth rule: no writer with a sampler of another draw.
    fn joins(ops: &[Op]) -> impl Fn(usize, usize, &(bool, bool)) -> bool + '_ {
        move |a, b, prior| match ops[b] {
            Op::Draw(w, s, _) if a != b => !((w && prior.1) || (s && prior.0)),
            Op::Draw(..) => true,
            _ => false,
        }
    }

    fn record(ops: &[Op]) -> impl FnMut(&mut (bool, bool), usize) + '_ {
        move |prior, i| if let Op::Draw(w, s, _) = ops[i] { prior.0 |= w; prior.1 |= s }
    }

    fn run_op<'a>(ops: &'a [Op], alien: impl Fn(usize) -> bool + 'a) -> impl FnMut(usize, usize) -> RunOp + 'a {
        move |_, i| match ops[i] {
            _ if alien(i) => RunOp::Other,
            Op::Draw(w, s, list) => RunOp::Draw { list, same_targets: true, read_only: true, writes_depth: w, samples_attachment: s },
            Op::Barrier(named, whole, list) => RunOp::Barrier { list, named_only: !whole, names_attachment: named || whole },
            Op::Copy | Op::Clear => RunOp::Other,
        }
    }

    /// `plan_ops`, the reference seeing each op `alien` refuses as another op.
    fn plan_ops_seen(ops: &[Op], alien: impl Fn(usize) -> bool) -> (Tally, Vec<u32>) {
        let order: Vec<usize> = (0..ops.len()).collect();
        let mut approved = vec![0; ops.len()];
        let tally = plan(&order, joins(ops), record(ops), rules_of(ops), run_op(ops, alien), &mut Vec::new(), &mut approved);
        (tally, approved)
    }

    /// The real plan as `merge_plan` makes it: named barriers crossed for
    /// the `approved` heads alone. Its order, and whether it left them.
    fn live_plan(ops: &[Op], approved: &[u32]) -> (Vec<usize>, bool) {
        let order: Vec<usize> = (0..ops.len()).collect();
        let rules = rules_of(ops);
        let mut live = LiveRuns::new(approved);
        let mut planned = Vec::new();
        let enclosed = super::super::super::metal_submit_plan::enclose_readonly_draws_refusing_into(&order, &rules.is_barrier,
            joins(ops), record(ops), |h, b| (rules.base_crosses)(h, b) || (approved.get(h).is_some_and(|&len| len != 0) && (rules.crosses)(h, b)),
            |head, _, _, run| live.run(approved, head, run.len()), |_| {}, |_, _, _| {}, &mut planned);
        (if enclosed { planned } else { order }, live.diverged())
    }

    #[test]
    fn plan_counts_only_gaps_the_base_rule_refuses() {
        use Op::*;
        // Gap one: a named barrier (lifted). Gap two: a resourceless one (base).
        let (tally, approved) = plan_ops(&[Draw(true, false, 0), Barrier(true, false, 0), Draw(true, false, 0),
            Barrier(false, false, 0), Draw(false, false, 0)]);
        assert_eq!(tally, Tally { runs: 1, encoders_saved: 1, barriers_crossed: 1, bytes: 10, ..Tally::default() });
        assert_eq!(approved, [5, 0, 0, 0, 0]);
        // A whole-scope barrier, a copy, and a writer after a sampler all end the run.
        assert!(plan_ops(&[Draw(false, false, 0), Barrier(true, true, 0), Draw(false, false, 0)]).0.is_empty());
        assert!(plan_ops(&[Draw(false, false, 0), Barrier(true, false, 0), Copy, Draw(false, false, 0)]).0.is_empty());
        assert!(plan_ops(&[Draw(false, true, 0), Barrier(true, false, 0), Draw(true, false, 0)]).0.is_empty());
        // Two lifted gaps in one run.
        let (tally, _) = plan_ops(&[Draw(false, true, 0), Barrier(true, false, 0), Barrier(true, false, 0), Draw(false, true, 0),
            Barrier(true, false, 0), Draw(false, false, 0)]);
        assert_eq!((tally.runs, tally.encoders_saved, tally.barriers_crossed, tally.mismatch), (1, 2, 3, 0));
    }

    /// Astra P1: two command lists, the second's draw behind a barrier
    /// naming the attachment. Not lifted; the run of the first list still is.
    #[test]
    fn plan_keeps_list_boundaries() {
        use Op::*;
        let (tally, approved) = plan_ops(&[Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 1)]);
        assert_eq!(tally, Tally { kept_list: 1, ..Tally::default() });
        assert_eq!(approved, [0; 3]);
        let (tally, approved) = plan_ops(&[Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0),
            Copy, Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 1)]);
        assert_eq!((tally.runs, tally.kept_list), (1, 1));
        assert_eq!(approved, [3, 0, 0, 0, 0, 0, 0]);
    }

    /// Astra P2: a run the reference refuses leaves the other runs of the
    /// submission lifted.
    #[test]
    fn plan_refuses_runs_one_by_one() {
        use Op::*;
        let ops = [Draw(true, true, 0), Barrier(true, false, 0), Draw(false, false, 0),
            Copy, Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0)];
        // A stencil writer sampling depth heads a lifted run with a plain draw.
        let (tally, approved) = plan_ops(&ops);
        assert_eq!((tally.runs, tally.mismatch), (2, 0));
        assert_eq!(approved, [3, 0, 0, 0, 3, 0, 0]);
        // The reference refuses the first run: the second stays lifted.
        let (tally, approved) = plan_ops_seen(&ops, |op| op == 2);
        assert_eq!((tally.runs, tally.encoders_saved, tally.mismatch), (1, 1, 1));
        assert_eq!(approved, [0, 0, 0, 0, 3, 0, 0]);
    }

    /// Astra P2: ClearRtv(A), Draw(A), Barrier(A), Draw(A) keeps two passes
    /// lifted or not: not lifted, no pass counted.
    #[test]
    fn plan_skips_a_lift_that_only_unfolds_a_clear() {
        use Op::*;
        let (tally, approved) = plan_ops(&[Clear, Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0)]);
        assert_eq!(tally, Tally { kept_clear: 1, ..Tally::default() });
        assert_eq!(approved, [0; 4]);
        let (tally, _) = plan_ops(&[Clear, Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0),
            Barrier(true, false, 0), Draw(false, false, 0)]);
        assert_eq!((tally.runs, tally.encoders_saved, tally.kept_clear), (1, 1, 0));
    }

    /// Astra P2 #2: D0 | D1 B D2. The barrier would be hoisted ahead of
    /// D0, into the earlier list. Not lifted; the real plan keeps the order.
    #[test]
    fn plan_keeps_a_list_boundary_before_the_lifted_gap() {
        use Op::*;
        let ops = [Draw(false, false, 0), Draw(false, false, 1), Barrier(true, false, 1), Draw(false, false, 1)];
        let (tally, approved) = plan_ops(&ops);
        assert_eq!(tally, Tally { kept_list: 1, ..Tally::default() });
        assert_eq!(approved, [0; 4]);
        assert_eq!(live_plan(&ops, &approved), (vec![0, 1, 2, 3], false));
        // In one list the run lifts, the barrier ahead of D0.
        let ops = [Draw(false, false, 0), Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0)];
        let (tally, approved) = plan_ops(&ops);
        assert_eq!((tally.runs, tally.kept_list), (1, 0));
        assert_eq!(live_plan(&ops, &approved), (vec![2, 0, 1, 3, 2], false));
    }

    /// Astra P2 #3: an op displaced between a lifted run and a run left to
    /// the base rule lifts nothing.
    #[test]
    fn count_refuses_an_op_displaced_before_a_base_only_run() {
        use Op::*;
        let ops = [Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0), Copy, Copy,
            Draw(false, false, 0), Barrier(false, false, 0), Draw(false, false, 0)];
        let order: Vec<usize> = (0..ops.len()).collect();
        let runs = [(0, 3), (5, 8)];
        let counted = |scratch: &[usize]| {
            let mut approved = vec![0; ops.len()];
            (count(&order, &runs, scratch, &rules_of(&ops), run_op(&ops, |_| false), &mut approved), approved)
        };
        let (tally, approved) = counted(&[1, 0, 2, 1, 3, 4, 6, 5, 7, 6]);
        assert_eq!((tally.runs, tally.mismatch), (1, 0));
        assert_eq!(approved, [3, 0, 0, 0, 0, 0, 0, 0]);
        // The two copies swapped: the first approval goes.
        let (tally, approved) = counted(&[1, 0, 2, 1, 4, 3, 6, 5, 7, 6]);
        assert_eq!(tally, Tally { mismatch: 1, ..Tally::default() });
        assert_eq!(approved, [0; 8]);
        // The base-only run's own segment out of place.
        let (tally, approved) = counted(&[1, 0, 2, 1, 3, 4, 6, 7, 5, 6]);
        assert_eq!(tally, Tally { mismatch: 1, ..Tally::default() });
        assert_eq!(approved, [0; 8]);
        // The suffix after the last run.
        let (tally, _) = counted(&[1, 0, 2, 1, 3, 4, 6, 5, 7, 6, 9]);
        assert_eq!(tally, Tally { mismatch: 1, ..Tally::default() });
    }

    /// Astra P2 #4: the scratch plan approves the run of D2 (a writer after
    /// D0's sampler ends D0's run, refused for its clear). In the real plan
    /// D0's run stops at its barrier and D1's run takes D2 in: the approved
    /// head never heads a run. The plan diverged.
    #[test]
    fn live_plan_absorbing_an_approved_head_diverges() {
        use Op::*;
        let ops = [Clear, Draw(false, true, 0), Barrier(true, false, 0), Draw(false, false, 0), Draw(true, false, 0),
            Barrier(true, false, 0), Draw(false, false, 0)];
        let (tally, approved) = plan_ops(&ops);
        assert_eq!((tally.runs, tally.kept_clear), (1, 1));
        assert_eq!(approved, [0, 0, 0, 0, 3, 0, 0]);
        assert_eq!(live_plan(&ops, &approved), ((0..ops.len()).collect::<Vec<_>>(), true));
        // Each approved head heading its run of the approved length.
        let mut live = LiveRuns::new(&[3, 0, 0, 3, 0, 0]);
        live.run(&[3, 0, 0, 3, 0, 0], 0, 3);
        assert!(live.diverged());
        live.run(&[3, 0, 0, 3, 0, 0], 3, 3);
        assert!(!live.diverged());
        live.run(&[3, 0, 0, 3, 0, 0], 3, 5);
        assert!(live.diverged());
    }

    /// `merge_plan`'s order and tally in `mode`: scratch plan, [`settle`],
    /// then the real plan with the approvals left.
    fn planned_in(ops: &[Op], mode: Mode) -> (Vec<usize>, Tally) {
        let (mut tally, mut approved) = plan_ops(ops);
        settle(mode, &mut tally, &mut approved, |approved| live_plan(ops, approved).1);
        let (order, diverged) = live_plan(ops, &approved);
        assert!(!diverged);
        (order, tally)
    }

    /// Astra Max P2 #4 (W12-194c): the approved head D4 is absorbed into
    /// D3's run, and a base-only run (D8 B9 D10) follows. `1` and `shadow`
    /// both plan exactly the lever-off order, that run hoisted, and both
    /// count the mismatch with no savings.
    #[test]
    fn a_diverged_plan_is_the_lever_off_plan_in_both_modes() {
        use Op::*;
        let ops = [Clear, Draw(false, true, 0), Barrier(true, false, 0), Draw(false, false, 0),
            Draw(true, false, 0), Barrier(true, false, 0), Draw(false, false, 0),
            Copy, Draw(false, false, 0), Barrier(false, false, 0), Draw(false, false, 0)];
        let off = live_plan(&ops, &[]).0;
        assert_eq!(off, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 9]);
        let (tally, approved) = plan_ops(&ops);
        assert_eq!((tally.runs, tally.encoders_saved), (1, 1));
        assert!(live_plan(&ops, &approved).1);
        for mode in [Mode::On, Mode::Shadow] {
            let (order, tally) = planned_in(&ops, mode);
            assert_eq!(order, off, "{mode:?}");
            assert_eq!((tally.runs, tally.encoders_saved, tally.mismatch), (0, 0, 1), "{mode:?}");
        }
        // Without divergence `shadow` keeps the off order and counts the
        // saving that `1` plans.
        let ops = [Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0)];
        let (order, tally) = planned_in(&ops, Mode::Shadow);
        assert_eq!((order, tally.encoders_saved, tally.mismatch), (vec![0, 1, 2], 1, 0));
        let (order, tally) = planned_in(&ops, Mode::On);
        assert_eq!((order, tally.encoders_saved, tally.mismatch), (vec![1, 0, 2, 1], 1, 0));
    }

    /// Astra Max P2 #5 (W12-194c): with `CLEAR_FOLD_BARRIERS`, three RTV
    /// clears fold into the head past a disjoint marker in the base plan;
    /// the hoisted barrier parts all three (`clears_next_to`). Two lifted
    /// gaps: refused with `FOLD_CLEAR_PASS=0` (3 passes), one net with `1`.
    #[test]
    fn two_gaps_against_three_parted_rtv_clears() {
        use super::super::super::metal_submit_plan::Plane;
        let rtvs = [1, 2, 3].map(|resource| ClearMember {
            depth: false,
            plane: Plane { texture: resource as u64, resource, level: 0, slice: 0, plane: 0 },
            key: resource + 1000,
            extent: (1920, 1080, 1),
            color_bytes: 4,
            representable: true,
        });
        let gaps = Gaps { lifted: 2, barriers: 2, ..Gaps::default() };
        let mut tally = Tally::default();
        assert!(!tally.run(gaps, unfolded_clear_passes(&rtvs, 0, false), 10, || unreachable!()));
        assert!(tally.run(gaps, unfolded_clear_passes(&rtvs, 0, true), 10, || true));
        assert_eq!(tally, Tally { runs: 1, encoders_saved: 1, barriers_crossed: 2, bytes: 20, kept_clear: 1, ..Tally::default() });
    }

    /// Astra P2 #5: three color clears fold into the head's pass in the base
    /// plan; parted by the hoisted barrier, with `FOLD_CLEAR_PASS=0` each
    /// takes a pass: 3 passes against 2 lifted gaps. Not lifted.
    #[test]
    fn plan_skips_a_lift_that_unfolds_more_clears_than_it_saves() {
        use Op::*;
        let ops = [Clear, Clear, Clear, Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0),
            Barrier(true, false, 0), Draw(false, false, 0)];
        let (tally, approved) = plan_ops(&ops);
        assert_eq!(tally, Tally { kept_clear: 1, ..Tally::default() });
        assert_eq!(approved, [0; 8]);
        // Three gaps net one pass with two clears unfolded.
        let (tally, _) = plan_ops(&[Clear, Clear, Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0),
            Barrier(true, false, 0), Draw(false, false, 0), Barrier(true, false, 0), Draw(false, false, 0)]);
        assert_eq!((tally.runs, tally.encoders_saved, tally.kept_clear), (1, 1, 0));
    }

    #[test]
    fn unfolded_clear_passes_count_the_parted_clears() {
        use super::super::super::metal_submit_plan::Plane;
        let member = |resource: usize, depth: bool| ClearMember {
            depth,
            plane: Plane { texture: resource as u64, resource, level: 0, slice: 0, plane: 0 },
            key: resource + 1000,
            extent: (1920, 1080, 1),
            color_bytes: if depth { 0 } else { 4 },
            representable: true,
        };
        let rtvs = [member(1, false), member(2, false), member(3, false)];
        // All three fold in the base plan: one pass each parted, or one batch.
        assert_eq!(unfolded_clear_passes(&rtvs, 0, false), 3);
        assert_eq!(unfolded_clear_passes(&rtvs, 0, true), 1);
        // The first is standalone in the base plan already.
        assert_eq!(unfolded_clear_passes(&rtvs, 1, false), 2);
        assert_eq!(unfolded_clear_passes(&rtvs, 3, false), 0);
        // A color clear takes the depth clear after it.
        assert_eq!(unfolded_clear_passes(&[member(1, false), member(2, true)], 0, false), 1);
        assert_eq!(unfolded_clear_passes(&[], 0, false), 0);
    }
}
