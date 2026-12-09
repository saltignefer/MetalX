//! `VICTORY_METAL_COMPUTE_WRITE_FOLD` (on by default; `0` or `off` turns it
//! off): guest value writes
//! and buffer copies right after a compute run's last dispatch, or right
//! before a run's first one, join that run's compute encoder instead of a
//! blit encoder of their own.
//!
//! `VICTORY_METAL_WRITE_BUFFER_IN_CS` and `VICTORY_METAL_COPY_BUFFER_IN_CS`
//! keep such ops only between two dispatches. This lever widens that to the
//! run's edges, for the same ops (their kernels must be on and built, see
//! `metal_copy_in_cs::eligible` and `metal_write_in_cs::eligible`):
//!
//! - trailing ([`trailing`]): the barriers and kept ops after the last
//!   dispatch, up to the last kept op, when no dispatch follows them (a
//!   dispatch after them joins the run across them or takes them as its own
//!   leading ops);
//! - leading ([`leading`]): kept ops and barriers before a dispatch, the gap
//!   starting with a kept op.
//!
//! Any other op ends the gap: a render, depth, texture, clear, resolve or
//! skin fill op, a byte copy or a copy over [`super::metal_copy_in_cs::MAX_LEN`]
//! stays where it was, so nothing folds across them.
//!
//! The encoder plans a kept op as before (`fill_compute_pass_plan`): after
//! every earlier step and before every later one (a serial encoder by its
//! order; a concurrent one by a memory barrier on both sides), and the
//! encoder gets the memory order event barriers on both sides the blit had.
//! The kept ops never add a part to the encoder's concurrency choice, so its
//! mode is what the dispatches alone would choose.
//!
//! With trailing writes kept, indirect draws right after them (across title
//! barriers) have their arguments translated in the same compute encoder
//! (the hoist after a run), after the writes, instead of an encoder of
//! their own before the render pass.

use std::ops::Range;
use std::sync::OnceLock;

/// `VICTORY_METAL_COMPUTE_WRITE_FOLD` (on unless `0` / `off`); read once.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var_os("VICTORY_METAL_COMPUTE_WRITE_FOLD").as_deref());
        if on {
            tracing::info!("[vm-compute-write-fold] on: writes and copies at a compute run's edges stay in its encoder");
        }
        on
    })
}

/// Unset, empty and `1` are on; `0`, `off` and any other value are off
/// (before the default flip only `1` was on).
fn parse(value: Option<&std::ffi::OsStr>) -> bool {
    match value {
        None => true,
        Some(value) => matches!(value.to_str().map(str::trim), Some("" | "1")),
    }
}

/// One op next to a compute run, as the fold sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GapOp {
    /// A title UAV barrier.
    Barrier,
    /// A value write or buffer copy the encoder can keep.
    Kept,
    /// A title dispatch.
    Dispatch,
    /// Anything else: ends the gap.
    Other,
}

/// The ops at the head of `after` (the ops right after a run's last
/// dispatch) the run's encoder takes: through the last kept op of the run
/// of barriers and kept ops there, unless a dispatch follows that run.
/// Barriers after the last kept op stay outside. `0` when none.
pub(crate) fn trailing(after: impl IntoIterator<Item = GapOp>) -> usize {
    let mut last_kept = 0;
    for (at, op) in after.into_iter().enumerate() {
        match op {
            GapOp::Barrier => {}
            GapOp::Kept => last_kept = at + 1,
            GapOp::Dispatch => return 0,
            GapOp::Other => break,
        }
    }
    last_kept
}

/// The ops from the head of `ops` the compute encoder of the dispatch after
/// them takes ahead of it: a gap of kept ops and barriers that starts with
/// a kept op and ends at a dispatch. The gap's length (the dispatch's
/// index), `0` when none; and, when none, how many ops from the head start
/// no gap either (every op the scan passed, the one that ended it too), so
/// a loop stepping through them scans each op once.
pub(crate) fn leading(ops: impl IntoIterator<Item = GapOp>) -> (usize, usize) {
    let mut at = 0;
    for op in ops {
        match op {
            GapOp::Kept => {}
            GapOp::Barrier if at != 0 => {}
            GapOp::Dispatch if at != 0 => return (at, 0),
            GapOp::Barrier | GapOp::Dispatch | GapOp::Other => return (0, at + 1),
        }
        at += 1;
    }
    (0, at)
}

/// The part of a buffer blit run over `run` inside `gap`, the writes and
/// copies a compute pass left to their blit before the next dispatch: they
/// count as fallbacks only once the blit encodes them (a next run that
/// takes them as leading ops counts them as kept instead).
pub(crate) fn in_gap(gap: &Range<usize>, run: Range<usize>) -> Range<usize> {
    let start = gap.start.max(run.start);
    start..gap.end.min(run.end).max(start)
}

/// The head of the compute run whose first dispatch is at `dispatch`, and
/// whether leading ops head it: `lead_start` (the loop's index before the
/// leading gap) when the gap moved the loop past it to `clear_start`.
pub(crate) fn run_head(lead_start: usize, clear_start: usize, dispatch: usize) -> (usize, bool) {
    if lead_start < clear_start { (lead_start, true) } else { (dispatch, false) }
}

/// Whether the run's first dispatch may claim a profile sample. A sampled
/// dispatch keeps no value writes or copies (no kernels for them), so one
/// whose encoder leading ops head never claims, nor one under a sky capture.
pub(crate) fn may_sample(led: bool, sky_capture: bool) -> bool {
    !led && !sky_capture
}

/// The encoder side, over `metal_render`'s ops.
#[cfg(windows)]
mod encoder {
    use super::GapOp;
    use crate::backend::metal_copy_in_cs::kept_in_cs;
    use crate::backend::metal_render::MetalOp;

    fn gap_op(op: &MetalOp, writes: bool, copies: bool) -> GapOp {
        match op {
            MetalOp::UavBarrier(_) => GapOp::Barrier,
            MetalOp::Compute(_) => GapOp::Dispatch,
            op if kept_in_cs(op, writes, copies) => GapOp::Kept,
            _ => GapOp::Other,
        }
    }

    /// [`super::trailing`] of the ops `after` a run, with the lever on and
    /// the value write (`writes`) and copy (`copies`) kernels the run keeps.
    pub(crate) fn trailing_in(after: &[&MetalOp], writes: bool, copies: bool) -> usize {
        if !super::enabled() || !(writes || copies) { return 0; }
        super::trailing(after.iter().map(|op| gap_op(op, writes, copies)))
    }

    /// [`super::leading`] of `ops`, with the lever on and the kernels built.
    pub(crate) fn leading_in(ops: &[&MetalOp], writes: bool, copies: bool) -> (usize, usize) {
        if !super::enabled() || !(writes || copies) { return (0, 0); }
        super::leading(ops.iter().map(|op| gap_op(op, writes, copies)))
    }
}

#[cfg(windows)]
pub(crate) use encoder::{leading_in, trailing_in};

#[cfg(test)]
mod tests {
    use super::GapOp::{Barrier as B, Dispatch as D, Kept as K, Other as O};
    use super::*;
    use crate::backend::metal_submit_plan::{ComputeStep, DispatchGrid, fill_compute_pass_plan};

    #[test]
    fn on_unset_empty_or_one_and_off_otherwise() {
        use std::ffi::OsStr;
        assert!(parse(None), "unset is on");
        for off in ["0", "off", " 0", "0 ", "OFF", "false", "shadow", "2", "on"] {
            assert!(!parse(Some(OsStr::new(off))), "{off:?}");
        }
        for on in ["", "1", " 1 "] {
            assert!(parse(Some(OsStr::new(on))), "{on:?}");
        }
    }

    #[test]
    fn trailing_writes_fold_up_to_the_last_kept_op() {
        // `{c:Title + b:WriteBuffer}`: the write after the last dispatch.
        assert_eq!(trailing([K]), 1);
        assert_eq!(trailing([K, O]), 1);
        assert_eq!(trailing([K, K, B, K, O]), 4);
        // Title barriers after the last kept op stay outside (the hoist
        // after the run skips them to the draws).
        assert_eq!(trailing([K, B, B, O]), 1);
        assert_eq!(trailing([B, K, B]), 2);
    }

    #[test]
    fn trailing_leaves_gaps_before_a_dispatch_to_the_join_or_the_next_run() {
        assert_eq!(trailing([K, D]), 0);
        assert_eq!(trailing([K, B, K, D]), 0);
        // A dispatch past another op is not this gap's.
        assert_eq!(trailing([K, O, D]), 1);
    }

    #[test]
    fn trailing_never_crosses_a_boundary() {
        // A draw, clear, texture copy, fence, skin fill, byte or large copy
        // ends the gap: nothing after it folds.
        assert_eq!(trailing([O, K]), 0);
        assert_eq!(trailing([B, O, K]), 0);
        assert_eq!(trailing([K, O, K]), 1);
        assert_eq!(trailing([B, B]), 0);
        assert_eq!(trailing([]), 0);
    }

    #[test]
    fn leading_writes_fold_into_the_next_dispatch() {
        assert_eq!(leading([K, D]).0, 1);
        assert_eq!(leading([K, K, D]).0, 2);
        assert_eq!(leading([K, B, K, B, D]).0, 4);
    }

    #[test]
    fn leading_needs_a_kept_head_and_a_dispatch_end() {
        // A barrier at the head is encoded on its own first.
        assert_eq!(leading([B, K, D]).0, 0);
        assert_eq!(leading([D]).0, 0);
        // No dispatch after the gap: the blit keeps them.
        assert_eq!(leading([K, K]).0, 0);
        assert_eq!(leading([K, B]).0, 0);
        // Any other op between the writes and the dispatch.
        assert_eq!(leading([K, O, D]).0, 0);
        assert_eq!(leading([K, B, O, D]).0, 0);
        assert_eq!(leading([O, K, D]).0, 0);
        assert_eq!(leading([]).0, 0);
    }

    /// The submission loop's lookahead: from each op at or past
    /// `no_lead_before`, a scan; past a gap that leads, a jump. Returns the
    /// gaps and the ops scanned.
    fn lookahead(ops: &[super::GapOp]) -> (Vec<(usize, usize)>, usize) {
        let (mut i, mut no_lead_before, mut gaps, mut scanned) = (0, 0, Vec::new(), 0);
        while i < ops.len() {
            if i >= no_lead_before {
                let (lead, none_before) = leading(ops[i..].iter().copied().inspect(|_| scanned += 1));
                if lead != 0 { gaps.push((i, i + lead)); i += lead; } else { no_lead_before = i + none_before; }
            }
            i += 1;
        }
        (gaps, scanned)
    }

    #[test]
    fn leading_scans_each_op_once() {
        // A submission ending in N writes to one destination: one scan.
        for n in [1, 8, 1000] {
            assert_eq!(lookahead(&vec![K; n]), (vec![], n));
        }
        // An op ending a failed scan is passed too.
        assert_eq!(lookahead(&[K, K, O, K, K]).1, 5);
        assert_eq!(leading([K, K, O, K]), (0, 3));
        assert_eq!(leading([B, K, D]), (0, 1));
        assert_eq!(leading([D, K, D]), (0, 1));
        assert_eq!(leading([K, D]), (1, 0));
    }

    #[test]
    fn skipped_ops_never_hide_a_gap() {
        // Every op a failed scan covers leads nowhere on its own scan, so
        // the loop finds every gap a scan from each op finds.
        let ops = [K, B, O, K, K, B, K, D, B, K, D, D, K, O, B, K, B, D, K];
        let every: Vec<_> = (0..ops.len()).filter_map(|i| {
            let (lead, none_before) = leading(ops[i..].iter().copied());
            assert!(lead != 0 || (i..i + none_before).all(|j| leading(ops[j..].iter().copied()).0 == 0), "{i}");
            (lead != 0).then_some((i, i + lead))
        }).collect();
        let (gaps, scanned) = lookahead(&ops);
        assert!(scanned <= ops.len(), "{scanned}");
        assert_eq!(gaps, [(3, 7), (9, 10), (15, 17)]);
        assert!(gaps.iter().all(|gap| every.contains(gap)));
    }

    #[test]
    fn fallbacks_count_only_the_blitted_part_of_a_gap() {
        // `A, K, K, B`: A leaves 1..3 to their blit.
        assert_eq!(in_gap(&(1..3), 1..3), 1..3);
        // B took them as leading ops: no blit run, no fallback. A blit run
        // elsewhere (before the gap, after it) counts none.
        assert!(in_gap(&(1..3), 0..1).is_empty());
        assert!(in_gap(&(1..3), 4..6).is_empty());
        assert!(in_gap(&(0..0), 0..4).is_empty());
        // A run that starts before the gap counts only its gap part.
        assert_eq!(in_gap(&(4..6), 2..5), 4..5);
    }

    #[test]
    fn a_led_run_starts_at_its_writes_and_never_samples() {
        // `ops = [K, B, K, D]`: the loop at 0 folds the gap, its dispatch at 3.
        let lead_start = 0;
        let clear_start = lead_start + leading([K, B, K, D]).0;
        assert_eq!(clear_start, 3);
        let (start, led) = run_head(lead_start, clear_start, clear_start);
        assert_eq!((start, led), (0, true));
        assert!(!may_sample(led, false));
        assert!(!may_sample(led, true));
    }

    #[test]
    fn an_unled_run_starts_at_its_dispatch_and_may_sample() {
        // No gap folded (lever off, a probe, or a gap that does not fold):
        // `lead_start == clear_start`.
        let lead_start = 5;
        let clear_start = lead_start + leading([B, K, D]).0;
        assert_eq!(clear_start, 5);
        assert_eq!(run_head(lead_start, clear_start, 5), (5, false));
        // Folded draw clears before the dispatch never count as leading ops.
        assert_eq!(run_head(5, 5, 7), (7, false));
        assert!(may_sample(false, false));
        assert!(!may_sample(false, true));
    }

    fn plan(grids: &[DispatchGrid], concurrent: bool) -> Vec<ComputeStep> {
        let mut steps = Vec::new();
        fill_compute_pass_plan(grids.iter().copied(), concurrent, concurrent, &mut steps);
        steps
    }

    #[test]
    fn a_trailing_write_runs_after_every_dispatch() {
        use ComputeStep::{Barrier, Dispatch, WriteBuffer};
        let grids = [DispatchGrid::Direct, DispatchGrid::Direct, DispatchGrid::WriteBuffer(2), DispatchGrid::WriteBuffer(3)];
        // Serial: the encoder's order is enough (Metal ignores barriers there).
        assert_eq!(plan(&grids, false), [Dispatch(0), Dispatch(1), WriteBuffer { first: 2, end: 4 }]);
        // Concurrent: fenced from both dispatches and from what follows.
        assert_eq!(plan(&grids, true), [Dispatch(0), Dispatch(1), Barrier, WriteBuffer { first: 2, end: 4 }, Barrier]);
    }

    #[test]
    fn a_leading_write_runs_before_every_dispatch() {
        use ComputeStep::{Barrier, Dispatch, Translate, WriteBuffer};
        let grids = [DispatchGrid::WriteBuffer(0), DispatchGrid::Barrier, DispatchGrid::WriteBuffer(2), DispatchGrid::Direct];
        assert_eq!(plan(&grids, false), [WriteBuffer { first: 0, end: 1 }, WriteBuffer { first: 2, end: 3 }, Dispatch(0)]);
        assert_eq!(plan(&grids, true), [
            Barrier, WriteBuffer { first: 0, end: 1 }, Barrier, WriteBuffer { first: 2, end: 3 }, Barrier, Dispatch(0),
        ]);
        // An indirect dispatch's translation reads the arguments the write
        // may have stored: it comes after the write's fence.
        let grids = [DispatchGrid::WriteBuffer(0), DispatchGrid::Indirect];
        assert_eq!(plan(&grids, true), [Barrier, WriteBuffer { first: 0, end: 1 }, Barrier, Translate(0), Barrier, Dispatch(0)]);
        assert_eq!(plan(&grids, false), [WriteBuffer { first: 0, end: 1 }, Translate(0), Dispatch(0)]);
    }
}
