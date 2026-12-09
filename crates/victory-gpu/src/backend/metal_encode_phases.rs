//! Where the submit thread's render and compute encoding time goes, opt-in
//! with `VICTORY_METAL_ENCODE_PHASES=1`. Off, every call is one cached flag
//! check: no clock read.
//!
//! Laps: [`begin`] charges the time since the previous `begin` on this
//! thread to the lap that one started, so the laps split encoding without
//! overlap. The loop over a submission's ops begins `Loop` at the top of
//! each iteration, so `Loop` also holds every op that is not a draw or a
//! dispatch (copies, clears, splits). A render or compute encoder begins
//! `Group` (collecting ops, depth joins), `Depth` (depth synchronization,
//! the pass settle included) and `Rest` (staging, steps, encoding, bookkeeping).
//!
//! Nested times, inside the laps: the two halves of every depth join
//! (resolving the command's depth parts, extending the batch) and the
//! batch settle; and parts of `compute_rest` (indirect translation, the
//! interval plan, staging, the batch plan, steps, recording) with the
//! encoders it records eagerly. `batch_plan` is split again into its
//! steps (`batch_*_us`, after `eager_flushes` on the line), with the
//! dispatches `compute_batch_accesses` walked per write list kind. The
//! stretches of `compute_rest` between those parts end the line: choosing
//! the grids and plans (`choose_us`), after the interval plan
//! (`post_interval_us`), after the batch plan (`post_plan_us`) and after
//! recording (`tail_us`).
//! One `MetalEncodePhases` line per present.
#![cfg(any(windows, test))]
// Host tests use only the line format; the counters run on Windows.
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::metal_submit_plan::WriteList;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lap {
    Loop,
    RenderGroup,
    RenderDepth,
    RenderRest,
    ComputeGroup,
    ComputeDepth,
    ComputeRest,
}

const LAPS: [(Lap, &str); 7] = [
    (Lap::Loop, "loop_us"),
    (Lap::RenderGroup, "render_group_us"),
    (Lap::RenderDepth, "render_depth_us"),
    (Lap::RenderRest, "render_rest_us"),
    (Lap::ComputeGroup, "compute_group_us"),
    (Lap::ComputeDepth, "compute_depth_us"),
    (Lap::ComputeRest, "compute_rest_us"),
];

/// Times inside the laps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Nested {
    /// `resolve_depth` and the access of one command.
    JoinResolve,
    /// `DepthBatch::try_extend` of one command.
    JoinExtend,
    /// `DepthBatch::settled` after a run of commands.
    Settle,
    /// Compute rest: preparing this encoder's indirect dispatch translations.
    Xlate,
    /// Compute rest: preparing the following draws' indirect translations.
    NextXlate,
    /// Compute rest: `mark_interval_early`.
    Interval,
    /// Compute rest: staging the top-level bytes and tables.
    Stage,
    /// Compute rest, from `Stage`: translation batches and the title pass plan.
    BatchPlan,
    /// Compute rest: building the steps.
    Steps,
    /// Compute rest: recording the steps (and finishing an eager encoder).
    Record,
    /// Batch plan: the batch rule and `compute_batch_accesses`.
    BatchAccesses,
    /// Batch plan: `compute_indirect_batches` and the interval-site drop.
    BatchGroups,
    /// Batch plan: `verified`, `batch_merges`, `plan_site` and the grouped grids.
    BatchVerifySite,
    /// Batch plan: `fill_title_pass_plan`.
    BatchFill,
    /// Compute rest, after `NextXlate`: `plan_site`, the grids, `choose`, the access memo, E5.
    Choose,
    /// Compute rest, after `Interval`: dropped dispatches, the encoded list, the concurrent mode.
    PostInterval,
    /// Compute rest, after `BatchPlan`: direct-indirect routes, the census, `plan_site` per site, kept helpers.
    PostPlan,
    /// Compute rest, after `Record`: pass notes, the GPU profile, writeback targets, traces, recycling.
    Tail,
}

const NESTED: [(Nested, &str, &str); 18] = [
    (Nested::JoinResolve, "join_resolve_us", "joins"),
    (Nested::JoinExtend, "join_extend_us", "extends"),
    (Nested::Settle, "settle_us", "settles"),
    (Nested::Xlate, "xlate_us", "xlate_n"),
    (Nested::NextXlate, "next_xlate_us", "next_xlate_n"),
    (Nested::Interval, "interval_us", "interval_n"),
    (Nested::Stage, "stage_us", "stage_n"),
    (Nested::BatchPlan, "batch_plan_us", "batch_plan_n"),
    (Nested::Steps, "steps_us", "steps_n"),
    (Nested::Record, "record_us", "record_n"),
    (Nested::BatchAccesses, "batch_accesses_us", "batch_accesses_n"),
    (Nested::BatchGroups, "batch_groups_us", "batch_groups_n"),
    (Nested::BatchVerifySite, "batch_verify_site_us", "batch_verify_site_n"),
    (Nested::BatchFill, "batch_fill_us", "batch_fill_n"),
    (Nested::Choose, "choose_us", "choose_n"),
    (Nested::PostInterval, "post_interval_us", "post_interval_n"),
    (Nested::PostPlan, "post_plan_us", "post_plan_n"),
    (Nested::Tail, "tail_us", "tail_n"),
];
/// The nested times before `eager_flushes` on the line; up to
/// [`NESTED_BEFORE_LISTS`] come after it, the rest after `batch_dispatches_*`.
const NESTED_BEFORE_EAGER: usize = 10;
const NESTED_BEFORE_LISTS: usize = 14;

/// Dispatches `compute_batch_accesses` walked, by [`WriteList`] kind.
const BATCH_LISTS: [&str; 3] = ["batch_dispatches_off", "batch_dispatches_ray", "batch_dispatches_rescued"];

fn batch_list_index(list: WriteList) -> usize {
    match list {
        WriteList::Off => 0,
        WriteList::Ray(_) => 1,
        WriteList::Rescued(_) => 2,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Render,
    Compute,
}

struct Totals {
    laps: [AtomicU64; LAPS.len()],
    nested: [AtomicU64; NESTED.len()],
    nested_n: [AtomicU64; NESTED.len()],
    encoders: [AtomicU64; 2],
    ops: [AtomicU64; 2],
    eager_flushes: AtomicU64,
    batch_dispatches: [AtomicU64; BATCH_LISTS.len()],
}

static TOTALS: Totals = Totals {
    laps: [const { AtomicU64::new(0) }; LAPS.len()],
    nested: [const { AtomicU64::new(0) }; NESTED.len()],
    nested_n: [const { AtomicU64::new(0) }; NESTED.len()],
    encoders: [const { AtomicU64::new(0) }; 2],
    ops: [const { AtomicU64::new(0) }; 2],
    eager_flushes: AtomicU64::new(0),
    batch_dispatches: [const { AtomicU64::new(0) }; BATCH_LISTS.len()],
};

thread_local! {
    static CURRENT: Cell<Option<(Lap, Instant)>> = const { Cell::new(None) };
}

pub(crate) fn parse(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// `VICTORY_METAL_ENCODE_PHASES=1`.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var_os("VICTORY_METAL_ENCODE_PHASES").as_deref()))
}

fn ns_between(from: Instant, to: Instant) -> u64 {
    u64::try_from(to.saturating_duration_since(from).as_nanos()).unwrap_or(u64::MAX)
}

fn lap_index(lap: Lap) -> usize {
    LAPS.iter().position(|&(l, _)| l == lap).unwrap_or(0)
}

fn nested_index(nested: Nested) -> usize {
    NESTED.iter().position(|&(n, _, _)| n == nested).unwrap_or(0)
}

/// Charges the running lap and starts `lap`.
pub(crate) fn begin(lap: Lap) {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    if let Some((running, since)) = CURRENT.with(|cell| cell.replace(Some((lap, now)))) {
        TOTALS.laps[lap_index(running)].fetch_add(ns_between(since, now), Ordering::Relaxed);
    }
}

/// Charges the running lap and stops lapping (the end of a submission's
/// encoding): the time until the next `begin` goes uncharged.
pub(crate) fn end() {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    if let Some((running, since)) = CURRENT.with(Cell::take) {
        TOTALS.laps[lap_index(running)].fetch_add(ns_between(since, now), Ordering::Relaxed);
    }
}

/// Drops the running lap uncharged.
pub(crate) fn discard() {
    if enabled() {
        CURRENT.with(|cell| cell.set(None));
    }
}

/// A start for a nested time; `None` while off.
pub(crate) fn clock() -> Option<Instant> {
    enabled().then(Instant::now)
}

/// Charges the time since `start` to `nested` and restarts `start` (one
/// clock read joins two nested times).
pub(crate) fn split(start: &mut Option<Instant>, nested: Nested) {
    if let Some(since) = *start {
        let now = Instant::now();
        let i = nested_index(nested);
        TOTALS.nested[i].fetch_add(ns_between(since, now), Ordering::Relaxed);
        TOTALS.nested_n[i].fetch_add(1, Ordering::Relaxed);
        *start = Some(now);
    }
}

/// Restarts a running nested time uncharged; `None` (off) stays `None`.
pub(crate) fn restart(start: &mut Option<Instant>) {
    if start.is_some() {
        *start = clock();
    }
}

/// `compute_batch_accesses` walked `dispatches` dispatches with `list`.
pub(super) fn batch_dispatches(list: WriteList, dispatches: usize) {
    if enabled() {
        TOTALS.batch_dispatches[batch_list_index(list)].fetch_add(dispatches as u64, Ordering::Relaxed);
    }
}

/// A compute encoder finished eagerly rather than batched.
pub(crate) fn eager_flush(eager: bool) {
    if eager && enabled() {
        TOTALS.eager_flushes.fetch_add(1, Ordering::Relaxed);
    }
}

/// One encoder of `class` holding `ops` guest ops.
pub(crate) fn encoder(class: Class, ops: usize) {
    if !enabled() {
        return;
    }
    let i = class as usize;
    TOTALS.encoders[i].fetch_add(1, Ordering::Relaxed);
    TOTALS.ops[i].fetch_add(ops as u64, Ordering::Relaxed);
}

/// The totals since the last line; `None` while off.
pub(crate) fn take_line(frame: u64) -> Option<String> {
    if !enabled() {
        return None;
    }
    let take = |a: &[AtomicU64]| -> Vec<u64> { a.iter().map(|x| x.swap(0, Ordering::Relaxed)).collect() };
    Some(format_line(
        frame,
        &take(&TOTALS.laps),
        &take(&TOTALS.nested),
        &take(&TOTALS.nested_n),
        &take(&TOTALS.encoders),
        &take(&TOTALS.ops),
        TOTALS.eager_flushes.swap(0, Ordering::Relaxed),
        &take(&TOTALS.batch_dispatches),
    ))
}

#[allow(clippy::too_many_arguments)] // one slice per counter group
fn format_line(frame: u64, laps: &[u64], nested: &[u64], nested_n: &[u64], encoders: &[u64], ops: &[u64], eager_flushes: u64,
    batch_dispatches: &[u64]) -> String {
    use std::fmt::Write;
    let mut out = format!(
        "MetalEncodePhases frame={frame} render_enc={} render_ops={} compute_enc={} compute_ops={}",
        encoders[0], ops[0], encoders[1], ops[1]
    );
    for (n, (_, key)) in LAPS.iter().enumerate() {
        let _ = write!(out, " {key}={}", laps[n] / 1000);
    }
    let nested_kv = |out: &mut String, n: usize| {
        let (_, key, count) = NESTED[n];
        let _ = write!(out, " {key}={} {count}={}", nested[n] / 1000, nested_n[n]);
    };
    (0..NESTED_BEFORE_EAGER).for_each(|n| nested_kv(&mut out, n));
    let _ = write!(out, " eager_flushes={eager_flushes}");
    (NESTED_BEFORE_EAGER..NESTED_BEFORE_LISTS).for_each(|n| nested_kv(&mut out, n));
    for (key, n) in BATCH_LISTS.iter().zip(batch_dispatches) {
        let _ = write!(out, " {key}={n}");
    }
    (NESTED_BEFORE_LISTS..NESTED.len()).for_each(|n| nested_kv(&mut out, n));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_every_key_once() {
        let nested = [3000, 0, 0, 11_000, 0, 0, 0, 0, 0, 2000, 4000, 1000, 0, 7000, 0, 0, 0, 0];
        let nested_n = [4, 0, 0, 5, 0, 0, 0, 0, 0, 6, 2, 2, 0, 3, 0, 0, 0, 0];
        let line = format_line(7, &[1000, 2000, 0, 0, 0, 0, 9000], &nested, &nested_n, &[2, 3], &[5, 6], 8, &[9, 513, 1]);
        assert!(line.starts_with("MetalEncodePhases frame=7 render_enc=2 render_ops=5 compute_enc=3 compute_ops=6 loop_us=1 "), "{line}");
        assert!(line.contains(" render_group_us=2 ") && line.contains(" compute_rest_us=9 "), "{line}");
        assert!(line.contains(" compute_rest_us=9 join_resolve_us=3 joins=4 join_extend_us=0 extends=0 settle_us=0 settles=0 xlate_us=11 "), "{line}");
        assert!(line.ends_with(
            "xlate_us=11 xlate_n=5 next_xlate_us=0 next_xlate_n=0 interval_us=0 interval_n=0 stage_us=0 stage_n=0 \
             batch_plan_us=0 batch_plan_n=0 steps_us=0 steps_n=0 record_us=2 record_n=6 eager_flushes=8 \
             batch_accesses_us=4 batch_accesses_n=2 batch_groups_us=1 batch_groups_n=2 batch_verify_site_us=0 batch_verify_site_n=0 \
             batch_fill_us=7 batch_fill_n=3 batch_dispatches_off=9 batch_dispatches_ray=513 batch_dispatches_rescued=1 \
             choose_us=0 choose_n=0 post_interval_us=0 post_interval_n=0 post_plan_us=0 post_plan_n=0 tail_us=0 tail_n=0"
        ), "{line}");
        let keys: Vec<&str> = line.split(' ').skip(1).map(|kv| kv.split('=').next().unwrap()).collect();
        let unique: std::collections::BTreeSet<_> = keys.iter().collect();
        assert_eq!(keys.len(), unique.len());
    }

    #[test]
    fn line_has_the_rest_stretches_at_its_end() {
        let mut nested = [0; NESTED.len()];
        let mut nested_n = [0; NESTED.len()];
        for (n, lap) in [Nested::Choose, Nested::PostInterval, Nested::PostPlan, Nested::Tail].into_iter().enumerate() {
            nested[nested_index(lap)] = (n as u64 + 1) * 1000;
            nested_n[nested_index(lap)] = 7;
        }
        let line = format_line(1, &[0; LAPS.len()], &nested, &nested_n, &[0, 0], &[0, 0], 0, &[0; BATCH_LISTS.len()]);
        assert!(line.ends_with(
            " batch_dispatches_rescued=0 choose_us=1 choose_n=7 post_interval_us=2 post_interval_n=7 post_plan_us=3 post_plan_n=7 tail_us=4 tail_n=7"
        ), "{line}");
        assert!(line.contains(" record_us=0 record_n=0 eager_flushes=0 batch_accesses_us=0 "), "{line}");
    }

    #[test]
    fn line_has_batch_dispatches_per_write_list_kind() {
        use super::super::metal_submit_plan::{RescuedMode, RtResolveExact};
        assert_eq!(batch_list_index(WriteList::Off), 0);
        for mode in [RtResolveExact::Off, RtResolveExact::On] {
            assert_eq!(BATCH_LISTS[batch_list_index(WriteList::Ray(mode))], "batch_dispatches_ray");
        }
        for mode in [RescuedMode::Shadow, RescuedMode::On] {
            assert_eq!(BATCH_LISTS[batch_list_index(WriteList::Rescued(mode))], "batch_dispatches_rescued");
        }
    }

    #[test]
    fn restart_reads_no_clock_while_off() {
        let mut off = None;
        restart(&mut off);
        assert_eq!(off, None);
        let then = Instant::now();
        let mut on = Some(then);
        restart(&mut on);
        assert_eq!(on.is_some(), enabled());
        assert!(on.is_none_or(|now| now >= then));
    }

    #[test]
    fn only_one_spells_on() {
        assert!(parse(Some(std::ffi::OsStr::new("1"))));
        for off in [None, Some("0"), Some(""), Some("yes")] {
            assert!(!parse(off.map(std::ffi::OsStr::new)));
        }
    }
}
