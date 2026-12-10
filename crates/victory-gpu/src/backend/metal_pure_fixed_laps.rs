//! E11 (`VICTORY_METAL_PURE_FIXED_LAPS=1`, off by default): per-frame
//! fixed-part lap diagnostics for `MetalBackend::pure_pass` and its callers
//! (`boundary_slots` for `boundary=true`, `refresh_ahead_pool` for
//! `boundary=false`).
//!
//! Pure counters only: zero changes to execution order, locking, or results.
//! When off, [`enabled`] is a single `Relaxed` atomic byte load and no clocks
//! are read or log lines emitted. When on, it prints `[vm-pure-fixed]` and
//! `[vm-pure-fixed-ahead]` once per present even when `VICTORY_METAL_CLOCK_DIET=1`
//! and `VICTORY_METAL_FRAME_PROFILE=0`.
//!
//! Lap decomposition invariants:
//! - Inside `pure_pass`: `prologue_ns + list_ns + par_plan_ns + memo_take_ns +
//!   ledger_lock_ns + loop_ns + epilogue_ns <= total_pure_pass_ns`.
//!   (`prologue_ns` subtracts `list_ns`, `par_plan_ns`, `memo_take_ns`, and
//!   `ledger_lock_ns` via `saturating_sub` so it never underflows and never
//!   double-counts `WRITTEN.lock()`.)
//! - Full caller span: `pre_ns + inside_pure_pass_ns + post_ns <= total_caller_ns`.
//! - `heaps_lock_wait_ns` is a sub-interval of `pre_ns` (`heaps_lock_wait_ns <= pre_ns`),
//!   reported separately in `heaps_lock_wait_us=`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::Instant;

/// 0 = uninitialized, 1 = off, 2 = on.
static ENABLED: AtomicU8 = AtomicU8::new(0);

fn parse(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether `VICTORY_METAL_PURE_FIXED_LAPS=1` (single `Relaxed` atomic byte check once initialized).
#[inline]
pub(crate) fn enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(),
    }
}

#[cold]
fn init_enabled() -> bool {
    let on = parse(victory_flags::flag_var!("VICTORY_METAL_PURE_FIXED_LAPS").as_deref());
    let state = if on { 2 } else { 1 };
    if ENABLED.compare_exchange(0, state, Ordering::Relaxed, Ordering::Relaxed).is_ok() && on {
        tracing::info!(
            "[vm-pure-fixed] enabled: pure_pass fixed-part lap diagnostics (VICTORY_METAL_PURE_FIXED_LAPS=1)"
        );
    }
    on
}

/// Starts a diagnostic timestamp when `on` is true; reads no clock when false.
/// Uses [`crate::clock_diet::start_explicit`] so it remains active under `VICTORY_METAL_CLOCK_DIET=1`.
#[inline]
#[allow(dead_code)]
pub(crate) fn start(on: bool) -> Option<Instant> {
    crate::clock_diet::start_explicit(on)
}

/// Elapsed nanoseconds since `started`, or 0 when `None`.
#[inline]
#[allow(dead_code)]
pub(crate) fn elapsed_ns(started: Option<Instant>) -> u64 {
    started.map_or(0, |t| t.elapsed().as_nanos() as u64)
}

/// Captures `t_exit = Instant::now()` and records one `pure_pass` call's laps.
#[inline]
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn finish_pass(
    boundary: bool,
    reqs: u64,
    t_entry: Option<Instant>,
    t_loop_start: Option<Instant>,
    t_loop_end: Option<Instant>,
    list_ns: u64,
    par_plan_ns: u64,
    memo_take_ns: u64,
    ledger_lock_ns: u64,
) {
    if let (Some(t_entry), Some(t_loop_start), Some(t_loop_end)) = (t_entry, t_loop_start, t_loop_end)
        && let Some(t_exit) = start(true)
    {
        let laps = PassLaps::from_timestamps(
            reqs,
            t_entry,
            t_loop_start,
            t_loop_end,
            t_exit,
            list_ns,
            par_plan_ns,
            memo_take_ns,
            ledger_lock_ns,
        );
        record_pass(boundary, &laps);
    }
}

/// Laps measured inside one `pure_pass` call (in nanoseconds).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PassLaps {
    pub(crate) reqs: u64,
    pub(crate) prologue_ns: u64,
    pub(crate) list_ns: u64,
    pub(crate) par_plan_ns: u64,
    pub(crate) memo_take_ns: u64,
    pub(crate) ledger_lock_ns: u64,
    pub(crate) loop_ns: u64,
    pub(crate) epilogue_ns: u64,
}

impl PassLaps {
    /// Computes disjoint `pure_pass` laps from monotonic boundary timestamps and
    /// prologue sub-laps. `prologue_ns` uses `saturating_sub` so clock
    /// quantization can never underflow.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_timestamps(
        reqs: u64,
        t_entry: Instant,
        t_loop_start: Instant,
        t_loop_end: Instant,
        t_exit: Instant,
        list_ns: u64,
        par_plan_ns: u64,
        memo_take_ns: u64,
        ledger_lock_ns: u64,
    ) -> Self {
        let pre_loop_ns = t_loop_start.saturating_duration_since(t_entry).as_nanos() as u64;
        let sub_prologue_ns = list_ns
            .saturating_add(par_plan_ns)
            .saturating_add(memo_take_ns)
            .saturating_add(ledger_lock_ns);
        let prologue_ns = pre_loop_ns.saturating_sub(sub_prologue_ns);
        let loop_ns = t_loop_end.saturating_duration_since(t_loop_start).as_nanos() as u64;
        let epilogue_ns = t_exit.saturating_duration_since(t_loop_end).as_nanos() as u64;
        Self {
            reqs,
            prologue_ns,
            list_ns,
            par_plan_ns,
            memo_take_ns,
            ledger_lock_ns,
            loop_ns,
            epilogue_ns,
        }
    }
}

/// One frame's accumulated counters and nanosecond lap sums.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Snapshot {
    pub(crate) calls: u64,
    pub(crate) empty_calls: u64,
    pub(crate) small_calls: u64,
    pub(crate) reqs: u64,
    pub(crate) pre_ns: u64,
    pub(crate) prologue_ns: u64,
    pub(crate) list_ns: u64,
    pub(crate) par_plan_ns: u64,
    pub(crate) memo_take_ns: u64,
    pub(crate) ledger_lock_ns: u64,
    pub(crate) loop_ns: u64,
    pub(crate) epilogue_ns: u64,
    pub(crate) post_ns: u64,
    pub(crate) heaps_lock_wait_ns: u64,
}

impl Snapshot {
    /// Formats a `[vm-pure-fixed]` or `[vm-pure-fixed-ahead]` line for `frame`.
    pub(crate) fn line(&self, tag: &str, frame: u64) -> String {
        format!(
            "[{tag}] frame={frame} calls={} empty_calls={} small_calls={} reqs={} \
             pre_us={} prologue_us={} list_us={} par_plan_us={} memo_take_us={} \
             ledger_lock_us={} loop_us={} epilogue_us={} post_us={} heaps_lock_wait_us={}",
            self.calls,
            self.empty_calls,
            self.small_calls,
            self.reqs,
            self.pre_ns / 1_000,
            self.prologue_ns / 1_000,
            self.list_ns / 1_000,
            self.par_plan_ns / 1_000,
            self.memo_take_ns / 1_000,
            self.ledger_lock_ns / 1_000,
            self.loop_ns / 1_000,
            self.epilogue_ns / 1_000,
            self.post_ns / 1_000,
            self.heaps_lock_wait_ns / 1_000,
        )
    }

    /// Sum of the non-overlapping lap fields in nanoseconds (excludes
    /// `heaps_lock_wait_ns`, which is a sub-interval of `pre_ns`).
    #[cfg(test)]
    fn non_overlapping_ns(&self) -> u64 {
        self.pre_ns
            + self.prologue_ns
            + self.list_ns
            + self.par_plan_ns
            + self.memo_take_ns
            + self.ledger_lock_ns
            + self.loop_ns
            + self.epilogue_ns
            + self.post_ns
    }

    /// Sum of the non-overlapping lap fields in microseconds (as printed).
    #[cfg(test)]
    fn non_overlapping_us(&self) -> u64 {
        self.pre_ns / 1_000
            + self.prologue_ns / 1_000
            + self.list_ns / 1_000
            + self.par_plan_ns / 1_000
            + self.memo_take_ns / 1_000
            + self.ledger_lock_ns / 1_000
            + self.loop_ns / 1_000
            + self.epilogue_ns / 1_000
            + self.post_ns / 1_000
    }
}

/// Lock-free per-role accumulator, cache-line padded to avoid false sharing
/// between the submit thread (`BOUNDARY`) and refresh-ahead helper (`AHEAD`).
#[repr(align(128))]
pub(crate) struct Accumulator {
    calls: AtomicU64,
    empty_calls: AtomicU64,
    small_calls: AtomicU64,
    reqs: AtomicU64,
    pre_ns: AtomicU64,
    prologue_ns: AtomicU64,
    list_ns: AtomicU64,
    par_plan_ns: AtomicU64,
    memo_take_ns: AtomicU64,
    ledger_lock_ns: AtomicU64,
    loop_ns: AtomicU64,
    epilogue_ns: AtomicU64,
    post_ns: AtomicU64,
    heaps_lock_wait_ns: AtomicU64,
}

impl Accumulator {
    pub(crate) const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            empty_calls: AtomicU64::new(0),
            small_calls: AtomicU64::new(0),
            reqs: AtomicU64::new(0),
            pre_ns: AtomicU64::new(0),
            prologue_ns: AtomicU64::new(0),
            list_ns: AtomicU64::new(0),
            par_plan_ns: AtomicU64::new(0),
            memo_take_ns: AtomicU64::new(0),
            ledger_lock_ns: AtomicU64::new(0),
            loop_ns: AtomicU64::new(0),
            epilogue_ns: AtomicU64::new(0),
            post_ns: AtomicU64::new(0),
            heaps_lock_wait_ns: AtomicU64::new(0),
        }
    }

    pub(crate) fn record_pass(&self, laps: &PassLaps) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if laps.reqs == 0 {
            self.empty_calls.fetch_add(1, Ordering::Relaxed);
        } else if laps.reqs <= 4 {
            self.small_calls.fetch_add(1, Ordering::Relaxed);
        }
        self.reqs.fetch_add(laps.reqs, Ordering::Relaxed);
        self.prologue_ns.fetch_add(laps.prologue_ns, Ordering::Relaxed);
        self.list_ns.fetch_add(laps.list_ns, Ordering::Relaxed);
        self.par_plan_ns.fetch_add(laps.par_plan_ns, Ordering::Relaxed);
        self.memo_take_ns.fetch_add(laps.memo_take_ns, Ordering::Relaxed);
        self.ledger_lock_ns.fetch_add(laps.ledger_lock_ns, Ordering::Relaxed);
        self.loop_ns.fetch_add(laps.loop_ns, Ordering::Relaxed);
        self.epilogue_ns.fetch_add(laps.epilogue_ns, Ordering::Relaxed);
    }

    pub(crate) fn record_caller(&self, pre_ns: u64, post_ns: u64, heaps_lock_wait_ns: u64) {
        self.pre_ns.fetch_add(pre_ns, Ordering::Relaxed);
        self.post_ns.fetch_add(post_ns, Ordering::Relaxed);
        self.heaps_lock_wait_ns.fetch_add(heaps_lock_wait_ns, Ordering::Relaxed);
    }

    pub(crate) fn take(&self) -> Snapshot {
        Snapshot {
            calls: self.calls.swap(0, Ordering::Relaxed),
            empty_calls: self.empty_calls.swap(0, Ordering::Relaxed),
            small_calls: self.small_calls.swap(0, Ordering::Relaxed),
            reqs: self.reqs.swap(0, Ordering::Relaxed),
            pre_ns: self.pre_ns.swap(0, Ordering::Relaxed),
            prologue_ns: self.prologue_ns.swap(0, Ordering::Relaxed),
            list_ns: self.list_ns.swap(0, Ordering::Relaxed),
            par_plan_ns: self.par_plan_ns.swap(0, Ordering::Relaxed),
            memo_take_ns: self.memo_take_ns.swap(0, Ordering::Relaxed),
            ledger_lock_ns: self.ledger_lock_ns.swap(0, Ordering::Relaxed),
            loop_ns: self.loop_ns.swap(0, Ordering::Relaxed),
            epilogue_ns: self.epilogue_ns.swap(0, Ordering::Relaxed),
            post_ns: self.post_ns.swap(0, Ordering::Relaxed),
            heaps_lock_wait_ns: self.heaps_lock_wait_ns.swap(0, Ordering::Relaxed),
        }
    }
}

static BOUNDARY: Accumulator = Accumulator::new();
static AHEAD: Accumulator = Accumulator::new();

#[allow(dead_code)]
pub(crate) fn record_pass(boundary: bool, laps: &PassLaps) {
    if boundary {
        BOUNDARY.record_pass(laps);
    } else {
        AHEAD.record_pass(laps);
    }
}

#[allow(dead_code)]
pub(crate) fn record_boundary_caller(pre_ns: u64, post_ns: u64, heaps_lock_wait_ns: u64) {
    BOUNDARY.record_caller(pre_ns, post_ns, heaps_lock_wait_ns);
}

#[allow(dead_code)]
pub(crate) fn record_ahead_caller(pre_ns: u64, post_ns: u64, heaps_lock_wait_ns: u64) {
    AHEAD.record_caller(pre_ns, post_ns, heaps_lock_wait_ns);
}

pub(crate) fn format_present(
    on: bool,
    frame: u64,
    boundary: &Accumulator,
    ahead: &Accumulator,
) -> Option<[String; 2]> {
    if !on {
        return None;
    }
    let b = boundary.take();
    let a = ahead.take();
    Some([b.line("vm-pure-fixed", frame), a.line("vm-pure-fixed-ahead", frame)])
}

/// Once per present: emits `[vm-pure-fixed]` and `[vm-pure-fixed-ahead]` when
/// `VICTORY_METAL_PURE_FIXED_LAPS=1`, regardless of `VICTORY_METAL_CLOCK_DIET`
/// or `VICTORY_METAL_FRAME_PROFILE`.
#[allow(dead_code)]
pub(crate) fn log_present(frame: u64) {
    if let Some([boundary_line, ahead_line]) = format_present(enabled(), frame, &BOUNDARY, &AHEAD) {
        tracing::info!("{boundary_line}");
        tracing::info!("{ahead_line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn only_one_enables_the_flag() {
        assert!(!parse(None));
        assert!(!parse(Some("")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("off")));
        assert!(!parse(Some("true")));
        assert!(!parse(Some("2")));
        assert!(parse(Some("1")));
        assert!(parse(Some(" 1\n")));
    }

    #[test]
    fn non_overlapping_laps_never_exceed_total_and_prologue_never_underflows() {
        let base = Instant::now();
        let caller_entry = base;
        let lock_start = base + Duration::from_micros(5);
        let lock_end = base + Duration::from_micros(25);
        let pass_entry = base + Duration::from_micros(30);
        let loop_start = base + Duration::from_micros(80);
        let loop_end = base + Duration::from_micros(140);
        let pass_exit = base + Duration::from_micros(160);
        let caller_exit = base + Duration::from_micros(200);

        let pre_ns = pass_entry.saturating_duration_since(caller_entry).as_nanos() as u64;
        let heaps_lock_wait_ns = lock_end.saturating_duration_since(lock_start).as_nanos() as u64;
        let post_ns = caller_exit.saturating_duration_since(pass_exit).as_nanos() as u64;
        let total_caller_ns = caller_exit.saturating_duration_since(caller_entry).as_nanos() as u64;
        let total_pass_ns = pass_exit.saturating_duration_since(pass_entry).as_nanos() as u64;

        let laps = PassLaps::from_timestamps(
            12,
            pass_entry,
            loop_start,
            loop_end,
            pass_exit,
            10_000, // list_ns
            15_000, // par_plan_ns
            5_000,  // memo_take_ns
            8_000,  // ledger_lock_ns
        );
        assert_eq!(laps.prologue_ns, 12_000);
        assert_eq!(
            laps.prologue_ns + laps.list_ns + laps.par_plan_ns + laps.memo_take_ns + laps.ledger_lock_ns
                + laps.loop_ns + laps.epilogue_ns,
            total_pass_ns
        );

        let acc = Accumulator::new();
        acc.record_pass(&laps);
        acc.record_caller(pre_ns, post_ns, heaps_lock_wait_ns);
        let snap = acc.take();
        assert!(snap.non_overlapping_ns() <= total_caller_ns);
        assert!(snap.non_overlapping_us() <= total_caller_ns / 1_000);
        assert!(snap.heaps_lock_wait_ns <= snap.pre_ns);
        assert_eq!(
            snap.line("vm-pure-fixed", 7),
            "[vm-pure-fixed] frame=7 calls=1 empty_calls=0 small_calls=0 reqs=12 \
             pre_us=30 prologue_us=12 list_us=10 par_plan_us=15 memo_take_us=5 \
             ledger_lock_us=8 loop_us=60 epilogue_us=20 post_us=40 heaps_lock_wait_us=20"
        );

        // Quantization / overshoot protection: prologue_ns saturates to 0, never underflows.
        let quantized = PassLaps::from_timestamps(
            0,
            pass_entry,
            pass_entry + Duration::from_nanos(500),
            pass_entry + Duration::from_nanos(600),
            pass_entry + Duration::from_nanos(700),
            400,
            400,
            400,
            400,
        );
        assert_eq!(quantized.prologue_ns, 0);
    }

    #[test]
    fn call_size_buckets_classify_empty_small_and_large() {
        let acc = Accumulator::new();
        for reqs in [0, 0, 1, 2, 3, 4, 5, 100] {
            acc.record_pass(&PassLaps { reqs, ..PassLaps::default() });
        }
        let snap = acc.take();
        assert_eq!(snap.calls, 8);
        assert_eq!(snap.empty_calls, 2);
        assert_eq!(snap.small_calls, 4);
        assert_eq!(snap.reqs, 1 + 2 + 3 + 4 + 5 + 100);
    }

    #[test]
    fn off_mode_produces_zero_lines_and_touches_nothing() {
        let boundary = Accumulator::new();
        let ahead = Accumulator::new();
        boundary.record_pass(&PassLaps { reqs: 3, prologue_ns: 9_000, ..PassLaps::default() });
        ahead.record_pass(&PassLaps { reqs: 0, epilogue_ns: 4_000, ..PassLaps::default() });

        assert_eq!(format_present(false, 42, &boundary, &ahead), None);

        // Off mode must not have drained either accumulator.
        let [b_line, a_line] = format_present(true, 42, &boundary, &ahead).expect("on mode emits both lines");
        assert!(b_line.starts_with("[vm-pure-fixed] frame=42 calls=1 empty_calls=0 small_calls=1 reqs=3 "));
        assert!(a_line.starts_with("[vm-pure-fixed-ahead] frame=42 calls=1 empty_calls=1 small_calls=0 reqs=0 "));

        // Subsequent frame starts cleanly from zero.
        let [b_next, a_next] = format_present(true, 43, &boundary, &ahead).expect("second frame emits both lines");
        assert!(b_next.starts_with("[vm-pure-fixed] frame=43 calls=0 empty_calls=0 small_calls=0 reqs=0 "));
        assert!(a_next.starts_with("[vm-pure-fixed-ahead] frame=43 calls=0 empty_calls=0 small_calls=0 reqs=0 "));
    }

    #[test]
    fn independent_of_clock_diet_and_frame_profile() {
        assert!(start(true).is_some());
        assert!(start(false).is_none());

        let this = include_str!("metal_pure_fixed_laps.rs");
        let code = this.split("#[cfg(test)]").next().expect("non-test code");
        assert!(!code.contains("clock_diet::on("), "E11 must remain active under VICTORY_METAL_CLOCK_DIET=1");
        assert!(!code.contains("clock_diet::start("), "E11 must use start_explicit, not diet-gated start");
        assert!(!code.contains("clock_diet::keeps("), "E11 must not gate on clock_diet::keeps");
        assert!(!code.contains("metal_frame_profile"), "E11 must not gate on VICTORY_METAL_FRAME_PROFILE");

        let frame_profile = include_str!("metal_frame_profile.rs");
        let drop_body = frame_profile
            .split("impl Drop for PresentScope")
            .nth(1)
            .expect("PresentScope::drop");
        let call_pos = drop_body
            .find("metal_pure_fixed_laps::log_present")
            .expect("PresentScope::drop must call metal_pure_fixed_laps::log_present");
        let early_ret_pos = drop_body
            .find("let Some(stage) = self.stage.take() else")
            .expect("PresentScope::drop early return when VICTORY_METAL_FRAME_PROFILE=0");
        assert!(
            call_pos < early_ret_pos,
            "metal_pure_fixed_laps::log_present must run before the VICTORY_METAL_FRAME_PROFILE=0 early return"
        );
    }
}
