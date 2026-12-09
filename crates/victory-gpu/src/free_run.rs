//! The title's free run: how fast it presents when the Metal backend does
//! no GPU work, and how long title threads are blocked in our calls.
//!
//! `VICTORY_METAL_NULL_SUBMIT_FROM_3D=<n>` (n ≥ 1) opens a window at the
//! n-th presented 3D frame. From then on each title `PresentX` logs a
//! `free-run frame` line: the time since the previous `PresentX` and what
//! our calls blocked since then. Every 30 window frames a `free-run window`
//! line sums up the intervals after the first [`SETTLE`] window frames.
//!
//! `VICTORY_METAL_NULL_SUBMIT=<rung>` says what the Metal backend does with
//! the title's work inside the window:
//! - unset or `0`: what it always does; the window only measures;
//! - `1`, null: nothing is refreshed, encoded or committed, and nothing is
//!   presented (the window keeps the last real picture). Fences, events,
//!   value writes, copies between title buffers, timestamps and query
//!   results happen on the CPU in queue order, as the drain reaches them.
//!   Work only shaders produce is never made.
//! - `2`, unrecorded: as `1`, and the title's draws and dispatches are not
//!   recorded either (`metal_record_draw` / `metal_record_dispatch` return
//!   at once, counted as null draws and dispatches). The difference of the
//!   window's p50 between `1` and `2` is the most any recording lever can
//!   take off the null floor.
//!
//! Without `VICTORY_METAL_NULL_SUBMIT_FROM_3D` nothing here reads the clock
//! or logs, and the backend runs as before.
#![cfg_attr(not(windows), allow(dead_code))]

pub mod threads;
pub mod xmem;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Window frames left out of the summary: work queued before the window
/// opened still drains through them.
pub(crate) const SETTLE: u64 = 8;
/// Window frames between two summaries.
const SUMMARY_EVERY: u64 = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rung {
    /// The window measures; the backend does all its work.
    Measure,
    /// The backend is a null sink in the window.
    Null,
    /// A null sink that does not record draws and dispatches either.
    Unrecorded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub(crate) from_3d: u64,
    pub(crate) rung: Rung,
}

/// `from_3d` and `rung` as the two switches give them. `Ok(None)`: off.
pub(crate) fn parse(from_3d: Option<&str>, rung: Option<&str>) -> Result<Option<Config>, String> {
    fn set(value: Option<&str>) -> Option<&str> {
        value.map(str::trim).filter(|v| !v.is_empty() && *v != "0")
    }
    let rung = match set(rung) {
        None => Rung::Measure,
        Some("1") => Rung::Null,
        Some("2") => Rung::Unrecorded,
        Some(other) => return Err(format!("VICTORY_METAL_NULL_SUBMIT={other}: expected 0, 1 or 2")),
    };
    let Some(from) = set(from_3d) else {
        return match rung {
            Rung::Measure => Ok(None),
            Rung::Null => Err("VICTORY_METAL_NULL_SUBMIT=1 needs VICTORY_METAL_NULL_SUBMIT_FROM_3D=<n>".into()),
            Rung::Unrecorded => Err("VICTORY_METAL_NULL_SUBMIT=2 needs VICTORY_METAL_NULL_SUBMIT_FROM_3D=<n>".into()),
        };
    };
    let from_3d = from.parse::<u64>()
        .map_err(|_| format!("VICTORY_METAL_NULL_SUBMIT_FROM_3D={from}: expected a 3D frame number"))?;
    Ok(Some(Config { from_3d, rung }))
}

fn config() -> Option<Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let from = victory_flags::flag_var!("VICTORY_METAL_NULL_SUBMIT_FROM_3D");
        let rung = victory_flags::flag_var!("VICTORY_METAL_NULL_SUBMIT");
        match parse(from.as_deref(), rung.as_deref()) {
            Ok(config) => {
                if let Some(config) = config {
                    tracing::info!(from_3d = config.from_3d, rung = ?config.rung, "free run: window armed (measurement only)");
                }
                config
            }
            Err(error) => {
                tracing::warn!(%error, "free run: switch ignored");
                None
            }
        }
    })
}

/// Whether the free-run switches are on (the window may not be open yet).
pub(crate) fn enabled() -> bool {
    config().is_some()
}

static WINDOW: AtomicBool = AtomicBool::new(false);
static NULL: AtomicBool = AtomicBool::new(false);
static UNRECORDED: AtomicBool = AtomicBool::new(false);

/// Whether the Metal backend is a null sink now.
pub(crate) fn null_sink() -> bool {
    NULL.load(Ordering::Acquire)
}

/// Whether the title's draws and dispatches go unrecorded now (rung `2`).
pub(crate) fn unrecorded() -> bool {
    UNRECORDED.load(Ordering::Acquire)
}

/// After a present: `frames_3d` 3D frames have been presented. Opens the
/// window (and the null sink) at the configured frame.
pub(crate) fn presented_3d(frames_3d: u64) {
    let Some(config) = config() else { return };
    if frames_3d < config.from_3d || WINDOW.load(Ordering::Acquire) {
        return;
    }
    // The null sink first: a title present that sees the window open
    // counts its frame as null.
    if config.rung == Rung::Unrecorded {
        UNRECORDED.store(true, Ordering::Release);
        NULL.store(true, Ordering::Release);
        tracing::warn!(frames_3d, "free run: the Metal backend is a null sink from here and records no draws or dispatches: \
            nothing is encoded or presented, the picture stays frozen on purpose (VICTORY_METAL_NULL_SUBMIT=2)");
    }
    if config.rung == Rung::Null {
        NULL.store(true, Ordering::Release);
        tracing::warn!(frames_3d, "free run: the Metal backend is a null sink from here: \
            nothing is encoded or presented, the picture stays frozen on purpose (VICTORY_METAL_NULL_SUBMIT=1)");
    }
    threads::window_open();
    WINDOW.store(true, Ordering::Release);
    tracing::info!(frames_3d, rung = ?config.rung, "free run: window open");
}

/// What a title thread was blocked in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// All of `PresentX`, the two below included.
    Present = 0,
    /// `PresentX` waiting for the submit mailbox to take its frame.
    PresentQueue,
    /// `PresentX` waiting for earlier frames' host value writes.
    HostValues,
    /// A blocking `SetEventOnCompletion` (null event).
    Fence,
    /// From `SetEventOnCompletion` with an event to the signal that sets
    /// it: the most a title wait on that event can take.
    FenceEvent,
    /// `WaitFrameEventX`-style frame pacing waits (`crate::frame`).
    FrameEvent,
    /// A thread other than the submit thread waiting for it (a drain, a
    /// direct release, a reclaim).
    SubmitSync,
}

const WAITS: usize = 7;
static WAIT_US: [AtomicU64; WAITS] = [const { AtomicU64::new(0) }; WAITS];
static WAIT_N: [AtomicU64; WAITS] = [const { AtomicU64::new(0) }; WAITS];

fn add(kind: Wait, us: u64) {
    WAIT_US[kind as usize].fetch_add(us, Ordering::Relaxed);
    WAIT_N[kind as usize].fetch_add(1, Ordering::Relaxed);
}

/// Times a blocking call while the switches are on; reads no clock when off.
pub(crate) struct Waiting(Option<(Wait, Instant)>);

impl Waiting {
    pub(crate) fn new(kind: Wait) -> Self {
        Self(enabled().then(|| (kind, Instant::now())))
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        if let Some((kind, start)) = self.0 {
            add(kind, start.elapsed().as_micros() as u64);
        }
    }
}

fn start() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// A start time to keep with a pending wait: 0 while the switches are off.
pub(crate) fn stamp() -> u64 {
    if !enabled() { return 0; }
    start().elapsed().as_micros() as u64 + 1
}

/// A wait that began at `stamp` ([`stamp`]) has ended.
pub(crate) fn waited_since(kind: Wait, stamp: u64) {
    if stamp == 0 { return; }
    add(kind, (start().elapsed().as_micros() as u64 + 1).saturating_sub(stamp));
}

static NULL_DRAWS: AtomicU64 = AtomicU64::new(0);
static NULL_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static FORCED_WAITS: AtomicU64 = AtomicU64::new(0);

/// The null sink dropped `draws` draws and `dispatches` dispatches.
pub(crate) fn note_null(draws: u64, dispatches: u64) {
    NULL_DRAWS.fetch_add(draws, Ordering::Relaxed);
    NULL_DISPATCHES.fetch_add(dispatches, Ordering::Relaxed);
}

/// A queue passed a memory wait at `address` that nothing met.
pub(crate) fn note_forced_wait(address: usize, wait: &dyn std::fmt::Debug) {
    if !enabled() { return; }
    FORCED_WAITS.fetch_add(1, Ordering::Relaxed);
    threads::note_forced(address, wait);
}

/// `count`, p50, p90 and max of `values` (nearest rank); `None` if empty.
pub(crate) fn spread(values: &[f64]) -> Option<(usize, f64, f64, f64)> {
    if values.is_empty() { return None; }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = |p: f64| sorted[((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len()) - 1];
    Some((sorted.len(), rank(0.5), rank(0.9), sorted[sorted.len() - 1]))
}

struct Window {
    last: Option<Instant>,
    frames: u64,
    /// Settled frames: interval ms, and the blocked us of each [`Wait`].
    intervals: Vec<f64>,
    blocked: [u64; WAITS],
}

static STATE: Mutex<Window> = Mutex::new(Window { last: None, frames: 0, intervals: Vec::new(), blocked: [0; WAITS] });

/// At the title's `PresentX` of `frame`, before it does anything else.
pub(crate) fn title_present(frame: u64, frames_3d: u64) {
    if !enabled() { return; }
    let now = Instant::now();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let interval = state.last.replace(now).map(|last| now.duration_since(last));
    let us: [u64; WAITS] = std::array::from_fn(|i| WAIT_US[i].swap(0, Ordering::Relaxed));
    let n: [u64; WAITS] = std::array::from_fn(|i| WAIT_N[i].swap(0, Ordering::Relaxed));
    let draws = NULL_DRAWS.swap(0, Ordering::Relaxed);
    let dispatches = NULL_DISPATCHES.swap(0, Ordering::Relaxed);
    let forced = FORCED_WAITS.swap(0, Ordering::Relaxed);
    let Some(interval) = interval.filter(|_| WINDOW.load(Ordering::Acquire)) else { return };
    state.frames += 1;
    let window_frame = state.frames;
    threads::frame(frame, window_frame, interval.as_nanos() as u64, window_frame > SETTLE);
    tracing::info!(
        frame, frames_3d, window_frame, null = null_sink(),
        interval_us = interval.as_micros() as u64,
        present_us = us[Wait::Present as usize],
        present_queue_us = us[Wait::PresentQueue as usize],
        host_values_us = us[Wait::HostValues as usize],
        fence_us = us[Wait::Fence as usize], fence_n = n[Wait::Fence as usize],
        fence_event_us = us[Wait::FenceEvent as usize], fence_event_n = n[Wait::FenceEvent as usize],
        frame_wait_us = us[Wait::FrameEvent as usize], frame_wait_n = n[Wait::FrameEvent as usize],
        submit_sync_us = us[Wait::SubmitSync as usize], submit_sync_n = n[Wait::SubmitSync as usize],
        null_draws = draws, null_dispatches = dispatches, forced_waits = forced,
        "free-run frame"
    );
    if window_frame <= SETTLE { return; }
    state.intervals.push(interval.as_secs_f64() * 1000.0);
    for (sum, us) in state.blocked.iter_mut().zip(us) { *sum += us; }
    if window_frame.is_multiple_of(SUMMARY_EVERY)
        && let Some((count, p50, p90, max)) = spread(&state.intervals)
    {
        let per_frame = |kind: Wait| format!("{:.2}", state.blocked[kind as usize] as f64 / 1000.0 / count as f64);
        tracing::info!(
            frame, frames_3d, null = null_sink(), settle = SETTLE, count,
            p50_ms = format!("{p50:.2}"), p90_ms = format!("{p90:.2}"), max_ms = format!("{max:.2}"),
            mean_ms = format!("{:.2}", state.intervals.iter().sum::<f64>() / count as f64),
            present_ms = per_frame(Wait::Present),
            present_queue_ms = per_frame(Wait::PresentQueue),
            host_values_ms = per_frame(Wait::HostValues),
            fence_ms = per_frame(Wait::Fence),
            fence_event_ms = per_frame(Wait::FenceEvent),
            frame_wait_ms = per_frame(Wait::FrameEvent),
            submit_sync_ms = per_frame(Wait::SubmitSync),
            "free-run window (title PresentX intervals after the settle frames; blocked ms per frame)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_without_the_window_frame() {
        assert_eq!(parse(None, None), Ok(None));
        assert_eq!(parse(Some("0"), Some("0")), Ok(None));
        assert_eq!(parse(Some(" "), None), Ok(None));
        assert!(parse(None, Some("1")).is_err(), "a null sink needs its frame");
    }

    #[test]
    fn rungs() {
        assert_eq!(parse(Some("30"), None), Ok(Some(Config { from_3d: 30, rung: Rung::Measure })));
        assert_eq!(parse(Some("30"), Some("0")), Ok(Some(Config { from_3d: 30, rung: Rung::Measure })));
        assert_eq!(parse(Some(" 30 "), Some("1")), Ok(Some(Config { from_3d: 30, rung: Rung::Null })));
        assert_eq!(parse(Some("30"), Some("2")), Ok(Some(Config { from_3d: 30, rung: Rung::Unrecorded })));
        assert!(parse(None, Some("2")).is_err(), "an unrecorded sink needs its frame");
        assert!(parse(Some("30"), Some("3")).is_err());
        assert!(parse(Some("thirty"), Some("1")).is_err());
    }

    #[test]
    fn spread_is_nearest_rank() {
        assert_eq!(spread(&[]), None);
        assert_eq!(spread(&[5.0]), Some((1, 5.0, 5.0, 5.0)));
        let values: Vec<f64> = (1..=10).rev().map(f64::from).collect();
        assert_eq!(spread(&values), Some((10, 5.0, 9.0, 10.0)));
        let values: Vec<f64> = (1..=11).map(f64::from).collect();
        assert_eq!(spread(&values), Some((11, 6.0, 10.0, 11.0)));
    }

    #[test]
    fn stamps_are_zero_and_ignored_while_off() {
        // The test process sets neither switch.
        assert_eq!(stamp(), 0);
        waited_since(Wait::FenceEvent, 0);
        assert_eq!(WAIT_N[Wait::FenceEvent as usize].load(Ordering::Relaxed), 0);
        assert!(Waiting::new(Wait::Fence).0.is_none());
    }
}
