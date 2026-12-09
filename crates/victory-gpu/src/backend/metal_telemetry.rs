//! Dropped Metal work, grouped by shader hash (or by name for unsupported calls).
#![cfg(any(windows, test))]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, TryLockError};

const SHARDS: usize = 8;
const REPORT_INTERVAL: u64 = 120;
/// While fewer 3D frames than [`REPORT_INTERVAL`] have been presented (a
/// slow first scene runs a few dozen), a report every this many frames, and
/// one at the first 3D frame: otherwise a short 3D stretch between two
/// multiples of 120 reports nothing.
const EARLY_3D_INTERVAL: u64 = 15;
const TOP_N: usize = 3;

/// When a report is due: until the first one is given every frame, then
/// every [`REPORT_INTERVAL`] frames, and more often around the first 3D
/// frames ([`EARLY_3D_INTERVAL`]). Shared with the ambient stand-in's line.
pub(super) struct Cadence {
    reported: bool,
    saw_3d: bool,
}

impl Cadence {
    pub(super) const fn new() -> Self {
        Self { reported: false, saw_3d: false }
    }

    /// Whether frame `frame`, with `frames_3d` 3D frames presented so far,
    /// is due a report.
    pub(super) fn due(&mut self, frame: u64, frames_3d: u64) -> bool {
        let first_3d = frames_3d > 0 && !self.saw_3d;
        self.saw_3d |= frames_3d > 0;
        let early_3d = frames_3d > 0 && frames_3d < REPORT_INTERVAL && frame.is_multiple_of(EARLY_3D_INTERVAL);
        !self.reported || first_3d || early_3d || frame.is_multiple_of(REPORT_INTERVAL)
    }

    /// A report was given.
    pub(super) fn reported(&mut self) {
        self.reported = true;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DropKind {
    Compute,
    Draw,
    Mesh,
    Unimplemented,
}

impl DropKind {
    fn label(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Draw => "draw",
            Self::Mesh => "mesh",
            Self::Unimplemented => "unimplemented",
        }
    }
}

#[derive(Default)]
struct Tally {
    window: u64,
    total: u64,
}

struct Shard {
    frame: [u64; 4],
    by_kind_and_reason: BTreeMap<(DropKind, &'static str), HashMap<Box<str>, Tally>>,
}

impl Shard {
    const fn new() -> Self {
        Self {
            frame: [0; 4],
            by_kind_and_reason: BTreeMap::new(),
        }
    }
}

struct Telemetry {
    shards: [Mutex<Shard>; SHARDS],
    cadence: Mutex<Cadence>,
    pending: [AtomicU64; SHARDS],
    seen_reasons: Mutex<BTreeSet<(DropKind, &'static str)>>,
    has_new_reason: AtomicBool,
    closed: AtomicBool,
    last_frame: AtomicU64,
}

impl Telemetry {
    const fn new() -> Self {
        Self {
            shards: [const { Mutex::new(Shard::new()) }; SHARDS],
            cadence: Mutex::new(Cadence::new()),
            pending: [const { AtomicU64::new(0) }; SHARDS],
            seen_reasons: Mutex::new(BTreeSet::new()),
            has_new_reason: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            last_frame: AtomicU64::new(0),
        }
    }

    fn record(&self, kind: DropKind, id: Option<&str>, reason: &'static str, count: u64) {
        if count == 0 {
            return;
        }
        let id = id.unwrap_or("unknown");
        let mut hash = DefaultHasher::new();
        id.hash(&mut hash);
        let index = hash.finish() as usize % SHARDS;
        let mut shard = self.shards[index].lock().unwrap_or_else(|e| e.into_inner());
        if self.closed.load(Ordering::Relaxed) {
            return;
        }
        shard.frame[kind as usize] += count;
        let key = (kind, reason);
        let offenders = shard.by_kind_and_reason.entry(key).or_insert_with(|| {
            // A reason can occur in several shader shards but only triggers one early report.
            let mut seen = self.seen_reasons.lock().unwrap_or_else(|e| e.into_inner());
            if seen.insert(key) {
                self.has_new_reason.store(true, Ordering::Relaxed);
            }
            HashMap::new()
        });
        let tally = match offenders.get_mut(id) {
            Some(tally) => tally,
            None => offenders.entry(id.into()).or_default(),
        };
        tally.window += count;
        tally.total += count;
        self.pending[index].fetch_add(count, Ordering::Relaxed);
    }

    fn finish_frame(&self, frame: u64, frames_3d: u64) -> Option<String> {
        let mut cadence = self.cadence.lock().unwrap_or_else(|e| e.into_inner());
        if self.closed.load(Ordering::Relaxed) {
            return None;
        }
        self.last_frame.store(frame, Ordering::Relaxed);
        let new_reason = self.has_new_reason.swap(false, Ordering::Relaxed);
        let report = cadence.due(frame, frames_3d) || new_reason;
        let summary = self.summarize(report, false);
        if summary.is_some() {
            cadence.reported();
        }
        summary
    }

    fn flush_window(&self) -> Option<(u64, String)> {
        if self.closed.swap(true, Ordering::Relaxed) {
            return None;
        }
        let summary = self.summarize(true, true)?;
        Some((self.last_frame.load(Ordering::Relaxed), summary))
    }

    fn summarize(&self, report: bool, flushing: bool) -> Option<String> {
        let mut frame_totals = [0; 4];
        let mut window_totals = [0; 4];
        let mut cumulative_totals = [0; 4];
        let mut offenders = [const { Vec::new() }; 4];
        let mut shutdown_pending = 0;
        for (shard, pending) in self.shards.iter().zip(&self.pending) {
            let mut shard = if flushing {
                match shard.try_lock() {
                    Ok(shard) => shard,
                    Err(TryLockError::Poisoned(e)) => e.into_inner(),
                    Err(TryLockError::WouldBlock) => {
                        // Retain the drop count even when the offender details are locked.
                        shutdown_pending += pending.swap(0, Ordering::Relaxed);
                        continue;
                    }
                }
            } else {
                shard.lock().unwrap_or_else(|e| e.into_inner())
            };
            for (total, count) in frame_totals
                .iter_mut()
                .zip(std::mem::take(&mut shard.frame))
            {
                *total += count;
            }
            if !report {
                continue;
            }
            let report_details = pending.swap(0, Ordering::Relaxed) != 0;
            for (&(kind, reason), counts) in &mut shard.by_kind_and_reason {
                let i = kind as usize;
                for (id, tally) in counts {
                    let window = std::mem::take(&mut tally.window);
                    cumulative_totals[i] += tally.total;
                    if report_details && window != 0 {
                        window_totals[i] += window;
                        offenders[i].push((window, id.clone(), reason, tally.total));
                    }
                }
            }
        }
        if window_totals == [0; 4] && shutdown_pending == 0 {
            return None;
        }
        let mut summary = String::new();
        let kinds = [
            DropKind::Compute,
            DropKind::Draw,
            DropKind::Mesh,
            DropKind::Unimplemented,
        ];
        for (i, kind) in kinds.into_iter().enumerate() {
            if i != 0 {
                summary.push(' ');
            }
            let _ = write!(
                summary,
                "{}={}/{}/{}",
                kind.label(),
                frame_totals[i],
                window_totals[i],
                cumulative_totals[i]
            );
            if offenders[i].is_empty() {
                continue;
            }
            offenders[i].sort_unstable_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(b.2))
            });
            summary.push('[');
            for (rank, (window, id, reason, total)) in offenders[i].iter().take(TOP_N).enumerate() {
                if rank != 0 {
                    summary.push(',');
                }
                let _ = write!(summary, "{id}/{reason}={window}/{total}");
            }
            summary.push(']');
        }
        if shutdown_pending != 0 {
            let _ = write!(summary, " shutdown_pending={shutdown_pending}");
        }
        Some(summary)
    }
}

#[cfg(windows)]
static TELEMETRY: Telemetry = Telemetry::new();

/// Record at the point work is dropped. Pass the logged shader hash, or
/// the method name for an unsupported call. Use a stable reason label.
#[cfg(windows)]
pub(crate) fn record(kind: DropKind, id: Option<&str>, reason: &'static str, count: u64) {
    // Whatever the dropped work would have written may be indirect arguments.
    super::metal_direct_indirect::note_drop(super::metal_direct_indirect::DropSite::Telemetry);
    TELEMETRY.record(kind, id, reason, count);
}

#[cfg(windows)]
pub(crate) fn unimplemented(method: &str, reason: &'static str) {
    if super::metal::mode().is_on() {
        record(DropKind::Unimplemented, Some(method), reason, 1);
    }
}

#[cfg(windows)]
pub(crate) fn finish_frame(frame: u64) {
    let frames_3d = super::metal_render::three_d_frame_count();
    if let Some(summary) = TELEMETRY.finish_frame(frame, frames_3d) {
        tracing::info!(frame, frames_3d, %summary, "Metal dropped work (frame/window/total, top by window/total)");
    }
    super::metal_ambient::finish_frame(frame, frames_3d);
    super::metal_picture::finish_frame(frame);
    super::metal_lever_telemetry::finish_frame(frame);
}

#[cfg(windows)]
pub(crate) fn flush() {
    if let Some((frame, summary)) = TELEMETRY.flush_window() {
        tracing::info!(frame, %summary, "Metal dropped work (frame/window/total, top by window/total)");
    }
}

#[cfg(test)]
mod tests {
    use super::DropKind::*;
    use super::*;

    #[test]
    fn reports_the_first_drop_then_every_120_frames_with_new_drops() {
        let telemetry = Telemetry::new();
        assert_eq!(telemetry.finish_frame(1, 0), None);
        telemetry.record(Compute, Some("abc"), "no_pipeline", 2);
        assert_eq!(
            telemetry.finish_frame(2, 0).as_deref(),
            Some("compute=2/2/2[abc/no_pipeline=2/2] draw=0/0/0 mesh=0/0/0 unimplemented=0/0/0")
        );

        telemetry.record(Compute, Some("abc"), "no_pipeline", 7);
        assert_eq!(telemetry.finish_frame(119, 0), None);
        telemetry.record(Compute, Some("abc"), "no_pipeline", 1);
        telemetry.record(Compute, Some("abc"), "missing_root", 1);
        telemetry.record(Draw, Some("def"), "no_encoder", 4);
        telemetry.record(Mesh, None, "no_pipeline", 1);
        telemetry.record(Unimplemented, Some("DispatchRays"), "D3D12-only", 2);
        telemetry.record(Unimplemented, Some("queue:0xb8"), "E_NOTIMPL", 1);
        assert_eq!(
            telemetry.finish_frame(120, 0).as_deref(),
            Some(concat!(
                "compute=2/9/11[abc/no_pipeline=8/10,abc/missing_root=1/1] ",
                "draw=4/4/4[def/no_encoder=4/4] mesh=1/1/1[unknown/no_pipeline=1/1] ",
                "unimplemented=3/3/3[DispatchRays/D3D12-only=2/2,queue:0xb8/E_NOTIMPL=1/1]"
            ))
        );
        assert_eq!(telemetry.finish_frame(240, 0), None);
    }

    #[test]
    fn new_reason_reports_between_intervals_and_repeats_flush_once() {
        let telemetry = Telemetry::new();
        telemetry.record(Compute, Some("abc"), "no_pipeline", 1);
        assert!(telemetry.finish_frame(12859, 0).is_some());
        telemetry.record(Compute, Some("abc"), "missing_root", 2);
        assert_eq!(
            telemetry.finish_frame(12860, 0).as_deref(),
            Some("compute=2/2/3[abc/missing_root=2/2] draw=0/0/0 mesh=0/0/0 unimplemented=0/0/0")
        );

        telemetry.record(Compute, Some("def"), "missing_root", 3);
        assert_eq!(telemetry.finish_frame(12861, 0), None);
        let (frame, summary) = telemetry.flush_window().unwrap();
        assert_eq!(frame, 12861);
        assert_eq!(
            summary,
            "compute=0/3/6[def/missing_root=3/3] draw=0/0/0 mesh=0/0/0 unimplemented=0/0/0"
        );
        assert_eq!(telemetry.flush_window(), None);
    }

    #[test]
    fn flush_reports_buffered_drops_while_offender_details_are_locked() {
        let telemetry = Telemetry::new();
        telemetry.record(Draw, Some("abc"), "no_pipeline", 4);
        let _locked_shards = telemetry
            .shards
            .each_ref()
            .map(|shard| shard.lock().unwrap());
        let (frame, summary) = telemetry.flush_window().unwrap();
        assert_eq!(frame, 0);
        assert!(summary.ends_with(" shutdown_pending=4"));
        assert_eq!(telemetry.flush_window(), None);
    }

    #[test]
    fn top_three_are_ranked_by_window_count_then_hash_and_reason() {
        let telemetry = Telemetry::new();
        for (hash, reason, count) in [
            ("ffff", "no_pipeline", 1),
            ("ffff", "no_encoder", 3),
            ("aaaa", "no_pipeline", 3),
            ("aaaa", "no_encoder", 3),
            ("1234", "no_pipeline", 4),
        ] {
            telemetry.record(Draw, Some(hash), reason, count);
        }
        assert_eq!(
            telemetry.finish_frame(1, 0).as_deref(),
            Some(concat!(
                "compute=0/0/0 draw=14/14/14",
                "[1234/no_pipeline=4/4,aaaa/no_encoder=3/3,aaaa/no_pipeline=3/3] ",
                "mesh=0/0/0 unimplemented=0/0/0"
            ))
        );
    }

    #[test]
    fn concurrent_recorders_add_to_the_same_hash_without_losing_counts() {
        let telemetry = Telemetry::new();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..250 {
                        telemetry.record(Compute, Some("abc"), "no_pipeline", 1);
                    }
                });
            }
        });
        assert_eq!(
            telemetry.finish_frame(1, 0).as_deref(),
            Some(concat!(
                "compute=1000/1000/1000[abc/no_pipeline=1000/1000] ",
                "draw=0/0/0 mesh=0/0/0 unimplemented=0/0/0"
            ))
        );
    }

    /// The first 3D frame reports at once, and while fewer than 120 3D
    /// frames were presented every 15 frames do; then every 120 again.
    #[test]
    fn early_3d_frames_report_every_15_frames() {
        let telemetry = Telemetry::new();
        telemetry.record(Draw, Some("abc"), "no_pipeline", 1);
        assert!(telemetry.finish_frame(1, 0).is_some());
        for (frame, frames_3d, due) in [
            (12_859, 0, false),
            (12_861, 1, true),
            (12_862, 2, false),
            (12_870, 10, true),
            (12_871, 11, false),
            (12_885, 25, true),
            (12_960, 100, true),
            (13_005, 145, false),
            (13_080, 220, true),
        ] {
            telemetry.record(Draw, Some("abc"), "no_pipeline", 1);
            assert_eq!(telemetry.finish_frame(frame, frames_3d).is_some(), due, "frame {frame}, 3D {frames_3d}");
        }
    }

    #[test]
    fn cadence_reports_every_frame_until_the_first_report() {
        let mut cadence = Cadence::new();
        assert!(cadence.due(7, 0) && cadence.due(8, 0));
        cadence.reported();
        assert!(!cadence.due(9, 0));
        assert!(cadence.due(240, 0));
        assert!(cadence.due(241, 1), "the first 3D frame");
        assert!(!cadence.due(242, 2));
        assert!(cadence.due(255, 3));
        assert!(!cadence.due(255, 120), "from 120 3D frames on: every 120");
    }
}
