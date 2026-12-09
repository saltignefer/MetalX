//! `VICTORY_METAL_PARTICLE_EMPTY_PROBE=1` (default off): how many of the
//! indirect dispatches in compute encoders headed by
//! [`PARTICLE_HEAD`] launch no group, counted by the GPU.
//!
//! The indirect translation (`indirect.metal`) already counts every
//! dispatch record by emptiness for the frame profile
//! (`indirect_dispatch_records`, `indirect_dispatch_empty`), for all
//! encoders at once. The probe turns that counting on and tags the
//! translations of the particle encoder's dispatches
//! (`IndirectBatch::tag_particle`), which count again in their own words of
//! the submission's counter, with the groups the non-empty ones launch.
//! The same translation kernel runs either way; only atomics on the counter
//! are added. Nothing is split: Apple GPUs sample timestamps at stage
//! (encoder) boundaries only, so GPU time per dispatch is not measurable
//! without new encoders, which would change the timing measured. GPU time
//! of the encoder comes from `VICTORY_METAL_GPU_PROFILE_ALL_GROUPS=1`
//! (`[vm-gpuprof-enc] head=4e7bba07ffbe5625 ... dispatches= helpers=
//! excl_us=`), to set against these counts frame by frame.
//!
//! One line per recording frame that had probed records, logged when the
//! first successful completion of a later frame arrives (with or without
//! probed records of its own), or after the shutdown drain for the last one:
//! `[vm-particle-empty] frame=F head=4e7bba07 cbs=C records=N empty=E
//! nonempty=X empty_pct=P groups=G groups_per_nonempty=Q`.
//! Off, the only cost is one cached flag check per compute encoder with
//! indirect dispatches.

use std::sync::{Mutex, OnceLock};

use super::metal_submit_plan::PARTICLE_HEAD;

/// Whether the probe is on (`VICTORY_METAL_PARTICLE_EMPTY_PROBE` = `1`,
/// `on` or `true`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_PARTICLE_EMPTY_PROBE").ok().as_deref());
        if on {
            tracing::info!(head = PARTICLE_HEAD, "Metal particle empty-dispatch probe on (VICTORY_METAL_PARTICLE_EMPTY_PROBE=1)");
        }
        on
    })
}

fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// Whether the dispatches of a compute encoder headed by `head` are tagged.
pub(crate) fn probes(head: &str) -> bool {
    enabled() && head == PARTICLE_HEAD
}

/// One recording frame's probed records, summed over its command buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FrameTally {
    frame: u64,
    cbs: u64,
    nonempty: u64,
    empty: u64,
    groups: u64,
}

impl FrameTally {
    fn line(&self) -> String {
        let records = self.nonempty + self.empty;
        let pct = if records == 0 { 0.0 } else { 100.0 * self.empty as f64 / records as f64 };
        let per = if self.nonempty == 0 { 0.0 } else { self.groups as f64 / self.nonempty as f64 };
        format!(
            "frame={} head={} cbs={} records={records} empty={} nonempty={} empty_pct={pct:.1} groups={} groups_per_nonempty={per:.1}",
            self.frame, &PARTICLE_HEAD[..8], self.cbs, self.empty, self.nonempty, self.groups,
        )
    }
}

/// The frame being summed; completions arrive in submission order.
#[derive(Debug, Default)]
struct Tally {
    current: Option<FrameTally>,
}

impl Tally {
    /// Adds one command buffer's counts of recording frame `frame`; returns
    /// the line of the frame it closes. A completion of a later frame closes
    /// the open one even with no probed records; only one with records opens
    /// a frame. A late command buffer of an earlier frame joins the open one.
    fn add(&mut self, frame: u64, nonempty: u32, empty: u32, groups: u32) -> Option<String> {
        let closed = if self.current.is_some_and(|open| frame > open.frame) {
            self.current.take().map(|done| done.line())
        } else {
            None
        };
        if nonempty == 0 && empty == 0 {
            return closed;
        }
        let open = self.current.get_or_insert(FrameTally { frame, ..FrameTally::default() });
        open.cbs += 1;
        open.nonempty += u64::from(nonempty);
        open.empty += u64::from(empty);
        open.groups += u64::from(groups);
        closed
    }

    /// Closes the open frame, if any.
    fn flush(&mut self) -> Option<String> {
        self.current.take().map(|done| done.line())
    }
}

static TALLY: Mutex<Tally> = Mutex::new(Tally { current: None });

fn tally() -> std::sync::MutexGuard<'static, Tally> {
    TALLY.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn log(line: Option<String>) {
    if let Some(line) = line {
        tracing::info!("[vm-particle-empty] {line}");
    }
}

/// Counts one successfully completed command buffer of recording frame
/// `frame`: its probed records (`IndirectCounts::particle_*`), zero when it
/// had none or no counter. Called for every successful completion, so a
/// later frame closes the open one.
pub(crate) fn note(frame: u64, nonempty: u32, empty: u32, groups: u32) {
    if enabled() {
        log(tally().add(frame, nonempty, empty, groups));
    }
}

/// Logs the open frame after the completions have drained (shutdown).
pub(crate) fn flush() {
    if enabled() {
        log(tally().flush());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_explicit_on_turns_the_probe_on() {
        for on in ["1", " on ", "TRUE"] {
            assert!(parse(Some(on)), "{on:?}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("2"), Some("shadow")] {
            assert!(!parse(off), "{off:?}");
        }
    }

    #[test]
    fn a_frame_closes_when_a_later_frame_completes() {
        let mut tally = Tally::default();
        assert_eq!(tally.add(7, 100, 250, 1_000), None);
        assert_eq!(tally.add(7, 22, 14, 40), None);
        // A zero-record late command buffer of frame 6 does not increment `cbs`.
        assert_eq!(tally.add(6, 0, 0, 0), None);
        let line = tally.add(8, 1, 1, 3).expect("frame 7 closed");
        assert_eq!(line,
            "frame=7 head=4e7bba07 cbs=2 records=386 empty=264 nonempty=122 empty_pct=68.4 groups=1040 groups_per_nonempty=8.5");
        assert_eq!(tally.current, Some(FrameTally { frame: 8, cbs: 1, nonempty: 1, empty: 1, groups: 3 }));
    }

    #[test]
    fn a_completion_without_records_closes_the_frame_before_it() {
        let mut tally = Tally::default();
        assert_eq!(tally.add(4, 0, 0, 0), None);
        assert_eq!(tally.current, None);
        assert_eq!(tally.add(5, 3, 1, 6), None);
        assert_eq!(tally.add(5, 0, 0, 0), None);
        let line = tally.add(6, 0, 0, 0).expect("frame 5 closed");
        assert_eq!(line,
            "frame=5 head=4e7bba07 cbs=1 records=4 empty=1 nonempty=3 empty_pct=25.0 groups=6 groups_per_nonempty=2.0");
        assert_eq!(tally.current, None);
        assert_eq!(tally.add(7, 0, 0, 0), None);
    }

    #[test]
    fn the_drain_flushes_the_last_frame() {
        let mut tally = Tally::default();
        assert_eq!(tally.flush(), None);
        assert_eq!(tally.add(9, 2, 2, 4), None);
        assert_eq!(tally.flush().expect("frame 9 flushed"),
            "frame=9 head=4e7bba07 cbs=1 records=4 empty=2 nonempty=2 empty_pct=50.0 groups=4 groups_per_nonempty=2.0");
        assert_eq!(tally.current, None);
        assert_eq!(tally.flush(), None);
    }

    #[test]
    fn an_all_empty_frame_has_no_groups_per_record() {
        let tally = FrameTally { frame: 1, cbs: 1, nonempty: 0, empty: 5, groups: 0 };
        assert_eq!(tally.line(),
            "frame=1 head=4e7bba07 cbs=1 records=5 empty=5 nonempty=0 empty_pct=100.0 groups=0 groups_per_nonempty=0.0");
    }
}
