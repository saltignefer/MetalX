//! W12-174 `VICTORY_METAL_CLOCK_DIET=1` (off by default): the hot
//! telemetry timers read no clock.
//!
//! Under Wine and Rosetta one `Instant::now()` costs about 400 ns. The
//! timers this lever turns off run per slot, per draw, per lock or per
//! batch and only feed counters (`*_ns`, `*_us`, `*_ms` columns); on a
//! heavy frame they read the clock thousands of times, some of them with
//! `VICTORY_METAL_FRAME_PROFILE=0`. With the lever on those columns read
//! 0; their counts are kept.
//!
//! Untouched: the frame profile's stage scopes (`wall_ms`, `submit_*_ms`,
//! `encode_*_ms`, `present_ms`, ...: a few dozen reads a frame, and only
//! with the profile on), the deferred batch laps, levers that exist only to
//! time (`VICTORY_METAL_ENCODE_PHASES`, the direct census, the free-run
//! timers), and every clock read that decides something: deadlines,
//! watchdogs, stall detectors, yields and back-offs, eviction ages, frame
//! pacing, the splash gate, PSO and queue waits.

use std::sync::OnceLock;
use std::time::Instant;

/// Whether `VICTORY_METAL_CLOCK_DIET=1`, read once.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_CLOCK_DIET").ok().as_deref());
        if on {
            tracing::info!("Metal: hot telemetry timers read no clock (VICTORY_METAL_CLOCK_DIET=1)");
        }
        on
    })
}

/// `1` turns the lever on; anything else (unset, `0`, garbage) leaves it off.
fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether a hot telemetry timer that would read the clock (`timed`) does.
#[inline]
pub fn keeps(timed: bool) -> bool {
    keeps_with(on(), timed)
}

#[inline]
pub(crate) fn keeps_with(diet: bool, timed: bool) -> bool {
    timed && !diet
}

/// A hot telemetry timer's start: now when `timed` and the lever is off.
#[inline]
pub fn start(timed: bool) -> Option<Instant> {
    start_with(on(), timed, Instant::now)
}

/// Start for an explicitly enabled diagnostic timer (e.g. `VICTORY_METAL_PURE_FIXED_LAPS=1`)
/// that is meant to measure alongside `VICTORY_METAL_CLOCK_DIET=1`.
#[inline]
pub fn start_explicit(timed: bool) -> Option<Instant> {
    timed.then(Instant::now)
}

#[inline]
fn start_with(diet: bool, timed: bool, clock: impl FnOnce() -> Instant) -> Option<Instant> {
    keeps_with(diet, timed).then(clock)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn only_one_turns_it_on() {
        assert!(!parse(None));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("")));
        assert!(!parse(Some("off")));
        assert!(!parse(Some("true")));
        assert!(!parse(Some("10")));
        assert!(parse(Some("1")));
        assert!(parse(Some(" 1\n")));
    }

    #[test]
    fn off_times_as_before_and_on_reads_no_clock() {
        let reads = Cell::new(0);
        let clock = || { reads.set(reads.get() + 1); Instant::now() };
        // Off: exactly the timer's own choice, one read when it times.
        assert!(start_with(false, true, clock).is_some());
        assert_eq!(reads.get(), 1);
        assert!(start_with(false, false, clock).is_none());
        assert_eq!(reads.get(), 1);
        // On: never a read.
        assert!(start_with(true, true, clock).is_none());
        assert!(start_with(true, false, clock).is_none());
        assert_eq!(reads.get(), 1);
        assert!(keeps_with(false, true) && !keeps_with(false, false));
        assert!(!keeps_with(true, true) && !keeps_with(true, false));
    }

    /// Every clock read of these files decides something; the lever must
    /// never reach them.
    #[test]
    fn functional_clocks_are_not_on_the_diet() {
        let functional = [
            ("backend/metal_shutdown.rs", include_str!("backend/metal_shutdown.rs")),
            ("backend/metal_splash_gate.rs", include_str!("backend/metal_splash_gate.rs")),
            ("backend/metal_tex_evict.rs", include_str!("backend/metal_tex_evict.rs")),
            ("backend/metal_spare_heaps.rs", include_str!("backend/metal_spare_heaps.rs")),
            ("backend/metal_pso_worker.rs", include_str!("backend/metal_pso_worker.rs")),
            ("backend/metal_archive_saver.rs", include_str!("backend/metal_archive_saver.rs")),
            ("backend/metal_build_cache.rs", include_str!("backend/metal_build_cache.rs")),
            ("backend/metal_par_submit.rs", include_str!("backend/metal_par_submit.rs")),
            ("frame.rs", include_str!("frame.rs")),
            ("queue.rs", include_str!("queue.rs")),
            ("queue/deferred.rs", include_str!("queue/deferred.rs")),
            ("queue/submit_events.rs", include_str!("queue/submit_events.rs")),
        ];
        for (name, source) in functional {
            assert!(!source.contains("clock_diet"), "{name} reads its clock to decide; the diet must not gate it");
        }
        // The refresh-ahead helper's yield and back-off are pacing.
        let ahead = include_str!("backend/metal_refresh_ahead.rs");
        for function in ["pub(crate) fn yield_to_submit", "fn back_off"] {
            let at = ahead.find(function).expect(function);
            let body = &ahead[at..at + ahead[at..].find("\n}\n").expect("function end")];
            assert!(!body.contains("clock_diet"), "{function}");
        }
    }
}
