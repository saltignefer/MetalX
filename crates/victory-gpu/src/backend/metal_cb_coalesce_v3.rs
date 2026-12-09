//! `VICTORY_METAL_CB_COALESCE_V3` (W12-263, off by default): Tier 1 command
//! buffer coalescing on single-queue Metal:
//!
//! 1. **Implies V2 held-signal coalescing:** When `V3=1`/`on`,
//!    `metal_cb_coalesce::mode()` evaluates to `Mode::On` so mid-frame
//!    `Held::MetalSignal` parks on the open buffer's reserved serial without
//!    splitting it (`V3=0`/`shadow` leaves V2 untouched).
//! 2. **Early-Kick + Coalesce-While-Busy adaptive open-CB age:**
//!    Uses lock-free `in_flight = LATEST - COMPLETED`:
//!    - `in_flight == 0`: `1 ms` age cap (early kick so the GPU never starves).
//!    - `in_flight == 1`: `2 ms` age cap (keep the GPU fed).
//!    - `in_flight >= 2`: `16 ms` bounded busy age cap (overrideable via
//!      `VICTORY_METAL_OPEN_CB_AGE_US`, always clamped to `100..=50_000 us`,
//!      NEVER infinite because direct `fence.gpu_address()` polling bypasses
//!      `wake_for_fence()`).
//!
//!    Explicit CPU waits, `Present`, `boundary_reclaim_wanted()`, encoder cap,
//!    and shutdown still flush immediately.
//!
//! 3. **Open-CB `MemoryWrite` matching (`!async_queue::active()` ONLY):**
//!    Mirrors `OpenBuffer.writes` (only `MemoryWrite::is_value()`) under a
//!    pure leaf lock `OPEN_WRITES`. Lock hierarchy (strict DAG):
//!    - `NATIVE` -> `FLIGHTS.submit` -> `FLIGHTS.state` -> `OPEN_WRITES`
//!    - `queue.held` -> `FLIGHTS.state` -> `OPEN_WRITES`
//!    - `NATIVE` -> `OPEN_WRITES` (in `keep_open` / `Discard`)
//!
//!    `commit_native` clears `OPEN_WRITES` atomically under `FLIGHTS.state`
//!    when publishing the committed flight into `flights.pending` (and clears
//!    on shutdown/refusal/discard), eliminating TOCTOU windows and stale
//!    mirrors.
//! 4. **Shadow mode (`VICTORY_METAL_CB_COALESCE_V3=shadow`):**
//!    Preserves exact baseline commit decisions while counting
//!    `v3_shadow_age_saved`, `v3_shadow_memwait_matched` (with post-flush
//!    parity check `v3_shadow_memwait_mismatch`), and `v3_shadow_ts_held`.
//!
//! Formal model and real-source mutation tests:
//! `scripts/formal/cb_coalesce_v3/check.py`.

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use super::metal_cb_coalesce::Split;

/// Early-kick age cap when `in_flight == 0` (1 ms).
pub(crate) const EARLY_KICK_AGE_US: u64 = 1_000;
/// Keep-fed age cap when `in_flight == 1` (2 ms).
pub(crate) const KEEP_FED_AGE_US: u64 = 2_000;
/// Default busy age cap when `in_flight >= 2` (16 ms).
pub(crate) const BUSY_AGE_US: u64 = 16_000;
/// Lower bound for configured open-CB age (100 us).
pub(crate) const MIN_AGE_US: u64 = 100;
/// Hard upper bound for busy open-CB age (50 ms — NEVER infinite).
pub(crate) const MAX_BUSY_AGE_US: u64 = 50_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Off,
    /// Keeps exact baseline commit decisions; measures would-be V3 wins and
    /// verifies open-CB write-mirror parity after baseline flushes.
    Shadow,
    /// Tier 1: V2 held-signal coalescing + adaptive age + single-queue open-CB
    /// `MemoryWrite` matching.
    On,
}

impl Mode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var("VICTORY_METAL_CB_COALESCE_V3").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(mode = mode.name(), "VICTORY_METAL_CB_COALESCE_V3");
        }
        mode
    })
}

#[inline]
pub(crate) fn active() -> bool {
    mode() == Mode::On
}

#[inline]
pub(crate) fn tracks_open_writes() -> bool {
    mode() != Mode::Off || super::metal_cb_overlap::bubble_cut_active()
}

/// Bounded busy age when `in_flight >= 2`: user's explicit
/// `VICTORY_METAL_OPEN_CB_AGE_US` if set, otherwise 16 ms, always clamped to
/// `MIN_AGE_US..=MAX_BUSY_AGE_US` (never infinite).
pub(crate) fn busy_age_limit(explicit_age: Option<Duration>) -> Duration {
    let min = Duration::from_micros(MIN_AGE_US);
    let max = Duration::from_micros(MAX_BUSY_AGE_US);
    explicit_age.unwrap_or_else(|| Duration::from_micros(BUSY_AGE_US)).clamp(min, max)
}

/// Adaptive open-CB age limit for `mode` and lock-free `in_flight` CB count.
/// When `mode != Mode::On`, returns `base_age` unchanged.
pub(crate) fn adaptive_age_limit(
    mode: Mode,
    in_flight: u64,
    explicit_age: Option<Duration>,
    base_age: Duration,
) -> Duration {
    if mode != Mode::On {
        return base_age;
    }
    match in_flight {
        0 => Duration::from_micros(EARLY_KICK_AGE_US),
        1 => Duration::from_micros(KEEP_FED_AGE_US),
        _ => busy_age_limit(explicit_age),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AgeEvent {
    None,
    ShadowAgeSaved,
    AgeDeferred,
    EarlyKick,
}

/// Computes the effective age limit and classifies telemetry for `should_flush_open`.
pub(crate) fn evaluate_age(
    mode: Mode,
    in_flight: u64,
    age: Duration,
    explicit_age: Option<Duration>,
    base_age: Duration,
) -> (Duration, AgeEvent) {
    let limit = adaptive_age_limit(mode, in_flight, explicit_age, base_age);
    let event = match mode {
        Mode::Off => AgeEvent::None,
        Mode::Shadow => {
            let busy = busy_age_limit(explicit_age);
            if in_flight >= 2 && age >= base_age && age < busy {
                AgeEvent::ShadowAgeSaved
            } else {
                AgeEvent::None
            }
        }
        Mode::On => {
            if in_flight >= 2 && age >= base_age && age < limit {
                AgeEvent::AgeDeferred
            } else if in_flight == 0 && age >= limit {
                AgeEvent::EarlyKick
            } else {
                AgeEvent::None
            }
        }
    };
    (limit, event)
}

/// A pure value `MemoryWrite` mirrored from `OpenBuffer.writes`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OpenWrite {
    pub(crate) address: u64,
    pub(crate) bytes: u64,
    pub(crate) value: u64,
}

/// Mirror of the uncommitted open command buffer's value writes, checked under
/// the leaf `OPEN_WRITES` lock.
#[derive(Default)]
pub(crate) struct OpenWriteMirror {
    writes: Vec<OpenWrite>,
}

impl OpenWriteMirror {
    pub(crate) fn replace(&mut self, writes: impl Iterator<Item = OpenWrite>) {
        self.writes.clear();
        self.writes.extend(writes);
    }

    pub(crate) fn clear(&mut self) {
        self.writes.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.writes.is_empty()
    }

    /// Exact same matching semantics as `queue::deferred::newest_producer` for
    /// a single flight's GPU writes:
    /// - Scans newest-first (`rev()`).
    /// - Stops at the first write overlapping `[address, end)`.
    /// - Returns `Some(true)` only when that write fully covers `[address, end)`
    ///   and `holds(shifted_value)` is true.
    /// - Returns `Some(false)` for a partial overlap or non-matching overwrite
    ///   (shadowing older committed flights in `FLIGHTS`).
    /// - Returns `None` when no open write overlaps `[address, end)`.
    pub(crate) fn match_newest(
        &self,
        address: u64,
        end: u64,
        holds: impl Fn(u64) -> bool,
    ) -> Option<bool> {
        for w in self.writes.iter().rev() {
            let w_end = w.address.saturating_add(w.bytes);
            if w.address < end && address < w_end {
                let full = w.address <= address && end <= w_end;
                let shifted = if full { w.value >> ((address - w.address) * 8) } else { 0 };
                return Some(full && holds(shifted));
            }
        }
        None
    }
}

/// Lock-free fast gate: false whenever V3 is off or the open CB has no value
/// writes, so hot paths take zero extra locks.
static OPEN_WRITES_NONEMPTY: AtomicBool = AtomicBool::new(false);

/// Pure leaf lock mirroring `OpenBuffer.writes` (value writes only).
/// Lock order: always acquired LAST (under `NATIVE` or under `FLIGHTS.state`);
/// never acquires any other lock while held.
static OPEN_WRITES: Mutex<OpenWriteMirror> = Mutex::new(OpenWriteMirror { writes: Vec::new() });

fn open_writes_lock() -> std::sync::MutexGuard<'static, OpenWriteMirror> {
    OPEN_WRITES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Publishes the open buffer's value writes after `keep_open` (caller holds `NATIVE`).
/// Strictly disabled in multi-queue mode (`!single_queue`).
pub(crate) fn publish_open_writes(single_queue: bool, writes: impl Iterator<Item = OpenWrite>) {
    if !tracks_open_writes() {
        return;
    }
    if !single_queue {
        clear_open_writes();
        return;
    }
    let mut mirror = open_writes_lock();
    mirror.replace(writes);
    OPEN_WRITES_NONEMPTY.store(!mirror.is_empty(), Ordering::Release);
}

/// Clears the open-CB write mirror. Called atomically under `FLIGHTS.state` in
/// `commit_native`'s `publish` closure, and on discard / shutdown / refusal.
pub(crate) fn clear_open_writes() {
    if !OPEN_WRITES_NONEMPTY.load(Ordering::Acquire) {
        return;
    }
    let mut mirror = open_writes_lock();
    mirror.clear();
    OPEN_WRITES_NONEMPTY.store(false, Ordering::Release);
}

/// Checks the open-CB write mirror under `FLIGHTS.state` (single-queue `V3=on` only).
/// `reserved_serial` must be `flights.last + 1` read under the same `FLIGHTS.state` lock.
pub(crate) fn match_open_writes(
    single_queue: bool,
    address: u64,
    end: u64,
    reserved_serial: u64,
    holds: impl Fn(u64) -> bool,
) -> Option<(bool, u64)> {
    if !(active() || super::metal_cb_overlap::bubble_cut_active())
        || !single_queue
        || !OPEN_WRITES_NONEMPTY.load(Ordering::Acquire)
    {
        return None;
    }
    let result = {
        let mirror = open_writes_lock();
        if mirror.is_empty() {
            return None;
        }
        mirror.match_newest(address, end, holds)
    };
    match result {
        Some(true) => {
            add(Count::MemwaitOpenHits, 1);
            Some((true, reserved_serial))
        }
        Some(false) => {
            add(Count::MemwaitFallbacks, 1);
            Some((false, reserved_serial))
        }
        None => {
            add(Count::MemwaitFallbacks, 1);
            None
        }
    }
}

/// Shadow-mode probe of the open-CB write mirror before a baseline `Held::Value`
/// flush (`V3=shadow` and single-queue only).
pub(crate) fn shadow_probe_open_writes(
    single_queue: bool,
    address: u64,
    end: u64,
    holds: impl Fn(u64) -> bool,
) -> Option<bool> {
    if mode() != Mode::Shadow || !single_queue || !OPEN_WRITES_NONEMPTY.load(Ordering::Acquire) {
        return None;
    }
    let predicted = {
        let mirror = open_writes_lock();
        if mirror.is_empty() {
            return None;
        }
        mirror.match_newest(address, end, holds)
    };
    if predicted == Some(true) {
        add(Count::ShadowMemwaitMatched, 1);
    }
    predicted
}

/// Shadow-mode parity check after the baseline `Held::Value` flush commits the
/// open CB into `FLIGHTS`.
pub(crate) fn shadow_verify_after_flush(predicted: Option<bool>, passed: bool, behind_flight: bool) {
    if mode() != Mode::Shadow {
        return;
    }
    match predicted {
        Some(true) if !passed => add(Count::ShadowMemwaitMismatch, 1),
        Some(false) if behind_flight => add(Count::ShadowMemwaitMismatch, 1),
        _ => {}
    }
}

#[derive(Clone, Copy)]
enum Count {
    AgeDeferred,
    AgeEarlyKicks,
    MemwaitOpenHits,
    MemwaitFallbacks,
    ShadowAgeSaved,
    ShadowMemwaitMatched,
    ShadowMemwaitMismatch,
    ShadowTsHeld,
    FlushAge,
    FlushFull,
    FlushForced,
    FlushOther,
}

const COUNTS: usize = 12;
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
const SITES: usize = 16;
static FORCED_SITES: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static SITE_NAMES: [OnceLock<&'static str>; SITES] = [const { OnceLock::new() }; SITES];

fn add(count: Count, n: u64) {
    COUNTERS[count as usize].fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn note_age_event(event: AgeEvent) {
    match event {
        AgeEvent::None => {}
        AgeEvent::ShadowAgeSaved => add(Count::ShadowAgeSaved, 1),
        AgeEvent::AgeDeferred => add(Count::AgeDeferred, 1),
        AgeEvent::EarlyKick => add(Count::AgeEarlyKicks, 1),
    }
}

pub(crate) fn note_ts_held() {
    if mode() != Mode::Off {
        add(Count::ShadowTsHeld, 1);
    }
}

pub(crate) fn note_flush(split: Split) {
    if mode() == Mode::Off {
        return;
    }
    add(match split {
        Split::Age => Count::FlushAge,
        Split::Full => Count::FlushFull,
        Split::Forced { .. } => Count::FlushForced,
        Split::Other => Count::FlushOther,
    }, 1);
    if let Split::Forced { site, name } = split && site < SITES {
        let _ = SITE_NAMES[site].set(name);
        FORCED_SITES[site].fetch_add(1, Ordering::Relaxed);
    }
}

/// One frame's telemetry line, counters reset; `None` while `V3` is off.
pub(crate) fn take_line(frame: u64) -> Option<String> {
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let [
        age_deferred,
        early_kicks,
        open_hits,
        fallbacks,
        shadow_age_saved,
        shadow_memwait_matched,
        shadow_memwait_mismatch,
        shadow_ts_held,
        flush_age,
        flush_full,
        flush_forced,
        flush_other,
    ] = std::array::from_fn::<u64, COUNTS, _>(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    let mut sites = String::new();
    for (site, count) in FORCED_SITES.iter().enumerate() {
        let n = count.swap(0, Ordering::Relaxed);
        if n != 0 {
            let name = SITE_NAMES[site].get().copied().unwrap_or("site");
            sites.push_str(&format!(" flush_forced_{name}={n}"));
        }
    }
    Some(format!(
        "[MetalCbCoalesceV3] frame={frame} mode={} flushes={} flush_age={flush_age} flush_full={flush_full} \
         flush_forced={flush_forced} flush_other={flush_other}{sites} v3_age_deferred={age_deferred} \
         v3_age_early_kicks={early_kicks} v3_memwait_open_hits={open_hits} v3_memwait_fallbacks={fallbacks} \
         v3_shadow_age_saved={shadow_age_saved} v3_shadow_memwait_matched={shadow_memwait_matched} \
         v3_shadow_memwait_mismatch={shadow_memwait_mismatch} v3_shadow_ts_held={shadow_ts_held}",
        mode.name(),
        flush_age + flush_full + flush_forced + flush_other,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_defaults_off_and_rejects_typos() {
        for off in [None, Some(""), Some("0"), Some(" off "), Some("FALSE"), Some("2"), Some("full"), Some("shdow")] {
            assert_eq!(Mode::parse(off), Mode::Off, "{off:?}");
        }
        assert_eq!(Mode::parse(Some(" shadow ")), Mode::Shadow);
        for on in [Some("1"), Some("on"), Some("TRUE")] {
            assert_eq!(Mode::parse(on), Mode::On, "{on:?}");
        }
    }

    #[test]
    fn adaptive_age_tiers_and_bounds() {
        let base = Duration::from_millis(2);
        // Off and Shadow always preserve exact baseline age.
        for m in [Mode::Off, Mode::Shadow] {
            for in_flight in [0, 1, 2, 10] {
                assert_eq!(adaptive_age_limit(m, in_flight, None, base), base);
                assert_eq!(
                    adaptive_age_limit(m, in_flight, Some(Duration::from_millis(8)), Duration::from_millis(8)),
                    Duration::from_millis(8)
                );
            }
        }
        // On: 0 -> 1ms early kick, 1 -> 2ms keep fed, >=2 -> 16ms default busy cap.
        assert_eq!(adaptive_age_limit(Mode::On, 0, None, base), Duration::from_millis(1));
        assert_eq!(adaptive_age_limit(Mode::On, 1, None, base), Duration::from_millis(2));
        assert_eq!(adaptive_age_limit(Mode::On, 2, None, base), Duration::from_millis(16));
        assert_eq!(adaptive_age_limit(Mode::On, 100, None, base), Duration::from_millis(16));
        // Explicit override for in_flight >= 2 is respected and strictly bounded (never infinite).
        assert_eq!(
            adaptive_age_limit(Mode::On, 3, Some(Duration::from_millis(12)), base),
            Duration::from_millis(12)
        );
        assert_eq!(
            adaptive_age_limit(Mode::On, 3, Some(Duration::from_secs(60)), base),
            Duration::from_micros(MAX_BUSY_AGE_US)
        );
        assert_eq!(
            adaptive_age_limit(Mode::On, 3, Some(Duration::from_micros(10)), base),
            Duration::from_micros(MIN_AGE_US)
        );
    }

    #[test]
    fn evaluate_age_classifies_shadow_and_active_events() {
        let base = Duration::from_millis(2);
        // Shadow: would defer when in_flight >= 2 and 2ms <= age < 16ms, but returns base limit.
        assert_eq!(
            evaluate_age(Mode::Shadow, 2, Duration::from_millis(3), None, base),
            (base, AgeEvent::ShadowAgeSaved)
        );
        assert_eq!(
            evaluate_age(Mode::Shadow, 2, Duration::from_millis(16), None, base),
            (base, AgeEvent::None)
        );
        assert_eq!(
            evaluate_age(Mode::Shadow, 1, Duration::from_millis(3), None, base),
            (base, AgeEvent::None)
        );
        // Active: deferred when in_flight >= 2 and 2ms <= age < 16ms; early kick when in_flight == 0 and age >= 1ms.
        assert_eq!(
            evaluate_age(Mode::On, 2, Duration::from_millis(3), None, base),
            (Duration::from_millis(16), AgeEvent::AgeDeferred)
        );
        assert_eq!(
            evaluate_age(Mode::On, 0, Duration::from_millis(1), None, base),
            (Duration::from_millis(1), AgeEvent::EarlyKick)
        );
        assert_eq!(
            evaluate_age(Mode::On, 0, Duration::from_micros(999), None, base),
            (Duration::from_millis(1), AgeEvent::None)
        );
        // Off: never emits events.
        assert_eq!(
            evaluate_age(Mode::Off, 2, Duration::from_millis(3), None, base),
            (base, AgeEvent::None)
        );
    }

    #[test]
    fn open_write_mirror_matches_newest_and_handles_overwrites_and_overlaps() {
        let mut mirror = OpenWriteMirror::default();
        assert!(mirror.is_empty());
        assert_eq!(mirror.match_newest(0x1000, 0x1004, |v| v == 1), None);

        // Exact match on single write.
        mirror.replace([OpenWrite { address: 0x1000, bytes: 8, value: 0x0000_0002_0000_0001 }].into_iter());
        assert_eq!(mirror.match_newest(0x1000, 0x1004, |v| (v as u32) == 1), Some(true));
        // Sub-range shifted match (upper 4 bytes of 8-byte write).
        assert_eq!(mirror.match_newest(0x1004, 0x1008, |v| (v as u32) == 2), Some(true));
        // Value mismatch -> Some(false) (must shadow older flights!).
        assert_eq!(mirror.match_newest(0x1000, 0x1004, |v| (v as u32) == 9), Some(false));
        // Partial overlap -> Some(false) (conservative fallback!).
        assert_eq!(mirror.match_newest(0x1004, 0x100c, |v| v == 2), Some(false));
        // Non-overlapping -> None (fall through to committed FLIGHTS).
        assert_eq!(mirror.match_newest(0x2000, 0x2004, |_| true), None);

        // Later write overwrites matching value with non-matching value -> MUST return Some(false).
        mirror.replace([
            OpenWrite { address: 0x1000, bytes: 4, value: 42 },
            OpenWrite { address: 0x1000, bytes: 4, value: 99 },
        ].into_iter());
        assert_eq!(mirror.match_newest(0x1000, 0x1004, |v| v == 42), Some(false));
        assert_eq!(mirror.match_newest(0x1000, 0x1004, |v| v == 99), Some(true));

        // Clear empties mirror.
        mirror.clear();
        assert!(mirror.is_empty());
        assert_eq!(mirror.match_newest(0x1000, 0x1004, |v| v == 99), None);
    }

    #[test]
    fn open_write_mirror_atomic_handoff_under_flights_lock_stress() {
        use std::collections::VecDeque;
        use std::sync::Arc;

        struct SimFlights {
            last: u64,
            pending: VecDeque<(u64, Vec<OpenWrite>)>,
        }

        let flights = Arc::new(Mutex::new(SimFlights { last: 0, pending: VecDeque::new() }));
        let mirror = Arc::new(Mutex::new(OpenWriteMirror::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let misses = Arc::new(AtomicU64::new(0));

        let f_reader = Arc::clone(&flights);
        let m_reader = Arc::clone(&mirror);
        let s_reader = Arc::clone(&stop);
        let miss_reader = Arc::clone(&misses);

        let reader = std::thread::spawn(move || {
            let mut last_seen_serial = 0u64;
            while !s_reader.load(Ordering::Acquire) {
                let fl = f_reader.lock().unwrap();
                let reserved = fl.last + 1;
                let open_hit = {
                    let m = m_reader.lock().unwrap();
                    m.match_newest(0x4000, 0x4004, |v| v >= 1).map(|h| (h, reserved))
                };
                let found = open_hit.or_else(|| {
                    fl.pending.iter().rev().find_map(|(serial, writes)| {
                        for w in writes.iter().rev() {
                            if w.address == 0x4000 && w.bytes == 4 {
                                return Some((w.value >= 1, *serial));
                            }
                        }
                        None
                    })
                });
                if let Some((true, serial)) = found {
                    if serial < last_seen_serial {
                        miss_reader.fetch_add(1, Ordering::Relaxed);
                    }
                    last_seen_serial = serial;
                }
            }
        });

        for step in 1..=2_000u64 {
            let w = OpenWrite { address: 0x4000, bytes: 4, value: step };
            {
                let mut m = mirror.lock().unwrap();
                m.replace(std::iter::once(w));
            }
            std::thread::yield_now();
            // Atomic commit handoff under FLIGHTS lock: clear mirror + push flight.
            {
                let mut fl = flights.lock().unwrap();
                fl.last += 1;
                let serial = fl.last;
                mirror.lock().unwrap().clear();
                fl.pending.push_back((serial, vec![w]));
                if fl.pending.len() > 8 {
                    fl.pending.pop_front();
                }
            }
        }
        stop.store(true, Ordering::Release);
        reader.join().unwrap();
        assert_eq!(misses.load(Ordering::Relaxed), 0, "serial monotonicity broke during handoff");
    }

    #[test]
    fn v3_off_default_is_zero_overhead_noop() {
        assert_eq!(mode(), Mode::Off);
        assert!(!active());
        if crate::backend::metal_cb_overlap::bubble_cut_active() {
            assert!(tracks_open_writes());
        } else {
            assert!(!tracks_open_writes());
            publish_open_writes(true, std::iter::once(OpenWrite { address: 0x5000, bytes: 4, value: 7 }));
            assert!(!OPEN_WRITES_NONEMPTY.load(Ordering::Acquire));
            assert_eq!(match_open_writes(true, 0x5000, 0x5004, 1, |v| v == 7), None);
        }
        assert_eq!(shadow_probe_open_writes(true, 0x5000, 0x5004, |v| v == 7), None);
        assert_eq!(take_line(1), None);
    }

    #[test]
    fn multi_queue_gate_disables_open_write_matching_even_when_mirror_populated() {
        let mut mirror = OpenWriteMirror::default();
        mirror.replace(std::iter::once(OpenWrite { address: 0x6000, bytes: 4, value: 1 }));
        assert_eq!(mirror.match_newest(0x6000, 0x6004, |v| v == 1), Some(true));
        // Even if OPEN_WRITES_NONEMPTY were set, single_queue=false returns None.
        assert_eq!(match_open_writes(false, 0x6000, 0x6004, 9, |v| v == 1), None);
        assert_eq!(shadow_probe_open_writes(false, 0x6000, 0x6004, |v| v == 1), None);
    }
}
