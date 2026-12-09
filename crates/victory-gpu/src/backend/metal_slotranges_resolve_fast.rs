//! `VICTORY_METAL_SLOTRANGES_RESOLVE_FAST` (W12-298, `resolve` by default;
//! `0` turns it off): runtime-only CPU fast paths for `title_memory::resolve`
//! and `SlotRanges`:
//! - `0` / `off`: both off.
//! - unset, empty, `1` / `on` / `true` / `resolve` (default): **ONLY** the proven wait-free seqlock
//!   (`TITLE_MEMORY_SEQ`, even/odd protocol under `REGISTRY.write()`) paired
//!   with a 64-entry (32-set x 2-way) TLS `RecentResolution` cache. Cache hits
//!   execute a single `Acquire` load with zero `RwLock` atomic RMWs, scaling
//!   linearly across parallel submit/encode threads. `SlotRanges` stays eager
//!   (zero deferred-flush latency spikes, zero duplicate index memory).
//! - `all` / `lazy`: BOTH wait-free `RecentResolution` AND lazy dirty-slot
//!   `SlotRanges` (1-bit-per-slot paged dirty bitset + deduplicated
//!   `dirty_slots` queue, flushed on demand in `overlapping()`) ON for
//!   optional A/B measurement only.
//! - `shadow`: shadow differential verification for both `RecentResolution`
//!   and lazy `SlotRanges`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Runtime lever mode for `VICTORY_METAL_SLOTRANGES_RESOLVE_FAST`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    /// Both fast paths disabled (`0`, `off`).
    Off,
    /// Default. Wait-free seqlock + 64-entry (32-set x 2-way) TLS `RecentResolution` ON;
    /// `SlotRanges` remains eager.
    Resolve,
    /// Both wait-free `RecentResolution` and lazy dirty-slot `SlotRanges` ON
    /// (optional A/B measurement only).
    All,
    /// Shadow differential verification for both `RecentResolution` and lazy `SlotRanges`.
    Shadow,
}

impl Mode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Resolve => "resolve",
            Self::All => "all",
            Self::Shadow => "shadow",
        }
    }

    #[inline]
    pub const fn resolve_fast(self) -> bool {
        matches!(self, Self::Resolve | Self::All)
    }

    #[inline]
    pub const fn slotranges_lazy(self) -> bool {
        matches!(self, Self::All)
    }
}

pub fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "1" | "on" | "true" | "resolve") => Mode::Resolve,
        Some("all" | "lazy") => Mode::All,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_mode(
            std::env::var("VICTORY_METAL_SLOTRANGES_RESOLVE_FAST")
                .ok()
                .as_deref(),
        );
        if m != Mode::Off {
            tracing::info!(
                mode = m.as_str(),
                "Metal: VICTORY_METAL_SLOTRANGES_RESOLVE_FAST enabled"
            );
        }
        m
    })
}

#[inline]
pub fn is_resolve_fast() -> bool {
    mode().resolve_fast()
}

#[inline]
pub fn is_slotranges_lazy() -> bool {
    mode().slotranges_lazy()
}

#[inline]
pub fn is_shadow() -> bool {
    mode() == Mode::Shadow
}

#[inline]
pub fn is_active() -> bool {
    mode() != Mode::Off
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

static SLOT_FLUSHES: AtomicU64 = AtomicU64::new(0);
static SLOT_FLUSHED_ENTRIES: AtomicU64 = AtomicU64::new(0);
static SLOT_SHADOW_MISMATCHES: AtomicU64 = AtomicU64::new(0);

static RESOLVE_WRITER_INFLIGHT: AtomicU64 = AtomicU64::new(0);
static RESOLVE_SHADOW_MISMATCHES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TelemetrySnapshot {
    pub slot_flushes: u64,
    pub slot_flushed_entries: u64,
    pub slot_shadow_mismatches: u64,
    pub resolve_writer_inflight: u64,
    pub resolve_shadow_mismatches: u64,
}

pub fn telemetry() -> TelemetrySnapshot {
    TelemetrySnapshot {
        slot_flushes: SLOT_FLUSHES.load(Ordering::Relaxed),
        slot_flushed_entries: SLOT_FLUSHED_ENTRIES.load(Ordering::Relaxed),
        slot_shadow_mismatches: SLOT_SHADOW_MISMATCHES.load(Ordering::Relaxed),
        resolve_writer_inflight: RESOLVE_WRITER_INFLIGHT.load(Ordering::Relaxed),
        resolve_shadow_mismatches: RESOLVE_SHADOW_MISMATCHES.load(Ordering::Relaxed),
    }
}

pub fn reset_telemetry() {
    SLOT_FLUSHES.store(0, Ordering::Relaxed);
    SLOT_FLUSHED_ENTRIES.store(0, Ordering::Relaxed);
    SLOT_SHADOW_MISMATCHES.store(0, Ordering::Relaxed);
    RESOLVE_WRITER_INFLIGHT.store(0, Ordering::Relaxed);
    RESOLVE_SHADOW_MISMATCHES.store(0, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_slot_flush(entries: u64) {
    SLOT_FLUSHES.fetch_add(1, Ordering::Relaxed);
    SLOT_FLUSHED_ENTRIES.fetch_add(entries, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_slot_shadow_mismatch() -> u64 {
    SLOT_SHADOW_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1
}

#[inline]
pub(crate) fn note_resolve_writer_inflight() {
    RESOLVE_WRITER_INFLIGHT.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_resolve_shadow_mismatch() -> u64 {
    RESOLVE_SHADOW_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1
}

/// Rate-limits shadow mismatch `tracing::error!` logs to avoid flooding logs
/// in release builds: logs the first 16 mismatches and powers of two thereafter.
#[inline]
pub(crate) fn should_log_shadow_mismatch(count: u64) -> bool {
    count <= 16 || count.is_power_of_two()
}

// ---------------------------------------------------------------------------
// Benchmark & Differential Harness Wrappers (real production types)
// ---------------------------------------------------------------------------

/// Public benchmark wrapper over the real production [`super::metal_lean_slots::SlotRanges`].
pub struct BenchSlotRanges(super::metal_lean_slots::SlotRanges);

impl BenchSlotRanges {
    pub fn new(mode: Mode) -> Self {
        Self(super::metal_lean_slots::SlotRanges::with_mode(mode))
    }

    #[inline]
    pub fn update(&mut self, slot: u32, record: Option<((u64, u64), [u32; 2])>) {
        self.0.update(slot, record);
    }

    #[inline]
    pub fn key(&self, slot: u32) -> Option<[u32; 2]> {
        self.0.key(slot)
    }

    #[inline]
    pub fn range(&self, slot: u32) -> Option<(u64, u64)> {
        self.0.range(slot)
    }

    #[inline]
    pub fn replace_key_if_same_range(&mut self, slot: u32, range: (u64, u64), key: [u32; 2]) -> bool {
        self.0.replace_key_if_same_range(slot, range, key)
    }

    #[inline]
    pub fn overlapping(&self, lo: u64, hi: u64, found: impl FnMut(u32)) {
        self.0.overlapping(lo, hi, found);
    }
}

pub use super::title_memory::{BenchRecentResolution, BenchTitleMemory, BenchTitleRange};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mode_defaults_to_resolve_and_decouples_resolve_from_lazy() {
        assert_eq!(parse_mode(None), Mode::Resolve, "unset is resolve");
        assert_eq!(parse_mode(Some("")), Mode::Resolve, "empty is resolve");
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("off")), Mode::Off);
        assert_eq!(parse_mode(Some("junk")), Mode::Off);
        assert!(!Mode::Off.resolve_fast() && !Mode::Off.slotranges_lazy());

        for v in ["1", "on", " ON ", "true", "resolve", " RESOLVE "] {
            let m = parse_mode(Some(v));
            assert_eq!(m, Mode::Resolve, "value={v:?}");
            assert!(m.resolve_fast() && !m.slotranges_lazy());
        }

        for v in ["all", " ALL ", "lazy", " LAZY "] {
            let m = parse_mode(Some(v));
            assert_eq!(m, Mode::All, "value={v:?}");
            assert!(m.resolve_fast() && m.slotranges_lazy());
        }

        assert_eq!(parse_mode(Some("shadow")), Mode::Shadow);
        assert_eq!(parse_mode(Some(" SHADOW ")), Mode::Shadow);
        assert!(!Mode::Shadow.resolve_fast() && !Mode::Shadow.slotranges_lazy());
    }

    #[test]
    fn shadow_mismatch_logging_is_rate_limited() {
        for c in 1..=16 {
            assert!(should_log_shadow_mismatch(c), "first 16 must log: {c}");
        }
        assert!(!should_log_shadow_mismatch(17));
        assert!(!should_log_shadow_mismatch(31));
        assert!(should_log_shadow_mismatch(32));
        assert!(!should_log_shadow_mismatch(33));
        assert!(should_log_shadow_mismatch(64));
        assert!(!should_log_shadow_mismatch(100));
        assert!(should_log_shadow_mismatch(1024));
    }
}
