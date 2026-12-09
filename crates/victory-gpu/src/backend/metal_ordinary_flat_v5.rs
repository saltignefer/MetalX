//! W12-276 `VICTORY_METAL_ORDINARY_FLAT_V5` (off by default; `0`/`off`,
//! `1`/`on`/`true`, `shadow`). Pure runtime-only (`0` shader cache changes,
//! `100%` lossless) optimization targeting `deferred_ordinary` and
//! `submit_heap_sync` (`HeapsGuard::drop` -> `close_facts`):
//!
//! 1. **Part A — Dense 1-byte `slot_meta: Box<[u8]>` ([`SlotMetaTable`]):**
//!    3-bit [`SlotTag`] (`Empty`, `Pool`, `DirectPlain`, `DirectTyped`,
//!    `Texture`, `Other`) + 5-bit [`DirtySideMask`] (`TEX_KEY`, `DEPTH_WB`,
//!    `PROVISIONAL`, `EVICT_RETRY`, `ALIAS`), ~1.19 MiB for 1,245,184 slots.
//!    Maintained under `HeapsGuard` alongside every slot write/clear/retire.
//!    On `Pool -> Pool` and `Direct -> Direct`, a single 1-byte load proves
//!    all unrelated side tables are empty and skips their probes/removes.
//!    In `Mode::Shadow`, asserts `slot_meta` matches actual side-table
//!    membership (`mismatches` must remain 0).
//! 2. **Part B — 0-`LOCK` submit-thread stamp update (`FlatV5SlotStamp` + `SubmitRevGuard`):**
//!    When `ORDINARY_FLAT_V5=1`, `HeapStamps::FlatV5` allocates 64-bit
//!    `FlatV5SlotStamp` entries (keeping the default `Off` path on untouched
//!    88-byte `SlotStamp`) with separate 64-bit `submit_rev: AtomicU64` and
//!    `title_rev: AtomicU64`. `SubmitRevGuard` brackets every single-writer
//!    submit mutation with an odd/even seqlock (`Relaxed` load + odd store +
//!    `fence(Release)`, then `fence(Release)` + even `Release` store on drop),
//!    while concurrent `note_title_write` increments `title_rev` via
//!    `fetch_add`, eliminating `LOCK` RMWs on the submit thread while preserving
//!    strict seqlock linearizability.
//! 3. **Part C — Lazy `PROBED`-only `SlotFactsTable` + non-atomic submit dirty list:**
//!    Tracks a per-slot `probed` bitmap set on first `SlotFactsTable::read_counted`
//!    probe. Under `HeapsGuard`, `mark(index)` always empties a filled cell first
//!    (so no stale `SlotFact` can ever be read), then skips queuing unprobed
//!    slots for `close()` refill and queues probed slots into a non-atomic
//!    `Vec<u32>` (0 `LOCK OR`s, 0 `XCHG`s).
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Log `[vm-ordinary-flat-v5]` summary every N boundaries while active.
const SUMMARY_EVERY: u64 = 2048;

/// Cap immediate `tracing::warn!` spam on shadow mismatches.
const WARN_FIRST: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

impl Mode {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

/// Parses `VICTORY_METAL_ORDINARY_FLAT_V5`: `1`, `on` or `true` -> `On`,
/// `shadow` -> `Shadow`, unset / `0` / `off` / anything else -> `Off`.
pub(crate) fn mode_for(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "1" | "on" | "true") => Mode::On,
        Some(v) if v == "shadow" => Mode::Shadow,
        _ => Mode::Off,
    }
}

const UNREAD: u8 = 0xff;
static MODE: AtomicU8 = AtomicU8::new(UNREAD);

/// The switch, read from the environment once; then one relaxed byte load.
#[inline]
pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        0 => Mode::Off,
        1 => Mode::Shadow,
        2 => Mode::On,
        _ => init(),
    }
}

#[cold]
#[inline(never)]
fn init() -> Mode {
    let mode = mode_for(std::env::var("VICTORY_METAL_ORDINARY_FLAT_V5").ok().as_deref());
    let code = match mode {
        Mode::Off => 0,
        Mode::Shadow => 1,
        Mode::On => 2,
    };
    if MODE.compare_exchange(UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        match mode {
            Mode::Off => {}
            Mode::On => tracing::info!(
                "[vm-ordinary-flat-v5] active: 1B slot_meta, 0-LOCK submit_rev stamps, lazy PROBED SlotFactsTable (VICTORY_METAL_ORDINARY_FLAT_V5=1)"
            ),
            Mode::Shadow => tracing::info!(
                "[vm-ordinary-flat-v5] shadow: verifying 1B slot_meta against heap side tables (VICTORY_METAL_ORDINARY_FLAT_V5=shadow)"
            ),
        }
    }
    mode
}

#[inline]
pub(crate) fn on() -> bool {
    mode() == Mode::On
}

#[inline]
pub(crate) fn shadow() -> bool {
    mode() == Mode::Shadow
}

#[inline]
pub(crate) fn active() -> bool {
    mode() != Mode::Off
}

/// Telemetry counters for `[vm-ordinary-flat-v5]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    SameKindFast = 0,
    CrossKindFast = 1,
    CrossKindSlow = 2,
    DirectSinglePass = 3,
    LockRmwsSaved = 4,
    LazyFactsSkipped = 5,
    FactsRefilled = 6,
    ProbedEpochRotations = 7,
    Mismatches = 8,
}

const COUNT_LEN: usize = 9;
static COUNTS: [AtomicU64; COUNT_LEN] = [const { AtomicU64::new(0) }; COUNT_LEN];
static BOUNDARIES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static TLS_COUNTS: std::cell::Cell<[u64; COUNT_LEN]> = const { std::cell::Cell::new([0; COUNT_LEN]) };
}

#[inline]
pub(crate) fn count(which: Count, n: u64) {
    if n != 0 {
        COUNTS[which as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// Zero-`LOCK` thread-local counter bump for hot paths (`SlotStamp`,
/// `SlotFactsTable`, `SlotMetaTable`), flushed once per boundary.
#[inline]
pub(crate) fn count_fast(which: Count, n: u64) {
    if n != 0 {
        let _ = TLS_COUNTS.try_with(|cell| {
            let mut c = cell.get();
            c[which as usize] = c[which as usize].wrapping_add(n);
            cell.set(c);
        });
    }
}

/// Flushes the calling thread's batched counters into the global atomics.
pub(crate) fn flush_tls() {
    let _ = TLS_COUNTS.try_with(|cell| {
        let c = cell.replace([0; COUNT_LEN]);
        for (i, &v) in c.iter().enumerate() {
            if v != 0 {
                COUNTS[i].fetch_add(v, Ordering::Relaxed);
            }
        }
    });
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TelemetrySnapshot {
    pub(crate) same_kind_fast: u64,
    pub(crate) cross_kind_fast: u64,
    pub(crate) cross_kind_slow: u64,
    pub(crate) direct_single_pass: u64,
    pub(crate) lock_rmws_saved: u64,
    pub(crate) lazy_facts_skipped: u64,
    pub(crate) facts_refilled: u64,
    pub(crate) probed_rotations: u64,
    pub(crate) mismatches: u64,
}

pub(crate) fn telemetry_snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        same_kind_fast: COUNTS[Count::SameKindFast as usize].load(Ordering::Relaxed),
        cross_kind_fast: COUNTS[Count::CrossKindFast as usize].load(Ordering::Relaxed),
        cross_kind_slow: COUNTS[Count::CrossKindSlow as usize].load(Ordering::Relaxed),
        direct_single_pass: COUNTS[Count::DirectSinglePass as usize].load(Ordering::Relaxed),
        lock_rmws_saved: COUNTS[Count::LockRmwsSaved as usize].load(Ordering::Relaxed),
        lazy_facts_skipped: COUNTS[Count::LazyFactsSkipped as usize].load(Ordering::Relaxed),
        facts_refilled: COUNTS[Count::FactsRefilled as usize].load(Ordering::Relaxed),
        probed_rotations: COUNTS[Count::ProbedEpochRotations as usize].load(Ordering::Relaxed),
        mismatches: COUNTS[Count::Mismatches as usize].load(Ordering::Relaxed),
    }
}

/// Logs `[vm-ordinary-flat-v5]` periodic summary on active/shadow runs.
pub(crate) fn note_boundary() {
    let m = mode();
    if m == Mode::Off {
        return;
    }
    flush_tls();
    let n = BOUNDARIES.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(SUMMARY_EVERY) {
        let s = telemetry_snapshot();
        tracing::info!(
            "[vm-ordinary-flat-v5] mode={} same_kind_fast={} cross_kind_fast={} cross_kind_slow={} direct_single_pass={} lock_rmws_saved={} lazy_facts_skipped={} facts_refilled={} probed_rotations={} mismatches={}",
            m.as_str(),
            s.same_kind_fast,
            s.cross_kind_fast,
            s.cross_kind_slow,
            s.direct_single_pass,
            s.lock_rmws_saved,
            s.lazy_facts_skipped,
            s.facts_refilled,
            s.probed_rotations,
            s.mismatches,
        );
    }
}

/// Records a shadow-mode mismatch and logs the first [`WARN_FIRST`].
pub(crate) fn note_mismatch(site: &'static str, heap_ptr: usize, index: u32, meta: u8, actual_sides: u8) {
    let n = COUNTS[Count::Mismatches as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= WARN_FIRST {
        tracing::warn!(
            site,
            heap = format_args!("{heap_ptr:#x}"),
            index,
            meta = format_args!("{meta:#04x}"),
            actual_sides = format_args!("{actual_sides:#04x}"),
            mismatches = n,
            "[vm-ordinary-flat-v5] shadow mismatch"
        );
    }
}

// ---------------------------------------------------------------------------
// Part A: Dense 1-byte `slot_meta` (`3-bit SlotTag + 5-bit DirtySideMask`)
// ---------------------------------------------------------------------------

/// Low 3 bits of a `slot_meta` byte.
pub(crate) const TAG_MASK: u8 = 0x07;
/// High 5 bits of a `slot_meta` byte (one bit per side-table family).
pub(crate) const SIDE_MASK: u8 = 0xF8;

/// Slot currently has an entry in `MetalHeap::texture_keys`.
pub(crate) const SIDE_TEX_KEY: u8 = 1 << 3;
/// Slot currently has an entry in `MetalHeap::depth_views` or `writeback_views`.
pub(crate) const SIDE_DEPTH_WB: u8 = 1 << 4;
/// Slot currently has an entry in `MetalHeap::provisional` or `provisional_tokens`.
pub(crate) const SIDE_PROVISIONAL: u8 = 1 << 5;
/// Slot currently has an entry in `MetalHeap::evicted_slots` or `texture_retries`.
pub(crate) const SIDE_EVICT_RETRY: u8 = 1 << 6;
/// Slot currently has an entry in `MetalHeap::aliases`.
pub(crate) const SIDE_ALIAS: u8 = 1 << 7;

/// 3-bit slot kind stored in bits `0..3` of `slot_meta[slot]`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotTag {
    Empty = 0,
    Pool = 1,
    DirectPlain = 2,
    DirectTyped = 3,
    Texture = 4,
    Other = 5,
}

impl SlotTag {
    #[inline]
    pub(crate) const fn from_byte(byte: u8) -> Self {
        match byte & TAG_MASK {
            0 => Self::Empty,
            1 => Self::Pool,
            2 => Self::DirectPlain,
            3 => Self::DirectTyped,
            4 => Self::Texture,
            _ => Self::Other,
        }
    }

    /// Classifies a non-pool `DescriptorEntry` `(gpu_va, texture_view_id, metadata)`.
    #[inline]
    pub(crate) const fn from_entry_words(words: [u64; 3]) -> Self {
        let gpu_va = words[0];
        let tex_id = words[1];
        let meta = words[2];
        if gpu_va == 0 && tex_id == 0 && meta == 0 {
            Self::Empty
        } else if gpu_va == 0 && tex_id != 0 {
            Self::Texture
        } else if gpu_va != 0 && tex_id != 0 {
            Self::DirectTyped
        } else if gpu_va != 0 {
            Self::DirectPlain
        } else {
            Self::Other
        }
    }
}

/// Packs `(tag, sides)` into one `u8` metadata byte.
#[inline]
pub(crate) const fn pack_meta(tag: SlotTag, sides: u8) -> u8 {
    (tag as u8) | (sides & SIDE_MASK)
}

/// Dense 1-byte-per-slot metadata table owned by `MetalHeap` (written and read
/// strictly under `HeapsGuard`, or across strictly disjoint slot indices during
/// `VICTORY_METAL_PARALLEL_SYNC_HEAP` fork-join). Empty (0 bytes) when
/// `ORDINARY_FLAT_V5` is off.
#[derive(Default)]
pub(crate) struct SlotMetaTable {
    meta: Box<[AtomicU8]>,
}

impl SlotMetaTable {
    /// Allocates `count` zeroed (`SlotTag::Empty`, `sides = 0`) bytes when
    /// `enabled` is true; empty (0 B) when false.
    pub(crate) fn new(count: u32, enabled: bool) -> Self {
        if !enabled {
            return Self { meta: Box::default() };
        }
        let v: Vec<AtomicU8> = (0..count as usize).map(|_| AtomicU8::new(0)).collect();
        Self { meta: v.into_boxed_slice() }
    }

    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        !self.meta.is_empty()
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.meta.len()
    }

    #[inline]
    pub(crate) fn get(&self, index: u32) -> u8 {
        self.meta
            .get(index as usize)
            .map_or(SlotTag::Other as u8, |c| c.load(Ordering::Relaxed))
    }

    #[inline]
    pub(crate) fn tag(&self, index: u32) -> SlotTag {
        SlotTag::from_byte(self.get(index))
    }

    #[inline]
    pub(crate) fn sides(&self, index: u32) -> u8 {
        self.get(index) & SIDE_MASK
    }

    /// Sets both `SlotTag` and `DirtySideMask` for `index`.
    #[inline]
    pub(crate) fn set(&mut self, index: u32, tag: SlotTag, sides: u8) {
        self.set_atomic(index, tag, sides);
    }

    /// Lock-free per-slot update for strictly disjoint `index` under `HeapsGuard`
    /// (`VICTORY_METAL_PARALLEL_SYNC_HEAP`).
    #[inline]
    pub(crate) fn set_atomic(&self, index: u32, tag: SlotTag, sides: u8) {
        if let Some(cell) = self.meta.get(index as usize) {
            cell.store(pack_meta(tag, sides), Ordering::Relaxed);
        }
    }

    /// Updates only the `SlotTag` of `index`, preserving existing `DirtySideMask` bits.
    #[inline]
    pub(crate) fn set_tag(&mut self, index: u32, tag: SlotTag) {
        if let Some(cell) = self.meta.get(index as usize) {
            let cur = cell.load(Ordering::Relaxed);
            cell.store((cur & SIDE_MASK) | (tag as u8), Ordering::Relaxed);
        }
    }

    /// Sets one or more `SIDE_*` bits on `index`.
    #[inline]
    pub(crate) fn set_sides(&mut self, index: u32, bits: u8) {
        if let Some(cell) = self.meta.get(index as usize) {
            let cur = cell.load(Ordering::Relaxed);
            cell.store(cur | (bits & SIDE_MASK), Ordering::Relaxed);
        }
    }

    /// Clears one or more `SIDE_*` bits on `index`.
    #[inline]
    pub(crate) fn clear_sides(&mut self, index: u32, bits: u8) {
        if let Some(cell) = self.meta.get(index as usize) {
            let cur = cell.load(Ordering::Relaxed);
            cell.store(cur & !(bits & SIDE_MASK), Ordering::Relaxed);
        }
    }

    /// True iff `index` is a clean `Pool` slot (`tag == Pool`, `sides == 0`).
    /// Single 1-byte comparison: proves all 5 side-table families are empty.
    #[inline]
    pub(crate) fn is_clean_pool(&self, index: u32) -> bool {
        self.get(index) == (SlotTag::Pool as u8)
    }

    /// True iff `index` is a clean `Empty`, `DirectPlain`, or `DirectTyped` slot
    /// (`sides == 0`, neither `Pool` nor `Texture` nor `Other`) that can transition
    /// directly to `Pool` without probing any texture/snapshot/extra side table.
    #[inline]
    pub(crate) fn can_fast_cross_to_pool(&self, index: u32) -> bool {
        let b = self.get(index);
        if b & SIDE_MASK != 0 {
            return false;
        }
        matches!(
            SlotTag::from_byte(b),
            SlotTag::Empty | SlotTag::DirectPlain | SlotTag::DirectTyped
        )
    }

    /// True iff `index` can take the `Direct -> Direct` (or `Empty/Pool -> Direct`)
    /// fast writer without probing any of the 8 heap-owned side tables.
    /// Guarantees `sides == 0` and `tag` is neither `Texture` nor `Other`.
    #[inline]
    pub(crate) fn can_fast_direct(&self, index: u32) -> bool {
        let b = self.get(index);
        if b & SIDE_MASK != 0 {
            return false;
        }
        matches!(
            SlotTag::from_byte(b),
            SlotTag::Empty | SlotTag::Pool | SlotTag::DirectPlain | SlotTag::DirectTyped
        )
    }

    /// True iff `index` is currently a clean `DirectPlain` or `DirectTyped` slot
    /// (`Direct -> Direct` same-kind transition).
    #[inline]
    pub(crate) fn is_clean_direct(&self, index: u32) -> bool {
        let b = self.get(index);
        (b & SIDE_MASK == 0)
            && matches!(SlotTag::from_byte(b), SlotTag::DirectPlain | SlotTag::DirectTyped)
    }
}

/// Actual side-table membership snapshot for `Mode::Shadow` verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ActualSideState {
    pub(crate) has_texture_key: bool,
    pub(crate) has_depth_or_wb: bool,
    pub(crate) has_provisional: bool,
    pub(crate) has_evict_or_retry: bool,
    pub(crate) has_alias: bool,
    pub(crate) is_pool_indexed: bool,
    pub(crate) is_texture_entry: bool,
}

impl ActualSideState {
    #[inline]
    pub(crate) const fn side_mask(self) -> u8 {
        (if self.has_texture_key { SIDE_TEX_KEY } else { 0 })
            | (if self.has_depth_or_wb { SIDE_DEPTH_WB } else { 0 })
            | (if self.has_provisional { SIDE_PROVISIONAL } else { 0 })
            | (if self.has_evict_or_retry { SIDE_EVICT_RETRY } else { 0 })
            | (if self.has_alias { SIDE_ALIAS } else { 0 })
    }
}

/// Verifies the `slot_meta` soundness invariant against actual heap state:
/// 1. Every occupied side table MUST have its corresponding bit set in `meta`
///    (`(actual_sides & !meta) == 0`; conservative over-approximation is sound,
///    under-approximation is a bug).
/// 2. If `meta == SlotTag::Pool as u8` (`is_clean_pool`), then `actual.is_pool_indexed`
///    MUST be true, `actual.is_texture_entry` MUST be false, and `actual_sides == 0`.
/// 3. If `can_fast_direct(meta)`, then `actual.is_texture_entry` MUST be false
///    and `actual_sides == 0`.
#[inline]
pub(crate) fn slot_meta_sound(meta: u8, actual: ActualSideState) -> bool {
    let actual_sides = actual.side_mask();
    if (actual_sides & !meta) != 0 {
        return false;
    }
    let tag = SlotTag::from_byte(meta);
    let clean = (meta & SIDE_MASK) == 0;
    if clean && tag == SlotTag::Pool && (!actual.is_pool_indexed || actual.is_texture_entry) {
        return false;
    }
    if clean
        && matches!(tag, SlotTag::Empty | SlotTag::Pool | SlotTag::DirectPlain | SlotTag::DirectTyped)
        && actual.is_texture_entry
    {
        return false;
    }
    true
}

#[cfg(test)]
#[path = "metal_ordinary_flat_v5_tests.rs"]
mod tests;
