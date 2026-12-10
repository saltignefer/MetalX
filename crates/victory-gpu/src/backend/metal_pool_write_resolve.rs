//! E6 `VICTORY_METAL_POOL_WRITE_RESOLVE=0|count|shadow|1` (off by default;
//! on Series S without native RT unset means `1`, see [`mode_for`]):
//!
//! 1. Boundary pure-pass stamp-miss classification (`count`, `shadow`, `1`):
//!    counts `pure_pass` stamp misses by `(inline-const, placed, table)` ×
//!    `(new_key, pool_memory, retire, unpublished, other)` plus pure-written
//!    counts by record type (`MetalPureMiss` line per present).
//! 2. Key-indexed pool buffer resolution at descriptor creation (`shadow`, `1`):
//!    on `create_cbv` and `create_placed_srv`/`create_placed_uav` with a buffer
//!    view (`!metal_views::placed_texture(desc)`), the title thread resolves the
//!    view through the pool (fast alias-page + `cbv_wt::SECTIONS` path, falling
//!    back to `pool_gpu`) and stores `prep2::Prepared` (plus clamp flags) in a
//!    lock-free open-addressing table ([`KeyTable`]) keyed by `[u32; 2]`.
//!    No heaps or views lock is taken; in `1` mode, placed UAV buffer views
//!    record their GPU write range in `metal_depth_uav_scope` (which takes its
//!    internal `RwLock`).
//! 3. In `pure_pass`, on a stamp miss for an inline-constant or placed key,
//!    looks up the key in [`KeyTable`] and validates with [`cbv_wt::judge`]
//!    (`section_retires`, `SlotMemory::for_pool_range`, and exact key match).
//!    In `1`, ready answers are written via `pure_write` and published with a
//!    Pool stamp; 1 in [`VERIFY_EVERY`] is resolved fresh and compared
//!    (`verify_mismatch` must be 0). In `shadow`, every ready answer is
//!    compared against a fresh resolve without being taken.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

use super::metal_cbv_wt as cbv_wt;
use super::metal_record_prep2 as prep2;
use super::metal_refresh_ahead::{BumpSource, StampMiss};
use crate::descriptor::{SlotMemory, record_is_constant, record_is_placed};

/// `VICTORY_METAL_POOL_WRITE_RESOLVE` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    /// Only count pure-pass boundary stamp miss reasons by record type.
    Count,
    /// Resolve at creation into the key table and compare every boundary hit
    /// against a fresh resolve without taking it.
    Shadow,
    /// Resolve at creation and take validated answers in `pure_pass` (verifying
    /// 1 in [`VERIFY_EVERY`]).
    On,
}

impl Mode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Count => "count",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

/// Parses `VICTORY_METAL_POOL_WRITE_RESOLVE`.
pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("count") => Mode::Count,
        Some("shadow") => Mode::Shadow,
        Some("1" | "on") => Mode::On,
        _ => Mode::Off,
    }
}

/// Resolves `VICTORY_METAL_POOL_WRITE_RESOLVE` for `(console, rt)`: unset (or
/// empty) defaults to [`Mode::On`] on Series S (`VICTORY_CONSOLE=series-s`)
/// without native ray tracing (`VICTORY_RT != native`), while any explicit value
/// keeps priority and Series X or native RT stay [`Mode::Off`] by default.
pub(crate) fn mode_for(
    value: Option<&str>,
    console: crate::console::Console,
    rt: crate::rt::Mode,
) -> Mode {
    let trimmed = value.map(str::trim).filter(|v| !v.is_empty());
    match trimmed {
        Some(v) => parse(Some(v)),
        None if super::metal_async_queue::series_default(None, console, rt) => Mode::On,
        None => Mode::Off,
    }
}

/// `VICTORY_METAL_POOL_WRITE_RESOLVE`, read once.
pub(crate) fn mode() -> Mode {
    static MODE: AtomicU8 = AtomicU8::new(0);
    match MODE.load(Ordering::Relaxed) {
        1 => Mode::Off,
        2 => Mode::Count,
        3 => Mode::Shadow,
        4 => Mode::On,
        _ => {
            let m = mode_for(
                victory_flags::flag_var!("VICTORY_METAL_POOL_WRITE_RESOLVE").as_deref(),
                crate::console::current(),
                crate::rt::mode(),
            );
            MODE.store(
                match m {
                    Mode::Off => 1,
                    Mode::Count => 2,
                    Mode::Shadow => 3,
                    Mode::On => 4,
                },
                Ordering::Relaxed,
            );
            if m != Mode::Off {
                tracing::info!(
                    mode = m.as_str(),
                    "Metal: pool write-resolve active (VICTORY_METAL_POOL_WRITE_RESOLVE)"
                );
            }
            m
        }
    }
}

/// Whether descriptor creation resolves into the key table and `pure_pass`
/// consults it (`shadow` or `1`).
#[inline]
pub(crate) fn resolves() -> bool {
    matches!(mode(), Mode::Shadow | Mode::On)
}

/// Whether `key` is an inline-constant or placed record eligible for key-indexed
/// caching (table records are excluded).
#[inline]
pub(crate) fn takes_key(key: [u32; 2]) -> bool {
    record_is_constant(key) || record_is_placed(key)
}

/// Record encoding class for pure-pass miss breakdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordKind {
    Const = 0,
    Placed = 1,
    Table = 2,
}

impl RecordKind {
    #[inline]
    pub(crate) fn of(key: [u32; 2]) -> Self {
        if record_is_constant(key) {
            Self::Const
        } else if record_is_placed(key) {
            Self::Placed
        } else {
            Self::Table
        }
    }
}

/// Pure-pass boundary stamp-miss reason bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MissReason {
    NewKey = 0,
    PoolMemory = 1,
    Retire = 2,
    Unpublished = 3,
    Other = 4,
}

impl MissReason {
    #[inline]
    pub(crate) fn from_stamp_miss(why: StampMiss) -> Self {
        match why {
            StampMiss::NewKey => Self::NewKey,
            StampMiss::PoolRemap | StampMiss::Title => Self::PoolMemory,
            StampMiss::Withdrawn
            | StampMiss::Range(Some(BumpSource::Retire))
            | StampMiss::Global(Some(BumpSource::Retire)) => Self::Retire,
            StampMiss::Unpublished => Self::Unpublished,
            StampMiss::Dead
            | StampMiss::Epoch
            | StampMiss::Range(_)
            | StampMiss::Global(_)
            | StampMiss::Texture
            | StampMiss::Raced => Self::Other,
        }
    }
}

const PURE_MISS_FIELDS: usize = 18;
const PURE_MISS_NAMES: [&str; PURE_MISS_FIELDS] = [
    "const_new_key",
    "const_pool_memory",
    "const_retire",
    "const_unpublished",
    "const_other",
    "placed_new_key",
    "placed_pool_memory",
    "placed_retire",
    "placed_unpublished",
    "placed_other",
    "table_new_key",
    "table_pool_memory",
    "table_retire",
    "table_unpublished",
    "table_other",
    "const_pure",
    "placed_pure",
    "table_pure",
];
static PURE_MISS_COUNTERS: [AtomicU64; PURE_MISS_FIELDS] =
    [const { AtomicU64::new(0) }; PURE_MISS_FIELDS];

/// Per-`pure_pass` local accumulator for boundary miss reasons and pure writes,
/// flushed once at the end of the pass.
#[derive(Default)]
pub(crate) struct PureMissTally {
    counts: [u64; PURE_MISS_FIELDS],
}

impl PureMissTally {
    #[inline]
    pub(crate) fn note_miss(&mut self, key: [u32; 2], why: StampMiss) {
        let idx = (RecordKind::of(key) as usize) * 5 + (MissReason::from_stamp_miss(why) as usize);
        self.counts[idx] += 1;
    }

    #[inline]
    pub(crate) fn note_pure_written(&mut self, key: [u32; 2]) {
        self.counts[15 + (RecordKind::of(key) as usize)] += 1;
    }

    pub(crate) fn flush(&mut self) {
        for (i, n) in self.counts.iter_mut().enumerate() {
            if *n != 0 {
                PURE_MISS_COUNTERS[i].fetch_add(std::mem::take(n), Ordering::Relaxed);
            }
        }
    }
}

/// One taken answer in this many is resolved fresh in `pure_pass` and compared.
pub(crate) const VERIFY_EVERY: u64 = 64;

/// Decision for a ready key-table answer in `pure_pass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UseDecision {
    /// Take the key-table answer directly without resolving fresh.
    pub(crate) take: bool,
    /// Compare the key-table answer against a fresh resolution.
    pub(crate) verify: bool,
}

/// Decides whether `pure_pass` takes a ready key-table answer and/or verifies it
/// against a fresh resolution.
#[inline]
pub(crate) fn decide_use(mode: Mode, has_ready: bool, used: &mut u64) -> UseDecision {
    if !has_ready {
        return UseDecision { take: false, verify: false };
    }
    match mode {
        Mode::On => {
            *used += 1;
            let verify = (*used).is_multiple_of(VERIFY_EVERY);
            UseDecision { take: !verify, verify }
        }
        Mode::Shadow => UseDecision { take: false, verify: true },
        Mode::Off | Mode::Count => UseDecision { take: false, verify: false },
    }
}

/// Fields of a resolved pool answer compared during `shadow` / `VERIFY_EVERY` verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompareFields {
    pub(crate) entry: [u64; 3],
    pub(crate) va: u64,
    pub(crate) bytes: u64,
    pub(crate) pool_memory: SlotMemory,
    pub(crate) table: (u64, u32),
    pub(crate) sampled: Option<u64>,
}

impl CompareFields {
    #[inline]
    pub(crate) fn from_prepared(answer: &prep2::Prepared) -> Self {
        Self {
            entry: answer.entry,
            va: answer.va,
            bytes: answer.bytes,
            pool_memory: answer.pool_memory,
            table: answer.table,
            sampled: answer.sampled,
        }
    }
}

/// Compares a ready key-table `answer` against `own` (the pure pass's fresh
/// resolution fields, or `None` when the pass took no pool answer) when
/// verification applies. Invokes `on_count` for `Verified` and `VerifyMismatch`,
/// returning `true` on mismatch.
pub(crate) fn compare_answer_with(
    mode: Mode,
    verify: bool,
    answer: &prep2::Prepared,
    own: Option<CompareFields>,
    mut on_count: impl FnMut(Count),
) -> bool {
    let check = match mode {
        Mode::On => verify,
        Mode::Shadow => true,
        Mode::Off | Mode::Count => false,
    };
    if !check {
        return false;
    }
    on_count(Count::Verified);
    let prepared = CompareFields::from_prepared(answer);
    if own == Some(prepared) {
        return false;
    }
    on_count(Count::VerifyMismatch);
    true
}

/// Production entrypoint called from `pure_slots::pwr_compared`: records
/// `Verified` / `VerifyMismatch` in the global counters and returns `true` if
/// a mismatch occurred.
pub(crate) fn compare_answer(
    mode: Mode,
    verify: bool,
    answer: &prep2::Prepared,
    own: Option<CompareFields>,
) -> bool {
    compare_answer_with(mode, verify, answer, own, |what| count(what, 1))
}

/// Number of cells in the global open-addressing table (power of two).
pub(crate) const SLOTS: usize = 1 << 16;
/// Linear probe length per lookup/insert.
pub(crate) const PROBE: usize = 4;

const FIB_MUL: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline]
fn hash_index([i, generation]: [u32; 2], shift: u32, mask: usize) -> usize {
    let packed = u64::from(i) | (u64::from(generation) << 32);
    ((packed.wrapping_mul(FIB_MUL)) >> shift) as usize & mask
}

/// Lock-free open-addressing table of [`prep2::Prepared`] answers indexed by
/// record key `[u32; 2]`. Writers (title threads) and the reader (`pure_pass`)
/// synchronize per cell via [`prep2::PrepCell`]'s sequence lock; no mutex is
/// ever taken.
pub(crate) struct KeyTable {
    cells: Box<[prep2::PrepCell]>,
    mask: usize,
    shift: u32,
    evict: AtomicUsize,
}

impl KeyTable {
    /// Creates a table with `slots` cells (`slots` must be a power of two >= `PROBE`).
    pub(crate) fn with_slots(slots: usize) -> Self {
        assert!(slots.is_power_of_two() && slots >= PROBE);
        let log = slots.trailing_zeros();
        let cells: Vec<prep2::PrepCell> = (0..slots).map(|_| prep2::PrepCell::default()).collect();
        Self {
            cells: cells.into_boxed_slice(),
            mask: slots - 1,
            shift: 64 - log,
            evict: AtomicUsize::new(0),
        }
    }

    /// Looks up `key` across its [`PROBE`] slots.
    pub(crate) fn lookup(&self, key: [u32; 2]) -> Result<prep2::Prepared, prep2::Miss> {
        self.lookup_with_clamps(key).map(|(answer, _)| answer)
    }

    /// Looks up `key` and its 2-bit clamp flags across its [`PROBE`] slots.
    pub(crate) fn lookup_with_clamps(&self, key: [u32; 2]) -> Result<(prep2::Prepared, u8), prep2::Miss> {
        let start = hash_index(key, self.shift, self.mask);
        let mut saw_other_key = false;
        for step in 0..PROBE {
            let cell = &self.cells[(start + step) & self.mask];
            match cell.read_with_clamps(key) {
                Ok(found) => return Ok(found),
                Err(prep2::Miss::Key) => saw_other_key = true,
                Err(prep2::Miss::Empty) => {}
            }
        }
        Err(if saw_other_key {
            prep2::Miss::Key
        } else {
            prep2::Miss::Empty
        })
    }

    /// Looks up `key` and validates it with [`cbv_wt::judge`]: exact key match,
    /// `retires` unchanged, and `SlotMemory::for_pool_range(va, bytes)` unchanged.
    pub(crate) fn judge_lookup(
        &self,
        key: [u32; 2],
        retires: u64,
        memory: impl FnOnce(u64, u64) -> SlotMemory,
    ) -> (Option<prep2::Prepared>, cbv_wt::Verdict) {
        let (found, verdict) = self.judge_lookup_with_clamps(key, retires, memory);
        (found.map(|(answer, _)| answer), verdict)
    }

    /// Looks up `key` and its clamp flags, validating with [`cbv_wt::judge`].
    pub(crate) fn judge_lookup_with_clamps(
        &self,
        key: [u32; 2],
        retires: u64,
        memory: impl FnOnce(u64, u64) -> SlotMemory,
    ) -> (Option<(prep2::Prepared, u8)>, cbv_wt::Verdict) {
        let (cell_read, clamps) = match self.lookup_with_clamps(key) {
            Ok((answer, clamps)) => (Ok(answer), clamps),
            Err(miss) => (Err(miss), 0),
        };
        let (answer, verdict) = cbv_wt::judge(Some(cell_read), retires, memory);
        (answer.map(|a| (a, clamps)), verdict)
    }

    /// Inserts or updates `answer` in its [`PROBE`] window with zero clamp flags.
    #[cfg(test)]
    pub(crate) fn insert(&self, answer: &prep2::Prepared) -> bool {
        self.insert_with_clamps(answer, 0)
    }

    /// Inserts or updates `answer` and its 2-bit clamp flags in its [`PROBE`]
    /// window. Prefers overwriting an existing entry for `answer.key` (so a
    /// remapped inline-CBV key or stale-retire refill updates in place), then an
    /// empty cell, then a rotating victim slot. Returns `false` if the chosen
    /// cell was concurrently being written.
    pub(crate) fn insert_with_clamps(&self, answer: &prep2::Prepared, clamps: u8) -> bool {
        let start = hash_index(answer.key, self.shift, self.mask);
        for step in 0..PROBE {
            let cell = &self.cells[(start + step) & self.mask];
            if cell.has_key(answer.key) {
                return cell.write_with_clamps(answer, clamps);
            }
        }
        for step in 0..PROBE {
            let cell = &self.cells[(start + step) & self.mask];
            if cell.is_empty() {
                return cell.write_with_clamps(answer, clamps);
            }
        }
        let victim = self.evict.fetch_add(1, Ordering::Relaxed) % PROBE;
        self.cells[(start + victim) & self.mask].write_with_clamps(answer, clamps)
    }
}

static TABLE: OnceLock<KeyTable> = OnceLock::new();

/// Global key-indexed table, lazily allocated only when [`resolves`] is true.
pub(crate) fn table() -> &'static KeyTable {
    TABLE.get_or_init(|| KeyTable::with_slots(SLOTS))
}

/// Telemetry counters for key-indexed pool write-resolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    // Title threads:
    Offered,
    OfferNs,
    Prepared,
    Same,
    Slow,
    NotPool,
    Past,
    Retiring,
    Busy,
    TableHits,
    TableAsked,
    TableKept,
    // Boundary (`pure_pass`):
    Looked,
    Ready,
    Empty,
    StaleKey,
    StaleRetire,
    StaleMemory,
    Taken,
    Verified,
    VerifyMismatch,
}

const COUNTS: usize = 21;
const NAMES: [&str; COUNTS] = [
    "offered",
    "offer_us",
    "prepared",
    "same",
    "slow",
    "not_pool",
    "past",
    "retiring",
    "busy",
    "table_hits",
    "table_asked",
    "table_kept",
    "looked",
    "ready",
    "empty",
    "stale_key",
    "stale_retire",
    "stale_memory",
    "taken",
    "verified",
    "verify_mismatch",
];
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
pub(crate) fn count(what: Count, n: u64) {
    if n != 0 {
        COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_verdict(verdict: cbv_wt::Verdict) {
    let what = match verdict {
        cbv_wt::Verdict::Ready => Count::Ready,
        cbv_wt::Verdict::Empty => Count::Empty,
        cbv_wt::Verdict::StaleKey => Count::StaleKey,
        cbv_wt::Verdict::StaleRetire => Count::StaleRetire,
        cbv_wt::Verdict::StaleMemory => Count::StaleMemory,
    };
    count(what, 1);
}

/// One title-thread call in this many is timed (`offer_us`).
pub(crate) const OFFER_SAMPLE: u64 = 16;
const FLUSH_EVERY: u64 = 256;

/// Title-thread local counter batch to avoid atomic contention.
#[derive(Default)]
pub(crate) struct Tally {
    counts: [u64; COUNTS],
    calls: u64,
}

impl Tally {
    #[inline]
    pub(crate) fn add(&mut self, what: Count) {
        self.counts[what as usize] += 1;
    }

    #[inline]
    pub(crate) fn add_n(&mut self, what: Count, n: u64) {
        self.counts[what as usize] += n;
    }

    #[inline]
    pub(crate) fn timed(&self) -> bool {
        self.calls.is_multiple_of(OFFER_SAMPLE)
    }

    #[inline]
    pub(crate) fn call_done(&mut self) {
        self.calls += 1;
        if self.calls.is_multiple_of(FLUSH_EVERY) {
            self.flush();
        }
    }

    fn flush(&mut self) {
        for (i, n) in self.counts.iter_mut().enumerate() {
            if *n != 0 {
                COUNTERS[i].fetch_add(std::mem::take(n), Ordering::Relaxed);
            }
        }
    }
}

thread_local! {
    pub(crate) static TALLY: std::cell::RefCell<Tally> = std::cell::RefCell::default();
}

fn format_pure_miss(counts: [u64; PURE_MISS_FIELDS]) -> String {
    PURE_MISS_NAMES
        .iter()
        .zip(counts)
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn format_counts(mut counts: [u64; COUNTS]) -> String {
    counts[Count::OfferNs as usize] /= 1000;
    NAMES
        .iter()
        .zip(counts)
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Present-time telemetry lines (`MetalPureMiss` and, when resolving, `MetalPoolWriteResolve`).
pub(crate) fn log_present(frame: u64) {
    let m = mode();
    if m == Mode::Off {
        return;
    }
    let miss_counts: [u64; PURE_MISS_FIELDS] =
        std::array::from_fn(|i| PURE_MISS_COUNTERS[i].swap(0, Ordering::Relaxed));
    if miss_counts.iter().any(|&n| n != 0) {
        tracing::info!("MetalPureMiss frame={frame} {}", format_pure_miss(miss_counts));
    }
    if resolves() {
        let counts: [u64; COUNTS] = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
        if counts.iter().any(|&n| n != 0) {
            tracing::info!(
                "MetalPoolWriteResolve frame={frame} mode={} {}",
                m.as_str(),
                format_counts(counts)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RETIRES: u64 = 7;

    fn sample_answer(key: [u32; 2], va: u64, bytes: u64, pool_memory: SlotMemory, retires: u64) -> prep2::Prepared {
        prep2::Prepared {
            key,
            entry: [0x1000_0000 + va, 0, bytes],
            va,
            bytes,
            pool_memory,
            retires,
            table: (va, 16),
            sampled: None,
        }
    }

    #[test]
    fn mode_is_off_by_default_and_parses_all_modes() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("")), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("false")), Mode::Off);
        assert_eq!(parse(Some("count")), Mode::Count);
        assert_eq!(parse(Some(" COUNT ")), Mode::Count);
        assert_eq!(parse(Some("shadow")), Mode::Shadow);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some("on")), Mode::On);
        assert_eq!(parse(Some(" 1 ")), Mode::On);
    }

    #[test]
    fn pool_write_resolve_defaults_on_for_series_s_non_native_only() {
        use crate::console::Console::{SeriesS, SeriesX};
        use crate::rt::Mode::{Log, Native, Off};

        assert_eq!(mode_for(None, SeriesS, Off), Mode::On);
        assert_eq!(mode_for(None, SeriesS, Log), Mode::On);
        assert_eq!(mode_for(Some("  "), SeriesS, Off), Mode::On);
        assert_eq!(mode_for(None, SeriesS, Native), Mode::Off);
        assert_eq!(mode_for(None, SeriesX, Off), Mode::Off);
        assert_eq!(mode_for(None, SeriesX, Log), Mode::Off);
        assert_eq!(mode_for(None, SeriesX, Native), Mode::Off);
        assert_eq!(mode_for(Some("0"), SeriesS, Off), Mode::Off);
        assert_eq!(mode_for(Some("off"), SeriesS, Off), Mode::Off);
        assert_eq!(mode_for(Some("count"), SeriesS, Off), Mode::Count);
        assert_eq!(mode_for(Some("shadow"), SeriesS, Off), Mode::Shadow);
        assert_eq!(mode_for(Some("1"), SeriesX, Native), Mode::On);
        assert_eq!(mode_for(Some("1"), SeriesS, Native), Mode::On);
    }

    #[test]
    fn takes_key_accepts_inline_const_and_placed_and_rejects_table() {
        let constant = crate::descriptor::test_constant_record(0x2_0000_0040, 256);
        let placed = [0x1234, 2 << 30];
        let placed_wide = [0x5678, 3 << 30];
        let table = [0x1234, 7];
        assert!(takes_key(constant));
        assert!(takes_key(placed));
        assert!(takes_key(placed_wide));
        assert!(!takes_key(table));
        assert_eq!(RecordKind::of(constant), RecordKind::Const);
        assert_eq!(RecordKind::of(placed), RecordKind::Placed);
        assert_eq!(RecordKind::of(placed_wide), RecordKind::Placed);
        assert_eq!(RecordKind::of(table), RecordKind::Table);
    }

    #[test]
    fn miss_reason_classifies_all_stamp_miss_variants_by_record_kind() {
        assert_eq!(MissReason::from_stamp_miss(StampMiss::NewKey), MissReason::NewKey);
        assert_eq!(MissReason::from_stamp_miss(StampMiss::PoolRemap), MissReason::PoolMemory);
        assert_eq!(MissReason::from_stamp_miss(StampMiss::Title), MissReason::PoolMemory);
        assert_eq!(MissReason::from_stamp_miss(StampMiss::Withdrawn), MissReason::Retire);
        assert_eq!(
            MissReason::from_stamp_miss(StampMiss::Range(Some(BumpSource::Retire))),
            MissReason::Retire
        );
        assert_eq!(
            MissReason::from_stamp_miss(StampMiss::Global(Some(BumpSource::Retire))),
            MissReason::Retire
        );
        assert_eq!(MissReason::from_stamp_miss(StampMiss::Unpublished), MissReason::Unpublished);
        assert_eq!(MissReason::from_stamp_miss(StampMiss::Texture), MissReason::Other);
        assert_eq!(MissReason::from_stamp_miss(StampMiss::Epoch), MissReason::Other);
        assert_eq!(MissReason::from_stamp_miss(StampMiss::Raced), MissReason::Other);

        let constant = crate::descriptor::test_constant_record(0x2_0000_0040, 256);
        let placed = [0x10, 2 << 30];
        let table = [0x20, 3];
        let mut tally = PureMissTally::default();
        tally.note_miss(constant, StampMiss::NewKey);
        tally.note_miss(placed, StampMiss::PoolRemap);
        tally.note_miss(placed, StampMiss::Withdrawn);
        tally.note_miss(table, StampMiss::Unpublished);
        tally.note_pure_written(constant);
        tally.note_pure_written(placed);
        let line = format_pure_miss(tally.counts);
        assert!(line.contains("const_new_key=1"), "{line}");
        assert!(line.contains("placed_pool_memory=1"), "{line}");
        assert!(line.contains("placed_retire=1"), "{line}");
        assert!(line.contains("table_unpublished=1"), "{line}");
        assert!(line.contains("const_pure=1"), "{line}");
        assert!(line.contains("placed_pure=1"), "{line}");
        assert!(line.contains("table_pure=0"), "{line}");
    }

    #[test]
    fn answer_is_rejected_after_section_retire() {
        let table = KeyTable::with_slots(64);
        let key = [0x42, 2 << 30];
        let mem = SlotMemory { title: 10, wrappers: 20 };
        let ans = sample_answer(key, 0x2000, 256, mem, RETIRES);
        assert!(table.insert(&ans));

        // Same retire count and memory: accepted.
        let (got, verdict) = table.judge_lookup(key, RETIRES, |_, _| mem);
        assert_eq!(verdict, cbv_wt::Verdict::Ready);
        assert_eq!(got, Some(ans));

        // Section retired (retires incremented): rejected as StaleRetire.
        let (got, verdict) = table.judge_lookup(key, RETIRES + 1, |_, _| mem);
        assert_eq!(verdict, cbv_wt::Verdict::StaleRetire);
        assert_eq!(got, None);
    }

    #[test]
    fn answer_is_rejected_after_range_remap() {
        let table = KeyTable::with_slots(64);
        let key = [0x88, 2 << 30];
        let mem_before = SlotMemory { title: 10, wrappers: 20 };
        let mem_after = SlotMemory { title: 10, wrappers: 21 };
        let ans = sample_answer(key, 0x4000, 512, mem_before, RETIRES);
        assert!(table.insert(&ans));

        let (got, verdict) = table.judge_lookup(key, RETIRES, |_, _| mem_after);
        assert_eq!(verdict, cbv_wt::Verdict::StaleMemory);
        assert_eq!(got, None);
    }

    #[test]
    fn answer_is_rejected_for_different_slot_key() {
        let table = KeyTable::with_slots(64);
        let key_a = [0x100, 2 << 30];
        let key_b = [0x200, 2 << 30];
        let mem = SlotMemory { title: 5, wrappers: 6 };
        let ans = sample_answer(key_a, 0x8000, 256, mem, RETIRES);
        assert!(table.insert(&ans));

        let (got, verdict) = table.judge_lookup(key_b, RETIRES, |_, _| mem);
        assert_eq!(got, None);
        assert!(matches!(verdict, cbv_wt::Verdict::Empty | cbv_wt::Verdict::StaleKey));
    }

    #[test]
    fn inline_cbv_key_after_remap_does_not_return_stale_answer_and_reinsert_updates_in_place() {
        let table = KeyTable::with_slots(64);
        let va = 0x2_0000_0400;
        let size = 256;
        let key = crate::descriptor::test_constant_record(va, size);
        assert!(takes_key(key));

        let mem1 = SlotMemory { title: 1, wrappers: 100 };
        let ans1 = sample_answer(key, va, u64::from(size), mem1, RETIRES);
        assert!(table.insert(&ans1));

        // Address remapped: same inline-CBV key now has mem2 != mem1.
        let mem2 = SlotMemory { title: 2, wrappers: 101 };
        let (got, verdict) = table.judge_lookup(key, RETIRES, |_, _| mem2);
        assert_eq!(verdict, cbv_wt::Verdict::StaleMemory);
        assert_eq!(got, None);

        // Title creates CBV again at remapped address (same key): updates in place.
        let mut ans2 = sample_answer(key, va, u64::from(size), mem2, RETIRES);
        ans2.entry[0] += 0x10_0000;
        assert!(table.insert(&ans2));

        let (got, verdict) = table.judge_lookup(key, RETIRES, |_, _| mem2);
        assert_eq!(verdict, cbv_wt::Verdict::Ready);
        assert_eq!(got, Some(ans2));
    }

    #[test]
    fn open_addressing_handles_collisions_and_eviction() {
        // Small table of 8 slots with PROBE=4: inserting 32 distinct keys must
        // never panic and must keep recent keys retrievable.
        let table = KeyTable::with_slots(8);
        let mem = SlotMemory { title: 1, wrappers: 1 };
        for i in 0..32u32 {
            let key = [i + 1, 2 << 30];
            let ans = sample_answer(key, u64::from(i) * 256, 256, mem, RETIRES);
            assert!(table.insert(&ans));
            let (got, verdict) = table.judge_lookup(key, RETIRES, |_, _| mem);
            assert_eq!(verdict, cbv_wt::Verdict::Ready);
            assert_eq!(got, Some(ans));
        }
    }

    #[test]
    fn decide_use_shadow_never_takes_and_verifies_every_ready_answer() {
        let table = KeyTable::with_slots(32);
        let mem = SlotMemory { title: 3, wrappers: 4 };
        let mut used = 0u64;
        let mut verified = 0u64;
        let mut mismatch = 0u64;

        // No ready answer: neither taken nor verified.
        assert_eq!(
            decide_use(Mode::Shadow, false, &mut used),
            UseDecision { take: false, verify: false }
        );

        for i in 0..10u32 {
            let key = crate::descriptor::test_constant_record(0x2_0000_0000 + u64::from(i) * 256, 256);
            let expected = sample_answer(key, 0x2_0000_0000 + u64::from(i) * 256, 256, mem, RETIRES);
            assert!(table.insert(&expected));
            let (got, verdict) = table.judge_lookup(key, RETIRES, |_, _| mem);
            assert_eq!(verdict, cbv_wt::Verdict::Ready);
            let got = got.expect("ready");

            let decision = decide_use(Mode::Shadow, true, &mut used);
            assert!(!decision.take, "shadow mode must never take");
            assert!(decision.verify, "shadow mode must verify every ready answer");

            let differed = compare_answer_with(
                Mode::Shadow,
                decision.verify,
                &got,
                Some(CompareFields::from_prepared(&expected)),
                |what| match what {
                    Count::Verified => verified += 1,
                    Count::VerifyMismatch => mismatch += 1,
                    _ => unreachable!(),
                },
            );
            assert!(!differed);
        }
        assert_eq!(used, 0);
        assert_eq!(verified, 10);
        assert_eq!(mismatch, 0);
    }

    #[test]
    fn decide_use_on_takes_ready_answers_and_verifies_every_64th() {
        let table = KeyTable::with_slots(256);
        let mem = SlotMemory { title: 3, wrappers: 4 };
        let mut used = 0u64;
        let mut taken = 0u64;
        let mut verified = 0u64;
        let mut mismatch = 0u64;

        for i in 1..=256u32 {
            let va = 0x2_0000_0000 + u64::from(i) * 256;
            let key = crate::descriptor::test_constant_record(va, 256);
            let expected = sample_answer(key, va, 256, mem, RETIRES);
            assert!(table.insert(&expected));
            let (got, verdict) = table.judge_lookup(key, RETIRES, |_, _| mem);
            assert_eq!(verdict, cbv_wt::Verdict::Ready);
            let got = got.expect("ready");

            let decision = decide_use(Mode::On, true, &mut used);
            let expect_verify = i % 64 == 0;
            assert_eq!(
                decision,
                UseDecision { take: !expect_verify, verify: expect_verify },
                "unexpected decision at call {i} (kills VERIFY_EVERY=1 mutant)"
            );
            if decision.take {
                taken += 1;
            }
            let differed = compare_answer_with(
                Mode::On,
                decision.verify,
                &got,
                Some(CompareFields::from_prepared(&expected)),
                |what| match what {
                    Count::Verified => verified += 1,
                    Count::VerifyMismatch => mismatch += 1,
                    _ => unreachable!(),
                },
            );
            assert!(!differed);
        }
        assert_eq!(taken, 252);
        assert_eq!(verified, 4);
        assert_eq!(mismatch, 0);
    }

    #[test]
    fn compare_answer_increments_verify_mismatch_on_difference_or_none() {
        let mem = SlotMemory { title: 7, wrappers: 8 };
        let key = [0x99, 2 << 30];
        let ans = sample_answer(key, 0x10_0000, 256, mem, RETIRES);
        let mut wrong = CompareFields::from_prepared(&ans);
        wrong.entry[0] += 0x100;

        // Local counter check: mismatch on differing fields.
        let mut verified = 0u64;
        let mut mismatch = 0u64;
        assert!(compare_answer_with(Mode::On, true, &ans, Some(wrong), |what| match what {
            Count::Verified => verified += 1,
            Count::VerifyMismatch => mismatch += 1,
            _ => unreachable!(),
        }));
        assert_eq!(verified, 1);
        assert_eq!(mismatch, 1);

        // Local counter check: mismatch when fresh pass took no pool answer (None).
        assert!(compare_answer_with(Mode::Shadow, true, &ans, None, |what| match what {
            Count::Verified => verified += 1,
            Count::VerifyMismatch => mismatch += 1,
            _ => unreachable!(),
        }));
        assert_eq!(verified, 2);
        assert_eq!(mismatch, 2);

        // Production global counter check via `compare_answer`.
        let before_v = COUNTERS[Count::Verified as usize].load(Ordering::Relaxed);
        let before_m = COUNTERS[Count::VerifyMismatch as usize].load(Ordering::Relaxed);
        assert!(compare_answer(Mode::On, true, &ans, Some(wrong)));
        assert!(COUNTERS[Count::Verified as usize].load(Ordering::Relaxed) > before_v);
        assert!(COUNTERS[Count::VerifyMismatch as usize].load(Ordering::Relaxed) > before_m);
    }

    #[test]
    fn pure_pass_refill_after_stale_retire_restores_hits_and_clamps() {
        let table = KeyTable::with_slots(64);
        let key = [0x42, 2 << 30];
        let mem = SlotMemory { title: 10, wrappers: 20 };
        let ans_before = sample_answer(key, 0x2000, 256, mem, RETIRES);
        assert!(table.insert_with_clamps(&ans_before, 0b10));

        // Section retire increments global retires: lookup rejects as StaleRetire.
        let new_retires = RETIRES + 1;
        let (got, verdict) = table.judge_lookup_with_clamps(key, new_retires, |_, _| mem);
        assert_eq!(verdict, cbv_wt::Verdict::StaleRetire);
        assert_eq!(got, None);

        // `pure_pass` resolves fresh with `new_retires` and refills `KeyTable` in place.
        let mut refilled = sample_answer(key, 0x2000, 256, mem, new_retires);
        refilled.entry[0] += 0x4000;
        assert!(table.insert_with_clamps(&refilled, 0b10));

        // Next frame hits again with Ready verdict and preserved clamp flags, without any create_*.
        let (got, verdict) = table.judge_lookup_with_clamps(key, new_retires, |_, _| mem);
        assert_eq!(verdict, cbv_wt::Verdict::Ready);
        assert_eq!(got, Some((refilled, 0b10)));
    }
}
