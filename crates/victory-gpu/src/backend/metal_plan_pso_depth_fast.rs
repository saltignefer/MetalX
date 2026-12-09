//! `VICTORY_METAL_PLAN_PSO_DEPTH_FAST` (W12-280, strictly off by default):
//! runtime-only CPU fast paths for:
//! - Part A (CPU #6 `deferred_plan`): L1/L2-resident epoch-stamped
//!   open-addressed slot dedup table (`4K` entries = `48 KiB`, lazy-allocated
//!   on first `begin()`, auto-grows and reuses large table for huge batches,
//!   zero overflow up to `16M` slots, O(1) epoch bump).
//! - Part B (CPU #7a `pso_lookup`): 512-slot direct-mapped L1 PSO cache with
//!   full key equality check on hit (plus inline `OnceLock` on `Shader` for
//!   immutable compute PSOs).
//! - Part C (CPU #7b `depth_sync` & CPU #5 `merge_dep`): `<= 8` inline small
//!   tables before spilling to `WordMap`/`WordSet`, `Some(&[])` empty-slice
//!   short-circuit, `EMPTY`/1-entry MRU fast paths, recycled `DepthBatch`,
//!   batched telemetry atomics, and skipping `mirror_depth_access` in
//!   `TBDR_DEPTH_UAV_SCOPE=on`.

use std::collections::HashMap;
use std::collections::HashSet;
use std::hash::{BuildHasher, Hash};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Runtime lever mode for `VICTORY_METAL_PLAN_PSO_DEPTH_FAST`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    Off,
    On,
    Shadow,
}

impl Mode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Shadow => "shadow",
        }
    }
}

pub fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_mode(std::env::var("VICTORY_METAL_PLAN_PSO_DEPTH_FAST").ok().as_deref());
        if m != Mode::Off {
            tracing::info!(
                mode = m.as_str(),
                "Metal: VICTORY_METAL_PLAN_PSO_DEPTH_FAST enabled"
            );
        }
        m
    })
}

#[inline]
pub fn is_on() -> bool {
    mode() == Mode::On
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

static PLAN_DEDUP_HITS: AtomicU64 = AtomicU64::new(0);
static PRE_DEDUP_DROPPED: AtomicU64 = AtomicU64::new(0);
static PSO_L1_HITS: AtomicU64 = AtomicU64::new(0);
static PSO_L1_MISSES: AtomicU64 = AtomicU64::new(0);
static DEPTH_EMPTY_FAST: AtomicU64 = AtomicU64::new(0);
static DEPTH_MRU_HITS: AtomicU64 = AtomicU64::new(0);
static MISMATCHES: AtomicU64 = AtomicU64::new(0);
static REPORT_TICKS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TelemetrySnapshot {
    pub plan_dedup_hits: u64,
    pub pre_dedup_dropped: u64,
    pub pso_l1_hits: u64,
    pub pso_l1_misses: u64,
    pub depth_empty_fast: u64,
    pub depth_mru_hits: u64,
    pub mismatches: u64,
}

#[inline]
pub fn add_plan_dedup_hits(n: u64) {
    if n != 0 {
        PLAN_DEDUP_HITS.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub fn add_pre_dedup_dropped(n: u64) {
    if n != 0 {
        PRE_DEDUP_DROPPED.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub fn note_pso_l1_hit() {
    PSO_L1_HITS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn note_pso_l1_miss() {
    PSO_L1_MISSES.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn add_depth_empty_fast(n: u64) {
    if n != 0 {
        DEPTH_EMPTY_FAST.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub fn add_depth_mru_hits(n: u64) {
    if n != 0 {
        DEPTH_MRU_HITS.fetch_add(n, Ordering::Relaxed);
    }
}

pub fn note_mismatch(kind: &'static str) {
    let total = MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
    if total <= 8 || total.is_power_of_two() {
        tracing::warn!(
            kind,
            mismatches = total,
            "[vm-plan-pso-depth-fast] shadow parity mismatch"
        );
    }
}

pub fn snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        plan_dedup_hits: PLAN_DEDUP_HITS.load(Ordering::Relaxed),
        pre_dedup_dropped: PRE_DEDUP_DROPPED.load(Ordering::Relaxed),
        pso_l1_hits: PSO_L1_HITS.load(Ordering::Relaxed),
        pso_l1_misses: PSO_L1_MISSES.load(Ordering::Relaxed),
        depth_empty_fast: DEPTH_EMPTY_FAST.load(Ordering::Relaxed),
        depth_mru_hits: DEPTH_MRU_HITS.load(Ordering::Relaxed),
        mismatches: MISMATCHES.load(Ordering::Relaxed),
    }
}

/// Emit periodic telemetry every 256 submissions (and on the 1st active tick).
pub fn maybe_report() {
    let m = mode();
    if m == Mode::Off {
        return;
    }
    let tick = REPORT_TICKS.fetch_add(1, Ordering::Relaxed) + 1;
    if tick == 1 || tick.is_multiple_of(256) {
        let s = snapshot();
        let tbdr_mirror = if m == Mode::On { "skipped" } else { "active" };
        tracing::info!(
            "[vm-plan-pso-depth-fast] mode={} tbdr_mirror={} plan_dedup_hits={} pre_dedup_dropped={} pso_l1_hits={} pso_l1_misses={} depth_empty_fast={} depth_mru_hits={} mismatches={}",
            m.as_str(),
            tbdr_mirror,
            s.plan_dedup_hits,
            s.pre_dedup_dropped,
            s.pso_l1_hits,
            s.pso_l1_misses,
            s.depth_empty_fast,
            s.depth_mru_hits,
            s.mismatches,
        );
    }
}

// ---------------------------------------------------------------------------
// Part A: L1/L2-resident epoch-stamped open-addressed table
// ---------------------------------------------------------------------------

/// Initial entry count: `4,096 * 12 bytes = 48 KiB` (L1/L2 resident for `<= 2K` batches).
pub const EPOCH_TABLE_INITIAL_CAP: usize = 4096;
/// Maximum slot index packed directly into `(heap_idx << 24) | slot_index` (`16M` slots).
pub const EPOCH_TABLE_MAX_SLOT: u32 = 1 << 24;
/// Maximum distinct heaps packed into the top 8 bits of `key: u32`.
pub const EPOCH_TABLE_MAX_HEAPS: usize = 256;
/// Fibonacci hashing multiplier for 32-bit packed keys.
const FIB_HASH_32: u32 = 0x9E37_79B9;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct EpochEntry {
    key: u32,
    epoch: u32,
    write_idx: u32,
}

const _: () = assert!(std::mem::size_of::<EpochEntry>() == 12);

/// Epoch-stamped open-addressed destination table for `BoundarySlots`.
///
/// Keys are packed as `(heap_idx << 24) | slot_index` where `heap_idx < 256`
/// and `slot_index < 16,777,216`. `begin()` bumps `epoch` in O(1) without
/// clearing the table (except on u32 wraparound, where all epochs are zeroed).
/// Any key outside the 24-bit slot / 256-heap / 32-bit write-index envelope
/// falls back to `overflow` for 100% exactness.
pub struct EpochSlotTable {
    /// L1/L2-resident `4K`-entry (`48 KiB`) table used for boundaries with `<= 2K` slots.
    small_entries: Vec<EpochEntry>,
    /// Auto-grown `32K`/`64K` table used only for huge boundaries (`> 2K` slots).
    large_entries: Vec<EpochEntry>,
    use_large: bool,
    small_streak: u8,
    shift: u32,
    grow_at: usize,
    epoch: u32,
    occupied: usize,
    heaps: Vec<usize>,
    last_heap: (usize, u32),
    overflow: crate::fx::Map<(usize, u32), usize>,
}

impl Default for EpochSlotTable {
    fn default() -> Self {
        Self::new()
    }
}

impl EpochSlotTable {
    /// Creates an unallocated table (0 bytes on the heap until first `begin()`/`claim()`).
    pub fn new() -> Self {
        Self {
            small_entries: Vec::new(),
            large_entries: Vec::new(),
            use_large: false,
            small_streak: 0,
            shift: 32 - EPOCH_TABLE_INITIAL_CAP.trailing_zeros(),
            grow_at: 0,
            epoch: 1,
            occupied: 0,
            heaps: Vec::new(),
            last_heap: (usize::MAX, 0),
            overflow: crate::fx::Map::default(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(EPOCH_TABLE_INITIAL_CAP).next_power_of_two();
        let small_entries = vec![EpochEntry::default(); EPOCH_TABLE_INITIAL_CAP];
        let (large_entries, use_large) = if cap > EPOCH_TABLE_INITIAL_CAP {
            (vec![EpochEntry::default(); cap], true)
        } else {
            (Vec::new(), false)
        };
        Self {
            small_entries,
            large_entries,
            use_large,
            small_streak: 0,
            shift: 32 - cap.trailing_zeros(),
            grow_at: (cap * 3) / 4,
            epoch: 1,
            occupied: 0,
            heaps: Vec::with_capacity(8),
            last_heap: (usize::MAX, 0),
            overflow: crate::fx::Map::default(),
        }
    }

    /// Start a new boundary. O(1) epoch bump (zero table clearing unless `u32` wraps).
    /// Small/median boundaries (`<= 3K` slots) stay in the `4K`-entry (`48 KiB`) table;
    /// large boundaries size from `hint_slots.max(prev_occupied)` and stay sticky in
    /// `large_entries` across alternating small/large boundaries so small group-count
    /// hints do not thrash `grow()`.
    #[inline]
    pub fn begin(&mut self, hint_slots: usize) {
        if !self.overflow.is_empty() {
            self.overflow.clear();
        }
        self.heaps.clear();
        self.last_heap = (usize::MAX, 0);
        let prev_occupied = self.occupied;
        self.occupied = 0;
        let effective_hint = hint_slots.max(prev_occupied);
        let fits_small = effective_hint.saturating_mul(2) <= EPOCH_TABLE_INITIAL_CAP;

        if fits_small && (self.large_entries.is_empty() || self.small_streak >= 128) {
            if self.small_entries.is_empty() {
                self.small_entries
                    .resize(EPOCH_TABLE_INITIAL_CAP, EpochEntry::default());
            }
            self.use_large = false;
            self.shift = 32 - EPOCH_TABLE_INITIAL_CAP.trailing_zeros();
            self.grow_at = EPOCH_TABLE_INITIAL_CAP / 2;
        } else {
            if fits_small {
                self.small_streak = self.small_streak.saturating_add(1);
            } else {
                self.small_streak = 0;
            }
            self.use_large = true;
            let needed = effective_hint
                .saturating_mul(2)
                .max(EPOCH_TABLE_INITIAL_CAP * 2)
                .next_power_of_two();
            if needed > self.large_entries.len() {
                self.large_entries.resize(needed, EpochEntry::default());
            }
            let cap = self.large_entries.len();
            self.shift = 32 - cap.trailing_zeros();
            self.grow_at = cap / 2;
        }

        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for entry in &mut self.small_entries {
                entry.epoch = 0;
            }
            for entry in &mut self.large_entries {
                entry.epoch = 0;
            }
            self.epoch = 1;
        }
    }

    #[inline]
    fn heap_idx(&mut self, heap: usize) -> Option<u32> {
        if self.last_heap.0 == heap && heap != usize::MAX {
            return Some(self.last_heap.1);
        }
        if let Some(pos) = self.heaps.iter().position(|&h| h == heap) {
            let idx = pos as u32;
            self.last_heap = (heap, idx);
            return Some(idx);
        }
        if self.heaps.len() >= EPOCH_TABLE_MAX_HEAPS {
            return None;
        }
        let idx = self.heaps.len() as u32;
        self.heaps.push(heap);
        self.last_heap = (heap, idx);
        Some(idx)
    }

    #[inline]
    fn find_heap_idx(&self, heap: usize) -> Option<u32> {
        if self.last_heap.0 == heap && heap != usize::MAX {
            return Some(self.last_heap.1);
        }
        self.heaps.iter().position(|&h| h == heap).map(|p| p as u32)
    }

    #[cold]
    fn grow(&mut self) {
        if !self.use_large {
            if self.small_entries.is_empty() {
                self.small_entries
                    .resize(EPOCH_TABLE_INITIAL_CAP, EpochEntry::default());
                self.shift = 32 - EPOCH_TABLE_INITIAL_CAP.trailing_zeros();
                self.grow_at = EPOCH_TABLE_INITIAL_CAP / 2;
                return;
            }
            let min_cap = (self.small_entries.len() * 2).max(EPOCH_TABLE_INITIAL_CAP * 2);
            let new_cap = if self.large_entries.len() >= min_cap {
                // All stamps in `large_entries` are strictly from prior epochs because
                // this epoch only wrote into `small_entries`, so reuse without reallocating.
                self.large_entries.len()
            } else {
                self.large_entries = vec![EpochEntry::default(); min_cap];
                min_cap
            };
            let new_shift = 32 - new_cap.trailing_zeros();
            let new_mask = new_cap - 1;
            let epoch = self.epoch;
            for entry in &self.small_entries {
                if entry.epoch == epoch {
                    let mut idx = (entry.key.wrapping_mul(FIB_HASH_32) >> new_shift) as usize;
                    while self.large_entries[idx].epoch == epoch {
                        idx = (idx + 1) & new_mask;
                    }
                    self.large_entries[idx] = *entry;
                }
            }
            self.use_large = true;
            self.small_streak = 0;
            self.shift = new_shift;
            self.grow_at = new_cap / 2;
            return;
        }

        let new_cap = (self.large_entries.len() * 2).max(EPOCH_TABLE_INITIAL_CAP * 2);
        let new_shift = 32 - new_cap.trailing_zeros();
        let new_mask = new_cap - 1;
        let epoch = self.epoch;
        let mut new_entries = vec![EpochEntry::default(); new_cap];
        for entry in &self.large_entries {
            if entry.epoch == epoch {
                let mut idx = (entry.key.wrapping_mul(FIB_HASH_32) >> new_shift) as usize;
                while new_entries[idx].epoch == epoch {
                    idx = (idx + 1) & new_mask;
                }
                new_entries[idx] = *entry;
            }
        }
        self.large_entries = new_entries;
        self.small_streak = 0;
        self.shift = new_shift;
        self.grow_at = new_cap / 2;
    }

    /// Claim write position for `(heap, at)`. Returns `(write_idx, is_dedup_hit)`.
    #[inline]
    pub fn claim(&mut self, heap: usize, at: u32, next: usize) -> (usize, bool) {
        if at >= EPOCH_TABLE_MAX_SLOT {
            return self.claim_overflow(heap, at, next);
        }
        let Some(hidx) = self.heap_idx(heap) else {
            return self.claim_overflow(heap, at, next);
        };
        let Ok(next_u32) = u32::try_from(next) else {
            return self.claim_overflow(heap, at, next);
        };
        if self.occupied >= self.grow_at {
            self.grow();
        }
        let key = (hidx << 24) | at;
        let epoch = self.epoch;
        let shift = self.shift;
        let entries = if self.use_large {
            self.large_entries.as_mut_slice()
        } else {
            self.small_entries.as_mut_slice()
        };
        let mask = entries.len() - 1;
        let mut idx = ((key.wrapping_mul(FIB_HASH_32) >> shift) as usize) & mask;
        loop {
            let entry = &mut entries[idx];
            if entry.epoch != epoch {
                *entry = EpochEntry {
                    key,
                    epoch,
                    write_idx: next_u32,
                };
                self.occupied += 1;
                return (next, false);
            }
            if entry.key == key {
                return (entry.write_idx as usize, true);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    fn claim_overflow(&mut self, heap: usize, at: u32, next: usize) -> (usize, bool) {
        match self.overflow.entry((heap, at)) {
            std::collections::hash_map::Entry::Occupied(e) => (*e.get(), true),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(next);
                (next, false)
            }
        }
    }

    /// Fast batch-claim loop: hoists active slice, `shift`, `mask`, `epoch`,
    /// `grow_at`, and `last_heap` into registers across all slots in a boundary.
    #[inline]
    pub fn fill_slots<T>(
        &mut self,
        slots: impl IntoIterator<Item = (usize, u32, T)>,
        writes: &mut Vec<T>,
    ) -> u64 {
        let epoch = self.epoch;
        let mut occupied = self.occupied;
        let mut grow_at = self.grow_at;
        let mut last_heap = self.last_heap.0;
        let mut last_hidx = self.last_heap.1;
        let mut dedup_hits = 0u64;
        let mut shift = self.shift;
        let mut entries = if self.use_large {
            self.large_entries.as_mut_slice()
        } else {
            self.small_entries.as_mut_slice()
        };
        let mut mask = entries.len().wrapping_sub(1);

        for (heap, at, item) in slots {
            if heap == last_heap
                && heap != usize::MAX
                && at < EPOCH_TABLE_MAX_SLOT
                && occupied < grow_at
                && writes.len() < u32::MAX as usize
            {
                let key = (last_hidx << 24) | at;
                let mut idx = ((key.wrapping_mul(FIB_HASH_32) >> shift) as usize) & mask;
                loop {
                    let entry = &mut entries[idx];
                    if entry.epoch != epoch {
                        *entry = EpochEntry {
                            key,
                            epoch,
                            write_idx: writes.len() as u32,
                        };
                        occupied += 1;
                        writes.push(item);
                        break;
                    }
                    if entry.key == key {
                        dedup_hits += 1;
                        writes[entry.write_idx as usize] = item;
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            } else {
                self.occupied = occupied;
                let (index, hit) = self.claim(heap, at, writes.len());
                if hit {
                    dedup_hits += 1;
                    writes[index] = item;
                } else {
                    writes.push(item);
                }
                occupied = self.occupied;
                grow_at = self.grow_at;
                last_heap = self.last_heap.0;
                last_hidx = self.last_heap.1;
                shift = self.shift;
                entries = if self.use_large {
                    self.large_entries.as_mut_slice()
                } else {
                    self.small_entries.as_mut_slice()
                };
                mask = entries.len().wrapping_sub(1);
            }
        }
        self.occupied = occupied;
        dedup_hits
    }

    /// Look up the write position of `(heap, at)` in the current boundary.
    #[inline]
    pub fn position(&self, heap: usize, at: u32) -> Option<usize> {
        if at < EPOCH_TABLE_MAX_SLOT
            && let Some(hidx) = self.find_heap_idx(heap)
        {
            let key = (hidx << 24) | at;
            let epoch = self.epoch;
            let entries = if self.use_large {
                self.large_entries.as_slice()
            } else {
                self.small_entries.as_slice()
            };
            if !entries.is_empty() {
                let mask = entries.len() - 1;
                let mut idx = ((key.wrapping_mul(FIB_HASH_32) >> self.shift) as usize) & mask;
                loop {
                    let entry = &entries[idx];
                    if entry.epoch != epoch {
                        break;
                    }
                    if entry.key == key {
                        return Some(entry.write_idx as usize);
                    }
                    idx = (idx + 1) & mask;
                }
            }
            if self.overflow.is_empty() {
                return None;
            }
        }
        self.overflow.get(&(heap, at)).copied()
    }

    pub fn capacity(&self) -> usize {
        self.small_entries.capacity() + self.large_entries.capacity() + self.overflow.capacity()
    }

    pub fn overflow_len(&self) -> usize {
        self.overflow.len()
    }

    #[cfg(test)]
    pub fn force_epoch_for_test(&mut self, epoch: u32) {
        self.epoch = epoch;
    }

    #[cfg(test)]
    pub fn large_len_for_test(&self) -> usize {
        self.large_entries.len()
    }
}

// ---------------------------------------------------------------------------
// Part B: 512-slot direct-mapped L1 PSO cache with full key equality
// ---------------------------------------------------------------------------

pub const PSO_L1_SLOTS: usize = 512;
const PSO_L1_MASK: usize = PSO_L1_SLOTS - 1;

#[inline]
pub const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

struct L1Entry<K, V> {
    epoch: u64,
    key: K,
    value: V,
}

/// 512-slot direct-mapped L1 cache owned exclusively by a single thread
/// (zero `Mutex`, zero `Arc::clone` on borrowed `get`).
///
/// Safety invariant: `get` ALWAYS checks `entry.epoch == epoch && entry.key == *key`
/// so a hash collision or stale epoch can NEVER return a wrong value.
pub struct PsoL1Cache<K, V> {
    slots: Vec<Option<L1Entry<K, V>>>,
    last_epoch: u64,
}

impl<K, V> Default for PsoL1Cache<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> PsoL1Cache<K, V> {
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            last_epoch: 0,
        }
    }

    #[inline]
    fn ensure_init(&mut self) {
        if self.slots.is_empty() {
            self.slots.resize_with(PSO_L1_SLOTS, || None);
        }
    }

    #[inline]
    pub fn get(&self, epoch: u64, hash: u64, key: &K) -> Option<&V>
    where
        K: PartialEq,
    {
        if self.slots.is_empty() {
            return None;
        }
        let idx = (mix64(hash) as usize) & PSO_L1_MASK;
        let entry = self.slots[idx].as_ref()?;
        if entry.epoch == epoch && entry.key == *key {
            Some(&entry.value)
        } else {
            None
        }
    }

    #[inline]
    pub fn insert(&mut self, epoch: u64, hash: u64, key: K, value: V) {
        if !self.slots.is_empty() && self.last_epoch != epoch {
            self.slots.fill_with(|| None);
        }
        self.last_epoch = epoch;
        self.ensure_init();
        let idx = (mix64(hash) as usize) & PSO_L1_MASK;
        self.slots[idx] = Some(L1Entry { epoch, key, value });
    }
}

/// Full graphics PSO L1 key covering guest pipeline key (`pipeline_ptr`),
/// live vertex strides, bound color/depth/stencil formats, `rects`, and
/// `masked`. `blend_hash` and `ds_hash` are reserved discriminants (currently
/// `0` because blend/depth-stencil state are fixed per guest pipeline key).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GraphicsPsoL1Key {
    pub pipeline_ptr: u64,
    pub strides: [u32; 32],
    pub colors: [u32; 8],
    pub depth: u32,
    pub stencil: u32,
    pub rects: bool,
    pub masked: bool,
    pub blend_hash: u64,
    pub ds_hash: u64,
}

impl GraphicsPsoL1Key {
    #[inline]
    pub fn fast_hash(&self) -> u64 {
        let mut h = mix64(self.pipeline_ptr)
            ^ mix64(self.blend_hash.rotate_left(17))
            ^ mix64(self.ds_hash.rotate_left(31));
        let dsr = (u64::from(self.depth) << 32)
            | (u64::from(self.stencil) << 2)
            | (u64::from(self.rects) << 1)
            | u64::from(self.masked);
        h ^= mix64(dsr);
        for chunk in self.colors.chunks_exact(2) {
            let pair = (u64::from(chunk[0]) << 32) | u64::from(chunk[1]);
            if pair != 0 {
                h = mix64(h ^ pair);
            }
        }
        for (i, &s) in self.strides.iter().enumerate() {
            if s != 0 {
                h = mix64(h ^ ((i as u64) << 32) ^ u64::from(s));
            }
        }
        h
    }
}

// ---------------------------------------------------------------------------
// Part C: Inline <= 8 small maps/sets for DepthBatch before spilling
// ---------------------------------------------------------------------------

/// Inline small-array capacity before spilling to `WordMap` / `WordSet`.
pub const DEPTH_INLINE_CAP: usize = 8;

/// Small-pass read index: stores up to `DEPTH_INLINE_CAP` (`8`) entries inline
/// in a fixed stack array (zero heap allocation, linear scan in L1 cache) and
/// spills seamlessly into a `HashMap<K, usize, S>` on the 9th unique key.
pub struct SmallInlineMap<K: Copy + Eq + Hash, S: BuildHasher + Default> {
    inline: [(K, usize); DEPTH_INLINE_CAP],
    inline_len: u8,
    spilled: bool,
    map: HashMap<K, usize, S>,
}

impl<K: Copy + Eq + Hash + Default, S: BuildHasher + Default> Default for SmallInlineMap<K, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Copy + Eq + Hash + Default, S: BuildHasher + Default> SmallInlineMap<K, S> {
    pub fn new() -> Self {
        Self {
            inline: [(K::default(), 0); DEPTH_INLINE_CAP],
            inline_len: 0,
            spilled: false,
            map: HashMap::default(),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        if self.spilled {
            self.map.clear();
            self.spilled = false;
        }
    }

    #[inline]
    pub fn get(&self, key: &K) -> Option<usize> {
        if !self.spilled {
            for &(k, v) in &self.inline[..self.inline_len as usize] {
                if k == *key {
                    return Some(v);
                }
            }
            None
        } else {
            self.map.get(key).copied()
        }
    }

    #[inline]
    pub fn insert(&mut self, key: K, val: usize) {
        if !self.spilled {
            let len = self.inline_len as usize;
            for entry in &mut self.inline[..len] {
                if entry.0 == key {
                    entry.1 = val;
                    return;
                }
            }
            if len < DEPTH_INLINE_CAP {
                self.inline[len] = (key, val);
                self.inline_len = (len + 1) as u8;
                return;
            }
            self.spill();
        }
        self.map.insert(key, val);
    }

    #[cold]
    fn spill(&mut self) {
        self.spilled = true;
        self.map.reserve(DEPTH_INLINE_CAP * 2);
        for &(k, v) in &self.inline[..self.inline_len as usize] {
            self.map.insert(k, v);
        }
    }

    #[cfg(test)]
    pub fn is_spilled(&self) -> bool {
        self.spilled
    }
}

/// Small-pass write-seen set: stores up to `DEPTH_INLINE_CAP` (`8`) keys inline
/// before spilling seamlessly into a `HashSet<K, S>`.
pub struct SmallInlineSet<K: Copy + Eq + Hash, S: BuildHasher + Default> {
    inline: [K; DEPTH_INLINE_CAP],
    inline_len: u8,
    spilled: bool,
    set: HashSet<K, S>,
}

impl<K: Copy + Eq + Hash + Default, S: BuildHasher + Default> Default for SmallInlineSet<K, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Copy + Eq + Hash + Default, S: BuildHasher + Default> SmallInlineSet<K, S> {
    pub fn new() -> Self {
        Self {
            inline: [K::default(); DEPTH_INLINE_CAP],
            inline_len: 0,
            spilled: false,
            set: HashSet::default(),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        if self.spilled {
            self.set.clear();
            self.spilled = false;
        }
    }

    /// Inserts `key`, returning `true` if it was newly inserted.
    #[inline]
    pub fn insert(&mut self, key: K) -> bool {
        if !self.spilled {
            let len = self.inline_len as usize;
            for &k in &self.inline[..len] {
                if k == key {
                    return false;
                }
            }
            if len < DEPTH_INLINE_CAP {
                self.inline[len] = key;
                self.inline_len = (len + 1) as u8;
                return true;
            }
            self.spill();
        }
        self.set.insert(key)
    }

    #[cold]
    fn spill(&mut self) {
        self.spilled = true;
        self.set.reserve(DEPTH_INLINE_CAP * 2);
        for &k in &self.inline[..self.inline_len as usize] {
            self.set.insert(k);
        }
    }

    #[cfg(test)]
    pub fn is_spilled(&self) -> bool {
        self.spilled
    }
}

/// Stack-resident direct-mapped table size for zero-allocation record-time
/// pre-deduplication of `cmd.deferred_slots`.
pub const PRE_DEDUP_TABLE_LEN: usize = 64;

/// Zero-allocation in-place last-writer-wins pre-deduplication of a single
/// command's `deferred_slots` slice using a stack-resident 64-entry
/// direct-mapped table (or linear scan for `<= 8` entries).
///
/// Preserves exact `BoundarySlots::fill_groups` semantics:
/// - Each physical destination `(slot.heap, slot.twin.unwrap_or(slot.index))`
///   keeps its last occurrence's value (`slots[pos] = slot`).
/// - Direct-mapped collisions are lossless false misses (both entries stay
///   for `BoundarySlots` to merge) and each bucket always points to the
///   latest emitted position for its key, so last-writer-wins order holds.
pub(crate) fn pre_dedup_deferred_slots(
    slots: &mut Vec<super::metal_submit_plan::DeferredSlot>,
) -> usize {
    let len = slots.len();
    if len <= 1 {
        return 0;
    }
    if len <= 8 {
        let mut write_len = 0usize;
        for read_idx in 0..len {
            let slot = slots[read_idx];
            let physical = slot.twin.unwrap_or(slot.index);
            let mut dup_pos = None;
            for (pos, existing) in slots[..write_len].iter().enumerate() {
                if existing.heap == slot.heap && existing.twin.unwrap_or(existing.index) == physical {
                    dup_pos = Some(pos);
                    break;
                }
            }
            if let Some(pos) = dup_pos {
                slots[pos] = slot;
            } else {
                slots[write_len] = slot;
                write_len += 1;
            }
        }
        let dropped = len - write_len;
        if dropped != 0 {
            slots.truncate(write_len);
        }
        return dropped;
    }
    const MASK: usize = PRE_DEDUP_TABLE_LEN - 1;
    let mut table = [(0usize, 0u32, 0u32); PRE_DEDUP_TABLE_LEN];
    let mut write_len = 0usize;
    for read_idx in 0..len {
        let slot = slots[read_idx];
        let physical = slot.twin.unwrap_or(slot.index);
        let bucket = ((((slot.heap as u32).wrapping_mul(FIB_HASH_32))
            ^ physical.wrapping_mul(FIB_HASH_32)) as usize)
            & MASK;
        let (t_heap, t_phys, pos_plus_1) = table[bucket];
        if pos_plus_1 != 0 && t_heap == slot.heap && t_phys == physical {
            slots[(pos_plus_1 - 1) as usize] = slot;
        } else {
            let pos = write_len;
            slots[pos] = slot;
            write_len += 1;
            if let Ok(p1) = u32::try_from(pos + 1) {
                table[bucket] = (slot.heap, physical, p1);
            }
        }
    }
    let dropped = len - write_len;
    if dropped != 0 {
        slots.truncate(write_len);
    }
    dropped
}

/// Gated record-time pre-deduplication of `cmd.deferred_slots`.
/// - `Mode::Off`: no-op.
/// - `Mode::On`: compacts in place with zero heap allocation and records `pre_dedup_dropped`.
/// - `Mode::Shadow`: keeps `slots` untouched, runs pre-dedup on a clone, verifies
///   exact `BoundarySlots` parity (reporting `"pre_dedup_deferred"` on mismatch),
///   and records `pre_dedup_dropped`.
#[inline]
pub(crate) fn pre_dedup_deferred_slots_gated(
    slots: &mut Vec<super::metal_submit_plan::DeferredSlot>,
) {
    if slots.len() <= 1 {
        return;
    }
    match mode() {
        Mode::Off => {}
        Mode::On => {
            let dropped = pre_dedup_deferred_slots(slots);
            if dropped != 0 {
                add_pre_dedup_dropped(dropped as u64);
            }
        }
        Mode::Shadow => {
            let mut shadow = slots.clone();
            let dropped = pre_dedup_deferred_slots(&mut shadow);
            if dropped != 0 {
                add_pre_dedup_dropped(dropped as u64);
            }
            let mut orig_plan = super::metal_submit_plan::BoundarySlots::default();
            orig_plan.fill_groups_with([slots.as_slice()], false);
            let mut dedup_plan = super::metal_submit_plan::BoundarySlots::default();
            dedup_plan.fill_groups_with([shadow.as_slice()], false);
            if orig_plan.writes != dedup_plan.writes {
                note_mismatch("pre_dedup_deferred");
            }
        }
    }
}

/// Pre-built groups of real [`super::metal_submit_plan::DeferredSlot`]s for
/// benchmarking shipped [`super::metal_submit_plan::BoundarySlots`] methods.
pub struct BenchSlotGroups {
    groups: Vec<Vec<super::metal_submit_plan::DeferredSlot>>,
    total_slots: usize,
}

impl BenchSlotGroups {
    pub fn from_tuples(groups: Vec<Vec<(usize, u32, u64)>>) -> Self {
        let mut total_slots = 0usize;
        let groups = groups
            .into_iter()
            .map(|g| {
                total_slots += g.len();
                g.into_iter()
                    .map(|(heap, index, handle)| super::metal_submit_plan::DeferredSlot {
                        heap,
                        index,
                        handle,
                        twin: None,
                    })
                    .collect()
            })
            .collect();
        Self { groups, total_slots }
    }

    pub fn total_slots(&self) -> usize {
        self.total_slots
    }
}

/// Public benchmark wrapper around shipped [`super::metal_submit_plan::BoundarySlots`].
#[derive(Default)]
pub struct BenchBoundarySlots {
    inner: super::metal_submit_plan::BoundarySlots,
}

impl BenchBoundarySlots {
    pub fn fill_groups_hashmap(&mut self, groups: &BenchSlotGroups) -> u64 {
        self.inner
            .fill_groups_with(groups.groups.iter().map(Vec::as_slice), false);
        self.checksum()
    }

    pub fn fill_groups_flat(&mut self, groups: &BenchSlotGroups) -> u64 {
        self.inner
            .fill_groups_with(groups.groups.iter().map(Vec::as_slice), true);
        self.checksum()
    }

    pub fn fill_groups_epoch(&mut self, groups: &BenchSlotGroups) -> u64 {
        self.inner
            .fill_groups_epoch(groups.groups.iter().map(Vec::as_slice));
        self.checksum()
    }

    pub fn fill_epoch_exact_hint(&mut self, groups: &BenchSlotGroups) -> u64 {
        let mut previous = &[][..];
        self.inner.fill_epoch(
            groups
                .groups
                .iter()
                .map(Vec::as_slice)
                .filter(|group| {
                    if group.is_empty() || *group == previous {
                        return false;
                    }
                    previous = group;
                    true
                })
                .flatten()
                .copied(),
            groups.total_slots,
        );
        self.checksum()
    }

    fn checksum(&self) -> u64 {
        let mut sum = self.inner.writes.len() as u64;
        for s in &self.inner.writes {
            sum = sum
                .wrapping_mul(31)
                .wrapping_add(s.handle ^ u64::from(s.index) ^ (s.heap as u64));
        }
        sum
    }
}

#[cfg(test)]
#[path = "metal_plan_pso_depth_fast_tests.rs"]
mod tests;
