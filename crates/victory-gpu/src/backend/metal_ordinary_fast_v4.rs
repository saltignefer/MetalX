//! W12-259 `VICTORY_METAL_ORDINARY_FAST_V4` (P4-A, off by default; `0`/`off`,
//! `1`/`on`/`true`, `shadow`). Pure runtime-only (`0` shader cache changes,
//! `100%` lossless) optimization of `submit_deferred_refresh_ms`:
//!
//! 1. **Persistent cross-boundary `FAST_WINDOWS` + `FAST_RADIX` ([`PersistentWindows`]):**
//!    Persists `FAST_WINDOWS` and `FAST_RADIX` inside `BoundaryScratch` across
//!    the ~40 boundaries/frame instead of tearing them down on every boundary.
//!    Invalidates cleanly on any provenance epoch change ([`WindowEpochs`]:
//!    `title_memory_gen`, `wrapper_gen`, `allocation_gen`, `pool_retires`),
//!    VRAM pressure, shutdown, or capacity cap (`WINDOW_CAP`), while retaining
//!    per-lookup `FastWindows::lookup` validation (`mapping_snapshot`,
//!    `span_live`, `SlotMemory::for_range`).
//! 2. **Submit-thread mirror of `self.typed` ([`TypedMirror`]):**
//!    Bounded submit-thread-only mirror of `(gpu_va, bytes, format) -> DescriptorEntry`
//!    invalidated on every `typed_evict_gen` bump (bumped under `self.typed`
//!    lock on every eviction/removal). Stores plain `DescriptorEntry` values
//!    (no raw pointers, no retained `MTLTexture` handles that could pin VRAM);
//!    soundness holds because `typed_evict_gen` unchanged guarantees `self.typed`
//!    still owns the backing `Texture`.
//! 3. **Single-pass Direct/Typed fast writer ([`fast_direct_eligible`]):**
//!    Eliminates double `slot_holds` / double `SlotRecord::resolve` and skips
//!    10-table `snapshot_slot` + `finish_write_record` when overwriting a
//!    non-texture slot with a resolved Direct plain or Direct typed buffer,
//!    keeping `SlotFacts` (`LOCKFREE_FACTS=1`), `guest_slots`, `gpu_slots`,
//!    `pool_ranges`, `tables`, `min_lod`, and `SlotStamp` (`DEFERRED_ORDINARY_V3=1`)
//!    100% consistent.
//! 4. **Off-lock pre-resolution of `plan.ordinary()` ([`PreResolvedMeta`], [`revalidate_pre_resolved`]):**
//!    Pre-resolves Direct plain and mirrored Direct typed slots BEFORE
//!    acquiring `HeapsGuard`, then revalidates `(key, record_is_live,
//!    WindowEpochs, SlotMemory::for_range, typed_evict_gen, encoded.records,
//!    pool_stamp)` under `HeapsGuard` before committing, falling back cleanly
//!    to the locked path on any race.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::descriptor::SlotMemory;

use super::metal_fast_slots::FastWindows;
use super::metal_va_radix::RadixWindows;

/// Wire representation of `victory_metal::ir::DescriptorEntry`:
/// `[gpu_va, texture_view_id, metadata]`. Kept as plain words so the model
/// compiles and tests identically on Linux host tests and Windows MSVC.
pub(crate) type EntryWords = [u64; 3];

/// Maximum windows kept in [`PersistentWindows`] before restarting cleanly.
pub(crate) const WINDOW_CAP: usize = 2048;

/// Touch/age genuinely hit window spans every N boundaries so active LRU aging stays current.
pub(crate) const TOUCH_INTERVAL: u32 = 32;

/// Drop untouched cached windows after N consecutive idle boundaries (well
/// below `EVICT_MIN_AGE = 64`) so idle `Buffer` clones release proactively
/// even without global VRAM pressure.
pub(crate) const IDLE_WINDOW_BOUNDARIES: u32 = 32;

/// Maximum entries kept in [`TypedMirror`] before clearing cleanly.
pub(crate) const TYPED_MIRROR_CAP: usize = 8192;

/// Log `[vm-ordinary-fast-v4]` summary every N boundaries while active.
const SUMMARY_EVERY: u64 = 2048;

/// Cap immediate `tracing::warn!` spam on shadow mismatches.
const WARN_FIRST: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

/// Parses `VICTORY_METAL_ORDINARY_FAST_V4`: `1`, `on` or `true` -> `On`,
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
    let mode = mode_for(std::env::var("VICTORY_METAL_ORDINARY_FAST_V4").ok().as_deref());
    let code = match mode {
        Mode::Off => 0,
        Mode::Shadow => 1,
        Mode::On => 2,
    };
    if MODE.compare_exchange(UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        match mode {
            Mode::Off => {}
            Mode::On => tracing::info!(
                "[vm-ordinary-fast-v4] active: persistent FAST_WINDOWS/FAST_RADIX, TypedMirror, fast direct/typed writer, off-lock pre-resolution (VICTORY_METAL_ORDINARY_FAST_V4=1)"
            ),
            Mode::Shadow => tracing::info!(
                "[vm-ordinary-fast-v4] shadow: comparing persistent windows, TypedMirror, and off-lock pre-resolution against reference path (VICTORY_METAL_ORDINARY_FAST_V4=shadow)"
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
pub(crate) fn active() -> bool {
    mode() != Mode::Off
}

/// Telemetry counters for `[vm-ordinary-fast-v4]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    WindowHits = 0,
    WindowInvalidations = 1,
    TypedMirrorHits = 2,
    TypedMirrorMisses = 3,
    OfflockHits = 4,
    OfflockMisses = 5,
    OfflockRaced = 6,
    FastWrites = 7,
    Mismatches = 8,
}

const COUNT_LEN: usize = 9;
static COUNTS: [AtomicU64; COUNT_LEN] = [const { AtomicU64::new(0) }; COUNT_LEN];
static BOUNDARIES: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn count(which: Count, n: u64) {
    if n != 0 {
        COUNTS[which as usize].fetch_add(n, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TelemetrySnapshot {
    pub(crate) window_hits: u64,
    pub(crate) window_invalidations: u64,
    pub(crate) typed_mirror_hits: u64,
    pub(crate) typed_mirror_misses: u64,
    pub(crate) offlock_hits: u64,
    pub(crate) offlock_misses: u64,
    pub(crate) offlock_raced: u64,
    pub(crate) fast_writes: u64,
    pub(crate) mismatches: u64,
}

pub(crate) fn telemetry_snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        window_hits: COUNTS[Count::WindowHits as usize].load(Ordering::Relaxed),
        window_invalidations: COUNTS[Count::WindowInvalidations as usize].load(Ordering::Relaxed),
        typed_mirror_hits: COUNTS[Count::TypedMirrorHits as usize].load(Ordering::Relaxed),
        typed_mirror_misses: COUNTS[Count::TypedMirrorMisses as usize].load(Ordering::Relaxed),
        offlock_hits: COUNTS[Count::OfflockHits as usize].load(Ordering::Relaxed),
        offlock_misses: COUNTS[Count::OfflockMisses as usize].load(Ordering::Relaxed),
        offlock_raced: COUNTS[Count::OfflockRaced as usize].load(Ordering::Relaxed),
        fast_writes: COUNTS[Count::FastWrites as usize].load(Ordering::Relaxed),
        mismatches: COUNTS[Count::Mismatches as usize].load(Ordering::Relaxed),
    }
}

/// Logs `[vm-ordinary-fast-v4]` periodic summary on active/shadow runs.
pub(crate) fn note_boundary() {
    if !active() {
        return;
    }
    let n = BOUNDARIES.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(SUMMARY_EVERY) {
        let s = telemetry_snapshot();
        tracing::info!(
            boundaries = n,
            window_hits = s.window_hits,
            window_invalidations = s.window_invalidations,
            typed_mirror_hits = s.typed_mirror_hits,
            typed_mirror_misses = s.typed_mirror_misses,
            offlock_hits = s.offlock_hits,
            offlock_misses = s.offlock_misses,
            offlock_raced = s.offlock_raced,
            fast_writes = s.fast_writes,
            mismatches = s.mismatches,
            "[vm-ordinary-fast-v4] summary"
        );
    }
}

/// Records a shadow-mode mismatch and logs the first [`WARN_FIRST`].
pub(crate) fn note_mismatch(
    site: &'static str,
    heap_ptr: usize,
    index: u32,
    expected: EntryWords,
    actual: EntryWords,
) {
    let n = COUNTS[Count::Mismatches as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= WARN_FIRST {
        tracing::warn!(
            site,
            heap = format_args!("{heap_ptr:#x}"),
            index,
            expected_gpu = format_args!("{:#x}", expected[0]),
            expected_tex = format_args!("{:#x}", expected[1]),
            expected_meta = format_args!("{:#x}", expected[2]),
            actual_gpu = format_args!("{:#x}", actual[0]),
            actual_tex = format_args!("{:#x}", actual[1]),
            actual_meta = format_args!("{:#x}", actual[2]),
            mismatches = n,
            "[vm-ordinary-fast-v4] shadow mismatch"
        );
    }
}

/// Exact provenance epoch tuple governing [`PersistentWindows`] validity across
/// boundaries. Any change in any field invalidates the persisted window cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WindowEpochs {
    /// `title_memory::title_memory_generation()` (registrations, releases, remaps).
    pub(crate) title_memory_gen: u64,
    /// `SlotMemory::now().wrappers` (wrapper evictions, remaps, retirements).
    pub(crate) wrapper_gen: u64,
    /// `MetalBackend::allocation_generation` (reclaimed title backing / decommit).
    pub(crate) allocation_gen: u64,
    /// `victory_metal::pool::section_retires()` (pool section retirements).
    pub(crate) pool_retires: u64,
}

/// Outcome of [`PersistentWindows::return_after_boundary`].
pub(crate) struct ReturnOutcome<B> {
    /// Buffers that actually received a lookup hit and are due for LRU touch.
    pub(crate) to_touch: Vec<B>,
    /// Buffers dropped due to pressure, epoch move, cap, or idle eviction.
    /// Callers MUST drop these without calling `touch_spans` so LRU aging
    /// is never artificially reset on idle/evicted windows.
    pub(crate) dropped: Vec<B>,
}

/// Cut 1: Persistent cross-boundary `FAST_WINDOWS` + `FAST_RADIX` container
/// stored on `MetalBackend` behind a leaf mutex (cleared immediately before
/// `reclaim_wrapped_at_boundary` inspects `Chunks`, on `retire_title_backing`,
/// on shutdown, on any `WindowEpochs` change, or after `IDLE_WINDOW_BOUNDARIES`
/// untouched boundaries).
pub(crate) struct PersistentWindows<B> {
    windows: Option<FastWindows<B>>,
    radix: RadixWindows<B, u64>,
    epochs: Option<WindowEpochs>,
    boundaries_since_touch: u32,
    cap: usize,
}

impl<B: Clone> Default for PersistentWindows<B> {
    fn default() -> Self {
        Self::with_cap(WINDOW_CAP)
    }
}

impl<B: Clone> PersistentWindows<B> {
    pub(crate) fn with_cap(cap: usize) -> Self {
        Self {
            windows: None,
            radix: RadixWindows::new(),
            epochs: None,
            boundaries_since_touch: 0,
            cap: cap.max(1),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.windows.as_ref().map_or(0, FastWindows::len)
    }

    #[cfg(test)]
    pub(crate) fn epochs(&self) -> Option<WindowEpochs> {
        self.epochs
    }

    /// Drops all cached windows and radix entries, returning the held buffers
    /// so the caller can age/release them cleanly.
    pub(crate) fn clear(&mut self) -> Vec<B> {
        self.radix.clear();
        self.epochs = None;
        self.boundaries_since_touch = 0;
        self.windows
            .take()
            .map(|w| w.into_buffers().collect())
            .unwrap_or_default()
    }

    /// Checks whether the persisted cache is still valid for `current` epochs
    /// (and not forced to clear by VRAM pressure or shutdown, nor past `cap`).
    /// Returns `(windows, radix, dropped_buffers)` ready to install into TLS.
    pub(super) fn take_for_boundary(
        &mut self,
        current: WindowEpochs,
        force_clear: bool,
    ) -> (FastWindows<B>, RadixWindows<B, u64>, Vec<B>) {
        let stale_epoch = self.epochs.is_some_and(|saved| saved != current);
        let over_cap = self.windows.as_ref().is_some_and(|w| w.len() >= self.cap);
        if force_clear || stale_epoch || over_cap {
            let had_any = self.len() != 0;
            let dropped = self.clear();
            if had_any {
                count(Count::WindowInvalidations, 1);
            }
            self.epochs = (!force_clear).then_some(current);
            return (FastWindows::default(), RadixWindows::new(), dropped);
        }
        self.epochs = Some(current);
        let windows = self.windows.take().unwrap_or_default();
        let radix = std::mem::replace(&mut self.radix, RadixWindows::new());
        (windows, radix, Vec::new())
    }

    /// Saves `windows` and `radix` back after a boundary, unless `force_clear`
    /// (VRAM pressure / shutdown), epochs moved during the boundary, or the
    /// window count reached `cap`. Proactively drops windows that went
    /// untouched for [`IDLE_WINDOW_BOUNDARIES`] consecutive boundaries (also
    /// clearing `radix` so no idle `Buffer` clone lingers there) and collects
    /// LRU touches ONLY for windows that actually received a lookup hit since
    /// the last touch. Never touches dropped windows.
    pub(super) fn return_after_boundary(
        &mut self,
        mut windows: FastWindows<B>,
        mut radix: RadixWindows<B, u64>,
        end_epochs: WindowEpochs,
        force_clear: bool,
        mut radix_mapping: impl FnMut(u64, u64) -> Option<u64>,
    ) -> ReturnOutcome<B>
    where
        B: Clone,
    {
        let epoch_moved = self.epochs.is_some_and(|saved| saved != end_epochs);
        let over_cap = windows.len() >= self.cap;
        if force_clear || epoch_moved || over_cap {
            let had_any = windows.len() != 0;
            radix.clear();
            self.windows = None;
            self.radix.clear();
            self.epochs = None;
            self.boundaries_since_touch = 0;
            if had_any {
                count(Count::WindowInvalidations, 1);
            }
            return ReturnOutcome {
                to_touch: Vec::new(),
                dropped: windows.into_buffers().collect(),
            };
        }
        // W12-259b: sync O(1) radix hit flags once per boundary before idle pruning.
        radix.drain_hit_starts(|start| windows.mark_hit_exact(start));
        self.boundaries_since_touch = self.boundaries_since_touch.saturating_add(1);
        let collect_touches = self.boundaries_since_touch >= TOUCH_INTERVAL;
        if collect_touches {
            self.boundaries_since_touch = 0;
        }
        let (to_touch, dropped_idle) = windows.end_boundary(IDLE_WINDOW_BOUNDARIES, collect_touches);
        if !dropped_idle.is_empty() {
            // Clear radix so it drops any `Buffer` clones of pruned idle windows,
            // then re-index all surviving windows so FAST_RADIX never goes empty.
            radix.clear();
            for fill in windows.fills() {
                let len = fill.check.1.saturating_sub(fill.check.0);
                let mapping = radix_mapping(fill.check.0, len);
                radix.follow(fill.clone(), mapping, false);
            }
        }
        self.windows = Some(windows);
        self.radix = radix;
        self.epochs = Some(end_epochs);
        ReturnOutcome { to_touch, dropped: dropped_idle }
    }
}

/// Cut 2: Submit-thread-only mirror of `MetalBackend::typed`.
///
/// Stores plain [`DescriptorEntry`] values (no raw pointers, no retained
/// `MTLTexture` handles) guarded by `backend_id` and `typed_evict_gen`.
/// Every eviction/removal from `MetalBackend::typed` bumps `typed_evict_gen`
/// with `Ordering::Release` BEFORE releasing `self.typed`'s mutex; every lookup
/// here checks `typed_evict_gen.load(Ordering::Acquire)` and clears on any
/// mismatch, guaranteeing a mirrored entry is returned ONLY while `self.typed`
/// still owns its backing `Texture`.
pub(crate) struct TypedMirror {
    backend_id: usize,
    evict_gen: u64,
    entries: crate::fx::Map<(u64, u64, u32), EntryWords>,
    cap: usize,
}

impl Default for TypedMirror {
    fn default() -> Self {
        Self::with_cap(TYPED_MIRROR_CAP)
    }
}

impl TypedMirror {
    pub(crate) fn with_cap(cap: usize) -> Self {
        Self {
            backend_id: 0,
            evict_gen: 0,
            entries: crate::fx::Map::default(),
            cap: cap.max(1),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn evict_gen(&self) -> u64 {
        self.evict_gen
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.evict_gen = 0;
        self.backend_id = 0;
    }

    #[inline]
    pub(crate) fn sync(&mut self, backend_id: usize, current_gen: u64) {
        if self.backend_id != backend_id || self.evict_gen != current_gen {
            self.entries.clear();
            self.backend_id = backend_id;
            self.evict_gen = current_gen;
        }
    }

    /// Looks up `key = (gpu_va, bytes, format)` without locking `self.typed`.
    /// Clears the mirror and returns `None` if `typed_evict_gen` advanced or
    /// `backend_id` changed.
    #[inline]
    pub(crate) fn get(
        &mut self,
        backend_id: usize,
        current_gen: u64,
        key: (u64, u64, u32),
    ) -> Option<EntryWords> {
        self.sync(backend_id, current_gen);
        self.entries.get(&key).copied()
    }

    /// Read-only lookup for parallel workers (`VICTORY_METAL_PARALLEL_SYNC_HEAP`).
    /// Returns `None` if `backend_id` or `evict_gen` does not match `current_gen`.
    #[inline]
    pub(crate) fn get_readonly(
        &self,
        backend_id: usize,
        current_gen: u64,
        key: (u64, u64, u32),
    ) -> Option<EntryWords> {
        if self.backend_id != backend_id || self.evict_gen != current_gen {
            return None;
        }
        self.entries.get(&key).copied()
    }

    /// Populates `key -> entry` after a locked `self.typed` read/create.
    /// Refuses to insert (and clears) if `typed_evict_gen` advanced between
    /// reading `self.typed` and inserting here.
    #[inline]
    pub(crate) fn insert(
        &mut self,
        backend_id: usize,
        gen_before: u64,
        gen_after: u64,
        key: (u64, u64, u32),
        entry: EntryWords,
    ) -> bool {
        if gen_before != gen_after {
            self.entries.clear();
            self.backend_id = backend_id;
            self.evict_gen = gen_after;
            return false;
        }
        self.sync(backend_id, gen_after);
        if self.entries.len() >= self.cap && !self.entries.contains_key(&key) {
            self.entries.clear();
        }
        self.entries.insert(key, entry);
        true
    }
}

/// Result of consulting the current thread's [`TypedMirror`].
/// Distinguishes `Inactive` (non-submit thread with no mirror installed) from
/// `Miss` (submit thread with mirror active) so non-submit threads never skew
/// `TypedMirrorMisses` telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MirrorLookup {
    Inactive,
    Miss,
    Hit(EntryWords),
}

/// Zero-overhead passthrough iterator when `V4=0` (or no off-lock slots were
/// committed), avoiding `.enumerate().filter()` on the `V4=0` hot path.
pub(crate) enum SkipHandled<'a, I> {
    All(I),
    Filtered { inner: I, handled: &'a [bool], idx: usize },
}

impl<'a, I: Iterator> Iterator for SkipHandled<'a, I> {
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::All(inner) => inner.next(),
            Self::Filtered { inner, handled, idx } => loop {
                let item = inner.next()?;
                let i = *idx;
                *idx += 1;
                if !handled.get(i).copied().unwrap_or(false) {
                    return Some(item);
                }
            },
        }
    }
}

/// Side-table occupancy flags checked by [`fast_direct_eligible`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FastDirectSideTables {
    pub(crate) in_encoded_records: bool,
    pub(crate) has_texture_key: bool,
    pub(crate) has_depth_view: bool,
    pub(crate) has_writeback_view: bool,
    pub(crate) has_provisional: bool,
    pub(crate) has_provisional_token: bool,
    pub(crate) has_evicted: bool,
    pub(crate) has_texture_retry: bool,
    pub(crate) has_alias: bool,
}

/// Cut 3: Eligibility check for the single-pass Direct/Typed fast writer
/// (skipping 10-table `snapshot_slot` and `finish_write_record`).
///
/// Self-contained and sound iff:
/// - `key` is not in `encoded.records` (not a texture encoded this boundary),
/// - `old_entry` is NOT a texture (`gpu_va != 0 || texture_view_id == 0`),
/// - `new_entry` is a valid buffer entry (`gpu_va != 0`),
/// - NONE of `texture_keys`, `depth_views`, `writeback_views`, `provisional`,
///   `provisional_tokens`, `evicted_slots`, `texture_retries`, or `aliases`
///   hold state for this slot.
#[inline]
pub(crate) fn fast_direct_eligible(
    old_entry: EntryWords,
    new_entry: EntryWords,
    side: &FastDirectSideTables,
) -> bool {
    if side.in_encoded_records {
        return false;
    }
    let old_is_texture = old_entry[0] == 0 && old_entry[1] != 0;
    if old_is_texture || new_entry[0] == 0 {
        return false;
    }
    !side.has_texture_key
        && !side.has_depth_view
        && !side.has_writeback_view
        && !side.has_provisional
        && !side.has_provisional_token
        && !side.has_evicted
        && !side.has_texture_retry
        && !side.has_alias
}

/// Cut 4: Off-lock pre-resolved Direct plain or Direct typed ordinary slot,
/// captured BEFORE acquiring `HeapsGuard` and revalidated under `HeapsGuard`
/// before committing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreResolvedMeta {
    pub(crate) heap_ptr: usize,
    pub(crate) index: u32,
    pub(crate) handle: u64,
    pub(crate) key: [u32; 2],
    pub(crate) entry: EntryWords,
    pub(crate) va: u64,
    pub(crate) bytes: u64,
    pub(crate) table: (u64, u32),
    pub(crate) uav: bool,
    pub(crate) cut: bool,
    pub(crate) is_typed: bool,
    pub(crate) check: (u64, u64),
    pub(crate) window_memory: SlotMemory,
    pub(crate) window_epochs: WindowEpochs,
    pub(crate) typed_gen: Option<u64>,
}

/// Outcome of revalidating a [`PreResolvedMeta`] under `HeapsGuard`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RevalidateResult {
    Valid,
    RacedKey,
    RacedDeadRecord,
    RacedWindowEpoch,
    RacedSlotMemory,
    RacedTypedEvict,
    RacedEncodedTexture,
    RacedPoolStamp,
}

/// Revalidates an off-lock pre-resolved slot under `HeapsGuard`.
///
/// Every possible concurrent mutation between off-lock pre-resolve and
/// `HeapsGuard` acquire is checked:
/// 1. Title mutated descriptor slot (`cur_key != Some(pre.key)`),
/// 2. Descriptor record died (`!record_live`),
/// 3. Any global provenance / remap / wrapper / reclaim / pool retire epoch
///    advanced (`cur_epochs != pre.window_epochs`),
/// 4. Range-scoped `SlotMemory::for_range(pre.check)` changed,
/// 5. For typed views, `typed_evict_gen` advanced (`Some(cur_typed_gen) != pre.typed_gen`),
/// 6. Key was encoded as a texture this boundary (`in_encoded_records`),
/// 7. Slot is owned by a pool stamp (`is_pool_stamp`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn revalidate_pre_resolved(
    pre: &PreResolvedMeta,
    cur_key: Option<[u32; 2]>,
    record_live: bool,
    cur_epochs: WindowEpochs,
    cur_slot_memory: SlotMemory,
    cur_typed_gen: u64,
    in_encoded_records: bool,
    is_pool_stamp: bool,
) -> RevalidateResult {
    if cur_key != Some(pre.key) {
        return RevalidateResult::RacedKey;
    }
    if !record_live {
        return RevalidateResult::RacedDeadRecord;
    }
    if cur_epochs != pre.window_epochs {
        return RevalidateResult::RacedWindowEpoch;
    }
    if cur_slot_memory != pre.window_memory {
        return RevalidateResult::RacedSlotMemory;
    }
    if pre.is_typed && pre.typed_gen != Some(cur_typed_gen) {
        return RevalidateResult::RacedTypedEvict;
    }
    if in_encoded_records {
        return RevalidateResult::RacedEncodedTexture;
    }
    if is_pool_stamp {
        return RevalidateResult::RacedPoolStamp;
    }
    RevalidateResult::Valid
}

#[cfg(test)]
#[path = "metal_ordinary_fast_v4_tests.rs"]
mod tests;
