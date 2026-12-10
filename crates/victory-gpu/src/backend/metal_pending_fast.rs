//! Fast path for pending title descriptor writes (`hs_pending`) in
//! `MetalBackend::boundary_slots`, enabled by default (`VICTORY_METAL_PENDING_FAST=shadow`
//! for shadow equivalence verification).
//!
//! `boundary_slots` opens `FAST_WINDOWS` before `hs_pending`, resolves each
//! slot's `SlotRecord` at most once (shared between `ViewTables` and encoding),
//! and — when `old == entry` with an unchanged side-table ownership shape —
//! updates only the slot's record key in place in O(1) while skipping unchanged
//! `ViewTables` words.
//!
//! In `shadow`, the backend evaluates the exact same fast-path classification,
//! predicts the resulting side-table state, runs the full legacy bookkeeping,
//! and checks every side table for equivalence (`hs_pend_fast_mismatch`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::descriptor::SlotScope;

/// `VICTORY_METAL_PENDING_STAMPS`.
///
/// - Unset (or empty): defaults to [`PendingStamps::Narrow`] on Series S
///   (`VICTORY_CONSOLE=series-s`) without native ray tracing (`VICTORY_RT != native`),
///   and [`PendingStamps::Off`] on Series X or native RT.
/// - `0` / `off`: pending writes publish no stamp.
/// - `shadow`: publishes into a separate shadow stamp table and compares hits.
/// - `narrow`: publishes like `on`, but strictly only [`SlotScope::Texture`]
///   and [`SlotScope::Static`] (never `Range`, `Pool`, or `Global`), and never
///   for slots in `heap.provisional` or `heap.evicted_slots`.
/// - `1` / `on`: parked and unsafe (WARN; publishes `Range` stamps).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PendingStamps {
    Off,
    Shadow,
    Narrow,
    On,
}

/// Parses `VICTORY_METAL_PENDING_STAMPS`.
pub(crate) fn parse_pending_stamps(value: Option<&str>) -> PendingStamps {
    match value.map(str::trim) {
        Some("1" | "on") => PendingStamps::On,
        Some("narrow") => PendingStamps::Narrow,
        Some("shadow") => PendingStamps::Shadow,
        _ => PendingStamps::Off,
    }
}

/// Resolves `VICTORY_METAL_PENDING_STAMPS` for `(console, rt)`: unset (or empty)
/// defaults to [`PendingStamps::Narrow`] on Series S (`VICTORY_CONSOLE=series-s`)
/// without native ray tracing (`VICTORY_RT != native`), while any explicit value
/// keeps priority and Series X or native RT stay [`PendingStamps::Off`] by default.
pub(crate) fn pending_stamps_for(
    value: Option<&str>,
    console: crate::console::Console,
    rt: crate::rt::Mode,
) -> PendingStamps {
    let trimmed = value.map(str::trim).filter(|v| !v.is_empty());
    match trimmed {
        Some(v) => parse_pending_stamps(Some(v)),
        None if super::metal_async_queue::series_default(None, console, rt) => PendingStamps::Narrow,
        None => PendingStamps::Off,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PendingStampDecision {
    Publish,
    RefusedUnfit,
    RefusedRange,
    RefusedGlobal,
    RefusedPure,
}

/// Whether a pending slot write may queue a stamp for publication after
/// `uploads.finish()`.
///
/// In [`PendingStamps::Narrow`], only [`SlotScope::Texture`] and
/// [`SlotScope::Static`] are ever eligible, and slots in `heap.provisional`
/// or `heap.evicted_slots` are refused as unfit. [`SlotScope::Range`] (as well
/// as `Global` / `Pool`) is refused with [`PendingStampDecision::RefusedRange`]
/// and never published.
pub(crate) fn decide_pending_stamp(
    mode: PendingStamps,
    cacheable: bool,
    provisional: bool,
    evicted: bool,
    scope: SlotScope,
    pure_owned: impl FnOnce() -> bool,
) -> PendingStampDecision {
    if !cacheable || (mode == PendingStamps::Narrow && (provisional || evicted)) {
        return PendingStampDecision::RefusedUnfit;
    }
    if mode == PendingStamps::Narrow {
        if !matches!(scope, SlotScope::Texture(..) | SlotScope::Static) {
            return PendingStampDecision::RefusedRange;
        }
    } else if matches!(scope, SlotScope::Global) {
        return PendingStampDecision::RefusedGlobal;
    }
    if pure_owned() {
        return PendingStampDecision::RefusedPure;
    }
    PendingStampDecision::Publish
}

/// Final publication-sink guard for [`PendingStamps`]. In `Narrow` mode,
/// `SlotScope::Range`, `Pool`, and `Global` can never be published even if
/// queued by another path.
pub(crate) fn pending_stamp_publish_allowed(mode: PendingStamps, scope: SlotScope) -> bool {
    match mode {
        PendingStamps::On | PendingStamps::Shadow => true,
        PendingStamps::Narrow => matches!(scope, SlotScope::Texture(..) | SlotScope::Static),
        PendingStamps::Off => false,
    }
}

/// Mode for the `hs_pending` fast path (`On` by default; `VICTORY_METAL_PENDING_FAST=shadow`
/// runs shadow equivalence checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PendingFast {
    /// Default: open `FAST_WINDOWS` early, single `record.resolve()`, skip
    /// unchanged `ViewTables` words, and perform O(1) in-place `replace_key`
    /// on `same_binding` slots.
    On,
    /// `shadow`: open `FAST_WINDOWS` early, single `record.resolve()`, classify
    /// `same_binding`, run full legacy bookkeeping, and assert side-table
    /// equivalence (`hs_pend_fast_mismatch`).
    Shadow,
}

/// Parses `VICTORY_METAL_PENDING_FAST` (`shadow` selects [`PendingFast::Shadow`];
/// unset or any other value runs [`PendingFast::On`]).
pub(crate) fn parse_mode(value: Option<&str>) -> PendingFast {
    match value.map(str::trim) {
        Some("shadow") => PendingFast::Shadow,
        _ => PendingFast::On,
    }
}

/// Active mode for the current boundary.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn pending_fast_mode() -> PendingFast {
    static MODE: OnceLock<PendingFast> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_METAL_PENDING_FAST").ok().as_deref());
        if mode == PendingFast::Shadow {
            tracing::info!("Metal: hs_pending fast path in shadow mode (VICTORY_METAL_PENDING_FAST=shadow)");
        }
        mode
    })
}

/// Which O(1) `same_binding` ownership shape a slot matched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FastKind {
    /// Non-pool buffer, typed buffer, or sampler tracked in `gpu_slots` (and
    /// `guest_slots` when it has a guest range).
    GuestBuffer,
    /// Pool buffer tracked in `pool_ranges` + `pool_marked` under `Index::Full`
    /// (absent from `guest_slots` and `gpu_slots`).
    PoolBuffer,
    /// Live non-provisional, non-evicted texture tracked in `texture_keys` (and
    /// `aliases` when it has a `sampled_address`).
    Texture,
}

/// Per-slot snapshot of the descriptor entry, `ViewTables`, and every side
/// table mutated or queried for a title slot. Used by `PendingFast::Shadow`
/// to verify complete equivalence against full `write_slot` bookkeeping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotSnapshot {
    pub(crate) entry: [u64; 3],
    pub(crate) table_address: u64,
    pub(crate) table_stride: u32,
    pub(crate) table_min_lod_word: u32,
    pub(crate) guest_range: Option<(u64, u64)>,
    pub(crate) guest_key: Option<[u32; 2]>,
    pub(crate) pool_range: Option<(u64, u64)>,
    pub(crate) pool_key: Option<[u32; 2]>,
    pub(crate) pool_marked: bool,
    pub(crate) gpu_range: Option<(u64, u64)>,
    pub(crate) gpu_key: Option<[u32; 2]>,
    pub(crate) provisional: Option<[u32; 2]>,
    pub(crate) has_provisional_token: bool,
    pub(crate) evicted: Option<([u32; 2], bool)>,
    pub(crate) texture_retry: Option<[u32; 2]>,
    pub(crate) alias: Option<(u64, [u32; 2])>,
    pub(crate) texture_key: Option<[u32; 2]>,
    pub(crate) has_depth_view: bool,
    pub(crate) has_writeback_view: bool,
}

impl SlotSnapshot {
    /// Exact state `PendingFast::On` produces when applying `kind` with `key`
    /// and `expected_tables` (`(address, stride, min_lod_word)` when the heap
    /// has `ViewTables`).
    #[cfg(test)]
    pub(crate) fn predict_on(&self, kind: FastKind, key: [u32; 2], expected_tables: Option<(u64, u32, u32)>) -> Self {
        let mut expected = *self;
        if let Some((addr, stride, lod)) = expected_tables {
            expected.table_address = addr;
            expected.table_stride = stride;
            expected.table_min_lod_word = lod;
        }
        match kind {
            FastKind::GuestBuffer => {
                if expected.guest_range.is_some() {
                    expected.guest_key = Some(key);
                }
                expected.gpu_key = Some(key);
            }
            FastKind::PoolBuffer => {
                expected.pool_key = Some(key);
            }
            FastKind::Texture => {
                expected.texture_key = Some(key);
                if let Some((addr, _)) = expected.alias {
                    expected.alias = Some((addr, key));
                }
            }
        }
        expected
    }

    /// Expected state after full legacy `write_slot` bookkeeping for a slot
    /// classified as `kind`. Every untouched side table stays copied from
    /// `self`, so any violation of our zero-probe invariants (e.g. a buffer
    /// slot unexpectedly present in `provisional`, `provisional_tokens`,
    /// `evicted_slots`, `texture_retries`, `aliases`, or `texture_keys`) stays
    /// non-`None` in the prediction while legacy clears it — tripping a
    /// shadow mismatch.
    ///
    /// For [`FastKind::PoolBuffer`], `On` keeps the slot in `pool_ranges` +
    /// `pool_marked` (updating `pool_ranges`'s key in place) whereas legacy
    /// `write_slot` moves the exact same `(range, key)` out of `pool_ranges`
    /// into `guest_slots` + `gpu_slots`; the prediction mirrors that exact
    /// transfer while still checking every other side table, `entry`,
    /// `ViewTables`, and `pool_marked`.
    pub(crate) fn predict_legacy_equivalent(
        &self,
        kind: FastKind,
        key: [u32; 2],
        expected_tables: Option<(u64, u32, u32)>,
    ) -> Self {
        let mut expected = *self;
        if let Some((addr, stride, lod)) = expected_tables {
            expected.table_address = addr;
            expected.table_stride = stride;
            expected.table_min_lod_word = lod;
        }
        match kind {
            FastKind::GuestBuffer => {
                if expected.guest_range.is_some() {
                    expected.guest_key = Some(key);
                }
                expected.gpu_key = Some(key);
            }
            FastKind::PoolBuffer => {
                expected.pool_range = None;
                expected.pool_key = None;
                expected.guest_range = self.pool_range;
                expected.guest_key = Some(key);
                let gpu_va = self.entry[0];
                expected.gpu_range = Some((gpu_va, gpu_va.saturating_add(1)));
                expected.gpu_key = Some(key);
            }
            FastKind::Texture => {
                expected.texture_key = Some(key);
                if let Some((addr, _)) = expected.alias {
                    expected.alias = Some((addr, key));
                }
            }
        }
        expected
    }

    /// `self` with the depth and writeback views the slot's texture ID gained
    /// since the slot was last synced. Both modes adopt them on a same-entry
    /// rewrite, so the shadow prediction must too.
    pub(crate) fn adopting(mut self, depth: bool, writeback: bool) -> Self {
        self.has_depth_view |= depth;
        self.has_writeback_view |= writeback;
        self
    }

    /// Names of fields that differ between `self` and `other`, for diagnostics.
    pub(crate) fn diff_fields(&self, other: &Self) -> Vec<&'static str> {
        let mut fields = Vec::new();
        if self.entry != other.entry { fields.push("entry"); }
        if self.table_address != other.table_address { fields.push("table_address"); }
        if self.table_stride != other.table_stride { fields.push("table_stride"); }
        if self.table_min_lod_word != other.table_min_lod_word { fields.push("table_min_lod"); }
        if self.guest_range != other.guest_range { fields.push("guest_range"); }
        if self.guest_key != other.guest_key { fields.push("guest_key"); }
        if self.pool_range != other.pool_range { fields.push("pool_range"); }
        if self.pool_key != other.pool_key { fields.push("pool_key"); }
        if self.pool_marked != other.pool_marked { fields.push("pool_marked"); }
        if self.gpu_range != other.gpu_range { fields.push("gpu_range"); }
        if self.gpu_key != other.gpu_key { fields.push("gpu_key"); }
        if self.provisional != other.provisional { fields.push("provisional"); }
        if self.has_provisional_token != other.has_provisional_token { fields.push("provisional_token"); }
        if self.evicted != other.evicted { fields.push("evicted_slots"); }
        if self.texture_retry != other.texture_retry { fields.push("texture_retries"); }
        if self.alias != other.alias { fields.push("aliases"); }
        if self.texture_key != other.texture_key { fields.push("texture_keys"); }
        if self.has_depth_view != other.has_depth_view { fields.push("depth_views"); }
        if self.has_writeback_view != other.has_writeback_view { fields.push("writeback_views"); }
        fields
    }
}

/// Local batch accumulator for one `boundary_slots` `hs_pending` pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BatchCounts {
    pub(crate) safe: u64,
    pub(crate) fallback: u64,
    pub(crate) mismatch: u64,
    pub(crate) tables_skipped: u64,
}

/// Publishes one boundary's batched `hs_pending` fast-path counts to
/// `MetalFrameProfile`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn add_counts(batch: BatchCounts) {
    #[cfg(not(windows))]
    let _ = batch;
    #[cfg(windows)]
    {
        if batch.safe != 0 {
            super::metal_frame_profile::count(super::metal_frame_profile::Counter::HsPendFastSafe, batch.safe);
        }
        if batch.fallback != 0 {
            super::metal_frame_profile::count(super::metal_frame_profile::Counter::HsPendFastFallback, batch.fallback);
        }
        if batch.mismatch != 0 {
            super::metal_frame_profile::count(super::metal_frame_profile::Counter::HsPendFastMismatch, batch.mismatch);
        }
        if batch.tables_skipped != 0 {
            super::metal_frame_profile::count(super::metal_frame_profile::Counter::HsPendTablesSkipped, batch.tables_skipped);
        }
    }
}

/// Logs the first 8 shadow mismatches with exact field diffs.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_mismatch(
    slot: u32,
    kind: FastKind,
    key: [u32; 2],
    expected: &SlotSnapshot,
    actual: &SlotSnapshot,
) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
        let diff = expected.diff_fields(actual);
        tracing::warn!(
            slot,
            ?kind,
            ?key,
            ?diff,
            ?expected,
            ?actual,
            "pending fast shadow: side-table mismatch between fast path and full write_slot (VICTORY_METAL_PENDING_FAST)"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use crate::backend::metal_alias_slots::AliasSlots;
    use crate::backend::metal_lean_slots::SlotRanges;
    use crate::backend::metal_memory::{ViewTables, Words};
    use crate::backend::metal_provisional::ProvisionalSlots;
    use crate::backend::metal_pure_slots::{Index, PoolRanges, SlotBits};
    use crate::backend::metal_retire::GuestSlots;
    use crate::backend::metal_submit_plan::RetrySlots;
    use crate::backend::metal_tex_evict::SlotKeys;
    use crate::backend::metal_texture_heap::{RetryClock, TextureRetries};
    use crate::backend::metal_view_ids::ViewsById;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct TestEntry {
        gpu_va: u64,
        texture_view_id: u64,
        metadata: u64,
    }

    impl TestEntry {
        const NULL: Self = Self { gpu_va: 0, texture_view_id: 0, metadata: 0 };

        fn buffer(gpu_va: u64, size: u64) -> Self {
            Self { gpu_va, texture_view_id: 0, metadata: size }
        }

        fn texture(id: u64, min_lod: f32) -> Self {
            Self { gpu_va: 0, texture_view_id: id, metadata: u64::from(min_lod.to_bits()) }
        }

        fn sampler(id: u64, lod_bias: f32) -> Self {
            Self { gpu_va: id, texture_view_id: 0, metadata: u64::from(lod_bias.to_bits()) }
        }

        fn texture_id(self) -> Option<u64> {
            (self.gpu_va == 0 && self.texture_view_id != 0).then_some(self.texture_view_id)
        }

        fn view_min_lod(self) -> f32 {
            if self.gpu_va == 0 && self.texture_view_id != 0 {
                f32::from_bits(self.metadata as u32)
            } else {
                0.0
            }
        }

        fn words(self) -> [u64; 3] {
            [self.gpu_va, self.texture_view_id, self.metadata]
        }
    }

    #[derive(Clone, Copy)]
    struct WriteInput {
        key: Option<[u32; 2]>,
        entry: TestEntry,
        table_address: u64,
        table_stride: u32,
        guest_range: Option<(u64, u64)>,
        sampled_address: Option<u64>,
        missing: bool,
        provisional: Option<u64>,
        provisional_token: bool,
        denied: bool,
        retries_next: bool,
    }

    impl WriteInput {
        fn buffer(key: [u32; 2], va: u64, bytes: u64, gpu_va: u64, stride: u32) -> Self {
            Self {
                key: Some(key),
                entry: TestEntry::buffer(gpu_va, bytes),
                table_address: va,
                table_stride: stride,
                guest_range: Some((va, va + bytes)),
                sampled_address: None,
                missing: false,
                provisional: None,
                provisional_token: false,
                denied: false,
                retries_next: false,
            }
        }

        fn sampler(key: [u32; 2], id: u64) -> Self {
            Self {
                key: Some(key),
                entry: TestEntry::sampler(id, 0.0),
                table_address: 0,
                table_stride: 0,
                guest_range: None,
                sampled_address: None,
                missing: false,
                provisional: None,
                provisional_token: false,
                denied: false,
                retries_next: false,
            }
        }

        fn texture(key: [u32; 2], id: u64, min_lod: f32, sampled_address: Option<u64>) -> Self {
            Self {
                key: Some(key),
                entry: TestEntry::texture(id, min_lod),
                table_address: 0,
                table_stride: 0,
                guest_range: None,
                sampled_address,
                missing: false,
                provisional: None,
                provisional_token: false,
                denied: false,
                retries_next: false,
            }
        }
    }

    /// Minimal faithful replica of `MetalHeap`'s per-slot state and side tables
    /// to test `PendingFast::Shadow` and `PendingFast::On` end-to-end on host.
    struct MockHeap {
        entries: Vec<TestEntry>,
        tables: ViewTables,
        guest_slots: GuestSlots,
        gpu_slots: GuestSlots,
        pool_ranges: PoolRanges,
        pool_marked: SlotBits,
        provisional: ProvisionalSlots,
        provisional_tokens: HashMap<u32, u64>,
        evicted_slots: RetrySlots,
        texture_retries: TextureRetries,
        aliases: AliasSlots,
        texture_keys: SlotKeys,
        depth_views: HashMap<u32, u64>,
        writeback_views: HashMap<u32, u64>,
        /// The backend's views by texture ID that slots adopt.
        depth_by_id: ViewsById<u64>,
        writeback_by_id: ViewsById<u64>,
        pool_index: Index,
    }

    impl MockHeap {
        fn new(count: u32, lean: bool, pool_index: Index) -> Self {
            let words = Words::owned(ViewTables::bytes(count) / 4);
            Self {
                entries: vec![TestEntry::NULL; count as usize],
                tables: ViewTables::new(words, count),
                guest_slots: if lean { GuestSlots::new() } else { GuestSlots::default() },
                gpu_slots: if lean { GuestSlots::new() } else { GuestSlots::default() },
                pool_ranges: PoolRanges::default(),
                pool_marked: SlotBits::default(),
                provisional: ProvisionalSlots::default(),
                provisional_tokens: HashMap::new(),
                evicted_slots: RetrySlots::default(),
                texture_retries: TextureRetries::default(),
                aliases: AliasSlots::default(),
                texture_keys: SlotKeys::default(),
                depth_views: HashMap::new(),
                writeback_views: HashMap::new(),
                depth_by_id: ViewsById::new(),
                writeback_by_id: ViewsById::new(),
                pool_index,
            }
        }

        fn snapshot(&self, index: u32) -> SlotSnapshot {
            let entry = self.entries[index as usize];
            let (table_address, table_stride, table_min_lod_word) = self.tables.snapshot(index);
            SlotSnapshot {
                entry: entry.words(),
                table_address,
                table_stride,
                table_min_lod_word,
                guest_range: self.guest_slots.bounds(index),
                guest_key: self.guest_slots.key(index),
                pool_range: self.pool_ranges.get(index),
                pool_key: self.pool_ranges.key(index),
                pool_marked: self.pool_marked.contains(index),
                gpu_range: self.gpu_slots.bounds(index),
                gpu_key: self.gpu_slots.key(index),
                provisional: self.provisional.get(index),
                has_provisional_token: self.provisional_tokens.contains_key(&index),
                evicted: self.evicted_slots.get(index),
                texture_retry: self.texture_retries.get(index),
                alias: self.aliases.entry(index),
                texture_key: self.texture_keys.get(index),
                has_depth_view: self.depth_views.contains_key(&index),
                has_writeback_view: self.writeback_views.contains_key(&index),
            }
        }

        /// Mirrors `MetalBackend::gained_views`.
        fn gained(&self, index: u32, entry: TestEntry) -> (Option<u64>, Option<u64>) {
            let Some(id) = entry.texture_id() else { return (None, None) };
            (
                self.depth_by_id.gained(id, || self.depth_views.contains_key(&index)),
                self.writeback_by_id.gained(id, || self.writeback_views.contains_key(&index)),
            )
        }

        /// Mirrors `MetalBackend::adopt_gained_views`.
        fn adopt(&mut self, index: u32, entry: TestEntry) {
            let (depth, writeback) = self.gained(index, entry);
            if let Some(view) = depth {
                self.depth_views.insert(index, view);
            }
            if let Some(view) = writeback {
                self.writeback_views.insert(index, view);
            }
        }

        /// Mirrors `pure_write` under `Index::Full` for a pool buffer slot.
        fn pure_write_pool(&mut self, index: u32, key: [u32; 2], va: u64, bytes: u64, gpu_va: u64, stride: u32) {
            if self.provisional.clear(index) {
                self.provisional_tokens.remove(&index);
            }
            let pure_before = self.pool_index.guest_pool() && self.pool_ranges.get(index).is_some();
            if self.pool_index.guest_pool() {
                if !pure_before && self.guest_slots.key(index).is_some() {
                    self.guest_slots.update(index, None);
                }
                self.pool_ranges.set(index, Some(((va, va + bytes), key)));
            } else {
                self.guest_slots.update(index, Some(((va, va + bytes), key)));
                self.pool_ranges.set(index, None);
            }
            if self.pool_index.gpu_pool() {
                if !pure_before && self.gpu_slots.key(index).is_some() {
                    self.gpu_slots.update(index, None);
                }
                self.pool_marked.set(index);
            } else {
                self.gpu_slots.update(index, Some(((gpu_va, gpu_va + 1), key)));
            }
            self.evicted_slots.remove(&index);
            self.texture_retries.clear(index);
            self.tables.set(index, va, stride);
            self.tables.set_min_lod(index, 0.0);
            self.aliases.record(index, Some(key), None);
            let old = self.entries[index as usize];
            let entry = TestEntry::buffer(gpu_va, bytes);
            self.texture_keys.rewrite(index, Some(key), old.texture_id().is_some(), false);
            if old != entry {
                self.entries[index as usize] = entry;
                self.depth_views.remove(&index);
                self.writeback_views.remove(&index);
            }
        }

        fn classify(&self, index: u32, input: &WriteInput) -> Option<FastKind> {
            let old = self.entries[index as usize];
            if old != input.entry
                || old == TestEntry::NULL
                || input.missing
                || input.provisional.is_some()
                || input.denied
                || input.retries_next
            {
                return None;
            }
            let _key = input.key?;
            if input.entry.gpu_va != 0 && input.sampled_address.is_none() && !self.provisional.contains(index) {
                let gpu_range = (input.entry.gpu_va, input.entry.gpu_va.saturating_add(1));
                let pool_range = self.pool_ranges.get(index);
                if pool_range.is_none() {
                    if self.guest_slots.bounds(index) == input.guest_range
                        && self.gpu_slots.bounds(index) == Some(gpu_range)
                    {
                        return Some(FastKind::GuestBuffer);
                    }
                } else if self.pool_index == Index::Full
                    && pool_range == input.guest_range
                    && self.pool_marked.contains(index)
                    && self.guest_slots.key(index).is_none()
                    && self.gpu_slots.key(index).is_none()
                {
                    return Some(FastKind::PoolBuffer);
                }
                None
            } else if input.entry.gpu_va == 0
                && input.entry.texture_view_id != 0
                && input.guest_range.is_none()
                && !self.provisional.contains(index)
                && !self.evicted_slots.contains(index)
                && self.aliases.sampled_address(index) == input.sampled_address
                && self.texture_keys.get(index).is_some()
            {
                Some(FastKind::Texture)
            } else {
                None
            }
        }

        fn write_legacy(&mut self, index: u32, input: &WriteInput) {
            self.tables.set(index, input.table_address, input.table_stride);
            self.provisional.update(index, input.key.zip(input.provisional));
            if input.provisional_token && input.key.is_some() && input.provisional.is_some() {
                self.provisional_tokens.insert(index, 1);
            } else if !self.provisional_tokens.is_empty() {
                self.provisional_tokens.remove(&index);
            }
            self.guest_slots.update(index, input.guest_range.zip(input.key));
            self.pool_ranges.set(index, None);
            self.gpu_slots.update(
                index,
                input.key
                    .filter(|_| input.entry.gpu_va != 0)
                    .map(|k| ((input.entry.gpu_va, input.entry.gpu_va.saturating_add(1)), k)),
            );
            if let Some(k) = input.key.filter(|_| input.retries_next) {
                self.evicted_slots.retry(index, k, false);
            } else if !self.evicted_slots.is_empty() {
                self.evicted_slots.remove(&index);
            }
            if let Some(k) = input.key.filter(|_| input.denied) {
                self.texture_retries.queue(index, k, RetryClock { frame: 1, generation: 1, breaker: false });
            } else {
                self.texture_retries.clear(index);
            }
            self.tables.set_min_lod(index, input.entry.view_min_lod());
            self.aliases.record(index, input.key, input.sampled_address);
            let old = self.entries[index as usize];
            self.texture_keys.rewrite(index, input.key, old.texture_id().is_some(), input.entry.texture_id().is_some());
            if old == input.entry {
                self.adopt(index, input.entry);
                return;
            }
            self.entries[index as usize] = input.entry;
        }

        fn write_pending(&mut self, index: u32, input: &WriteInput, mode: PendingFast, stats: &mut BatchCounts) {
            match mode {
                PendingFast::Shadow => {
                    let kind = self.classify(index, input);
                    let expected_tables = self.tables.expected(
                        index,
                        input.table_address,
                        input.table_stride,
                        input.entry.view_min_lod(),
                    );
                    if let Some(kind) = kind {
                        stats.safe += 1;
                        let before = self.snapshot(index);
                        if (before.table_address, before.table_stride, before.table_min_lod_word) == expected_tables {
                            stats.tables_skipped += 1;
                        }
                        let (depth, writeback) = self.gained(index, input.entry);
                        let expected = before
                            .predict_legacy_equivalent(kind, input.key.unwrap(), Some(expected_tables))
                            .adopting(depth.is_some(), writeback.is_some());
                        self.write_legacy(index, input);
                        let actual = self.snapshot(index);
                        if actual != expected {
                            stats.mismatch += 1;
                        }
                    } else {
                        stats.fallback += 1;
                        if self.tables.snapshot(index) == expected_tables {
                            stats.tables_skipped += 1;
                        }
                        self.write_legacy(index, input);
                    }
                }
                PendingFast::On => {
                    if let Some(kind) = self.classify(index, input) {
                        let key = input.key.unwrap();
                        let w1 = self.tables.set_if_changed(index, input.table_address, input.table_stride);
                        let w2 = self.tables.set_min_lod_if_changed(index, input.entry.view_min_lod());
                        if !w1 && !w2 {
                            stats.tables_skipped += 1;
                        }
                        match kind {
                            FastKind::GuestBuffer => {
                                if let Some(r) = input.guest_range {
                                    assert!(self.guest_slots.replace_key(index, r, key));
                                }
                                assert!(self.gpu_slots.replace_key(
                                    index,
                                    (input.entry.gpu_va, input.entry.gpu_va.saturating_add(1)),
                                    key,
                                ));
                            }
                            FastKind::PoolBuffer => {
                                assert!(self.pool_ranges.replace_key(index, input.guest_range.unwrap(), key));
                            }
                            FastKind::Texture => {
                                assert!(self.texture_keys.replace_key(index, key));
                                if let Some(addr) = input.sampled_address {
                                    assert!(self.aliases.replace_key(index, addr, key));
                                }
                            }
                        }
                        self.adopt(index, input.entry);
                        stats.safe += 1;
                    } else {
                        stats.fallback += 1;
                        let w1 = self.tables.set_if_changed(index, input.table_address, input.table_stride);
                        self.write_legacy(index, input);
                        let w2 = self.tables.set_min_lod_if_changed(index, input.entry.view_min_lod());
                        if !w1 && !w2 {
                            stats.tables_skipped += 1;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parse_mode_handles_all_values() {
        assert_eq!(parse_mode(None), PendingFast::On);
        assert_eq!(parse_mode(Some("")), PendingFast::On);
        assert_eq!(parse_mode(Some("0")), PendingFast::On);
        assert_eq!(parse_mode(Some("off")), PendingFast::On);
        assert_eq!(parse_mode(Some("unknown")), PendingFast::On);
        assert_eq!(parse_mode(Some("1")), PendingFast::On);
        assert_eq!(parse_mode(Some("on")), PendingFast::On);
        assert_eq!(parse_mode(Some(" 1 ")), PendingFast::On);
        assert_eq!(parse_mode(Some("shadow")), PendingFast::Shadow);
        assert_eq!(parse_mode(Some(" shadow ")), PendingFast::Shadow);
    }

    #[test]
    fn replace_key_primitives_preserve_all_queries() {
        // SlotRanges + GuestSlots (both lean and non-lean).
        for lean in [false, true] {
            let mut slots = if lean { GuestSlots::new() } else { GuestSlots::default() };
            let r = (0x2_0000_0000, 0x2_0000_0100);
            assert!(!slots.replace_key(7, r, [7, 2]));
            slots.update(7, Some((r, [7, 1])));
            assert_eq!(slots.bounds(7), Some(r));
            assert_eq!(slots.range(7), Some((r.0, 0x100)));
            assert!(!slots.replace_key(7, (r.0, r.1 + 64), [7, 2]));
            assert_eq!(slots.key(7), Some([7, 1]));
            assert!(slots.replace_key(7, r, [7, 2]));
            assert_eq!(slots.key(7), Some([7, 2]));
            assert_eq!(slots.affected(&[(r.0, 64)]), vec![(7, [7, 2])]);
            // Empty range (lo == hi) updates key cleanly too.
            let empty = (0x3_0000_0000, 0x3_0000_0000);
            slots.update(8, Some((empty, [8, 1])));
            assert!(slots.replace_key(8, empty, [8, 2]));
            assert_eq!(slots.key(8), Some([8, 2]));
            assert_eq!(slots.bounds(8), Some(empty));
        }

        // SlotRanges directly.
        let mut ranges = SlotRanges::default();
        let r = (0x4_0000_0000, 0x4_0001_0000);
        ranges.update(3, Some((r, [3, 1])));
        assert!(ranges.replace_key_if_same_range(3, r, [3, 9]));
        assert_eq!(ranges.key(3), Some([3, 9]));
        let mut hit = Vec::new();
        ranges.overlapping(r.0 + 16, r.0 + 32, |s| hit.push(s));
        assert_eq!(hit, vec![3]);

        // PoolRanges.
        let mut pool = PoolRanges::default();
        assert!(!pool.replace_key(5, (0x1000, 0x2000), [5, 2]));
        pool.set(5, Some(((0x1000, 0x2000), [5, 1])));
        assert!(!pool.replace_key(5, (0x1000, 0x3000), [5, 2]));
        assert!(!pool.replace_key(5, (0x1000, 0x1000), [5, 2]));
        assert!(pool.replace_key(5, (0x1000, 0x2000), [5, 2]));
        assert_eq!(pool.key(5), Some([5, 2]));
        assert_eq!(pool.affected(&[(0x1800, 64)]), vec![5]);

        // SlotKeys.
        let mut keys = SlotKeys::default();
        assert!(!keys.replace_key(9, [9, 2]));
        keys.record(9, Some([9, 1]), true);
        assert!(keys.replace_key(9, [9, 2]));
        assert_eq!(keys.get(9), Some([9, 2]));

        // AliasSlots.
        let mut aliases = AliasSlots::default();
        assert_eq!(aliases.sampled_address(11), None);
        assert!(!aliases.replace_key(11, 0x8000, [11, 2]));
        aliases.record(11, Some([11, 1]), Some(0x8000));
        assert_eq!(aliases.sampled_address(11), Some(0x8000));
        assert!(!aliases.replace_key(11, 0x9000, [11, 2]));
        assert!(aliases.replace_key(11, 0x8000, [11, 2]));
        assert_eq!(aliases.affected(&HashSet::from([0x8000])), vec![(11, [11, 2])]);
    }

    #[test]
    fn view_tables_set_if_changed_skips_unchanged_and_updates_changed() {
        let count = 16;
        let words = Words::owned(ViewTables::bytes(count) / 4);
        let mut tables = ViewTables::new(words, count);

        assert!(!tables.set_if_changed(3, 0, 0));
        assert!(!tables.set_min_lod_if_changed(3, 0.0));

        assert!(tables.set_if_changed(3, 0x2_0000_0100, 16));
        assert!(!tables.set_if_changed(3, 0x2_0000_0100, 16));
        assert!(tables.set_if_changed(3, 0x2_0000_0100, 32));
        assert!(!tables.set_if_changed(3, 0x2_0000_0100, 32));

        assert!(tables.set_min_lod_if_changed(3, 2.5));
        assert!(!tables.set_min_lod_if_changed(3, 2.5));
        assert_eq!(tables.snapshot(3), tables.expected(3, 0x2_0000_0100, 32, 2.5));

        // Out-of-bounds slot is a safe no-op.
        assert!(!tables.set_if_changed(count, 0x1000, 4));
        assert!(!tables.set_min_lod_if_changed(count, 1.0));
        assert_eq!(tables.snapshot(count), (0, 0, 0));
        assert_eq!(tables.expected(count, 0x1000, 4, 1.0), (0, 0, 0));
    }

    #[test]
    fn shadow_catches_every_injected_discrepancy() {
        let base = SlotSnapshot {
            entry: [0x9000_0000, 0, 256],
            table_address: 0x2_0000_0000,
            table_stride: 16,
            table_min_lod_word: 0,
            guest_range: Some((0x2_0000_0000, 0x2_0000_0100)),
            guest_key: Some([1, 2]),
            pool_range: None,
            pool_key: None,
            pool_marked: false,
            gpu_range: Some((0x9000_0000, 0x9000_0001)),
            gpu_key: Some([1, 2]),
            provisional: None,
            has_provisional_token: false,
            evicted: None,
            texture_retry: None,
            alias: None,
            texture_key: None,
            has_depth_view: false,
            has_writeback_view: false,
        };
        let mutations: Vec<(&str, Box<dyn Fn(&mut SlotSnapshot)>)> = vec![
            ("entry", Box::new(|s| s.entry[0] ^= 1)),
            ("table_address", Box::new(|s| s.table_address ^= 1)),
            ("table_stride", Box::new(|s| s.table_stride ^= 1)),
            ("table_min_lod", Box::new(|s| s.table_min_lod_word ^= 1)),
            ("guest_range", Box::new(|s| s.guest_range = None)),
            ("guest_key", Box::new(|s| s.guest_key = Some([9, 9]))),
            ("pool_range", Box::new(|s| s.pool_range = Some((1, 2)))),
            ("pool_key", Box::new(|s| s.pool_key = Some([9, 9]))),
            ("pool_marked", Box::new(|s| s.pool_marked = true)),
            ("gpu_range", Box::new(|s| s.gpu_range = None)),
            ("gpu_key", Box::new(|s| s.gpu_key = Some([9, 9]))),
            ("provisional", Box::new(|s| s.provisional = Some([1, 1]))),
            ("provisional_token", Box::new(|s| s.has_provisional_token = true)),
            ("evicted_slots", Box::new(|s| s.evicted = Some(([1, 1], false)))),
            ("texture_retries", Box::new(|s| s.texture_retry = Some([1, 1]))),
            ("aliases", Box::new(|s| s.alias = Some((0x1000, [1, 1])))),
            ("texture_keys", Box::new(|s| s.texture_key = Some([1, 1]))),
            ("depth_views", Box::new(|s| s.has_depth_view = true)),
            ("writeback_views", Box::new(|s| s.has_writeback_view = true)),
        ];
        for (name, mutate) in mutations {
            let mut broken = base;
            mutate(&mut broken);
            assert_ne!(base, broken, "{name}");
            assert_eq!(base.diff_fields(&broken), vec![name]);
        }
    }

    #[test]
    fn shadow_has_zero_mismatches_and_on_preserves_all_invalidations() {
        for lean in [false, true] {
            let mut shadow_heap = MockHeap::new(32, lean, Index::Full);
            let mut on_heap = MockHeap::new(32, lean, Index::Full);
            let mut shadow_stats = BatchCounts::default();
            let mut on_stats = BatchCounts::default();

            // 1. Seed initial bindings across all slot types.
            let buf_init = WriteInput::buffer([1, 1], 0x2_0000_0000, 256, 0x8000_0000, 16);
            let sampler_init = WriteInput::sampler([2, 1], 0x7777);
            let tex_plain_init = WriteInput::texture([3, 1], 0x101, 1.5, None);
            let tex_alias_init = WriteInput::texture([4, 1], 0x202, 0.0, Some(0x5_0000_0000));
            let mut tex_prov_init = WriteInput::texture([5, 1], 0x303, 2.0, Some(0x6_0000_0000));
            tex_prov_init.provisional = Some(10);
            tex_prov_init.provisional_token = true;

            for (slot, input) in [
                (1, buf_init),
                (2, sampler_init),
                (3, tex_plain_init),
                (4, tex_alias_init),
                (5, tex_prov_init),
            ] {
                shadow_heap.write_pending(slot, &input, PendingFast::Shadow, &mut shadow_stats);
                on_heap.write_pending(slot, &input, PendingFast::On, &mut on_stats);
            }
            // Slot 6 written by pure_pass into pool_ranges + pool_marked.
            shadow_heap.pure_write_pool(6, [6, 1], 0x3_0000_0000, 512, 0x9000_0000, 0);
            on_heap.pure_write_pool(6, [6, 1], 0x3_0000_0000, 512, 0x9000_0000, 0);
            // Slot 7 is a texture probed by idle eviction (`evicted_slots` set, entry kept).
            let tex_probed = WriteInput::texture([7, 1], 0x404, 0.0, None);
            shadow_heap.write_pending(7, &tex_probed, PendingFast::Shadow, &mut shadow_stats);
            on_heap.write_pending(7, &tex_probed, PendingFast::On, &mut on_stats);
            shadow_heap.evicted_slots.insert(7, [7, 1]);
            on_heap.evicted_slots.insert(7, [7, 1]);

            assert_eq!(shadow_stats.mismatch, 0);

            // 2. Rewrite each slot with the SAME binding and a NEW record key!
            let buf_same = WriteInput::buffer([1, 2], 0x2_0000_0000, 256, 0x8000_0000, 16);
            // Same entry, different ViewTables stride -> still safe, updates ViewTables!
            let buf_new_stride = WriteInput::buffer([1, 3], 0x2_0000_0000, 256, 0x8000_0000, 32);
            let sampler_same = WriteInput::sampler([2, 2], 0x7777);
            let tex_plain_same = WriteInput::texture([3, 2], 0x101, 1.5, None);
            let tex_alias_same = WriteInput::texture([4, 2], 0x202, 0.0, Some(0x5_0000_0000));
            // Provisional texture resolved to non-provisional with same entry -> MUST fall back!
            let tex_prov_resolved = WriteInput::texture([5, 2], 0x303, 2.0, Some(0x6_0000_0000));
            let pool_same = WriteInput::buffer([6, 2], 0x3_0000_0000, 512, 0x9000_0000, 0);
            let pool_same_again = WriteInput::buffer([6, 3], 0x3_0000_0000, 512, 0x9000_0000, 0);
            // Probed texture rewritten -> MUST fall back and clear evicted_slots!
            let tex_probed_rewrite = WriteInput::texture([7, 2], 0x404, 0.0, None);

            let prev_safe = on_stats.safe;
            for (slot, input) in [
                (1, buf_same),
                (1, buf_new_stride),
                (2, sampler_same),
                (3, tex_plain_same),
                (4, tex_alias_same),
                (5, tex_prov_resolved),
                (6, pool_same),
                (6, pool_same_again),
                (7, tex_probed_rewrite),
            ] {
                shadow_heap.write_pending(slot, &input, PendingFast::Shadow, &mut shadow_stats);
                on_heap.write_pending(slot, &input, PendingFast::On, &mut on_stats);
            }

            assert_eq!(shadow_stats.mismatch, 0, "lean={lean}");
            assert_eq!(on_stats.safe - prev_safe, 7, "7 same_binding fast-path hits (incl. 2nd pool rewrite)");
            assert!(on_stats.tables_skipped >= 5);

            // 3. Verify ALL invalidation queries on `on_heap` see the NEW keys!
            // Guest remap on slot 1 (GuestBuffer): returns [1, 3] and updated stride 32.
            assert_eq!(on_heap.guest_slots.affected(&[(0x2_0000_0000, 64)]), vec![(1, [1, 3])]);
            assert_eq!(on_heap.gpu_slots.affected(&[(0x8000_0000, 16)]), vec![(1, [1, 3])]);
            assert_eq!(on_heap.tables.get(1), (0x2_0000_0000, 32));

            // Sampler slot 2: gpu_slots returns [2, 2].
            assert_eq!(on_heap.gpu_slots.affected(&[(0x7777, 1)]), vec![(2, [2, 2])]);

            // Plain texture slot 3: idle eviction uses texture_keys -> [3, 2].
            assert_eq!(on_heap.texture_keys.get(3), Some([3, 2]));

            // Aliased texture slot 4: alias rebind AND idle eviction both see [4, 2].
            assert_eq!(on_heap.aliases.affected(&HashSet::from([0x5_0000_0000])), vec![(4, [4, 2])]);
            assert_eq!(on_heap.texture_keys.get(4), Some([4, 2]));

            // Provisional slot 5 fell back and cleared provisional + provisional_tokens.
            assert!(!on_heap.provisional.contains(5));
            assert!(!on_heap.provisional_tokens.contains_key(&5));
            assert_eq!(on_heap.texture_keys.get(5), Some([5, 2]));

            // Pool slot 6 stayed in pool_ranges + pool_marked with NEW key [6, 3]!
            assert_eq!(on_heap.pool_ranges.affected(&[(0x3_0000_0000, 64)]), vec![6]);
            assert_eq!(on_heap.pool_ranges.key(6), Some([6, 3]));
            assert!(on_heap.pool_marked.contains(6));
            assert_eq!(on_heap.guest_slots.key(6), None);
            assert_eq!(on_heap.gpu_slots.key(6), None);

            // Probed texture slot 7 fell back and cleared evicted_slots.
            assert!(!on_heap.evicted_slots.contains(7));
            assert_eq!(on_heap.texture_keys.get(7), Some([7, 2]));

            // Snapshot exact equality between shadow_heap and on_heap on all non-pool slots!
            for slot in [1, 2, 3, 4, 5, 7] {
                assert_eq!(shadow_heap.snapshot(slot), on_heap.snapshot(slot), "slot {slot} lean={lean}");
            }
        }
    }

    #[test]
    fn shadow_detects_corrupted_zero_probe_invariant_on_buffer_slot() {
        let mut heap = MockHeap::new(16, true, Index::Full);
        let mut stats = BatchCounts::default();
        let buf = WriteInput::buffer([1, 1], 0x2_0000_0000, 256, 0x8000_0000, 16);
        heap.write_pending(1, &buf, PendingFast::Shadow, &mut stats);
        assert_eq!(stats.mismatch, 0);

        // A stale `provisional` bit on a buffer slot falls back cleanly and clears provisional state.
        heap.provisional.update(1, Some(([1, 1], 7)));
        heap.provisional_tokens.insert(1, 77);
        let prev_fallback = stats.fallback;
        let buf_prov = WriteInput::buffer([1, 2], 0x2_0000_0000, 256, 0x8000_0000, 16);
        heap.write_pending(1, &buf_prov, PendingFast::On, &mut stats);
        assert_eq!(stats.fallback, prev_fallback + 1);
        assert!(!heap.provisional.contains(1));
        assert!(!heap.provisional_tokens.contains_key(&1));

        // Inject an orphan provisional token (without provisional bit) violating our zero-probe buffer invariant.
        heap.provisional_tokens.insert(1, 99);
        let buf2 = WriteInput::buffer([1, 3], 0x2_0000_0000, 256, 0x8000_0000, 16);
        heap.write_pending(1, &buf2, PendingFast::Shadow, &mut stats);
        assert_eq!(stats.mismatch, 1, "shadow must catch any violated zero-probe invariant");

        // Inject an unexpected stale alias entry on a buffer slot.
        heap.aliases.record(1, Some([1, 3]), Some(0x9999));
        let buf3 = WriteInput::buffer([1, 4], 0x2_0000_0000, 256, 0x8000_0000, 16);
        heap.write_pending(1, &buf3, PendingFast::Shadow, &mut stats);
        assert_eq!(stats.mismatch, 2, "shadow must catch unexpected alias entry on buffer slot");
    }

    #[test]
    fn predict_on_matches_actual_on_state_for_every_fast_kind() {
        let mut heap = MockHeap::new(16, true, Index::Full);
        let mut stats = BatchCounts::default();

        // GuestBuffer
        let b1 = WriteInput::buffer([1, 1], 0x2_0000_0000, 256, 0x8000_0000, 16);
        heap.write_pending(1, &b1, PendingFast::On, &mut stats);
        let before = heap.snapshot(1);
        let b2 = WriteInput::buffer([1, 2], 0x2_0000_0000, 256, 0x8000_0000, 16);
        let expected = before.predict_on(FastKind::GuestBuffer, [1, 2], Some(heap.tables.expected(1, 0x2_0000_0000, 16, 0.0)));
        heap.write_pending(1, &b2, PendingFast::On, &mut stats);
        assert_eq!(heap.snapshot(1), expected);

        // PoolBuffer
        heap.pure_write_pool(2, [2, 1], 0x3_0000_0000, 512, 0x9000_0000, 0);
        let before = heap.snapshot(2);
        let p2 = WriteInput::buffer([2, 2], 0x3_0000_0000, 512, 0x9000_0000, 0);
        let expected = before.predict_on(FastKind::PoolBuffer, [2, 2], Some(heap.tables.expected(2, 0x3_0000_0000, 0, 0.0)));
        heap.write_pending(2, &p2, PendingFast::On, &mut stats);
        assert_eq!(heap.snapshot(2), expected);

        // Texture
        let t1 = WriteInput::texture([3, 1], 0x555, 1.0, Some(0x4_0000_0000));
        heap.write_pending(3, &t1, PendingFast::On, &mut stats);
        let before = heap.snapshot(3);
        let t2 = WriteInput::texture([3, 2], 0x555, 1.0, Some(0x4_0000_0000));
        let expected = before.predict_on(FastKind::Texture, [3, 2], Some(heap.tables.expected(3, 0, 0, 1.0)));
        heap.write_pending(3, &t2, PendingFast::On, &mut stats);
        assert_eq!(heap.snapshot(3), expected);
    }

    /// A texture slot rewritten with the ID it holds after that ID gained a
    /// depth and a writeback view (an SRV's view became the first writeback
    /// UAV, or a released texture's ID was reused): the fast path takes the
    /// slot and adopts both views, and the shadow prediction expects them,
    /// so `Shadow` reports no mismatch and both modes end in one state.
    #[test]
    fn a_fast_same_entry_texture_rewrite_adopts_the_views_its_id_gained() {
        const ID: u64 = 0x555;
        for mode in [PendingFast::On, PendingFast::Shadow] {
            let mut heap = MockHeap::new(8, true, Index::Full);
            let mut stats = BatchCounts::default();
            let srv = WriteInput::texture([3, 1], ID, 0.0, Some(0x4_0000_0000));
            heap.write_pending(3, &srv, mode, &mut stats);
            assert!(!heap.depth_views.contains_key(&3) && !heap.writeback_views.contains_key(&3));

            heap.depth_by_id.insert_with(ID, || 70);
            heap.writeback_by_id.insert_with(ID, || 71);
            let uav = WriteInput::texture([3, 2], ID, 0.0, Some(0x4_0000_0000));
            assert_eq!(heap.classify(3, &uav), Some(FastKind::Texture));
            heap.write_pending(3, &uav, mode, &mut stats);

            assert_eq!(heap.depth_views.get(&3), Some(&70), "{mode:?}");
            assert_eq!(heap.writeback_views.get(&3), Some(&71), "{mode:?}");
            assert_eq!(heap.texture_keys.get(3), Some([3, 2]), "{mode:?}");
            assert_eq!(stats.mismatch, 0, "{mode:?}");
            assert_eq!(stats.safe, 1, "{mode:?}");

            // A slot already holding its views is left as it is.
            let again = WriteInput::texture([3, 3], ID, 0.0, Some(0x4_0000_0000));
            heap.write_pending(3, &again, mode, &mut stats);
            assert_eq!(stats.mismatch, 0, "{mode:?}");
            assert_eq!(heap.depth_views.get(&3), Some(&70), "{mode:?}");
            assert_eq!(heap.writeback_views.get(&3), Some(&71), "{mode:?}");
        }
    }

    /// The shadow prediction without the gained views is exactly what the
    /// P1 mismatch was: legacy adopts them, a bare prediction does not.
    #[test]
    fn adopting_marks_only_the_gained_views() {
        let heap = MockHeap::new(2, true, Index::Full);
        let before = heap.snapshot(1);
        assert_eq!(before.adopting(false, false), before);
        let both = before.adopting(true, true);
        assert!(both.has_depth_view && both.has_writeback_view);
        assert_eq!(before.diff_fields(&both), ["depth_views", "writeback_views"]);
        assert_eq!(before.adopting(false, true).diff_fields(&before), ["writeback_views"]);
    }

    #[test]
    fn pending_stamps_parse_modes() {
        assert_eq!(parse_pending_stamps(None), PendingStamps::Off);
        assert_eq!(parse_pending_stamps(Some("0")), PendingStamps::Off);
        assert_eq!(parse_pending_stamps(Some("off")), PendingStamps::Off);
        assert_eq!(parse_pending_stamps(Some("shadow")), PendingStamps::Shadow);
        assert_eq!(parse_pending_stamps(Some(" narrow ")), PendingStamps::Narrow);
        assert_eq!(parse_pending_stamps(Some("1")), PendingStamps::On);
        assert_eq!(parse_pending_stamps(Some("on")), PendingStamps::On);
    }

    #[test]
    fn narrow_publishes_texture_and_holds_until_bucket_epoch_moves() {
        use crate::backend::metal_retire::{texture_bucket, texture_changed, texture_epoch};
        use crate::descriptor::SlotStamp;

        let resource = 0x7762_4000usize;
        let unrelated = resource + 0x100;
        let bucket = texture_bucket(resource);
        assert_ne!(bucket, texture_bucket(unrelated));
        let key = [0x11u32, (1 << 30) | 0x22];
        let scope = SlotScope::Texture(bucket, texture_epoch(bucket));

        assert_eq!(
            decide_pending_stamp(PendingStamps::Narrow, true, false, false, scope, || false),
            PendingStampDecision::Publish
        );
        assert!(pending_stamp_publish_allowed(PendingStamps::Narrow, scope));

        let stamp = SlotStamp::default();
        stamp.publish_scoped(key, 1, None, scope);
        // Same-key title write keeps the published Texture stamp.
        stamp.note_title_write(Some(key));
        assert!(stamp.holds_scoped(key, || 99));
        // Unrelated texture bucket move keeps the stamp.
        texture_changed(unrelated);
        assert!(stamp.holds_scoped(key, || 99));
        // Moving the texture's own bucket epoch invalidates the hold.
        texture_changed(resource);
        assert!(!stamp.holds_scoped(key, || 99));
    }

    #[test]
    fn narrow_never_publishes_range_global_pool_or_provisional_evicted() {
        use crate::descriptor::SlotMemory;

        let mem = SlotMemory { title: 1, wrappers: 1 };
        let range = SlotScope::Range(0x1000, 0x100, mem);
        let pool = SlotScope::Pool(0x2000, 0x100, mem);
        let tex = SlotScope::Texture(3, 7);

        // Range, Global, and Pool are never published under Narrow (regardless of pure_owned).
        for scope in [range, SlotScope::Global, pool] {
            for pure in [false, true] {
                assert_eq!(
                    decide_pending_stamp(PendingStamps::Narrow, true, false, false, scope, || pure),
                    PendingStampDecision::RefusedRange,
                    "scope={scope:?} pure={pure}"
                );
            }
            assert!(!pending_stamp_publish_allowed(PendingStamps::Narrow, scope));
        }

        // Static and Texture publish when cacheable, not provisional/evicted, not pure-owned.
        for scope in [tex, SlotScope::Static] {
            assert_eq!(
                decide_pending_stamp(PendingStamps::Narrow, true, false, false, scope, || false),
                PendingStampDecision::Publish
            );
            assert!(pending_stamp_publish_allowed(PendingStamps::Narrow, scope));
            assert_eq!(
                decide_pending_stamp(PendingStamps::Narrow, true, true, false, scope, || false),
                PendingStampDecision::RefusedUnfit,
                "provisional slot must not publish in narrow"
            );
            assert_eq!(
                decide_pending_stamp(PendingStamps::Narrow, true, false, true, scope, || false),
                PendingStampDecision::RefusedUnfit,
                "evicted slot must not publish in narrow"
            );
            assert_eq!(
                decide_pending_stamp(PendingStamps::Narrow, false, false, false, scope, || false),
                PendingStampDecision::RefusedUnfit
            );
            assert_eq!(
                decide_pending_stamp(PendingStamps::Narrow, true, false, false, scope, || true),
                PendingStampDecision::RefusedPure
            );
        }

        // `On` and `Shadow` keep their pre-existing decision behavior.
        assert_eq!(
            decide_pending_stamp(PendingStamps::On, true, false, false, range, || false),
            PendingStampDecision::Publish
        );
        assert_eq!(
            decide_pending_stamp(PendingStamps::Shadow, true, false, false, SlotScope::Global, || false),
            PendingStampDecision::RefusedGlobal
        );
    }

    /// Regression test for the pending-stamps-2 failure class: a buffer view
    /// whose resource's `buffer_bytes` changed while the title VA range's
    /// mapping/wrapper epochs stayed unchanged. Under `PendingStamps::Narrow`,
    /// the Range stamp is refused and never published, so the slot is never
    /// held across the buffer_bytes change.
    #[test]
    fn narrow_prevents_pending_stamps_2_range_hold_across_buffer_bytes_change() {
        use crate::descriptor::{SlotMemory, SlotStamp};

        let va = 0x7_6000_0000u64;
        let len = 64u64 << 10;
        let key = [0x33u32, (1 << 30) | 0x44];
        let mem = SlotMemory::for_range(va, len);
        let range_scope = SlotScope::Range(va, len, mem);

        // A Range stamp *would* still hold when only buffer_bytes changes (same VA/len epochs).
        let unsafe_stamp = SlotStamp::default();
        unsafe_stamp.publish_scoped(key, 1, Some(mem), range_scope);
        assert!(
            unsafe_stamp.holds_scoped(key, || 1),
            "precondition: Range stamp cannot observe buffer_bytes change on the same VA range"
        );

        // Under Narrow, the pending write refuses Range and leaves the slot unstamped.
        let narrow_stamp = SlotStamp::default();
        let decision = decide_pending_stamp(PendingStamps::Narrow, true, false, false, range_scope, || false);
        assert_eq!(decision, PendingStampDecision::RefusedRange);
        if decision == PendingStampDecision::Publish && pending_stamp_publish_allowed(PendingStamps::Narrow, range_scope) {
            narrow_stamp.publish_scoped(key, 1, Some(mem), range_scope);
        }
        assert!(
            !narrow_stamp.holds_scoped(key, || 1),
            "Narrow must never hold a Range slot across a buffer_bytes change"
        );
    }

    #[test]
    fn pending_stamps_defaults_narrow_for_series_s_non_native_only() {
        use crate::console::Console::{SeriesS, SeriesX};
        use crate::rt::Mode::{Log, Native, Off};

        assert_eq!(pending_stamps_for(None, SeriesS, Off), PendingStamps::Narrow);
        assert_eq!(pending_stamps_for(None, SeriesS, Log), PendingStamps::Narrow);
        assert_eq!(pending_stamps_for(Some("  "), SeriesS, Off), PendingStamps::Narrow);
        assert_eq!(pending_stamps_for(None, SeriesS, Native), PendingStamps::Off);
        assert_eq!(pending_stamps_for(None, SeriesX, Off), PendingStamps::Off);
        assert_eq!(pending_stamps_for(None, SeriesX, Log), PendingStamps::Off);
        assert_eq!(pending_stamps_for(None, SeriesX, Native), PendingStamps::Off);
        assert_eq!(pending_stamps_for(Some("0"), SeriesS, Off), PendingStamps::Off);
        assert_eq!(pending_stamps_for(Some("off"), SeriesS, Off), PendingStamps::Off);
        assert_eq!(pending_stamps_for(Some("shadow"), SeriesS, Off), PendingStamps::Shadow);
        assert_eq!(pending_stamps_for(Some("1"), SeriesS, Off), PendingStamps::On);
        assert_eq!(pending_stamps_for(Some("narrow"), SeriesX, Native), PendingStamps::Narrow);
        assert_eq!(pending_stamps_for(Some("narrow"), SeriesS, Native), PendingStamps::Narrow);
    }
}
