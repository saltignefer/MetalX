//! Pre-encode `View` short-circuit before
//! `encode_slot_indexed` in `MetalBackend::boundary_slots` (`hs_pending`).

use std::sync::atomic::{AtomicU64, Ordering};

use crate::backend::metal_pending_offlock_v2::TexGenStamp;
use crate::descriptor::{SlotMemory, View};

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GuardKind {
    Static = 0,
    Texture = 1,
    BufferDirect = 2,
    BufferPool = 3,
}

pub(crate) const GUARD_KINDS: usize = 4;

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MissReason {
    Uncached = 0,
    Entry = 1,
    View = 2,
    PoolExcluded = 3,
    AliasesClean = 4,
    TexEpoch = 5,
    BufMemory = 6,
    BufSnapshot = 7,
    Classify = 8,
}

pub(crate) const MISS_REASONS: usize = 9;

/// Guard recorded alongside a cached slot entry so `try_predict_view_same`
/// can prove the view still encodes identically without calling
/// `encode_slot_indexed`. `Buffer` with `is_pool: true` stays excluded
/// (`MissReason::PoolExcluded`); `Texture` uses exact per-texture generation
/// stamps (`PerTextureGen`) when `VICTORY_METAL_PENDING_OFFLOCK_V2=1` and the
/// coarse 4096-bucket epoch + `aliases_clean` otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewGuard {
    Static,
    Buffer {
        check_at: u64,
        check_len: u64,
        memory: SlotMemory,
        resource_buf: Option<(usize, usize, u64)>,
        is_pool: bool,
    },
    Texture {
        resource_bucket: usize,
        resource_epoch: u64,
        alias: Option<(usize, u64)>,
        resource_key: usize,
        resource_gen: TexGenStamp,
        alias_exact: Option<(usize, TexGenStamp)>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SlotViewEntry {
    pub(crate) key: [u32; 2],
    pub(crate) view: View,
    pub(crate) entry: [u64; 3],
    pub(crate) table_as: (u64, u32),
    pub(crate) sampled_address: Option<u64>,
    pub(crate) guest_range: Option<(u64, u64)>,
    pub(crate) guard: ViewGuard,
}

const PAGE_SLOTS: usize = 256;
static ALLOCATED_PAGES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static PAGES_TEST_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

#[cfg(test)]
pub(crate) fn pages_test_read_guard() -> std::sync::RwLockReadGuard<'static, ()> {
    PAGES_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

#[derive(Default)]
pub(crate) struct HeapViewSame {
    pages: Vec<Option<Box<[Option<SlotViewEntry>; PAGE_SLOTS]>>>,
}

impl HeapViewSame {
    #[inline]
    pub(crate) fn get(&self, index: u32) -> Option<&SlotViewEntry> {
        let idx = index as usize;
        let page = self.pages.get(idx / PAGE_SLOTS)?.as_ref()?;
        page[idx % PAGE_SLOTS].as_ref()
    }

    pub(crate) fn set(&mut self, index: u32, value: SlotViewEntry) -> bool {
        let idx = index as usize;
        let page_idx = idx / PAGE_SLOTS;
        if self.pages.len() <= page_idx {
            self.pages.resize_with(page_idx + 1, || None);
        }
        let mut fresh_page = false;
        let page = self.pages[page_idx].get_or_insert_with(|| {
            fresh_page = true;
            ALLOCATED_PAGES.fetch_add(1, Ordering::Relaxed);
            Box::new(std::array::from_fn(|_| None))
        });
        page[idx % PAGE_SLOTS] = Some(value);
        fresh_page
    }

    pub(crate) fn clear(&mut self, index: u32) {
        let idx = index as usize;
        if let Some(Some(page)) = self.pages.get_mut(idx / PAGE_SLOTS) {
            page[idx % PAGE_SLOTS] = None;
        }
    }

    #[inline]
    pub(crate) fn update_key(&mut self, index: u32, key: [u32; 2]) {
        let idx = index as usize;
        if let Some(Some(page)) = self.pages.get_mut(idx / PAGE_SLOTS)
            && let Some(entry) = &mut page[idx % PAGE_SLOTS]
        {
            entry.key = key;
        }
    }

    /// L1c: the boundary took slot `index`'s provisional or evicted mark and
    /// left the slot to the plan's write (`refresh_evicted_slots_locked`).
    /// That write must resolve the slot in full: a texture the eviction
    /// policy probed is stamped used only by the texture lookup of a resolve
    /// (`tex_evict`), and the deferred predictor no longer sees the mark.
    /// The pending path still sees it, so the lever off keeps the cache.
    pub(crate) fn plan_took_mark(&mut self, index: u32, mode: OrdinaryMode) {
        if mode != OrdinaryMode::Off {
            self.clear(index);
        }
    }

    /// A hit kept slot `index`'s entry for record `key`: the cache now
    /// describes `key`, so the next boundary naming it needs no view.
    #[inline]
    pub(crate) fn take_hit(&mut self, index: u32, key: [u32; 2], kind: GuardKind, key_matched: bool, stats: &mut BatchCounts) {
        self.update_key(index, key);
        stats.record_hit(kind, key_matched);
    }
}

impl Drop for HeapViewSame {
    fn drop(&mut self) {
        let live = self.pages.iter().filter(|p| p.is_some()).count() as u64;
        if live != 0 {
            ALLOCATED_PAGES.fetch_sub(live, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BatchCounts {
    pub(crate) hits: u64,
    pub(crate) key_hits: u64,
    pub(crate) misses: u64,
    pub(crate) mismatch: u64,
    pub(crate) hits_by_guard: [u64; GUARD_KINDS],
    pub(crate) hits_buf_alt_span: u64,
    pub(crate) mismatch_by_guard: [u64; GUARD_KINDS],
    pub(crate) miss_by_reason: [u64; MISS_REASONS],
    pub(crate) pages_alloc: u64,
}

impl BatchCounts {
    #[inline]
    pub(crate) fn record_hit(&mut self, kind: GuardKind, key_matched: bool) {
        self.hits += 1;
        self.hits_by_guard[kind as usize] += 1;
        if key_matched {
            self.key_hits += 1;
        }
    }

    #[inline]
    pub(crate) fn record_miss(&mut self, reason: MissReason) {
        self.misses += 1;
        self.miss_by_reason[reason as usize] += 1;
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn record_mismatch(&mut self, kind: GuardKind) {
        self.mismatch += 1;
        self.mismatch_by_guard[kind as usize] += 1;
    }
}

static HITS: AtomicU64 = AtomicU64::new(0);
static KEY_HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);
static HITS_BY_GUARD: [AtomicU64; GUARD_KINDS] = [const { AtomicU64::new(0) }; GUARD_KINDS];
static HITS_BUF_ALT_SPAN: AtomicU64 = AtomicU64::new(0);
static MISMATCH_BY_GUARD: [AtomicU64; GUARD_KINDS] = [const { AtomicU64::new(0) }; GUARD_KINDS];
static MISS_BY_REASON: [AtomicU64; MISS_REASONS] = [const { AtomicU64::new(0) }; MISS_REASONS];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TotalsSnapshot {
    pub(crate) hits: u64,
    pub(crate) key_hits: u64,
    pub(crate) misses: u64,
    pub(crate) mismatch: u64,
    pub(crate) hits_by_guard: [u64; GUARD_KINDS],
    pub(crate) hits_buf_alt_span: u64,
    pub(crate) mismatch_by_guard: [u64; GUARD_KINDS],
    pub(crate) miss_by_reason: [u64; MISS_REASONS],
    pub(crate) pages: u64,
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn add_counts(batch: BatchCounts) {
    #[cfg(windows)]
    use super::metal_frame_profile::{Counter as C, count};

    if batch.hits != 0 {
        HITS.fetch_add(batch.hits, Ordering::Relaxed);
        #[cfg(windows)]
        count(C::ViewSameHits, batch.hits);
    }
    if batch.key_hits != 0 {
        KEY_HITS.fetch_add(batch.key_hits, Ordering::Relaxed);
        #[cfg(windows)]
        count(C::ViewSameKeyHits, batch.key_hits);
    }
    if batch.misses != 0 {
        MISSES.fetch_add(batch.misses, Ordering::Relaxed);
        #[cfg(windows)]
        count(C::ViewSameMisses, batch.misses);
    }
    if batch.mismatch != 0 {
        MISMATCH.fetch_add(batch.mismatch, Ordering::Relaxed);
        #[cfg(windows)]
        count(C::ViewSameMismatch, batch.mismatch);
    }
    #[cfg(windows)]
    const HIT_COUNTERS: [C; GUARD_KINDS] = [C::VsHitsStatic, C::VsHitsTex, C::VsHitsBuf, C::VsHitsPool];
    for (i, n) in batch.hits_by_guard.into_iter().enumerate() {
        if n != 0 {
            HITS_BY_GUARD[i].fetch_add(n, Ordering::Relaxed);
            #[cfg(windows)]
            count(HIT_COUNTERS[i], n);
        }
    }
    if batch.hits_buf_alt_span != 0 {
        HITS_BUF_ALT_SPAN.fetch_add(batch.hits_buf_alt_span, Ordering::Relaxed);
        #[cfg(windows)]
        count(C::VsHitsBufAltSpan, batch.hits_buf_alt_span);
    }
    #[cfg(windows)]
    const MISMATCH_COUNTERS: [C; GUARD_KINDS] = [
        C::VsMismatchStatic,
        C::VsMismatchTex,
        C::VsMismatchBuf,
        C::VsMismatchPool,
    ];
    for (i, n) in batch.mismatch_by_guard.into_iter().enumerate() {
        if n != 0 {
            MISMATCH_BY_GUARD[i].fetch_add(n, Ordering::Relaxed);
            #[cfg(windows)]
            count(MISMATCH_COUNTERS[i], n);
        }
    }
    #[cfg(windows)]
    const MISS_COUNTERS: [C; MISS_REASONS] = [
        C::VsMissUncached,
        C::VsMissEntry,
        C::VsMissView,
        C::VsMissPoolExcl,
        C::VsMissAliasesClean,
        C::VsMissTexEpoch,
        C::VsMissBufMemory,
        C::VsMissBufSnapshot,
        C::VsMissClassify,
    ];
    for (i, n) in batch.miss_by_reason.into_iter().enumerate() {
        if n != 0 {
            MISS_BY_REASON[i].fetch_add(n, Ordering::Relaxed);
            #[cfg(windows)]
            count(MISS_COUNTERS[i], n);
        }
    }
    if batch.pages_alloc != 0 {
        #[cfg(windows)]
        count(C::VsPagesAlloc, batch.pages_alloc);
    }
}

#[allow(dead_code)]
pub(crate) fn view_same_pages() -> u64 {
    ALLOCATED_PAGES.load(Ordering::Relaxed)
}

#[allow(dead_code)]
pub(crate) fn totals_snapshot() -> TotalsSnapshot {
    TotalsSnapshot {
        hits: HITS.load(Ordering::Relaxed),
        key_hits: KEY_HITS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        mismatch: MISMATCH.load(Ordering::Relaxed),
        hits_by_guard: std::array::from_fn(|i| HITS_BY_GUARD[i].load(Ordering::Relaxed)),
        hits_buf_alt_span: HITS_BUF_ALT_SPAN.load(Ordering::Relaxed),
        mismatch_by_guard: std::array::from_fn(|i| MISMATCH_BY_GUARD[i].load(Ordering::Relaxed)),
        miss_by_reason: std::array::from_fn(|i| MISS_BY_REASON[i].load(Ordering::Relaxed)),
        pages: view_same_pages(),
    }
}

pub(crate) trait GuardEnv {
    type MappingVersion: PartialEq;
    fn buffer_bytes(&self, resource: usize) -> Option<(usize, u64)>;
    fn mapping_version(&self, at: u64, len: u64) -> Option<Self::MappingVersion>;
    fn range_memory(&self, at: u64, len: u64) -> SlotMemory;
    fn texture_epoch(&self, bucket: usize) -> u64;
    fn aliases_clean(&self) -> bool;
    fn texture_gen_holds(&self, _key: usize, _stamp: TexGenStamp) -> bool {
        false
    }
    fn pending_offlock_v2_on(&self) -> bool {
        false
    }
}

impl ViewGuard {
    pub(crate) fn holds_detailed(&self, env: &impl GuardEnv) -> Result<(), MissReason> {
        if env.pending_offlock_v2_on() {
            return self.holds_detailed_v2(env);
        }
        match *self {
            Self::Static => Ok(()),
            Self::Buffer { check_at, check_len, memory, resource_buf, .. } => {
                if let Some((r, data, width)) = resource_buf
                    && env.buffer_bytes(r) != Some((data, width))
                {
                    return Err(MissReason::BufMemory);
                }
                let Some(before) = env.mapping_version(check_at, check_len) else {
                    return Err(MissReason::BufSnapshot);
                };
                if env.range_memory(check_at, check_len) != memory {
                    return Err(MissReason::BufMemory);
                }
                std::sync::atomic::fence(Ordering::SeqCst);
                if env.mapping_version(check_at, check_len).as_ref() != Some(&before) {
                    return Err(MissReason::BufSnapshot);
                }
                Ok(())
            }
            Self::Texture { resource_bucket, resource_epoch, alias, .. } => {
                if alias.is_some() && !env.aliases_clean() {
                    return Err(MissReason::AliasesClean);
                }
                if env.texture_epoch(resource_bucket) != resource_epoch
                    || alias.is_some_and(|(b, e)| env.texture_epoch(b) != e)
                {
                    return Err(MissReason::TexEpoch);
                }
                Ok(())
            }
        }
    }

    /// W12-260 (`VICTORY_METAL_PENDING_OFFLOCK_V2`): exact per-texture generation
    /// guard (zero 4096-bucket collisions, zero global `aliases_clean` cascade).
    /// `Buffer` with `is_pool: true` remains unconditionally excluded
    /// (`MissReason::PoolExcluded`).
    pub(crate) fn holds_detailed_v2(&self, env: &impl GuardEnv) -> Result<(), MissReason> {
        match *self {
            Self::Static => Ok(()),
            Self::Buffer {
                check_at,
                check_len,
                memory,
                resource_buf,
                is_pool,
            } => {
                if is_pool {
                    return Err(MissReason::PoolExcluded);
                }
                if let Some((r, data, width)) = resource_buf
                    && env.buffer_bytes(r) != Some((data, width))
                {
                    return Err(MissReason::BufMemory);
                }
                let Some(before) = env.mapping_version(check_at, check_len) else {
                    return Err(MissReason::BufSnapshot);
                };
                if env.range_memory(check_at, check_len) != memory {
                    return Err(MissReason::BufMemory);
                }
                std::sync::atomic::fence(Ordering::SeqCst);
                if env.mapping_version(check_at, check_len).as_ref() != Some(&before) {
                    return Err(MissReason::BufSnapshot);
                }
                Ok(())
            }
            Self::Texture { resource_key, resource_gen, alias_exact, .. } => {
                if !env.texture_gen_holds(resource_key, resource_gen)
                    || alias_exact.is_some_and(|(addr, stamp)| !env.texture_gen_holds(addr, stamp))
                {
                    return Err(MissReason::TexEpoch);
                }
                Ok(())
            }
        }
    }
}

/// L1c `VICTORY_METAL_ORDINARY_VIEW_SAME`: the view-same predictor in the
/// deferred ordinary refresh (`refresh_slots_locked`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OrdinaryMode {
    /// The base: every deferred ordinary miss is written in full.
    Off,
    /// Predicts, writes in full, and compares the write with the prediction.
    Shadow,
    /// A hit keeps the slot's entry and moves its keys; a miss is written in full.
    On,
}

impl OrdinaryMode {
    /// `1` and `shadow` (trimmed); anything else, unset included, is off.
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    /// Whether a hit replaces the full write, and a miss is written by the
    /// pending path's tail (which records the slot's view). Under `shadow`
    /// every slot is written by the base's `write_slot`, as with the switch off.
    pub(crate) fn takes_hits(self) -> bool {
        self == Self::On
    }
}

/// What the deferred ordinary refresh of one boundary predicts with
/// (`boundary_slots`, after its remap and alias phases).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeferredSetup {
    pub(crate) mode: OrdinaryMode,
    /// No texture remap at this boundary (`evict_remapped_textures` found none).
    remapped_none: bool,
}

impl DeferredSetup {
    /// `None` with the switch off: the refresh is the base's.
    pub(crate) fn at_boundary(mode: OrdinaryMode, remapped_none: bool) -> Option<Self> {
        (mode != OrdinaryMode::Off).then_some(Self { mode, remapped_none })
    }

    /// `aliases_clean` for one slot, read just before its prediction: no
    /// remap at this boundary, and no color target change or regrow rebind
    /// queued since the boundary's alias refresh (a miss earlier in the same
    /// pass can queue one).
    pub(crate) fn aliases_clean(&self, color_targets_pending: bool, regrow_rebind_pending: bool) -> bool {
        self.remapped_none && !color_targets_pending && !regrow_rebind_pending
    }
}

/// `shadow`: whether the full write left what the predicted hit would have:
/// the entry word for word, the publication scope, the slot's side tables.
pub(crate) fn shadow_agrees<S: PartialEq, T: PartialEq>(predicted: ([u64; 3], S, &T), written: ([u64; 3], S, &T)) -> bool {
    predicted.0 == written.0 && predicted.1 == written.1 && predicted.2 == written.2
}

/// The switch, read from the environment once.
pub(crate) fn ordinary_mode() -> OrdinaryMode {
    static MODE: std::sync::OnceLock<OrdinaryMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = OrdinaryMode::parse(victory_flags::flag_var!("VICTORY_METAL_ORDINARY_VIEW_SAME").as_deref());
        if mode != OrdinaryMode::Off {
            tracing::info!(?mode, "Metal: deferred ordinary slots keep an unchanged view (VICTORY_METAL_ORDINARY_VIEW_SAME)");
        }
        mode
    })
}

/// What the heap's own tables say of a slot, read under the heaps lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotState {
    pub(crate) provisional: bool,
    pub(crate) evicted: bool,
    /// `pool_ranges` holds the slot or `pool_marked` contains it.
    pub(crate) pool: bool,
}

/// Whether a slot whose published words are `old` may keep them for the
/// title record `key` without a resolve: `Ok(key_matched)`, or why not.
///
/// A hit needs all of these:
/// - `old` is not null and equals the entry cached for the slot;
/// - `key` names a live record;
/// - the cached guard is not a pool buffer's (the pure pass owns those);
/// - `key` is the cached key, or `view_now` (the record's view and sampled
///   address, resolved only then) equals the cached one;
/// - the cached guard holds now ([`ViewGuard::holds_detailed`]);
/// - the slot is not provisional, and a texture slot is not evicted
///   (`state`, read only once the cached entry matches).
///
/// The caller still classifies the side tables (`classify_pending_fast_parts`).
pub(crate) fn ordinary_decision<'v>(
    old: [u64; 3],
    key: Option<[u32; 2]>,
    live: bool,
    cached: Option<&SlotViewEntry>,
    view_now: impl FnOnce() -> Option<&'v (View, Option<u64>)>,
    state: impl FnOnce() -> SlotState,
    env: &impl GuardEnv,
) -> Result<bool, MissReason> {
    if old == [0; 3] {
        return Err(MissReason::Uncached);
    }
    let Some(key) = key.filter(|_| live) else {
        return Err(MissReason::Uncached);
    };
    let Some(cached) = cached else {
        return Err(MissReason::Uncached);
    };
    if old != cached.entry {
        return Err(MissReason::Entry);
    }
    // Read only for a slot whose cached entry it still holds.
    let state = state();
    if matches!(cached.guard, ViewGuard::Buffer { is_pool, .. } if is_pool || state.pool) {
        return Err(MissReason::PoolExcluded);
    }
    let key_matched = key == cached.key;
    if !key_matched {
        let Some((view, address)) = view_now() else {
            return Err(MissReason::View);
        };
        if *view != cached.view || *address != cached.sampled_address {
            return Err(MissReason::View);
        }
    }
    cached.guard.holds_detailed(env)?;
    // `classify_pending_fast_parts` refuses these slots too.
    if state.provisional || (state.evicted && old[0] == 0) {
        return Err(MissReason::Classify);
    }
    Ok(key_matched)
}

/// One boundary's census of the deferred ordinary predictor, on the frame
/// profile line only with the switch set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OrdinaryCounts {
    /// Slots the predictor looked at.
    pub(crate) checked: u64,
    /// Hits (`shadow`: predicted hits).
    pub(crate) hits: u64,
    /// Hits under another record key than the cached one.
    pub(crate) hits_rekey: u64,
    /// Hits on a pool buffer guard (none: pool guards miss).
    pub(crate) pool_hits: u64,
    /// Hits on a texture guard, and on a direct buffer guard.
    pub(crate) hits_texture: u64,
    pub(crate) hits_buffer: u64,
    /// `shadow`: full writes that disagreed with the predicted hit.
    pub(crate) mismatch: u64,
    pub(crate) miss: [u64; MISS_REASONS],
    /// Slots the boundary's pending phase wrote before.
    pub(crate) after_pending: u64,
}

impl OrdinaryCounts {
    pub(crate) fn hit(&mut self, kind: GuardKind, key_matched: bool) {
        self.checked += 1;
        self.hits += 1;
        self.hits_rekey += u64::from(!key_matched);
        self.pool_hits += u64::from(kind == GuardKind::BufferPool);
        self.hits_texture += u64::from(kind == GuardKind::Texture);
        self.hits_buffer += u64::from(kind == GuardKind::BufferDirect);
    }

    pub(crate) fn miss(&mut self, reason: MissReason) {
        self.checked += 1;
        self.miss[reason as usize] += 1;
    }

    #[cfg_attr(not(windows), allow(clippy::unused_self))]
    pub(crate) fn flush(&self) {
        #[cfg(windows)]
        {
            use super::metal_frame_profile::{Counter as C, count};
            const MISS: [C; MISS_REASONS] = [
                C::OrdinaryViewSameMissUncached,
                C::OrdinaryViewSameMissEntry,
                C::OrdinaryViewSameMissView,
                C::OrdinaryViewSameMissPoolExcluded,
                C::OrdinaryViewSameMissAliasesClean,
                C::OrdinaryViewSameMissTexEpoch,
                C::OrdinaryViewSameMissBufMemory,
                C::OrdinaryViewSameMissBufSnapshot,
                C::OrdinaryViewSameMissClassify,
            ];
            count(C::OrdinaryViewSameChecked, self.checked);
            count(C::OrdinaryViewSameHits, self.hits);
            count(C::OrdinaryViewSameHitsRekey, self.hits_rekey);
            count(C::OrdinaryViewSamePoolHits, self.pool_hits);
            count(C::OrdinaryViewSameHitsTexture, self.hits_texture);
            count(C::OrdinaryViewSameHitsBuffer, self.hits_buffer);
            count(C::OrdinaryViewSameMismatch, self.mismatch);
            for (counter, n) in MISS.into_iter().zip(self.miss) {
                count(counter, n);
            }
            count(C::OrdinaryViewSameAfterPending, self.after_pending);
        }
    }
}

/// `shadow`: whether the `n`th mismatch of the process is logged (the
/// first 16, then powers of two).
pub(crate) fn logs_mismatch(n: u64) -> bool {
    n <= 16 || n.is_power_of_two()
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    use super::*;

    #[derive(Default)]
    struct MockEnv {
        buffers: RefCell<HashMap<usize, (usize, u64)>>,
        range_gens: RefCell<HashMap<(u64, u64), SlotMemory>>,
        tex_gens: RefCell<HashMap<usize, u64>>,
        mapping_ver: Cell<u64>,
        mapping_busy: Cell<bool>,
        race_next_mapping: Cell<bool>,
        aliases_clean: Cell<bool>,
    }

    impl MockEnv {
        fn new() -> Self {
            let env = Self::default();
            env.aliases_clean.set(true);
            env
        }
    }

    impl GuardEnv for MockEnv {
        type MappingVersion = u64;

        fn buffer_bytes(&self, resource: usize) -> Option<(usize, u64)> {
            self.buffers.borrow().get(&resource).copied()
        }

        fn mapping_version(&self, _at: u64, _len: u64) -> Option<u64> {
            if self.mapping_busy.get() {
                return None;
            }
            let v = self.mapping_ver.get();
            if self.race_next_mapping.replace(false) {
                self.mapping_ver.set(v + 1);
            }
            Some(v)
        }

        fn range_memory(&self, at: u64, len: u64) -> SlotMemory {
            self.range_gens.borrow().get(&(at, len)).copied().unwrap_or(SlotMemory { title: 1, wrappers: 1 })
        }

        fn texture_epoch(&self, bucket: usize) -> u64 {
            self.tex_gens.borrow().get(&bucket).copied().unwrap_or(1)
        }

        fn aliases_clean(&self) -> bool {
            self.aliases_clean.get()
        }
    }

    #[test]
    fn paged_slot_storage_tracks_allocated_pages_and_drops_them() {
        let _pages_guard = PAGES_TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let before = view_same_pages();
        {
            let mut cache = HeapViewSame::default();
            assert!(cache.pages.is_empty());
            assert_eq!(cache.get(0), None);
            assert_eq!(cache.get(5000), None);

            let sample = SlotViewEntry {
                key: [10, 1],
                view: View::Constant(0x2_0000_0000, 256),
                entry: [0x9000_0000, 0, 256],
                table_as: (0x2_0000_0000, 0),
                sampled_address: None,
                guest_range: Some((0x2_0000_0000, 0x2_0000_0100)),
                guard: ViewGuard::Static,
            };
            assert!(cache.set(1029, sample.clone()));
            assert!(!cache.set(1030, sample.clone()));
            assert_eq!(view_same_pages(), before + 1);
            assert_eq!(cache.get(1029), Some(&sample));
            assert!(cache.pages[0].is_none());

            cache.update_key(1029, [10, 2]);
            assert_eq!(cache.get(1029).unwrap().key, [10, 2]);

            cache.clear(1029);
            assert_eq!(cache.get(1029), None);
        }
        assert_eq!(view_same_pages(), before);
    }

    #[test]
    fn guards_report_exact_miss_reasons_and_spare_non_aliased_textures() {
        let env = MockEnv::new();
        let mem = SlotMemory { title: 7, wrappers: 3 };
        env.range_gens.borrow_mut().insert((0x1000, 0x4000), mem);
        env.buffers.borrow_mut().insert(0xabc0, (0x1000, 0x4000));

        assert_eq!(ViewGuard::Static.holds_detailed(&env), Ok(()));

        let buf_guard = ViewGuard::Buffer {
            check_at: 0x1000,
            check_len: 0x4000,
            memory: mem,
            resource_buf: Some((0xabc0, 0x1000, 0x4000)),
            is_pool: false,
        };
        assert_eq!(buf_guard.holds_detailed(&env), Ok(()));

        env.mapping_busy.set(true);
        assert_eq!(buf_guard.holds_detailed(&env), Err(MissReason::BufSnapshot));
        env.mapping_busy.set(false);

        env.race_next_mapping.set(true);
        assert_eq!(buf_guard.holds_detailed(&env), Err(MissReason::BufSnapshot));
        assert_eq!(buf_guard.holds_detailed(&env), Ok(()));

        env.buffers.borrow_mut().insert(0xabc0, (0x9000, 0x4000));
        assert_eq!(buf_guard.holds_detailed(&env), Err(MissReason::BufMemory));
        env.buffers.borrow_mut().insert(0xabc0, (0x1000, 0x4000));

        env.range_gens.borrow_mut().insert((0x1000, 0x4000), SlotMemory { title: 8, wrappers: 3 });
        assert_eq!(buf_guard.holds_detailed(&env), Err(MissReason::BufMemory));

        env.tex_gens.borrow_mut().insert(12, 5);
        env.tex_gens.borrow_mut().insert(99, 2);

        let plain_tex = ViewGuard::Texture {
            resource_bucket: 12,
            resource_epoch: 5,
            alias: None,
            resource_key: 0x1200,
            resource_gen: TexGenStamp::default(),
            alias_exact: None,
        };
        let aliased_tex = ViewGuard::Texture {
            resource_bucket: 12,
            resource_epoch: 5,
            alias: Some((99, 2)),
            resource_key: 0x1200,
            resource_gen: TexGenStamp::default(),
            alias_exact: None,
        };

        env.aliases_clean.set(false);
        assert_eq!(plain_tex.holds_detailed(&env), Ok(()), "non-aliased texture ignores aliases_clean");
        assert_eq!(aliased_tex.holds_detailed(&env), Err(MissReason::AliasesClean));
        env.aliases_clean.set(true);
        assert_eq!(aliased_tex.holds_detailed(&env), Ok(()));

        env.tex_gens.borrow_mut().insert(99, 3);
        assert_eq!(aliased_tex.holds_detailed(&env), Err(MissReason::TexEpoch));
        env.tex_gens.borrow_mut().insert(99, 2);

        env.tex_gens.borrow_mut().insert(12, 6);
        assert_eq!(plain_tex.holds_detailed(&env), Err(MissReason::TexEpoch));
        assert_eq!(aliased_tex.holds_detailed(&env), Err(MissReason::TexEpoch));
    }

    #[test]
    fn batch_counts_partition_hits_misses_and_mismatches() {
        let mut b = BatchCounts::default();
        b.record_hit(GuardKind::Texture, false);
        b.record_hit(GuardKind::BufferDirect, true);
        b.record_miss(MissReason::PoolExcluded);
        b.record_miss(MissReason::TexEpoch);
        b.record_mismatch(GuardKind::BufferPool);

        assert_eq!(b.hits, 2);
        assert_eq!(b.key_hits, 1);
        assert_eq!(b.hits_by_guard, [0, 1, 1, 0]);
        assert_eq!(b.misses, 2);
        assert_eq!(b.miss_by_reason[MissReason::PoolExcluded as usize], 1);
        assert_eq!(b.miss_by_reason[MissReason::TexEpoch as usize], 1);
        assert_eq!(b.mismatch, 1);
        assert_eq!(b.mismatch_by_guard, [0, 0, 0, 1]);
    }
}
