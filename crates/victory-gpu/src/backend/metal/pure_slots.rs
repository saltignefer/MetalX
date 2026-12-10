//! The U3 pass over a boundary's ordinary descriptor destinations
//! (`backend::metal_pure_slots`, `VICTORY_METAL_PURE_SLOTS`), before the
//! general path, which gets the rest.
//!
//! A slot the pass writes is kept in the heap's indexes exactly as the
//! general path keeps a buffer entry (`write_record_reporting`):
//! - `guest_slots` by its title range, so a remap of that range in a
//!   host-mapped reservation encodes it again (`process_guest_remaps_locked`);
//! - `gpu_slots` by its GPU address, so retiring the section's buffer
//!   (`retire_title_backing`, U2) nulls it before the heap is released;
//! - out of `evicted_slots`, `provisional`, the texture retries, the texture
//!   indexes (`texture_keys`, `texture_cells`; a texture slot turning into a
//!   buffer leaves them) and the depth and writeback views;
//! - published with `SlotScope::Pool` of its title range and the
//!   `SlotMemory::for_pool_range` read before it resolved: the stamp holds
//!   while the slot's own record is unchanged and its range is neither
//!   remapped nor re-registered. It ignores what moves the general path's
//!   buffer stamps but cannot move a pool slot's address or length: byte
//!   copies (`copy_written`), wrapper evictions and retirements elsewhere,
//!   and the global wrapper and heap epochs. The section's own retirement
//!   nulls and invalidates the slot through `gpu_slots`.
//!
//! Every question runs under the heaps lock, held for the whole boundary,
//! which `retire_title_backing` takes too: a section retired before the pass
//! answers `Retiring`; one retired after it finds the slot in `gpu_slots`.
//!
//! W1 ([`write_ahead`]) writes the same entries through the same function
//! ([`MetalBackend::pure_write`]) from the title's threads, under a
//! `try_lock` of the heaps lock, having resolved them before taking it.

use std::sync::atomic::Ordering;
use std::time::Instant;

use victory_metal::ir::DescriptorEntry;

use super::super::metal_frame_profile::{DeferredKind, DeferredMiss, DeferredRefreshBatch};
use super::super::metal_pure_page_cache::{
    self as pure_pc, BatchCounts as PcCounts, BucketPoolMemory, CachedPurePage, PurePageCache, PurePageCacheMode,
};
use super::super::metal_cbv_wt as cbv_wt;
use super::super::metal_pool_write_resolve as pool_wr;
use super::super::metal_lockfree_heap_wt as heap_wt_lever;
use super::super::metal_hs_pending_v2 as hpv2;
use super::super::metal_par_submit as par;
use super::super::metal_heaps_lock_diet as diet;
use super::super::metal_ordinary_memo as ordinary_memo;
use super::super::metal_record_prep2 as prep2;
use super::super::metal_pure_slots::{self as pure, AheadTotals, Fallback, Index, Lean, LeanTotals, Ledger, Mode, PageCache, Totals};
use super::super::metal_pure_typed as typed_fast;
use super::super::metal_pure_write_fast as write_fast;
use super::super::title_memory::{
    AliasPage, PurePageFill, provenance_epoch, title_memory_alias_page, title_memory_alias_page_epoch,
    title_memory_generation, title_memory_pure_page, title_memory_resolve,
};
use super::{EncodedView, HeapViews, MetalBackend, MetalHeap, MetalHeaps, SlotPublication, SlotRecord, SlotRequest, TitleRange, texture_id, write_live_entry};
use crate::descriptor::{SlotMemory, SlotScope, View};

/// One boundary's pass: the requests left for the general path, the
/// publications of the slots written, and in shadow the entries to compare.
pub(super) struct PurePass {
    pub(super) rest: Vec<(SlotRequest, Option<SlotRecord>)>,
    publish: Vec<(usize, u32, SlotPublication)>,
    /// slots already published inline in
    /// `pure_pass` (invalidated in `finish_pure` if `heap_epoch` moved).
    inline_published: Vec<(usize, u32)>,
    /// Shadow: heap, slot, the record, the entry computed, the title memory generation then.
    expected: Vec<(usize, u32, [u32; 2], DescriptorEntry, u64)>,
    epoch: u64,
    totals: Totals,
    /// `VICTORY_METAL_DIRECT_PIN=shadow`: slots a pin answered, left to the
    /// general path, compared and then written by the pin after it.
    pinned: Vec<PinShadow>,
    /// `VICTORY_METAL_PURE_TYPED=shadow`: typed slots the pass answered,
    /// left to the general path, compared and then written after it.
    typed: Vec<PinShadow>,
    /// `VICTORY_METAL_PURE_TEXTURE=shadow`: texture slots the pass answered
    /// from the records cache, left to the general path, compared and then
    /// written after it.
    textures: Vec<TextureShadow>,
    /// The slot memory read before the pass (publications).
    memory: SlotMemory,
    /// `VICTORY_METAL_AHEAD_REST_WRITE`, the helper's active pass only: the
    /// slots of [`Self::rest`] it may write (`metal_refresh_ahead::rest_eligible`),
    /// in order, each with the record read here: candidates only, each
    /// checked again under the heaps lock (`MetalBackend::write_rest_slot`).
    pub(super) ahead_rest: Vec<(SlotRequest, [u32; 2])>,
    /// `VICTORY_METAL_PARALLEL_SYNC_HEAP=shadow`: exact `(heap_ptr, index)`
    /// slots where serial `pure_pass` observed exact-slot `RangeMoved` on the
    /// winning request for that destination.
    pub(super) moved_slots: super::super::metal_parallel_sync_heap::ShadowMovedSlots,
}

/// W12-188: the pending drain's state for one boundary ([`MetalBackend::pending_v2_begin`]).
pub(super) struct PendingV2 {
    pub(super) mode: hpv2::Mode,
    /// `VICTORY_METAL_PURE_LEAN=1`: the pass resolves through a [`LeanRun`] (kept for the drain).
    lean: bool,
    run: Option<LeanRun>,
    pub(super) slot_index: Index,
    pin_shadow: bool,
    /// Records whose view the pass refuses by its shape, this drain.
    pub(super) refused: std::collections::HashMap<[u32; 2], Fallback>,
    /// Slots written and published (withdrawn if the heap epoch moved).
    pub(super) taken: Vec<(usize, u32)>,
    pub(super) fast: pure::FastWriteTotals,
    pub(super) tally: hpv2::Tally,
}

/// What [`MetalBackend::pending_v2_slot`] did.
pub(super) enum PendingV2Slot {
    General,
    Moved,
    Taken,
    Compare(PendingV2Compare),
}

/// `shadow`: the pass's answer for a slot the general path then writes.
#[derive(Clone, Copy, Debug)]
pub(super) struct PendingV2Compare {
    entry: DescriptorEntry,
    va: u64,
    bytes: u64,
    pool_memory: SlotMemory,
    pinned: bool,
    generation: u64,
}

/// A texture slot the pass answered from the records cache in shadow: heap,
/// slot, record key, the cached entry and the stamp scope.
struct TextureShadow {
    ptr: usize,
    index: u32,
    key: [u32; 2],
    cached: EncodedView<DescriptorEntry>,
    scope: SlotScope,
}

/// A slot a pin answered in shadow: heap, slot, record key, sampled
/// address, the pin's entry and the slot's pool stamp memory.
struct PinShadow {
    ptr: usize,
    index: u32,
    key: [u32; 2],
    sampled: Option<u64>,
    found: pure::Pure,
    pool_memory: SlotMemory,
}

/// [`typed_fast::TypedViews`] of typed buffer entries.
type TypedViews = typed_fast::TypedViews<DescriptorEntry>;

/// A slot the pass wrote, for counting its later hits: its title range,
/// and what a `SlotScope::Range` stamp of that range would hold by.
type Written = (u64, u64, SlotMemory);

/// The slots the pass and W1 wrote ([`Ledger`]; only read and written
/// under the heaps lock). Counting only: whether a slot holds is its
/// stamp's to say.
static WRITTEN: std::sync::Mutex<Option<Ledger<Written>>> = std::sync::Mutex::new(None);

thread_local! {
    /// The last `Direct` answer of [`pool_gpu`] on this thread, while the
    /// direct census counts: the pass takes it on its `Direct` fallback.
    static LAST_DIRECT: std::cell::Cell<Option<(u64, u64, super::super::metal_direct_census::Direct)>> =
        const { std::cell::Cell::new(None) };
    /// Whether the last answer of [`pool_gpu`] on this thread came from a
    /// pinned Direct range (`VICTORY_METAL_DIRECT_PIN`).
    static PINNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the last `Fallback::Moved` on this thread came from the slot's
    /// own `SlotMemory` / page provenance changing (NOT bare global
    /// `title_memory_generation()`).
    static RANGE_MOVED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The pool buffer's GPU address of title range `[va, va+bytes)`, the
/// `SlotMemory` of the range (for `SlotScope::Pool`) read before it
/// resolved, and with `keep` the section's buffer (whose `span_live` says
/// whether it is retiring yet); or why not.
fn pool_gpu(va: u64, bytes: u64, keep: bool) -> Result<(u64, SlotMemory, Option<victory_metal::Buffer>), Fallback> {
    let before = SlotMemory::for_pool_range(va, bytes);
    let generation = title_memory_generation();
    let (gpu, buffer) = match title_memory_resolve(va, bytes) {
        TitleRange::Alias { address, .. } => {
            let (buffer, offset) = victory_metal::pool::buffer_for(address, bytes).map_err(Fallback::from_alias)?;
            (buffer.gpu_address + offset, keep.then_some(buffer))
        }
        TitleRange::Direct { start, end } => 'direct: {
            if let Some((gpu, buffer)) = super::super::metal_direct_pin::answer(va, bytes, start, end, keep) {
                PINNED.set(true);
                break 'direct (gpu, buffer);
            }
            if super::super::metal_direct_census::on() {
                use super::super::metal_direct_census::Direct;
                let kind = if super::super::title_memory::title_memory_reserved(va) {
                    Direct::Reserved { start, end }
                } else {
                    Direct::Open { start, end }
                };
                LAST_DIRECT.set(Some((va, bytes, kind)));
            }
            return Err(Fallback::Direct);
        }
        TitleRange::Guest { .. } => return Err(Fallback::Guest),
        TitleRange::Remappable => return Err(Fallback::Remappable),
        TitleRange::Host => return Err(Fallback::Host),
    };
    let check = super::super::metal_parallel_sync_heap::PoolMoveCheck::check_pool_range(
        va,
        bytes,
        generation,
        before,
    );
    if check.is_moved() {
        if check.is_range_moved() {
            RANGE_MOVED.set(true);
        }
        return Err(Fallback::Moved);
    }
    Ok((gpu, before, buffer))
}

/// What [`pure_resolve`] found for a slot.
struct Resolved {
    found: pure::Pure,
    /// For the slot's `SlotScope::Pool` stamp, read before it resolved.
    pool_memory: SlotMemory,
    /// What a `SlotScope::Range` stamp of the range would hold by (counting).
    range_memory: SlotMemory,
    /// W1: the section's buffer, to see under the heaps lock whether it began retiring.
    section: Option<victory_metal::Buffer>,
}

/// The pool buffer entry of `view` if the pass takes it; else why not.
/// `keep`: keep the section's buffer ([`Resolved::section`]).
fn pure_resolve(view: &View, named: Option<(u64, u64)>, keep: bool) -> Result<Resolved, Fallback> {
    let mut scope = None;
    let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
    let found = pure::pure_entry_named(view, named, |va, bytes| {
        let (gpu, before, section) = pool_gpu(va, bytes, keep)?;
        if uav {
            super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(va, Some(bytes), gpu);
        }
        scope = Some((before, SlotMemory::for_range(va, bytes), section));
        Ok(gpu)
    })?;
    let (pool_memory, range_memory, section) = scope.ok_or(Fallback::NotBuffer)?;
    Ok(Resolved { found, pool_memory, range_memory, section })
}

/// The lean pass's run (`VICTORY_METAL_PURE_LEAN`, [`pure::lean`]): the
/// alias page and the pool section the last slots fell in, which answer
/// the next slots of the same page and section without the registry's or
/// the pool's lock, a `BTreeMap` walk or a clone of the section's buffer.
///
/// Why each answer is [`pool_gpu`]'s (`goal-33ms/PURE-LEAN.md`):
/// - the slot's `SlotMemory::for_pool_range` is read first, as there, and
///   is what its stamp is published with;
/// - the page was read under the registry lock with the registry
///   generation of that moment (`title_memory_alias_page`); while the
///   generation, read after the slot's memory, is the same, the registry
///   has not changed, and `title_memory_resolve` of a range inside the page
///   answers that page's alias (`Registry::alias_page`, tested);
/// - the section answers as `pool::buffer_for` does (`section_offset`,
///   tested), and its buffer is asked `span_live` at each use: a section
///   retired since (`retire_within`, under the heaps lock this pass holds,
///   or `unregister`) is asked of the pool again and answers `Retiring`;
/// - a change of the registry or of the range's remaps after the slot's
///   memory was read moves that memory: the stamp fails at the next
///   boundary and the slot resolves again, as when `pool_gpu`'s second
///   check fails. The entry names the section's live buffer either way,
///   and the slot is in `gpu_slots`, so the section's retirement nulls it.
///
/// Anything outside an alias page (Direct, Guest, Remappable, Host, a
/// range across two views, a release in progress) asks [`pool_gpu`].
struct LeanRun {
    generation: u64,
    page: Option<AliasPage>,
    /// `VICTORY_METAL_PURE_INDEX` set: pages by number, direct-mapped, each
    /// with the provenance epoch of its range when read, in place of `page`
    /// and the registry generation (which every title page remap moves).
    pages: Option<Box<PageCache<(AliasPage, u64)>>>,
    /// The sections' buffers, alias starts and ends: the last one only, or
    /// with the page cache the last [`SECTIONS`] met.
    sections: Vec<(victory_metal::Buffer, u64, u64)>,
    totals: LeanTotals,
    reg_reads: u64,
    epoch_scans: u64,
}

/// Sections the lean run keeps with the page cache (the pool has a few).
const SECTIONS: usize = 8;

impl LeanRun {
    fn new(index: Index) -> Self {
        Self {
            generation: u64::MAX, page: None, pages: (index != Index::Off).then(Box::default),
            sections: Vec::new(), totals: LeanTotals::default(), reg_reads: 0, epoch_scans: 0,
        }
    }

    /// The cached page holding `[va, va+bytes)`: under the current
    /// generation (one page), or whose range's provenance epoch is the one
    /// it was read with (page cache). `generation_flushes` counts pages
    /// dropped as stale either way.
    fn cached_page(&mut self, va: u64, bytes: u64) -> Option<u64> {
        if let Some(pages) = self.pages.as_ref() {
            let (page, epoch) = pages.get(va)?;
            self.epoch_scans += 1;
            if provenance_epoch(page.start, page.end - page.start) != epoch {
                self.totals.generation_flushes += 1;
                return None;
            }
            return page.alias_of(va, bytes);
        }
        if title_memory_generation() != self.generation {
            self.totals.generation_flushes += u64::from(self.page.take().is_some());
            return None;
        }
        self.page.and_then(|page| page.alias_of(va, bytes))
    }

    /// Reads the page holding `va` from the registry and keeps it.
    fn fill_page(&mut self, va: u64) -> Option<AliasPage> {
        self.totals.page_fills += 1;
        self.reg_reads += 1;
        if let Some(pages) = self.pages.as_mut() {
            let found = title_memory_alias_page_epoch(va);
            if let Some(found) = found {
                self.epoch_scans += 1;
                pages.put(va, found);
            }
            return found.map(|(page, _)| page);
        }
        let (generation, page) = title_memory_alias_page(va);
        (self.generation, self.page) = (generation, page);
        page
    }

    /// [`pool_gpu`]'s answer for `[va, va+bytes)`, without the buffer.
    fn pool_gpu(&mut self, va: u64, bytes: u64) -> Result<(u64, SlotMemory), Fallback> {
        self.totals.asked += 1;
        self.epoch_scans += 4;
        let before = SlotMemory::for_pool_range(va, bytes);
        let alias = match self.cached_page(va, bytes) {
            Some(alias) => alias,
            None => {
                match self.fill_page(va).and_then(|page| page.alias_of(va, bytes)) {
                    Some(alias) => alias,
                    None => {
                        self.totals.slow += 1;
                        self.reg_reads += 1;
                        self.epoch_scans += 4;
                        let ans = pool_gpu(va, bytes, false).map(|(gpu, before, _)| (gpu, before));
                        if ans.is_ok() {
                            self.epoch_scans += 4;
                        }
                        return ans;
                    }
                }
            }
        };
        let cached = self.sections.iter().filter(|(buffer, ..)| buffer.span_live())
            .find_map(|(buffer, start, end)| pure::section_offset(*start, *end, alias, bytes).map(|at| (buffer.gpu_address, at)));
        let (base, offset) = match cached {
            Some(answer) => {
                self.totals.cached += 1;
                answer
            }
            None => {
                self.totals.section_fills += 1;
                // Sections that began retiring are not asked again.
                self.sections.retain(|(buffer, ..)| buffer.span_live());
                let (buffer, start, len) = victory_metal::pool::section_at(alias).ok_or(Fallback::NotInPool)?;
                let end = start.saturating_add(len);
                let offset = pure::section_offset(start, end, alias, bytes).unwrap_or(Err(Fallback::PastSection));
                if !buffer.span_live() {
                    offset?;
                    return Err(Fallback::Retiring);
                }
                let base = buffer.gpu_address;
                let keep = if self.pages.is_some() { SECTIONS } else { 1 };
                if self.sections.len() >= keep { self.sections.remove(0); }
                self.sections.push((buffer, start, end));
                (base, offset)
            }
        };
        Ok((base + offset?, before))
    }
}

/// [`PurePageRun::typed_pool`]'s answer for a typed range.
enum TypedPool {
    /// The run's section at this index, the range's offset in it, and the
    /// range's pool memory read before it resolved.
    Section(usize, u64, SlotMemory),
    /// Not a pool alias the pass takes (`metal_pure_typed::Count::NotPool`).
    NotPool,
    /// A remap raced the answer after its section was found
    /// (`metal_pure_typed::settled`): `Fallback::Moved`, to the general path.
    Moved,
    /// The caches cannot say: resolve it as `typed_resolve` does.
    Slow,
}

struct PurePageRun<'a> {
    pages: &'a mut PurePageCache,
    buckets: BucketPoolMemory,
    sections: Vec<(victory_metal::Buffer, u64, u64)>,
    fast_direct_ok: bool,
    counts: PcCounts,
    /// [`Self::typed_pool`]: the 64 KiB pages this pass read as neither
    /// alias nor Direct (`PurePageFill::Other`), not read again: their
    /// typed ranges resolve as `typed_resolve` does.
    typed_other: crate::fx::Set<u64>,
}

impl<'a> PurePageRun<'a> {
    fn new(pages: &'a mut PurePageCache, fast_direct_ok: bool) -> Self {
        Self {
            pages,
            buckets: BucketPoolMemory::default(),
            sections: Vec::new(),
            fast_direct_ok,
            counts: PcCounts::default(),
            typed_other: crate::fx::Set::default(),
        }
    }

    fn resolve_alias_section(
        &mut self,
        alias: u64,
        bytes: u64,
        before: SlotMemory,
        totals: Option<&mut LeanTotals>,
    ) -> Result<(u64, SlotMemory), Fallback> {
        let (at, offset) = self.section_of(alias, bytes, totals)?;
        Ok((self.sections[at].0.gpu_address + offset, before))
    }

    /// The live section holding alias range `[alias, alias+bytes)`, from
    /// the run's sections or else asked of the pool (and kept): its index
    /// in `sections` and the range's offset in it; or why not, as
    /// `pool::buffer_for` says.
    fn section_of(&mut self, alias: u64, bytes: u64, totals: Option<&mut LeanTotals>) -> Result<(usize, u64), Fallback> {
        let cached = self.sections.iter().enumerate().filter(|(_, (buffer, ..))| buffer.span_live())
            .find_map(|(at, (_, start, end))| pure::section_offset(*start, *end, alias, bytes).map(|offset| (at, offset)));
        let (at, offset) = match cached {
            Some(answer) => {
                if let Some(t) = totals { t.cached += 1; }
                answer
            }
            None => {
                if let Some(t) = totals { t.section_fills += 1; }
                self.sections.retain(|(buffer, ..)| buffer.span_live());
                let (buffer, start, len) = victory_metal::pool::section_at(alias).ok_or(Fallback::NotInPool)?;
                let end = start.saturating_add(len);
                let offset = pure::section_offset(start, end, alias, bytes).unwrap_or(Err(Fallback::PastSection));
                if !buffer.span_live() {
                    offset?;
                    return Err(Fallback::Retiring);
                }
                if self.sections.len() >= SECTIONS { self.sections.remove(0); }
                self.sections.push((buffer, start, end));
                (self.sections.len() - 1, offset)
            }
        };
        Ok((at, offset?))
    }

    /// `VICTORY_METAL_TYPED_PURE_FAST`: typed range `[va, va+bytes)`
    /// (`bytes` not 0) through the run's page and section caches, by
    /// [`Self::pool_gpu`]'s proof: the range's pool memory is read first
    /// (the bucket cache, `for_pool_range_lean` = `for_pool_range`); a page
    /// whose epoch holds answers as `title_memory_resolve` would; the
    /// section as `pool::buffer_for` would. With the section found, the
    /// answer is checked as `typed_resolve_at` checks its own (the
    /// generation, the page's epoch, the range's pool memory read again):
    /// a remap since is [`TypedPool::Moved`]. Pages read here are kept for
    /// the buffer slots too (the same fill). The run's own counts are left
    /// to buffer slots: `fast` counts these.
    fn typed_pool(&mut self, va: u64, bytes: u64, fast: &mut typed_fast::FastTally) -> TypedPool {
        use super::super::metal_pure_typed::PageAnswer;
        // The page's provenance epoch now, and the one it was cached at.
        let epochs = |page: CachedPurePage| match page {
            CachedPurePage::Alias { page, epoch } => (provenance_epoch(page.start, page.end - page.start), epoch),
            CachedPurePage::Direct { check_start, check_end, epoch } => (provenance_epoch(check_start, check_end - check_start), epoch),
        };
        // Read before anything resolves, as `typed_resolve_at` reads it.
        let generation = title_memory_generation();
        // Scratch: the bucket cache's counts stay the buffer slots'.
        let mut scratch = PcCounts::default();
        let before = self.buckets.get_with(va, bytes, &mut scratch, SlotMemory::for_pool_range_lean);
        let cached = self.pages.get(va).filter(|page| {
            let (now, epoch) = epochs(*page);
            now == epoch
        });
        let page = match cached {
            Some(page) => page,
            None => {
                if self.typed_other.contains(&(va >> 16)) { return TypedPool::Slow; }
                fast.page_fills += 1;
                // `before` was read before the registry lock: a racing remap moves it.
                let page = match title_memory_pure_page(va) {
                    PurePageFill::Alias(page, epoch) => CachedPurePage::Alias { page, epoch },
                    PurePageFill::Direct(check_start, check_end, epoch) => CachedPurePage::Direct { check_start, check_end, epoch },
                    PurePageFill::Other => {
                        self.typed_other.insert(va >> 16);
                        return TypedPool::Slow;
                    }
                };
                self.pages.put(va, page);
                page
            }
        };
        match fast.note_page(cached.is_some(), typed_fast::page_answer(page, va, bytes)) {
            PageAnswer::Alias(alias) => match self.section_of(alias, bytes, None) {
                Ok((at, offset)) => {
                    // `typed_resolve_at`'s check after its lookup: a remap since
                    // the page's epoch or the range's pool memory was read (or
                    // any remap since the generation was) and this answer is
                    // not the registry's. The page's epoch is asked again
                    // because the page itself is this answer's proof.
                    let (page_now, page_epoch) = epochs(page);
                    let fresh_mem = SlotMemory::for_pool_range_lean(va, bytes);
                    if fresh_mem != before {
                        self.buckets.refresh_bucket(va, bytes, fresh_mem);
                    }
                    let now = (title_memory_generation(), page_now, fresh_mem);
                    match typed_fast::settled((generation, page_epoch, before), now) {
                        Ok(()) => TypedPool::Section(at, offset, before),
                        Err(_) => {
                            if super::super::metal_parallel_sync_heap::PoolMoveCheck::classify(
                                now.0 != generation,
                                page_now != page_epoch || fresh_mem != before,
                            )
                            .is_range_moved()
                            {
                                RANGE_MOVED.set(true);
                            }
                            TypedPool::Moved
                        }
                    }
                }
                // `pool::buffer_for` refusing: `typed_resolve`'s `NotPool`.
                Err(_) => TypedPool::NotPool,
            },
            PageAnswer::NotPool => TypedPool::NotPool,
            PageAnswer::Slow => TypedPool::Slow,
        }
    }

    fn slow_fallback(&mut self, va: u64, bytes: u64, mut totals: Option<&mut LeanTotals>) -> Result<(u64, SlotMemory), Fallback> {
        if let Some(t) = &mut totals { t.slow += 1; }
        self.counts.pc_reg_reads += 1;
        self.counts.pc_epoch_scans += 3;
        let before = SlotMemory::for_pool_range_lean(va, bytes);
        let generation = title_memory_generation();
        let gpu = match title_memory_resolve(va, bytes) {
            TitleRange::Alias { address, .. } => {
                let (buffer, offset) = victory_metal::pool::buffer_for(address, bytes).map_err(Fallback::from_alias)?;
                buffer.gpu_address + offset
            }
            TitleRange::Direct { start, end } => 'direct: {
                if let Some((gpu, _)) = super::super::metal_direct_pin::answer(va, bytes, start, end, false) {
                    PINNED.set(true);
                    break 'direct gpu;
                }
                if super::super::metal_direct_census::on() {
                    use super::super::metal_direct_census::Direct;
                    self.counts.pc_reg_reads += 1;
                    let kind = if super::super::title_memory::title_memory_reserved(va) {
                        Direct::Reserved { start, end }
                    } else {
                        Direct::Open { start, end }
                    };
                    LAST_DIRECT.set(Some((va, bytes, kind)));
                }
                return Err(Fallback::Direct);
            }
            TitleRange::Guest { .. } => return Err(Fallback::Guest),
            TitleRange::Remappable => return Err(Fallback::Remappable),
            TitleRange::Host => return Err(Fallback::Host),
        };
        self.counts.pc_epoch_scans += 3;
        let check = super::super::metal_parallel_sync_heap::PoolMoveCheck::check_pool_range_lean(
            va,
            bytes,
            generation,
            before,
        );
        if check.is_moved() {
            if check.is_range_moved() {
                RANGE_MOVED.set(true);
            }
            return Err(Fallback::Moved);
        }
        Ok((gpu, before))
    }

    fn pool_gpu(&mut self, va: u64, bytes: u64, mut totals: Option<&mut LeanTotals>) -> Result<(u64, SlotMemory), Fallback> {
        if let Some(t) = totals.as_deref_mut() { t.asked += 1; }
        match self.pages.get(va) {
            Some(CachedPurePage::Direct { check_start, check_end, epoch }) => {
                self.counts.pc_epoch_scans += 1;
                if provenance_epoch(check_start, check_end - check_start) == epoch {
                    if self.fast_direct_ok && let Some(end) = va.checked_add(bytes) && check_start <= va && end <= check_end {
                        self.counts.neg_hits += 1;
                        return Err(Fallback::Direct);
                    }
                    return self.slow_fallback(va, bytes, totals);
                }
                if let Some(t) = totals.as_deref_mut() { t.generation_flushes += 1; }
            }
            Some(CachedPurePage::Alias { page, epoch }) => {
                let before = self.buckets.get_with(va, bytes, &mut self.counts, SlotMemory::for_pool_range_lean);
                self.counts.pc_epoch_scans += 1;
                if provenance_epoch(page.start, page.end - page.start) == epoch {
                    return match page.alias_of(va, bytes) {
                        Some(alias) => {
                            self.counts.hits += 1;
                            self.resolve_alias_section(alias, bytes, before, totals)
                        }
                        None => self.slow_fallback(va, bytes, totals),
                    };
                }
                if let Some(t) = totals.as_deref_mut() { t.generation_flushes += 1; }
            }
            None => {}
        }

        // Read `before` before locking `REGISTRY` so a racing remap moves it.
        let before = self.buckets.get_with(va, bytes, &mut self.counts, SlotMemory::for_pool_range_lean);
        if let Some(t) = totals.as_deref_mut() { t.page_fills += 1; }
        self.counts.fills += 1;
        self.counts.pc_reg_reads += 1;
        match title_memory_pure_page(va) {
            PurePageFill::Alias(page, epoch) => {
                self.counts.pc_epoch_scans += 1;
                self.pages.put(va, CachedPurePage::Alias { page, epoch });
                match page.alias_of(va, bytes) {
                    Some(alias) => self.resolve_alias_section(alias, bytes, before, totals),
                    None => self.slow_fallback(va, bytes, totals),
                }
            }
            PurePageFill::Direct(check_start, check_end, epoch) => {
                self.counts.pc_epoch_scans += 1;
                self.pages.put(va, CachedPurePage::Direct { check_start, check_end, epoch });
                if self.fast_direct_ok && let Some(end) = va.checked_add(bytes) && check_start <= va && end <= check_end {
                    return Err(Fallback::Direct);
                }
                self.slow_fallback(va, bytes, totals)
            }
            PurePageFill::Other => self.slow_fallback(va, bytes, totals),
        }
    }

    fn resolve(&mut self, view: &View, named: Option<(u64, u64)>, ranged: bool, mut totals: Option<&mut LeanTotals>) -> Result<Resolved, Fallback> {
        let mut scope = None;
        let found = pure::pure_entry_named(view, named, |va, bytes| {
            let (gpu, before) = self.pool_gpu(va, bytes, totals.as_deref_mut())?;
            scope = Some((before, if ranged { SlotMemory::for_range(va, bytes) } else { before }));
            Ok(gpu)
        })?;
        let (pool_memory, range_memory) = scope.ok_or(Fallback::NotBuffer)?;
        Ok(Resolved { found, pool_memory, range_memory, section: None })
    }
}

fn compare_pure_page_cache(
    slot: u32,
    pc_run: &mut PurePageRun<'_>,
    own: &Result<Resolved, Fallback>,
    pc: &Result<Resolved, Fallback>,
    generation: u64,
) {
    let raced = title_memory_generation() != generation;
    match (own, pc) {
        (Ok(own), Ok(pc)) => {
            if own.found != pc.found {
                if raced {
                    pc_run.counts.raced += 1;
                } else {
                    pc_run.counts.mismatch += 1;
                    pure_pc::note_mismatch(
                        slot,
                        "entry",
                        &format!("{:?}", own.found),
                        &format!("{:?}", pc.found),
                    );
                }
            } else if own.pool_memory != pc.pool_memory {
                let fresh = SlotMemory::for_pool_range_lean(own.found.va, own.found.bytes);
                if raced || fresh != own.pool_memory || fresh != pc.pool_memory {
                    pc_run.counts.raced += 1;
                    pc_run.buckets.refresh_bucket(own.found.va, own.found.bytes, fresh);
                } else {
                    pc_run.counts.mismatch += 1;
                    pure_pc::note_mismatch(
                        slot,
                        "pool_memory",
                        &format!("{:?}", own.pool_memory),
                        &format!("{:?}", pc.pool_memory),
                    );
                }
            }
        }
        (Err(own), Err(pc)) if own == pc => {}
        (Err(Fallback::Moved), _) | (_, Err(Fallback::Moved)) => {
            pc_run.counts.raced += 1;
        }
        (own_other, pc_other) => {
            if raced {
                pc_run.counts.raced += 1;
            } else {
                pc_run.counts.mismatch += 1;
                let fmt_res = |r: &Result<Resolved, Fallback>| match r {
                    Ok(v) => format!("Ok({:?})", v.found),
                    Err(e) => format!("Err({e:?})"),
                };
                pure_pc::note_mismatch(slot, "class", &fmt_res(own_other), &fmt_res(pc_other));
            }
        }
    }
}

/// [`pure_resolve`] through the lean run; `ranged`: the ledger's range
/// memory is wanted (W1 counting), else the pool memory stands in for it.
fn lean_resolve(run: &mut LeanRun, view: &View, named: Option<(u64, u64)>, ranged: bool) -> Result<Resolved, Fallback> {
    let mut scope = None;
    let found = pure::pure_entry_named(view, named, |va, bytes| {
        let (gpu, before) = run.pool_gpu(va, bytes)?;
        scope = Some((before, if ranged { SlotMemory::for_range(va, bytes) } else { before }));
        Ok(gpu)
    })?;
    let (pool_memory, range_memory) = scope.ok_or(Fallback::NotBuffer)?;
    Ok(Resolved { found, pool_memory, range_memory, section: None })
}

/// Shadow: how the lean answer compares with the pass's own for one slot.
/// `generation`: the registry generation read before the pass's answer.
fn compare_lean(totals: &mut LeanTotals, own: &Result<Resolved, Fallback>, lean: &Result<Resolved, Fallback>, generation: u64) {
    totals.compared += 1;
    let raced = title_memory_generation() != generation;
    match (own, lean) {
        (Ok(own), Ok(lean)) => {
            if own.found != lean.found {
                if raced { totals.raced += 1 } else { totals.mismatch_entry += 1 }
            } else if own.pool_memory != lean.pool_memory {
                let now = SlotMemory::for_pool_range(own.found.va, own.found.bytes);
                if raced || now != own.pool_memory { totals.raced += 1 } else { totals.mismatch_memory += 1 }
            }
        }
        (Err(own), Err(lean)) if own == lean => {}
        (Err(Fallback::Moved), _) | (_, Err(Fallback::Moved)) => totals.raced += 1,
        _ => if raced { totals.raced += 1 } else { totals.mismatch_class += 1 },
    }
}

/// `VICTORY_METAL_REFRESH_AHEAD=pool-verify`, at the boundary, under the
/// heaps lock: slot `index` of heap `ptr`, written ahead by the helper and
/// whose pool stamp holds for `key`, is resolved again from its record and
/// its entry compared with the one in the heap. A slot that no longer
/// resolves to pool memory counts by
/// [`super::super::metal_refresh_ahead::verify_unresolved`]; `holds` asks
/// its stamp again.
fn verify_ahead(heap: Option<&MetalHeap>, ptr: usize, index: u32, key: [u32; 2],
    holds: impl Fn() -> bool, typed: Option<&mut dyn FnMut(&View, Option<(u64, u64)>) -> Result<Resolved, Fallback>>) {
    use super::super::metal_refresh_ahead::{Count, count, verify_unresolved};
    count(Count::VerifyChecked, 1);
    let heap = heap.filter(|heap| index < heap.count).ok_or(Fallback::NoHeap);
    let record = SlotRecord::new(Some(key));
    let resolved = record.resolve().map_or(Err(Fallback::NotBuffer), |(view, _)| {
        let named = record.facts().buffer;
        match (pure_resolve(view, named, false), typed) {
            (Err(Fallback::Typed), Some(typed)) => typed(view, named),
            (other, _) => other,
        }
    });
    let (heap, resolved) = match (heap, resolved) {
        (Ok(heap), Ok(resolved)) => (heap, resolved),
        (Err(why), _) | (_, Err(why)) => {
            let counted = verify_unresolved(why == Fallback::Moved, holds());
            count(counted, 1);
            if counted == Count::VerifyMismatch {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(heap = format_args!("{ptr:#x}"), slot = index, why = ?why,
                    "Metal: a pool slot written ahead no longer resolves to pool memory while its stamp holds (first; \
                     counted as a mismatch; VICTORY_METAL_REFRESH_AHEAD=pool-verify)"));
            }
            return;
        }
    };
    // SAFETY: a title slot of this heap (`index < heap.count`); CPU writes hold the heaps lock.
    let entry = unsafe { heap.entries.add(index as usize).read() };
    if entry != resolved.found.entry {
        count(Count::VerifyMismatch, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(heap = format_args!("{ptr:#x}"), slot = index,
            va = format_args!("{:#x}", resolved.found.va), bytes = resolved.found.bytes,
            heap_gpu = format_args!("{:#x}", entry.gpu_va), heap_meta = entry.metadata, heap_view = entry.texture_view_id,
            now_gpu = format_args!("{:#x}", resolved.found.entry.gpu_va), now_meta = resolved.found.entry.metadata,
            "Metal: a pool slot written ahead differs from its entry resolved again (first; VICTORY_METAL_REFRESH_AHEAD=pool-verify)"));
    }
}

/// W1 (`VICTORY_METAL_SLOT_WRITE_AHEAD=1`, [`pure::ahead`]): the title
/// wrote records into `count` slots of shader-visible heap `title` from
/// slot `first`, the first at `handle` and the next ones `step` bytes on
/// (`descriptor::mirror_slots`, after the slots' stamps saw the write).
/// The slots the pass would take are written now, on this thread, and
/// their `SlotScope::Pool` stamps published; the rest, and any this thread
/// cannot write without waiting, are left to the boundary as before.
pub(crate) fn write_ahead(title: &crate::descriptor::Heap, first: u32, handle: u64, count: u32, step: u64) {
    if title.samplers() { return; }
    let Some(backend) = super::BACKEND.get().and_then(Option::as_ref) else { return };
    let Some(cache) = title.metal_slots.get() else { return };
    backend.write_ahead(title, cache, first, handle, count, step);
}

/// A slot of a chunk W1 resolved, waiting for the heaps lock: its index,
/// the handle its record is at, the record, the view and the alias
/// address it samples, and the answer.
type Ready = (u32, u64, [u32; 2], (u64, u32), Option<u64>, Resolved);

thread_local! {
    /// The boundary's request list (W12-149 V2 hints, W12-70 parallel
    /// plan), kept empty between passes so each pass lists into the same
    /// allocation.
    static HINT_LIST: std::cell::Cell<Vec<SlotRequest>> = const { std::cell::Cell::new(Vec::new()) };
}

/// W12-149 `VICTORY_METAL_DEFERRED_ORDINARY_V2`: the boundary pass's
/// requests, listed once and taken from the list in order, so the pass can
/// hint the cold lines of the request [`ordinary_memo::AHEAD`] on while it
/// writes this one. A hint reads nothing: no descriptor, no record key;
/// each names a line inside the array it hints (bounds checked, the array
/// found where it lies now), and the pass's answers never depend on it.
/// With V2 off (`hint` false) the list only feeds the parallel plan: no
/// hint, nothing counted.
struct Hints {
    list: Vec<SlotRequest>,
    taken: usize,
    hint: bool,
    check: bool,
}

impl Hints {
    /// `requests` listed into this thread's kept list.
    fn list(requests: impl Iterator<Item = SlotRequest>) -> Vec<SlotRequest> {
        let mut list = HINT_LIST.take();
        list.clear();
        list.extend(requests);
        list
    }

    fn new(list: Vec<SlotRequest>, hint: bool, check: bool) -> Self {
        Self { list, taken: 0, hint, check }
    }

    fn next(&mut self) -> Option<SlotRequest> {
        let request = self.list.get(self.taken).copied()?;
        self.taken += 1;
        Some(request)
    }

    fn next_if(&mut self, take: impl FnOnce(&SlotRequest) -> bool) -> Option<SlotRequest> {
        self.list.get(self.taken).filter(|request| take(request))?;
        self.next()
    }

    /// The request `AHEAD` past the one last taken, its title's lines
    /// (descriptor and stamp) hinted.
    fn ahead(&self) -> Option<SlotRequest> {
        if !self.hint { return None; }
        let far @ (title, index, handle) = *self.list.get((self.taken + ordinary_memo::AHEAD).checked_sub(1)?)?;
        if index < title.count() {
            ordinary_memo::prefetch(handle as *const u8);
            if let Some(cache) = title.metal_slots.get() { cache.prefetch_stamp(index); }
        }
        Some(far)
    }

    /// Ends the pass: its counts added, the list kept for the next pass.
    /// Every request listed must have been taken (no suffix left).
    fn finish(self) {
        let Self { mut list, taken, hint, check } = self;
        let unconsumed = (list.len() - taken) as u64;
        if hint && unconsumed != 0 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(taken, listed = list.len(),
                "Metal: the pure pass left requests of its hint list untaken (first; counted as ordinary-v2 unconsumed)"));
        }
        if hint { ordinary_memo::add_hints(taken as u64, u64::from(check), unconsumed); }
        list.clear();
        HINT_LIST.set(list);
    }
}

/// V2: hints heap slot `index`'s entry, pool range and view table word,
/// each only inside its array as it is now.
fn hint_heap_slot(heap: &MetalHeap, index: u32) {
    if index >= heap.count { return; }
    ordinary_memo::prefetch(heap.entries.cast_const().wrapping_add(index as usize).cast());
    if let Some(range) = heap.pool_ranges.range_hint(index) { ordinary_memo::prefetch(range); }
    if let Some(word) = heap.tables.as_ref().and_then(|tables| tables.tables.address_hint(index)) {
        ordinary_memo::prefetch(word);
    }
}

/// The pass's requests: as given, or (V2) taken from the hints' list.
enum Source<I: Iterator<Item = SlotRequest>> {
    Given(std::iter::Peekable<I>),
    Listed(Hints),
}

impl<I: Iterator<Item = SlotRequest>> Source<I> {
    fn next(&mut self) -> Option<SlotRequest> {
        match self {
            Self::Given(requests) => requests.next(),
            Self::Listed(hints) => hints.next(),
        }
    }

    fn next_if(&mut self, take: impl FnOnce(&SlotRequest) -> bool) -> Option<SlotRequest> {
        match self {
            Self::Given(requests) => requests.next_if(take),
            Self::Listed(hints) => hints.next_if(take),
        }
    }

    fn ahead(&self) -> Option<SlotRequest> {
        match self {
            Self::Given(_) => None,
            Self::Listed(hints) => hints.ahead(),
        }
    }
}

/// Where the pass takes a slot's view table entry from: the answer
/// prepared at Close, or the record it resolved (read under the views lock).
enum TableFrom<'a> {
    Ready((u64, u32)),
    Record(&'a SlotRecord),
}

impl TableFrom<'_> {
    fn get(&self) -> (u64, u32) {
        match self {
            Self::Ready(table) => *table,
            Self::Record(record) => record.facts().table,
        }
    }
}

thread_local! {
    /// The slots one Close met already (`record_prep_close`).
    static PREP_SEEN: std::cell::RefCell<crate::fx::Set<(usize, u32)>> = std::cell::RefCell::default();
}

/// `VICTORY_METAL_RECORD_PREP2` at a list's `Close`, on the thread that
/// recorded it (`metal_record_prep2`): each ordinary deferred slot of
/// `ops` whose stamp does not hold is resolved as the pure pass would
/// resolve it, and the answer left in the slot's cell. Takes no heaps
/// lock; only with the pass active.
pub(crate) fn record_prep_close(ops: &[super::super::metal_render::MetalOp]) {
    use super::super::metal_render::MetalOp;
    if prep2::mode() == prep2::Mode::Off || pure::mode() != Mode::Active { return; }
    let Some(backend) = super::BACKEND.get().and_then(Option::as_ref) else { return };
    let started = crate::clock_diet::start(true);
    let mut counts = prep2::CloseCounts::default();
    PREP_SEEN.with_borrow_mut(|seen| {
        seen.clear();
        let mut run = LeanRun::new(Index::Off);
        for op in ops {
            let slots = match op {
                MetalOp::Draw(cmd) => cmd.deferred_slots.as_slice(),
                MetalOp::Compute(cmd) => cmd.deferred_slots.as_slice(),
                _ => continue,
            };
            for slot in slots {
                if slot.twin.is_some() || !seen.insert((slot.heap, slot.index)) { continue; }
                counts.offered += 1;
                let title = crate::descriptor::heap(slot.heap as crate::object::This);
                backend.prep_slot(title, slot.index, slot.handle, &mut run, &mut counts);
            }
        }
    });
    counts.add(started.map_or(0, |started| started.elapsed().as_nanos() as u64));
}

thread_local! {
    /// W12-39: this title thread's alias page, with the title memory
    /// registry generation it was read under ([`wt_pool_gpu`]).
    static WT_PAGE: std::cell::Cell<(u64, Option<AliasPage>)> = const { std::cell::Cell::new((u64::MAX, None)) };
}

/// W12-39 (`VICTORY_METAL_CBV_WRITE_THROUGH`, `metal_cbv_wt`) from
/// `descriptor::mirror_slots`, on the title's thread that wrote `count`
/// descriptors from `handle` into `title` at `first` (after the slots'
/// stamps saw the write, before they are queued): each pool constant
/// buffer view (and with `=1`, W12-58, each live table record of a buffer
/// view) is resolved as the pure pass would resolve it and the answer left
/// in the slot's prepared cell. Takes no lock the submit thread takes but
/// for the views lock of a table record, asked for without waiting; only
/// with the pass active.
///
/// With `VICTORY_METAL_STAMP_CARRY=1` too, the slots whose answer is the
/// one they hold already keep it and get the new record's Pool stamp now
/// ([`MetalBackend::cbv_wt_carry`], under a `try_lock` of the heaps lock).
pub(crate) fn cbv_write_through(title: &crate::descriptor::Heap, first: u32, handle: u64, count: u32, step: u64) {
    if title.samplers() || pure::mode() != Mode::Active { return; }
    let Some(backend) = super::BACKEND.get().and_then(Option::as_ref) else { return };
    let Some(cache) = title.metal_slots.get() else { return };
    let count = count.min(title.count().saturating_sub(first));
    let scope = cbv_wt::scope();
    // The carry keeps the pass's pool fast path's slots: only with the pool set.
    // W12-238 `VICTORY_METAL_LOCKFREE_HEAP_WT=1` carries with no heaps lock
    // (and so turns the carry on); what it leaves goes to the locked carry
    // with `VICTORY_METAL_STAMP_CARRY=1`.
    let wt_mode = heap_wt_lever::mode();
    let locked_carry = cbv_wt::carry_enabled();
    let carry = (locked_carry || wt_mode == heap_wt_lever::Mode::On) && pure::index().guest_pool();
    if wt_mode != heap_wt_lever::Mode::Off { heap_wt_lever::count(heap_wt_lever::Stat::Writes, u64::from(count)); }
    cbv_wt::TALLY.with_borrow_mut(|tally| {
        let timed = crate::clock_diet::start(tally.timed());
        let mut answers = Vec::new();
        for i in 0..count {
            let (index, at) = (first + i, handle + u64::from(i) * step);
            if let Some(answer) = backend.cbv_wt_slot(cache, scope, index, at, tally)
                && carry
            {
                answers.push((index, at, answer));
            }
        }
        if !answers.is_empty() && wt_mode == heap_wt_lever::Mode::On {
            answers = super::heap_wt::carry_batch(title, cache, backend, answers);
        }
        if !answers.is_empty() && locked_carry {
            backend.cbv_wt_carry(title, &answers, tally);
        }
        if wt_mode != heap_wt_lever::Mode::Off { heap_wt_lever::batch_done(); }
        if let Some(timed) = timed {
            tally.add_n(cbv_wt::Count::OfferNs, timed.elapsed().as_nanos() as u64 * cbv_wt::OFFER_SAMPLE);
        }
        tally.call_done();
    });
}

/// W12-39: [`pool_gpu`]'s answer for title range `[va, va+bytes)` on a
/// title thread, as the lean run finds it (`LeanRun::pool_gpu`), with
/// `retires` the pool's retire count read before the slot resolved:
/// - the range's `SlotMemory::for_pool_range` is read first (the slot's
///   Pool stamp and the boundary's check hold by it);
/// - the alias page is this thread's while the registry generation, read
///   after that memory, is the one it was read with, else read again
///   under the registry lock (`title_memory_alias_page`);
/// - the section is [`cbv_wt::SECTIONS`]'s, kept under `retires`, else
///   asked of the pool (`section_at`) and kept if its span is live.
///
/// Anything outside an alias page or the pool is no answer: the boundary
/// resolves the slot as before.
fn wt_pool_gpu_core(
    va: u64,
    bytes: u64,
    retires: u64,
    mut note: impl FnMut(cbv_wt::Count),
) -> Result<(u64, SlotMemory), Fallback> {
    use cbv_wt::{Count, Lookup};
    let before = SlotMemory::for_pool_range(va, bytes);
    let alias = WT_PAGE.with(|kept| {
        let (generation, page) = kept.get();
        if generation == title_memory_generation()
            && let Some(alias) = page.and_then(|page| page.alias_of(va, bytes))
        {
            return Some(alias);
        }
        let (generation, page) = title_memory_alias_page(va);
        kept.set((generation, page));
        page.and_then(|page| page.alias_of(va, bytes))
    });
    let Some(alias) = alias else {
        note(Count::NoPage);
        return Err(Fallback::NotInPool);
    };
    match cbv_wt::SECTIONS.lookup(alias, bytes, retires) {
        Lookup::Hit(gpu) => {
            note(Count::TableHits);
            return Ok((gpu, before));
        }
        Lookup::Past => {
            note(Count::Past);
            return Err(Fallback::PastSection);
        }
        Lookup::Miss => {}
    }
    note(Count::TableAsked);
    let Some((buffer, start, len)) = victory_metal::pool::section_at(alias) else {
        note(Count::NotPool);
        return Err(Fallback::NotInPool);
    };
    // After `retires` was read: a section live now did not begin retiring
    // while that count stands (`pool::section_retires`).
    if !buffer.span_live() {
        note(Count::Retiring);
        return Err(Fallback::Retiring);
    }
    let end = start.saturating_add(len);
    if cbv_wt::SECTIONS.fill(retires, start, end, buffer.gpu_address) { note(Count::TableKept); }
    match cbv_wt::section_offset(start, end, alias, bytes) {
        Some(Ok(offset)) => buffer.gpu_address.checked_add(offset).map(|gpu| (gpu, before)).ok_or(Fallback::PastSection),
        Some(Err(())) => {
            note(Count::Past);
            Err(Fallback::PastSection)
        }
        None => {
            note(Count::NotPool);
            Err(Fallback::NotInPool)
        }
    }
}

fn wt_pool_gpu(va: u64, bytes: u64, retires: u64, tally: &mut cbv_wt::Tally) -> Result<(u64, SlotMemory), Fallback> {
    wt_pool_gpu_core(va, bytes, retires, |c| tally.add(c))
}

/// E6 (`VICTORY_METAL_POOL_WRITE_RESOLVE`): pool resolution on a title thread,
/// reusing [`wt_pool_gpu_core`] and falling back to [`pool_gpu`] on
/// `NotInPool`/`NoPage` (rejecting pinned Direct answers).
fn wt_pool_gpu_with_slow(va: u64, bytes: u64, retires: u64, tally: &mut pool_wr::Tally) -> Result<(u64, SlotMemory), Fallback> {
    use pool_wr::Count;
    match wt_pool_gpu_core(va, bytes, retires, |c| match c {
        cbv_wt::Count::TableHits => tally.add(Count::TableHits),
        cbv_wt::Count::TableAsked => tally.add(Count::TableAsked),
        cbv_wt::Count::TableKept => tally.add(Count::TableKept),
        cbv_wt::Count::Past => tally.add(Count::Past),
        cbv_wt::Count::Retiring => tally.add(Count::Retiring),
        cbv_wt::Count::NoPage | cbv_wt::Count::NotPool => {}
        _ => {}
    }) {
        Ok(ok) => Ok(ok),
        Err(Fallback::NotInPool) => {
            tally.add(Count::Slow);
            PINNED.set(false);
            let res = pool_gpu(va, bytes, false);
            if PINNED.replace(false) {
                tally.add(Count::NotPool);
                return Err(Fallback::Direct);
            }
            match res {
                Ok((gpu, before, _)) => Ok((gpu, before)),
                Err(why) => {
                    match why {
                        Fallback::PastSection => tally.add(Count::Past),
                        Fallback::Retiring => tally.add(Count::Retiring),
                        _ => tally.add(Count::NotPool),
                    }
                    Err(why)
                }
            }
        }
        Err(why) => Err(why),
    }
}

/// E6 (`VICTORY_METAL_POOL_WRITE_RESOLVE=shadow|1`): resolves an inline CBV or
/// placed buffer view (`!metal_views::placed_texture(d)`) on the title thread
/// at descriptor creation and stores the `prep2::Prepared` answer (plus clamp
/// flags) in `pool_wr::table()` by record key. Takes no heaps or views lock;
/// in `1` mode, placed UAV buffer views record their GPU write range in
/// `metal_depth_uav_scope` (which takes its internal `RwLock`).
pub(crate) fn pool_write_resolve(key: [u32; 2], view: &View) {
    if pure::mode() != Mode::Active { return; }
    if super::BACKEND.get().and_then(Option::as_ref).is_none() { return; }
    let table = pool_wr::table();
    let active_mode = pool_wr::mode() == pool_wr::Mode::On;
    pool_wr::TALLY.with_borrow_mut(|tally| {
        let timed = crate::clock_diet::start(tally.timed());
        tally.add(pool_wr::Count::Offered);
        let retires = victory_metal::pool::section_retires();
        if table.judge_lookup(key, retires, SlotMemory::for_pool_range).0.is_some() {
            tally.add(pool_wr::Count::Same);
        } else {
            let (sampled, facts) = super::SlotFacts::read(view);
            let mut pool_memory = None;
            let (found, clamps) = super::super::metal_heap::holding_clamps(|| {
                cbv_wt::resolve_offered_entry(
                    view,
                    facts.buffer,
                    |va, bytes| {
                        let (gpu, before) = wt_pool_gpu_with_slow(va, bytes, retires, tally)?;
                        pool_memory = Some(before);
                        Ok(gpu)
                    },
                    |va, bytes, gpu| {
                        if active_mode {
                            super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(va, Some(bytes), gpu);
                        }
                    },
                )
            });
            if let (Ok(found), Some(pool_memory)) = (found, pool_memory) {
                let answer = prep2::Prepared {
                    key,
                    entry: [found.entry.gpu_va, found.entry.texture_view_id, found.entry.metadata],
                    va: found.va,
                    bytes: found.bytes,
                    pool_memory,
                    retires,
                    table: facts.table,
                    sampled,
                };
                tally.add(if table.insert_with_clamps(&answer, clamps.to_bits()) {
                    pool_wr::Count::Prepared
                } else {
                    pool_wr::Count::Busy
                });
            }
        }
        if let Some(timed) = timed {
            tally.add_n(pool_wr::Count::OfferNs, timed.elapsed().as_nanos() as u64 * pool_wr::OFFER_SAMPLE);
        }
        tally.call_done();
    });
}

/// The answer slot `index` of `title` was prepared with at Close, if it
/// still stands for record `key`: the record is the one prepared, no pool
/// section began retiring since, and the range's pool memory is the one
/// read before it resolved (what its Pool stamp would hold by). Called
/// under the heaps lock, which retirement takes. `timed`: count its time.
fn prepared_answer(title: &crate::descriptor::Heap, index: u32, key: [u32; 2], timed: bool) -> Option<prep2::Prepared> {
    use prep2::Count;
    let started = crate::clock_diet::start(timed);
    prep2::count(Count::Looked, 1);
    let cell = title.metal_slots.get().and_then(|cache| cache.prep_cell(index));
    let (answer, verdict) = cbv_wt::judge(cell.map(|cell| cell.read(key)), victory_metal::pool::section_retires(),
        SlotMemory::for_pool_range);
    prep2::count(verdict.count(), 1);
    if let Some(started) = started {
        prep2::count(Count::LookupSampled, 1);
        prep2::count(Count::LookupNs, started.elapsed().as_nanos() as u64);
    }
    answer
}

/// W12-70 rule 3, one planned slot on a worker ([`par::resolve_sharded`]):
/// a constant record decoded from its words, a table record read under the
/// views lock asked for without waiting (busy: fallback), and the slot's
/// pool alias buffer answer as [`prep_slot`](MetalBackend::prep_slot)
/// would prepare it, with the plan's `section_retires`. Takes no lock the
/// heaps holder may wait on and writes nothing but its answer; anything
/// but a plain pool buffer answer (texture, typed, Direct, pinned, …) is
/// left to the pass's serial resolve.
/// Its clamp counts are held ([`metal_heap::holding_clamps`]) and counted
/// only when the pass publishes the answer ([`ParAnswer`]).
fn par_resolve(slot: &par::Planned) -> par::Outcome<ParAnswer> {
    let [i, generation] = slot.key;
    let read = if crate::descriptor::record_is_constant(slot.key) {
        crate::descriptor::view_with_at(true, i, generation, super::SlotFacts::read)
    } else {
        match crate::descriptor::try_table_view_with(i, generation, super::SlotFacts::read) {
            Ok(read) => read,
            Err(crate::descriptor::ViewsBusy) => return par::Outcome::Fallback,
        }
    };
    let Some((view, (sampled, facts))) = read else { return par::Outcome::Fallback };
    PINNED.set(false);
    let (resolved, clamps) = super::super::metal_heap::holding_clamps(|| pure_resolve(&view, facts.buffer, false));
    if PINNED.replace(false) { return par::Outcome::Fallback; }
    let Ok(Resolved { found, pool_memory, .. }) = resolved else { return par::Outcome::Fallback };
    par::Outcome::Answer(ParAnswer {
        answer: prep2::Prepared {
            key: slot.key, entry: [found.entry.gpu_va, found.entry.texture_view_id, found.entry.metadata],
            va: found.va, bytes: found.bytes, pool_memory, retires: slot.retires,
            table: facts.table, sampled,
        },
        clamps,
    })
}

/// W12-189 `VICTORY_METAL_HEAPS_LOCK_DIET`: one slot of the helper's next
/// hold, resolved on the helper with no heaps lock ([`diet::Prefetch::fill`]),
/// as a W12-70 worker resolves it: a live constant or table record whose
/// stamp does not hold, with `section_retires` read before the resolve.
/// `None`: left to the pass under the lock.
fn diet_resolve(backend: &MetalBackend, &(title, index, handle): &SlotRequest) -> Option<ParAnswer> {
    if index >= title.count() { return None; }
    let key = crate::descriptor::record_key(handle).filter(|&key| crate::descriptor::record_is_live(key)
        && (crate::descriptor::record_is_constant(key) || crate::descriptor::record_is_table(key)))?;
    if title.metal_slots.get().is_some_and(|cache| backend.slot_holds(cache, index, key)) { return None; }
    let ptr = std::ptr::from_ref(title) as usize;
    let retires = victory_metal::pool::section_retires();
    if pool_wr::mode() == pool_wr::Mode::On
        && pool_wr::takes_key(key)
        && pool_wr::table().lookup(key).is_ok_and(|a| a.retires == retires)
    {
        return None;
    }
    match par_resolve(&par::Planned { ptr, index, key, retires }) {
        par::Outcome::Answer(answer) => Some(answer),
        par::Outcome::Fallback => None,
    }
}

/// A worker's answer, with the clamp counts its resolve held back.
#[derive(Clone, Copy)]
pub(super) struct ParAnswer {
    answer: prep2::Prepared,
    clamps: super::super::metal_heap::Clamps,
}

/// The pass's answer a prepared one stands for.
fn prepared_pure(answer: &prep2::Prepared) -> pure::Pure {
    let [gpu_va, texture_view_id, metadata] = answer.entry;
    pure::Pure { entry: DescriptorEntry { gpu_va, texture_view_id, metadata }, va: answer.va, bytes: answer.bytes }
}

/// A ready prepared answer met the pass's own (`own`: entry, pool memory,
/// table entry and sampled alias address; none when the pass took no pool
/// answer): `1` verifying, or `shadow`. A difference is counted and, once,
/// logged.
fn prep_compared(mode: prep2::Mode, verify: bool, index: u32, answer: &prep2::Prepared,
    own: Option<(pure::Pure, SlotMemory, (u64, u32), Option<u64>)>) {
    use prep2::Count;
    let (compared, differed) = match mode {
        prep2::Mode::On if verify => (Count::Verified, Count::VerifyMismatch),
        prep2::Mode::Shadow => (Count::ShadowCompared, Count::ShadowMismatch),
        _ => return,
    };
    prep2::count(compared, 1);
    let prepared = (prepared_pure(answer), answer.pool_memory, answer.table, answer.sampled);
    if own == Some(prepared) { return; }
    prep2::count(differed, 1);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!(slot = index, ?mode, prepared = ?prepared, own = ?own,
        "Metal: an answer prepared at Close differs from the pure pass's own (first; VICTORY_METAL_RECORD_PREP2)"));
}

/// E6 (`VICTORY_METAL_POOL_WRITE_RESOLVE`): compares a key-table answer against
/// the pure pass's fresh resolution (`1` verifying every `VERIFY_EVERY`, or `shadow`).
fn pwr_compared(mode: pool_wr::Mode, verify: bool, index: u32, answer: &prep2::Prepared,
    own: Option<pool_wr::CompareFields>) {
    if !pool_wr::compare_answer(mode, verify, answer, own) { return; }
    let prepared = pool_wr::CompareFields::from_prepared(answer);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!(slot = index, ?mode, prepared = ?prepared, own = ?own,
        "Metal: key-table answer differs from pure pass resolution (first; VICTORY_METAL_POOL_WRITE_RESOLVE)"));
}

/// `VICTORY_METAL_PURE_SLOT_FAST_GEN=1`: whether the pool rewrite fast
/// path of [`MetalBackend::pure_write`] and the inline publication after it
/// would leave slot `index` as it stands, but for its stamps' revisions:
/// the slot holds `found`'s entry, its indexes and view table words are
/// this answer's ([`pure::pool_slot_indexed`]) and its stamps already
/// stand for it (`SlotStamp::keep_pool_publications`). Then that path's
/// writes are all no-ops (its stamp withdrawal and publication aside), so
/// the caller skips it and the publication: the stamps stand as they would
/// after both, and a reader's kept token (`SlotStamp::holds_scoped`) stays
/// good. The caller holds the heaps lock and makes sure `index < heap.count`.
#[allow(clippy::too_many_arguments)] // the slot, its record, and the answer
fn pure_kept(heap: &MetalHeap, index: u32, key: [u32; 2], table: impl FnOnce() -> (u64, u32),
    sampled_address: Option<u64>, found: &pure::Pure, pool_memory: SlotMemory, slot_index: Index) -> bool {
    if !slot_index.guest_pool() || sampled_address.is_some() { return false; }
    if super::super::metal_ordinary_flat_v5::on()
        && heap.slot_meta.is_enabled()
        && !heap.slot_meta.is_clean_pool(index)
    {
        return false;
    }
    // SAFETY: a title slot of this heap (`index < heap.count`); all CPU
    // writes to it hold the heaps lock, which the caller holds.
    if unsafe { heap.entries.add(index as usize).read() } != found.entry { return false; }
    pure::pool_slot_indexed(&heap.pool_ranges, &heap.pool_marked, heap.tables.as_ref().map(|tables| &tables.tables),
        index, key, (found.va, found.bytes), table)
        && crate::descriptor::SlotStampRef::keep_pool_publications(heap.freshness.stamp(index), heap.freshness.shadow_stamp(index),
            key, found.va, found.bytes, pool_memory)
}

/// The parts of `heap` that slot `index`'s pool rewrite reads and writes
/// (`metal_pure_write_fast`). The caller makes sure `index < heap.count`.
fn pool_parts(heap: &mut MetalHeap, index: u32) -> write_fast::Parts<'_> {
    let flat_v5_clean = (super::super::metal_ordinary_flat_v5::on() && heap.slot_meta.is_enabled())
        .then(|| heap.slot_meta.is_clean_pool(index));
    let MetalHeap { pool_ranges, pool_marked, tables, entries, freshness, facts, .. } = heap;
    // W12-236: the rewrite may write the entry.
    facts.mark(index);
    // #5918: and withdraw the stamps (`write_fast::withdraw`), past the cache.
    freshness.mark_stale(index);
    write_fast::Parts {
        ranges: pool_ranges,
        marked: pool_marked,
        tables: tables.as_mut().map(|tables| &mut tables.tables),
        entry: entries.wrapping_add(index as usize),
        stamp: freshness.stamp(index),
        shadow: freshness.shadow_stamp(index),
        flat_v5_clean,
    }
}

impl MetalBackend {
    /// W12-70 rules 1 and 2, under the heaps lock the boundary holds: the
    /// slots of `requests` the workers resolve, each once (by heap and
    /// index), with its live record key and the `section_retires` read
    /// before any resolve; not a slot past its heap, one whose stamp holds,
    /// one a prepared answer covers (`prep`: the boundary takes those) or a
    /// placed record. Read only: the pass's loop checks each slot again.
    /// Fewer than [`par::MIN_BATCH`]: none dispatched.
    fn par_plan(&self, pool: &par::Pool, requests: &[SlotRequest], heaps: &crate::fx::Map<usize, MetalHeap>,
        prep: bool, pwr: bool) -> par::Answers<ParAnswer> {
        let retires = victory_metal::pool::section_retires();
        let epoch = self.heap_epoch.load(Ordering::Acquire);
        let pwr_table = pwr.then(pool_wr::table);
        let mut planned = crate::fx::Map::default();
        let mut plan = Vec::new();
        for &(title, index, handle) in requests {
            if index >= title.count() { continue; }
            let ptr = std::ptr::from_ref(title) as usize;
            let Some(key) = crate::descriptor::record_key(handle).filter(|&key| crate::descriptor::record_is_live(key)
                && (crate::descriptor::record_is_constant(key) || crate::descriptor::record_is_table(key))) else { continue };
            if !heaps.get(&ptr).is_some_and(|heap| index < heap.count) { continue; }
            if let Some(cache) = title.metal_slots.get()
                && (self.slot_holds(cache, index, key)
                    || (prep && cache.prep_cell(index).is_some_and(|cell| cell.read(key).is_ok())))
            {
                continue;
            }
            if let Some(table) = pwr_table
                && pool_wr::takes_key(key)
                && table.lookup(key).is_ok_and(|a| a.retires == retires)
            {
                continue;
            }
            if planned.insert((ptr, index), ()).is_none() {
                plan.push(par::Planned { ptr, index, key, retires });
            }
        }
        if plan.len() < par::MIN_BATCH { return par::Answers::small(); }
        let outcomes = par::resolve_sharded(pool, &plan, par::CHUNK, par_resolve);
        par::Answers::new(plan.iter().map(|slot| (slot.ptr, slot.index)), outcomes, epoch)
    }

    /// One slot of [`cbv_write_through`]: the record at `at`, if `scope`
    /// offers it (`cbv_wt::offer`), resolved with no lock the submit thread
    /// takes but a table record's views lock, asked for without waiting
    /// (`descriptor::try_table_view_with`; busy: left to the boundary), and
    /// its answer left in the slot's cell, unless its stamp holds, the cell
    /// already holds its record, or it is no pool alias buffer slot. The
    /// answer the cell holds for the record now (none when its stamp holds),
    /// for `VICTORY_METAL_STAMP_CARRY`.
    fn cbv_wt_slot(&self, cache: &super::MetalSlotCache, scope: cbv_wt::Scope, index: u32, at: u64,
        tally: &mut cbv_wt::Tally) -> Option<prep2::Prepared> {
        use cbv_wt::{Count, Offer};
        tally.add(Count::Offered);
        let Some((key, offer)) = crate::descriptor::record_key(at).map(|key| (key, cbv_wt::offer(scope, key)))
            .filter(|&(_, offer)| offer != Offer::No) else {
            tally.add(Count::NotConstant);
            return None;
        };
        if offer == Offer::Table { tally.add(Count::TableOffered); }
        // Read before resolving: a section retiring after moves it.
        let retires = victory_metal::pool::section_retires();
        let Some(cell) = cache.prep_cell_made(index) else {
            tally.add(Count::NoCell);
            return None;
        };
        if cell.holds(key, retires) {
            tally.add(Count::Same);
            return if self.slot_holds(cache, index, key) { None } else { cell.read(key).ok() };
        }
        if self.slot_holds(cache, index, key) {
            tally.add(Count::Held);
            return None;
        }
        let [i, generation] = key;
        let read = match offer {
            // A constant record is decoded from its words: no views lock.
            Offer::Constant => crate::descriptor::view_with_at(true, i, generation, super::SlotFacts::read),
            Offer::Table => match crate::descriptor::try_table_view_with(i, generation, super::SlotFacts::read) {
                Ok(read) => read,
                Err(crate::descriptor::ViewsBusy) => {
                    tally.add(Count::ViewsBusy);
                    return None;
                }
            },
            Offer::No => None,
        };
        let Some((view, (sampled, facts))) = read.filter(|(view, (_, facts))| cbv_wt::takes_view(offer, view, facts.buffer)) else {
            tally.add(Count::NotConstant);
            return None;
        };
        let mut pool_memory = None;
        let found = cbv_wt::resolve_offered_entry(
            &view,
            facts.buffer,
            |va, bytes| {
                let (gpu, before) = wt_pool_gpu(va, bytes, retires, tally)?;
                pool_memory = Some(before);
                Ok(gpu)
            },
            |va, bytes, gpu| {
                super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(va, Some(bytes), gpu);
            },
        );
        let (Ok(found), Some(pool_memory)) = (found, pool_memory) else { return None };
        let answer = prep2::Prepared {
            key, entry: [found.entry.gpu_va, found.entry.texture_view_id, found.entry.metadata],
            va: found.va, bytes: found.bytes, pool_memory, retires,
            table: facts.table, sampled,
        };
        tally.add(if cell.write(&answer) { Count::Prepared } else { Count::Busy });
        Some(answer)
    }

    /// W12-58 `VICTORY_METAL_STAMP_CARRY=1`, on the title's thread after
    /// [`cbv_write_through`] resolved `answers` (slot, record handle,
    /// answer): under a `try_lock` of the heaps lock (busy: all left to the
    /// boundary), each slot whose record is still the one resolved and
    /// whose entry, pool range, pool set and view table already are its
    /// answer's (`cbv_wt::carry`: no section began retiring and the range
    /// was not remapped since it resolved) is written by the pass's own
    /// [`Self::pure_write`] (its pool fast path: the pool index takes the
    /// new record, every other write is a no-op, the entry the GPU reads
    /// included) and published with the Pool stamp the boundary would
    /// publish for it. A title write of yet another record after this
    /// withdraws that stamp (`note_title_write`) or misses its key, as for
    /// any publication; the boundary's writers and retirement hold the
    /// same lock.
    fn cbv_wt_carry(&self, title: &crate::descriptor::Heap, answers: &[(u32, u64, prep2::Prepared)], tally: &mut cbv_wt::Tally) {
        use cbv_wt::{Carry, Count, Held};
        let Some(mut state) = super::heaps_lock::try_lock_heaps(&self.heaps, super::HeapsSite::Other) else {
            tally.add_n(Count::CarryBusy, answers.len() as u64);
            return;
        };
        let ptr = std::ptr::from_ref(title) as usize;
        let MetalHeaps { heaps, encoded } = &mut *state;
        let Some(heap) = heaps.get_mut(&ptr) else {
            tally.add_n(Count::CarryNotPool, answers.len() as u64);
            return;
        };
        // Under the heaps lock, which retirement takes.
        let retires = victory_metal::pool::section_retires();
        let slot_index = pure::index();
        let mut unused = pure::FastWriteTotals::default();
        for &(index, at, answer) in answers {
            if index >= heap.count || index >= title.count() {
                tally.add(Count::CarryNotPool);
                continue;
            }
            if crate::descriptor::record_key(at) != Some(answer.key) || !crate::descriptor::record_is_live(answer.key) {
                tally.add(Count::CarryMoved);
                continue;
            }
            // Written for this record since (the boundary, W1 or the helper).
            if self.slot_holds(&heap.freshness, index, answer.key) { continue; }
            // SAFETY: a title slot of this heap (`index < heap.count`); all
            // CPU writes to it hold the heaps lock, held here.
            let entry = unsafe { heap.entries.add(index as usize).read() };
            let held = Held {
                entry: [entry.gpu_va, entry.texture_view_id, entry.metadata],
                pool_range: heap.pool_ranges.get(index),
                pool_marked: heap.pool_marked.contains(index),
                table: heap.tables.as_ref().map(|tables| tables.tables.get(index)),
            };
            let verdict = cbv_wt::carry(&answer, held, retires, SlotMemory::for_pool_range);
            // W12-238 shadow: the write-through cell against this heap.
            super::heap_wt::shadow_compare(heap, index, &answer, verdict != Carry::NotPool && verdict != Carry::Differs);
            match verdict {
                Carry::Carried => {}
                Carry::Differs => { tally.add(Count::CarryDiffers); continue; }
                Carry::NotPool => { tally.add(Count::CarryNotPool); continue; }
                Carry::Stale => { tally.add(Count::CarryStale); continue; }
            }
            let found = prepared_pure(&answer);
            self.pure_write(heap, encoded, index, answer.key, || answer.table, None, found, false, slot_index, true,
                &mut unused, None);
            // Pool stamps hold by record, range and remaps (as the boundary publishes them).
            heap.freshness.publish(index, answer.key, 1, None, SlotScope::Pool(found.va, found.bytes, answer.pool_memory));
            tally.add(Count::Carried);
        }
    }

    /// W12-39 at the boundary's pending drain (`hs_pending`), under the
    /// heaps lock (inline constant records only, in either scope: a table
    /// record's answer is taken by the deferred pure pass, as a
    /// `VICTORY_METAL_RECORD_PREP2` answer): pending slot `index` of `title` (record `key`) is
    /// written from the answer its title thread left
    /// ([`cbv_write_through`]) if it still stands ([`prepared_answer`]),
    /// by the pass's own [`Self::pure_write`], and published with the same
    /// Pool stamp, in place of the general path's write. One taken answer
    /// in `cbv_wt::VERIFY_EVERY` is resolved again first; a difference
    /// leaves the slot to the general path. Whether the slot was taken.
    pub(super) fn cbv_wt_pending(&self, title: &crate::descriptor::Heap, heap: &mut MetalHeap, encoded: &mut HeapViews,
        index: u32, key: [u32; 2]) -> bool {
        use cbv_wt::Count;
        use super::super::metal_hs_pending_fast::{self as hpf, Route};
        if index >= heap.count || index >= title.count() { return false; }
        let constant = crate::descriptor::record_is_constant(key);
        // W12-167: live table records too (`VICTORY_METAL_HS_PENDING_FAST`).
        let route = hpf::route(hpf::mode(), constant, crate::descriptor::record_is_table(key), || {
            let live = crate::descriptor::record_is_live(key);
            if !live { hpf::count(hpf::Count::Dead, 1); }
            live
        });
        if route == Route::General { return false; }
        if constant {
            cbv_wt::count(Count::PendLooked, 1);
        } else {
            hpf::count(hpf::Count::Looked, 1);
        }
        let Some(answer) = prepared_answer(title, index, key, false) else { return false };
        if !constant {
            hpf::count(hpf::Count::Ready, 1);
        }
        if route == Route::Compare {
            hpf::count(hpf::Count::Compared, 1);
            let (own, pinned) = Self::pure_own_answer(key);
            let prepared = (prepared_pure(&answer), answer.pool_memory, answer.table, answer.sampled);
            if pinned || own != Some(prepared) {
                hpf::mismatch(index, key, &prepared, &(own, pinned));
            }
            return false;
        }
        if cbv_wt::verify_due() {
            cbv_wt::count(Count::PendVerified, 1);
            let (own, pinned) = Self::pure_own_answer(key);
            let prepared = (prepared_pure(&answer), answer.pool_memory, answer.table, answer.sampled);
            if pinned || own != Some(prepared) {
                cbv_wt::count(Count::PendVerifyMismatch, 1);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(slot = index, prepared = ?prepared, own = ?own, pinned,
                    "Metal: an answer prepared when the title wrote a CBV differs from the pure pass's own (first; VICTORY_METAL_CBV_WRITE_THROUGH)"));
                return false;
            }
        }
        let found = prepared_pure(&answer);
        let mut unused = pure::FastWriteTotals::default();
        self.pure_write(heap, encoded, index, key, || answer.table, answer.sampled, found, false, pure::index(), true,
            &mut unused, None);
        // Pool stamps hold by record, range and remaps (as W1 publishes them).
        heap.freshness.publish(index, key, 1, None, SlotScope::Pool(found.va, found.bytes, answer.pool_memory));
        if constant {
            cbv_wt::count(Count::PendTaken, 1);
        } else {
            hpf::count(hpf::Count::Taken, 1);
        }
        true
    }

    /// W12-188 (`VICTORY_METAL_HS_PENDING_V2`): the pending drain's state
    /// for one boundary, `None` when the lever is off or the pure pass is
    /// not active (nothing is read then).
    pub(super) fn pending_v2_begin(&self) -> Option<PendingV2> {
        let mode = hpv2::drain_mode(hpv2::mode(), pure::mode() == Mode::Active);
        if mode == hpv2::Mode::Off { return None; }
        let lean = pure::lean() == Lean::On;
        let slot_index = pure::index();
        Some(PendingV2 {
            mode,
            lean,
            run: lean.then(|| LeanRun::new(slot_index)),
            slot_index,
            pin_shadow: super::super::metal_direct_pin::setting() == super::super::metal_direct_pin::Pin::Shadow,
            refused: std::collections::HashMap::new(),
            taken: Vec::new(),
            fast: pure::FastWriteTotals::default(),
            tally: hpv2::Tally::default(),
        })
    }

    /// W12-188: pending slot `index` of `title` (heap `ptr`), whose record
    /// the general path would write from `record`, under the heaps lock.
    /// Its record is resolved (into `record`, which the general path then
    /// reuses) and answered by the pass's own resolve; a pool answer is
    /// written by [`Self::pure_write`] and published with its Pool stamp,
    /// as the pass writes a plan slot (`1`), or kept to compare with the
    /// general path's write (`shadow`). A slot whose view-same entry the
    /// general path would take by its key is left to it unread.
    pub(super) fn pending_v2_slot(&self, v2: &mut PendingV2, title: &crate::descriptor::Heap, heap: &mut MetalHeap,
        encoded: &mut HeapViews, ptr: usize, index: u32, record: &SlotRecord) -> PendingV2Slot {
        use hpv2::{Count, Decision, Kind, Outcome};
        let Some(key) = record.key else { return PendingV2Slot::General };
        if index >= heap.count || index >= title.count() { return PendingV2Slot::General; }
        if heap.view_same.get(index).is_some_and(|cached| cached.key == key
            && super::effective_guard_kind(cached.guard, heap, index) != super::super::metal_view_same::GuardKind::BufferPool)
        {
            return PendingV2Slot::General;
        }
        let kind = Kind::of(crate::descriptor::record_is_constant(key), crate::descriptor::record_is_table(key));
        // Count every examined slot before the refused-key short-circuit so
        // `looked_*` accounts for cached refusals as well as fresh probes.
        v2.tally.looked(kind);
        if let Some(&why) = v2.refused.get(&key) {
            v2.tally.refused(why);
            return PendingV2Slot::General;
        }
        let resolved = crate::descriptor::record_is_live(key).then(|| record.resolve()).flatten();
        let Some((view, sampled)) = resolved else {
            v2.tally.add(Count::NoView);
            return PendingV2Slot::General;
        };
        let generation = title_memory_generation();
        PINNED.set(false);
        RANGE_MOVED.set(false);
        let answer = match v2.run.as_mut() {
            Some(run) => lean_resolve(run, view, record.facts().buffer, false),
            None => pure_resolve(view, record.facts().buffer, false),
        };
        let pinned = PINNED.replace(false);
        let range_moved = RANGE_MOVED.replace(false);
        LAST_DIRECT.set(None);
        let Resolved { found, pool_memory, .. } = match answer {
            Ok(answer) => answer,
            Err(why) => {
                v2.tally.refused(why);
                // A view's shape refuses it whatever the memory: not asked again this drain.
                if matches!(why, Fallback::NotBuffer | Fallback::Typed | Fallback::Empty) { v2.refused.insert(key, why); }
                return if why == Fallback::Moved && range_moved { PendingV2Slot::Moved } else { PendingV2Slot::General };
            }
        };
        let outcome = if pinned { Outcome::Pinned } else { Outcome::Pool };
        match hpv2::decide(v2.mode, outcome, v2.pin_shadow) {
            Decision::General => {
                v2.tally.add(Count::PinShadow);
                PendingV2Slot::General
            }
            Decision::Compare => PendingV2Slot::Compare(PendingV2Compare {
                entry: found.entry, va: found.va, bytes: found.bytes, pool_memory, pinned, generation,
            }),
            Decision::Take => {
                let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
                if uav {
                    super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(
                        found.va,
                        Some(found.bytes),
                        found.entry.gpu_va,
                    );
                }
                if pinned {
                    super::super::metal_dual_name::note_pin(found.va, found.bytes, uav);
                }
                let (table, sampled) = (record.facts().table, *sampled);
                self.pure_write(heap, encoded, index, key, || table, sampled, found, v2.lean, v2.slot_index, true,
                    &mut v2.fast, None);
                // Pool stamps hold by record, range and remaps (as the pass publishes them).
                heap.freshness.publish(index, key, 1, None, SlotScope::Pool(found.va, found.bytes, pool_memory));
                // The general path's view-same entry described the slot's last write, not this one.
                heap.view_same.clear(index);
                v2.taken.push((ptr, index));
                v2.tally.taken(kind, pinned);
                PendingV2Slot::Taken
            }
        }
    }

    /// W12-188 `shadow`: after the general path wrote slot `index`, its
    /// entry is compared with the pass's answer computed before.
    pub(super) fn pending_v2_compare(v2: &mut PendingV2, heap: &MetalHeap, index: u32, key: Option<[u32; 2]>, answer: PendingV2Compare) {
        use hpv2::Count;
        v2.tally.add(Count::Compared);
        let written = super::entry_now(heap, index);
        if written == Some(answer.entry) { return; }
        if answer.pinned {
            v2.tally.add(Count::PinnedDiffers);
        } else if title_memory_generation() != answer.generation
            || SlotMemory::for_pool_range(answer.va, answer.bytes) != answer.pool_memory
        {
            v2.tally.add(Count::Moved);
        } else {
            v2.tally.add(Count::Mismatch);
            hpv2::mismatch(index, key.unwrap_or_default(), &answer, &written);
        }
    }

    /// W12-188: after the drain. If the heap epoch moved since `epoch`
    /// (read before it), the stamps it published are withdrawn, as the
    /// pass withdraws its inline ones (`finish_pure`); counts are added.
    pub(super) fn pending_v2_finish(&self, mut v2: PendingV2, state: &MetalHeaps, epoch: u64) {
        if self.heap_epoch.load(Ordering::Acquire) != epoch {
            for &(ptr, index) in &v2.taken {
                if let Some(heap) = state.heaps.get(&ptr) { heap.freshness.invalidate(index); }
            }
        }
        v2.tally.flush();
    }

    /// The pass's own answer for record `key` (entry, pool memory, table
    /// entry, sampled alias address; none when it takes no pool answer), and
    /// whether resolving it pinned a Direct page: what a prepared answer is
    /// compared with at the pending drain.
    fn pure_own_answer(key: [u32; 2]) -> (Option<(pure::Pure, SlotMemory, (u64, u32), Option<u64>)>, bool) {
        let record = SlotRecord::with_mode(Some(key), true);
        PINNED.set(false);
        let own = record.resolve().and_then(|(view, sampled)| {
            pure_resolve(view, record.facts().buffer, false).ok()
                .map(|own| (own.found, own.pool_memory, record.facts().table, *sampled))
        });
        let pinned = PINNED.replace(false);
        LAST_DIRECT.set(None);
        (own, pinned)
    }

    /// One slot of [`record_prep_close`]: resolved, and its cell written,
    /// unless its stamp holds, the cell already holds its record, or it is
    /// no pool alias buffer slot the pass would take.
    fn prep_slot(&self, title: &crate::descriptor::Heap, index: u32, handle: u64, run: &mut LeanRun,
        counts: &mut prep2::CloseCounts) {
        if title.samplers() || index >= title.count() {
            counts.not_pool += 1;
            return;
        }
        let Some(cache) = title.metal_slots.get() else {
            counts.not_pool += 1;
            return;
        };
        let Some(key) = crate::descriptor::record_key(handle).filter(|&key| crate::descriptor::record_is_live(key)) else {
            counts.not_pool += 1;
            return;
        };
        // Read before resolving: a section retiring after moves it.
        let retires = victory_metal::pool::section_retires();
        let Some(cell) = cache.prep_cell_made(index) else {
            counts.not_pool += 1;
            return;
        };
        if cell.holds(key, retires) {
            counts.same += 1;
            return;
        }
        if self.slot_holds(cache, index, key) {
            counts.held += 1;
            return;
        }
        let record = SlotRecord::new(Some(key));
        let Some((view, sampled)) = record.resolve() else {
            counts.not_pool += 1;
            return;
        };
        PINNED.set(false);
        let resolved = lean_resolve(run, view, record.facts().buffer, false);
        // A pinned Direct answer is another GPU name of the page: the pass's alone.
        if PINNED.replace(false) {
            counts.not_pool += 1;
            return;
        }
        let Ok(Resolved { found, pool_memory, .. }) = resolved else {
            counts.not_pool += 1;
            return;
        };
        if matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
            super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(
                found.va,
                Some(found.bytes),
                found.entry.gpu_va,
            );
        }
        let answer = prep2::Prepared {
            key, entry: [found.entry.gpu_va, found.entry.texture_view_id, found.entry.metadata],
            va: found.va, bytes: found.bytes, pool_memory, retires,
            table: record.facts().table, sampled: *sampled,
        };
        if cell.write(&answer) { counts.prepared += 1 } else { counts.busy += 1 }
    }

    /// Whether the refresh-ahead helper must leave slot `index` of `title`
    /// (descriptor `handle`) to this pass: `pure::owner` with the slot's
    /// stamp scope and the pass's own question for its view. Off or shadow:
    /// false, with nothing read.
    pub(super) fn pure_owns(&self, title: &crate::descriptor::Heap, index: u32, handle: u64) -> bool {
        pure::owner(pure::mode(),
            || title.metal_slots.get().and_then(|cache| cache.stamp(index)).is_some_and(crate::descriptor::SlotStampRef::is_pool),
            || {
                let Some(key) = crate::descriptor::record_key(handle).filter(|&key| crate::descriptor::record_is_live(key)) else {
                    return false;
                };
                let record = SlotRecord::new(Some(key));
                record.resolve().is_some_and(|(view, _)| Self::pure_entry_matches(view, record.facts().buffer))
            }) == pure::Owner::PurePass
    }

    pub(super) fn pure_owns_record(&self, title: &crate::descriptor::Heap, index: u32, record: &SlotRecord) -> bool {
        pure::owner(
            pure::mode(),
            || title.metal_slots.get().and_then(|cache| cache.stamp(index)).is_some_and(crate::descriptor::SlotStampRef::is_pool),
            || {
                record.key.is_some_and(crate::descriptor::record_is_live)
                    && record.resolve().is_some_and(|(view, _)| Self::pure_entry_matches(view, record.facts().buffer))
            },
        ) == pure::Owner::PurePass
    }

    pub(super) fn pure_entry_matches(view: &View, named: Option<(u64, u64)>) -> bool {
        pure::pure_entry_named(view, named, |va, bytes| pool_gpu(va, bytes, false).map(|(gpu, _, _)| gpu)).is_ok()
    }

    /// C1 (`VICTORY_METAL_REFRESH_AHEAD=pool`): the `metal-refresh-ahead`
    /// job for queued packet list `job`. Its buffer slots that are not
    /// fresh go, in batches of `BATCH` under the heaps lock, through this
    /// pass as the boundary runs it; the slots it writes are published with
    /// their pool stamps and marked as written ahead, so the boundary's pass
    /// finds them holding. A batch during which the heap epoch moved
    /// publishes nothing (as `finish_pure`): the boundary writes those again.
    /// Slots the pass leaves (not pool alias memory, pinned Direct) are the
    /// boundary's. Ordering is R1's (`metal_refresh_ahead` module doc): the
    /// heaps of `job` are read only until the submit thread takes it, and
    /// under the heaps lock it cannot get past this job's boundary.
    ///
    /// With `prepared` (`VICTORY_METAL_PREPARE_ORDINARY`), each batch's
    /// rest, after the heaps lock is let go, is described into it
    /// (`describe_rest`, here or on the describe worker with B-thread:
    /// `super::prepare_ordinary::Describer`); the batch is published once,
    /// after the last batch.
    pub(super) fn refresh_ahead_pool(&self, job: u64, slots: &[super::super::metal_refresh_ahead::AheadSlot],
        prepared: Option<&super::super::metal_refresh_ahead::Prepared>) {
        use super::super::metal_refresh_ahead::{self as ahead, Count};
        // PARREC=shadow is comparison-only: it never describes a prepared write.
        let prepared = prepared.filter(|_| ahead::mode().prepares());
        if pure::mode() != Mode::Active {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(
                "Metal: VICTORY_METAL_REFRESH_AHEAD=pool needs the active pure slot pass: nothing is written ahead"));
            return;
        }
        let mut describer = prepared.map(super::prepare_ordinary::Describer::new);
        let started = crate::clock_diet::start(true);
        let fixed_on = super::super::metal_pure_fixed_laps::enabled();
        let mut fixed_batch_entry = super::super::metal_pure_fixed_laps::start(fixed_on);
        let mut late = false;
        let mut wanted: Vec<SlotRequest> = Vec::new();
        // VICTORY_METAL_VIEW_CONST_FAST, read once for the whole loop.
        let const_fast = crate::descriptor::view_const_fast();
        for (heap_ptr, index, handle) in ahead::unique(slots) {
            if ahead::taken(job) {
                late = true;
                break;
            }
            let heap = crate::descriptor::heap(heap_ptr as crate::object::This);
            if index >= heap.count() { continue; }
            if self.fresh_slot_cache((heap, index, handle)).is_some() {
                ahead::count(Count::Fresh, 1);
                continue;
            }
            let Some([i, generation]) = crate::descriptor::record_key(handle) else { continue };
            let buffer = crate::descriptor::read_view_at_with(const_fast, i, generation, |view| ahead::is_buffer_view(view,
                |resource| crate::resource::is_buffer(resource as crate::object::This))) == Some(true);
            if buffer { wanted.push((heap, index, handle)); }
        }
        ahead::count(Count::PoolOffered, wanted.len() as u64);
        // The helper thread keeps its own page cache: entries hold by
        // their epochs, as the boundary's do.
        thread_local! {
            static PAGES: std::cell::RefCell<Option<Box<PurePageCache>>> = const { std::cell::RefCell::new(None) };
        }
        // VICTORY_METAL_PARREC=shadow: answers only, compared at the boundary.
        let shadow = ahead::mode() == ahead::Mode::PoolShadow;
        let refresh_fast = ahead::refresh_fast();
        // VICTORY_METAL_BRIDGE_DIET: one pool for the job (the rest writes
        // and descriptions included), else one per batch.
        let _job_pool = victory_metal::bridge_diet::job_pool();
        let mut holds = ahead::Holds::new(&wanted);
        // W12-189 VICTORY_METAL_HEAPS_LOCK_DIET: the next hold's answers,
        // resolved before each try for the lock (not with PARREC=shadow,
        // which writes nothing).
        let diet_mode = if shadow { diet::Mode::Off } else { diet::mode() };
        let mut prefetch = (diet_mode != diet::Mode::Off).then(|| diet::Prefetch::new(diet_mode == diet::Mode::Shadow));
        while !holds.done() {
            if late || super::super::metal_shutdown::requested() { break; }
            holds.before_yield();
            let yielded = ahead::yield_to_submit(job);
            // The submit thread may have taken the list while we yielded.
            // Avoid entering a Metal pool or waiting on its heaps after that.
            if refresh_fast && ahead::taken(job) {
                late = true;
                break;
            }
            let _pool = victory_metal::bridge_diet::batch_pool();
            if let Some(prefetch) = prefetch.as_mut() {
                prefetch.fill(holds.upcoming(diet::WINDOW), self.heap_epoch.load(Ordering::Acquire),
                    |&(title, index, _)| Some((std::ptr::from_ref(title) as usize, index)),
                    |request| diet_resolve(self, request));
            }
            let waited = crate::clock_diet::start(true);
            let fixed_heaps_lock = super::super::metal_pure_fixed_laps::start(fixed_on);
            // VICTORY_METAL_HEAPS_SUBMIT_PRIORITY=1: never blocks; a batch
            // it gives up on is the submit thread's, as a late one is.
            let (state, saw_submit) = ahead::lock_for_batch(job, yielded,
                || super::heaps_lock::try_lock_ahead(&self.heaps),
                || super::heaps_lock::lock(&self.heaps, super::HeapsSite::RefreshAhead));
            let fixed_heaps_lock_wait_ns = super::super::metal_pure_fixed_laps::elapsed_ns(fixed_heaps_lock);
            ahead::count_since(Count::AheadWaitNs, waited);
            let saw_submit = ahead::contended(yielded, saw_submit);
            let Some(mut state) = state else {
                // The batch it gave up on is the submit thread's.
                holds.skip(saw_submit);
                late = ahead::taken(job);
                fixed_batch_entry = super::super::metal_pure_fixed_laps::start(fixed_on);
                continue;
            };
            let held = ahead::hold_start();
            // Under the heaps lock the submit thread cannot get past these
            // packets' boundary refresh, so their heaps stay alive.
            if ahead::taken(job) {
                late = true;
                ahead::release(state, held, saw_submit);
                break;
            }
            // Sized before the yield, or with REFRESH_YIELD now, under the
            // lock: a wait seen while yielding or locking shrinks this very hold.
            let batch = holds.take(saw_submit);
            let describing = describer.as_ref().is_some_and(super::prepare_ordinary::Describer::describing);
            // VICTORY_METAL_AHEAD_DEMAND_YIELD (or DEFERRED_ORDINARY_V3): the hold ends before its next
            // slot once the submit thread waits; the rest go back.
            let demand = ahead::hold_cuts();
            let served = std::cell::Cell::new(0);
            let requests = ahead::DemandCut::new(batch, &served, demand, ahead::submit_waiting_now);
            if shadow {
                ahead::count(Count::Batches, 1);
                if !demand { ahead::note_held_slots(batch.len()); }
                // VICTORY_METAL_PARREC=shadow: the same pass, computing only.
                let fixed_pre_ns = super::super::metal_pure_fixed_laps::elapsed_ns(fixed_batch_entry);
                let pass = PAGES.with_borrow_mut(|pages|
                    self.pure_pass(requests, &mut state, Mode::Shadow, None, false, describing, pages, None));
                let fixed_pure_ret = super::super::metal_pure_fixed_laps::start(fixed_on);
                if demand {
                    ahead::note_held_slots(served.get());
                    ahead::give_back_unserved(&mut holds, batch.len(), served.get());
                }
                ahead::release(state, held, saw_submit);
                ahead::predict(pass.expected.into_iter().map(|(ptr, index, key, entry, generation)| {
                    (ptr, index, ahead::Predicted { key, entry: [entry.gpu_va, entry.texture_view_id, entry.metadata], generation, job })
                }));
                if fixed_on {
                    let post_ns = super::super::metal_pure_fixed_laps::elapsed_ns(fixed_pure_ret);
                    super::super::metal_pure_fixed_laps::record_ahead_caller(fixed_pre_ns, post_ns, fixed_heaps_lock_wait_ns);
                    fixed_batch_entry = super::super::metal_pure_fixed_laps::start(true);
                }
                continue;
            }
            ahead::count(Count::Batches, 1);
            if !demand { ahead::note_held_slots(batch.len()); }
            let fixed_pre_ns = super::super::metal_pure_fixed_laps::elapsed_ns(fixed_batch_entry);
            let mut pass = PAGES.with_borrow_mut(|pages|
                self.pure_pass(requests, &mut state, Mode::Active, None, false, describing, pages, prefetch.as_mut()));
            let fixed_pure_ret = super::super::metal_pure_fixed_laps::start(fixed_on);
            if demand {
                ahead::note_held_slots(served.get());
                ahead::give_back_unserved(&mut holds, batch.len(), served.get());
            }
            // PURE_WRITE_FAST slots published their stamps inline; they are
            // kept or dropped with the batch, as `finish_pure` does.
            let written = (pass.publish.len() + pass.inline_published.len()) as u64;
            ahead::count(Count::PoolWritten, written);
            ahead::count(Count::EntriesChanged, pass.totals.written);
            ahead::count(Count::PoolRest, pass.rest.len() as u64);
            if pass.epoch == self.heap_epoch.load(Ordering::Acquire) {
                ahead::count(Count::PoolPublished, written);
                for (heap, index, (key, memory, scope)) in pass.publish.drain(..) {
                    let cache = &state.heaps[&heap].freshness;
                    cache.publish(index, key, pass.epoch, memory, scope);
                    cache.mark_ahead(index);
                }
                for (heap, index) in pass.inline_published.drain(..) {
                    state.heaps[&heap].freshness.mark_ahead(index);
                }
            } else {
                ahead::count(Count::PoolEpochDropped, written);
                for (heap, index) in pass.inline_published.drain(..) {
                    state.heaps[&heap].freshness.invalidate(index);
                }
            }
            ahead::release(state, held, saw_submit);
            // VICTORY_METAL_AHEAD_REST_WRITE: the rest's Direct and typed
            // candidates, buffer entries only, in holds of their own; the
            // slots written leave the rest that is described.
            if !pass.ahead_rest.is_empty() {
                let rest = self.write_rest_ahead(job, &pass.ahead_rest);
                late |= rest.late;
                if !rest.published.is_empty() {
                    pass.rest.retain(|&((title, index, _), _)| !rest.published.contains(&(std::ptr::from_ref(title) as usize, index)));
                }
            }
            // Off the heaps lock: the rest's descriptions.
            if let Some(describer) = &mut describer { describer.rest(job, std::mem::take(&mut pass.rest)); }
            if fixed_on {
                let post_ns = super::super::metal_pure_fixed_laps::elapsed_ns(fixed_pure_ret);
                super::super::metal_pure_fixed_laps::record_ahead_caller(fixed_pre_ns, post_ns, fixed_heaps_lock_wait_ns);
                fixed_batch_entry = super::super::metal_pure_fixed_laps::start(true);
            }
        }
        if let Some(describer) = describer { describer.finish(job); }
        ahead::count(Count::Late, u64::from(late));
        ahead::count_since(Count::AheadBusyNs, started);
    }

    /// Writes (active) or computes (shadow) the entries of the requests
    /// that are buffer views of pool alias memory; the rest, and in shadow
    /// all of them, are left in [`PurePass::rest`] in order. Hits are
    /// taken here, as the general path takes them (counted, nothing
    /// written); invalid destinations are the general path's to count.
    /// `boundary`: the submit thread's boundary; else the refresh-ahead
    /// helper's pool batch ([`Self::refresh_ahead_pool`]), which counts
    /// nothing of the pass's own and leaves pinned Direct slots to submission.
    /// `capture_rest`: the helper describes the rest afterwards
    /// (`describe_rest`), off the heaps lock: a rest slot it may describe
    /// carries the record (key, and facts if resolved) the pass read under
    /// that lock; any other carries none.
    /// `pure_pages`: the caller's own page cache (`VICTORY_METAL_PURE_PAGE_CACHE`).
    #[allow(clippy::too_many_arguments)]
    /// The boundary's pure pass (`metal::boundary_slots`):
    pub(super) fn pure_pass(
        &self,
        requests: impl Iterator<Item = SlotRequest>,
        state: &mut MetalHeaps,
        mode: Mode,
        mut profile: Option<&mut DeferredRefreshBatch>,
        boundary: bool,
        capture_rest: bool,
        pure_pages: &mut Option<Box<PurePageCache>>,
        mut prefetch: Option<&mut diet::Prefetch<ParAnswer>>,
    ) -> PurePass {
        let fixed_on = super::super::metal_pure_fixed_laps::enabled();
        let fixed_entry = super::super::metal_pure_fixed_laps::start(fixed_on);
        let started = crate::clock_diet::start(true);
        let active = mode == Mode::Active;
        // Read before any slot resolves, as the general path does.
        let memory = SlotMemory::now();
        let mut pass = PurePass {
            rest: Vec::new(), publish: Vec::new(), inline_published: Vec::new(), expected: Vec::new(),
            epoch: self.heap_epoch.load(Ordering::Acquire), totals: Totals::default(),
            pinned: Vec::new(), typed: Vec::new(), textures: Vec::new(), memory, ahead_rest: Vec::new(),
            moved_slots: super::super::metal_parallel_sync_heap::ShadowMovedSlots::default(),
        };
        let par_shadow = boundary
            && super::super::metal_parallel_sync_heap::mode()
                == super::super::metal_parallel_sync_heap::Mode::Shadow;
        let MetalHeaps { heaps, encoded } = state;
        let pin_setting = super::super::metal_direct_pin::setting();
        let pin_shadow = pin_setting == super::super::metal_direct_pin::Pin::Shadow;
        let mut fast_counts = pure::FastWriteTotals::default();
        // VICTORY_METAL_PURE_TYPED and VICTORY_METAL_PURE_TEXTURE: boundary
        // passes only; the refresh-ahead helper keeps to pool buffer slots,
        // and with VICTORY_METAL_TYPED_PURE_FAST to typed views of pool
        // sections too when it writes (`typed_fast::pass_mode`: not
        // VICTORY_METAL_PARREC=shadow's `Mode::Shadow`, which predicts none).
        // Without the fast switch the helper never reads PURE_TYPED, as before.
        let fast_typed = typed_fast::fast();
        let typed_mode = typed_fast::pass_mode(boundary, active, fast_typed, typed_fast::setting);
        let texture_mode = if boundary { super::super::metal_pure_texture::setting() } else { super::super::metal_pure_texture::Texture::Off };
        // VICTORY_METAL_PURE_TEX_FAST: the texture writes' ID filters (read once per pass).
        let tex_fast = texture_mode != super::super::metal_pure_texture::Texture::Off && super::super::metal_pure_texture::fast();
        // VICTORY_METAL_PURE_LEAN: on, the ledger (counting only) is kept
        // for W1 alone; on or shadow, a run answers slots of one page and section.
        let lean_pass = pure::lean();
        let ledger = boundary && (lean_pass != Lean::On || pure::ahead());
        let mut fixed_ledger_lock_ns = 0u64;
        let mut ledger_lock = ledger.then(|| {
            let t = super::super::metal_pure_fixed_laps::start(fixed_on);
            let guard = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            fixed_ledger_lock_ns = super::super::metal_pure_fixed_laps::elapsed_ns(t);
            guard
        });
        let mut written_slots = ledger_lock.as_deref_mut().map(|ledger| ledger.get_or_insert_with(Ledger::default));
        let index_mode = pure::index();
        let mut run = (lean_pass != Lean::Off).then(|| LeanRun::new(index_mode));
        let mut sampled = 0u64;
        let mut ahead = AheadTotals::default();
        // With the refresh-ahead helper on, its stamps meet the submit
        // thread here first: counted as its submit-time hits or stale ones,
        // as `refresh_slots_locked` counts them without the pass.
        use super::super::metal_refresh_ahead as refresh_ahead;
        let ahead_marks = boundary && refresh_ahead::enabled();
        // VICTORY_METAL_REFRESH_AHEAD=pool-verify: a sample of the slots the
        // helper wrote is recomputed here and compared.
        let verify = ahead_marks && refresh_ahead::mode() == refresh_ahead::Mode::PoolVerify;
        // VICTORY_METAL_AHEAD_REST_WRITE: at the boundary, the helper's rest
        // stamps are counted apart; in the helper's active pass, the rest it
        // may write is kept (`PurePass::ahead_rest`).
        let rest_marks = ahead_marks && refresh_ahead::rest_write();
        let rest_ahead = !boundary && active && refresh_ahead::rest_write();
        // VICTORY_METAL_PARREC=shadow: every pool slot written here is
        // compared with the helper's answer for it, if it had one.
        let mut parrec = (boundary && active).then(refresh_ahead::shadow_check).flatten();
        // VICTORY_METAL_POOL_DIRECT=count: the pass's resolve and write time per slot.
        let census = boundary && super::super::metal_direct_census::on();
        let mut timed = super::super::metal_direct_census::PureTimes::default();
        let pc_mode = if lean_pass == Lean::On {
            pure_pc::pure_page_cache_mode()
        } else {
            PurePageCacheMode::Off
        };
        let fast_direct_ok = pin_setting == super::super::metal_direct_pin::Pin::Off && !census;
        let mut pc_run = (pc_mode != PurePageCacheMode::Off).then(|| {
            let cache = pure_pages.get_or_insert_with(Box::default);
            PurePageRun::new(cache, fast_direct_ok)
        });
        // VICTORY_METAL_PENDING_STAMPS=shadow: the holds a pending write's
        // stamp would give here, checked against what the pass writes.
        let stamp_shadow = boundary && super::pending_stamps() == super::PendingStamps::Shadow;
        // VICTORY_METAL_RECORD_PREP2: answers the title's threads left at
        // Close. The boundary takes them; the refresh-ahead helper resolves
        // on its own (REFRESH_AHEAD=pool and RECORD_PREP2 do not stack).
        // VICTORY_METAL_CBV_WRITE_THROUGH: the answers the title's threads
        // left when they wrote the slots are taken as RECORD_PREP2's are.
        let prep_mode = if boundary { cbv_wt::boundary_prep_mode(prep2::mode(), cbv_wt::enabled()) } else { prep2::Mode::Off };
        let mut prep_seen = 0u64;
        let mut prep_used = 0u64;
        // E6 (`VICTORY_METAL_POOL_WRITE_RESOLVE`): boundary miss-reason counts by
        // record type (`count|shadow|1`) and key-table answer lookup (`shadow|1`).
        let pwr_mode = if boundary { pool_wr::mode() } else { pool_wr::Mode::Off };
        let mut miss_tally = (pwr_mode != pool_wr::Mode::Off).then(pool_wr::PureMissTally::default);
        let pwr_table = matches!(pwr_mode, pool_wr::Mode::Shadow | pool_wr::Mode::On).then(pool_wr::table);
        let mut pwr_used = 0u64;
        // VICTORY_METAL_PURE_BATCH_WRITE: consecutive requests for the same heap
        // share one scoped `&mut MetalHeap` borrow instead of looking up the heap
        // per slot (counted: `batch_heap_hits` against `batch_heap_lookups`).
        enum HeapAccess<'a> {
            Run(Option<&'a mut MetalHeap>, bool),
            Map(&'a mut crate::fx::Map<usize, MetalHeap>),
        }
        impl HeapAccess<'_> {
            fn get(&self, ptr: usize) -> Option<&MetalHeap> {
                match self {
                    Self::Run(h, _) => h.as_deref(),
                    Self::Map(m) => m.get(&ptr),
                }
            }
            fn get_mut(&mut self, ptr: usize, hits: &mut u64, lookups: &mut u64) -> Option<&mut MetalHeap> {
                match self {
                    Self::Run(h, used) => {
                        if *used { *hits += 1; } else { *used = true; *lookups += 1; }
                        h.as_deref_mut()
                    }
                    Self::Map(m) => m.get_mut(&ptr),
                }
            }
        }
        let batch = pure::batch_write();
        let fast_gen = crate::descriptor::pure_slot_fast_gen();
        let (mut heap_hits, mut heap_lookups) = (0u64, 0u64);
        // W12-172 VICTORY_METAL_PURE_WRITE_FAST (`metal_pure_write_fast`): pool
        // rewrites of the boundary's active pass in one step, or checked.
        let write_mode = if boundary && active { write_fast::mode() } else { write_fast::Mode::Off };
        let mut write_tally = write_fast::Tally::default();
        // The per-slot counters, added to their global counters once after the loop.
        let mut tally = pure::PassTally::default();
        // VICTORY_METAL_TYPED_PURE_FAST: the typed views this pass found,
        // and its counts (empty and unused with the switch off).
        let mut typed_views = TypedViews::default();
        let mut fast_tally = typed_fast::FastTally::default();
        // VICTORY_METAL_VIEW_CONST_FAST, read once for the whole pass.
        let const_fast = crate::descriptor::view_const_fast();
        // W12-70 VICTORY_METAL_PARALLEL_SUBMIT (`metal_par_submit`): the pool
        // buffer slots this boundary plans resolve on the workers first, while
        // this thread keeps the heaps lock; each answer is taken below only if
        // it still stands. Off (and with the census, a pin or a shadow
        // compare): the requests as given, untouched.
        let par_pool = (boundary && active && !census && pin_setting == super::super::metal_direct_pin::Pin::Off
            && lean_pass != Lean::Shadow && pc_mode != PurePageCacheMode::Shadow).then(par::global).flatten();
        // W12-149 VICTORY_METAL_DEFERRED_ORDINARY_V2: the boundary's requests
        // listed, so each slot hints those ahead (`Hints`); the same
        // requests, in the same order. The parallel plan reads the same list.
        let v2 = if boundary { ordinary_memo::mode_v2() } else { ordinary_memo::Mode::Off };
        let mut fixed_list_ns = 0u64;
        let mut fixed_par_plan_ns = 0u64;
        let (mut requests, mut par_answers) = if par_pool.is_none() && v2 == ordinary_memo::Mode::Off {
            (Source::Given(requests.peekable()), None)
        } else {
            let t_list = super::super::metal_pure_fixed_laps::start(fixed_on);
            let list = Hints::list(requests);
            fixed_list_ns = super::super::metal_pure_fixed_laps::elapsed_ns(t_list);
            let answers = par_pool.map(|pool| {
                let t_par = super::super::metal_pure_fixed_laps::start(fixed_on);
                let ans = self.par_plan(pool, &list, heaps, prep_mode != prep2::Mode::Off, pwr_mode == pool_wr::Mode::On);
                fixed_par_plan_ns = super::super::metal_pure_fixed_laps::elapsed_ns(t_par);
                ans
            });
            (Source::Listed(Hints::new(list, v2 != ordinary_memo::Mode::Off, v2 == ordinary_memo::Mode::Shadow)), answers)
        };
        // W12-137 VICTORY_METAL_DEFERRED_ORDINARY_FAST (`metal_ordinary_memo`):
        // the boundary's plain pool answers by record key, taken while they
        // stand. Off with the ledger, the census, a pin setting or a shadow
        // compare of the pass (each wants every slot resolved).
        let memo_mode = if boundary && active && !census && written_slots.is_none()
            && pin_setting == super::super::metal_direct_pin::Pin::Off
            && lean_pass != Lean::Shadow && pc_mode != PurePageCacheMode::Shadow
        {
            ordinary_memo::pass_mode()
        } else {
            ordinary_memo::Mode::Off
        };
        let mut fixed_memo_take_ns = 0u64;
        let mut memo = (memo_mode != ordinary_memo::Mode::Off).then(|| {
            let t_memo = super::super::metal_pure_fixed_laps::start(fixed_on);
            let m = ordinary_memo::take();
            fixed_memo_take_ns = super::super::metal_pure_fixed_laps::elapsed_ns(t_memo);
            m
        });
        // Shadow: the memo answer accepted for the slot being written, until
        // its fresh answer is compared; one the slot left uncompared (its
        // resolve fell back) counts as a mismatch.
        let mut kept_shadow: Option<(prep2::Prepared, u32)> = None;
        let mut fixed_reqs = 0u64;
        let fixed_loop_start = super::super::metal_pure_fixed_laps::start(fixed_on);
        while let Some(first) = requests.next() {
            let run_ptr = std::ptr::from_ref(first.0) as usize;
            let mut heap_access = if batch {
                HeapAccess::Run(heaps.get_mut(&run_ptr), false)
            } else {
                HeapAccess::Map(heaps)
            };
            let mut next_req = Some(first);
            while let Some(request) = next_req.take().or_else(|| {
                if batch {
                    requests.next_if(|r| std::ptr::from_ref(r.0) as usize == run_ptr)
                } else {
                    None
                }
            }) {
            if fixed_on { fixed_reqs += 1; }
            if let (Some(memo), Some((kept, at))) = (memo.as_mut(), kept_shadow.take()) { memo.compare_missing(&kept, at); }
            if let Some(prefetch) = prefetch.as_deref_mut() { prefetch.unmatched(); }
            if let Some((far_title, far_index, _)) = requests.ahead() {
                let far_ptr = std::ptr::from_ref(far_title) as usize;
                // A run's borrow holds its own heap only.
                if (!batch || far_ptr == run_ptr) && let Some(heap) = heap_access.get(far_ptr) { hint_heap_slot(heap, far_index); }
            }
            let (title, index, handle) = request;
            let mut shadow_hold = None;
            if index >= title.count() {
                pass.rest.push((request, None));
                continue;
            }
            let key = crate::descriptor::record_key(handle);
            let ptr = std::ptr::from_ref(title) as usize;
            if par_shadow {
                pass.moved_slots.clear_slot(ptr, index);
            }
            if let (Some(cache), Some(key)) = (title.metal_slots.get(), key) {
                let holds = self.slot_holds(cache, index, key);
                if ahead_marks && cache.stamp(index).is_some_and(crate::descriptor::SlotStampRef::take_ahead) {
                    let pool = !rest_marks || cache.stamp(index).is_some_and(crate::descriptor::SlotStampRef::is_pool);
                    let (count, rest, verifiable) = refresh_ahead::ahead_mark(holds, pool, rest_marks);
                    refresh_ahead::count(count, 1);
                    if let Some(rest) = rest { refresh_ahead::count(rest, 1); }
                    if holds && verify && verifiable && refresh_ahead::verify_due() {
                        // Typed slots the helper wrote (VICTORY_METAL_TYPED_PURE_FAST)
                        // are resolved again as it resolved them.
                        let mut retyped = |view: &View, named: Option<(u64, u64)>| {
                            let mut unused = pure::PassTally::default();
                            let again = self.typed_resolve(view, named, &mut unused);
                            unused.drain(|_, _| {});
                            again
                        };
                        let retyped = fast_typed.then_some(&mut retyped as &mut dyn FnMut(&View, Option<(u64, u64)>) -> Result<Resolved, Fallback>);
                        verify_ahead(heap_access.get(ptr), ptr, index, key, || self.slot_holds(cache, index, key), retyped);
                    }
                }
                if holds {
                    if let Some(profile) = &mut profile { profile.hit(DeferredKind::Ordinary); }
                    // A slot of the pass that held: and whether a stamp of the
                    // general path's kind over its range would not have. A slot
                    // written ahead (W1) is counted as such, once. With the
                    // refresh-ahead helper on, only while the pass's own stamp stands.
                    if let Some(written_slots) = written_slots.as_mut() {
                        let (seen, written) = written_slots.hit((ptr, index), key);
                        ahead.saw(seen);
                        if let Some((va, bytes, range)) = written
                            && (!ahead_marks || cache.stamp(index).is_some_and(crate::descriptor::SlotStampRef::is_pool))
                        {
                            pass.totals.hits += 1;
                            pass.totals.saved += u64::from(SlotMemory::for_range(va, bytes) != range);
                        }
                    }
                    continue;
                }
                if let Some(miss_tally) = miss_tally.as_mut() {
                    let why = cache.stamp(index).map_or(
                        refresh_ahead::StampMiss::Unpublished,
                        |stamp| stamp.miss_reason(key, || self.heap_epoch.load(Ordering::Acquire)),
                    );
                    miss_tally.note_miss(key, why);
                }
                if stamp_shadow {
                    shadow_hold = cache.shadow_stamp(index)
                        .filter(|stamp| stamp.holds_scoped(key, || self.heap_epoch.load(Ordering::Acquire)))
                        .map(|stamp| (key, stamp.scope_kind()));
                }
            }
            if active && let Some(written_slots) = written_slots.as_mut() { ahead.saw(written_slots.miss((ptr, index), key)); }
            let heap = heap_access.get_mut(ptr, &mut heap_hits, &mut heap_lookups);
            let Some(heap) = heap.filter(|heap| index < heap.count) else {
                pass.totals.fell_back(Fallback::NoHeap);
                // The key read here, for `describe_rest` (it reads no handle).
                let handoff = capture_rest.then(|| key.filter(|&key| crate::descriptor::record_is_live(key)).map(|key| SlotRecord::with_mode(Some(key), const_fast)))
                    .flatten();
                pass.rest.push((request, handoff));
                continue;
            };
            let Some(key) = key.filter(|&key| crate::descriptor::record_is_live(key)) else {
                pass.totals.fell_back(Fallback::NotBuffer);
                pass.rest.push((request, None));
                continue;
            };
            let ready = if prep_mode == prep2::Mode::Off { None } else {
                prep_seen += 1;
                prepared_answer(title, index, key, prep_seen.is_multiple_of(prep2::LOOKUP_SAMPLE))
            };
            // `1`: a ready answer is taken; one in `VERIFY_EVERY` is resolved
            // again below and compared (the fresh answer is written).
            let verify = prep_mode == prep2::Mode::On && ready.is_some() && {
                prep_used += 1;
                prep_used.is_multiple_of(prep2::VERIFY_EVERY)
            };
            let taken = ready.filter(|_| prep_mode == prep2::Mode::On && !verify);
            // E6 (`VICTORY_METAL_POOL_WRITE_RESOLVE`): key-indexed pool answer
            // for inline-constant and placed records, validated via `cbv_wt::judge`.
            let (pwr_ready, pwr_clamps, pwr_verdict) = match pwr_table {
                Some(table) if ready.is_none() && pool_wr::takes_key(key) => {
                    pool_wr::count(pool_wr::Count::Looked, 1);
                    let (ans, verdict) = table.judge_lookup_with_clamps(
                        key,
                        victory_metal::pool::section_retires(),
                        SlotMemory::for_pool_range,
                    );
                    pool_wr::note_verdict(verdict);
                    match ans {
                        Some((a, clamps)) => (Some(a), clamps, Some(verdict)),
                        None => (None, 0, Some(verdict)),
                    }
                }
                _ => (None, 0, None),
            };
            let pwr_decision = pool_wr::decide_use(pwr_mode, pwr_ready.is_some(), &mut pwr_used);
            let pwr_taken = pwr_ready.filter(|_| pwr_decision.take);
            if pwr_taken.is_some() {
                super::super::metal_heap::Clamps::count_bits(pwr_clamps);
                pool_wr::count(pool_wr::Count::Taken, 1);
            }
            // Only `1` mode blocks `par`/prefetch/memo on a ready KeyTable hit
            // (so `shadow` stays strictly behavior-neutral).
            let pwr_blocks_others = pwr_mode == pool_wr::Mode::On && pwr_ready.is_some();
            // W12-70 rules 5 and 6: a worker's answer, while `heap_epoch` is the
            // plan's, the record the one resolved, no section began retiring
            // and the range's pool memory unchanged; it is then written as a
            // prepared answer is. Else the slot resolves serially below.
            let parallel = match par_answers.as_mut() {
                Some(answers) if ready.is_none() && !pwr_blocks_others => answers.take((ptr, index), self.heap_epoch.load(Ordering::Acquire),
                    |got| par::accept(&got.answer, key, victory_metal::pool::section_retires(), SlotMemory::for_pool_range))
                    .map(|got| {
                        got.clamps.count();
                        got.answer
                    }),
                _ => None,
            };
            // W12-189 VICTORY_METAL_HEAPS_LOCK_DIET (the helper's pass): an
            // answer made off the heaps lock, under rules 5 and 6 as a
            // worker's (`shadow`: kept for the compare below, none taken).
            let parallel = parallel.or_else(|| match prefetch.as_deref_mut() {
                Some(prefetch) if ready.is_none() && !pwr_blocks_others => prefetch.take((ptr, index), self.heap_epoch.load(Ordering::Acquire),
                    |got| par::accept(&got.answer, key, victory_metal::pool::section_retires(), SlotMemory::for_pool_range))
                    .map(|got| {
                        got.clamps.count();
                        got.answer
                    }),
                _ => None,
            });
            let from_parallel = parallel.is_some();
            // The memo, only where nothing else answers: its epoch, retire
            // count and pool memory are those of rules 3 and 4 (`judge`).
            let memo_answer = match memo.as_mut() {
                Some(memo) if ready.is_none() && !pwr_blocks_others && !from_parallel => memo.lookup(key, self.heap_epoch.load(Ordering::Acquire),
                    victory_metal::pool::section_retires(), SlotMemory::for_pool_range).0,
                _ => None,
            };
            let from_memo = match memo_mode {
                ordinary_memo::Mode::On => memo_answer,
                _ => {
                    kept_shadow = memo_answer.map(|kept| (kept, index));
                    None
                }
            };
            let from_answer = from_parallel || from_memo.is_some() || pwr_taken.is_some();
            let taken = taken.or(pwr_taken).or(parallel).or(from_memo);
            let mut sample = false;
            let record = SlotRecord::with_mode(Some(key), const_fast);
            let (found, pool_memory, range_memory, sampled_address, table) = if let Some(answer) = taken {
                if pwr_decision.verify
                    && let Some(pwr_answer) = &pwr_ready
                {
                    pwr_compared(
                        pwr_mode,
                        true,
                        index,
                        pwr_answer,
                        Some(pool_wr::CompareFields::from_prepared(&answer)),
                    );
                }
                if !from_answer { tally.prep_used += 1; }
                let range_memory = if written_slots.is_some() { SlotMemory::for_range(answer.va, answer.bytes) } else { answer.pool_memory };
                let found = prepared_pure(&answer);
                (found, answer.pool_memory, range_memory, answer.sampled, TableFrom::Ready(answer.table))
            } else {
                // A lean pass times one slot in `LEAN_SAMPLE`.
                // VICTORY_METAL_CLOCK_DIET=1: none (its laps read the clock some 8 times).
                sample = run.is_some() && { sampled += 1; sampled.is_multiple_of(pure::LEAN_SAMPLE) }
                    && crate::clock_diet::keeps(true);
                let resolving = (census || sample).then(Instant::now);
                // For the memo: the epoch and retire count before it resolves.
                let memo_before = memo.is_some().then(|| (self.heap_epoch.load(Ordering::Acquire), victory_metal::pool::section_retires()));
                // For E6 refill after Empty/Stale*: read retire count before resolving.
                let pwr_refill_retires = pwr_table
                    .filter(|_| pwr_verdict.is_some_and(|v| v != cbv_wt::Verdict::Ready))
                    .map(|_| memo_before.map_or_else(victory_metal::pool::section_retires, |(_, retires)| retires));
                let Some((view, sampled_address)) = record.resolve() else {
                    if let Some(answer) = &ready { prep_compared(prep_mode, verify, index, answer, None); }
                    if let Some(answer) = &pwr_ready { pwr_compared(pwr_mode, pwr_decision.verify, index, answer, None); }
                    pass.totals.fell_back(Fallback::NotBuffer);
                    let handoff = (boundary && pc_mode == PurePageCacheMode::On).then_some(record);
                    pass.rest.push((request, handoff));
                    continue;
                };
                let generation = (lean_pass == Lean::Shadow || pc_mode == PurePageCacheMode::Shadow).then(title_memory_generation);
                PINNED.set(false);
                RANGE_MOVED.set(false);
                let mut resolve_slot = || match (pc_mode, pc_run.as_mut(), run.as_mut()) {
                    (PurePageCacheMode::On, Some(pc_run), Some(run)) => {
                        pc_run.resolve(view, record.facts().buffer, written_slots.is_some(), Some(&mut run.totals))
                    }
                    (_, _, Some(run)) if lean_pass == Lean::On => lean_resolve(run, view, record.facts().buffer, written_slots.is_some()),
                    _ => pure_resolve(view, record.facts().buffer, false),
                };
                let (resolved, refill_clamps) = if pwr_refill_retires.is_some() {
                    let (res, clamps) = super::super::metal_heap::holding_clamps(resolve_slot);
                    clamps.count();
                    (res, clamps.to_bits())
                } else {
                    (resolve_slot(), 0)
                };
                let pinned = PINNED.replace(false);
                let mut range_moved = RANGE_MOVED.replace(false);
                let resolved_at = resolving.map(|resolving| (resolving, Instant::now()));
                if pc_mode == PurePageCacheMode::Shadow
                    && let (Some(pc_run), Some(generation)) = (pc_run.as_mut(), generation)
                {
                    let saved_direct = LAST_DIRECT.take();
                    let saved_pinned = PINNED.replace(false);
                    let pc_ans = pc_run.resolve(view, record.facts().buffer, false, None);
                    let _ = LAST_DIRECT.replace(saved_direct);
                    PINNED.set(saved_pinned);
                    compare_pure_page_cache(index, pc_run, &resolved, &pc_ans, generation);
                }
                if lean_pass == Lean::Shadow
                    && let (Some(run), Some(generation)) = (run.as_mut(), generation)
                {
                    let lean = lean_resolve(run, view, record.facts().buffer, false);
                    compare_lean(&mut run.totals, &resolved, &lean, generation);
                }
                if let Some((resolving, resolved_at)) = resolved_at {
                    let ns = resolved_at.saturating_duration_since(resolving).as_nanos() as u64;
                    if census { timed.resolve(ns); }
                    if let Some(run) = run.as_mut().filter(|_| sample) {
                        run.totals.sampled += 1;
                        run.totals.resolve_ns += ns;
                        if lean_pass == Lean::Shadow { run.totals.shadow_ns += Instant::now().saturating_duration_since(resolved_at).as_nanos() as u64; }
                    }
                }
                if let Some(answer) = &ready {
                    // A pinned answer is never prepared (`prep_slot`).
                    let own = resolved.as_ref().ok().filter(|_| !pinned)
                        .map(|own| (own.found, own.pool_memory, record.facts().table, *sampled_address));
                    prep_compared(prep_mode, verify, index, answer, own);
                }
                if let Some(answer) = &pwr_ready {
                    let own = resolved.as_ref().ok().filter(|_| !pinned).map(|own| pool_wr::CompareFields {
                        entry: [own.found.entry.gpu_va, own.found.entry.texture_view_id, own.found.entry.metadata],
                        va: own.found.va,
                        bytes: own.found.bytes,
                        pool_memory: own.pool_memory,
                        table: record.facts().table,
                        sampled: *sampled_address,
                    });
                    pwr_compared(pwr_mode, pwr_decision.verify, index, answer, own);
                }
                if let Some(prefetch) = prefetch.as_deref_mut() {
                    prefetch.compare(|got| resolved.as_ref().ok().filter(|_| !pinned).map(|own|
                        prepared_pure(&got.answer) == own.found && got.answer.pool_memory == own.pool_memory
                            && got.answer.sampled == *sampled_address && got.answer.table == record.facts().table));
                }
                // VICTORY_METAL_PURE_TYPED: only an alias of a pool section,
                // which the general path names through the same buffer.
                let mut typed = false;
                let resolved = match resolved {
                    Err(Fallback::Typed) if active && typed_mode != super::super::metal_pure_typed::Typed::Off => {
                        RANGE_MOVED.set(false);
                        let answer = match pc_run.as_mut().filter(|_| fast_typed && pc_mode == PurePageCacheMode::On) {
                            Some(pc_run) => self.typed_resolve_fast(view, record.facts().buffer, pc_run, &mut typed_views,
                                &mut tally, &mut fast_tally),
                            None => self.typed_resolve(view, record.facts().buffer, &mut tally),
                        };
                        range_moved = RANGE_MOVED.replace(false);
                        answer.inspect(|_| typed = true)
                    }
                    other => other,
                };
                // VICTORY_METAL_PURE_TEXTURE: a texture slot whose entry the records
                // cache holds (the general path would take it from there too).
                if active && texture_mode != super::super::metal_pure_texture::Texture::Off && matches!(resolved, Err(Fallback::NotBuffer)) {
                    use super::super::metal_pure_texture::Texture;
                    let Some(cached) = encoded.records.get(&key).copied().filter(|cached| texture_id(cached.entry).is_some()) else {
                        tally.texture_not_cached += 1;
                        pass.totals.fell_back(Fallback::NotBuffer);
                        let handoff = (pc_mode == PurePageCacheMode::On).then_some(record);
                        pass.rest.push((request, handoff));
                        continue;
                    };
                    let scope = super::resource_slot_scope(&record);
                    tally.texture_answered += 1;
                    if texture_mode == Texture::Shadow {
                        pass.textures.push(TextureShadow { ptr, index, key, cached, scope });
                        let handoff = (pc_mode == PurePageCacheMode::On).then_some(record);
                        pass.rest.push((request, handoff));
                        continue;
                    }
                    let shadow_before = shadow_hold.and_then(|_| super::entry_now(heap, index));
                    let written = self.texture_write(heap, encoded, index, key, record.facts().table, cached, tex_fast, &mut tally.texture_side_skipped);
                    if let Some((held, kind)) = shadow_hold {
                        super::super::metal_frame_profile::count(super::super::metal_frame_profile::Counter::PendStampPureHolds, 1);
                        let after = super::entry_now(heap, index);
                        if shadow_before != after {
                            super::pending_stamp_mismatch(index, held, kind, super::StampSite::Pure, shadow_before, after);
                        }
                    }
                    tally.texture_written += u64::from(written);
                    let publishable = cached.entry != DescriptorEntry::NULL;
                    if publishable { pass.publish.push((ptr, index, (key, None, scope))); }
                    if let Some(profile) = &mut profile {
                        profile.miss(DeferredKind::Ordinary, DeferredMiss::from_write(true, cached.entry, false, Default::default()), written, publishable);
                    }
                    continue;
                }
                let Resolved { found, pool_memory, range_memory, .. } = match resolved {
                    Ok(resolved) => resolved,
                    Err(why) => {
                        // W12-290 (`VICTORY_METAL_ORDINARY_FLAT_V5=1`): single-pass Direct
                        // plain / mirrored typed buffer write right inside `pure_pass`,
                        // avoiding a second pass through `pass.rest` + `refresh_slots_locked`.
                        if active
                            && boundary
                            && !census
                            && super::super::metal_ordinary_flat_v5::on()
                            && super::super::metal_ordinary_fast_v4::on()
                            && heap.slot_meta.is_enabled()
                            && super::super::metal_prepare_ordinary::mode()
                                != super::super::metal_prepare_ordinary::Mode::Shadow
                            && matches!(why, Fallback::Direct | Fallback::Typed)
                        {
                            let shadow_before = shadow_hold.and_then(|_| super::entry_now(heap, index));
                            if let Some((entry, scope, written)) = self.try_direct_single_pass(
                                heap,
                                encoded,
                                index,
                                key,
                                view,
                                *sampled_address,
                                record.facts(),
                            ) {
                                if let Some(parrec) = parrec.as_mut() {
                                    parrec.wrote(ptr, index, key, Self::entry_words(entry), title_memory_generation());
                                }
                                if let Some((held, kind)) = shadow_hold {
                                    super::super::metal_frame_profile::count(
                                        super::super::metal_frame_profile::Counter::PendStampPureHolds,
                                        1,
                                    );
                                    let after = super::entry_now(heap, index);
                                    if shadow_before != after {
                                        super::pending_stamp_mismatch(
                                            index,
                                            held,
                                            kind,
                                            super::StampSite::Pure,
                                            shadow_before,
                                            after,
                                        );
                                    }
                                }
                                pass.totals.slots += 1;
                                if let Some(miss_tally) = miss_tally.as_mut() { miss_tally.note_pure_written(key); }
                                pass.totals.written += u64::from(written);
                                pass.publish.push((ptr, index, (key, Some(memory), scope)));
                                if let Some(profile) = &mut profile {
                                    profile.miss(DeferredKind::Ordinary, DeferredMiss::Buffer, written, true);
                                }
                                super::super::metal_ordinary_flat_v5::count_fast(
                                    super::super::metal_ordinary_flat_v5::Count::DirectSinglePass,
                                    1,
                                );
                                continue;
                            }
                        }
                        // The census counts the boundary's answers only: the helper's leave the slot to it.
                        if why == Fallback::Direct && let Some((va, bytes, kind)) = LAST_DIRECT.take() && census {
                            super::super::metal_direct_census::note_direct(va, bytes, kind);
                        }
                        pass.totals.fell_back(why);
                        if par_shadow && why == Fallback::Moved && range_moved {
                            pass.moved_slots.record_outcome(
                                ptr,
                                index,
                                super::super::metal_parallel_sync_heap::PoolMoveCheck::RangeMoved,
                            );
                        }
                        if rest_ahead && refresh_ahead::rest_eligible(why) { pass.ahead_rest.push((request, key)); }
                        let handoff = (pc_mode == PurePageCacheMode::On || capture_rest).then_some(record);
                        pass.rest.push((request, handoff));
                        continue;
                    }
                };
                if typed && typed_mode == super::super::metal_pure_typed::Typed::Shadow {
                    pass.typed.push(PinShadow { ptr, index, key, sampled: *sampled_address, found, pool_memory });
                    let handoff = (pc_mode == PurePageCacheMode::On).then_some(record);
                    pass.rest.push((request, handoff));
                    continue;
                }
                // A pinned Direct range is a window of title memory: its slot
                // stays with the submit thread (one page, one GPU name).
                if pinned && !boundary {
                    pass.rest.push((request, None));
                    continue;
                }
                {
                    use crate::descriptor::View;
                    let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
                    if uav {
                        super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(
                            found.va,
                            Some(found.bytes),
                            found.entry.gpu_va,
                        );
                    }
                    if pinned {
                        super::super::metal_dual_name::note_pin(found.va, found.bytes, uav);
                    }
                }
                if pinned && pin_shadow {
                    pass.pinned.push(PinShadow { ptr, index, key, sampled: *sampled_address, found, pool_memory });
                    let handoff = (pc_mode == PurePageCacheMode::On).then_some(record);
                    pass.rest.push((request, handoff));
                    continue;
                }
                // A plain pool answer (not typed, not pinned) is kept by key.
                if let (Some(memo), Some((epoch, retires))) = (memo.as_mut(), memo_before) && !typed && !pinned {
                    let answer = prep2::Prepared {
                        key, entry: [found.entry.gpu_va, found.entry.texture_view_id, found.entry.metadata],
                        va: found.va, bytes: found.bytes, pool_memory, retires,
                        table: record.facts().table, sampled: *sampled_address,
                    };
                    if let Some((kept, _)) = kept_shadow.take() { memo.compare(&kept, &answer, index); }
                    memo.insert(epoch, answer);
                }
                // E6: refill KeyTable after Empty/Stale* so byte-copied descriptors
                // (which don't re-call create_*) hit again on subsequent frames.
                if let (Some(table), Some(retires)) = (pwr_table, pwr_refill_retires) && !typed && !pinned {
                    let answer = prep2::Prepared {
                        key,
                        entry: [found.entry.gpu_va, found.entry.texture_view_id, found.entry.metadata],
                        va: found.va,
                        bytes: found.bytes,
                        pool_memory,
                        retires,
                        table: record.facts().table,
                        sampled: *sampled_address,
                    };
                    table.insert_with_clamps(&answer, refill_clamps);
                }
                (found, pool_memory, range_memory, *sampled_address, TableFrom::Record(&record))
            };
            pass.totals.slots += 1;
            if !active {
                pass.expected.push((ptr, index, key, found.entry, title_memory_generation()));
                let handoff = (pc_mode == PurePageCacheMode::On || capture_rest).then_some(record);
                pass.rest.push((request, handoff));
                continue;
            }
            // VICTORY_METAL_PURE_WRITE_FAST=1 times a sampled write whole.
            let (timed_write, lapped) = write_fast::write_clocks(census, sample, write_mode);
            let writing = timed_write.then(Instant::now);
            let mut laps = lapped.then_some([0u64; 5]);
            // Requests left to the general path are compared there (`refresh_slots_locked`).
            let shadow_before = shadow_hold.and_then(|_| super::entry_now(heap, index));
            // VICTORY_METAL_PURE_WRITE_FAST: the pool rewrite's answer (a
            // slot that samples no alias address, with the pool index).
            let rewrite = (write_mode != write_fast::Mode::Off && index_mode.guest_pool() && sampled_address.is_none())
                .then(|| write_fast::Answer {
                    key, va: found.va, bytes: found.bytes, entry: found.entry, memory: pool_memory,
                    table: if heap.tables.is_some() { table.get() } else { (0, 0) },
                });
            let fused = match &rewrite {
                // SAFETY: a title slot of this heap (`index < heap.count`); all
                // CPU writes to it hold the heaps lock.
                Some(answer) if write_mode == write_fast::Mode::On => {
                    if super::super::metal_ordinary_flat_v5::shadow() {
                        heap.shadow_verify_slot_meta("pure_write_fast", index);
                    }
                    let step = unsafe { write_fast::rewrite_fused(pool_parts(heap, index), index, answer, fast_gen, batch, &mut fast_counts) };
                    if step.is_some() && heap.slot_meta.is_enabled() {
                        super::super::metal_ordinary_flat_v5::count_fast(
                            super::super::metal_ordinary_flat_v5::Count::SameKindFast,
                            1,
                        );
                    }
                    write_tally.step(step);
                    step
                }
                _ => None,
            };
            // Shadow: the plan, read before the write, and the counts it is checked by.
            // SAFETY: as above.
            let planned = rewrite.as_ref().filter(|_| write_mode == write_fast::Mode::Shadow)
                .map(|answer| (unsafe { write_fast::plan(&pool_parts(heap, index), index, answer, fast_gen) },
                    fast_counts.pure_live_fences, fast_counts.pool_page_pushes));
            // VICTORY_METAL_PURE_SLOT_FAST_GEN: an unchanged pool slot keeps its
            // stamps (and the token of their last full check) standing.
            let kept = match fused {
                Some(step) => step == write_fast::Step::Kept,
                None => fast_gen && pure_kept(heap, index, key, || table.get(), sampled_address, &found, pool_memory, index_mode),
            };
            // Shadow: planned kept, refused here, and the stamps no longer
            // stand: a title write withdrew one after the plan read it.
            let withdrawn = match (&planned, &rewrite) {
                (Some((Some(plan), ..)), Some(answer)) if plan.kept && !kept =>
                    !write_fast::stamps_stand(&pool_parts(heap, index), answer),
                _ => false,
            };
            let (written, fast_used) = match fused {
                Some(write_fast::Step::Kept) => (false, true),
                Some(write_fast::Step::Wrote(written)) => (written, true),
                Some(write_fast::Step::Rewritten) => (false, true),
                None if kept => {
                    fast_counts.pure_was_pool += 1;
                    fast_counts.pure_fast_safe += 1;
                    (false, true)
                }
                None => self.pure_write(heap, encoded, index, key, || table.get(), sampled_address, found,
                    lean_pass == Lean::On, index_mode, true, &mut fast_counts, laps.as_mut()),
            };
            if let (Some((plan, live, pushed)), Some(answer)) = (planned, rewrite.as_ref()) {
                let done = write_fast::Done {
                    pool: fast_used, kept, written,
                    live: fast_counts.pure_live_fences - live, pushed: fast_counts.pool_page_pushes - pushed, withdrawn,
                };
                write_tally.withdrawn += u64::from(withdrawn);
                // SAFETY: as above.
                let result = unsafe { write_fast::check(&pool_parts(heap, index), index, answer, plan, done) };
                write_tally.checked(index, result);
            }
            if let Some(parrec) = parrec.as_mut() {
                let entry = found.entry;
                parrec.wrote(ptr, index, key, [entry.gpu_va, entry.texture_view_id, entry.metadata], title_memory_generation());
            }
            if let Some((held, kind)) = shadow_hold {
                super::super::metal_frame_profile::count(super::super::metal_frame_profile::Counter::PendStampPureHolds, 1);
                let after = super::entry_now(heap, index);
                if shadow_before != after {
                    super::pending_stamp_mismatch(index, held, kind, super::StampSite::Pure, shadow_before, after);
                }
            }
            if let Some(writing) = writing {
                let ns = writing.elapsed().as_nanos() as u64;
                if census { timed.write(ns); }
                if let Some(run) = run.as_mut() && sample && laps.is_none() {
                    // VICTORY_METAL_PURE_WRITE_FAST=1: the write timed whole, no parts.
                    run.totals.write_ns += ns;
                }
                if let (Some(run), Some([head, guest, gpu, side, entry])) = (run.as_mut(), laps) {
                    run.totals.write_ns += ns;
                    run.totals.write_head_ns += head;
                    run.totals.write_ranges_ns += guest + gpu;
                    run.totals.write_rest_ns += side + entry;
                    run.totals.write_guest_ns += guest;
                    run.totals.write_gpu_ns += gpu;
                    run.totals.write_side_ns += side;
                    run.totals.write_entry_ns += entry;
                }
            }
            if let Some(miss_tally) = miss_tally.as_mut() { miss_tally.note_pure_written(key); }
            pass.totals.written += u64::from(written);
            if let Some(run) = run.as_mut() && heap.tables.is_some() { run.totals.tables_slots += 1; }
            if let Some(written_slots) = written_slots.as_mut() {
                written_slots.wrote((ptr, index), key, (found.va, found.bytes, range_memory));
            }
            if fast_used {
                if !kept {
                    heap.freshness.publish(index, key, 1, None, SlotScope::Pool(found.va, found.bytes, pool_memory));
                }
                pass.inline_published.push((ptr, index));
            } else {
                pass.publish.push((ptr, index, (key, Some(memory), SlotScope::Pool(found.va, found.bytes, pool_memory))));
            }
            if let Some(profile) = &mut profile {
                profile.miss(DeferredKind::Ordinary, DeferredMiss::Buffer, written, true);
            }
            }
        }
        let fixed_loop_end = super::super::metal_pure_fixed_laps::start(fixed_on);
        tally.flush();
        write_tally.flush();
        if let Some(mut miss_tally) = miss_tally { miss_tally.flush(); }
        if let Some(mut memo) = memo {
            if let Some((kept, at)) = kept_shadow { memo.compare_missing(&kept, at); }
            ordinary_memo::give_back(memo);
        }
        if let Source::Listed(hints) = requests { hints.finish(); }
        if fast_typed { fast_tally.flush(); }
        if let (Some(answers), Some(pool)) = (par_answers, par_pool) { par::flush(answers.tally, pool.workers()); }
        pass.totals.ns = started.map_or(0, |started| started.elapsed().as_nanos() as u64);
        if census { super::super::metal_direct_census::note_pure(timed); }
        // The helper's batches leave the pass's own totals to the boundary.
        let mut run = run.filter(|_| boundary);
        if batch {
            pure::BATCH_COUNTS.add_pass(heap_hits, heap_lookups, fast_counts.pool_page_memo_hits);
        }
        pure::FAST_WRITE_COUNTS.add(&fast_counts);
        if let Some(run) = run.as_mut() {
            run.totals.add_fast_write(&fast_counts);
        }
        if boundary && index_mode != Index::Off {
            static PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let marked: usize = heaps.values().map(|heap| heap.pool_marked.len()).sum();
            let checked = index_mode == Index::Shadow
                && PASSES.fetch_add(1, Ordering::Relaxed).is_multiple_of(pure::INDEX_CHECK_PASSES);
            if let Some(run) = run.as_mut() {
                run.totals.index_marked = marked as u64;
                if checked {
                    // Every live section's slots, both ways: what a retirement of it would null.
                    let ranges = victory_metal::pool::live_gpu_ranges();
                    for heap in heaps.values() {
                        let old: Vec<u32> = heap.gpu_slots.affected(&ranges).into_iter().map(|(slot, _)| slot).collect();
                        let new = super::pool_slots_naming(heap, &ranges);
                        super::compare_pool_sets(heap, &ranges, &old, &new, &mut run.totals);
                    }
                }
            }
        }
        if let Some(run) = run {
            let mut batch = pc_run.map(|p| p.counts).unwrap_or_default();
            if pc_mode == PurePageCacheMode::On {
                batch.reg_reads = batch.pc_reg_reads;
                batch.epoch_scans = batch.pc_epoch_scans;
            } else {
                batch.reg_reads = run.reg_reads;
                batch.epoch_scans = run.epoch_scans;
            }
            pure_pc::add_counts(batch);
            pure::LEAN_TOTALS.lock().unwrap_or_else(|e| e.into_inner()).add(&run.totals);
        }
        if ahead != AheadTotals::default() { pure::AHEAD_COUNTS.add(&ahead); }
        super::super::metal_pure_fixed_laps::finish_pass(
            boundary,
            fixed_reqs,
            fixed_entry,
            fixed_loop_start,
            fixed_loop_end,
            fixed_list_ns,
            fixed_par_plan_ns,
            fixed_memo_take_ns,
            fixed_ledger_lock_ns,
        );
        pass
    }

    /// `VICTORY_METAL_PURE_FORCE_RETIRE` ([`pure::force_retire_frame`]):
    /// at a due boundary, a dry retirement of one live pool section (the
    /// next in turn) under the heaps lock: the slots a real retirement with
    /// the index on would null (the pool set's slots whose entry names the
    /// section, and the unmarked slots `gpu_slots` names there) are nulled
    /// and their stamps invalidated, then every title and twin slot whose
    /// entry still names the section is counted (`forced_left`) and nulled.
    /// The section stays registered and resident: the slots resolve again.
    pub(super) fn forced_retire(&self, state: &mut MetalHeaps) {
        use std::sync::atomic::AtomicU64;
        let Some(first) = pure::force_retire_frame() else { return };
        if pure::index() == Index::Off { return; }
        static LAST: AtomicU64 = AtomicU64::new(0);
        static FIRED: AtomicU64 = AtomicU64::new(0);
        let frame = super::super::metal_render::three_d_frame_count();
        if !pure::force_retire_due(first, LAST.load(Ordering::Relaxed), frame) { return; }
        LAST.store(frame.max(1), Ordering::Relaxed);
        let live = victory_metal::pool::live_gpu_ranges();
        if live.is_empty() { return; }
        let turn = FIRED.fetch_add(1, Ordering::Relaxed) as usize;
        let ranges = [live[turn % live.len()]];
        let names = |entry: DescriptorEntry| entry.gpu_va != 0
            && ranges.iter().any(|&(start, len)| entry.gpu_va >= start && entry.gpu_va - start < len);
        let mut totals = LeanTotals { forced: 1, ..LeanTotals::default() };
        for heap in state.heaps.values_mut() {
            let pooled = super::pool_slots_naming(heap, &ranges);
            let pooled_set: std::collections::HashSet<u32> = pooled.iter().copied().collect();
            let unmarked: Vec<u32> = heap.gpu_slots.affected(&ranges).into_iter().map(|(slot, _)| slot)
                .filter(|&slot| !heap.pool_marked.contains(slot) && !pooled_set.contains(&slot)).collect();
            totals.forced_pool += pooled.len() as u64;
            totals.forced_gpu += unmarked.len() as u64;
            // VICTORY_METAL_PURE_TYPED: the typed views among them.
            let typed_entry = |heap: &MetalHeap, slot: u32| {
                // SAFETY: a slot of this heap; CPU writes hold the heaps lock, as the caller does.
                let entry = unsafe { heap.entries.add(slot as usize).read() };
                entry.gpu_va != 0 && entry.texture_view_id != 0
            };
            let typed_nulled = pooled.iter().chain(&unmarked).filter(|&&slot| typed_entry(heap, slot)).count();
            super::super::metal_pure_typed::count(super::super::metal_pure_typed::Count::ForcedTyped, typed_nulled as u64);
            let null = |heap: &mut MetalHeap, slot: u32| {
                // SAFETY: a slot of this heap; CPU writes hold the heaps lock, as the caller does.
                // Submissions in flight may read it: bounds first (no drain here).
                heap.facts.mark(slot);
                unsafe { write_live_entry(heap.entries.add(slot as usize), DescriptorEntry::NULL); }
                heap.freshness.invalidate(slot);
                heap.gpu_slots.update(slot, None);
                heap.evicted_slots.remove(&slot);
                heap.pool_marked.clear(slot);
                heap.slot_meta.set_tag(slot, super::super::metal_ordinary_flat_v5::SlotTag::Empty);
            };
            for &slot in pooled.iter().chain(&unmarked) { null(heap, slot); }
            let twins = heap.layout.twins();
            let left: Vec<u32> = (0..heap.count).chain(twins).filter(|&slot| {
                // SAFETY: as above.
                names(unsafe { heap.entries.add(slot as usize).read() })
            }).collect();
            totals.forced_left += left.len() as u64;
            let typed_left = left.iter().filter(|&&slot| typed_entry(heap, slot)).count();
            super::super::metal_pure_typed::count(super::super::metal_pure_typed::Count::ForcedLeftTyped, typed_left as u64);
            for slot in left { null(heap, slot); }
        }
        tracing::info!(frame, gpu = format_args!("{:#x}", ranges[0].0), mib = ranges[0].1 >> 20,
            pool = totals.forced_pool, gpu_slots = totals.forced_gpu, left = totals.forced_left,
            "Metal: TEST: dry retirement of a pool section (VICTORY_METAL_PURE_FORCE_RETIRE)");
        self.heap_epoch.fetch_add(1, Ordering::Release);
        pure::LEAN_TOTALS.lock().unwrap_or_else(|e| e.into_inner()).add(&totals);
    }

    /// `VICTORY_METAL_PURE_TEXTURE`: writes texture slot `index` with the
    /// records cache's entry for record `key` (`cached`) and the bookkeeping
    /// the general path does for such a slot (`write_slot` →
    /// `write_record`, the cached branch), in its order:
    /// - the view table's address and stride (`write_slot`, from the view),
    ///   and its min LOD from the entry;
    /// - the stamp invalidated (published again by the caller), the
    ///   provisional state cleared (a cached entry is never provisional);
    /// - the guest, pool range and GPU address records of the slot go (a
    ///   texture entry has no title range and no GPU address; another path
    ///   may have left them);
    /// - the evicted and texture retry records go (a cached entry is not
    ///   missing, so not retried);
    /// - the sampled address in the alias index (a sampled texture's
    ///   remap finds the slot by it), the record in the texture key index
    ///   and the texture ID in the texture cell index (a released or
    ///   remapped texture finds the slot by them);
    /// - the entry, written live; then the slot's depth and writeback views
    ///   from the backend's by texture ID (or theirs removed). `fast`
    ///   (`VICTORY_METAL_PURE_TEX_FAST=1`): each map's ID filter is asked
    ///   first and the map's lock is skipped where it rules the ID out
    ///   (`metal_view_ids`: the same answer); `side_skipped` counts those.
    ///
    /// Skipped, as the general path skips them for a cached entry: the
    /// record's resolution and encoding, wrapper resolution, the transient
    /// denial, the contended-entry keep (only for a missing entry), and the
    /// profile's sub-phase scopes. Whether the entry changed.
    #[allow(clippy::too_many_arguments)]
    fn texture_write(&self, heap: &mut MetalHeap, encoded: &mut HeapViews, index: u32, key: [u32; 2], table: (u64, u32),
        cached: EncodedView<DescriptorEntry>, fast: bool, side_skipped: &mut u64) -> bool {
        let entry = cached.entry;
        if let Some(tables) = &mut heap.tables {
            let (address, stride) = table;
            tables.tables.set(index, address, stride);
        }
        heap.freshness.invalidate(index);
        heap.provisional.update(index, None);
        if !heap.provisional_tokens.is_empty() { heap.provisional_tokens.remove(&index); }
        heap.guest_slots.update(index, None);
        heap.pool_ranges.set(index, None);
        heap.gpu_slots.update(index, None);
        if !heap.evicted_slots.is_empty() {
            heap.evicted_slots.remove(&index);
        }
        heap.texture_retries.clear(index);
        if let Some(tables) = &mut heap.tables {
            tables.tables.set_min_lod(index, super::view_min_lod(entry));
        }
        heap.aliases.record(index, Some(key), cached.sampled_address);
        // SAFETY: a title slot of this heap (`index < heap.count`); all CPU
        // writes to it hold the heaps lock.
        let (dst, old);
        heap.facts.mark(index);
        unsafe {
            dst = heap.entries.add(index as usize);
            old = dst.read();
            heap.texture_keys.rewrite(index, Some(key), texture_id(old).is_some(), texture_id(entry).is_some());
            encoded.texture_cells.replace((heap.title, index), texture_id(old), texture_id(entry));
            if old == entry {
                self.adopt_gained_views(heap, index, entry);
                heap.refresh_slot_meta(index, entry);
                return false;
            }
        }
        let texture = texture_id(entry);
        let depth = texture.and_then(|id| self.depth_views.lookup(id, fast, side_skipped));
        let writeback = texture.and_then(|id| self.writeback_views.lookup(id, fast, side_skipped));
        let changes_views = depth.is_some() || writeback.is_some()
            || heap.depth_views.contains_key(&index) || heap.writeback_views.contains_key(&index);
        // The view snapshot goes before the entry changes (`finish_write_record`).
        // SAFETY: as above.
        self.view_snapshots.rewrite(changes_views, || unsafe {
            if old == DescriptorEntry::NULL { dst.write(entry) } else { write_live_entry(dst, entry) }
        });
        if let Some(view) = depth {
            super::super::metal_render::part_cache::change_views(&heap.buffer, &mut heap.depth_views, index, |v| v.insert(index, view));
        } else if heap.depth_views.contains_key(&index) {
            super::super::metal_render::part_cache::change_views(&heap.buffer, &mut heap.depth_views, index, |v| v.remove(&index));
        }
        if let Some(view) = writeback {
            std::sync::Arc::make_mut(&mut heap.writeback_views).insert(index, view);
        } else if heap.writeback_views.contains_key(&index) {
            std::sync::Arc::make_mut(&mut heap.writeback_views).remove(&index);
        }
        heap.refresh_slot_meta(index, entry);
        true
    }

    /// `VICTORY_METAL_PURE_TEXTURE=shadow`, after the general path: each
    /// texture slot the pass answered is compared with what the general
    /// path left (the entry; the depth and writeback views the backend
    /// holds for its texture ID against the slot's), then written by the
    /// pass and published with the general path's scope, as with the switch
    /// on. Raced: the heap epoch moved, or the records cache no longer
    /// holds the same entry for the record.
    fn finish_texture_shadow(&self, textures: Vec<TextureShadow>, state: &mut MetalHeaps, same_epoch: bool,
        publish: &mut Vec<(usize, u32, SlotPublication)>) {
        use super::super::metal_pure_texture::{self as tex, Count};
        let tex_fast = tex::fast();
        let MetalHeaps { heaps, encoded } = state;
        for TextureShadow { ptr, index, key, cached, scope } in textures {
            let Some(heap) = heaps.get_mut(&ptr) else { continue };
            if !same_epoch || encoded.records.get(&key).is_none_or(|now| now.entry != cached.entry || now.sampled_address != cached.sampled_address) {
                tex::count(Count::Raced, 1);
                continue;
            }
            tex::count(Count::Compared, 1);
            // SAFETY: a title slot of this heap; CPU writes hold the heaps lock.
            let general = unsafe { heap.entries.add(index as usize).read() };
            let verdict = if general != cached.entry {
                Count::MismatchEntry
            } else if let Some(id) = texture_id(general) {
                let depth = self.depth_views.contains(id);
                let writeback = self.writeback_views.contains(id);
                if depth != heap.depth_views.contains_key(&index) || writeback != heap.writeback_views.contains_key(&index) {
                    Count::MismatchViews
                } else {
                    Count::Same
                }
            } else {
                Count::Same
            };
            if verdict != Count::Same {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(slot = index, ?verdict, pure_view = cached.entry.texture_view_id, pure_meta = cached.entry.metadata,
                    general_gpu = format_args!("{:#x}", general.gpu_va), general_view = general.texture_view_id, general_meta = general.metadata,
                    "Metal: a texture slot of the pure pass differs from the general path's (first; VICTORY_METAL_PURE_TEXTURE=shadow)"));
            }
            tex::count(verdict, 1);
            if verdict != Count::Same { continue; }
            let record = SlotRecord::new(Some(key));
            if record.resolve().is_none() { continue }
            let mut side_skipped = 0;
            self.texture_write(heap, encoded, index, key, record.facts().table, cached, tex_fast, &mut side_skipped);
            tex::count(Count::SideSkipped, side_skipped);
            if cached.entry != DescriptorEntry::NULL { publish.push((ptr, index, (key, None, scope))); }
        }
    }

    /// `VICTORY_METAL_PURE_TEXTURE_FORCE` ([`super::super::metal_pure_texture::force_frame`]):
    /// at a due boundary, every title and twin slot naming a texture is
    /// looked up in the texture cell index by its texture ID; the ones it
    /// misses are counted (`forced_left`). Nothing changes.
    pub(super) fn texture_index_check(&self, state: &MetalHeaps) {
        use super::super::metal_pure_texture::{self as tex, Count};
        use std::sync::atomic::AtomicU64;
        let Some(first) = tex::force_frame() else { return };
        static LAST: AtomicU64 = AtomicU64::new(0);
        let frame = super::super::metal_render::three_d_frame_count();
        if !pure::force_retire_due(first, LAST.load(Ordering::Relaxed), frame) { return; }
        LAST.store(frame.max(1), Ordering::Relaxed);
        let mut indexed: std::collections::HashMap<u64, std::collections::HashSet<(usize, u32)>> = std::collections::HashMap::new();
        let (mut checked, mut left) = (0u64, 0u64);
        for heap in state.heaps.values() {
            for slot in (0..heap.count).chain(heap.layout.twins()) {
                // SAFETY: a slot of this heap; CPU writes hold the heaps lock, as the caller does.
                let Some(id) = texture_id(unsafe { heap.entries.add(slot as usize).read() }) else { continue };
                checked += 1;
                let cells = indexed.entry(id).or_insert_with(|| state.encoded.texture_cells.cells(id).collect());
                left += u64::from(!cells.contains(&(heap.title, slot)));
            }
        }
        tex::count(Count::ForcedChecks, 1);
        tex::count(Count::ForcedChecked, checked);
        tex::count(Count::ForcedLeft, left);
        tracing::info!(frame, checked, left, ids = indexed.len(),
            "Metal: TEST: texture slots checked against the texture cell index (VICTORY_METAL_PURE_TEXTURE_FORCE)");
    }

    /// `VICTORY_METAL_PURE_TYPED`: the entry of typed buffer view `view`
    /// over the pool section its range aliases, from the typed view map by the general
    /// path's own key (`MetalBackend::typed_view`, made there on a miss).
    /// Anything else, or a refused view, is the general path's (`Typed`);
    /// an answer a remap raced, too, as `Moved` ([`typed_fast::settled`]:
    /// `pool-verify` counts it raced). Its counts go to the pass's `tally`.
    fn typed_resolve(&self, view: &View, named: Option<(u64, u64)>, tally: &mut pure::PassTally) -> Result<Resolved, Fallback> {
        let Some((va, bytes, format)) = typed_fast::typed_window(view, named) else { return Err(Fallback::Typed) };
        self.typed_resolve_at(va, bytes, format, tally, None)
    }

    /// [`Self::typed_resolve`] of the typed range `[va, va+bytes)` in
    /// `format`; `views`: the pass's ([`typed_fast::TypedViews`]).
    fn typed_resolve_at(&self, va: u64, bytes: u64, format: u32, tally: &mut pure::PassTally,
        views: Option<(&mut TypedViews, &mut typed_fast::FastTally)>) -> Result<Resolved, Fallback> {
        use super::super::metal_pure_typed::Count;
        let pool_memory = SlotMemory::for_pool_range(va, bytes);
        let generation = title_memory_generation();
        let answer = typed_fast::pool_alias_address(title_memory_resolve(va, bytes), victory_metal::pool::alias_active(), bytes)
            .and_then(|address| victory_metal::pool::buffer_for(address, bytes).ok());
        let Some((buffer, offset)) = answer else {
            tally.typed(Count::NotPool);
            return Err(Fallback::Typed);
        };
        let gen_now = title_memory_generation();
        let fresh_mem = SlotMemory::for_pool_range(va, bytes);
        if let Err(why) = typed_fast::settled((generation, pool_memory), (gen_now, fresh_mem)) {
            if super::super::metal_parallel_sync_heap::PoolMoveCheck::classify(
                gen_now != generation,
                fresh_mem != pool_memory,
            )
            .is_range_moved()
            {
                RANGE_MOVED.set(true);
            }
            return Err(why);
        }
        self.typed_answer(&buffer, offset, va, bytes, format, pool_memory, tally, views)
    }

    /// The typed view of `[va, va+bytes)` at `offset` in pool section
    /// `buffer`, from the pass's views if kept there, else from the typed
    /// view map ([`Self::typed_view`]); counted as `typed_resolve` counts.
    #[allow(clippy::too_many_arguments)]
    fn typed_answer(&self, buffer: &victory_metal::Buffer, offset: u64, va: u64, bytes: u64, format: u32,
        pool_memory: SlotMemory, tally: &mut pure::PassTally,
        views: Option<(&mut TypedViews, &mut typed_fast::FastTally)>) -> Result<Resolved, Fallback> {
        use super::super::metal_pure_typed::Count;
        let answer = match views {
            Some((views, fast)) => views.answer((buffer.gpu_address + offset, bytes, format), || self.typed_view(buffer, offset, bytes, format))
                .map(|(entry, made, kept)| {
                    fast.views_kept += u64::from(kept);
                    (entry, made)
                }),
            None => self.typed_view(buffer, offset, bytes, format),
        };
        match answer {
            Ok((entry, made)) => {
                tally.typed(Count::Answered);
                if made { tally.typed(Count::Made); }
                Ok(Resolved { found: pure::Pure { entry, va, bytes }, pool_memory, range_memory: pool_memory, section: None })
            }
            Err(why) => {
                tally.typed(typed_fast::refused(why));
                Err(Fallback::Typed)
            }
        }
    }

    /// `VICTORY_METAL_TYPED_PURE_FAST`: [`Self::typed_resolve`] through the
    /// pass's page and section caches ([`PurePageRun::typed_pool`]); what
    /// they cannot answer is resolved as with the switch off. The same
    /// answers and counts, but for `fast`'s.
    #[allow(clippy::too_many_arguments)]
    fn typed_resolve_fast(&self, view: &View, named: Option<(u64, u64)>, run: &mut PurePageRun<'_>, views: &mut TypedViews,
        tally: &mut pure::PassTally, fast: &mut typed_fast::FastTally) -> Result<Resolved, Fallback> {
        use super::super::metal_pure_typed::Count;
        let Some((va, bytes, format)) = typed_fast::typed_window(view, named) else { return Err(Fallback::Typed) };
        // `pool_alias_address` refuses these whatever the range resolves to.
        if !typed_fast::may_be_pool(bytes, victory_metal::pool::alias_active()) {
            fast.not_pool_fast += 1;
            tally.typed(Count::NotPool);
            return Err(Fallback::Typed);
        }
        match run.typed_pool(va, bytes, fast) {
            TypedPool::Section(at, offset, pool_memory) => {
                let buffer = &run.sections[at].0;
                self.typed_answer(buffer, offset, va, bytes, format, pool_memory, tally, Some((views, fast)))
            }
            TypedPool::NotPool => {
                fast.not_pool_fast += 1;
                tally.typed(Count::NotPool);
                Err(Fallback::Typed)
            }
            // Counted by neither path's typed counts, as `typed_resolve_at`'s race.
            TypedPool::Moved => {
                fast.moved += 1;
                Err(Fallback::Moved)
            }
            TypedPool::Slow => {
                fast.slow += 1;
                self.typed_resolve_at(va, bytes, format, tally, Some((views, fast)))
            }
        }
    }

    /// `VICTORY_METAL_PURE_TYPED=shadow`, after the general path: each typed
    /// slot the pass answered is compared with what the general path wrote
    /// (the same entry; the same address with another view or metadata, an
    /// error; another buffer, the general path's wrapper; NULL), then
    /// written by the pass and published with its pool stamp, as with the
    /// switch on. A slot whose pool stamp memory moved since it resolved,
    /// or any slot after the heap epoch moved, is counted raced and left.
    fn finish_typed_shadow(&self, typed: Vec<PinShadow>, state: &mut MetalHeaps, same_epoch: bool, memory: SlotMemory,
        publish: &mut Vec<(usize, u32, SlotPublication)>) {
        use super::super::metal_pure_typed::{self as count, Count};
        let lean_pass = pure::lean() == Lean::On;
        let index_mode = pure::index();
        let MetalHeaps { heaps, encoded } = state;
        for PinShadow { ptr, index, key, sampled, found, pool_memory } in typed {
            let Some(heap) = heaps.get_mut(&ptr) else { continue };
            if !same_epoch || SlotMemory::for_pool_range(found.va, found.bytes) != pool_memory {
                count::count(Count::Raced, 1);
                continue;
            }
            // SAFETY: a title slot of this heap; CPU writes hold the heaps lock.
            let general = unsafe { heap.entries.add(index as usize).read() };
            count::count(Count::Compared, 1);
            let verdict = if general == found.entry {
                Count::Same
            } else if general.gpu_va == 0 {
                Count::GeneralNull
            } else if general.gpu_va == found.entry.gpu_va {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(slot = index, va = format_args!("{:#x}", found.va), bytes = found.bytes,
                    gpu = format_args!("{:#x}", general.gpu_va), pure_view = found.entry.texture_view_id, pure_meta = found.entry.metadata,
                    general_view = general.texture_view_id, general_meta = general.metadata,
                    "Metal: a typed slot of the pure pass differs from the general path's at the same address (first; VICTORY_METAL_PURE_TYPED=shadow)"));
                Count::Mismatch
            } else {
                Count::OtherBuffer
            };
            count::count(verdict, 1);
            if verdict != Count::Same { continue; }
            let record = SlotRecord::new(Some(key));
            if record.resolve().is_none() { continue }
            let mut unused_counts = pure::FastWriteTotals::default();
            self.pure_write(heap, encoded, index, key, || record.facts().table, sampled, found, lean_pass, index_mode,
                false, &mut unused_counts, None);
            publish.push((ptr, index, (key, Some(memory), SlotScope::Pool(found.va, found.bytes, pool_memory))));
        }
    }

    /// `VICTORY_METAL_DIRECT_PIN=shadow`, after the general path: each slot
    /// a pin answered is compared with what the general path wrote (all
    /// fields but the address; the address through the stable chunk
    /// wrapper holding the range, `Chunks::stable_names`), then written by
    /// the pin and published with its pool stamp, as with the switch on.
    /// A slot whose pool stamp memory moved since it resolved, or any slot
    /// after the heap epoch moved (a pin ended), is counted raced and left
    /// to the general path.
    fn finish_pin_shadow(&self, pinned: Vec<PinShadow>, state: &mut MetalHeaps, same_epoch: bool, memory: SlotMemory,
        publish: &mut Vec<(usize, u32, SlotPublication)>) {
        use super::super::metal_direct_pin::{self as pin, Count};
        let lean_pass = pure::lean() == Lean::On;
        let index_mode = pure::index();
        let chunks = self.chunks();
        let MetalHeaps { heaps, encoded } = state;
        let mut counts = [0u64; 6];
        let mut writes = Vec::with_capacity(pinned.len());
        for PinShadow { ptr, index, key, sampled, found, pool_memory } in pinned {
            let Some(heap) = heaps.get(&ptr) else { continue };
            if !same_epoch || SlotMemory::for_pool_range(found.va, found.bytes) != pool_memory {
                counts[5] += 1;
                continue;
            }
            // SAFETY: a title slot of this heap; CPU writes hold the heaps lock.
            let general = unsafe { heap.entries.add(index as usize).read() };
            counts[0] += 1;
            if general.gpu_va == 0 {
                counts[4] += 1;
            } else {
                let fields = |e: DescriptorEntry| (e.texture_view_id, e.metadata);
                let memory_ok = chunks.stable_names(found.va, found.bytes, general.gpu_va);
                if fields(general) != fields(found.entry) { counts[1] += 1; }
                match memory_ok {
                    Some(true) => {}
                    Some(false) => counts[2] += 1,
                    None => counts[3] += 1,
                }
                if fields(general) != fields(found.entry) || memory_ok == Some(false) {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| tracing::warn!(slot = index, va = format_args!("{:#x}", found.va), bytes = found.bytes,
                        pin_gpu = format_args!("{:#x}", found.entry.gpu_va), pin_meta = found.entry.metadata,
                        general_gpu = format_args!("{:#x}", general.gpu_va), general_meta = general.metadata,
                        general_view = general.texture_view_id, memory = ?memory_ok,
                        "Metal: a pinned Direct slot differs from the general path's (first; VICTORY_METAL_DIRECT_PIN=shadow)"));
                }
            }
            writes.push(PinShadow { ptr, index, key, sampled, found, pool_memory });
        }
        // The chunks lock goes before writing (the write takes others).
        drop(chunks);
        let mut fast_counts = pure::FastWriteTotals::default();
        for PinShadow { ptr, index, key, sampled, found, pool_memory } in writes {
            let Some(heap) = heaps.get_mut(&ptr) else { continue };
            let record = SlotRecord::new(Some(key));
            if record.resolve().is_none() { continue }
            self.pure_write(heap, encoded, index, key, || record.facts().table, sampled, found, lean_pass, index_mode, true, &mut fast_counts, None);
            publish.push((ptr, index, (key, Some(memory), SlotScope::Pool(found.va, found.bytes, pool_memory))));
        }
        pure::FAST_WRITE_COUNTS.add(&fast_counts);
        for (what, n) in [Count::Compared, Count::MismatchEntry, Count::MismatchMemory, Count::Unverified, Count::GeneralNull, Count::Raced]
            .into_iter().zip(counts)
        {
            pin::count(what, n);
        }
    }

    /// [`write_ahead`] on the backend. Each chunk of slots
    /// ([`pure::AHEAD_CHUNK`]) is resolved without the heaps lock, then
    /// written under one `try_lock` of it; held, the chunk is the pass's
    /// (`busy`). Ordering (the stage 3 report has the whole argument):
    /// - the record is read again under the lock: a title write since is
    ///   the one to make (`moved`), so entry and stamp name one record;
    /// - the section's buffer is asked under the lock whether it began
    ///   retiring: `retire_title_backing` ends it (`chunks.evict`) and
    ///   nulls the slots it finds in `gpu_slots` under one hold of the
    ///   heaps lock, so a section retiring after this write finds the slot
    ///   there, and one retiring before is refused here (`retiring`);
    /// - a remap or registry change of the title range after it resolved
    ///   moves what the stamp was published with (`SlotMemory::for_pool_range`
    ///   read before resolving), so the pass misses and writes the slot again;
    /// - entries and stamps are written under the heaps lock, as every
    ///   other writer of title slots does.
    fn write_ahead(&self, title: &crate::descriptor::Heap, cache: &super::MetalSlotCache, first: u32, handle: u64, count: u32, step: u64) {
        static BUDGET: pure::FrameBudget = pure::FrameBudget::new();
        let started = crate::clock_diet::start(true);
        let mut totals = AheadTotals::default();
        let ptr = std::ptr::from_ref(title) as usize;
        let count = count.min(title.count().saturating_sub(first));
        let frame = crate::frame::current();
        let mut ready: Vec<Ready> = Vec::new();
        let mut done = 0;
        while done < count {
            let chunk = first + done..first + done + (count - done).min(pure::AHEAD_CHUNK);
            done += chunk.len() as u32;
            for index in chunk {
                let at = handle + u64::from(index - first) * step;
                let Some(key) = crate::descriptor::record_key(at).filter(|&key| crate::descriptor::record_is_live(key)) else {
                    totals.fell_back(Fallback::NotBuffer, 1);
                    continue;
                };
                // The record the slot already holds (its stamp saw it).
                if self.slot_holds(cache, index, key) { continue; }
                let record = SlotRecord::new(Some(key));
                let Some((view, sampled_address)) = record.resolve() else {
                    totals.fell_back(Fallback::NotBuffer, 1);
                    continue;
                };
                match pure_resolve(view, record.facts().buffer, true) {
                    Ok(resolved) => ready.push((index, at, key, record.facts().table, *sampled_address, resolved)),
                    Err(why) => totals.fell_back(why, 1),
                }
            }
            if ready.is_empty() { continue; }
            let granted = BUDGET.take(frame, ready.len() as u64, pure::AHEAD_PER_FRAME) as usize;
            if granted < ready.len() {
                totals.fell_back(Fallback::Budget, (ready.len() - granted) as u64);
                ready.truncate(granted);
                if granted == 0 { continue; }
            }
            let Some(mut state) = super::heaps_lock::try_lock_heaps(&self.heaps, super::HeapsSite::Other) else {
                totals.fell_back(Fallback::Busy, ready.len() as u64);
                ready.clear();
                continue;
            };
            let MetalHeaps { heaps, encoded } = &mut *state;
            let Some(heap) = heaps.get_mut(&ptr) else {
                totals.fell_back(Fallback::NoHeap, ready.len() as u64);
                ready.clear();
                continue;
            };
            let mut ledger = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            let ledger = ledger.get_or_insert_with(Ledger::default);
            let mut unused_counts = pure::FastWriteTotals::default();
            for (index, at, key, table, sampled_address, resolved) in ready.drain(..) {
                if index >= heap.count {
                    totals.fell_back(Fallback::NoHeap, 1);
                    continue;
                }
                if crate::descriptor::record_key(at) != Some(key) {
                    totals.fell_back(Fallback::Moved, 1);
                    continue;
                }
                if resolved.section.as_ref().is_none_or(|section| !section.span_live()) {
                    totals.fell_back(Fallback::Retiring, 1);
                    continue;
                }
                let found = resolved.found;
                let (changed, _) = self.pure_write(
                    heap, encoded, index, key, || table, sampled_address, found, false,
                    Index::Off, false, &mut unused_counts, None,
                );
                // Pool stamps hold by record, range and remaps: not by the
                // heap epoch or the memory read at a boundary.
                heap.freshness.publish(index, key, 1, None, SlotScope::Pool(found.va, found.bytes, resolved.pool_memory));
                totals.written += 1;
                totals.changed += u64::from(changed);
                totals.unused += ledger.wrote_ahead((ptr, index), key, (found.va, found.bytes, resolved.range_memory));
            }
        }
        totals.ns = started.map_or(0, |started| started.elapsed().as_nanos() as u64);
        pure::AHEAD_COUNTS.add(&totals);
    }

    /// Writes pool alias buffer entry `found` into title slot `index` of
    /// `heap` (record `key`, its view's table entry, asked only for a heap
    /// with view tables, and the alias address it samples)
    /// and keeps the slot's indexes as the general path keeps a buffer
    /// entry (module doc); the caller holds the heaps lock and publishes
    /// the slot's stamp. Returns `(written, fast_used)`: whether the entry
    /// changed and whether the pool rewrite fast path
    /// ran (the caller may publish `SlotScope::Pool` inline when true).
    /// `fast`: whether that fast path may run at all (false for the typed
    /// shadow's write and the refresh-ahead helper).
    /// `lean_pass`: a slot no alias index holds and that samples no alias
    /// address is not looked up there (the same no-op, without the hash).
    /// `laps`: the time of the stamp and provisional head, the two range
    /// indexes, and the rest (the lean pass's sampled slots).
    /// `slot_index`: `gpu_slots` as before (off), also the heap's pool set
    /// (shadow), or the pool set in place of a `gpu_slots` record (on).
    #[allow(clippy::too_many_arguments)] // the slot, its record, the answer, and the pass switches
    fn pure_write(&self, heap: &mut MetalHeap, encoded: &mut HeapViews, index: u32, key: [u32; 2],
        table: impl FnOnce() -> (u64, u32), sampled_address: Option<u64>, found: pure::Pure, lean_pass: bool,
        slot_index: Index, fast: bool, counts: &mut pure::FastWriteTotals,
        mut laps: Option<&mut [u64; 5]>) -> (bool, bool) {
        let mut lap = laps.is_some().then(Instant::now);
        let mut note = |i: usize| if let (Some(laps), Some(at)) = (laps.as_deref_mut(), lap.as_mut()) {
            let now = Instant::now();
            laps[i] += now.saturating_duration_since(*at).as_nanos() as u64;
            *at = now;
        };
        let entry = found.entry;
        let flat_mode = super::super::metal_ordinary_flat_v5::mode();
        if flat_mode == super::super::metal_ordinary_flat_v5::Mode::Shadow {
            heap.shadow_verify_slot_meta("pure_write", index);
        }
        let (pure_before, fast_eligible) = if flat_mode == super::super::metal_ordinary_flat_v5::Mode::On
            && heap.slot_meta.is_enabled()
        {
            // Authoritative under V5=1: dirty/masked slots MUST NOT fall through
            // to legacy `pool_ranges + pool_marked` fast admission.
            let clean = fast
                && slot_index.guest_pool()
                && sampled_address.is_none()
                && heap.slot_meta.is_clean_pool(index);
            (clean, clean)
        } else {
            let pure_before = slot_index.guest_pool() && heap.pool_ranges.get(index).is_some();
            let fast_eligible = fast && pure_before && sampled_address.is_none() && heap.pool_marked.contains(index);
            (pure_before, fast_eligible)
        };
        if fast_eligible {
            if heap.slot_meta.is_enabled() {
                super::super::metal_ordinary_flat_v5::count_fast(
                    super::super::metal_ordinary_flat_v5::Count::SameKindFast,
                    1,
                );
            }
            // SAFETY: a title slot of this heap (`index < heap.count`); all
            // CPU writes to it hold the heaps lock.
            let written = unsafe {
                write_fast::rewrite(pool_parts(heap, index), index, key, (found.va, found.va + found.bytes), table, entry,
                    pure::batch_write(), counts, &mut note)
            };
            return (written, true);
        }
        // W12-290 (`VICTORY_METAL_ORDINARY_FLAT_V5=1`): fast cross-kind
        // `Empty | DirectPlain | DirectTyped -> Pool` when `slot_meta.sides == 0`.
        // Proves all 4 texture/snapshot/extra side tables are empty; only
        // `guest_slots` / `gpu_slots` need O(1) clearing before writing the
        // new Pool entry.
        if flat_mode == super::super::metal_ordinary_flat_v5::Mode::On
            && heap.slot_meta.is_enabled()
            && fast
            && found.bytes > 0
            && slot_index == Index::Full
            && sampled_address.is_none()
            && heap.slot_meta.can_fast_cross_to_pool(index)
        {
            let was_direct = heap.slot_meta.is_clean_direct(index);
            heap.freshness.invalidate(index);
            note(0);
            if heap.guest_slots.key(index).is_some() {
                heap.guest_slots.update(index, None);
            }
            let outcome = heap.pool_ranges.set_counted(
                index,
                Some(((found.va, found.va + found.bytes), key)),
                pure::batch_write(),
            );
            if outcome.pushed { counts.pool_page_pushes += 1; }
            if outcome.compacted { counts.pool_page_compacts += 1; }
            note(1);
            if was_direct && heap.gpu_slots.key(index).is_some() {
                heap.gpu_slots.update(index, None);
            }
            heap.pool_marked.set(index);
            note(2);
            if let Some(tables) = &mut heap.tables {
                let (address, stride) = table();
                tables.tables.set_if_changed(index, address, stride);
                tables.tables.set_min_lod_if_changed(index, 0.0);
            }
            note(3);
            heap.facts.mark(index);
            // SAFETY: a title slot of this heap (`index < heap.count`); all
            // CPU writes to it hold the heaps lock.
            let written = unsafe {
                let dst = heap.entries.add(index as usize);
                let old = dst.read();
                if old == entry {
                    false
                } else {
                    if old == DescriptorEntry::NULL {
                        dst.write(entry);
                    } else {
                        counts.pure_live_fences += 1;
                        write_live_entry(dst, entry);
                    }
                    true
                }
            };
            heap.slot_meta.set(index, super::super::metal_ordinary_flat_v5::SlotTag::Pool, 0);
            super::super::metal_ordinary_flat_v5::count_fast(
                super::super::metal_ordinary_flat_v5::Count::CrossKindFast,
                1,
            );
            note(4);
            // Keep `write_fast::Mode::Shadow` oracle parity (`done.pool == plan.is_some()`).
            return (written, write_fast::mode() != write_fast::Mode::Shadow);
        }
        counts.pure_map_probes += u64::from(!heap.provisional.is_empty())
            + u64::from(!heap.evicted_slots.is_empty())
            + u64::from(!heap.texture_retries.is_empty())
            + u64::from(!heap.aliases.is_empty())
            + u64::from(!heap.depth_views.is_empty())
            + u64::from(!heap.writeback_views.is_empty());
        if pure_before { counts.pure_was_pool += 1; }
        heap.freshness.invalidate(index);
        if heap.provisional.clear(index) {
            heap.provisional_tokens.remove(&index);
        }
        note(0);
        let guest = Some(((found.va, found.va + found.bytes), key));
        // With the pool ranges (2): a slot that has one was last written by
        // this pass (every other writer of the slot clears it, `write_slot`),
        // so neither guest_slots nor gpu_slots holds a record for it: no
        // lookup in either. Else a record another path left goes.
        if slot_index.guest_pool() {
            if !pure_before && heap.guest_slots.key(index).is_some() { heap.guest_slots.update(index, None); }
            let outcome = heap.pool_ranges.set_counted(index, guest, false);
            if outcome.pushed { counts.pool_page_pushes += 1; }
            if outcome.compacted { counts.pool_page_compacts += 1; }
        } else {
            heap.guest_slots.update(index, guest);
            // Shadow keeps both; otherwise (off, or W1's writes) no pool range
            // may outlive this guest record (nothing kept: no work).
            let record = guest.filter(|_| slot_index.both());
            let outcome = heap.pool_ranges.set_counted(index, record, false);
            if outcome.pushed { counts.pool_page_pushes += 1; }
            if outcome.compacted { counts.pool_page_compacts += 1; }
        }
        note(1);
        match slot_index {
            Index::Off => heap.gpu_slots.update(index, Some(((entry.gpu_va, entry.gpu_va.saturating_add(1)), key))),
            Index::Shadow => {
                heap.gpu_slots.update(index, Some(((entry.gpu_va, entry.gpu_va.saturating_add(1)), key)));
                heap.pool_marked.set(index);
            }
            Index::Full => {
                // A record another path left goes: the pool set names the slot now.
                if !pure_before && heap.gpu_slots.key(index).is_some() { heap.gpu_slots.update(index, None); }
                heap.pool_marked.set(index);
            }
        }
        note(2);
        if !heap.evicted_slots.is_empty() {
            heap.evicted_slots.remove(&index);
        }
        heap.texture_retries.clear(index);
        if let Some(tables) = &mut heap.tables {
            let (address, stride) = table();
            tables.tables.set(index, address, stride);
            tables.tables.set_min_lod(index, 0.0);
        }
        if !(lean_pass && sampled_address.is_none() && heap.aliases.is_empty()) {
            heap.aliases.record(index, Some(key), sampled_address);
        }
        note(3);
        let changes_views = heap.depth_views.contains_key(&index) || heap.writeback_views.contains_key(&index);
        // The view snapshot goes before the entry changes (`finish_write_record`).
        // SAFETY: a title slot of this heap (`index < heap.count`); all
        // CPU writes to it hold the heaps lock.
        heap.facts.mark(index);
        let written = self.view_snapshots.rewrite(changes_views, || unsafe {
            let dst = heap.entries.add(index as usize);
            let old = dst.read();
            heap.texture_keys.rewrite(index, Some(key), texture_id(old).is_some(), false);
            encoded.texture_cells.replace((heap.title, index), texture_id(old), None);
            if old == entry {
                false
            } else {
                // A slot that held a view may be read by a submission in flight.
                if old == DescriptorEntry::NULL {
                    dst.write(entry);
                } else {
                    counts.pure_live_fences += 1;
                    write_live_entry(dst, entry);
                }
                true
            }
        });
        if heap.depth_views.contains_key(&index) {
            super::super::metal_render::part_cache::change_views(&heap.buffer, &mut heap.depth_views, index, |v| v.remove(&index));
        }
        if heap.writeback_views.contains_key(&index) {
            std::sync::Arc::make_mut(&mut heap.writeback_views).remove(&index);
        }
        if heap.slot_meta.is_enabled() {
            if found.bytes > 0 && slot_index.guest_pool() && slot_index.gpu_pool() && sampled_address.is_none() {
                heap.slot_meta.set(index, super::super::metal_ordinary_flat_v5::SlotTag::Pool, 0);
            } else {
                heap.refresh_slot_meta(index, entry);
            }
            super::super::metal_ordinary_flat_v5::count_fast(
                super::super::metal_ordinary_flat_v5::Count::CrossKindSlow,
                1,
            );
        }
        note(4);
        (written, false)
    }

    /// W12-290 (`VICTORY_METAL_ORDINARY_FLAT_V5=1`): single-pass Direct plain /
    /// mirrored typed buffer write inside `pure_pass` when `slot_meta.can_fast_direct`
    /// holds and the Direct window + optional typed mirror hit without locking.
    #[allow(clippy::too_many_arguments)]
    fn try_direct_single_pass(
        &self,
        heap: &mut MetalHeap,
        encoded: &HeapViews,
        index: u32,
        key: [u32; 2],
        view: &View,
        sampled_address: Option<u64>,
        facts: super::SlotFacts,
    ) -> Option<(DescriptorEntry, SlotScope, bool)> {
        if !heap.slot_meta.can_fast_direct(index) {
            return None;
        }
        let clamp = crate::descriptor::raw_view::clamp_enabled();
        let recipe = super::super::metal_prepare_ordinary::project_for(
            view,
            facts.buffer,
            sampled_address,
            facts.table,
            clamp,
            true,
        )
        .ok()?;
        let mut guest = super::SlotGuest { scope: Some(SlotScope::Global), ..super::SlotGuest::default() };
        let (buffer, offset) = Self::descriptor_window_hit(recipe.va, recipe.bytes, &mut guest).ok()?;
        let gpu = buffer.gpu_address + offset;
        drop(buffer);
        if gpu == 0 {
            return None;
        }
        let scope = guest.scope?;
        let (entry, is_typed) = if let Some(format) = recipe.format {
            let backend_id = std::ptr::from_ref(self) as usize;
            let typed_gen = self.typed_evict_gen.load(Ordering::Acquire);
            let super::super::metal_ordinary_fast_v4::MirrorLookup::Hit(words) =
                self.typed_mirror_get(backend_id, typed_gen, (gpu, recipe.bytes, format))
            else {
                return None;
            };
            super::super::metal_ordinary_fast_v4::count(
                super::super::metal_ordinary_fast_v4::Count::TypedMirrorHits,
                1,
            );
            (Self::words_entry(words), true)
        } else {
            (DescriptorEntry::buffer(gpu, recipe.bytes), false)
        };
        let write = self.write_direct_or_typed_fast(
            heap,
            encoded,
            index,
            key,
            entry,
            (recipe.va, recipe.va.saturating_add(recipe.bytes)),
            recipe.table,
            scope,
        )?;
        if recipe.uav {
            super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(
                recipe.va,
                Some(recipe.bytes),
                gpu,
            );
        }
        {
            use super::super::metal_dual_name::{Site, at, note_resolved};
            if is_typed {
                note_resolved(recipe.va, recipe.bytes, entry.gpu_va);
            } else {
                at(Site::Slot, recipe.uav, || note_resolved(recipe.va, recipe.bytes, entry.gpu_va));
            }
        }
        if recipe.cut {
            super::super::metal_picture::count(super::super::metal_picture::Count::BufferViewCut, 1);
        }
        Some((entry, scope, write.entry_written))
    }

    /// After the general path, whose publications were made under `epoch`:
    /// adds the pass's own (dropped if the heap epoch moved since the pass
    /// began: those slots resolve again; any inline-published fast-path slots
    /// are invalidated then too), compares the shadow entries with what the
    /// general path wrote, and counts the pass.
    pub(super) fn finish_pure(&self, mut pass: PurePass, state: &mut MetalHeaps, epoch: u64,
        publish: &mut Vec<(usize, u32, SlotPublication)>) {
        let started = crate::clock_diet::start(true);
        if !pass.pinned.is_empty() {
            self.finish_pin_shadow(std::mem::take(&mut pass.pinned), state, pass.epoch == epoch, pass.memory, publish);
        }
        if !pass.typed.is_empty() {
            self.finish_typed_shadow(std::mem::take(&mut pass.typed), state, pass.epoch == epoch, pass.memory, publish);
        }
        if !pass.textures.is_empty() {
            self.finish_texture_shadow(std::mem::take(&mut pass.textures), state, pass.epoch == epoch, publish);
        }
        if pass.epoch == epoch {
            publish.append(&mut pass.publish);
        } else {
            for (ptr, index) in pass.inline_published {
                if let Some(heap) = state.heaps.get(&ptr) {
                    heap.freshness.invalidate(index);
                }
            }
        }
        let generation = title_memory_generation();
        for (ptr, index, _, expected, then) in pass.expected {
            let Some(heap) = state.heaps.get(&ptr) else { continue };
            // SAFETY: the pass found this title slot in this heap; CPU writes hold the heaps lock.
            let entry = unsafe { heap.entries.add(index as usize).read() };
            if entry == expected {
                continue;
            }
            if generation == then {
                pass.totals.mismatch += 1;
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(heap = format_args!("{ptr:#x}"), slot = index,
                    pure_gpu = format_args!("{:#x}", expected.gpu_va), pure_len = expected.metadata,
                    general_gpu = format_args!("{:#x}", entry.gpu_va), general_meta = entry.metadata, general_view = entry.texture_view_id,
                    "Metal: the pure slot pass computed another entry than the general path wrote (first mismatch; counted as pure_mismatch)"));
            } else {
                pass.totals.mismatch_moved += 1;
            }
        }
        pass.totals.ns += started.map_or(0, |started| started.elapsed().as_nanos() as u64);
        pure::COUNTS.add(&pass.totals);
    }
}

/// W12-310 (`VICTORY_METAL_PARALLEL_SYNC_HEAP`): per-worker stack-local pool
/// buffer resolver reusing `LeanRun` with zero shared mutable state.
pub(super) struct WorkerPoolResolver {
    run: LeanRun,
}

impl WorkerPoolResolver {
    pub(super) fn new(index: Index) -> Self {
        Self { run: LeanRun::new(index) }
    }

    pub(super) fn resolve(
        &mut self,
        view: &View,
        named: Option<(u64, u64)>,
    ) -> (Result<(pure::Pure, SlotMemory), Fallback>, bool, super::super::metal_heap::Clamps) {
        PINNED.set(false);
        let (res, clamps) = super::super::metal_heap::holding_clamps(|| {
            lean_resolve(&mut self.run, view, named, false)
        });
        let pinned = PINNED.replace(false);
        let out = res.map(|r| (r.found, r.pool_memory));
        (out, pinned, clamps)
    }
}
