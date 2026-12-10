//! W12-310 (`VICTORY_METAL_PARALLEL_SYNC_HEAP`): Windows/Metal integration of
//! parallel `deferred_ordinary`, parallel `hs_pending`, parallel `publish_slots`,
//! and `Mode::Shadow` bit-exact verification inside `MetalBackend::boundary_slots`.

use std::sync::atomic::Ordering;

use victory_metal::Buffer;
use victory_metal::ir::DescriptorEntry;

use crate::descriptor::{SlotMemory, SlotScope, SlotStampRef, View};

use super::super::metal_fast_slots::FastWindows;
use super::super::metal_frame_profile::{self as frame_profile, DeferredKind, DeferredMiss, DeferredRefreshBatch};
use super::super::metal_hs_pending_v2 as hpv2;
use super::super::metal_ordinary_fast_v4::{self as fast_v4, TypedMirror};
use super::super::metal_ordinary_flat_v5::{self as flat_v5, SlotTag, pack_meta};
use super::super::metal_parallel_sync_heap::{
    self as par_sync, DisjointCheck, DisjointVerifier, MIN_SLOTS_FOR_PARALLEL, Mode,
    OrdinaryShadowPrediction, PendingShadowPrediction, ShadowRaceContext, ShadowRangeSnap,
    check_ordinary_shadow_with_race, check_pending_shadow_with_race,
};
use super::super::metal_pending_fast::{BatchCounts as PendingFastCounts, FastKind};
use super::super::metal_pending_offlock_v2::{BatchCounts as Po2Counts, Count as Po2Count};
use super::super::metal_pure_slots::{self as pure, Fallback, FastWriteTotals, Index};
use super::super::metal_pure_write_fast::write_live_entry;
use super::super::metal_submit_plan::{DeferredSlot, GuestHoles};
use super::super::metal_va_radix::RadixWindows;
use super::super::metal_view_same::{
    BatchCounts as ViewSameCounts, GuardKind, MissReason, ViewGuard,
};
use super::pure_slots::{PendingV2, WorkerPoolResolver};
use super::{
    DESCRIPTOR_HOLES, FAST_RADIX, FAST_WINDOWS, HeapViews, LiveGuardEnv, LiveWindows, MetalBackend,
    MetalHeap, MetalHeaps, SlotFacts, SlotPublication, SlotWrite, SummedWindows, TYPED_MIRROR,
    ViewSamePrediction, apply_pending_fast_parts, classify_pending_fast_parts,
    effective_guard_kind, entry_now, finish_min_lod,
};

/// Audited read-only + disjoint-per-slot view over `MetalHeaps` and TLS window
/// caches held exclusively by `metal-submit` across one scoped fork-join round.
///
/// SAFETY invariants:
/// 1. `HeapsGuard` is held exclusively by `metal-submit` for the entire
///    duration of the fork-join; no other CPU thread mutates `MetalHeaps`.
/// 2. All `(heap_ptr, slot_index)` pairs dispatched to workers are verified
///    strictly disjoint before fork via [`DisjointVerifier`].
/// 3. In `Mode::Shadow` (`mutate_disjoint == false`), workers perform ZERO
///    writes to any `MetalHeap` field.
/// 4. In `Mode::On` (`mutate_disjoint == true`), workers write ONLY strictly
///    disjoint per-slot cells (`heap.entries[index]`, `heap.freshness` atomic
///    stamp at `index`, `heap.slot_meta` atomic byte via `set_atomic`,
///    `heap.pool_ranges` atomic same-page range cell via
///    `try_set_same_page_disjoint`, `heap.facts` atomic `SlotFactCell` at
///    `index`, and when `VICTORY_METAL_LOCKFREE_HEAP_WT` is active, atomic
///    `WtTable::mark(index)` via `FactsSink::mark_parallel`), and NEVER mutate
///    shared non-atomic maps/vectors/page lists (`pool_ranges` page lists/maps/
///    `long`, `guest_slots`, `gpu_slots`, `tables`, `encoded`, `FlatDirtyLog`).
struct ParOrdinaryCtx<'a> {
    backend: &'a MetalBackend,
    heaps: &'a crate::fx::Map<usize, MetalHeap>,
    encoded: &'a HeapViews,
    windows: Option<&'a FastWindows<Buffer>>,
    radix: &'a RadixWindows<Buffer, u64>,
    typed_mirror: Option<&'a TypedMirror>,
    holes: Option<&'a GuestHoles>,
    backend_id: usize,
    typed_gen: u64,
    slot_index: Index,
    fast_gen: bool,
    flat_v5_on: bool,
    v4_on: bool,
    radix_on: bool,
    clamp: bool,
    ahead_marks: bool,
    rest_marks: bool,
    mutate_disjoint: bool,
}

// SAFETY: See `ParOrdinaryCtx` invariants above; `MetalHeap::entries` is a raw
// pointer whose disjoint per-slot elements are only read or written under
// `HeapsGuard` across strictly disjoint `(heap_ptr, slot_index)` coordinates.
unsafe impl Sync for ParOrdinaryCtx<'_> {}

#[inline]
fn snapshot_slot(heap: &MetalHeap, index: u32) -> Option<ShadowRangeSnap> {
    ShadowRangeSnap::snapshot_ranges(&heap.pool_ranges, &heap.guest_slots, index)
}

/// Shadow-mode prediction paired with its pre-evaluation `SlotMemory` snapshot.
#[derive(Clone, Copy)]
pub(super) struct OrdinaryShadowEntry {
    pub(super) pred: OrdinaryShadowPrediction,
    pub(super) range: Option<ShadowRangeSnap>,
}

#[derive(Clone, Copy)]
pub(super) enum ParOrdinaryOutcome {
    Hit {
        ahead_taken: bool,
        ahead_pool: bool,
        shadow_range: Option<ShadowRangeSnap>,
    },
    PoolKept {
        va: u64,
        bytes: u64,
        pool_memory: SlotMemory,
        key: [u32; 2],
        clamps: super::super::metal_heap::Clamps,
        ahead_stale: bool,
        ahead_pool: bool,
    },
    PoolWrite {
        found: pure::Pure,
        pool_memory: SlotMemory,
        key: [u32; 2],
        table: (u64, u32),
        cross_kind: bool,
        range_done: bool,
        was_direct: bool,
        entry_written: bool,
        live_fence: bool,
        uav: bool,
        clamps: super::super::metal_heap::Clamps,
        ahead_stale: bool,
        ahead_pool: bool,
        facts_dirty: bool,
    },
    DirectWrite {
        entry: DescriptorEntry,
        va: u64,
        bytes: u64,
        key: [u32; 2],
        table: (u64, u32),
        scope: SlotScope,
        is_typed: bool,
        uav: bool,
        cut: bool,
        entry_written: bool,
        window_hit_start: u64,
        was_direct: bool,
        clamps: super::super::metal_heap::Clamps,
        ahead_stale: bool,
        ahead_pool: bool,
        facts_dirty: bool,
        shadow_range: Option<ShadowRangeSnap>,
    },
    Fallback,
}

/// Lock-free record decode for parallel workers: constant/placed records decode
/// directly from words without taking `VIEWS`; table records use
/// `try_table_view_with` (never blocking; `ViewsBusy` returns `None` -> fallback).
#[inline]
fn try_resolve_view_lockfree(key: [u32; 2]) -> Option<(View, Option<u64>, SlotFacts)> {
    let [i, generation] = key;
    if !crate::descriptor::record_is_table(key) {
        let (view, (sampled, facts)) = crate::descriptor::read_inline_view_lockfree(
            i,
            generation,
            |view| (view.clone(), SlotFacts::read(view)),
        )?;
        Some((view, sampled, facts))
    } else {
        match crate::descriptor::try_table_view_with(i, generation, SlotFacts::read) {
            Ok(Some((view, (sampled, facts)))) => Some((view, sampled, facts)),
            Ok(None) | Err(crate::descriptor::ViewsBusy) => None,
        }
    }
}

/// Pure read-only scope calculation matching `metal::resource_slot_scope`.
#[inline]
fn scope_for_view(view: &View, address: Option<u64>, facts: SlotFacts) -> SlotScope {
    if let Some(address) = address {
        let bucket = super::super::metal_retire::texture_bucket(address as usize);
        return SlotScope::Texture(bucket, super::super::metal_retire::texture_epoch(bucket));
    }
    match view {
        View::Shader(resource, _) | View::Unordered(resource, _, _) if facts.buffer.is_none() => {
            let bucket = super::super::metal_retire::texture_bucket(*resource);
            return SlotScope::Texture(bucket, super::super::metal_retire::texture_epoch(bucket));
        }
        View::Placed(_, resource, desc) if desc[1] != 1 => {
            if let Some(texture) =
                crate::resource::texture_at(super::super::metal_views::placed_address(desc), resource)
            {
                let bucket = super::super::metal_retire::texture_bucket(texture as usize);
                return SlotScope::Texture(bucket, super::super::metal_retire::texture_epoch(bucket));
            }
            return SlotScope::Global;
        }
        View::Sampler(_) | View::ConsoleSampler(_) => return SlotScope::Static,
        _ => {}
    }
    SlotScope::Global
}

fn eval_ordinary_slot(
    ctx: &ParOrdinaryCtx<'_>,
    slot: &DeferredSlot,
    pool_resolver: &mut WorkerPoolResolver,
) -> ParOrdinaryOutcome {
    let title = crate::descriptor::heap(slot.heap as crate::object::This);
    let index = slot.index;
    let handle = slot.handle;
    if index >= title.count() {
        return ParOrdinaryOutcome::Fallback;
    }
    let key = crate::descriptor::record_key(handle);
    if let (Some(cache), Some(key)) = (title.metal_slots.get(), key) {
        // In `Mode::Shadow`, snapshot the slot's range `SlotMemory` BEFORE
        // `slot_holds` so a concurrent title-CPU remap during or after the
        // fork-join window is detected accurately at post-serial verification.
        let shadow_range = (!ctx.mutate_disjoint)
            .then(|| ctx.heaps.get(&slot.heap).and_then(|h| snapshot_slot(h, index)))
            .flatten();
        let holds = ctx.backend.slot_holds(cache, index, key);
        if holds {
            let (ahead_taken, ahead_pool) = if ctx.ahead_marks && ctx.mutate_disjoint {
                let taken = cache.stamp(index).is_some_and(SlotStampRef::take_ahead);
                let pool = !ctx.rest_marks || cache.stamp(index).is_some_and(SlotStampRef::is_pool);
                (taken, pool)
            } else {
                (false, false)
            };
            if ctx.ahead_marks && !ctx.mutate_disjoint {
                // Shadow mode must not consume `take_ahead` before serial runs.
                return ParOrdinaryOutcome::Hit { ahead_taken: false, ahead_pool: false, shadow_range };
            }
            return ParOrdinaryOutcome::Hit { ahead_taken, ahead_pool, shadow_range };
        }
    }
    let Some(heap) = ctx.heaps.get(&slot.heap).filter(|h| index < h.count) else {
        return ParOrdinaryOutcome::Fallback;
    };
    let Some(key) = key.filter(|&k| crate::descriptor::record_is_live(k)) else {
        return ParOrdinaryOutcome::Fallback;
    };
    let take_miss_ahead = |ctx: &ParOrdinaryCtx<'_>, title: &crate::descriptor::Heap, index: u32| -> (bool, bool) {
        if ctx.ahead_marks && ctx.mutate_disjoint
            && let Some(cache) = title.metal_slots.get()
            && let Some(st) = cache.stamp(index)
            && st.take_ahead()
        {
            let pool = !ctx.rest_marks || st.is_pool();
            return (true, pool);
        }
        (false, false)
    };

    let Some((view, sampled_address, facts)) = try_resolve_view_lockfree(key) else {
        return ParOrdinaryOutcome::Fallback;
    };
    let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
    let (resolved, pinned, clamps) = pool_resolver.resolve(&view, facts.buffer);

    match resolved {
        Ok((found, pool_memory)) => {
            if pinned || sampled_address.is_some() || ctx.slot_index != Index::Full || found.bytes == 0 {
                return ParOrdinaryOutcome::Fallback;
            }
            let (clean_pool, clean_cross) = if ctx.flat_v5_on && heap.slot_meta.is_enabled() {
                let cp = heap.slot_meta.is_clean_pool(index);
                let cc = !cp && heap.slot_meta.can_fast_cross_to_pool(index);
                (cp, cc)
            } else {
                let cp = heap.pool_ranges.get(index).is_some() && heap.pool_marked.contains(index);
                (cp, false)
            };
            if !clean_pool && !clean_cross {
                return ParOrdinaryOutcome::Fallback;
            }
            // Take `ahead` once BEFORE `keep_pool_publications` can clear it so
            // `PoolKept` `StaleAtSubmit` telemetry matches baseline `pure_pass`
            // (`pure_slots.rs:2088`). From this point on, this branch never
            // returns `Fallback` (if `keep_pool_publications` fails due to a
            // concurrent title write, it falls through cleanly to `PoolWrite`).
            let (ahead_stale, ahead_pool) = take_miss_ahead(ctx, title, index);
            // SAFETY: `index < heap.count` and `HeapsGuard` is held exclusively.
            let old = unsafe { heap.entries.add(index as usize).read() };
            let new_range = (found.va, found.va.wrapping_add(found.bytes));

            if clean_pool
                && ctx.fast_gen
                && old == found.entry
                && heap.pool_ranges.get(index) == Some(new_range)
                && heap.pool_ranges.key(index) == Some(key)
                && heap.tables.as_ref().is_none_or(|t| t.tables.get(index) == facts.table)
            {
                let same_stamp = |s: SlotStampRef<'_>| {
                    s.is_pool_publication(key, found.va, found.bytes, pool_memory)
                };
                let stands = heap.freshness.stamp(index).is_some_and(same_stamp)
                    && heap.freshness.shadow_stamp(index).is_none_or(same_stamp);
                if stands
                    && (!ctx.mutate_disjoint
                        || SlotStampRef::keep_pool_publications(
                            heap.freshness.stamp(index),
                            heap.freshness.shadow_stamp(index),
                            key,
                            found.va,
                            found.bytes,
                            pool_memory,
                        ))
                {
                    return ParOrdinaryOutcome::PoolKept {
                        va: found.va,
                        bytes: found.bytes,
                        pool_memory,
                        key,
                        clamps,
                        ahead_stale,
                        ahead_pool,
                    };
                }
            }

            let entry_written = old != found.entry;
            let live_fence = entry_written && old != DescriptorEntry::NULL;
            let was_direct = clean_cross && heap.slot_meta.is_clean_direct(index);
            let mut facts_dirty = false;
            let mut range_done = false;
            if ctx.mutate_disjoint {
                facts_dirty = heap.facts.mark_parallel(index);
                if clean_pool {
                    range_done = heap.pool_ranges.try_set_same_page_disjoint(
                        index,
                        found.va,
                        found.va + found.bytes,
                        key,
                        &mut facts_dirty,
                    );
                }
                if let Some(st) = heap.freshness.stamp(index)
                    && st.is_published()
                {
                    st.invalidate_locked();
                }
                if let Some(sh) = heap.freshness.shadow_stamp(index)
                    && sh.is_published()
                {
                    sh.invalidate_locked();
                }
                heap.freshness.mark_stale(index);
                if entry_written {
                    // SAFETY: strictly disjoint `(slot.heap, index)` under `HeapsGuard`.
                    unsafe {
                        let dst = heap.entries.add(index as usize);
                        if old == DescriptorEntry::NULL {
                            dst.write(found.entry);
                        } else {
                            write_live_entry(dst, found.entry);
                        }
                    }
                }
                if clean_cross && heap.slot_meta.is_enabled() {
                    heap.slot_meta.set_atomic(index, SlotTag::Pool, 0);
                }
                heap.freshness.publish(
                    index,
                    key,
                    1,
                    None,
                    SlotScope::Pool(found.va, found.bytes, pool_memory),
                );
            }
            ParOrdinaryOutcome::PoolWrite {
                found,
                pool_memory,
                key,
                table: facts.table,
                cross_kind: clean_cross,
                range_done,
                was_direct,
                entry_written,
                live_fence,
                uav,
                clamps,
                ahead_stale,
                ahead_pool,
                facts_dirty,
            }
        }
        Err(Fallback::Direct | Fallback::Typed)
            if ctx.v4_on
                && ctx.flat_v5_on
                && heap.slot_meta.is_enabled()
                && heap.slot_meta.can_fast_direct(index) =>
        {
            let Ok(recipe) = super::super::metal_prepare_ordinary::project_for(
                &view,
                facts.buffer,
                sampled_address,
                facts.table,
                ctx.clamp,
                true,
            ) else {
                return ParOrdinaryOutcome::Fallback;
            };
            // Match `MetalBackend::descriptor_window_hit` (`prepare_ordinary.rs:105-113`):
            // check `DESCRIPTOR_HOLES`, `FAST_WINDOWS` presence, Direct + non-pool +
            // non-guest wrapper, and title memory generation stability.
            let generation = super::super::title_memory::title_memory_generation();
            if ctx.holes.is_none_or(|holes| holes.contains(recipe.va, recipe.bytes, generation)) {
                return ParOrdinaryOutcome::Fallback;
            }
            if ctx.windows.is_none() {
                return ParOrdinaryOutcome::Fallback;
            }
            // Lock-free read-only window lookup (`FAST_RADIX` then `FAST_WINDOWS`).
            let hit_pair = if ctx.radix_on {
                ctx.radix
                    .lookup_readonly(recipe.va, recipe.bytes, &SummedWindows)
                    .or_else(|| ctx.windows.and_then(|w| w.lookup_readonly(recipe.va, recipe.bytes, &LiveWindows)))
            } else {
                ctx.windows.and_then(|w| w.lookup_readonly(recipe.va, recipe.bytes, &LiveWindows))
            };
            let Some((hit, window_hit_start)) = hit_pair else {
                return ParOrdinaryOutcome::Fallback;
            };
            if !hit.direct || hit.buffer.in_pool() || hit.buffer.guest {
                return ParOrdinaryOutcome::Fallback;
            }
            if super::super::title_memory::title_memory_generation() != generation {
                return ParOrdinaryOutcome::Fallback;
            }
            let gpu = hit.buffer.gpu_address + hit.offset;
            if gpu == 0 {
                return ParOrdinaryOutcome::Fallback;
            }
            let scope = SlotScope::Range(hit.check.0, hit.check.1 - hit.check.0, hit.memory);
            let (entry, is_typed) = if let Some(format) = recipe.format {
                let Some(mirror) = ctx.typed_mirror else {
                    return ParOrdinaryOutcome::Fallback;
                };
                let Some(words) = mirror.get_readonly(ctx.backend_id, ctx.typed_gen, (gpu, recipe.bytes, format)) else {
                    return ParOrdinaryOutcome::Fallback;
                };
                (MetalBackend::words_entry(words), true)
            } else {
                (DescriptorEntry::buffer(gpu, recipe.bytes), false)
            };
            if ctx.encoded.records.contains_key(&key) {
                return ParOrdinaryOutcome::Fallback;
            }
            // SAFETY: `index < heap.count`, `HeapsGuard` held.
            let old = unsafe { heap.entries.add(index as usize).read() };
            let old_is_texture = old.gpu_va == 0 && old.texture_view_id != 0;
            if old_is_texture || entry.gpu_va == 0 {
                return ParOrdinaryOutcome::Fallback;
            }
            let (ahead_stale, ahead_pool) = take_miss_ahead(ctx, title, index);
            let entry_written = old != entry;
            let was_direct = heap.slot_meta.is_clean_direct(index);
            let mut facts_dirty = false;
            if ctx.mutate_disjoint {
                facts_dirty = heap.facts.mark_parallel(index);
                heap.freshness.invalidate(index);
                if entry_written {
                    // SAFETY: strictly disjoint `(slot.heap, index)` under `HeapsGuard`.
                    unsafe { write_live_entry(heap.entries.add(index as usize), entry) };
                }
                if heap.slot_meta.is_enabled() {
                    heap.slot_meta.set_atomic(
                        index,
                        SlotTag::from_entry_words(MetalBackend::entry_words(entry)),
                        0,
                    );
                }
            }
            let shadow_range = (!ctx.mutate_disjoint).then_some(ShadowRangeSnap {
                va: hit.check.0,
                bytes: hit.check.1.saturating_sub(hit.check.0),
                mem: hit.memory,
                is_pool: false,
            });
            ParOrdinaryOutcome::DirectWrite {
                entry,
                va: recipe.va,
                bytes: recipe.bytes,
                key,
                table: recipe.table,
                scope,
                is_typed,
                uav: recipe.uav,
                cut: recipe.cut,
                entry_written,
                window_hit_start,
                was_direct,
                clamps,
                ahead_stale,
                ahead_pool,
                facts_dirty,
                shadow_range,
            }
        }
        Err(_) => ParOrdinaryOutcome::Fallback,
    }
}

/// Scratch buffers owned by `BoundaryScratch` for W12-310 (zero per-frame alloc).
#[derive(Default)]
pub(super) struct ParSyncScratch {
    pub(super) ordinary_slots: Vec<DeferredSlot>,
    pub(super) ordinary_outcomes: Vec<ParOrdinaryOutcome>,
    pub(super) fallback_requests: Vec<(usize, u32, u64)>,
    pub(super) inline_published: Vec<(usize, u32)>,
    pub(super) deferred_publish: Vec<(usize, u32, SlotPublication)>,
    pub(super) verifier: DisjointVerifier,
}

impl MetalBackend {
    /// Runs `VICTORY_METAL_PARALLEL_SYNC_HEAP` parallel `deferred_ordinary`.
    ///
    /// Returns `Some((is_active, pre_epoch, shadow_predictions))`:
    /// - `None` when the lever is off, ineligible (diagnostic shadow sub-lever),
    ///   or below `MIN_SLOTS_FOR_PARALLEL` (caller runs baseline untouched!).
    /// - In `Mode::On`: parallel worker phase + deterministic commit already
    ///   completed for all parallel-handled slots; caller only runs `fallbacks`
    ///   through the existing serial `pure_pass` + `refresh_slots_locked`, then
    ///   appends `par_scratch.deferred_publish` iff `pre_epoch == epoch` (or
    ///   drops it and invalidates `inline_published` when `pre_epoch != epoch`).
    /// - In `Mode::Shadow`: workers ran read-only into scratch; caller runs the
    ///   full baseline serial path + `publish_slots`, then calls
    ///   [`Self::verify_parallel_ordinary_shadow`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_parallel_deferred_ordinary(
        &self,
        plan: &super::super::metal_submit_plan::BoundarySlots,
        state: &mut MetalHeaps,
        profile: &mut Option<DeferredRefreshBatch>,
        par_scratch: &mut ParSyncScratch,
        v4_commit_on: bool,
    ) -> Option<(bool, u64, Vec<OrdinaryShadowEntry>)> {
        let mode = par_sync::mode();
        if mode == Mode::Off || v4_commit_on {
            return None;
        }
        let pure_mode = pure::mode();
        if pure_mode != pure::Mode::Active {
            return None;
        }
        let pin_setting = super::super::metal_direct_pin::setting();
        if pin_setting != super::super::metal_direct_pin::Pin::Off
            || super::super::metal_direct_census::on()
            || super::super::metal_prepare_ordinary::mode() == super::super::metal_prepare_ordinary::Mode::Shadow
            || pure::lean() == pure::Lean::Shadow
            || super::super::metal_pure_page_cache::pure_page_cache_mode()
                == super::super::metal_pure_page_cache::PurePageCacheMode::Shadow
            || super::super::metal_pure_write_fast::mode() == super::super::metal_pure_write_fast::Mode::Shadow
            || super::pending_stamps() == super::PendingStamps::Shadow
            || flat_v5::shadow()
            || fast_v4::mode() == fast_v4::Mode::Shadow
            || super::super::metal_refresh_ahead::mode() == super::super::metal_refresh_ahead::Mode::PoolVerify
        {
            return None;
        }

        par_scratch.ordinary_slots.clear();
        par_scratch.ordinary_slots.extend(plan.ordinary().copied());
        let raw_len = par_scratch.ordinary_slots.len();
        if raw_len < MIN_SLOTS_FOR_PARALLEL {
            par_sync::note_ordinary_batch(false, 0, raw_len as u64);
            return None;
        }

        // Verify disjointness (or preserve strict last-writer-wins if any caller had duplicates).
        if let DisjointCheck::Deduped(winners) = par_scratch
            .verifier
            .check_or_dedup(par_scratch.ordinary_slots.iter().map(|s| (s.heap, s.index)))
        {
            let deduped: Vec<DeferredSlot> =
                winners.into_iter().map(|i| par_scratch.ordinary_slots[i]).collect();
            par_scratch.ordinary_slots = deduped;
        }

        let count = par_scratch.ordinary_slots.len();
        if count < MIN_SLOTS_FOR_PARALLEL {
            par_sync::note_ordinary_batch(false, 0, count as u64);
            return None;
        }

        let pre_epoch = self.heap_epoch.load(Ordering::Acquire);
        let memory = SlotMemory::now();
        let backend_id = std::ptr::from_ref(self) as usize;
        let typed_gen = self.typed_evict_gen.load(Ordering::Acquire);
        // Sync TLS `TYPED_MIRROR` once on `metal-submit` before borrowing read-only.
        TYPED_MIRROR.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut()
                && let Some(mirror) = guard.as_mut()
            {
                mirror.sync(backend_id, typed_gen);
            }
        });

        let slot_index = pure::index();
        let fast_gen = crate::descriptor::pure_slot_fast_gen();
        let flat_v5_on = flat_v5::on();
        let v4_on = fast_v4::on();
        let radix_on = super::super::metal_va_radix::enabled();
        let clamp = crate::descriptor::raw_view::clamp_enabled();
        let ahead_marks = super::super::metal_refresh_ahead::enabled();
        let rest_marks = ahead_marks && super::super::metal_refresh_ahead::rest_write();
        let mutate_disjoint = matches!(mode, Mode::On(_));

        par_scratch.ordinary_outcomes.clear();
        par_scratch
            .ordinary_outcomes
            .resize(count, ParOrdinaryOutcome::Fallback);

        let pool = par_sync::global_pool();
        let slots_slice = par_scratch.ordinary_slots.as_slice();
        let outcomes_slice = par_scratch.ordinary_outcomes.as_mut_slice();

        let forked = FAST_WINDOWS.with(|fw_cell| {
            let fw_borrow = fw_cell.try_borrow().ok();
            let fw_ref = fw_borrow.as_ref().and_then(|g| g.as_ref());
            FAST_RADIX.with(|fr_cell| {
                let Ok(fr_borrow) = fr_cell.try_borrow() else {
                    return false;
                };
                TYPED_MIRROR.with(|tm_cell| {
                    let tm_borrow = tm_cell.try_borrow().ok();
                    let tm_ref = tm_borrow.as_ref().and_then(|g| g.as_ref());
                    DESCRIPTOR_HOLES.with(|dh_cell| {
                        let dh_borrow = dh_cell.try_borrow().ok();
                        let dh_ref = dh_borrow.as_deref();
                        let ctx = ParOrdinaryCtx {
                            backend: self,
                            heaps: &state.heaps,
                            encoded: &state.encoded,
                            windows: fw_ref,
                            radix: &fr_borrow,
                            typed_mirror: tm_ref,
                            holes: dh_ref,
                            backend_id,
                            typed_gen,
                            slot_index,
                            fast_gen,
                            flat_v5_on,
                            v4_on,
                            radix_on,
                            clamp,
                            ahead_marks,
                            rest_marks,
                            mutate_disjoint,
                        };
                        let ctx_ref = &ctx;
                        pool.parallel_fill_slice(outcomes_slice, |_worker_id, start, sub| {
                            let mut pool_resolver = WorkerPoolResolver::new(ctx_ref.slot_index);
                            for (i, out) in sub.iter_mut().enumerate() {
                                *out = eval_ordinary_slot(
                                    ctx_ref,
                                    &slots_slice[start + i],
                                    &mut pool_resolver,
                                );
                            }
                        })
                    })
                })
            })
        });

        // Shadow mode: record predictions and let the caller execute untouched serial.
        if mode == Mode::Shadow {
            let mut preds = Vec::with_capacity(count);
            let mut par_count = 0u64;
            let mut fb_count = 0u64;
            for (slot, out) in par_scratch
                .ordinary_slots
                .iter()
                .zip(par_scratch.ordinary_outcomes.iter())
            {
                match *out {
                    ParOrdinaryOutcome::Hit { shadow_range, .. } => {
                        par_count += 1;
                        let actual = state
                            .heaps
                            .get(&slot.heap)
                            .and_then(|h| entry_now(h, slot.index))
                            .map(Self::entry_words)
                            .unwrap_or([0; 3]);
                        let meta = state
                            .heaps
                            .get(&slot.heap)
                            .map_or(0, |h| h.slot_meta.get(slot.index));
                        preds.push(OrdinaryShadowEntry {
                            pred: OrdinaryShadowPrediction {
                                heap_ptr: slot.heap,
                                index: slot.index,
                                entry_words: actual,
                                slot_meta: meta,
                                expects_published: true,
                                key: crate::descriptor::record_key(slot.handle).unwrap_or([0, 0]),
                                is_fallback: false,
                            },
                            range: shadow_range,
                        });
                    }
                    ParOrdinaryOutcome::PoolKept { va, bytes, pool_memory, key, .. } => {
                        par_count += 1;
                        let actual = state
                            .heaps
                            .get(&slot.heap)
                            .and_then(|h| entry_now(h, slot.index))
                            .map(Self::entry_words)
                            .unwrap_or([0; 3]);
                        preds.push(OrdinaryShadowEntry {
                            pred: OrdinaryShadowPrediction {
                                heap_ptr: slot.heap,
                                index: slot.index,
                                entry_words: actual,
                                slot_meta: pack_meta(SlotTag::Pool, 0),
                                expects_published: true,
                                key,
                                is_fallback: false,
                            },
                            range: (bytes != 0).then_some(ShadowRangeSnap {
                                va,
                                bytes,
                                mem: pool_memory,
                                is_pool: true,
                            }),
                        });
                    }
                    ParOrdinaryOutcome::PoolWrite { found, pool_memory, key, .. } => {
                        par_count += 1;
                        preds.push(OrdinaryShadowEntry {
                            pred: OrdinaryShadowPrediction {
                                heap_ptr: slot.heap,
                                index: slot.index,
                                entry_words: Self::entry_words(found.entry),
                                slot_meta: pack_meta(SlotTag::Pool, 0),
                                expects_published: true,
                                key,
                                is_fallback: false,
                            },
                            range: (found.bytes != 0).then_some(ShadowRangeSnap {
                                va: found.va,
                                bytes: found.bytes,
                                mem: pool_memory,
                                is_pool: true,
                            }),
                        });
                    }
                    ParOrdinaryOutcome::DirectWrite { entry, key, shadow_range, .. } => {
                        par_count += 1;
                        let tag = SlotTag::from_entry_words(Self::entry_words(entry));
                        preds.push(OrdinaryShadowEntry {
                            pred: OrdinaryShadowPrediction {
                                heap_ptr: slot.heap,
                                index: slot.index,
                                entry_words: Self::entry_words(entry),
                                slot_meta: pack_meta(tag, 0),
                                expects_published: true,
                                key,
                                is_fallback: false,
                            },
                            range: shadow_range,
                        });
                    }
                    ParOrdinaryOutcome::Fallback => {
                        fb_count += 1;
                        preds.push(OrdinaryShadowEntry {
                            pred: OrdinaryShadowPrediction {
                                heap_ptr: slot.heap,
                                index: slot.index,
                                entry_words: [0; 3],
                                slot_meta: 0,
                                expects_published: false,
                                key: [0, 0],
                                is_fallback: true,
                            },
                            range: None,
                        });
                    }
                }
            }
            par_sync::note_ordinary_batch(forked, par_count, fb_count);
            return Some((false, pre_epoch, preds));
        }

        // Active Mode::On: deterministic post-join commit on `metal-submit`.
        par_scratch.fallback_requests.clear();
        par_scratch.inline_published.clear();
        par_scratch.deferred_publish.clear();
        let mut fast_counts = FastWriteTotals::default();
        let mut window_hits_to_mark: Vec<u64> = Vec::new();
        let mut par_count = 0u64;
        let mut fb_count = 0u64;
        let batch_write = pure::batch_write();

        for (slot, out) in par_scratch
            .ordinary_slots
            .iter()
            .zip(par_scratch.ordinary_outcomes.iter())
        {
            match *out {
                ParOrdinaryOutcome::Hit { ahead_taken, ahead_pool, .. } => {
                    par_count += 1;
                    if ahead_taken {
                        let (c, rest, _) =
                            super::super::metal_refresh_ahead::ahead_mark(true, ahead_pool, rest_marks);
                        super::super::metal_refresh_ahead::count(c, 1);
                        if let Some(rest) = rest {
                            super::super::metal_refresh_ahead::count(rest, 1);
                        }
                    }
                    if let Some(prof) = profile.as_mut() {
                        prof.hit(DeferredKind::Ordinary);
                    }
                }
                ParOrdinaryOutcome::PoolKept { clamps, ahead_stale, ahead_pool, .. } => {
                    par_count += 1;
                    if ahead_stale {
                        let (c, rest, _) =
                            super::super::metal_refresh_ahead::ahead_mark(false, ahead_pool, rest_marks);
                        super::super::metal_refresh_ahead::count(c, 1);
                        if let Some(rest) = rest {
                            super::super::metal_refresh_ahead::count(rest, 1);
                        }
                    }
                    clamps.count();
                    fast_counts.pure_was_pool += 1;
                    fast_counts.pure_fast_safe += 1;
                    par_scratch.inline_published.push((slot.heap, slot.index));
                    if flat_v5_on {
                        flat_v5::count_fast(flat_v5::Count::SameKindFast, 1);
                    }
                    if let Some(prof) = profile.as_mut() {
                        prof.miss(DeferredKind::Ordinary, DeferredMiss::Buffer, false, true);
                    }
                }
                ParOrdinaryOutcome::PoolWrite {
                    found,
                    key,
                    table,
                    cross_kind,
                    range_done,
                    was_direct,
                    entry_written,
                    live_fence,
                    uav,
                    clamps,
                    ahead_stale,
                    ahead_pool,
                    facts_dirty,
                    ..
                } => {
                    par_count += 1;
                    if ahead_stale {
                        let (c, rest, _) =
                            super::super::metal_refresh_ahead::ahead_mark(false, ahead_pool, rest_marks);
                        super::super::metal_refresh_ahead::count(c, 1);
                        if let Some(rest) = rest {
                            super::super::metal_refresh_ahead::count(rest, 1);
                        }
                    }
                    clamps.count();
                    if uav {
                        super::super::metal_depth_uav_scope::note_gpu_write_range(
                            found.va,
                            Some(found.bytes),
                        );
                    }
                    if let Some(heap) = state.heaps.get_mut(&slot.heap) {
                        if facts_dirty {
                            heap.facts.extend_flat_dirty(&[slot.index]);
                        }
                        if cross_kind {
                            if heap.guest_slots.key(slot.index).is_some() {
                                heap.guest_slots.update(slot.index, None);
                            }
                            let outcome = heap.pool_ranges.set_counted(
                                slot.index,
                                Some(((found.va, found.va + found.bytes), key)),
                                batch_write,
                            );
                            if outcome.pushed {
                                fast_counts.pool_page_pushes += 1;
                            }
                            if outcome.compacted {
                                fast_counts.pool_page_compacts += 1;
                            }
                            if was_direct && heap.gpu_slots.key(slot.index).is_some() {
                                heap.gpu_slots.update(slot.index, None);
                            }
                            heap.pool_marked.set(slot.index);
                            if let Some(tables) = &mut heap.tables {
                                tables.tables.set_if_changed(slot.index, table.0, table.1);
                                tables.tables.set_min_lod_if_changed(slot.index, 0.0);
                            }
                            if heap.slot_meta.is_enabled() {
                                flat_v5::count_fast(flat_v5::Count::CrossKindFast, 1);
                            }
                        } else {
                            fast_counts.pure_was_pool += 1;
                            fast_counts.pure_fast_safe += 1;
                            if !range_done {
                                let outcome = heap.pool_ranges.set_pool_fast_memo(
                                    slot.index,
                                    found.va,
                                    found.va + found.bytes,
                                    key,
                                    batch_write,
                                );
                                if outcome.pushed {
                                    fast_counts.pool_page_pushes += 1;
                                }
                                if outcome.compacted {
                                    fast_counts.pool_page_compacts += 1;
                                }
                                if outcome.memo_hit {
                                    fast_counts.pool_page_memo_hits += 1;
                                }
                            }
                            if let Some(tables) = &mut heap.tables {
                                tables.tables.set_if_changed(slot.index, table.0, table.1);
                            }
                            if heap.slot_meta.is_enabled() {
                                flat_v5::count_fast(flat_v5::Count::SameKindFast, 1);
                            }
                        }
                        if live_fence {
                            fast_counts.pure_live_fences += 1;
                        }
                    }
                    par_scratch.inline_published.push((slot.heap, slot.index));
                    if let Some(prof) = profile.as_mut() {
                        prof.miss(DeferredKind::Ordinary, DeferredMiss::Buffer, entry_written, true);
                    }
                }
                ParOrdinaryOutcome::DirectWrite {
                    entry,
                    va,
                    bytes,
                    key,
                    table,
                    scope,
                    is_typed,
                    uav,
                    cut,
                    entry_written,
                    window_hit_start,
                    was_direct,
                    clamps,
                    ahead_stale,
                    ahead_pool,
                    facts_dirty,
                    ..
                } => {
                    par_count += 1;
                    if ahead_stale {
                        let (c, rest, _) =
                            super::super::metal_refresh_ahead::ahead_mark(false, ahead_pool, rest_marks);
                        super::super::metal_refresh_ahead::count(c, 1);
                        if let Some(rest) = rest {
                            super::super::metal_refresh_ahead::count(rest, 1);
                        }
                    }
                    clamps.count();
                    window_hits_to_mark.push(window_hit_start);
                    if let Some(heap) = state.heaps.get_mut(&slot.heap) {
                        if facts_dirty {
                            heap.facts.extend_flat_dirty(&[slot.index]);
                        }
                        let guest_range = (va, va.saturating_add(bytes));
                        if !heap.guest_slots.replace_key(slot.index, guest_range, key) {
                            heap.guest_slots.update(slot.index, Some((guest_range, key)));
                        }
                        if !was_direct {
                            heap.pool_ranges.set(slot.index, None);
                        }
                        let gpu_range = (entry.gpu_va, entry.gpu_va.saturating_add(1));
                        if !heap.gpu_slots.replace_key(slot.index, gpu_range, key) {
                            heap.gpu_slots.update(slot.index, Some((gpu_range, key)));
                        }
                        if let Some(tables) = &mut heap.tables {
                            tables.tables.set(slot.index, table.0, table.1);
                        }
                        finish_min_lod(heap, slot.index, entry, false);
                        if heap.slot_meta.is_enabled() {
                            flat_v5::count_fast(
                                if was_direct {
                                    flat_v5::Count::SameKindFast
                                } else {
                                    flat_v5::Count::CrossKindFast
                                },
                                1,
                            );
                            flat_v5::count_fast(flat_v5::Count::DirectSinglePass, 1);
                        }
                    }
                    if is_typed {
                        fast_v4::count(fast_v4::Count::TypedMirrorHits, 1);
                    }
                    fast_v4::count(fast_v4::Count::WindowHits, 1);
                    fast_v4::count(fast_v4::Count::FastWrites, 1);
                    if uav {
                        super::super::metal_depth_uav_scope::note_gpu_write_range(va, Some(bytes));
                    }
                    {
                        use super::super::metal_dual_name::{Site, at, note_resolved};
                        if is_typed {
                            note_resolved(va, bytes, entry.gpu_va);
                        } else {
                            at(Site::Slot, uav, || note_resolved(va, bytes, entry.gpu_va));
                        }
                    }
                    if cut {
                        super::super::metal_picture::count(
                            super::super::metal_picture::Count::BufferViewCut,
                            1,
                        );
                    }
                    par_scratch
                        .deferred_publish
                        .push((slot.heap, slot.index, (key, Some(memory), scope)));
                    if let Some(prof) = profile.as_mut() {
                        prof.miss(DeferredKind::Ordinary, DeferredMiss::Buffer, entry_written, true);
                    }
                }
                ParOrdinaryOutcome::Fallback => {
                    fb_count += 1;
                    par_scratch.fallback_requests.push((slot.heap, slot.index, slot.handle));
                }
            }
        }

        if !window_hits_to_mark.is_empty() {
            FAST_WINDOWS.with(|fw_cell| {
                if let Ok(mut fw_guard) = fw_cell.try_borrow_mut()
                    && let Some(windows) = fw_guard.as_mut()
                {
                    for start in window_hits_to_mark {
                        windows.mark_hit_exact(start);
                    }
                }
            });
        }
        pure::FAST_WRITE_COUNTS.add(&fast_counts);
        par_sync::note_ordinary_batch(forked, par_count, fb_count);
        Some((true, pre_epoch, Vec::new()))
    }

    /// `Mode::Shadow` post-serial comparator for `deferred_ordinary`.
    /// Must run AFTER `publish_slots` completes so `DirectWrite` slots queued
    /// into `publish` have their stamps published just like `Hit`/`Pool` slots.
    pub(super) fn verify_parallel_ordinary_shadow(
        &self,
        preds: &[OrdinaryShadowEntry],
        state: &MetalHeaps,
        epoch_stable: bool,
        moved_slots: &par_sync::ShadowMovedSlots,
    ) {
        for entry in preds {
            let pred = &entry.pred;
            if pred.is_fallback {
                continue;
            }
            let Some(heap) = state.heaps.get(&pred.heap_ptr) else {
                continue;
            };
            let actual_entry = entry_now(heap, pred.index)
                .map(Self::entry_words)
                .unwrap_or([0; 3]);
            let actual_meta = heap.slot_meta.is_enabled().then(|| heap.slot_meta.get(pred.index));
            let actual_published = !epoch_stable
                || heap
                    .freshness
                    .stamp(pred.index)
                    .is_some_and(SlotStampRef::is_published);
            if pred.entry_words == actual_entry
                && actual_meta.is_none_or(|m| m == pred.slot_meta)
                && (!pred.expects_published || actual_published)
            {
                continue;
            }
            let race = ShadowRaceContext {
                slot_range_moved: entry.range.is_some_and(ShadowRangeSnap::has_moved),
                serial_hit_moved: moved_slots.contains(pred.heap_ptr, pred.index),
                key_died: pred.key != [0, 0] && !crate::descriptor::record_is_live(pred.key),
            };
            let _ = check_ordinary_shadow_with_race(
                pred,
                actual_entry,
                actual_meta,
                actual_published,
                race,
            );
        }
    }

    /// Parallel `publish_slots` when `VICTORY_METAL_PARALLEL_SYNC_HEAP=N` is active
    /// and `publish` has `>= MIN_SLOTS_FOR_PARALLEL` disjoint destinations.
    pub(super) fn publish_slots_parallel(
        &self,
        state: &MetalHeaps,
        epoch: u64,
        publish: &[(usize, u32, SlotPublication)],
        verifier: &mut DisjointVerifier,
    ) -> bool {
        if !par_sync::is_on() || publish.len() < MIN_SLOTS_FOR_PARALLEL {
            return false;
        }
        if !matches!(
            verifier.check_or_dedup(publish.iter().map(|&(h, idx, _)| (h, idx))),
            DisjointCheck::AllUnique
        ) {
            return false;
        }
        struct PubCtx<'a> {
            heaps: &'a crate::fx::Map<usize, MetalHeap>,
            publish: &'a [(usize, u32, SlotPublication)],
            epoch: u64,
        }
        // SAFETY: `HeapsGuard` held exclusively; `publish` destinations are verified
        // strictly disjoint; `freshness.publish` writes only per-slot atomic stamps.
        unsafe impl Sync for PubCtx<'_> {}

        let ctx = PubCtx {
            heaps: &state.heaps,
            publish,
            epoch,
        };
        let ctx_ref = &ctx;
        let pool = par_sync::global_pool();
        pool.parallel_for_chunks(publish.len(), MIN_SLOTS_FOR_PARALLEL, |_wid, range| {
            let mut hot: Option<(usize, &MetalHeap)> = None;
            for &(heap_ptr, index, (key, memory, scope)) in &ctx_ref.publish[range] {
                let heap = match hot {
                    Some((ptr, heap)) if ptr == heap_ptr => heap,
                    _ => {
                        let heap = &ctx_ref.heaps[&heap_ptr];
                        hot = Some((heap_ptr, heap));
                        heap
                    }
                };
                heap.freshness.publish(index, key, ctx_ref.epoch, memory, scope);
            }
        });
        true
    }
}

// ---------------------------------------------------------------------------
// Parallel `hs_pending` (`submit_heap_sync`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(super) enum ParPendingOutcome {
    Skip,
    Held {
        shadow_entry: [u64; 3],
        shadow_range: Option<ShadowRangeSnap>,
        shadow_key: [u32; 2],
    },
    PoolTaken {
        found: pure::Pure,
        pool_memory: SlotMemory,
        key: [u32; 2],
        table: (u64, u32),
        cross_kind: bool,
        range_done: bool,
        was_direct: bool,
        live_fence: bool,
        uav: bool,
        clamps: super::super::metal_heap::Clamps,
        facts_dirty: bool,
        v2_kind: hpv2::Kind,
    },
    FastSafe {
        pred: ViewSamePrediction,
        class: Option<usize>,
        before: Option<DescriptorEntry>,
        v2_refused: Option<(hpv2::Kind, Fallback)>,
        shadow_range: Option<ShadowRangeSnap>,
    },
    Fallback,
}

struct ParPendingCtx<'a> {
    backend: &'a MetalBackend,
    title: &'static crate::descriptor::Heap,
    heap: &'a MetalHeap,
    env: &'a LiveGuardEnv,
    stamps_on: bool,
    profiling: bool,
    pending_fast_on: bool,
    pending_v2_on: bool,
    cbv_write_through: bool,
    hpf_active: bool,
    slot_index: Index,
    flat_v5_on: bool,
    mutate_disjoint: bool,
}

// SAFETY: `HeapsGuard` held exclusively; pending `indices` are verified strictly
// disjoint; workers perform read-only `try_predict_view_same` / `WorkerPoolResolver`
// + optional strictly disjoint per-slot writes (`heap.entries[index]`, atomic
// `freshness`, atomic `slot_meta`, atomic same-page `pool_ranges`, atomic `facts`)
// in `Mode::On`.
unsafe impl Sync for ParPendingCtx<'_> {}

#[allow(clippy::too_many_arguments)]
fn try_predict_view_same_lockfree(
    heap: &MetalHeap,
    index: u32,
    old: DescriptorEntry,
    key: Option<[u32; 2]>,
    env: &LiveGuardEnv,
    stamps_on: bool,
    decoded: Option<&(View, Option<u64>, SlotFacts)>,
    capture_shadow_range: bool,
) -> Result<(ViewSamePrediction, Option<ShadowRangeSnap>), MissReason> {
    if old == DescriptorEntry::NULL {
        return Err(MissReason::Uncached);
    }
    let Some(key) = key.filter(|&k| crate::descriptor::record_is_live(k)) else {
        return Err(MissReason::Uncached);
    };
    let Some(cached) = heap.view_same.get(index) else {
        return Err(MissReason::Uncached);
    };
    if [old.gpu_va, old.texture_view_id, old.metadata] != cached.entry {
        return Err(MissReason::Entry);
    }
    let guard_kind = effective_guard_kind(cached.guard, heap, index);
    if guard_kind == GuardKind::BufferPool {
        return Err(MissReason::PoolExcluded);
    }
    let mut decoded_scope = None;
    let key_matched = if key == cached.key {
        true
    } else {
        if let Some((view, addr, facts)) = decoded {
            if *view != cached.view || *addr != cached.sampled_address {
                return Err(MissReason::View);
            }
            if stamps_on {
                decoded_scope = Some(scope_for_view(view, *addr, *facts));
            }
        } else {
            let Some((view, addr, facts)) = try_resolve_view_lockfree(key) else {
                return Err(MissReason::View);
            };
            if view != cached.view || addr != cached.sampled_address {
                return Err(MissReason::View);
            }
            if stamps_on {
                decoded_scope = Some(scope_for_view(&view, addr, facts));
            }
        }
        false
    };
    cached.guard.holds_detailed(env)?;
    let Some(kind) =
        classify_pending_fast_parts(heap, index, old, old, cached.sampled_address, cached.guest_range)
    else {
        return Err(MissReason::Classify);
    };
    let scope = if stamps_on {
        let base_scope = if let Some(s) = decoded_scope {
            s
        } else if let Some((view, addr, facts)) = decoded {
            scope_for_view(view, *addr, *facts)
        } else {
            let Some((view, addr, facts)) = try_resolve_view_lockfree(key) else {
                return Err(MissReason::View);
            };
            scope_for_view(&view, addr, facts)
        };
        match (base_scope, cached.guard) {
            (SlotScope::Global, ViewGuard::Buffer { check_at, check_len, memory, .. }) => {
                SlotScope::Range(check_at, check_len, memory)
            }
            (s, _) => s,
        }
    } else {
        SlotScope::Global
    };
    let shadow_range = if capture_shadow_range {
        match cached.guard {
            ViewGuard::Buffer { check_at, check_len, memory, .. } if check_len != 0 => {
                Some(ShadowRangeSnap {
                    va: check_at,
                    bytes: check_len,
                    mem: memory,
                    is_pool: false,
                })
            }
            _ => None,
        }
    } else {
        None
    };
    Ok((
        ViewSamePrediction {
            key,
            key_matched,
            entry: old,
            table_as: cached.table_as,
            sampled_address: cached.sampled_address,
            guest_range: cached.guest_range,
            kind,
            guard_kind,
            scope,
        },
        shadow_range,
    ))
}

/// `Mode::Shadow` state carried from [`MetalBackend::try_parallel_hs_pending`]
/// across the untouched serial pending loop to [`MetalBackend::verify_parallel_pending_shadow`].
pub(super) struct ParHsShadow {
    pub(super) indices: Vec<u32>,
    pub(super) outcomes: Vec<ParPendingOutcome>,
    pub(super) safe_flags: Vec<bool>,
    pub(super) taken_flags: Vec<bool>,
    pub(super) moved_flags: Vec<bool>,
    pub(super) forked: bool,
}

impl MetalBackend {
    /// Runs `VICTORY_METAL_PARALLEL_SYNC_HEAP` parallel `hs_pending` over one
    /// heap's combined `early` (`VICTORY_METAL_PENDING_OFFLOCK_V2=1`) and
    /// `late_only` pending slots, supporting both `VICTORY_METAL_HS_PENDING_V2=1`
    /// (`PoolTaken`) and `view_same` (`FastSafe`).
    ///
    /// Returns `(serial_items, shadow)` when the gate is eligible:
    /// - In `Mode::On`: `serial_items` holds only the fallback items; parallel-handled
    ///   slots (`Skip`, `Held`, `PoolTaken`, `FastSafe`) are already committed.
    /// - In `Mode::Shadow`: `serial_items` holds all deduped non-plan items for the
    ///   untouched serial loop, and `shadow` carries predictions for post-loop verification.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_parallel_hs_pending(
        &self,
        gate: par_sync::HsPendingGate,
        plan: &super::super::metal_submit_plan::BoundarySlots,
        title: &'static crate::descriptor::Heap,
        ptr: usize,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        early: &mut Option<Vec<super::PreSlot>>,
        late_only: &mut Vec<u32>,
        requeued: &std::collections::HashSet<u32>,
        env: &LiveGuardEnv,
        stamps: super::PendingStamps,
        profiling: bool,
        pending_memory: SlotMemory,
        pending_v2: &mut Option<PendingV2>,
        pending_publish: &mut Vec<(usize, u32, SlotPublication)>,
        pending_fast_stats: &mut PendingFastCounts,
        view_same_stats: &mut ViewSameCounts,
        po2_stats: &mut Po2Counts,
        pending_slots: &mut u64,
        pending_held: &mut u64,
        pending_same: &mut u64,
        verifier: &mut DisjointVerifier,
    ) -> (Option<Vec<(u32, Option<super::PreSlot>, bool)>>, Option<ParHsShadow>) {
        if !gate.eligible() {
            return (None, None);
        }
        let mut combined: Vec<(u32, Option<super::PreSlot>, bool)> = Vec::with_capacity(
            early.as_ref().map_or(0, Vec::len) + late_only.len(),
        );
        if let Some(early_slots) = early.take() {
            for slot in early_slots {
                if !plan.contains(ptr, slot.index) {
                    let is_requeued = requeued.contains(&slot.index);
                    combined.push((slot.index, Some(slot), is_requeued));
                }
            }
        }
        for idx in late_only.drain(..) {
            if !plan.contains(ptr, idx) {
                combined.push((idx, None, false));
            }
        }
        if let DisjointCheck::Deduped(winners) =
            verifier.check_or_dedup(combined.iter().map(|&(idx, _, _)| (ptr, idx)))
        {
            let mut slots_opt: Vec<Option<(u32, Option<super::PreSlot>, bool)>> =
                combined.into_iter().map(Some).collect();
            combined = winners.into_iter().filter_map(|i| slots_opt[i].take()).collect();
        }
        let indices: Vec<u32> = combined.iter().map(|&(idx, _, _)| idx).collect();
        let is_on = par_sync::is_on();
        let pending_v2_on = pending_v2.as_ref().is_some_and(|v2| v2.mode == hpv2::Mode::On);
        let v2_slot_index = pending_v2.as_ref().map_or_else(pure::index, |v2| v2.slot_index);
        let hpf_active =
            super::super::metal_hs_pending_fast::mode() != super::super::metal_hs_pending_fast::Mode::Off;

        let Some((outcomes, forked)) = self.parallel_classify_hs_pending(
            title,
            heap,
            &indices,
            env,
            stamps != super::PendingStamps::Off,
            profiling,
            gate.pending_fast_on,
            pending_v2_on,
            gate.cbv_write_through,
            hpf_active,
            v2_slot_index,
            is_on,
        ) else {
            return (Some(combined), None);
        };

        if !is_on {
            let safe_flags = vec![false; indices.len()];
            let taken_flags = vec![false; indices.len()];
            let moved_flags = vec![false; indices.len()];
            return (
                Some(combined),
                Some(ParHsShadow {
                    indices,
                    outcomes,
                    safe_flags,
                    taken_flags,
                    moved_flags,
                    forked,
                }),
            );
        }

        let mut fallbacks: Vec<(u32, Option<super::PreSlot>, bool)> = Vec::new();
        let mut par_cnt = 0u64;
        let mut fb_cnt = 0u64;
        let note_po2_raced = |early_opt: &Option<super::PreSlot>,
                              is_requeued: bool,
                              key: [u32; 2],
                              po2_stats: &mut Po2Counts| {
            if let Some(early_slot) = early_opt
                && let Some(ref pre) = early_slot.offlock_v2
            {
                let key_matches = early_slot.key == Some(key);
                let record_live = crate::descriptor::record_is_live(key);
                let remap_ok = self.texture_remap_seq.load(Ordering::Acquire) == pre.remap_seq;
                let gen_ok = super::super::metal_pending_offlock_v2::texture_gen_holds(
                    pre.resource,
                    pre.tex_gen,
                );
                let verdict = super::super::metal_pending_offlock_v2::validate_offlock_pre(
                    is_requeued,
                    key_matches,
                    record_live,
                    remap_ok,
                    gen_ok,
                );
                if verdict != super::super::metal_pending_offlock_v2::OfflockValidation::Valid {
                    po2_stats.add(Po2Count::OfflockRaced, 1);
                }
            }
        };

        for (item, out) in combined.into_iter().zip(outcomes) {
            let index = item.0;
            match out {
                ParPendingOutcome::Skip => {
                    *pending_slots += 1;
                    par_cnt += 1;
                }
                ParPendingOutcome::Held { .. } => {
                    *pending_slots += 1;
                    *pending_held += 1;
                    par_cnt += 1;
                }
                ParPendingOutcome::PoolTaken {
                    found,
                    key,
                    table,
                    cross_kind,
                    range_done,
                    was_direct,
                    live_fence,
                    uav,
                    clamps,
                    facts_dirty,
                    v2_kind,
                    ..
                } => {
                    note_po2_raced(&item.1, item.2, key, po2_stats);
                    if let Some(v2) = pending_v2.as_mut() {
                        Self::commit_parallel_pending_pool_taken(
                            ptr,
                            heap,
                            index,
                            found,
                            key,
                            table,
                            cross_kind,
                            range_done,
                            was_direct,
                            live_fence,
                            uav,
                            clamps,
                            facts_dirty,
                            v2_kind,
                            v2,
                        );
                        *pending_slots += 1;
                        par_cnt += 1;
                    } else {
                        fb_cnt += 1;
                        fallbacks.push(item);
                    }
                }
                ParPendingOutcome::FastSafe {
                    pred,
                    class,
                    before,
                    v2_refused,
                    ..
                } => {
                    if self.commit_parallel_pending_fast_safe(
                        title,
                        ptr,
                        heap,
                        encoded,
                        index,
                        pred,
                        class,
                        before,
                        env,
                        stamps,
                        pending_memory,
                        pending_publish,
                        pending_fast_stats,
                        view_same_stats,
                        po2_stats,
                        pending_same,
                    ) {
                        note_po2_raced(&item.1, item.2, pred.key, po2_stats);
                        if let (Some(v2), Some((v2_kind, why))) = (pending_v2.as_mut(), v2_refused) {
                            v2.tally.looked(v2_kind);
                            v2.tally.refused(why);
                            if matches!(why, Fallback::NotBuffer | Fallback::Typed | Fallback::Empty) {
                                v2.refused.insert(pred.key, why);
                            }
                        }
                        *pending_slots += 1;
                        par_cnt += 1;
                    } else {
                        fb_cnt += 1;
                        fallbacks.push(item);
                    }
                }
                ParPendingOutcome::Fallback => {
                    fb_cnt += 1;
                    fallbacks.push(item);
                }
            }
        }
        par_sync::note_hs_batch(forked, par_cnt, fb_cnt);
        (Some(fallbacks), None)
    }

    /// Parallel pre-classification pass over one heap's `hs_pending` slot list
    /// (covering both `early` slots from `VICTORY_METAL_PENDING_OFFLOCK_V2=1`
    /// and `late_only` slots, and both `VICTORY_METAL_HS_PENDING_V2=1` pool
    /// takes and `view_same` `FastSafe` hits).
    ///
    /// Returns `Some((outcomes, forked))` when `indices.len() >= MIN_SLOTS_FOR_PARALLEL`;
    /// returns `None` if below threshold or lever is off.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn parallel_classify_hs_pending(
        &self,
        title: &'static crate::descriptor::Heap,
        heap: &MetalHeap,
        indices: &[u32],
        env: &LiveGuardEnv,
        stamps_on: bool,
        profiling: bool,
        pending_fast_on: bool,
        pending_v2_on: bool,
        cbv_write_through: bool,
        hpf_active: bool,
        slot_index: Index,
        mutate_disjoint: bool,
    ) -> Option<(Vec<ParPendingOutcome>, bool)> {
        if indices.len() < MIN_SLOTS_FOR_PARALLEL {
            par_sync::note_hs_batch(false, 0, indices.len() as u64);
            return None;
        }
        let mut outcomes = vec![ParPendingOutcome::Fallback; indices.len()];
        let ctx = ParPendingCtx {
            backend: self,
            title,
            heap,
            env,
            stamps_on,
            profiling,
            pending_fast_on,
            pending_v2_on,
            cbv_write_through,
            hpf_active,
            slot_index,
            flat_v5_on: flat_v5::on(),
            mutate_disjoint,
        };
        let ctx_ref = &ctx;
        let pool = par_sync::global_pool();
        let forked = pool.parallel_fill_slice(outcomes.as_mut_slice(), |_wid, start, sub| {
            let mut pool_resolver = ctx_ref
                .pending_v2_on
                .then(|| WorkerPoolResolver::new(ctx_ref.slot_index));
            for (i, out) in sub.iter_mut().enumerate() {
                let index = indices[start + i];
                let Some(handle) = ctx_ref.title.handle(index) else {
                    *out = ParPendingOutcome::Skip;
                    continue;
                };
                let key = crate::descriptor::record_key(handle);
                if let Some(k) = key {
                    let shadow_range = (!ctx_ref.mutate_disjoint && index < ctx_ref.heap.count)
                        .then(|| snapshot_slot(ctx_ref.heap, index))
                        .flatten();
                    if ctx_ref.backend.slot_holds(&ctx_ref.heap.freshness, index, k) {
                        let shadow_entry = if !ctx_ref.mutate_disjoint && index < ctx_ref.heap.count {
                            // SAFETY: `index < heap.count`, `HeapsGuard` held exclusively.
                            Self::entry_words(unsafe { ctx_ref.heap.entries.add(index as usize).read() })
                        } else {
                            [0; 3]
                        };
                        *out = ParPendingOutcome::Held {
                            shadow_entry,
                            shadow_range,
                            shadow_key: k,
                        };
                        continue;
                    }
                }
                if index >= ctx_ref.heap.count || index >= ctx_ref.title.count() {
                    *out = ParPendingOutcome::Fallback;
                    continue;
                }
                if let Some(k) = key
                    && par_sync::cbv_wt_needs_serial(
                        ctx_ref.cbv_write_through,
                        ctx_ref.hpf_active,
                        crate::descriptor::record_is_constant(k),
                        crate::descriptor::record_is_table(k),
                    )
                {
                    *out = ParPendingOutcome::Fallback;
                    continue;
                }
                let class = ctx_ref.profiling.then(|| match (key, ctx_ref.heap.freshness.stamp(index)) {
                    (Some(k), Some(stamp)) => stamp.miss_class(k),
                    _ => 0,
                });
                // SAFETY: `index < heap.count`, `HeapsGuard` held exclusively.
                let old = unsafe { ctx_ref.heap.entries.add(index as usize).read() };
                let before = ctx_ref.profiling.then_some(old);

                if ctx_ref.pending_v2_on {
                    let key_shortcircuit = key.is_some_and(|k| {
                        ctx_ref.heap.view_same.get(index).is_some_and(|cached| {
                            cached.key == k
                                && effective_guard_kind(cached.guard, ctx_ref.heap, index)
                                    != GuardKind::BufferPool
                        })
                    });
                    if !key_shortcircuit {
                        let Some(k) = key.filter(|&k| crate::descriptor::record_is_live(k)) else {
                            *out = ParPendingOutcome::Fallback;
                            continue;
                        };
                        let Some(decoded) = try_resolve_view_lockfree(k) else {
                            *out = ParPendingOutcome::Fallback;
                            continue;
                        };
                        let v2_kind = hpv2::Kind::of(
                            crate::descriptor::record_is_constant(k),
                            crate::descriptor::record_is_table(k),
                        );
                        let (ref view, sampled_address, facts) = decoded;
                        let Some(resolver) = pool_resolver.as_mut() else {
                            *out = ParPendingOutcome::Fallback;
                            continue;
                        };
                        let (resolved, pinned, clamps) = resolver.resolve(view, facts.buffer);
                        match resolved {
                            Ok((found, pool_memory)) => {
                                if pinned
                                    || sampled_address.is_some()
                                    || ctx_ref.slot_index != Index::Full
                                    || found.bytes == 0
                                {
                                    *out = ParPendingOutcome::Fallback;
                                    continue;
                                }
                                let (clean_pool, clean_cross) =
                                    if ctx_ref.flat_v5_on && ctx_ref.heap.slot_meta.is_enabled() {
                                        let cp = ctx_ref.heap.slot_meta.is_clean_pool(index);
                                        let cc =
                                            !cp && ctx_ref.heap.slot_meta.can_fast_cross_to_pool(index);
                                        (cp, cc)
                                    } else {
                                        let cp = ctx_ref.heap.pool_ranges.get(index).is_some()
                                            && ctx_ref.heap.pool_marked.contains(index);
                                        (cp, false)
                                    };
                                if !clean_pool && !clean_cross {
                                    *out = ParPendingOutcome::Fallback;
                                    continue;
                                }
                                let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
                                let entry_written = old != found.entry;
                                let live_fence = entry_written && old != DescriptorEntry::NULL;
                                let was_direct = clean_cross && ctx_ref.heap.slot_meta.is_clean_direct(index);
                                let mut facts_dirty = false;
                                let mut range_done = false;
                                if ctx_ref.mutate_disjoint {
                                    facts_dirty = ctx_ref.heap.facts.mark_parallel(index);
                                    if clean_pool {
                                        range_done = ctx_ref.heap.pool_ranges.try_set_same_page_disjoint(
                                            index,
                                            found.va,
                                            found.va + found.bytes,
                                            k,
                                            &mut facts_dirty,
                                        );
                                    }
                                    if let Some(st) = ctx_ref.heap.freshness.stamp(index)
                                        && st.is_published()
                                    {
                                        st.invalidate_locked();
                                    }
                                    if let Some(sh) = ctx_ref.heap.freshness.shadow_stamp(index)
                                        && sh.is_published()
                                    {
                                        sh.invalidate_locked();
                                    }
                                    ctx_ref.heap.freshness.mark_stale(index);
                                    if entry_written {
                                        // SAFETY: strictly disjoint `index` under `HeapsGuard`.
                                        unsafe {
                                            let dst = ctx_ref.heap.entries.add(index as usize);
                                            if old == DescriptorEntry::NULL {
                                                dst.write(found.entry);
                                            } else {
                                                write_live_entry(dst, found.entry);
                                            }
                                        }
                                    }
                                    if clean_cross && ctx_ref.heap.slot_meta.is_enabled() {
                                        ctx_ref.heap.slot_meta.set_atomic(index, SlotTag::Pool, 0);
                                    }
                                    ctx_ref.heap.freshness.publish(
                                        index,
                                        k,
                                        1,
                                        None,
                                        SlotScope::Pool(found.va, found.bytes, pool_memory),
                                    );
                                }
                                *out = ParPendingOutcome::PoolTaken {
                                    found,
                                    pool_memory,
                                    key: k,
                                    table: facts.table,
                                    cross_kind: clean_cross,
                                    range_done,
                                    was_direct,
                                    live_fence,
                                    uav,
                                    clamps,
                                    facts_dirty,
                                    v2_kind,
                                };
                                continue;
                            }
                            Err(why) => {
                                if !ctx_ref.pending_fast_on {
                                    *out = ParPendingOutcome::Fallback;
                                    continue;
                                }
                                match try_predict_view_same_lockfree(
                                    ctx_ref.heap,
                                    index,
                                    old,
                                    Some(k),
                                    ctx_ref.env,
                                    ctx_ref.stamps_on,
                                    Some(&decoded),
                                    !ctx_ref.mutate_disjoint,
                                ) {
                                    Ok((pred, shadow_range)) => {
                                        if ctx_ref.mutate_disjoint {
                                            ctx_ref.heap.freshness.invalidate(index);
                                        }
                                        *out = ParPendingOutcome::FastSafe {
                                            pred,
                                            class,
                                            before,
                                            v2_refused: Some((v2_kind, why)),
                                            shadow_range,
                                        };
                                    }
                                    Err(_) => {
                                        *out = ParPendingOutcome::Fallback;
                                    }
                                }
                                continue;
                            }
                        }
                    }
                }

                if !ctx_ref.pending_fast_on {
                    *out = ParPendingOutcome::Fallback;
                    continue;
                }
                match try_predict_view_same_lockfree(
                    ctx_ref.heap,
                    index,
                    old,
                    key,
                    ctx_ref.env,
                    ctx_ref.stamps_on,
                    None,
                    !ctx_ref.mutate_disjoint,
                ) {
                    Ok((pred, shadow_range)) => {
                        if ctx_ref.mutate_disjoint {
                            ctx_ref.heap.freshness.invalidate(index);
                        }
                        *out = ParPendingOutcome::FastSafe {
                            pred,
                            class,
                            before,
                            v2_refused: None,
                            shadow_range,
                        };
                    }
                    Err(_) => {
                        *out = ParPendingOutcome::Fallback;
                    }
                }
            }
        });
        Some((outcomes, forked))
    }

    /// Commits a `ParPendingOutcome::PoolTaken` (`VICTORY_METAL_HS_PENDING_V2=1`)
    /// deterministically on `metal-submit` (updating `facts` dirty list,
    /// `pool_ranges`, `guest_slots`/`gpu_slots`/`pool_marked`, `ViewTables`,
    /// `view_same.clear`, `PendingV2` tracking/tally, and `flat_v5` counters).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_parallel_pending_pool_taken(
        ptr: usize,
        heap: &mut MetalHeap,
        index: u32,
        found: pure::Pure,
        key: [u32; 2],
        table: (u64, u32),
        cross_kind: bool,
        range_done: bool,
        was_direct: bool,
        live_fence: bool,
        uav: bool,
        clamps: super::super::metal_heap::Clamps,
        facts_dirty: bool,
        v2_kind: hpv2::Kind,
        v2: &mut PendingV2,
    ) {
        let batch_write = pure::batch_write();
        clamps.count();
        if uav {
            super::super::metal_depth_uav_scope::note_gpu_write_range(found.va, Some(found.bytes));
        }
        if facts_dirty {
            heap.facts.extend_flat_dirty(&[index]);
        }
        if cross_kind {
            if heap.guest_slots.key(index).is_some() {
                heap.guest_slots.update(index, None);
            }
            let outcome = heap.pool_ranges.set_counted(
                index,
                Some(((found.va, found.va + found.bytes), key)),
                batch_write,
            );
            if outcome.pushed {
                v2.fast.pool_page_pushes += 1;
            }
            if outcome.compacted {
                v2.fast.pool_page_compacts += 1;
            }
            if was_direct && heap.gpu_slots.key(index).is_some() {
                heap.gpu_slots.update(index, None);
            }
            heap.pool_marked.set(index);
            if let Some(tables) = &mut heap.tables {
                tables.tables.set_if_changed(index, table.0, table.1);
                tables.tables.set_min_lod_if_changed(index, 0.0);
            }
            if heap.slot_meta.is_enabled() {
                flat_v5::count_fast(flat_v5::Count::CrossKindFast, 1);
            }
        } else {
            v2.fast.pure_was_pool += 1;
            v2.fast.pure_fast_safe += 1;
            if !range_done {
                let outcome = heap.pool_ranges.set_pool_fast_memo(
                    index,
                    found.va,
                    found.va + found.bytes,
                    key,
                    batch_write,
                );
                if outcome.pushed {
                    v2.fast.pool_page_pushes += 1;
                }
                if outcome.compacted {
                    v2.fast.pool_page_compacts += 1;
                }
                if outcome.memo_hit {
                    v2.fast.pool_page_memo_hits += 1;
                }
            }
            if let Some(tables) = &mut heap.tables {
                tables.tables.set_if_changed(index, table.0, table.1);
            }
            if heap.slot_meta.is_enabled() {
                flat_v5::count_fast(flat_v5::Count::SameKindFast, 1);
            }
        }
        if live_fence {
            v2.fast.pure_live_fences += 1;
        }
        heap.view_same.clear(index);
        v2.taken.push((ptr, index));
        v2.tally.looked(v2_kind);
        v2.tally.taken(v2_kind, false);
    }

    /// Commits a `ParPendingOutcome::FastSafe` prediction deterministically on
    /// `metal-submit` (updating side-table keys, `ViewTables`, `view_same`,
    /// `encoded`, `pending_publish`, and exact `hs_pend_*` telemetry).
    /// Returns `true` if committed, or `false` if the slot must fall back to serial.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_parallel_pending_fast_safe(
        &self,
        title: &'static crate::descriptor::Heap,
        ptr: usize,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        pred: ViewSamePrediction,
        class: Option<usize>,
        before: Option<DescriptorEntry>,
        env: &LiveGuardEnv,
        stamps: super::PendingStamps,
        pending_memory: SlotMemory,
        pending_publish: &mut Vec<(usize, u32, SlotPublication)>,
        pending_fast_stats: &mut PendingFastCounts,
        view_same_stats: &mut ViewSameCounts,
        po2_stats: &mut Po2Counts,
        pending_same: &mut u64,
    ) -> bool {
        let table_vals = heap.tables.is_some().then_some(pred.table_as);
        let Some(SlotWrite { entry, missing, guest_miss, scope, .. }) = apply_pending_fast_parts(
            heap,
            index,
            pred.key,
            pred.entry,
            pred.sampled_address,
            pred.guest_range,
            super::super::metal_guest_fallback::GuestMiss::default(),
            pred.scope,
            table_vals,
            pending_fast_stats,
        ) else {
            return false;
        };
        if pred.kind == FastKind::Texture
            && !pred.key_matched
            && !encoded.records.contains_key(&pred.key)
        {
            encoded.insert(
                pred.key,
                super::EncodedView {
                    entry: pred.entry,
                    sampled_address: pred.sampled_address,
                },
            );
        }
        if env.pending_offlock_v2.is_active() && pred.guard_kind == GuardKind::Texture {
            po2_stats.add(Po2Count::TexGenHits, 1);
        }
        heap.view_same.update_key(index, pred.key);
        view_same_stats.record_hit(pred.guard_kind, pred.key_matched);
        self.adopt_gained_views(heap, index, entry);

        let same = before.is_some() && before == entry_now(heap, index);
        let record = super::SlotRecord::new(Some(pred.key));
        let mut owned = None;
        let mut pure_owned = || {
            *owned.get_or_insert_with(|| self.pure_owns_record(title, index, &record))
        };
        let stamps_on = stamps != super::PendingStamps::Off;
        if stamps_on && heap.freshness.stampable(index) {
            use frame_profile::Counter as C;
            let cacheable = missing.is_none()
                && entry != DescriptorEntry::NULL
                && (entry.gpu_va == 0 || !guest_miss.contended);
            match super::decide_pending_stamp(
                stamps,
                cacheable,
                heap.provisional.contains(index),
                heap.evicted_slots.contains(index),
                scope,
                &mut pure_owned,
            ) {
                super::PendingStampDecision::RefusedUnfit => frame_profile::count(C::PendStampRefusedUnfit, 1),
                super::PendingStampDecision::RefusedRange => frame_profile::count(C::PendStampRefusedRange, 1),
                super::PendingStampDecision::RefusedGlobal => frame_profile::count(C::PendStampRefusedGlobal, 1),
                super::PendingStampDecision::RefusedPure => frame_profile::count(C::PendStampRefusedPure, 1),
                super::PendingStampDecision::Publish => {
                    let memory = (entry.gpu_va != 0).then_some(pending_memory);
                    pending_publish.push((ptr, index, (pred.key, memory, scope)));
                }
            }
        }
        *pending_same += u64::from(same);
        if let Some(class) = class {
            use frame_profile::Counter as C;
            const CLASSES: [(C, C); 4] = [
                (C::HsPendInvalidated, C::HsPendInvalidatedSame),
                (C::HsPendOtherKey, C::HsPendOtherKeySame),
                (C::HsPendGlobal, C::HsPendGlobalSame),
                (C::HsPendScoped, C::HsPendScopedSame),
            ];
            let (all, unchanged) = CLASSES[class];
            frame_profile::count(all, 1);
            frame_profile::count(unchanged, u64::from(same));
            if class == 0 {
                let is_pure = pure_owned();
                if is_pure {
                    frame_profile::count(C::HsPendPure, 1);
                    frame_profile::count(C::HsPendPureSame, u64::from(same));
                }
                let inv_scope = if stamps_on {
                    scope
                } else {
                    super::diagnostic_slot_scope(&record)
                };
                let has_guest_range = entry.gpu_va != 0 && heap.guest_slots.bounds(index).is_some();
                super::count_pending_inv_scope(inv_scope, is_pure, has_guest_range, same);
            }
        }
        true
    }

    /// `Mode::Shadow` post-serial comparator for `hs_pending`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_parallel_pending_shadow(
        ptr: usize,
        heap: &MetalHeap,
        indices: &[u32],
        outcomes: &[ParPendingOutcome],
        serial_fast_safe_flags: &[bool],
        serial_pool_taken_flags: &[bool],
        serial_moved_flags: &[bool],
    ) {
        for ((((&index, &out), &actual_fast_safe), &actual_pool_taken), &actual_moved) in indices
            .iter()
            .zip(outcomes.iter())
            .zip(serial_fast_safe_flags.iter())
            .zip(serial_pool_taken_flags.iter())
            .zip(serial_moved_flags.iter())
        {
            let actual_words = entry_now(heap, index).map(Self::entry_words).unwrap_or([0; 3]);
            match out {
                ParPendingOutcome::Held { shadow_entry, shadow_range, shadow_key } => {
                    if shadow_entry == actual_words {
                        continue;
                    }
                    let pred = PendingShadowPrediction {
                        heap_ptr: ptr,
                        index,
                        held: true,
                        fast_safe: false,
                        pool_taken: false,
                        entry_words: shadow_entry,
                        key: shadow_key,
                    };
                    let race = ShadowRaceContext {
                        slot_range_moved: shadow_range.is_some_and(ShadowRangeSnap::has_moved),
                        serial_hit_moved: actual_moved,
                        key_died: shadow_key != [0, 0] && !crate::descriptor::record_is_live(shadow_key),
                    };
                    let _ = check_pending_shadow_with_race(
                        &pred,
                        actual_words,
                        actual_fast_safe,
                        actual_pool_taken,
                        race,
                    );
                }
                ParPendingOutcome::PoolTaken { found, pool_memory, key, .. } => {
                    let pred_words = Self::entry_words(found.entry);
                    if pred_words == actual_words && actual_pool_taken {
                        continue;
                    }
                    let pred = PendingShadowPrediction {
                        heap_ptr: ptr,
                        index,
                        held: false,
                        fast_safe: false,
                        pool_taken: true,
                        entry_words: pred_words,
                        key,
                    };
                    let race = ShadowRaceContext {
                        slot_range_moved: found.bytes != 0
                            && SlotMemory::for_pool_range(found.va, found.bytes) != pool_memory,
                        serial_hit_moved: actual_moved,
                        key_died: key != [0, 0] && !crate::descriptor::record_is_live(key),
                    };
                    let _ = check_pending_shadow_with_race(
                        &pred,
                        actual_words,
                        actual_fast_safe,
                        actual_pool_taken,
                        race,
                    );
                }
                ParPendingOutcome::FastSafe { pred: vs, shadow_range, .. } => {
                    let pred_words = Self::entry_words(vs.entry);
                    if pred_words == actual_words && actual_fast_safe {
                        continue;
                    }
                    let pred = PendingShadowPrediction {
                        heap_ptr: ptr,
                        index,
                        held: false,
                        fast_safe: true,
                        pool_taken: false,
                        entry_words: pred_words,
                        key: vs.key,
                    };
                    let race = ShadowRaceContext {
                        slot_range_moved: shadow_range.is_some_and(ShadowRangeSnap::has_moved),
                        serial_hit_moved: actual_moved,
                        key_died: vs.key != [0, 0] && !crate::descriptor::record_is_live(vs.key),
                    };
                    let _ = check_pending_shadow_with_race(
                        &pred,
                        actual_words,
                        actual_fast_safe,
                        actual_pool_taken,
                        race,
                    );
                }
                ParPendingOutcome::Skip | ParPendingOutcome::Fallback => {}
            }
        }
    }
}
