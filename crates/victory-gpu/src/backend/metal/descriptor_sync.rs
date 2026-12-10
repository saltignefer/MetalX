//! Descriptor slot refresh drivers: refresh-ahead, guest remaps, evicted and denied slots, batched and
//! single slot refresh, texture alias rebinds.
use super::*;

/// The body of the `metal-refresh-ahead` thread ([`super::metal_refresh_ahead::offer`]).
pub(crate) fn refresh_ahead_job(job: u64, mode: super::metal_refresh_ahead::Mode, slots: &[super::metal_refresh_ahead::AheadSlot],
    prepared: Option<&super::metal_refresh_ahead::Prepared>) {
    let Some(backend) = BACKEND.get().and_then(Option::as_ref) else { return };
    if mode.pool() {
        backend.refresh_ahead_pool(job, slots, prepared);
    } else {
        backend.refresh_ahead(job, slots);
    }
}

/// Whether queued packets go through the helper's numbering (and, by
/// mode, hand it their slots): only with deferred slots, which lock-free
/// recording leaves to submission.
pub(crate) fn refresh_ahead_on() -> bool {
    super::metal_refresh_ahead::enabled() && mode().renders()
}

impl MetalBackend {
    /// Refresh only slots naming changed guest mappings or evicted spans.
    /// Old descriptors remain valid until overwritten by the normal live
    /// entry writer; the old backing stays resident behind the GPU fence.
    /// Runs at submission boundaries only (`submit_ops`, `encode_direct`):
    /// recording re-resolves the buffer slots it refreshes by itself.
    pub(in crate::backend) fn process_guest_remaps(&self) {
        if !self.guest_changes.load(Ordering::Acquire) { return; }
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let mut uploads = None;
        self.process_guest_remaps_locked(&mut state, &mut uploads);
        if let Some(uploads) = uploads { uploads.finish(); }
    }

    pub(super) fn process_guest_remaps_locked<'a>(&'a self, state: &mut MetalHeaps, uploads: &mut Option<super::metal_texture::TextureUploads<'a>>) {
        use super::metal_frame_profile::{Counter, count};
        if !self.guest_changes.load(Ordering::Acquire) { return; }
        // xmem reports the removed view, then publishes its replacement
        // while holding the mapping writer. Do not publish a transient hole
        // in the middle of the remap: hold the mapping shards of the changed
        // ranges, and leave only ranges on a busy shard for the next pass.
        let wanted: Vec<(usize, usize)> = {
            let pending = self.guest_remaps.lock().unwrap_or_else(|e| e.into_inner());
            super::metal_retire::coalesce_remaps(pending.queued.iter().chain(&pending.dirty).copied().collect())
                .into_iter().map(|(at, len)| (at as usize, len as usize)).collect()
        };
        if wanted.is_empty() {
            let pending = self.guest_remaps.lock().unwrap_or_else(|e| e.into_inner());
            self.guest_changes.store(!pending.queued.is_empty() || !pending.dirty.is_empty() || !pending.evicted.is_empty(), Ordering::Release);
            if pending.evicted.is_empty() { return; }
        }
        let Some(mapping) = crate::watch::title_memory_reading_ranges_now(&wanted) else {
            // Unique ranges, once per boundary.
            count(Counter::GuestRemapDefers, wanted.len() as u64);
            return;
        };
        let (ready, mut deferred, evicted) = {
            let mut chunks = self.chunks();
            self.evict_guest_changes_locked(&mut chunks);
            let mut pending = self.guest_remaps.lock().unwrap_or_else(|e| e.into_inner());
            let dirty = super::metal_retire::coalesce_remaps(std::mem::take(&mut pending.dirty));
            let (ready, deferred): (Vec<_>, Vec<_>) = dirty.into_iter()
                .partition(|&(at, len)| mapping.covers(at as usize, len as usize));
            (ready, deferred, std::mem::take(&mut pending.evicted))
        };
        let busy_ranges = deferred.len();
        let mut busy_slot_ranges = Vec::new();
        let MetalHeaps { heaps, encoded } = state;
        let mut busy_slots = 0;
        let pool_index = super::metal_pure_slots::index();
        for heap in heaps.values_mut() {
            let mut slots = heap.guest_slots.affected(&ready);
            // VICTORY_METAL_PURE_INDEX: the pure pass's slots by their pool
            // ranges (2: in place of guest_slots records; shadow: compared).
            if pool_index.guest_pool() || pool_index.both() {
                let pooled = heap.pool_ranges.affected(&ready);
                if pool_index.both() {
                    let mut totals = super::metal_pure_slots::LeanTotals::default();
                    compare_guest_sets(heap, &ready, &slots, &pooled, &mut totals);
                    super::metal_pure_slots::LEAN_TOTALS.lock().unwrap_or_else(|e| e.into_inner()).add(&totals);
                } else {
                    let listed: HashSet<u32> = slots.iter().map(|&(slot, _)| slot).collect();
                    // With the record each was written from, as guest_slots keeps it.
                    slots.extend(pooled.into_iter().filter(|slot| !listed.contains(slot))
                        .filter_map(|slot| heap.pool_ranges.key(slot).map(|key| (slot, key))));
                }
            }
            for (slot, key) in slots {
                let uploads = uploads.get_or_insert_with(|| self.texture_upload_batch());
                let kept = if slot < heap.count {
                    matches!(self.write_record(heap, encoded, slot, Some(key), uploads, true), Some(super::metal_heap::Missing::Contended))
                } else {
                    let twin = crate::descriptor::view_at(key[0], key[1])
                        .map(|view| super::metal_views::half_view(&view).unwrap_or(view));
                    self.write_twin(heap, encoded, slot, Some(key), twin, uploads, true).kept
                };
                // Retry the slot over the range its kept entry names.
                let pool_range = || heap.pool_ranges.get(slot).map(|(lo, hi)| (lo, hi - lo));
                if kept && let Some(range) = heap.guest_slots.range(slot).or_else(pool_range) {
                    busy_slot_ranges.push(range);
                    busy_slots += 1;
                }
            }
        }
        drop(mapping);
        // Many slots share a range: retry each range once.
        let unique_before = deferred.len();
        super::metal_retire::merge_remaps(&mut deferred, busy_slot_ranges);
        let busy_unique = deferred.len().saturating_sub(unique_before);
        // Wrappers a deferred range may still name stay out of retirement.
        let (kept, buffers) = super::metal_retire::retain_deferred(evicted, &deferred,
            |buffer| buffer.cpu_address.map(|at| (at, buffer.len)));
        if busy_ranges + busy_slots != 0 {
            count(Counter::GuestRemapDefers, (busy_ranges + busy_unique) as u64);
            tracing::debug!(ranges = busy_ranges, slots = busy_slots, slot_ranges = busy_unique, kept = kept.len(), "Metal: guest remap refresh deferred on a busy mapping lock");
        }
        {
            let mut pending = self.guest_remaps.lock().unwrap_or_else(|e| e.into_inner());
            super::metal_retire::merge_remaps(&mut pending.dirty, deferred);
            pending.evicted.extend(kept);
            self.guest_changes.store(!pending.queued.is_empty() || !pending.dirty.is_empty(), Ordering::Release);
        }
        let gpu_ranges: Vec<_> = buffers.iter().map(|b| (b.gpu_address, b.len)).collect();
        let mut views = self.evict_typed_locked(&gpu_ranges);
        if !buffers.is_empty() {
            let mut retired = self.guest_backings.lock().unwrap_or_else(|e| e.into_inner());
            for buffer in buffers {
                let owned = views.extract_if(.., |(_, entry)| {
                    entry.gpu_va >= buffer.gpu_address && entry.gpu_va - buffer.gpu_address < buffer.len
                }).map(|(view, _)| view).collect();
                retired.push(RetiredTitleBacking {
                    buffers: vec![buffer], views: owned, cleanup: None,
                });
            }
        }
    }

    /// Rebind dirty no-copy slots in the heaps this submission can access.
    /// Other heaps stay dirty until a future use.
    pub(in crate::backend) fn refresh_evicted_slots(&self, used: &super::metal_retire::HeapUse) {
        // Under pressure, idle textures leave and their slots join these.
        self.evict_idle_textures(used);
        if used.is_empty() { return; }
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let mut uploads = None;
        self.refresh_evicted_slots_locked(used, &mut state, &mut uploads, &Default::default());
        if let Some(uploads) = uploads { uploads.finish(); }
    }

    pub(super) fn refresh_evicted_slots_locked<'a>(&'a self, used: &super::metal_retire::HeapUse, state: &mut MetalHeaps,
        uploads: &mut Option<super::metal_texture::TextureUploads<'a>>, plan: &super::metal_submit_plan::BoundarySlots) {
        let MetalHeaps { heaps, encoded } = state;
        let epoch = self.heap_epoch.load(Ordering::Acquire);
        // VICTORY_METAL_PROVISIONAL_INDEX: slots parked on a texture that
        // changed or dropped since are due again, in every heap (those
        // this submission does not use keep them until a later one does).
        let index = super::metal_provisional::provisional_index();
        // VICTORY_METAL_EVICTED_FAST: slots parked on a hole too (`shadow`:
        // noted where they would be), woken by their texture as the index's
        // are, or by their hole key once the mappings moved.
        let fast = super::metal_evicted_fast::mode();
        use super::metal_evicted_fast::Mode as Fast;
        if index || fast != Fast::Off {
            use super::metal_lever_telemetry::{Count, add};
            let woken = self.provisional_woken.take();
            if !woken.is_empty() {
                add(Count::ProvWokenTextures, woken.len() as u64);
                for heap in heaps.values_mut() { add(Count::ProvWokenSlots, heap.provisional.wake(&woken) as u64); }
            }
            // Read before any slot of this boundary is checked or parked.
            let tables = victory_core::host_pages::generation();
            if fast != Fast::Off && super::metal_evicted_fast::due(crate::watch::epoch_changes(), tables) {
                add(Count::EfHoleLooks, 1);
                for heap in heaps.values_mut().filter(|heap| heap.provisional.has_holes()) {
                    let (woken, _) = heap.provisional.wake_holes(|key| key.holds(tables, crate::watch::overlap_epoch));
                    add(Count::EfHoleWokenSlots, woken as u64);
                }
            } else if fast != Fast::Off {
                add(Count::EfHoleQuiet, 1);
            }
        }
        let budget = std::cell::LazyCell::new(|| super::metal_submit_plan::RetryBudget {
            frame: super::metal_render::recording_frame(),
            released: self.allocation_generation.load(Ordering::Acquire),
            limit: victory_metal::host::pin_budget(system_limit(self.recommended)).bytes,
            wrapped: self.wrapped_snapshot.load(Ordering::Acquire),
            breaker: victory_metal::retire::growth_blocked(),
        });
        let trace_on = super::metal_submit_trace::active();
        let mut trace_inits = Vec::new();
        let mut trace_evicted = Vec::new();
        for (&ptr, heap) in heaps.iter_mut() {
            let Some(slots) = used.heap(heap.buffer.handle()) else { continue; };
            // Bindless reads have no stamp to check: provisional slots are
            // made again here once the epoch moves, and only then.
            let levels = provisional_levels();
            let gen_skip = super::metal_provisional::gen_skip();
            for (slot, key) in heap.provisional.take_stale(epoch).into_iter().flatten() {
                if trace_on {
                    trace_inits.push((ptr, trace_slot_init(heap, slot)));
                    let (memory, len) = super::metal_submit_trace::evicted_slot_range_len(
                        &heap.guest_slots,
                        &heap.pool_ranges,
                        slot,
                    );
                    trace_evicted.push((ptr, super::metal_submit_trace::TraceEvictedSlot {
                        heap_idx: 0,
                        slot_index: slot,
                        memory,
                        len,
                        parkable_hole: true,
                        epoch_moved: true,
                    }));
                }
                // EVICTED_FAST=shadow: one `1` would have left parked; its check must keep it.
                let shadowed = fast == Fast::Shadow && heap.provisional.shadow_take(slot);
                if plan.contains(ptr, slot) {
                    heap.freshness.invalidate(slot);
                    heap.view_same.plan_took_mark(slot, super::metal_view_same::ordinary_mode());
                    heap.provisional_tokens.remove(&slot);
                    continue;
                }
                // Held before any token is tested, as the full check holds it:
                // a batch staging on another thread (a finer level staged,
                // `dirty` cleared, not yet published) has finished first.
                let uploads = uploads.get_or_insert_with(|| self.texture_upload_batch());
                // VICTORY_METAL_PROVISIONAL_GEN_SKIP: a texture unchanged since
                // the last full check that kept the slot passes it again with
                // nothing to queue; any change since, or a content writer
                // active now, takes the full check now.
                let skipped = gen_skip && heap.provisional_tokens.get(&slot)
                    .is_some_and(|token| token.unchanged_since_observed(uploads));
                let keep = if skipped {
                    super::metal_frame_profile::count(super::metal_frame_profile::Counter::HsProvTokens, 1);
                    true
                } else {
                    uploads.retry_provisional(true);
                    heap.provisional_tokens.get_mut(&slot).is_some_and(|token| {
                        super::metal_frame_profile::count(super::metal_frame_profile::Counter::HsProvTokens, 1);
                        uploads.provisional_unchanged(token)
                    })
                };
                if keep {
                    super::metal_frame_profile::count(super::metal_frame_profile::Counter::HsProvSkip, 1);
                    if heap.provisional_tokens.get(&slot).is_some_and(super::metal_texture::ProvisionalToken::shows_nothing) {
                        super::metal_frame_profile::count(super::metal_frame_profile::Counter::HsProvSkipNull, 1);
                    }
                }
                if shadowed { super::metal_evicted_fast::note_shadow(keep && levels == ProvisionalLevels::On, slot, key); }
                if keep && levels == ProvisionalLevels::On {
                    // Still provisional, as made: due again at the next move,
                    // or with the index once its texture changes (with
                    // EVICTED_FAST also on a hole, once its mapping moves).
                    use super::metal_provisional::Refusal;
                    let parked = if fast != Fast::Off {
                        heap.provisional_tokens.get(&slot)
                            .map_or(Err(Refusal::NoToken), |token| token.park_key_or_hole(uploads, true, fast.allows_dirty_hole()))
                    } else if index {
                        heap.provisional_tokens.get(&slot).map_or(Err(Refusal::NoToken), |token| token.park_key(uploads)).map(|t| (t, None))
                    } else { Err(Refusal::Unobserved) };
                    let parked = if index || fast != Fast::Off {
                        super::metal_provisional::note_park(parked.map(|(t, _)| t)).zip(parked.ok().map(|(_, hole)| hole))
                    } else { None };
                    match parked {
                        // As the index parks it, with or without the switch.
                        Some((texture, None)) if index || fast.parks() => heap.provisional.park(slot, key, texture, epoch),
                        Some((texture, Some(hole))) if fast.parks() => {
                            super::metal_lever_telemetry::add(super::metal_lever_telemetry::Count::EfHoleParked, 1);
                            heap.provisional.park_hole(slot, key, texture, epoch, hole);
                        }
                        // EVICTED_FAST=shadow: kept due, noted where `1` would park it.
                        Some((texture, hole)) => {
                            heap.provisional.update(slot, Some((key, epoch)));
                            heap.provisional.shadow_park(slot, texture, hole);
                        }
                        None => heap.provisional.update(slot, Some((key, epoch))),
                    }
                    uploads.retry_provisional(false);
                    continue;
                }
                uploads.retry_provisional(true);
                let before = keep.then(|| entry_now(heap, slot)).flatten();
                let cell = CellCount::before(heap, slot);
                self.write_record(heap, encoded, slot, Some(key), uploads, false);
                cell.after(heap, slot, super::metal_frame_profile::Counter::HsProvisionalCells, super::metal_frame_profile::Counter::HsProvisionalSame);
                if keep && before != entry_now(heap, slot) {
                    provisional_mismatch(slot, key, before, entry_now(heap, slot));
                }
                uploads.retry_provisional(false);
            }
            self.retry_denied_texture_slots(ptr, heap, encoded, uploads, plan);
            if heap.evicted_slots.is_empty() { continue; }
            let dirty = heap.evicted_slots.take(slots, *budget);
            for (slot, key) in dirty {
                if plan.contains(ptr, slot) {
                    heap.freshness.invalidate(slot);
                    heap.view_same.plan_took_mark(slot, super::metal_view_same::ordinary_mode());
                    continue;
                }
                if trace_on {
                    trace_inits.push((ptr, trace_slot_init(heap, slot)));
                    let (memory, len) = super::metal_submit_trace::evicted_slot_range_len(
                        &heap.guest_slots,
                        &heap.pool_ranges,
                        slot,
                    );
                    trace_evicted.push((ptr, super::metal_submit_trace::TraceEvictedSlot {
                        heap_idx: 0,
                        slot_index: slot,
                        memory,
                        len,
                        parkable_hole: false,
                        epoch_moved: false,
                    }));
                }
                let uploads = uploads.get_or_insert_with(|| self.texture_upload_batch());
                let cell = CellCount::before(heap, slot);
                self.refresh_record_cell(heap, encoded, slot, key, uploads);
                cell.after(heap, slot, super::metal_frame_profile::Counter::HsEvictedCells, super::metal_frame_profile::Counter::HsEvictedSame);
            }
        }
        if trace_on && !trace_evicted.is_empty() {
            let trace_heaps: Vec<(usize, u64, u32, u32)> = heaps.iter()
                .map(|(&ptr, h)| (ptr, h.buffer.handle(), h.count, h.freshness.memory_base))
                .collect();
            let frame_3d = super::metal_render::three_d_frame_count() + 1;
            super::metal_submit_trace::on_boundary_heaps(frame_3d, &trace_heaps);
            super::metal_submit_trace::on_boundary_slot_inits(frame_3d, trace_inits);
            super::metal_submit_trace::on_boundary_evicted(frame_3d, trace_evicted);
        }
    }

    /// Encodes again the slots of `heap` whose texture was refused
    /// transiently and may now be made. A slot the plan writes anyway is
    /// left to that write.
    fn retry_denied_texture_slots<'a>(&'a self, ptr: usize, heap: &mut MetalHeap, encoded: &mut HeapViews,
        uploads: &mut Option<super::metal_texture::TextureUploads<'a>>, plan: &super::metal_submit_plan::BoundarySlots) {
        use super::metal_frame_profile::{Counter, count};
        use super::metal_texture_heap::{TEXTURE_RETRIES_PER_BOUNDARY, retry_due_slots};
        static FILLED: AtomicU64 = AtomicU64::new(0);
        let due = heap.texture_retries.take_due(self.texture_retry_clock(), TEXTURE_RETRIES_PER_BOUNDARY);
        if due.is_empty() { return; }
        let title = crate::descriptor::heap(ptr as crate::object::This);
        let due = due.into_iter().filter(|&(slot, _)| !plan.contains(ptr, slot)).collect();
        let outcome = retry_due_slots(due,
            |slot| title.handle(slot).and_then(crate::descriptor::record_key),
            crate::descriptor::record_is_live,
            |slot, key| {
                let uploads = uploads.get_or_insert_with(|| self.texture_upload_batch());
                let SlotWrite { entry, missing, .. } = self.write_slot(heap, encoded, slot, &SlotRecord::new(Some(key)), uploads);
                let filled = missing.is_none() && entry != DescriptorEntry::NULL;
                if filled {
                    let n = FILLED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 64 || n.is_power_of_two() {
                        tracing::info!(heap = format_args!("{ptr:#x}"), slot, record = ?key, filled = n,
                            "Metal: filled a descriptor slot left empty by a refused texture");
                    }
                }
                filled
            });
        count(Counter::TextureRetryFilled, outcome.filled);
        count(Counter::TextureRetryDropped, outcome.dropped);
    }

    pub(in crate::backend) fn refresh_sampled_cpu_textures(
        &self, frame: u64, heap_use: impl FnOnce() -> super::metal_retire::HeapUse, mut before_upload: impl FnMut(),
    ) {
        let due = self.sampled_cpu_textures(frame);
        if due.is_empty() { return; }
        let used = heap_use();
        if used.is_empty() { return; }
        let active = {
            let state = heaps_lock::lock(&self.heaps, HeapsSite::Other);
            let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
            let mut ids = HashMap::new();
            for (index, t) in due.iter().enumerate() {
                if let Some(id) = t.bound_base_id() { ids.insert(id, index); }
                ids.extend(views.values(t.texture.handle()).map(|&(_, id)| (id, index)));
            }
            let mut active = HashSet::new();
            for heap in state.heaps.values() {
                let Some(Some(slots)) = used.heap(heap.buffer.handle()) else { continue; };
                for &slot in slots.iter().filter(|&&slot| slot < heap.count) {
                    // SAFETY: the title slot lies in the allocation and the heap lock serializes CPU writers.
                    let entry = unsafe { heap.entries.add(slot as usize).read() };
                    if let Some(&index) = texture_id(entry).and_then(|id| ids.get(&id)) { active.insert(index); }
                }
            }
            active
        };
        if active.is_empty() { return; }
        let mut uploads = self.texture_upload_batch();
        for index in active {
            uploads.add_sampled(&due[index], frame, &mut before_upload);
        }
        uploads.finish();
    }

    /// Refresh a stage's slots in order. Hits only read their descriptor
    /// record and atomic stamps. Misses share one heap lock and one upload
    /// batch, which must finish before any newly encoded slot is published.
    pub(crate) fn refresh_slots(&self, requests: &[SlotRequest]) -> Vec<SlotResult> {
        self.try_reclaim_wrapped_pressure();
        let initial_epoch = self.heap_epoch.load(Ordering::Acquire);
        let mut results: Vec<_> = requests.iter().map(|&request| self.fresh_slot(request)).collect();
        if results.iter().all(Option::is_some) && self.heap_epoch.load(Ordering::Acquire) == initial_epoch {
            return results;
        }
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::RefreshSlots);
        let mut uploads = None;
        // Recording can request different record offsets for one slot. A
        // later failed write must also cancel an earlier pending publication.
        let mut publish = HashMap::new();
        let epoch = self.refresh_slots_locked(requests.iter().copied().map(|r| (r, None)), Some(&mut results), &mut state, &mut uploads, None,
            super::metal_refresh_ahead::Role::Record, None, false, None, |heap, index, publication| { publish.insert((heap, index), publication); });
        if let Some(uploads) = uploads { uploads.finish(); }
        self.publish_slots(&state, epoch, publish.into_iter().filter_map(|((heap, index), publication)| {
            publication.map(|publication| (heap, index, publication))
        }));
        if self.pending_regrow_rebind.pending() {
            let mut aliases = None;
            self.refresh_texture_aliases_locked(Default::default(), &mut state, &mut aliases);
            if let Some(uploads) = aliases { uploads.finish(); }
        }
        results
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn refresh_slots_locked<'a>(&'a self, requests: impl Iterator<Item = (SlotRequest, Option<SlotRecord>)>, mut results: Option<&mut [SlotResult]>, state: &mut MetalHeaps,
        uploads: &mut Option<super::metal_texture::TextureUploads<'a>>,
        mut profile: Option<&mut super::metal_frame_profile::DeferredRefreshBatch>,
        role: super::metal_refresh_ahead::Role,
        prepared: Option<&super::metal_prepare_ordinary::PreparedBatch>,
        skip_recheck_holds: bool,
        view_same: Option<&OrdinaryViewSame<'_>>,
        mut queue_publication: impl FnMut(usize, u32, Option<SlotPublication>)) -> u64 {
        use super::metal_frame_profile::{self as frame_profile, DeferredKind, DeferredMiss, DeferredSub};
        use super::metal_refresh_ahead::{self as ahead, Count, Role};
        // O1: why submit-time stamps miss, and what the helper's stamps
        // were worth there. Off without the frame profile and the helper.
        let classify = match role {
            Role::Submit => profile.is_some() && ahead::counting(),
            Role::Ahead => true,
            Role::Record => false,
        };
        let ahead_marks = role == Role::Submit && ahead::enabled();
        // L1c: only the submit thread's deferred refresh, under the heaps lock, predicts.
        debug_assert!(view_same.is_none() || role == Role::Submit);
        let MetalHeaps { heaps, encoded } = state;
        let epoch = self.heap_epoch.load(Ordering::Acquire);
        // Before any slot resolves: a change during resolution leaves its stamp stale.
        let memory = crate::descriptor::SlotMemory::now();
        let mut reused_rest = 0u64;
        // VICTORY_METAL_BUFFER_PURE_FAST (`buffer_pure_fast`): the previous
        // slot's heap entry, and plain buffer writes taken and declined.
        let buffer_fast = buffer_pure_fast::on();
        let refresh_fast = ahead::refresh_fast();
        let prepare_on = refresh_fast && role == Role::Submit && super::metal_prepare_ordinary::mode() == super::metal_prepare_ordinary::Mode::On;
        let mut hot = buffer_pure_fast::Hot::<MetalHeap>::default();
        let (mut plain_writes, mut plain_declined) = (0u64, 0u64);
        // VICTORY_METAL_VIEW_CONST_FAST, read once for the whole loop.
        let const_fast = crate::descriptor::view_const_fast();
        // L1c VICTORY_METAL_ORDINARY_VIEW_SAME: its census and the pending path's own counts.
        let mut vs_counts = super::metal_view_same::OrdinaryCounts::default();
        let mut vs_scratch = OrdinaryScratch::default();
        for (i, ((heap, index, handle), pre_resolved)) in requests.enumerate() {
            if let Some(results) = &mut results { results[i] = None; }
            if index >= heap.count() {
                if let Some(profile) = &mut profile {
                    profile.miss(DeferredKind::Ordinary, DeferredMiss::InvalidDestination, false, false);
                }
                continue;
            }
            let key = crate::descriptor::record_key(handle);
            // Recheck in order: an earlier miss may overwrite this slot
            // (two handles can address different offsets of the same slot).
            // W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4=1`): when `pure_pass`
            // already checked `slot_holds` on deduplicated `plan.ordinary()`
            // and handed over `pre_resolved`, skip the redundant check.
            let already_checked_miss = skip_recheck_holds && !classify && !ahead_marks && pre_resolved.is_some();
            if !already_checked_miss && let (Some(cache), Some(key)) = (heap.metal_slots.get(), key) {
                let checked = crate::clock_diet::start(classify && role == Role::Submit && ahead::sample_check());
                let holds = self.slot_holds(cache, index, key);
                if let Some(checked) = checked {
                    ahead::count(Count::HitChecks, 1);
                    ahead::count_since(Count::HitCheckNs, checked);
                }
                let stamp = (classify || ahead_marks).then(|| cache.stamp(index)).flatten();
                if ahead_marks && stamp.is_some_and(crate::descriptor::SlotStampRef::take_ahead) {
                    ahead::count(if holds { Count::HitsAtSubmit } else { Count::StaleAtSubmit }, 1);
                }
                if holds {
                    if let Some(results) = &mut results { results[i] = Some((cache.buffer.clone(), None)); }
                    if let Some(profile) = &mut profile { profile.hit(DeferredKind::Ordinary); }
                    continue;
                }
                if classify {
                    let why = stamp.map_or(ahead::StampMiss::Unpublished,
                        |stamp| stamp.miss_reason(key, || self.heap_epoch.load(Ordering::Acquire)));
                    ahead::note_miss(role, why);
                }
            }
            // VICTORY_METAL_PENDING_STAMPS=shadow: would a pending write's stamp keep it here?
            let refresh_shadow = (pending_stamps() == PendingStamps::Shadow).then(|| {
                let (Some(cache), Some(key)) = (heap.metal_slots.get(), key) else { return None };
                cache.shadow_stamp(index).filter(|stamp| stamp.holds_scoped(key, || self.heap_epoch.load(Ordering::Acquire)))
                    .map(|stamp| (key, stamp.scope_kind()))
            }).flatten();
            let census = role == Role::Submit && super::metal_direct_census::on();
            let _slot = frame_profile::sub(DeferredSub::Slot);
            // Timed with the slot's sub-phases (VICTORY_METAL_PROFILE_SUB_SAMPLE); the census times every slot.
            let profile_timed = profile.is_some() && frame_profile::slot_timed();
            let started = (profile_timed || census).then(Instant::now);
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            // SAFETY: `heaps` is reached only through `heap_entry` in this
            // loop, and no slot's `h` outlives its iteration.
            let h = unsafe { hot.get(heap_ptr, buffer_fast, || self.heap_entry(heaps, heap_ptr, heap.count())) };
            let Some(h) = h else {
                if let Some(profile) = &mut profile {
                    profile.miss(DeferredKind::Ordinary, DeferredMiss::InvalidDestination, false, false);
                }
                continue;
            };
            let shadow_before = refresh_shadow.and_then(|_| entry_now(h, index));
            // VICTORY_METAL_PREPARE_ORDINARY: the helper's description of
            // exactly this source and record; with `1`, bound and written here.
            let described = prepared.zip(key).and_then(|(batch, key)| self.prepared_recipe(batch, heap, index, handle, key));
            let described = described.or_else(|| {
                if !prepare_on { return None; }
                Self::prepared_from_record(heap, index, key?, pre_resolved.as_ref()?)
            });
            let prepared_write = described.zip(key).filter(|_| super::metal_prepare_ordinary::mode() == super::metal_prepare_ordinary::Mode::On)
                .and_then(|(recipe, key)| self.write_prepared(h, encoded, index, key, recipe));
            let mut vs_shadow = None;
            let write = match prepared_write {
                Some(write) => write,
                None => 'write: {
                    let mut record = match pre_resolved.filter(|r| r.key == key && key.is_some_and(crate::descriptor::record_is_live)) {
                        Some(r) => {
                            reused_rest += 1;
                            r
                        }
                        None => SlotRecord::with_mode(key, const_fast),
                    };
                    // L1c: a slot whose cached view still holds keeps its entry (`1`).
                    if let Some(vs) = view_same {
                        {
                            let _record = frame_profile::sub(DeferredSub::Record);
                            record.scope = Some(resource_slot_scope(&record));
                        }
                        match self.ordinary_view_same(heap_ptr, h, encoded, index, &record, vs, &mut vs_counts, &mut vs_scratch) {
                            OrdinaryStep::Hit(write) => break 'write write,
                            OrdinaryStep::Shadow(shadow) => vs_shadow = Some(shadow),
                            OrdinaryStep::Miss => {}
                        }
                    }
                    // VICTORY_METAL_BUFFER_PURE_FAST: a plain buffer view written
                    // from what its record read. In refresh-fast active mode
                    // this also serves a prepared recipe that could not bind.
                    // PREPARE_ORDINARY's shadow keeps its full-writer oracle.
                    if buffer_fast && (described.is_none() || prepare_on) {
                        match self.write_plain_buffer(h, encoded, index, &record, uploads) {
                            Some(write) => {
                                plain_writes += 1;
                                break 'write write;
                            }
                            None => plain_declined += 1,
                        }
                    }
                    if view_same.is_none() {
                        let _record = frame_profile::sub(DeferredSub::Record);
                        record.scope = Some(resource_slot_scope(&record));
                    }
                    // Shadow: the prediction's input, copied before the one ordinary write.
                    let oracle = described.zip(key).filter(|_| super::metal_prepare_ordinary::mode() == super::metal_prepare_ordinary::Mode::Shadow)
                        .map(|(recipe, key)| {
                            WINDOW_SEEN.set(super::metal_prepare_ordinary::Seen::None);
                            (recipe, key, snapshot_slot(h, index))
                        });
                    let uploads = uploads.get_or_insert_with(|| self.texture_upload_batch());
                    let write = match view_same.filter(|vs| vs.setup.mode.takes_hits()) {
                        // `1`: as the pending path writes a miss, and the slot's view recorded for the next boundary.
                        Some(vs) => {
                            // SAFETY: `index` is a title slot in the shared allocation; CPU writes hold the heaps lock.
                            let old = unsafe { h.entries.add(index as usize).read() };
                            self.write_slot_pending_fast_after(heap_ptr, h, encoded, index, old, &record, uploads,
                                super::metal_pending_fast::PendingFast::On, &self.ordinary_guard_env(vs), &mut vs_scratch.pending,
                                &mut vs_scratch.view_same, None, &mut vs_scratch.po2)
                        }
                        // Off and `shadow`: the base's write.
                        None => self.write_slot(h, encoded, index, &record, uploads),
                    };
                    if let Some((recipe, key, before)) = oracle {
                        prepare_ordinary::shadow(h, heap_ptr, index, key, &recipe, &before, WINDOW_SEEN.get(), &write);
                    }
                    write
                }
            };
            if let Some(shadow) = vs_shadow {
                ordinary_view_same_shadow(h, heap_ptr, index, &shadow, &write, &mut vs_counts);
            }
            let SlotWrite { entry, missing, guest_miss, scope, entry_written } = write;
            if let Some((key, kind)) = refresh_shadow {
                frame_profile::count(super::metal_frame_profile::Counter::PendStampRefreshHolds, 1);
                let after = entry_now(h, index);
                if shadow_before != after { pending_stamp_mismatch(index, key, kind, StampSite::Refresh, shadow_before, after); }
            }
            // Texture uploads and depth synchronization update the contents
            // of these allocations in place. Their descriptor IDs remain
            // stable until retirement or alias refresh. A buffer entry (a
            // direct wrapper) holds while the title memory registry and the
            // wrappers it was resolved against do not change (`SlotMemory`).
            // A fallback taken only because a mapping lock was busy
            // resolves again.
            let cacheable = missing.is_none() && entry != DescriptorEntry::NULL
                && (entry.gpu_va == 0 || !guest_miss.contended);
            let memory = (entry.gpu_va != 0).then_some(memory);
            let publication = key.filter(|_| cacheable).map(|key| (key, memory, scope));
            if role == Role::Ahead {
                ahead::count(Count::Resolved, 1);
                ahead::count(Count::EntriesChanged, u64::from(entry_written));
                match (publication.is_some(), scope) {
                    (true, SlotScope::Range(..)) => ahead::count(Count::PublishedRange, 1),
                    (true, SlotScope::Global) => ahead::count(Count::PublishedGlobal, 1),
                    _ => {}
                }
            }
            {
                let _publish = frame_profile::sub(DeferredSub::Publish);
                queue_publication(heap_ptr, index, publication);
            }
            let buffer_ns = started.filter(|_| entry.gpu_va != 0)
                .map(|started| Instant::now().saturating_duration_since(started).as_nanos() as u64);
            if let Some(profile) = &mut profile {
                let reason = DeferredMiss::from_write(key.is_some(), entry, missing.is_some(), guest_miss);
                profile.miss(DeferredKind::Ordinary, reason, entry_written, publication.is_some());
                // Only a sampled slot's time: the census times every slot.
                if entry.gpu_va != 0 { profile.buffer_miss(buffer_ns.filter(|_| profile_timed)); }
            }
            if census && let Some(ns) = buffer_ns {
                super::metal_direct_census::note_general(entry.texture_view_id != 0, ns);
            }
            if let Some(result) = results.as_mut() { result[i] = Some((h.buffer.clone(), missing)); }
        }
        if reused_rest != 0 {
            super::metal_pure_page_cache::note_rest_reused(reused_rest);
        }
        buffer_pure_fast::note(plain_writes, plain_declined);
        if view_same.is_some() {
            vs_counts.flush();
            super::metal_view_same::add_counts(super::metal_view_same::BatchCounts {
                pages_alloc: vs_scratch.view_same.pages_alloc,
                ..Default::default()
            });
        }
        epoch
    }

    /// The `metal-refresh-ahead` job for queued packet list `job`: resolve
    /// and publish the buffer slots its draws and dispatches read, so the
    /// submit thread finds their stamps fresh ([`super::metal_refresh_ahead`]
    /// has the invariants). No pressure reclaim, no texture slots, no
    /// residency flush: those stay on the submit thread.
    fn refresh_ahead(&self, job: u64, slots: &[super::metal_refresh_ahead::AheadSlot]) {
        use super::metal_refresh_ahead::{self as ahead, Count, Role};
        let started = crate::clock_diet::start(true);
        if super::metal_submit_trace::active() {
            let raw: Vec<(usize, u32)> = slots.iter().map(|&(heap_ptr, idx, _)| (heap_ptr, idx)).collect();
            super::metal_submit_trace::on_refresh_ahead(
                super::metal_render::three_d_frame_count() + 1,
                &raw,
            );
        }
        let mut late = false;
        let mut wanted: Vec<SlotRequest> = Vec::new();
        // VICTORY_METAL_VIEW_CONST_FAST, read once for the whole loop.
        let const_fast = crate::descriptor::view_const_fast();
        for (heap_ptr, index, handle) in ahead::unique(slots) {
            // Outside the heaps lock a heap is read only while its packets
            // wait in the mailbox: their encoding, execution and the title
            // seeing their fence all come after `taken`.
            if ahead::taken(job) { late = true; break; }
            let heap = crate::descriptor::heap(heap_ptr as crate::object::This);
            if index >= heap.count() { continue; }
            // Pool-scope slots are the pure pass's alone: not even checked here.
            if self.pure_owns(heap, index, handle) {
                ahead::count(Count::SkippedPoolScope, 1);
                continue;
            }
            if self.fresh_slot_cache((heap, index, handle)).is_some() {
                ahead::count(Count::Fresh, 1);
                continue;
            }
            let Some([i, generation]) = crate::descriptor::record_key(handle) else { continue };
            let buffer = crate::descriptor::read_view_at_with(const_fast, i, generation, |view| ahead::is_buffer_view(view,
                |resource| crate::resource::is_buffer(resource as crate::object::This))) == Some(true);
            if buffer { wanted.push((heap, index, handle)); }
        }
        ahead::count(Count::Buffer, wanted.len() as u64);
        // VICTORY_METAL_BRIDGE_DIET: one pool for the job, else one per batch.
        let _job_pool = victory_metal::bridge_diet::job_pool();
        let mut holds = ahead::Holds::new(&wanted);
        while !holds.done() {
            if late || super::metal_shutdown::requested() { break; }
            holds.before_yield();
            let yielded = ahead::yield_to_submit(job);
            let _pool = victory_metal::bridge_diet::batch_pool();
            let waited = crate::clock_diet::start(true);
            // VICTORY_METAL_HEAPS_SUBMIT_PRIORITY=1: never blocks; a batch
            // it gives up on is the submit thread's, as a late one is.
            let (state, saw_submit) = ahead::lock_for_batch(job, yielded,
                || heaps_lock::try_lock_ahead(&self.heaps),
                || heaps_lock::lock(&self.heaps, HeapsSite::RefreshAhead));
            ahead::count_since(Count::AheadWaitNs, waited);
            let saw_submit = ahead::contended(yielded, saw_submit);
            let Some(mut state) = state else {
                // The batch it gave up on is the submit thread's.
                holds.skip(saw_submit);
                late = ahead::taken(job);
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
            // With REFRESH_YIELD sized now, under the lock: a wait seen while yielding or locking shrinks this hold.
            let taken = holds.take(saw_submit);
            ahead::count(Count::Batches, 1);
            // Again under the lock: a boundary may have given a slot to the
            // pure pass since it was looked at (its stamp is pool scope now).
            // VICTORY_METAL_AHEAD_DEMAND_YIELD (or DEFERRED_ORDINARY_V3): looked at slot by slot, as
            // the hold serves them, so what it did not serve goes back.
            let demand = ahead::hold_cuts();
            let pure_owned = |&(heap, index, handle): &SlotRequest| {
                let pure = self.pure_owns(heap, index, handle);
                if pure { ahead::count(Count::SkippedPoolScope, 1); }
                pure
            };
            let pure_active = super::metal_pure_slots::mode() == super::metal_pure_slots::Mode::Active;
            let owned: Vec<SlotRequest>;
            let batch = if pure_active && !demand {
                owned = taken.iter().copied().filter(|slot| !pure_owned(slot)).collect();
                owned.as_slice()
            } else {
                taken
            };
            if !demand { ahead::note_held_slots(batch.len()); }
            let served = std::cell::Cell::new(0);
            let requests = ahead::DemandCut::new(batch, &served, demand, ahead::submit_waiting_now)
                .filter(|slot| !(demand && pure_active && pure_owned(slot)));
            let fast_windows = self.fast_windows();
            let mut uploads = None;
            let mut publish = Vec::new();
            let epoch = self.refresh_slots_locked(requests.map(|r| (r, None)), None, &mut state, &mut uploads, None, Role::Ahead, None, false, None,
                |heap, index, publication| {
                    if let Some(publication) = publication { publish.push((heap, index, publication)); }
                });
            if demand {
                ahead::note_held_slots(served.get());
                ahead::give_back_unserved(&mut holds, taken.len(), served.get());
            }
            drop(fast_windows);
            // Buffer views queue no uploads; the batch only had to exist.
            if let Some(uploads) = uploads { uploads.finish(); }
            ahead::count(Count::Published, publish.len() as u64);
            let marks: Vec<_> = publish.iter().map(|&(heap, index, _)| (heap, index)).collect();
            self.publish_slots(&state, epoch, publish);
            for (heap, index) in marks { state.heaps[&heap].freshness.mark_ahead(index); }
            // VICTORY_METAL_REFRESH_YIELD: the drain stays pending for the submit thread's next hold.
            // VICTORY_METAL_AHEAD_DEMAND_YIELD: so does it while the submit thread waits.
            if self.pending_regrow_rebind.pending() {
                if !ahead::helper_drains_aliases() {
                    super::metal_lever_telemetry::add(super::metal_lever_telemetry::Count::YieldAliasDrainsLeft, 1);
                } else if demand && ahead::submit_waiting_now() {
                    super::metal_lever_telemetry::add(super::metal_lever_telemetry::Count::DemandAliasDrainsLeft, 1);
                } else {
                    let mut aliases = None;
                    self.refresh_texture_aliases_locked(Default::default(), &mut state, &mut aliases);
                    if let Some(uploads) = aliases { uploads.finish(); }
                }
            }
            ahead::release(state, held, saw_submit);
        }
        ahead::count(Count::Late, u64::from(late));
        ahead::count_since(Count::AheadBusyNs, started);
    }

    /// `VICTORY_METAL_AHEAD_REST_WRITE` ([`super::metal_refresh_ahead::rest_write`]):
    /// the Direct and typed candidates the helper's pool pass for list `job`
    /// left (`PurePass::ahead_rest`, each with the record it read), written
    /// one by one as buffer entries ([`Self::write_rest_slot`]) and
    /// published with the general path's stamps and marked as written
    /// ahead, so the boundary finds them holding. Ordering and lifetime are
    /// R1's: only before the submit thread takes the list, checked again
    /// under the heaps lock. Each hold is one batch
    /// ([`super::metal_refresh_ahead::next_batch_size`], the submit priority
    /// read once here) and ends at the first slot before which the submit
    /// thread waits for the lock ([`super::metal_refresh_ahead::rest_hold`]);
    /// the next hold takes the slots after it. A submit thread waiting
    /// before a hold's first slot, a lock given up or the list taken leave
    /// the remaining slots to the boundary. A hold during which the heap
    /// epoch moved publishes nothing (as the pool batches). No texture
    /// upload batch and no texture regrow drain: those stay the boundary's.
    pub(super) fn write_rest_ahead(&self, job: u64, slots: &[(SlotRequest, [u32; 2])]) -> RestWrite {
        use super::metal_refresh_ahead::{self as ahead, Count};
        let mut out = RestWrite { published: crate::fx::Set::default(), late: false };
        ahead::count(Count::RestOffered, slots.len() as u64);
        let priority = ahead::submit_priority();
        let mut at = 0;
        while at < slots.len() {
            let late = ahead::taken(job);
            if late || super::metal_shutdown::requested() {
                out.late = late;
                ahead::count(Count::RestLeft, (slots.len() - at) as u64);
                break;
            }
            let yielded = ahead::yield_to_submit(job);
            // Inside the pool batch's pool, or (bridge diet) its job's.
            let _pool = victory_metal::bridge_diet::batch_pool();
            let waited = crate::clock_diet::start(true);
            let (state, saw_submit) = ahead::lock_for_batch(job, yielded,
                || heaps_lock::try_lock_ahead(&self.heaps),
                || heaps_lock::lock(&self.heaps, HeapsSite::RefreshAhead));
            ahead::count_since(Count::AheadWaitNs, waited);
            let saw_submit = ahead::contended(yielded, saw_submit);
            let Some(mut state) = state else {
                ahead::count(Count::RestLeft, (slots.len() - at) as u64);
                out.late = ahead::taken(job);
                break;
            };
            let held = ahead::hold_start();
            // Under the heaps lock the submit thread cannot get past this
            // list's boundary refresh, so its heaps stay alive.
            if ahead::taken(job) {
                out.late = true;
                ahead::release(state, held, saw_submit);
                ahead::count(Count::RestLeft, (slots.len() - at) as u64);
                break;
            }
            ahead::count(Count::RestBatches, 1);
            // Sized under the lock: a wait seen while yielding or locking shrinks this hold.
            let (size, quantum) = ahead::next_batch(priority, saw_submit);
            let end = slots.len().min(at + size);
            let epoch = self.heap_epoch.load(Ordering::Acquire);
            // Before any slot resolves: a change during resolution leaves its stamp stale.
            let memory = SlotMemory::now();
            let fast_windows = self.fast_windows();
            let mut publish = Vec::new();
            let hold = ahead::rest_hold(&slots[at..end], ahead::submit_waits, |(request, key)| {
                let (heap, index, publication, entry_written) = self.write_rest_slot(&mut state, request, key, memory)?;
                // Published (and marked ahead) whether or not the bytes changed.
                publish.push((heap, index, publication));
                Ok(entry_written)
            });
            // The slots served, not sized: a tail cut by a waiting submit thread is the next hold's.
            if let Some(quantum) = quantum { ahead::note_yield_hold(quantum, hold.served); }
            drop(fast_windows);
            if epoch == self.heap_epoch.load(Ordering::Acquire) {
                ahead::count(Count::RestPublished, publish.len() as u64);
                let marks: Vec<_> = publish.iter().map(|&(heap, index, _)| (heap, index)).collect();
                self.publish_slots(&state, epoch, publish);
                for &(heap, index) in &marks { state.heaps[&heap].freshness.mark_ahead(index); }
                out.published.extend(marks);
            } else {
                ahead::count(Count::RestEpochDropped, publish.len() as u64);
                for (heap, index, _) in publish { state.heaps[&heap].freshness.invalidate(index); }
            }
            ahead::release(state, held, saw_submit);
            match hold.finish(at, slots.len()) {
                Some(next) => at = next,
                None => break,
            }
        }
        out
    }

    /// One rest candidate of the refresh-ahead helper
    /// ([`Self::write_rest_ahead`]), under the heaps lock: `captured`, the
    /// record the pool pass read, written as a buffer entry and its
    /// publication given with whether the entry's bytes changed
    /// (`entry_written`: a stale stamp over identical bytes is `false`), or
    /// why it is left to the boundary
    /// ([`super::metal_refresh_ahead::RestSkip`]; nothing written then).
    /// Only a live record the slot's handle still names, whose view read
    /// under the views lock ([`SlotFacts`]) is a buffer or typed buffer
    /// view, over a Direct window through a stable wrapper. Its entry comes
    /// from those facts alone ([`super::metal_heap::entry_named`]): no
    /// title resource is read once the views lock is let go, and no
    /// texture, sampler or upload batch is touched. `memory`: read before
    /// the hold's first slot resolved.
    fn write_rest_slot(&self, state: &mut MetalHeaps, (heap, index, handle): SlotRequest, captured: [u32; 2], memory: SlotMemory)
        -> Result<(usize, u32, SlotPublication, bool), super::metal_refresh_ahead::RestSkip> {
        use super::metal_heap::Missing;
        use super::metal_refresh_ahead::{self as ahead, Count, RestSkip};
        let key = ahead::rest_key(captured, crate::descriptor::record_key(handle), crate::descriptor::record_is_live)?;
        let heap_ptr = std::ptr::from_ref(heap) as usize;
        if index >= heap.count() { return Err(RestSkip::Unresolved); }
        if heap.metal_slots.get().is_some_and(|cache| self.slot_holds(cache, index, key)) { return Err(RestSkip::Fresh); }
        let record = SlotRecord::new(Some(key));
        // Again under the lock: a pool stamp, or a view a pool buffer answers.
        if self.pure_owns_record(heap, index, &record) { return Err(RestSkip::Pool); }
        let Some((view, sampled)) = record.resolve() else { return Err(RestSkip::KeyChanged) };
        let facts = record.facts();
        ahead::rest_buffer_view(view, *sampled, facts.buffer)?;
        let MetalHeaps { heaps, encoded } = state;
        let Some(h) = heaps.get_mut(&heap_ptr).filter(|h| index < h.count) else { return Err(RestSkip::Unresolved) };
        let generation = super::title_memory::title_memory_generation();
        let mut guest = SlotGuest { scope: Some(SlotScope::Global), ..SlotGuest::default() };
        let mut refused = None;
        let uav = matches!(view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..));
        let entry = super::metal_dual_name::at(super::metal_dual_name::Site::Slot, uav, || {
            super::metal_heap::entry_named(view, facts.buffer, &mut |va, bytes| {
                if uav {
                    super::metal_depth_uav_scope::note_gpu_write_range(va, Some(bytes));
                }
                match self.rest_window(va, bytes, &mut guest) {
                    Ok((buffer, offset)) => buffer.gpu_address + offset,
                    Err(why) => {
                        refused = Some(why);
                        0
                    }
                }
            })
        });
        let entry = match entry {
            Ok(entry) if entry != DescriptorEntry::NULL => entry,
            // A view of no bytes, or past its buffer: the boundary writes NULL.
            Ok(_) => return Err(RestSkip::Kind),
            Err(Missing::Typed { va, bytes, format }) => {
                if uav {
                    super::metal_depth_uav_scope::note_gpu_write_range(va, Some(bytes));
                }
                let (buffer, offset) = self.rest_window(va, bytes, &mut guest)?;
                self.typed_view(&buffer, offset, bytes, format).map_err(|_| RestSkip::Unresolved)?.0
            }
            Err(_) => return Err(refused.unwrap_or(RestSkip::Kind)),
        };
        if super::title_memory::title_memory_generation() != generation { return Err(RestSkip::Unresolved); }
        // As `write_slot`, from the table entry read under the views lock.
        if let Some(tables) = &mut h.tables { tables.tables.set(index, facts.table.0, facts.table.1); }
        let resolved = ResolvedSlot {
            key: Some(key), entry, sampled_address: None, missing: None, provisional: None, provisional_token: None,
            denied: false, shown_nothing: None, guest,
        };
        let (write, _) = self.finish_write_record(h, encoded, index, resolved, false, false);
        ahead::count(Count::EntriesChanged, u64::from(write.entry_written));
        Ok((heap_ptr, index, (key, Some(memory), write.scope), write.entry_written))
    }

    /// The stable wrapper of title range `[va, va+bytes)` for a rest
    /// candidate ([`Self::write_rest_slot`]): a Direct window only
    /// ([`super::metal_refresh_ahead::rest_backing`], asked before any
    /// wrapper is bound, so no guest wrapper is made for it), and a wrapper
    /// that is neither a guest wrapper nor a pool section's, bound with no
    /// mapping refusal ([`super::metal_refresh_ahead::rest_wrapper`]). The
    /// slow bind binds that checked Direct window itself
    /// ([`Self::descriptor_window_from`]): a scatter remap after the check
    /// fails the bind's validation instead of making a guest wrapper.
    fn rest_window(&self, va: u64, bytes: u64, guest: &mut SlotGuest) -> Result<(Buffer, u64), super::metal_refresh_ahead::RestSkip> {
        use super::metal_refresh_ahead::{self as ahead, RestSkip};
        // A hit already proved Direct backing, checked the mapping and range
        // generations, and excludes guest/pool wrappers. The slow path still
        // resolves provenance before binding any new window.
        if ahead::refresh_fast() && let Ok((buffer, offset)) = Self::descriptor_window_hit(va, bytes, guest) {
            super::metal_dual_name::note_resolved(va, bytes, buffer.gpu_address + offset);
            return Ok((buffer, offset));
        }
        let provenance = super::title_memory::title_memory_resolve(va, bytes);
        ahead::rest_backing(provenance)?;
        let found = self.descriptor_window_from(va, bytes, guest, Some(provenance));
        let miss = guest.miss;
        let (buffer, offset) = found.ok_or(RestSkip::Unresolved)?;
        ahead::rest_wrapper(buffer.guest, buffer.in_pool(), miss.contended || miss.denied || miss.awaits_remap)?;
        Ok((buffer, offset))
    }

    /// Single-slot form, with the same freshness and upload semantics.
    pub(crate) fn refresh_slot(
        &self, heap: usize, count: u32, index: u32, handle: u64,
    ) -> SlotResult {
        let title = crate::descriptor::heap(heap as crate::object::This);
        debug_assert_eq!(title.count(), count);
        self.refresh_slots(&[(title, index, handle)]).pop().flatten()
    }

    /// A target may have been allocated after an SRV of the same memory was
    /// encoded. Re-resolve those slots before executing any recorded lists.
    ///
    /// Also the slots sampling title-filled textures a remap made obsolete
    /// (`evict_remapped_textures`): their cached entries go, and the slots
    /// are made again from what the memory shows now, before anything
    /// encoded from this boundary on reads them.
    ///
    /// Called at a submit boundary only: it releases held regrow slots
    /// (`release_held_regrows`).
    pub(in crate::backend) fn refresh_texture_aliases(&self) {
        self.rebind_texture_views_at(self.evict_remapped_textures(), true);
    }

    pub(in crate::backend) fn rebind_texture_views(&self, remapped: super::metal_texture::RemapEviction) {
        self.rebind_texture_views_at(remapped, false);
    }

    fn rebind_texture_views_at(&self, remapped: super::metal_texture::RemapEviction, boundary: bool) {
        self.promote_filled_regrows();
        let held = boundary && self.has_held_regrows();
        if remapped.addresses.is_empty()
            && remapped.ids.is_empty()
            && !held
            && !self.changed_color_targets.pending()
            && !self.pending_regrow_rebind.pending()
        {
            return;
        }
        if held {
            // Released under the heaps lock: wait before it.
            self.wait_held_regrows();
        }
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let mut uploads = None;
        let kept = if held { self.release_held_regrows(&mut uploads, false) } else { Vec::new() };
        self.refresh_texture_aliases_locked(remapped, &mut state, &mut uploads);
        if let Some(uploads) = uploads { uploads.finish(); }
        drop(state);
        self.requeue_held_regrows(kept);
    }

    pub(super) fn refresh_texture_aliases_locked<'a>(&'a self, remapped: super::metal_texture::RemapEviction,
        state: &mut MetalHeaps, uploads: &mut Option<super::metal_texture::TextureUploads<'a>>) {
        let mut targets = self.changed_color_targets.take();
        targets.extend(&remapped.addresses);
        let mut ids = remapped.ids;
        let regrown = self.pending_regrow_rebind.take();
        if targets.is_empty() && ids.is_empty() && regrown.is_empty() {
            return;
        }
        let MetalHeaps { heaps, encoded } = state;
        if !regrown.is_empty() {
            let cells = regrown.iter().map(|&id| encoded.texture_cells.cells(id).count() as u64).sum();
            super::metal_texture_trim::note_rebound_cells(super::metal_render::recording_frame(), cells);
        }
        ids.extend(regrown);
        let po2 = super::metal_pending_offlock_v2::mode();
        let mut epoch_bumped = false;
        if po2 == super::metal_pending_offlock_v2::Mode::Off {
            self.heap_epoch.fetch_add(1, Ordering::Release);
            epoch_bumped = true;
        }
        let invalidated = encoded.invalidate(&ids, &targets);
        if !epoch_bumped && super::metal_pending_offlock_v2::should_bump_alias_epoch(po2, invalidated, 0) {
            self.heap_epoch.fetch_add(1, Ordering::Release);
            epoch_bumped = true;
        }
        let mut remapped_cells = HashMap::<usize, Vec<u32>>::new();
        for (ptr, slot) in ids.iter().flat_map(|&id| encoded.texture_cells.cells(id)) {
            remapped_cells.entry(ptr).or_default().push(slot);
        }
        let trace_on = super::metal_submit_trace::active();
        let mut trace_inits = Vec::new();
        let mut trace_aliases = Vec::new();
        let mut rewritten = 0usize;
        for (&ptr, heap) in heaps.iter_mut() {
            let mut affected = heap.aliases.affected(&targets);
            affected.extend(remapped_cells.remove(&ptr).into_iter().flatten()
                .filter_map(|slot| heap.texture_keys.get(slot).map(|key| (slot, key))));
            affected.sort_unstable_by_key(|&(slot, _)| slot);
            affected.dedup_by_key(|cell| cell.0);
            if !affected.is_empty() {
                rewritten += affected.len();
                if !epoch_bumped
                    && super::metal_pending_offlock_v2::should_bump_alias_epoch(po2, invalidated, rewritten)
                {
                    self.heap_epoch.fetch_add(1, Ordering::Release);
                    epoch_bumped = true;
                }
            }
            for (slot, key) in affected {
                if trace_on {
                    trace_inits.push((ptr, trace_slot_init(heap, slot)));
                }
                let cell = CellCount::before(heap, slot);
                self.refresh_record_cell(heap, encoded, slot, key, uploads.get_or_insert_with(|| self.texture_upload_batch()));
                cell.after(heap, slot, super::metal_frame_profile::Counter::HsAliasCells, super::metal_frame_profile::Counter::HsAliasSame);
                if trace_on {
                    let after = trace_slot_init(heap, slot);
                    trace_aliases.push((ptr, super::metal_submit_trace::TraceAliasSlot {
                        heap_idx: 0,
                        slot_index: slot,
                        gpu_va: after.gpu_va,
                        metadata: after.metadata,
                        title_va: after.title_va,
                        bytes: after.bytes,
                    }, after.kind));
                }
            }
        }
        if trace_on && !trace_aliases.is_empty() {
            let trace_heaps: Vec<(usize, u64, u32, u32)> = heaps.iter()
                .map(|(&ptr, h)| (ptr, h.buffer.handle(), h.count, h.freshness.memory_base))
                .collect();
            let frame_3d = super::metal_render::three_d_frame_count() + 1;
            super::metal_submit_trace::on_boundary_heaps(frame_3d, &trace_heaps);
            super::metal_submit_trace::on_boundary_slot_inits(frame_3d, trace_inits);
            super::metal_submit_trace::on_boundary_aliases(frame_3d, trace_aliases);
        }
        if po2 != super::metal_pending_offlock_v2::Mode::Off
            && super::metal_pending_offlock_v2::is_noop_alias_refresh(invalidated, rewritten)
        {
            super::metal_pending_offlock_v2::count(super::metal_pending_offlock_v2::Count::NoopAliasEpochElided, 1);
        }
    }
}
