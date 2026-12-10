//! Submission boundary: lock the descriptor heaps, refresh the slots a submission names, and stage
//! the off-lock pre-pass (`boundary_slots`, `pending_before_lock`, `lock_heaps_at_boundary`).
use super::*;
use super::stale_boundary::StaleRun;

impl WindowGuardScope {
    fn enter() -> Self {
        Self(CAPTURE_WINDOW_GUARD.replace(true))
    }
}

impl MetalBackend {
    /// The heaps lock for the submit thread's boundary: the refresh-ahead
    /// helper yields to it, and the wait is counted (`metal_refresh_ahead`).
    fn lock_heaps_at_boundary(&self) -> HeapsGuard<'_> {
        use super::metal_refresh_ahead as ahead;
        let counting = ahead::counting();
        let waited = crate::clock_diet::start(counting);
        let _wants = ahead::submit_wants();
        let state = heaps_lock::lock(&self.heaps, HeapsSite::Boundary);
        // The wait is read first, before any count (as with the diet off).
        let waited = waited.map(|waited| waited.elapsed().as_nanos() as u64);
        if counting {
            ahead::count(ahead::Count::SubmitLocks, 1);
        }
        if let Some(ns) = waited {
            ahead::count(ahead::Count::SubmitWaitNs, ns);
            ahead::count_max(ahead::Count::SubmitWaitMaxNs, ns);
        }
        state
    }

    /// `VICTORY_METAL_HS_STAGE_UNLOCKED` / `VICTORY_METAL_PENDING_OFFLOCK_V2`,
    /// before the boundary's heaps lock: takes the pending slots of the heaps
    /// this submission uses (keeping their drains in `drains`) and decodes
    /// their records. Textures (`Shader`, `Unordered`, `Placed`) the slots
    /// name that still need making, regrowing or staging get it here, their
    /// uploads committed before the lock (`shadow`: every slot's entry is
    /// made, for comparison under the lock).
    #[allow(clippy::too_many_arguments)]
    fn pending_before_lock<'h>(
        &self,
        used: &super::metal_retire::HeapUse,
        plan: &super::metal_submit_plan::BoundarySlots,
        hsu: super::metal_hs_unlocked::Mode,
        po2: super::metal_pending_offlock_v2::Mode,
        drains: &mut Vec<crate::descriptor::MetalDrain<'h>>,
        heaps_drained: &mut u64,
        po2_stats: &mut super::metal_pending_offlock_v2::BatchCounts,
    ) -> HashMap<usize, Vec<PreSlot>> {
        use super::metal_frame_profile::{self as frame_profile, Counter};
        use super::metal_hs_unlocked::Mode as HsuMode;
        use super::metal_pending_offlock_v2::Count as Po2Count;
        let hsu_shadow = hsu == HsuMode::Shadow;
        let po2_active = po2.stages_offlock();
        let ptrs: Vec<usize> = {
            let state = heaps_lock::lock(&self.heaps, HeapsSite::Boundary);
            state.heaps.iter().filter(|(_, heap)| used.heap(heap.buffer.handle()).is_some()).map(|(&ptr, _)| ptr).collect()
        };
        let mut pre = HashMap::new();
        let mut uploads = None;
        let mut warmed = 0u64;
        for ptr in ptrs {
            let title: &'h crate::descriptor::Heap = crate::descriptor::heap(ptr as crate::object::This);
            if title.metal_clean() { continue; }
            drains.push(title.begin_metal_drain());
            *heaps_drained += 1;
            let slots: &mut Vec<PreSlot> = pre.entry(ptr).or_default();
            let cache = (hsu == HsuMode::Off).then(|| title.metal_slots.get()).flatten();
            for index in title.take_pending() {
                if plan.contains(ptr, index) { continue; }
                let key = title.handle(index).and_then(crate::descriptor::record_key);
                if let Some(cache) = cache {
                    if let Some(key) = key && self.slot_holds(cache, index, key) {
                        continue;
                    }
                    if cache.stamp(index).is_some_and(crate::descriptor::SlotStampRef::is_pool) {
                        slots.push(PreSlot { index, key, record: SlotRecord::new(key), unlocked: None, offlock_v2: None });
                        continue;
                    }
                }
                let record = SlotRecord::new(key);
                let view = key.filter(|&key| crate::descriptor::record_is_live(key))
                    .and_then(|_| record.resolve()).map(|(view, _)| view);
                let mut unlocked = None;
                let mut offlock_v2 = None;
                if let Some(view) = view {
                    let tex_res = view_texture(view);
                    let po2_stage = po2_active && tex_res.is_some_and(|r| self.entry_would_stage_v2(r, view));
                    let hsu_stage = hsu != HsuMode::Off && (hsu_shadow || tex_res.is_some_and(|r| self.entry_would_stage(r)));
                    if po2_stage || hsu_stage {
                        let uploads = uploads.get_or_insert_with(|| self.texture_upload_batch());
                        let made = self.encode_slot_indexed(view, uploads, &mut SlotGuest::default(), None, true);
                        let provisional = uploads.take_provisional();
                        uploads.take_provisional_token();
                        if hsu != HsuMode::Off {
                            warmed += 1;
                        }
                        if hsu_shadow {
                            unlocked = made.ok().map(|entry| (entry, provisional));
                        }
                        // W12-260b: capture remap_seq and per-texture gen AFTER encode_slot_indexed
                        // so our own texture creation/regrow does not self-invalidate OfflockV2Pre.
                        if po2_stage && let Some(r) = tex_res {
                            let resource = r as usize;
                            let remap_seq = self.texture_remap_seq.load(Ordering::Acquire);
                            let tex_gen = super::metal_pending_offlock_v2::snapshot_texture_gen(resource);
                            po2_stats.add(Po2Count::OfflockStaged, 1);
                            offlock_v2 = Some(OfflockV2Pre {
                                resource,
                                remap_seq,
                                tex_gen,
                            });
                        }
                    }
                }
                slots.push(PreSlot { index, key, record, unlocked, offlock_v2 });
            }
        }
        super::metal_texture::take_transient_denial();
        super::metal_texture::take_shown_nothing();
        if let Some(uploads) = uploads { uploads.finish(); }
        if hsu != HsuMode::Off {
            frame_profile::count(Counter::HsuWarmed, warmed);
        }
        pre
    }

    pub(in crate::backend) fn boundary_slots(&self, used: &super::metal_retire::HeapUse, ops: &[&super::metal_render::MetalOp], remap: bool,
        scratch: &mut BoundaryScratch, prepared: Option<&super::metal_refresh_ahead::Prepared>) {
        use super::metal_frame_profile::{
            self as frame_profile, DeferredKind, DeferredMiss, DeferredPhase, DeferredRefreshBatch, DeferredSub, Stage as FrameStage,
        };
        use super::metal_render::MetalOp;
        let fixed_on = super::super::metal_pure_fixed_laps::enabled();
        let fixed_boundary_entry = super::super::metal_pure_fixed_laps::start(fixed_on);
        let BoundaryScratch {
            plan,
            pending_publish,
            publish,
            pure_pages,
            typed_mirror,
            offlock_pre,
            offlock_handled,
            windows,
            par_sync,
        } = scratch;
        pending_publish.clear();
        publish.clear();
        offlock_pre.clear();
        offlock_handled.clear();
        // Constant windows: the zero buffer's address, taken before the heaps lock.
        let window_zero = super::metal_const_window::enabled().then(|| self.const_window_zero().unwrap_or(0));
        {
            let _stage = frame_profile::nested(FrameStage::SubmitDeferredPlan);
            if super::metal_plan_scratch::census() {
                let (slots, groups) = ops.iter().map(|op| match op {
                    MetalOp::Compute(cmd) => cmd.deferred_slots.len(),
                    MetalOp::Draw(cmd) => cmd.deferred_slots.len(),
                    _ => 0,
                }).fold((0, 0), |(slots, groups), n| (slots + n as u64, groups + u64::from(n != 0)));
                frame_profile::count(frame_profile::Counter::PlanCensusDeferredSlots, slots);
                frame_profile::count(frame_profile::Counter::PlanCensusDeferredGroups, groups);
            }
            let writes_before = plan.writes.capacity();
            let index_before = plan.index_capacity();
            plan.fill_groups(ops.iter().map(|op| match op {
                MetalOp::Compute(cmd) => cmd.deferred_slots.as_slice(),
                MetalOp::Draw(cmd) => cmd.deferred_slots.as_slice(),
                _ => &[],
            }));
            frame_profile::note_submit_scratch(writes_before, plan.writes.len(), plan.writes.capacity());
            frame_profile::note_submit_scratch(index_before, plan.index_len(), plan.index_capacity());
        }
        let requests = plan.ordinary().map(|slot| {
            let heap = crate::descriptor::heap(slot.heap as crate::object::This);
            (heap, slot.index, slot.handle)
        });
        use frame_profile::{Counter as Hs, count_us};
        {
            let _part = count_us(Hs::HsEvictIdleUs);
            self.evict_idle_textures(used);
        }
        let remapped = {
            let _part = count_us(Hs::HsEvictRemappedUs);
            self.evict_remapped_textures()
        };
        // VICTORY_METAL_TEX_OFFLOCK_ALLOC: new read-only textures the slots
        // name are made here, without the heaps lock.
        if super::metal_texture_offlock::enabled() {
            self.offlock_premake(used, plan);
        }
        // VICTORY_METAL_HS_STAGE_UNLOCKED / VICTORY_METAL_PENDING_OFFLOCK_V2:
        // pending slots taken and decoded, and their textures staged, before
        // the lock (and before the held regrows wait, which then covers
        // regrows made here).
        let hsu = super::metal_hs_unlocked::mode();
        let po2 = super::metal_pending_offlock_v2::mode();
        let mut po2_stats = super::metal_pending_offlock_v2::BatchCounts::default();
        let mut drains = Vec::new();
        let mut heaps_drained = 0u64;
        let mut pre = if hsu == super::metal_hs_unlocked::Mode::Off
            && !po2.stages_offlock()
        {
            HashMap::new()
        } else {
            let _part = (hsu != super::metal_hs_unlocked::Mode::Off).then(|| count_us(Hs::HsuPrepassUs));
            self.pending_before_lock(used, plan, hsu, po2, &mut drains, &mut heaps_drained, &mut po2_stats)
        };
        // View regrows whose copy completed go in the cache before this
        // submission's slots are made.
        self.promote_filled_regrows();
        // Held regrows are released under the heaps lock: wait before it.
        self.wait_held_regrows();
        // Null textures `=null` lookups wanted wait for the GPU: made before it too.
        self.make_wanted_nulls();
        // W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4`): in `Mode::On`, install
        // persistent `FAST_WINDOWS`/`FAST_RADIX` + `TypedMirror` and
        // pre-resolve Direct plain/typed ordinary slots BEFORE acquiring
        // `HeapsGuard`. In `Mode::Shadow`, keep baseline per-boundary
        // `fast_windows` (no cross-boundary persistence) and install only
        // `TypedMirror` for shadow comparison.
        let pin_sole = super::metal_direct_pin::setting() == super::metal_direct_pin::Pin::Sole;
        let v4_mode = super::metal_ordinary_fast_v4::mode();
        let persist_windows = v4_mode == super::metal_ordinary_fast_v4::Mode::On && !pin_sole;
        let _persistent_fast = (v4_mode != super::metal_ordinary_fast_v4::Mode::Off)
            .then(|| PersistentFastScope::enter(self, typed_mirror, persist_windows));
        // W12-259b: skip the off-lock `plan.ordinary()` double-scan in `Mode::On`
        // (98% pool/texture/non-Direct misses); keep `TypedMirror`, `PersistentWindows`,
        // `FAST_RADIX`, and `write_direct_or_typed_fast` active in `write_plain_buffer`.
        if v4_mode == super::metal_ordinary_fast_v4::Mode::Shadow {
            self.pre_resolve_ordinary_offlock(plan, offlock_pre);
        }
        let recorded = std::mem::take(&mut *self.recorded_uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let profiling = frame_profile::enabled();
        frame_profile::count(Hs::HsCalls, 1);
        if profiling {
            static LAST_EPOCH: AtomicU64 = AtomicU64::new(0);
            let now = self.heap_epoch.load(Ordering::Acquire);
            let last = LAST_EPOCH.swap(now, Ordering::Relaxed);
            frame_profile::count(Hs::HsEpochMoves, now.saturating_sub(last).min(1 << 20));
        }
        let lock_part = count_us(Hs::HsLockUs);
        let fixed_heaps_lock = super::super::metal_pure_fixed_laps::start(fixed_on);
        let mut state = self.lock_heaps_at_boundary();
        let fixed_heaps_lock_wait_ns = super::super::metal_pure_fixed_laps::elapsed_ns(fixed_heaps_lock);
        // Held regrows made from here to the release after the slot writes
        // are this boundary's own: that release waits for a non-view one.
        let slot_writes = super::metal_texture::BoundarySlotWrites::begin();
        self.forced_retire(&mut state);
        if super::metal_ordinary_flat_v5::on() {
            let frame = super::metal_render::three_d_frame_count();
            if frame != self.last_probed_epoch_frame.load(Ordering::Relaxed) {
                self.last_probed_epoch_frame.store(frame, Ordering::Relaxed);
                for heap in state.heaps.values() {
                    if let Some(table) = heap.facts_table() {
                        table.rotate_probed_epoch();
                    }
                }
                super::metal_ordinary_flat_v5::count_fast(
                    super::metal_ordinary_flat_v5::Count::ProbedEpochRotations,
                    1,
                );
            }
        }
        drop(lock_part);
        {
            let _part = count_us(Hs::HsPinUs);
            self.direct_pin_boundary(&mut state);
            self.typed_cap_boundary(&mut state);
            self.texture_index_check(&state);
        }
        let mut uploads = None;
        {
            let _part = count_us(Hs::HsRecordedUs);
            for texture in recorded.into_values().filter_map(|texture| texture.upgrade()) {
                frame_profile::count(Hs::HsRecordedTextures, 1);
                uploads.get_or_insert_with(|| self.texture_upload_batch()).add(&texture, texture.alloc_first_mip);
            }
        }
        // VICTORY_METAL_PENDING_STAMPS: as refresh, epoch and memory before any write.
        let stamps = pending_stamps_now();
        let pending_fast = super::metal_pending_fast::pending_fast_mode();
        let view_same_env = LiveGuardEnv {
            aliases_clean: remapped.ids.is_empty()
                && remapped.addresses.is_empty()
                && !self.changed_color_targets.pending(),
            pending_offlock_v2: po2,
        };
        let _window_guard_scope = WindowGuardScope::enter();
        let fast_windows = (!persist_windows).then(|| self.fast_windows());
        let pending_epoch = self.heap_epoch.load(Ordering::Acquire);
        let pending_memory = crate::descriptor::SlotMemory::now();
        let pending_before = pending_publish.capacity();
        let mut pending_fast_stats = super::metal_pending_fast::BatchCounts::default();
        let mut view_same_stats = super::metal_view_same::BatchCounts::default();
        // VICTORY_METAL_PENDING_EXACT_SKIP (W12-27), off by default.
        let mut pending_exact_stats = pending_exact::enabled().then(pending_exact::BatchCounts::default);
        // L1c VICTORY_METAL_ORDINARY_VIEW_SAME: the slots written here, for its census (`_after_pending`).
        let ordinary_view_same = super::metal_view_same::ordinary_mode();
        let mut pending_written = (profiling && ordinary_view_same != super::metal_view_same::OrdinaryMode::Off)
            .then(crate::fx::Set::<(usize, u32)>::default);
        let pending_part = count_us(Hs::HsPendingUs);
        let (mut pending_slots, mut pending_held, mut pending_same) = (0u64, 0u64, 0u64);
        // W12-39 (`VICTORY_METAL_CBV_WRITE_THROUGH`): pool CBVs resolved when the title wrote them.
        let cbv_write_through = super::metal_cbv_wt::enabled()
            && super::metal_pure_slots::mode() == super::metal_pure_slots::Mode::Active;
        let (mut hsu_carried, mut hsu_skipped, mut hsu_compared, mut hsu_mismatch, mut hsu_entry_diff) = (0u64, 0u64, 0u64, 0u64, 0u64);
        // W12-188 (`VICTORY_METAL_HS_PENDING_V2`): pool slots written as the pure pass writes them.
        let mut pending_v2 = self.pending_v2_begin();
        let trace_on = super::metal_submit_trace::active();
        let mut trace_heaps: Vec<(usize, u64, u32, u32)> = Vec::new();
        let mut trace_inits: Vec<(usize, super::metal_submit_trace::TraceSlotInit)> = Vec::new();
        let mut trace_seen: HashSet<(usize, u32)> = HashSet::new();
        if trace_on {
            trace_heaps = state.heaps.iter()
                .map(|(&ptr, h)| (ptr, h.buffer.handle(), h.count, h.freshness.memory_base))
                .collect();
            for slot in &plan.writes {
                if let Some(heap) = state.heaps.get(&slot.heap)
                    && trace_seen.insert((slot.heap, slot.index))
                {
                    trace_inits.push((slot.heap, trace_slot_init(heap, slot.index)));
                }
            }
            let buf_to_ptr: crate::fx::Map<u64, usize> = state.heaps.iter()
                .map(|(&ptr, h)| (h.buffer.handle(), ptr))
                .collect();
            for &op in ops {
                let (buf_handle, slots) = match op {
                    MetalOp::Compute(cmd) => (
                        cmd.heap.as_deref().map(|b| b.handle()),
                        cmd.heap_slots.as_deref().or(cmd.binding_slots.as_deref()),
                    ),
                    MetalOp::Draw(cmd) => (
                        cmd.heap.as_deref().map(|b| b.handle()),
                        cmd.heap_slots.as_deref(),
                    ),
                    _ => (None, None),
                };
                if let (Some(handle), Some(slots)) = (buf_handle, slots)
                    && let Some(&ptr) = buf_to_ptr.get(&handle)
                    && let Some(heap) = state.heaps.get(&ptr)
                {
                    for &slot_index in slots {
                        if trace_seen.insert((ptr, slot_index)) {
                            trace_inits.push((ptr, trace_slot_init(heap, slot_index)));
                        }
                    }
                }
            }
        }
        let mut trace_pending: Vec<(usize, super::metal_submit_trace::TracePendingSlot, super::metal_submit_trace::SlotKind)> = Vec::new();
        {
            let MetalHeaps { heaps, encoded } = &mut *state;
            for (&ptr, heap) in heaps {
                let mut early = pre.remove(&ptr);
                let used_here = used.heap(heap.buffer.handle()).is_some();
                if !used_here && early.is_none() { continue; }
                let title = crate::descriptor::heap(ptr as crate::object::This);
                // Without the pre-pass, all of them; with it, those queued since.
                let mut late = Vec::new();
                if used_here && !title.metal_clean() {
                    drains.push(title.begin_metal_drain());
                    heaps_drained += 1;
                    late.extend(title.take_pending());
                }
                if early.is_none() && late.is_empty() { continue; }
                let requeued: HashSet<u32> = if early.is_some() { late.iter().copied().collect() } else { HashSet::new() };
                let early_indices: HashSet<u32> = early
                    .as_ref()
                    .map(|slots| slots.iter().map(|s| s.index).collect())
                    .unwrap_or_default();
                let mut late_only = late.into_iter().filter(|idx| !early_indices.contains(idx)).collect::<Vec<_>>();
                hsu_skipped += if early.is_some() { late_only.len() as u64 } else { 0 };
                // W12-310 (`VICTORY_METAL_PARALLEL_SYNC_HEAP`): parallel `hs_pending`
                // over combined `early` (`PENDING_OFFLOCK_V2=1`) + `late_only` slots,
                // supporting `HS_PENDING_V2=1` (`PoolTaken`) and `view_same` (`FastSafe`).
                let hs_gate = super::metal_parallel_sync_heap::HsPendingGate {
                    par_enabled: super::metal_parallel_sync_heap::enabled(),
                    pending_fast_on: pending_fast == super::metal_pending_fast::PendingFast::On,
                    pending_v2_on: pending_v2
                        .as_ref()
                        .is_some_and(|v2| v2.mode == super::metal_hs_pending_v2::Mode::On),
                    stamps_shadow: stamps == PendingStamps::Shadow,
                    po2_shadow: po2 == super::metal_pending_offlock_v2::Mode::Shadow,
                    hsu_active: hsu != super::metal_hs_unlocked::Mode::Off,
                    cbv_write_through,
                    pending_v2_shadow: pending_v2
                        .as_ref()
                        .is_some_and(|v2| v2.mode == super::metal_hs_pending_v2::Mode::Shadow),
                    pending_exact_on: pending_exact_stats.is_some(),
                    direct_pin_on: super::metal_direct_pin::setting() != super::metal_direct_pin::Pin::Off,
                    trace_on,
                    diag_shadow: super::metal_ordinary_flat_v5::shadow()
                        || super::metal_pure_write_fast::mode() == super::metal_pure_write_fast::Mode::Shadow,
                };
                let (par_serial_items, mut par_hs_shadow) = self.try_parallel_hs_pending(
                    hs_gate,
                    plan,
                    title,
                    ptr,
                    heap,
                    encoded,
                    &mut early,
                    &mut late_only,
                    &requeued,
                    &view_same_env,
                    stamps,
                    profiling,
                    pending_memory,
                    &mut pending_v2,
                    pending_publish,
                    &mut pending_fast_stats,
                    &mut view_same_stats,
                    &mut po2_stats,
                    &mut pending_slots,
                    &mut pending_held,
                    &mut pending_same,
                    &mut par_sync.verifier,
                );
                let early_iter = early.into_iter().flatten().map(|slot| {
                    let is_requeued = requeued.contains(&slot.index);
                    (slot.index, Some(slot), is_requeued)
                });
                for (slot_pos, (index, early, is_requeued)) in par_serial_items
                    .into_iter()
                    .flatten()
                    .chain(early_iter)
                    .chain(late_only.into_iter().map(|index| (index, None, false)))
                    .enumerate()
                {
                    let shadow_safe_before = par_hs_shadow.as_ref().map(|_| pending_fast_stats.safe);
                    if plan.contains(ptr, index) {
                        continue;
                    }
                    pending_slots += 1;
                    if let Some(handle) = title.handle(index) {
                        let key = crate::descriptor::record_key(handle);
                        if let Some(key) = key && self.slot_holds(&heap.freshness, index, key) {
                            pending_held += 1;
                            continue;
                        }
                        if trace_on && trace_seen.insert((ptr, index)) {
                            trace_inits.push((ptr, trace_slot_init(heap, index)));
                        }
                        if cbv_write_through && let Some(key) = key
                            && self.cbv_wt_pending(title, heap, encoded, index, key)
                        {
                            continue;
                        }
                        // The pre-pass's decoding while the slot names the same
                        // record and it is still live (a dead one decodes to none).
                        let (carried, unlocked) = match early {
                            Some(early) => {
                                let key_matches = early.key == key;
                                let record_live = key.is_none_or(crate::descriptor::record_is_live);
                                let po2_valid = match early.offlock_v2 {
                                    Some(pre) => {
                                        let remap_ok = self.texture_remap_seq.load(Ordering::Acquire) == pre.remap_seq;
                                        let gen_ok = super::metal_pending_offlock_v2::texture_gen_holds(pre.resource, pre.tex_gen);
                                        let verdict = super::metal_pending_offlock_v2::validate_offlock_pre(
                                            is_requeued,
                                            key_matches,
                                            record_live,
                                            remap_ok,
                                            gen_ok,
                                        );
                                        if verdict == super::metal_pending_offlock_v2::OfflockValidation::Valid {
                                            true
                                        } else {
                                            po2_stats.add(super::metal_pending_offlock_v2::Count::OfflockRaced, 1);
                                            false
                                        }
                                    }
                                    None => !is_requeued && key_matches && record_live,
                                };
                                if po2_valid {
                                    if hsu == super::metal_hs_unlocked::Mode::Shadow {
                                        let fresh = SlotRecord::new(key);
                                        hsu_compared += 1;
                                        if fresh.resolve() != early.record.resolve() {
                                            hsu_mismatch += 1;
                                            super::metal_hs_unlocked::mismatch(ptr, index, "record", &early.record.resolve(), &fresh.resolve());
                                        }
                                        (Some(fresh), early.unlocked)
                                    } else {
                                        hsu_carried += 1;
                                        (Some(early.record), None)
                                    }
                                } else {
                                    hsu_skipped += 1;
                                    (None, None)
                                }
                            }
                            None => (None, None),
                        };
                        let class = profiling.then(|| match (key, heap.freshness.stamp(index)) {
                            (Some(key), Some(stamp)) => stamp.miss_class(key),
                            _ => 0,
                        });
                        // Shadow: would the stamp a pending write published keep this slot?
                        let shadow_kind = (stamps == PendingStamps::Shadow).then(|| key.and_then(|key| {
                            heap.freshness.shadow_stamp(index).filter(|stamp| {
                                stamp.holds_scoped(key, || self.heap_epoch.load(Ordering::Acquire))
                            }).map(|stamp| (key, stamp.scope_kind()))
                        })).flatten();
                        let before = (profiling || shadow_kind.is_some() || trace_on).then(|| entry_now(heap, index)).flatten();
                        let mut record = carried.unwrap_or_else(|| SlotRecord::new(key));
                        let v2_compare = match pending_v2.as_mut().map(|v2| self.pending_v2_slot(v2, title, heap, encoded, ptr, index, &record)) {
                            Some(pure_slots::PendingV2Slot::Taken) => {
                                if let Some(shadow) = par_hs_shadow.as_mut()
                                    && let Some(flag) = shadow.taken_flags.get_mut(slot_pos)
                                {
                                    *flag = true;
                                }
                                continue;
                            }
                            Some(pure_slots::PendingV2Slot::Moved) => {
                                if let Some(shadow) = par_hs_shadow.as_mut()
                                    && let Some(flag) = shadow.moved_flags.get_mut(slot_pos)
                                {
                                    *flag = true;
                                }
                                None
                            }
                            Some(pure_slots::PendingV2Slot::Compare(answer)) => Some(answer),
                            _ => None,
                        };
                        if stamps != PendingStamps::Off {
                            record.scope = Some(resource_slot_scope(&record));
                        }
                        let SlotWrite { entry, missing, guest_miss, scope, .. } = self.write_slot_pending_fast(
                            ptr,
                            heap,
                            encoded,
                            index,
                            &record,
                            uploads.get_or_insert_with(|| self.texture_upload_batch()),
                            pending_fast,
                            &view_same_env,
                            stamps != PendingStamps::Off,
                            &mut pending_fast_stats,
                            &mut view_same_stats,
                            pending_exact_stats.as_mut(),
                            &mut po2_stats,
                        );
                        if let Some(written) = pending_written.as_mut() {
                            written.insert((ptr, index));
                        }
                        let same = before.is_some() && before == entry_now(heap, index);
                        if let (Some(v2), Some(answer)) = (pending_v2.as_mut(), v2_compare) {
                            Self::pending_v2_compare(v2, heap, index, key, answer);
                        }
                        // shadow: both made in full, neither showing fewer levels
                        // (information: `=1` does not use the entry made unlocked).
                        if let Some((made, provisional)) = unlocked
                            && missing.is_none() && !provisional && !heap.provisional.contains(index)
                            && made != entry
                        {
                            hsu_entry_diff += 1;
                        }
                        if let Some((key, kind)) = shadow_kind {
                            frame_profile::count(super::metal_frame_profile::Counter::PendStampShadowHolds, 1);
                            if !same { pending_stamp_mismatch(index, key, kind, StampSite::Pending, before, entry_now(heap, index)); }
                        }
                        // Slots the pure pass owns (pool alias buffers, or a pool stamp) are
                        // its alone: no stamp of the general path's kind goes there.
                        let mut owned = None;
                        let mut pure_owned = || *owned.get_or_insert_with(|| self.pure_owns_record(title, index, &record));
                        if stamps != PendingStamps::Off && let Some(key) = key && heap.freshness.stampable(index) {
                            use super::metal_frame_profile::Counter as C;
                            // As refresh judges a write cacheable (`refresh_slots_locked`).
                            let cacheable = missing.is_none() && entry != DescriptorEntry::NULL
                                && (entry.gpu_va == 0 || !guest_miss.contended);
                            match decide_pending_stamp(
                                stamps,
                                cacheable,
                                heap.provisional.contains(index),
                                heap.evicted_slots.contains(index),
                                scope,
                                &mut pure_owned,
                            ) {
                                PendingStampDecision::RefusedUnfit => frame_profile::count(C::PendStampRefusedUnfit, 1),
                                PendingStampDecision::RefusedRange => frame_profile::count(C::PendStampRefusedRange, 1),
                                PendingStampDecision::RefusedGlobal => frame_profile::count(C::PendStampRefusedGlobal, 1),
                                PendingStampDecision::RefusedPure => frame_profile::count(C::PendStampRefusedPure, 1),
                                PendingStampDecision::Publish => {
                                    let memory = (entry.gpu_va != 0).then_some(pending_memory);
                                    pending_publish.push((ptr, index, (key, memory, scope)));
                                }
                            }
                        }
                        pending_same += u64::from(same);
                        if trace_on {
                            let is_pool = heap.pool_marked.contains(index);
                            let (title_va, bytes) = super::metal_submit_trace::slot_range_len(
                                &heap.guest_slots,
                                &heap.pool_ranges,
                                is_pool,
                                index,
                            );
                            let cur = entry_now(heap, index).unwrap_or(entry);
                            let after_kind = trace_slot_init(heap, index).kind;
                            trace_pending.push((ptr, super::metal_submit_trace::TracePendingSlot {
                                heap_idx: 0,
                                slot_index: index,
                                record_kind: if is_pool { 1 } else { 0 },
                                record_key: key.unwrap_or([0, 0]),
                                title_va,
                                bytes,
                                gpu_va: cur.gpu_va,
                                metadata: cur.metadata,
                                is_pool,
                                is_pinned: !is_pool && cur.gpu_va != 0,
                                is_same: same,
                            }, after_kind));
                        }
                        if let Some(class) = class {
                            use super::metal_frame_profile::Counter as C;
                            const CLASSES: [(C, C); 4] = [(C::HsPendInvalidated, C::HsPendInvalidatedSame), (C::HsPendOtherKey, C::HsPendOtherKeySame),
                                (C::HsPendGlobal, C::HsPendGlobalSame), (C::HsPendScoped, C::HsPendScopedSame)];
                            let (all, unchanged) = CLASSES[class];
                            frame_profile::count(all, 1);
                            frame_profile::count(unchanged, u64::from(same));
                            // Of class 0, the slots the pure pass owns: the part a pending
                            // stamp may not take (`pend_stamp_refused_pure`).
                            if class == 0 {
                                let is_pure = key.is_some() && pure_owned();
                                if is_pure {
                                    frame_profile::count(C::HsPendPure, 1);
                                    frame_profile::count(C::HsPendPureSame, u64::from(same));
                                }
                                let inv_scope = if stamps != PendingStamps::Off {
                                    scope
                                } else {
                                    diagnostic_slot_scope(&record)
                                };
                                let has_guest_range = entry.gpu_va != 0 && heap.guest_slots.bounds(index).is_some();
                                count_pending_inv_scope(inv_scope, is_pure, has_guest_range, same);
                            }
                        }
                    }
                    if let (Some(before_safe), Some(shadow)) = (shadow_safe_before, par_hs_shadow.as_mut())
                        && let Some(flag) = shadow.safe_flags.get_mut(slot_pos)
                    {
                        *flag = pending_fast_stats.safe > before_safe;
                    }
                }
                if let Some(shadow) = par_hs_shadow {
                    Self::verify_parallel_pending_shadow(
                        ptr,
                        heap,
                        &shadow.indices,
                        &shadow.outcomes,
                        &shadow.safe_flags,
                        &shadow.taken_flags,
                        &shadow.moved_flags,
                    );
                    let par_cnt = shadow.outcomes.iter().filter(|o| !matches!(o, parallel_sync_heap::ParPendingOutcome::Fallback)).count() as u64;
                    let fb_cnt = shadow.outcomes.len() as u64 - par_cnt;
                    super::metal_parallel_sync_heap::note_hs_batch(shadow.forked, par_cnt, fb_cnt);
                }
            }
        }
        if let Some(v2) = pending_v2 { self.pending_v2_finish(v2, &state, pending_epoch); }
        drop(pending_part);
        super::metal_pending_fast::add_counts(pending_fast_stats);
        super::metal_view_same::add_counts(view_same_stats);
        po2_stats.flush();
        if let Some(counts) = pending_exact_stats { pending_exact::add_counts(counts); }
        frame_profile::count(Hs::HsPendingSlots, pending_slots);
        frame_profile::count(Hs::HsPendingHeld, pending_held);
        frame_profile::count(Hs::HsPendingSame, pending_same);
        frame_profile::count(Hs::HsHeaps, heaps_drained);
        if hsu != super::metal_hs_unlocked::Mode::Off {
            frame_profile::count(Hs::HsuCarried, hsu_carried);
            frame_profile::count(Hs::HsuSkipped, hsu_skipped);
            frame_profile::count(Hs::HsuCompared, hsu_compared);
            frame_profile::count(Hs::HsuMismatch, hsu_mismatch);
            frame_profile::count(Hs::HsuEntryDiff, hsu_entry_diff);
        }
        if trace_on {
            let frame_3d = super::metal_render::three_d_frame_count() + 1;
            super::metal_submit_trace::on_boundary_heaps(frame_3d, &trace_heaps);
            super::metal_submit_trace::on_boundary_slot_inits(frame_3d, trace_inits);
        }
        if remap {
            let _stage = frame_profile::nested(FrameStage::SubmitGuestRemap);
            self.process_guest_remaps_locked(&mut state, &mut uploads);
        }
        let kept_regrows;
        let remapped_none;
        {
            let _part = count_us(Hs::HsAliasesUs);
            kept_regrows = self.release_held_regrows(&mut uploads, false);
            remapped_none = remapped.ids.is_empty() && remapped.addresses.is_empty();
            self.refresh_texture_aliases_locked(remapped, &mut state, &mut uploads);
        }
        {
            let _part = count_us(Hs::HsEvictedUs);
            self.refresh_evicted_slots_locked(used, &mut state, &mut uploads, plan);
        }
        let deferred_stage = frame_profile::nested(FrameStage::SubmitDeferredRefresh);
        let mut profile = frame_profile::enabled()
            .then(|| DeferredRefreshBatch::new(plan.writes.len(), Instant::now()));
        // The plan has already deduplicated ordinary and twin destinations.
        let publish_before = publish.capacity();
        // W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4=1`): revalidate and commit
        // off-lock pre-resolved Direct plain/typed ordinary slots under
        // `HeapsGuard` before `pure_pass` + `refresh_slots_locked`.
        let v4_commit_on = v4_mode == super::metal_ordinary_fast_v4::Mode::On && !offlock_pre.is_empty();
        // #5918 (`VICTORY_METAL_STALE_SLOTS`): the named slots that are clean.
        let mut stale_run = self.stale_slots_begin(plan, &state);
        // L1c VICTORY_METAL_ORDINARY_VIEW_SAME: the deferred ordinary refresh's
        // setup, taken after the remap and alias phases (the pending phase's
        // environment predates them); each slot reads `aliases_clean` just
        // before its prediction (`MetalBackend::ordinary_guard_env`).
        let ordinary_view_same = super::metal_view_same::DeferredSetup::at_boundary(ordinary_view_same, remapped_none)
            .map(|setup| OrdinaryViewSame { setup, pending_offlock_v2: po2, after_pending: pending_written.as_ref() });
        if v4_commit_on {
            let ordinary_len = plan.ordinary().count();
            offlock_handled.resize(ordinary_len, false);
            self.commit_pre_resolved_ordinary(offlock_pre, offlock_handled, &mut state, profile.as_mut(), publish);
        }
        // W12-310 (`VICTORY_METAL_PARALLEL_SYNC_HEAP`): parallel `deferred_ordinary`
        // across persistent Fork-Join workers when `>= 128` slots, with deterministic
        // post-join commit and sequential fallback for slow/mutable slots.
        let par_ord = self.try_parallel_deferred_ordinary(
            plan,
            &mut state,
            &mut profile,
            par_sync,
            v4_commit_on,
        );
        let mut par_ord_shadow: Option<(u64, super::metal_parallel_sync_heap::ShadowMovedSlots, Vec<parallel_sync_heap::OrdinaryShadowEntry>)> = None;
        let mut fixed_pure_called = false;
        let mut fixed_pre_ns = 0u64;
        let mut fixed_pure_ret_at: Option<Instant> = None;
        let epoch = if let Some((true, pre_epoch, _)) = par_ord {
            StaleRun::note_bypass(stale_run.as_mut());
            let epoch = if par_sync.fallback_requests.is_empty() {
                self.heap_epoch.load(Ordering::Acquire)
            } else {
                let pure_mode = super::metal_pure_slots::mode();
                let fb_iter = par_sync.fallback_requests.iter().map(|&(heap_ptr, index, handle)| {
                    (crate::descriptor::heap(heap_ptr as crate::object::This), index, handle)
                });
                let (fb_reqs, mut pure) = if pure_mode != super::metal_pure_slots::Mode::Off {
                    if fixed_on {
                        fixed_pre_ns = super::super::metal_pure_fixed_laps::elapsed_ns(fixed_boundary_entry);
                        fixed_pure_called = true;
                    }
                    let pass = self.pure_pass(fb_iter, &mut state, pure_mode, profile.as_mut(), true, false, pure_pages, None);
                    fixed_pure_ret_at = super::super::metal_pure_fixed_laps::start(fixed_on);
                    (None, Some(pass))
                } else {
                    (Some(fb_iter.map(|r| (r, None))), None)
                };
                let rest = pure.as_mut().map(|pass| std::mem::take(&mut pass.rest));
                let skip_recheck_holds = v4_mode == super::metal_ordinary_fast_v4::Mode::On
                    && pure_mode == super::metal_pure_slots::Mode::Active;
                let fb_reqs = fb_reqs.into_iter().flatten().chain(rest.into_iter().flatten());
                let prepared = super::metal_prepare_ordinary::ready(prepared);
                let ep = self.refresh_slots_locked(fb_reqs, None, &mut state, &mut uploads, profile.as_mut(),
                    super::metal_refresh_ahead::Role::Submit, prepared, skip_recheck_holds, ordinary_view_same.as_ref(), |heap, index, publication| {
                        if let Some(publication) = publication { publish.push((heap, index, publication)); }
                    });
                if prepared.is_some() { super::metal_prepare_ordinary::note_boundary(); }
                if let Some(pass) = pure {
                    self.finish_pure(pass, &mut state, ep, publish);
                }
                ep
            };
            if pre_epoch == epoch {
                publish.append(&mut par_sync.deferred_publish);
            } else {
                par_sync.deferred_publish.clear();
                for &(ptr, index) in &par_sync.inline_published {
                    if let Some(heap) = state.heaps.get(&ptr) {
                        heap.freshness.invalidate(index);
                    }
                }
            }
            epoch
        } else {
            if v4_commit_on { StaleRun::note_bypass(stale_run.as_mut()); }
            let requests = crate::backend::metal_stale_slots::SkipClean {
                inner: requests,
                skip: StaleRun::skips(stale_run.as_ref(), !v4_commit_on),
                at: 0,
            };
            let requests = if v4_commit_on {
                super::metal_ordinary_fast_v4::SkipHandled::Filtered {
                    inner: requests,
                    handled: offlock_handled.as_slice(),
                    idx: 0,
                }
            } else {
                super::metal_ordinary_fast_v4::SkipHandled::All(requests)
            };
            // U3 (`VICTORY_METAL_PURE_SLOTS`): pool alias buffer slots first;
            // the general path gets the rest, in order (off: all of them).
            let pure_mode = super::metal_pure_slots::mode();
            let (requests, mut pure) = if pure_mode != super::metal_pure_slots::Mode::Off {
                if fixed_on {
                    fixed_pre_ns = super::super::metal_pure_fixed_laps::elapsed_ns(fixed_boundary_entry);
                    fixed_pure_called = true;
                }
                let pass = self.pure_pass(requests, &mut state, pure_mode, profile.as_mut(), true, false, pure_pages, None);
                fixed_pure_ret_at = super::super::metal_pure_fixed_laps::start(fixed_on);
                (None, Some(pass))
            } else {
                (Some(requests.map(|r| (r, None))), None)
            };
            let rest = pure.as_mut().map(|pass| std::mem::take(&mut pass.rest));
            let skip_recheck_holds = v4_mode == super::metal_ordinary_fast_v4::Mode::On
                && pure_mode == super::metal_pure_slots::Mode::Active;
            let requests = requests.into_iter().flatten().chain(rest.into_iter().flatten());
            // VICTORY_METAL_PREPARE_ORDINARY: this segment's list's descriptions, if published by now.
            let prepared = super::metal_prepare_ordinary::ready(prepared);
            let epoch = self.refresh_slots_locked(requests, None, &mut state, &mut uploads, profile.as_mut(),
                super::metal_refresh_ahead::Role::Submit, prepared, skip_recheck_holds, ordinary_view_same.as_ref(), |heap, index, publication| {
                    if let Some(publication) = publication { publish.push((heap, index, publication)); }
                });
            if prepared.is_some() { super::metal_prepare_ordinary::note_boundary(); }
            let moved_slots = pure.as_mut().map(|pass| std::mem::take(&mut pass.moved_slots));
            if let Some(pass) = pure {
                self.finish_pure(pass, &mut state, epoch, publish);
            }
            if let Some((false, pre_epoch, shadow_preds)) = par_ord {
                par_ord_shadow = Some((pre_epoch, moved_slots.unwrap_or_default(), shadow_preds));
            }
            epoch
        };
        if v4_mode == super::metal_ordinary_fast_v4::Mode::Shadow && !offlock_pre.is_empty() {
            self.shadow_check_pre_resolved_ordinary(offlock_pre, &state);
        }
        if let Some(profile) = &mut profile { profile.lap(DeferredPhase::Ordinary, Instant::now()); }
        let MetalHeaps { heaps, encoded } = &mut *state;
        for slot in plan.writes.iter().filter(|slot| slot.twin.is_some()) {
            let Some(heap) = heaps.get_mut(&slot.heap) else {
                if let Some(profile) = &mut profile {
                    profile.miss(DeferredKind::Twin, DeferredMiss::InvalidDestination, false, false);
                }
                continue;
            };
            let key = crate::descriptor::record_key(slot.handle);
            let at = slot.twin.unwrap();
            if let Some(key) = key && heap.freshness.stamp(at)
                .is_some_and(|stamp| stamp.holds_scoped(key, || self.heap_epoch.load(Ordering::Acquire)))
            {
                if let Some(profile) = &mut profile { profile.hit(DeferredKind::Twin); }
                continue;
            }
            let memory = crate::descriptor::SlotMemory::now();
            let view = key.and_then(|key| crate::descriptor::view_at(key[0], key[1]))
                .map(|view| super::metal_views::half_view(&view).unwrap_or(view));
            let TwinWrite { entry, kept, missing, guest_miss, entry_written } =
                self.write_twin(heap, encoded, at, key, view, uploads.get_or_insert_with(|| self.texture_upload_batch()), true);
            // Only successful typed-buffer twins have no texture upload or
            // provisional mip state of their own. Remaps and wrapper evictions
            // invalidate the memory generation they were resolved against.
            let publishable = key.filter(|_| !kept && entry.gpu_va != 0 && entry.texture_view_id != 0);
            if let Some(key) = publishable {
                publish.push((slot.heap, at, (key, Some(memory), SlotScope::Global)));
            }
            if let Some(profile) = &mut profile {
                let reason = DeferredMiss::from_write(key.is_some(), entry, missing, guest_miss);
                profile.miss(DeferredKind::Twin, reason, entry_written, publishable.is_some());
            }
        }
        self.stale_slots_catch_up(stale_run.as_mut(), plan, &mut state, &mut uploads, publish);
        drop(fast_windows);
        drop(_persistent_fast);
        super::metal_ordinary_fast_v4::note_boundary();
        super::metal_ordinary_flat_v5::note_boundary();
        if let Some(profile) = &mut profile { profile.lap(DeferredPhase::Twin, Instant::now()); }
        if let Some(uploads) = uploads { uploads.finish(); }
        if let Some(profile) = &mut profile { profile.lap(DeferredPhase::UploadFinish, Instant::now()); }
        {
            let _publish = frame_profile::sub(DeferredSub::Publish);
            frame_profile::note_submit_scratch(publish_before, publish.len(), publish.capacity());
            if self.publish_slots_parallel(&state, epoch, publish.as_slice(), &mut par_sync.verifier) {
                publish.clear();
            } else {
                self.publish_slots(&state, epoch, publish.drain(..));
            }
        }
        if let Some((shadow_pre_epoch, shadow_moved_slots, shadow_preds)) = par_ord_shadow {
            self.verify_parallel_ordinary_shadow(
                &shadow_preds,
                &state,
                shadow_pre_epoch == epoch,
                &shadow_moved_slots,
            );
        }
        // VICTORY_METAL_PENDING_STAMPS: after this boundary's uploads are
        // queued (`uploads.finish` above), with the epoch read before the
        // pending writes.
        if !pending_publish.is_empty() {
            frame_profile::count(super::metal_frame_profile::Counter::PendStampPublished, pending_publish.len() as u64);
            frame_profile::note_submit_scratch(pending_before, pending_publish.len(), pending_publish.capacity());
            for (heap_ptr, index, (key, memory, scope)) in pending_publish.drain(..) {
                let cache = &state.heaps[&heap_ptr].freshness;
                match stamps {
                    PendingStamps::On => cache.publish(index, key, pending_epoch, memory, scope),
                    PendingStamps::Narrow => {
                        if pending_stamp_publish_allowed(stamps, scope) {
                            cache.publish(index, key, pending_epoch, memory, scope);
                        }
                    }
                    PendingStamps::Shadow => cache.publish_shadow(index, key, pending_epoch, memory, scope),
                    PendingStamps::Off => {}
                }
            }
        }
        self.stale_slots_finish(stale_run, plan, &state);
        if let Some(profile) = &mut profile { profile.lap(DeferredPhase::Publish, Instant::now()); }
        drop(deferred_stage);
        if let Some(profile) = profile { frame_profile::record_deferred(profile); }
        super::metal_same_entry::flush();
        // A deferred write can create a target alias. Update earlier
        // bindless samples before this submission sees their entries.
        let aliases_part = count_us(Hs::HsAliasesUs);
        let mut aliases = None;
        // Regrows made while this boundary encoded its slots; a non-view one
        // they made is the one wait under the heaps lock
        // (`release_held_regrows`). A record thread's stays held.
        drop(slot_writes);
        let kept = self.release_held_regrows(&mut aliases, true);
        self.refresh_texture_aliases_locked(Default::default(), &mut state, &mut aliases);
        if let Some(uploads) = aliases { uploads.finish(); }
        drop(aliases_part);
        self.requeue_held_regrows(kept_regrows);
        self.requeue_held_regrows(kept);
        // Constant windows bind what their slots hold after every write
        // above (`metal_const_window::patch`, at staging).
        if let Some(zero) = window_zero {
            windows.fill(
                ops.iter().flat_map(|op| match op {
                    MetalOp::Compute(cmd) => [Some(&cmd.const_windows), None],
                    MetalOp::Draw(draw) => [Some(&draw.primary_windows), Some(&draw.pixel_windows)],
                    _ => [None, None],
                }).flatten(),
                zero,
                |heap, slot| state.heaps.get(&heap).and_then(|heap| entry_now(heap, slot)),
            );
        }
        if super::metal_plan_scratch::enabled() {
            self.prebuild_view_snapshot(&state);
        }
        let _drains_part = count_us(Hs::HsDrainsUs);
        if trace_on {
            let mut trace_ordinary: Vec<(usize, super::metal_submit_trace::TraceOrdinarySlot, super::metal_submit_trace::SlotKind)> = Vec::new();
            let was_prepared = prepared.is_some();
            for slot in &plan.writes {
                let Some(heap) = state.heaps.get(&slot.heap) else { continue };
                let after = trace_slot_init(heap, slot.index);
                let kind = if slot.twin.is_some() {
                    super::metal_submit_trace::OrdinaryKind::Twin
                } else if heap.pool_marked.contains(slot.index) {
                    super::metal_submit_trace::OrdinaryKind::PoolHit
                } else {
                    match after.kind {
                        super::metal_submit_trace::SlotKind::Texture => super::metal_submit_trace::OrdinaryKind::Texture,
                        super::metal_submit_trace::SlotKind::TypedBuffer => super::metal_submit_trace::OrdinaryKind::TypedBuffer,
                        _ => super::metal_submit_trace::OrdinaryKind::PoolMiss,
                    }
                };
                trace_ordinary.push((slot.heap, super::metal_submit_trace::TraceOrdinarySlot {
                    heap_idx: 0,
                    slot_index: slot.index,
                    record_key: crate::descriptor::record_key(slot.handle).or(after.key).unwrap_or([0, 0]),
                    title_va: after.title_va,
                    bytes: after.bytes,
                    gpu_va: after.gpu_va,
                    metadata: after.metadata,
                    table_va: after.table_va,
                    table_meta: after.table_meta,
                    kind,
                    uav: after.uav,
                    format: after.format,
                    prepared_hit: was_prepared,
                }, after.kind));
            }
            drop(state);
            let frame_3d = super::metal_render::three_d_frame_count() + 1;
            super::metal_submit_trace::on_boundary_pending(frame_3d, trace_pending);
            super::metal_submit_trace::on_boundary_ordinary(frame_3d, trace_ordinary);
        } else {
            drop(state);
        }
        drop(drains);
        if fixed_pure_called {
            let post_ns = super::super::metal_pure_fixed_laps::elapsed_ns(fixed_pure_ret_at);
            super::super::metal_pure_fixed_laps::record_boundary_caller(fixed_pre_ns, post_ns, fixed_heaps_lock_wait_ns);
        }
    }
}
