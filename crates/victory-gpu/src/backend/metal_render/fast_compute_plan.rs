//! The compute planner's side of `VICTORY_METAL_FAST_COMPUTE_PLAN`
//! ([`super::super::metal_fast_plan`]): F2, one access list per title
//! dispatch per encoder, and F3, one heaps lock per dispatch for the
//! interval UAV guard and the indirect write list.

use smallvec::SmallVec;
use victory_metal::Buffer;
use victory_metal::ir::DescriptorEntry;

use super::super::metal::{MetalBackend, MetalCmd};
use super::MetalOp;
use super::super::metal_ccs_hazards::{self, DispatchAccess};
use super::super::metal_const_window::Entries;
use super::super::metal_fast_plan::PtrMemo;
use super::super::metal_submit_plan::{
    ComputeWriteBinding, DeferredSlot, DispatchGrid, IndirectMemoryRange, IndirectOverlapGuard,
};
use super::record_uav_entry;
use crate::descriptor::View;

/// The access lists of one compute encoder's title dispatches (F2).
pub(super) type AccessMemo = PtrMemo<DispatchAccess>;

pub(super) fn is_uav_view(view: &View) -> bool {
    matches!(view, View::Unordered(..) | View::Placed(true, ..))
}

impl MetalBackend {
    /// `metal_ccs_hazards::collect` of `cmd`, a dispatch of the encoder
    /// of an encoder: through `memo` when there is one (F2: computed once
    /// per encoder), else into `fresh`. A memo holds accesses of one
    /// `backed`, one `rt` and one `sole` alone
    /// (`metal_ccs_hazards::collect_planned`,
    /// [`DispatchAccess::require_sole_backing`]): the caller keeps it to one
    /// encoder, one backing proof, one ray-resolve listing and one
    /// sole-backing requirement.
    ///
    /// `VICTORY_METAL_COMPUTE_ENCODE_V2=shadow` (with or without F2): a
    /// memo hit collects again into `fresh`, which plans; a difference
    /// counts as a mismatch. Every user (the hoist guard, a dry plan, the
    /// live order) goes through here.
    pub(super) fn collect_planned<'m>(
        &self, memo: Option<&'m mut AccessMemo>, fresh: &'m mut Option<DispatchAccess>, cmd: &MetalCmd, windows: &Entries,
        backed: bool, rt: bool, sole: bool,
    ) -> &'m DispatchAccess {
        use super::super::metal_compute_encode_v2::{self as v2, Mode};
        use super::super::metal_compute_encode_v3 as v3;
        match memo {
            Some(memo) => {
                if (v2::mode() == Mode::Shadow || v3::is_shadow())
                    && let Some(memoized) = memo.get(cmd)
                {
                    let list = fresh.insert(self.hazard_access(cmd, windows, backed, rt, sole));
                    let same = v2::same_list(memoized, list);
                    if v2::mode() == Mode::Shadow {
                        v2::mismatch(same, "access list");
                    }
                    if v3::is_shadow() {
                        v3::mismatch(same, "access list");
                    }
                    return list;
                }
                memo.get_or_insert_with(cmd, || self.hazard_access(cmd, windows, backed, rt, sole))
            }
            None => fresh.insert(self.hazard_access(cmd, windows, backed, rt, sole)),
        }
    }

    /// `metal_ccs_hazards::collect_planned` for a dispatch of an encoder
    /// whose plan requires sole backing where `sole`
    /// (`metal_submit_plan::sole_backing_head` of its head, live or dry): an
    /// unproven buffer write makes it unknown
    /// ([`DispatchAccess::require_sole_backing`], W12-125 Astra P1, W12-144).
    pub(super) fn hazard_access(&self, cmd: &MetalCmd, windows: &Entries, backed: bool, rt: bool, sole: bool) -> DispatchAccess {
        let mut access = metal_ccs_hazards::collect_planned(self, cmd, windows, backed, rt);
        access.require_sole_backing(sole, |gpu, title| self.sole_gpu_name(gpu, title));
        access
    }

    /// [`Self::hazard_access`] as `VICTORY_METAL_CCS_HEAP_RESOLVE=1` takes
    /// it, for the `shadow` dry plan (`metal_ccs_hazards::HeapResolveDry`).
    pub(super) fn hazard_access_heap_resolve(&self, cmd: &MetalCmd, windows: &Entries, rt: bool, sole: bool) -> DispatchAccess {
        let mut access = metal_ccs_hazards::collect_planned_heap_resolve(self, cmd, windows, rt);
        access.require_sole_backing(sole, |gpu, title| self.sole_gpu_name(gpu, title));
        access
    }

    /// [`Self::hazard_access`] as `VICTORY_METAL_CCS_HEAP_RESOLVE_V2=1`
    /// takes it, for the `shadow` dry plan
    /// (`metal_ccs_hazards::HeapResolveV2Plan`): the live plan's backing.
    pub(super) fn hazard_access_heap_resolve_v2(&self, cmd: &MetalCmd, windows: &Entries, backed: bool, rt: bool, sole: bool) -> DispatchAccess {
        let mut access = metal_ccs_hazards::collect_planned_heap_resolve_v2(self, cmd, windows, backed, rt);
        access.require_sole_backing(sole, |gpu, title| self.sole_gpu_name(gpu, title));
        access
    }

    /// `record_slot_uavs` with every heap read of the dispatch under one
    /// heaps lock (F3): the views of its deferred slots first, read as the
    /// default reads them (no heaps lock), then the entries. The entries are
    /// recorded in the default's order.
    pub(super) fn record_slot_uavs_fast(
        &self, deferred_slots: &[DeferredSlot], heap: Option<&Buffer>, heap_slots: Option<&[u32]>, guard: &mut IndirectOverlapGuard,
    ) {
        let mut seen_slots = SmallVec::<[u32; 16]>::new();
        let mut deferred = SmallVec::<[DeferredSlot; 16]>::new();
        for &slot in deferred_slots {
            let physical = slot.twin.unwrap_or(slot.index);
            if seen_slots.contains(&physical) {
                continue;
            }
            seen_slots.push(physical);
            if crate::descriptor::view(slot.handle).is_some_and(|view| is_uav_view(&view)) {
                deferred.push(slot);
            }
        }
        let mut indexed = SmallVec::<[u32; 16]>::new();
        if let (Some(_), Some(slots)) = (heap, heap_slots) {
            for &slot in slots {
                if seen_slots.contains(&slot) {
                    continue;
                }
                seen_slots.push(slot);
                indexed.push(slot);
            }
        }
        if deferred.is_empty() && indexed.is_empty() {
            return;
        }
        let v3_on = super::super::metal_compute_encode_v3::is_on();
        let mut entries = SmallVec::<[DescriptorEntry; 16]>::new();
        {
            let probe = self.slot_probe();
            for &slot in &deferred {
                if let Some(entry) = probe.trace(slot) {
                    entries.push(entry);
                }
                if v3_on {
                    let physical = slot.twin.unwrap_or(slot.index);
                    if let Some(h) = probe.title_heap(slot.heap)
                        && let Some(table) = h.facts_table()
                        && let Some(fact) = h.slot_fact(physical)
                    {
                        table.fill(physical, fact);
                    }
                }
            }
            if let Some(found) = probe.view_heap(heap).filter(|_| !indexed.is_empty()) {
                let table = v3_on.then(|| found.facts_table()).flatten();
                for &slot in &indexed {
                    if let Some((entry, Some(view))) = probe.heap_descriptor(found, slot)
                        && is_uav_view(&view)
                    {
                        entries.push(entry);
                    }
                    if let Some(table) = table
                        && let Some(fact) = found.slot_fact(slot)
                    {
                        table.fill(slot, fact);
                    }
                }
            }
        }
        for entry in entries {
            record_uav_entry(entry, guard);
        }
    }

    /// `compute_indirect_writes` with the heap entries of all its heap
    /// bindings probed under one heaps lock (F3), in binding order.
    pub(super) fn compute_indirect_writes_fast(&self, cmd: &MetalCmd) -> Option<Vec<IndirectMemoryRange>> {
        let bindings = cmd.indirect_writes.as_ref()?;
        let heap_indices = || bindings.iter().filter_map(|binding| match *binding {
            ComputeWriteBinding::Heap(index) => Some(index),
            ComputeWriteBinding::RootTable(_) => None,
        });
        let mut probed = SmallVec::<[Option<(DescriptorEntry, Option<View>)>; 8]>::new();
        if heap_indices().next().is_some() {
            let v3_on = super::super::metal_compute_encode_v3::is_on();
            let probe = self.slot_probe();
            let heap = probe.view_heap(cmd.heap.as_deref());
            let table = v3_on.then(|| heap.and_then(|h| h.facts_table())).flatten();
            probed.extend(heap_indices().map(|index| {
                let res = heap.and_then(|heap| probe.heap_descriptor(heap, index));
                if let Some(table) = table
                    && let Some(fact) = heap.and_then(|h| h.slot_fact(index))
                {
                    table.fill(index, fact);
                }
                res
            }));
        }
        let mut probed = probed.into_iter();
        self.compute_indirect_writes_with(cmd, |_| probed.next().flatten())
    }

    /// `VICTORY_METAL_COMPUTE_ENCODE_V3`: lock-free `record_slot_uavs` through
    /// `SlotFactsTable` + `RecordFacts`, falling back to single-lock
    /// [`Self::record_slot_uavs_fast`] only on cold miss / torn read / no table.
    pub(super) fn record_slot_uavs_v3(
        &self, deferred_slots: &[DeferredSlot], heap: Option<&Buffer>, heap_slots: Option<&[u32]>, guard: &mut IndirectOverlapGuard,
    ) {
        use super::super::metal_compute_encode_v3 as v3;
        use super::super::metal_lockfree_facts as lf;
        let view_table = heap.and_then(|b| v3::cached_by_buffer(b.handle()));
        if heap.is_some() && heap_slots.is_some_and(|s| !s.is_empty()) && view_table.is_none() {
            v3::note_interval_fallback();
            return self.record_slot_uavs_fast(deferred_slots, heap, heap_slots, guard);
        }
        let gpu_pool = super::super::metal_pure_slots::index().gpu_pool();
        let read_record = |key: [u32; 2]| {
            let [i, generation] = key;
            lf::record_facts(
                lf::records(),
                key,
                crate::descriptor::record_is_table(key),
                || crate::descriptor::record_is_live(key),
                || crate::descriptor::read_view_at(i, generation, metal_ccs_hazards::view_facts),
            )
            .0
        };
        let entries = v3::resolve_uav_entries_lockfree(
            deferred_slots,
            heap.and(heap_slots),
            gpu_pool,
            |slot| {
                if let Some(key) = crate::descriptor::record_key(slot.handle) {
                    Some(read_record(key).is_some_and(|vf| vf.is_uav))
                } else {
                    Some(crate::descriptor::view(slot.handle).is_some_and(|view| is_uav_view(&view)))
                }
            },
            |heap_title, physical| {
                let table = lf::by_title(heap_title).ok_or(())?;
                v3::read_deferred_slot_lockfree(table, physical)
            },
            |slot| match view_table {
                Some(table) => v3::read_table_slot_lockfree(table, slot),
                None => Ok(None),
            },
            read_record,
        );
        match entries {
            Ok(entries) => {
                v3::note_interval_lockfree_hit();
                for &(gpu_va, metadata) in entries.as_slice() {
                    record_uav_entry(DescriptorEntry { gpu_va, metadata, ..DescriptorEntry::NULL }, guard);
                }
            }
            Err(()) => {
                v3::note_interval_fallback();
                self.record_slot_uavs_fast(deferred_slots, heap, heap_slots, guard);
            }
        }
    }

    /// `VICTORY_METAL_COMPUTE_ENCODE_V3`: lock-free `compute_indirect_writes`
    /// through `SlotFactsTable` + `RecordFacts`, falling back to single-lock
    /// [`Self::compute_indirect_writes_fast`] only on cold miss / torn read /
    /// `u32::MAX`-capped range / no table.
    pub(super) fn compute_indirect_writes_v3(&self, cmd: &MetalCmd) -> Option<Vec<IndirectMemoryRange>> {
        use super::super::metal_compute_encode_v3 as v3;
        use super::super::metal_lockfree_facts as lf;
        use super::super::metal_submit_plan::GpuRange;
        let bindings = cmd.indirect_writes.as_ref()?;
        let has_heap = bindings.iter().any(|b| matches!(b, ComputeWriteBinding::Heap(_)));
        if !has_heap {
            v3::note_indirect_lockfree_hit();
            return self.compute_indirect_writes_with(cmd, |_| None);
        }
        let Some(heap_buf) = cmd.heap.as_deref() else {
            v3::note_indirect_lockfree_hit();
            return None;
        };
        let Some(table) = v3::cached_by_buffer(heap_buf.handle()) else {
            v3::note_interval_fallback();
            return self.compute_indirect_writes_fast(cmd);
        };
        let gpu_pool = super::super::metal_pure_slots::index().gpu_pool();
        let read_record = |key: [u32; 2]| {
            let [i, generation] = key;
            lf::record_facts(
                lf::records(),
                key,
                crate::descriptor::record_is_table(key),
                || crate::descriptor::record_is_live(key),
                || crate::descriptor::read_view_at(i, generation, metal_ccs_hazards::view_facts),
            )
            .0
        };
        let mut ranges = Vec::with_capacity(bindings.len());
        for &binding in bindings {
            match binding {
                ComputeWriteBinding::RootTable(offset) => {
                    let entry = cmd.tables.iter().find(|(at, _)| *at == offset)?.1;
                    if entry == DescriptorEntry::NULL {
                        continue;
                    }
                    let title = cmd.guest_roots.iter().find_map(|root| {
                        let (va, bytes, at, is_table, _) = root.trace_binding();
                        (is_table && at == offset).then(|| GpuRange::new(va, bytes)).flatten()
                    })?;
                    let gpu = GpuRange::new(entry.gpu_va, entry.metadata & 0xffff_ffff)?;
                    if title.end - title.start < gpu.end - gpu.start {
                        return None;
                    }
                    ranges.push(IndirectMemoryRange { gpu, title: Some(title) });
                }
                ComputeWriteBinding::Heap(index) => {
                    let Ok(fact) = v3::read_table_slot_lockfree(table, index) else {
                        v3::note_interval_fallback();
                        return self.compute_indirect_writes_fast(cmd);
                    };
                    match v3::resolve_indirect_heap_binding_lockfree(fact, gpu_pool, read_record) {
                        Ok(Some(Some(range))) => ranges.push(range),
                        Ok(Some(None)) => continue,
                        Ok(None) => {
                            v3::note_indirect_lockfree_hit();
                            return None;
                        }
                        Err(()) => {
                            v3::note_interval_fallback();
                            return self.compute_indirect_writes_fast(cmd);
                        }
                    }
                }
            }
        }
        v3::note_indirect_lockfree_hit();
        Some(ranges)
    }

    /// `VICTORY_METAL_E5_PARALLEL_COMPUTE`: Fork-Join lock-free pre-encode of
    /// `cmds` across persistent worker threads, followed by deterministic serial
    /// `0..N` join on `metal-submit` into `memo`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn e5_preencode_compute_batch(
        &self,
        cmds: &[&MetalCmd],
        grids: &[DispatchGrid],
        windows: &Entries,
        backed: bool,
        rt: bool,
        sole: bool,
        pre_slots: &mut Vec<super::super::metal_e5_parallel_compute::PreEncodeSlot>,
        memo: &mut AccessMemo,
    ) {
        use super::super::metal_compute_encode_v2::{self as v2, provenance_epoch};
        use super::super::metal_e5_parallel_compute::{self as e5, Mode, PreEncodeSlot};
        use super::super::metal_lockfree_facts as lf;

        let mode = e5::mode();
        if mode == Mode::Off || lf::mode() != lf::Mode::On {
            return;
        }
        if cmds.len() < e5::MIN_DISPATCHES_FOR_PARALLEL {
            e5::note_batch(false, 0, 0);
            return;
        }

        // 1. Fork-Join pure lock-free pre-encode into disjoint ordinal slots.
        let forked = e5::global_pool().preencode_batch(
            cmds.len(),
            pre_slots,
            provenance_epoch,
            |table_cache, ordinal| {
                if grids[ordinal] == DispatchGrid::Dropped {
                    return Err(());
                }
                metal_ccs_hazards::try_collect_planned_lockfree(cmds[ordinal], windows, table_cache, rt)
            },
        );

        // 2. Deterministic serial join `0..N` on `metal-submit`:
        //    In `Mode::On(_)` with no optional rescue rules active, run all
        //    fallback dispatches for this encoder against a single lazy
        //    `SlotProbe`: `heaps.lock()` is acquired on the first slot-miss
        //    and held across remaining fallbacks in the batch (skipped
        //    completely if there are 0 fallbacks or if all fallbacks miss only
        //    `VIEWS`), populating `SlotFactsTable` + `RecordFacts` while held,
        //    then released before `finish_planned_on_submit` runs in exact
        //    `0..N` order.
        let mut parallel_count = 0u64;
        let mut fallback_count = 0u64;
        let mut fallback_locks_saved = 0u64;
        match mode {
            Mode::Shadow => {
                for (ordinal, slot) in pre_slots.drain(..).enumerate() {
                    if grids[ordinal] == DispatchGrid::Dropped {
                        if let PreEncodeSlot::Ready { access, .. } = slot {
                            access.recycle();
                        }
                        continue;
                    }
                    let cmd = cmds[ordinal];
                    let cur_epoch = provenance_epoch();
                    let expected = self.hazard_access(cmd, windows, backed, rt, sole);
                    match slot {
                        PreEncodeSlot::Ready { epoch, mut access } if epoch == cur_epoch => {
                            metal_ccs_hazards::finish_planned_on_submit(self, cmd, &mut access, backed, rt, sole);
                            let same = v2::same_list(&access, &expected);
                            e5::mismatch(same, "compute pre-encode");
                            access.recycle();
                            parallel_count += 1;
                        }
                        PreEncodeSlot::Ready { access, .. } => {
                            access.recycle();
                            fallback_count += 1;
                        }
                        PreEncodeSlot::NeedsSerialFallback | PreEncodeSlot::Empty => {
                            fallback_count += 1;
                        }
                    }
                    if let Some(old) = memo.insert_stamped(cmd, cur_epoch, expected) {
                        old.recycle();
                    }
                }
            }
            Mode::On(_) => {
                if metal_ccs_hazards::e5_fast_rules_clear() {
                    let cur_epoch = provenance_epoch();
                    let (fb_count, locks_saved) = PreEncodeSlot::resolve_fallbacks_batched(
                        pre_slots.as_mut_slice(),
                        cur_epoch,
                        |ordinal| grids[ordinal] == DispatchGrid::Dropped,
                        provenance_epoch,
                        |probe, ordinal| {
                            metal_ccs_hazards::collect_planned_with_probe(self, cmds[ordinal], probe, windows, rt)
                        },
                    );
                    // `probe` (`heaps.lock()`) is strictly dropped before
                    // `lf::dispatch_done()` (which logs every 65,536 dispatches).
                    for _ in 0..fb_count {
                        lf::dispatch_done();
                    }
                    fallback_count = fb_count;
                    fallback_locks_saved = locks_saved;
                    let mut active_count = 0u64;
                    for (ordinal, slot) in pre_slots.drain(..).enumerate() {
                        if grids[ordinal] == DispatchGrid::Dropped {
                            if let PreEncodeSlot::Ready { access, .. } = slot {
                                access.recycle();
                            }
                            continue;
                        }
                        let cmd = cmds[ordinal];
                        let PreEncodeSlot::Ready { epoch, mut access } = slot else {
                            unreachable!("resolve_fallbacks_batched populated every active slot");
                        };
                        metal_ccs_hazards::finish_planned_on_submit(self, cmd, &mut access, backed, rt, sole);
                        if let Some(old) = memo.insert_stamped(cmd, epoch, access) {
                            old.recycle();
                        }
                        active_count += 1;
                    }
                    parallel_count = active_count.saturating_sub(fallback_count);
                } else {
                    for (ordinal, slot) in pre_slots.drain(..).enumerate() {
                        if grids[ordinal] == DispatchGrid::Dropped {
                            if let PreEncodeSlot::Ready { access, .. } = slot {
                                access.recycle();
                            }
                            continue;
                        }
                        let cmd = cmds[ordinal];
                        let cur_epoch = provenance_epoch();
                        match slot {
                            PreEncodeSlot::Ready { epoch, mut access } if epoch == cur_epoch => {
                                metal_ccs_hazards::finish_planned_on_submit(self, cmd, &mut access, backed, rt, sole);
                                if let Some(old) = memo.insert_stamped(cmd, epoch, access) {
                                    old.recycle();
                                }
                                parallel_count += 1;
                            }
                            other => {
                                if let PreEncodeSlot::Ready { access, .. } = other {
                                    access.recycle();
                                }
                                let fallback_epoch = provenance_epoch();
                                let access = self.hazard_access(cmd, windows, backed, rt, sole);
                                if let Some(old) = memo.insert_stamped(cmd, fallback_epoch, access) {
                                    old.recycle();
                                }
                                fallback_count += 1;
                            }
                        }
                    }
                }
            }
            Mode::Off => unreachable!(),
        }
        e5::note_fallback_locks_saved(fallback_locks_saved);
        e5::note_batch(forked, parallel_count, fallback_count);
    }

    /// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): submission-level coalesced
    /// lock-free pre-encode of ALL compute dispatches in `ops` in ONE Fork-Join
    /// batch before the encoder loop, eliminating the 83% inline batch rate
    /// caused by small per-encoder runs (< 16 dispatches) while preserving
    /// exact barrier & encoder replay order on `metal-submit`.
    pub(super) fn e5_preencode_submission_compute(
        &self,
        ops: &[&MetalOp],
        windows: &Entries,
        sub_pre: &mut super::super::metal_e5_parallel_compute::SubmissionComputePreEncode,
    ) {
        use super::super::metal_compute_encode_v2::provenance_epoch;
        use super::super::metal_e5_parallel_compute as e5;
        use super::super::metal_lockfree_facts as lf;

        sub_pre.clear();
        if !e5::v2_enabled()
            || lf::mode() != lf::Mode::On
            || !metal_ccs_hazards::e5_v2_rules_supported()
        {
            return;
        }

        // Scan `ops` once to collect ONLY compute runs whose encoder is actually
        // hazard-ordered (`ConcurrentCs::hoists`), skipping single-dispatch and
        // non-hazard-ordered runs so workers never waste cycles on unconsumed ops.
        // Any encoder split mid-run (e.g. depth conflict) validates `rt_resolve`
        // in `borrow_op` / `take_op`.
        let concurrent_cs = super::super::metal_submit_plan::ConcurrentCsConfig::get();
        let writes_in_cs = super::write_in_cs_pipeline().is_some();
        let copies_in_cs = super::copy_in_cs_pipeline().is_some();
        let mut items: Vec<(usize, bool)> = Vec::new();
        let mut run_head: Option<&str> = None;
        let mut run_start = 0;
        let mut run_rt_wave = false;
        let mut run_has_kept = false;
        let mut run_items: Vec<(usize, bool)> = Vec::new();
        let flush_run = |run_head: &mut Option<&str>, run_items: &mut Vec<(usize, bool)>, items: &mut Vec<(usize, bool)>| {
            if let Some(head) = run_head.take()
                && super::super::metal_submit_plan::ConcurrentCs::hoists(
                    concurrent_cs.choose(run_items.len(), head),
                )
            {
                items.extend_from_slice(run_items);
            }
            run_items.clear();
        };
        for (op_idx, &op) in ops.iter().enumerate() {
            match op {
                MetalOp::Compute(cmd) => {
                    if let Some(head) = run_head
                        && run_has_kept
                        && !super::rt_resolve_scope::joins_across_write(concurrent_cs, ops, run_start, op_idx, head, &cmd.shader.hash, false)
                    {
                        flush_run(&mut run_head, &mut run_items, &mut items);
                    }
                    if run_head.is_none() {
                        // `VICTORY_METAL_RT_RESOLVE_SCOPE`: the run's scope, as the encoder loop asks it.
                        let head = super::super::metal_rt_resolve_scope::scope_head_env(
                            &cmd.shader.hash,
                            || super::super::metal_rt_resolve_scope::part_resolves(ops[op_idx..].iter().map(super::rt_resolve_scope::part_op)),
                            || concurrent_cs.hazards(&cmd.shader.hash),
                        );
                        run_head = Some(head);
                        run_start = op_idx;
                        run_rt_wave = metal_ccs_hazards::rt_batch_head(head, false);
                    }
                    run_has_kept = false;
                    let rt_resolve = run_rt_wave && cmd.shader.is_ray_resolve();
                    run_items.push((op_idx, rt_resolve));
                }
                MetalOp::UavBarrier(_) | MetalOp::SkinFill(_) => {}
                op if super::kept_in_cs(op, writes_in_cs, copies_in_cs) => {
                    if run_head.is_some() {
                        run_has_kept = true;
                    }
                }
                _ => {
                    flush_run(&mut run_head, &mut run_items, &mut items);
                    run_has_kept = false;
                }
            }
        }
        flush_run(&mut run_head, &mut run_items, &mut items);
        if items.len() < e5::V2_MIN_DISPATCHES_FOR_PARALLEL {
            return;
        }

        sub_pre.prepare(ops.len(), &items);
        let forked = e5::global_v2_pool().parallel_fill_slice_min(
            sub_pre.entries_mut(),
            e5::V2_MIN_DISPATCHES_FOR_PARALLEL,
            |_worker_id, _start, sub_slice| {
                let mut table_cache = None;
                let mut title_cache = None;
                for entry in sub_slice.iter_mut() {
                    let MetalOp::Compute(cmd) = ops[entry.op_index] else {
                        entry.ready = false;
                        continue;
                    };
                    let epoch = provenance_epoch();
                    match metal_ccs_hazards::try_collect_planned_lockfree_v2_into(
                        cmd,
                        windows,
                        &mut table_cache,
                        &mut title_cache,
                        entry.meta.rt_resolve,
                        &mut entry.access,
                    ) {
                        Ok(meta) => {
                            entry.meta = meta;
                            entry.epoch = epoch;
                            entry.ready = true;
                        }
                        Err(()) => {
                            entry.ready = false;
                        }
                    }
                }
            },
        );
        sub_pre.set_forked(forked);
        e5::note_v2_coalesced(forked, items.len() as u64);
    }

    /// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): consumes submission-coalesced
    /// pre-encoded slots (or runs per-encoder V2 Fork-Join at threshold 4),
    /// then performs deterministic serial `0..N` join + rule qualification +
    /// batched fallback on `metal-submit` into `memo`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn e5_preencode_compute_batch_v2(
        &self,
        cmds: &[&MetalCmd],
        op_indices: &[usize],
        grids: &[DispatchGrid],
        windows: &Entries,
        backed: bool,
        rt: bool,
        sole: bool,
        sub_pre: &mut super::super::metal_e5_parallel_compute::SubmissionComputePreEncode,
        pre_slots: &mut Vec<super::super::metal_e5_parallel_compute::PreEncodeSlot>,
        v2_metas: &mut Vec<super::super::metal_e5_parallel_compute::V2SlotMeta>,
        memo: &mut AccessMemo,
    ) {
        use super::super::metal_compute_encode_v2::{self as v2, provenance_epoch};
        use super::super::metal_e5_parallel_compute::{self as e5, Mode, PreEncodeSlot, V2SlotMeta};
        use super::super::metal_lockfree_facts as lf;

        let mode = e5::v2_mode();
        if mode == Mode::Off || lf::mode() != lf::Mode::On {
            return;
        }

        // Fast shadow path when submission-coalesced slots cover this encoder:
        // borrow each `SubmissionPreSlot` IN PLACE via `borrow_op` so `entry.access`
        // keeps its warm `Vec` capacity across frames with zero move/alloc churn.
        if mode == Mode::Shadow && sub_pre.has_any(op_indices) {
            let forked = sub_pre.was_forked();
            let mut parallel_count = 0u64;
            let mut fallback_count = 0u64;
            for (ordinal, (&cmd, &op_idx)) in cmds.iter().zip(op_indices.iter()).enumerate() {
                if grids[ordinal] == DispatchGrid::Dropped {
                    continue;
                }
                let expected_rt_resolve = rt && cmd.shader.is_ray_resolve();
                let cur_epoch = provenance_epoch();
                let expected = self.hazard_access(cmd, windows, backed, rt, sole);
                match sub_pre.borrow_op(op_idx, expected_rt_resolve) {
                    Some(entry) if entry.ready && entry.epoch == cur_epoch => {
                        entry.ready = false;
                        metal_ccs_hazards::finish_planned_on_submit_v2(
                            self, cmd, &mut entry.access, entry.meta, backed, rt, sole, false,
                        );
                        let same = v2::same_list(&entry.access, &expected);
                        e5::v2_mismatch(same, "compute pre-encode v2");
                        parallel_count += 1;
                    }
                    Some(entry) => {
                        entry.ready = false;
                        fallback_count += 1;
                    }
                    None => {
                        fallback_count += 1;
                    }
                }
                if let Some(old) = memo.insert_stamped(cmd, cur_epoch, expected) {
                    old.recycle();
                }
            }
            e5::note_v2_batch(forked, parallel_count, fallback_count);
            return;
        }

        PreEncodeSlot::prepare_vec(pre_slots, cmds.len());
        v2_metas.clear();
        v2_metas.resize(cmds.len(), V2SlotMeta::default());

        // 1. Try consuming submission-coalesced slots first (O(1) per dispatch,
        //    zero extra fork/join overhead even for 1..15 dispatch encoders!).
        let mut from_submission = false;
        let mut forked = false;
        if sub_pre.is_active() {
            let mut any_taken = false;
            for (ordinal, (&cmd, &op_idx)) in cmds.iter().zip(op_indices.iter()).enumerate() {
                if grids[ordinal] == DispatchGrid::Dropped {
                    continue;
                }
                let expected_rt_resolve = rt && cmd.shader.is_ray_resolve();
                if let Some((slot, meta)) = sub_pre.take_op(op_idx, expected_rt_resolve) {
                    pre_slots[ordinal] = slot;
                    v2_metas[ordinal] = meta;
                    any_taken = true;
                }
            }
            if any_taken {
                from_submission = true;
                forked = sub_pre.was_forked();
            }
        }

        // 2. If not covered by submission coalescing (e.g. retried pass or tiny
        //    submission), run per-encoder V2 Fork-Join at threshold 4.
        if !from_submission {
            if cmds.len() < e5::V2_MIN_DISPATCHES_FOR_PARALLEL {
                e5::note_v2_batch(false, 0, 0);
                return;
            }
            let mut pairs: Vec<(PreEncodeSlot, V2SlotMeta)> = (0..cmds.len())
                .map(|_| (PreEncodeSlot::Empty, V2SlotMeta::default()))
                .collect();
            forked = e5::global_v2_pool().parallel_fill_slice_min(
                pairs.as_mut_slice(),
                e5::V2_MIN_DISPATCHES_FOR_PARALLEL,
                |_worker_id, start_ordinal, sub_slice| {
                    let mut table_cache = None;
                    let mut title_cache = None;
                    for (local_idx, (slot, meta)) in sub_slice.iter_mut().enumerate() {
                        let ordinal = start_ordinal + local_idx;
                        if grids[ordinal] == DispatchGrid::Dropped {
                            *slot = PreEncodeSlot::NeedsSerialFallback;
                            continue;
                        }
                        let cmd = cmds[ordinal];
                        let rt_resolve = rt && cmd.shader.is_ray_resolve();
                        let epoch = provenance_epoch();
                        let mut access = DispatchAccess::default();
                        match metal_ccs_hazards::try_collect_planned_lockfree_v2_into(
                            cmd,
                            windows,
                            &mut table_cache,
                            &mut title_cache,
                            rt_resolve,
                            &mut access,
                        ) {
                            Ok(m) => {
                                *meta = m;
                                *slot = PreEncodeSlot::Ready { epoch, access };
                            }
                            Err(()) => {
                                *slot = PreEncodeSlot::NeedsSerialFallback;
                            }
                        }
                    }
                },
            );
            for (ordinal, (slot, meta)) in pairs.into_iter().enumerate() {
                pre_slots[ordinal] = slot;
                v2_metas[ordinal] = meta;
            }
        }

        // 3. Deterministic serial join `0..N` on `metal-submit`.
        let mut parallel_count = 0u64;
        let mut fallback_count = 0u64;
        let mut fallback_locks_saved = 0u64;
        match mode {
            Mode::Shadow => {
                for (ordinal, slot) in pre_slots.drain(..).enumerate() {
                    if grids[ordinal] == DispatchGrid::Dropped {
                        if let PreEncodeSlot::Ready { access, .. } = slot {
                            access.recycle();
                        }
                        continue;
                    }
                    let cmd = cmds[ordinal];
                    let meta = v2_metas[ordinal];
                    let cur_epoch = provenance_epoch();
                    let expected = self.hazard_access(cmd, windows, backed, rt, sole);
                    match slot {
                        PreEncodeSlot::Ready { epoch, mut access } if epoch == cur_epoch => {
                            metal_ccs_hazards::finish_planned_on_submit_v2(
                                self, cmd, &mut access, meta, backed, rt, sole, false,
                            );
                            let same = v2::same_list(&access, &expected);
                            e5::v2_mismatch(same, "compute pre-encode v2");
                            access.recycle();
                            parallel_count += 1;
                        }
                        PreEncodeSlot::Ready { access, .. } => {
                            access.recycle();
                            fallback_count += 1;
                        }
                        PreEncodeSlot::NeedsSerialFallback | PreEncodeSlot::Empty => {
                            fallback_count += 1;
                        }
                    }
                    if let Some(old) = memo.insert_stamped(cmd, cur_epoch, expected) {
                        old.recycle();
                    }
                }
            }
            Mode::On(_) => {
                if metal_ccs_hazards::e5_fast_rules_clear() {
                    let cur_epoch = provenance_epoch();
                    let (fb_count, locks_saved) = PreEncodeSlot::resolve_fallbacks_batched(
                        pre_slots.as_mut_slice(),
                        cur_epoch,
                        |ordinal| grids[ordinal] == DispatchGrid::Dropped,
                        provenance_epoch,
                        |probe, ordinal| {
                            metal_ccs_hazards::collect_planned_with_probe(self, cmds[ordinal], probe, windows, rt)
                        },
                    );
                    for _ in 0..fb_count {
                        lf::dispatch_done();
                    }
                    fallback_count = fb_count;
                    fallback_locks_saved = locks_saved;
                    let mut active_count = 0u64;
                    for (ordinal, slot) in pre_slots.drain(..).enumerate() {
                        if grids[ordinal] == DispatchGrid::Dropped {
                            if let PreEncodeSlot::Ready { access, .. } = slot {
                                access.recycle();
                            }
                            continue;
                        }
                        let cmd = cmds[ordinal];
                        let PreEncodeSlot::Ready { epoch, mut access } = slot else {
                            unreachable!("resolve_fallbacks_batched populated every active slot");
                        };
                        metal_ccs_hazards::finish_planned_on_submit(self, cmd, &mut access, backed, rt, sole);
                        if let Some(old) = memo.insert_stamped(cmd, epoch, access) {
                            old.recycle();
                        }
                        active_count += 1;
                    }
                    parallel_count = active_count.saturating_sub(fallback_count);
                } else {
                    for (ordinal, slot) in pre_slots.drain(..).enumerate() {
                        if grids[ordinal] == DispatchGrid::Dropped {
                            if let PreEncodeSlot::Ready { access, .. } = slot {
                                access.recycle();
                            }
                            continue;
                        }
                        let cmd = cmds[ordinal];
                        let meta = v2_metas[ordinal];
                        let cur_epoch = provenance_epoch();
                        match slot {
                            PreEncodeSlot::Ready { epoch, mut access } if epoch == cur_epoch => {
                                metal_ccs_hazards::finish_planned_on_submit_v2(
                                    self, cmd, &mut access, meta, backed, rt, sole, true,
                                );
                                if let Some(old) = memo.insert_stamped(cmd, epoch, access) {
                                    old.recycle();
                                }
                                parallel_count += 1;
                            }
                            other => {
                                if let PreEncodeSlot::Ready { access, .. } = other {
                                    access.recycle();
                                }
                                let fallback_epoch = provenance_epoch();
                                let access = self.hazard_access(cmd, windows, backed, rt, sole);
                                if let Some(old) = memo.insert_stamped(cmd, fallback_epoch, access) {
                                    old.recycle();
                                }
                                fallback_count += 1;
                            }
                        }
                    }
                }
            }
            Mode::Off => unreachable!(),
        }
        e5::note_v2_fallback_locks_saved(fallback_locks_saved);
        e5::note_v2_batch(forked, parallel_count, fallback_count);
    }
}
