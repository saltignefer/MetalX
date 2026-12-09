//! Descriptor heaps: heap and slot-cache tables, view tables and their snapshots, title-memory
//! readiness, capture and trace probes, heap creation.
use super::*;

impl HeapViews {
    pub(in crate::backend) fn invalidate(&mut self, ids: &HashSet<u64>, addresses: &HashSet<u64>) -> usize {
        let keys: Vec<_> = ids.iter().flat_map(|&id| self.by_id.cells(id))
            .chain(addresses.iter().flat_map(|&at| self.by_address.cells(at))).collect();
        let mut removed = 0usize;
        for key in keys {
            if let Some(view) = self.records.remove(&key) {
                self.by_id.replace(key, texture_id(view.entry), None);
                self.by_address.replace(key, view.sampled_address, None);
                removed += 1;
            }
        }
        removed
    }
}

impl SlotProbe<'_> {
    /// The view heap whose Metal buffer is `buffer`, found once per
    /// dispatch for all its exact slots ([`Self::view_slot`]). `None`: no
    /// Metal heap.
    pub(in crate::backend) fn view_heap(&self, buffer: Option<&Buffer>) -> Option<&MetalHeap> {
        let buffer = buffer?;
        self.heaps.heaps.values().find(|h| h.buffer.handle() == buffer.handle())
    }

    /// The entry at `index` of `heap` ([`Self::view_heap`]) and `read` of
    /// its view (`pool_keys` on). `None`: `index` past its slots.
    pub(in crate::backend) fn view_slot<F>(
        &self, heap: &MetalHeap, index: u32, read: impl FnOnce(&crate::descriptor::View) -> F,
    ) -> Option<(DescriptorEntry, Option<F>)> {
        MetalBackend::probe_locked_with(heap, index, true, read)
    }

    /// [`MetalBackend::probe_heap_descriptor`] of `heap` ([`Self::view_heap`])
    /// under this probe's lock (`VICTORY_METAL_FAST_COMPUTE_PLAN`, F3).
    pub(in crate::backend) fn heap_descriptor(&self, heap: &MetalHeap, index: u32) -> Option<(DescriptorEntry, Option<crate::descriptor::View>)> {
        MetalBackend::probe_locked(heap, index)
    }

    /// [`MetalBackend::trace_descriptor`] under this probe's lock (F3).
    pub(in crate::backend) fn trace(&self, slot: super::metal_submit_plan::DeferredSlot) -> Option<DescriptorEntry> {
        MetalBackend::trace_locked(&self.heaps, slot)
    }

    /// [`MetalBackend::deferred_locked`] under this probe's lock.
    pub(in crate::backend) fn deferred<F>(
        &self, slot: super::metal_submit_plan::DeferredSlot, read: impl FnOnce(&crate::descriptor::View) -> F,
    ) -> Option<(DescriptorEntry, Option<F>)> {
        MetalBackend::deferred_locked(&self.heaps, slot, read)
    }

    /// W12-236: the Metal heap of title heap `title`.
    pub(in crate::backend) fn title_heap(&self, title: usize) -> Option<&MetalHeap> {
        self.heaps.heaps.get(&title)
    }
}

impl MetalHeap {
    /// W12-236: this heap's lock-free slot facts, with the switch on.
    pub(in crate::backend) fn facts_table(&self) -> Option<&super::metal_lockfree_facts::SlotFactsTable> {
        self.facts.table().map(Arc::as_ref)
    }

    /// W12-236: the facts of slot `index` as they are now (heaps lock
    /// held); `None` past the cells (the title-memory run).
    pub(in crate::backend) fn slot_fact(&self, index: u32) -> Option<super::metal_lockfree_facts::SlotFact> {
        (index < self.freshness.memory_base).then(|| MetalBackend::slot_fact_locked(self, index))
    }

    /// W12-236: the end of a heaps hold (the lock still held): every slot
    /// marked in it is refilled. Nothing to do with the switch off.
    pub(in crate::backend) fn close_facts(&mut self) {
        if let Some(table) = self.facts.table()
            && table.is_open()
        {
            if table.is_flat_v5() {
                let table = Arc::clone(table);
                let d0 = self.facts.take_flat_dirty();
                let d1 = self.guest_slots.take_flat_dirty();
                let d2 = self.gpu_slots.take_flat_dirty();
                let d3 = self.pool_ranges.take_flat_dirty();
                let d4 = self.texture_keys.take_flat_dirty();
                table.close_flat(&[&d0, &d1, &d2, &d3, &d4], |index| MetalBackend::slot_fact_locked(self, index));
                self.facts.restore_flat_dirty(d0);
                self.guest_slots.restore_flat_dirty(d1);
                self.gpu_slots.restore_flat_dirty(d2);
                self.pool_ranges.restore_flat_dirty(d3);
                self.texture_keys.restore_flat_dirty(d4);
            } else {
                table.close(|index| MetalBackend::slot_fact_locked(self, index));
            }
        }
        // W12-238: and the write-through cells it marked.
        heap_wt::close(self);
    }

    /// W12-276 (`VICTORY_METAL_ORDINARY_FLAT_V5`): computes exact side-table
    /// membership for `index` (used on slow-path refreshes and `Mode::Shadow`
    /// verification).
    pub(in crate::backend) fn actual_side_state(&self, index: u32, entry: DescriptorEntry) -> super::metal_ordinary_flat_v5::ActualSideState {
        super::metal_ordinary_flat_v5::ActualSideState {
            has_texture_key: self.texture_keys.get(index).is_some(),
            has_depth_or_wb: (!self.depth_views.is_empty() && self.depth_views.contains_key(&index))
                || (!self.writeback_views.is_empty() && self.writeback_views.contains_key(&index)),
            has_provisional: self.provisional.get(index).is_some()
                || (!self.provisional_tokens.is_empty() && self.provisional_tokens.contains_key(&index)),
            has_evict_or_retry: (!self.evicted_slots.is_empty() && self.evicted_slots.get(index).is_some())
                || self.texture_retries.get(index).is_some(),
            has_alias: self.aliases.entry(index).is_some(),
            is_pool_indexed: self.pool_ranges.get(index).is_some() && self.pool_marked.contains(index),
            is_texture_entry: entry.gpu_va == 0 && entry.texture_view_id != 0,
        }
    }

    /// W12-276: refreshes `slot_meta[index]` from the heap's slow-path state.
    pub(in crate::backend) fn refresh_slot_meta(&mut self, index: u32, entry: DescriptorEntry) {
        if !self.slot_meta.is_enabled() {
            return;
        }
        let actual = self.actual_side_state(index, entry);
        let tag = super::metal_ordinary_flat_v5::SlotTag::from_entry_words(MetalBackend::entry_words(entry));
        self.slot_meta.set(index, tag, actual.side_mask());
    }

    /// W12-276 (`Mode::Shadow`): asserts `slot_meta[index]` is sound against
    /// actual heap side tables.
    pub(in crate::backend) fn shadow_verify_slot_meta(&self, site: &'static str, index: u32) {
        if !self.slot_meta.is_enabled() || index >= self.count {
            return;
        }
        // SAFETY: `index < self.count` and `HeapsGuard` is held.
        let entry = unsafe { self.entries.add(index as usize).read() };
        let actual = self.actual_side_state(index, entry);
        let meta = self.slot_meta.get(index);
        if !super::metal_ordinary_flat_v5::slot_meta_sound(meta, actual) {
            super::metal_ordinary_flat_v5::note_mismatch(site, self.title, index, meta, actual.side_mask());
        }
    }
}

impl MetalBackend {
    pub(super) fn heap_entry<'a>(&self, heaps: &'a mut crate::fx::Map<usize, MetalHeap>, heap: usize, count: u32) -> Option<&'a mut MetalHeap> {
        use std::collections::hash_map::Entry;
        let title = crate::descriptor::heap(heap as crate::object::This);
        let h = match heaps.entry(heap) {
            Entry::Occupied(h) => h.into_mut(),
            Entry::Vacant(h) => h.insert(self.new_heap(heap, count)?),
        };
        // The title heap carries a lock-free reference to its Metal buffer
        // and stamps. The backend keeps its allocation for recorded lists.
        title.metal_slots.get_or_init(|| h.freshness.clone());
        Some(h)
    }

    /// Before a dispatch whose shader reads title memory by address: views
    /// of what its root arguments name (`addresses`: its root views,
    /// `constants`: its root constants) in the run of slots after the
    /// `count` slots of title view heap `heap` and its clamp slot. The
    /// heap's Metal buffer and what to bind; the dispatch is dropped on
    /// `Err`. `sight`: what the program may see of title memory
    /// (`metal_rt::Sight`).
    ///
    /// Must not be called with the chunks lock held (directory lock first).
    pub(crate) fn memory_ready(
        &self,
        heap: usize,
        count: u32,
        addresses: &[u64],
        constants: &[u32],
        sight: super::metal_rt::Sight,
    ) -> Result<(Arc<Buffer>, super::metal_memory::Ready), super::metal_memory::MemoryDrop> {
        use super::metal_memory::MemoryDrop;
        use super::metal_rt::Sight;
        let frame = crate::frame::current();
        // Without the title's ray-tracing structures no page gets a view
        // (nor do the pages shaders asked for): the programs that walk them
        // read the null view, and every ray misses (`metal_rt`). Nor does a
        // program that may not see title memory while others do (blind).
        let populate = sight == Sight::Live;
        let (write, directory, faults) = self
            .memory
            .with(&self.device, &self.chunks, |d, title| {
                if populate {
                    if d.begin(title, frame) {
                        static FRAMES: AtomicU64 = AtomicU64::new(0);
                        let n = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_power_of_two() || n % 1024 == 0 {
                            tracing::info!(frames = n, views = d.views(), stats = ?d.stats, "Metal: title memory by address");
                        }
                    }
                    d.name_all(title, addresses, constants);
                }
                d.run(heap)
            })
            .ok_or(MemoryDrop::Buffers)?;
        let (directory, faults) = if sight == Sight::Blind {
            self.memory.blind(&self.device, &self.chunks).ok_or(MemoryDrop::Buffers)?
        } else {
            (directory, faults)
        };
        // The heaps lock without the directory lock (slot writes may wrap
        // title memory, which takes the directory lock on a remap).
        let (buffer, base) = self.memory_run(heap, count, write.from, &write.slots)?;
        if !write.slots.is_empty() {
            self.memory.with(&self.device, &self.chunks, |d, _| d.written(heap, &write));
        }
        Ok((buffer, super::metal_memory::Ready { directory, faults, base }))
    }

    /// Writes `entries` from slot `from` of the title-memory run of title
    /// view heap `heap`; its Metal buffer and the run's first slot.
    fn memory_run(
        &self,
        heap: usize,
        count: u32,
        from: u32,
        entries: &[super::metal_memory::Slot],
    ) -> Result<(Arc<Buffer>, u32), super::metal_memory::MemoryDrop> {
        use super::metal_memory::{MemoryDrop, RUN_SLOTS};
        if entries.is_empty() {
            let title = crate::descriptor::heap(heap as crate::object::This);
            if let Some(cache) = title.metal_slots.get() {
                let base = cache.memory_base;
                let limit = victory_shader::emit::view_heap_limit();
                if limit != 0 && base.saturating_add(RUN_SLOTS) > limit { return Err(MemoryDrop::ViewLimit); }
                if from > RUN_SLOTS { return Err(MemoryDrop::NoRoom); }
                return Ok((cache.buffer.clone(), base));
            }
        }
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::MemoryRun);
        let h = self.heap_entry(&mut state.heaps, heap, count).ok_or(MemoryDrop::NoRoom)?;
        // After the clamp slot and the twins (`HeapLayout`).
        let base = h.layout.run().start;
        // Translated shaders clamp view indices to the host's null slot.
        let limit = victory_shader::emit::view_heap_limit();
        if limit != 0 && base.saturating_add(RUN_SLOTS) > limit {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(base, limit, "Metal: the title-memory views would lie past the view index limit: dropped"));
            return Err(MemoryDrop::ViewLimit);
        }
        if u64::from(from) + entries.len() as u64 > u64::from(RUN_SLOTS) {
            return Err(MemoryDrop::NoRoom);
        }
        for (k, entry) in entries.iter().enumerate() {
            let slot = base + from + k as u32;
            // SAFETY: slot lies in HeapLayout::run; all CPU writes hold the heaps lock.
            let dst = unsafe { h.entries.add(slot as usize) };
            let old = unsafe { dst.read() };
            let new = DescriptorEntry::buffer(entry.gpu, entry.len);
            if old == new { continue; }
            // A zero-length directory view names the permanent sentinel.
            if old.metadata != 0 {
                h.memory_slots.remove(old.gpu_va, old.gpu_va.saturating_add(1), u64::from(slot));
            }
            if new.metadata != 0 {
                h.memory_slots.insert(new.gpu_va, new.gpu_va.saturating_add(1), u64::from(slot));
            }
            unsafe { write_live_entry(dst, new) };
        }
        Ok((h.buffer.clone(), base))
    }

    /// Before a dispatch whose shader reads the slots of title view heap
    /// `heap` (`count` slots) by number: its view tables, made (and filled
    /// from every slot) on first use; what to bind. From then on every
    /// title write to the heap reaches its Metal slots.
    pub(crate) fn view_tables(&self, heap: usize, count: u32) -> Result<super::metal_memory::TableRoots, super::metal_memory::MemoryDrop> {
        use super::metal_memory::{HeapTables, MemoryDrop};
        let title = crate::descriptor::heap(heap as crate::object::This);
        if let Some(roots) = title.metal_slots.get().and_then(|cache| cache.table_roots.get()) {
            return Ok(*roots);
        }
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::ViewTables);
        let h = self.heap_entry(&mut state.heaps, heap, count).ok_or(MemoryDrop::NoRoom)?;
        if h.tables.is_none() {
            // Writes from now on are queued for `sync_heap`; the slots
            // written before are read here (a write in between is in both).
            title.queue_all_for_metal();
            let mut tables = HeapTables::new(&self.device, &self.chunks, h.count).ok_or(MemoryDrop::Buffers)?;
            for index in 0..h.count {
                if let Some(handle) = title.handle(index) {
                    // A cached cell can have come from an offset within the
                    // slot. Rebind it once after initializing the canonical tables.
                    h.freshness.invalidate(index);
                    let (address, stride) = table_entry(crate::descriptor::view(handle).as_ref());
                    // SAFETY: the heap allocation is initialized and the heaps lock is held.
                    let entry = unsafe { h.entries.add(index as usize).read() };
                    tables.tables.set(index, address, stride);
                    tables.tables.set_min_lod(index, view_min_lod(entry));
                }
            }
            tracing::info!(heap = format_args!("{heap:#x}"), count = h.count, "Metal: view tables made for a heap read by number");
            // W12-238: every write-through cell held "no tables": none answers now.
            tables.tables.mark_into(h.facts.wt_only());
            if let Some(wt) = h.facts.wt() { wt.new_era(); }
            h.tables = Some(tables);
        }
        let tables = h.tables.as_ref().ok_or(MemoryDrop::Buffers)?;
        let roots = tables.tables.roots(tables.buffer.gpu_address);
        h.freshness.table_roots.get_or_init(|| roots);
        Ok(roots)
    }

    /// Called when a slot is rewritten with the entry it already holds. A
    /// same-entry rewrite skips the depth and writeback view sync, so this
    /// adds the views its texture ID gained after the slot was last synced
    /// ([`super::metal_view_ids::ViewsById::gained`]). Without such a view,
    /// it costs two lock-free filter reads.
    pub(in crate::backend) fn adopt_gained_views(&self, heap: &mut MetalHeap, index: u32, entry: DescriptorEntry) {
        let (depth, writeback) = self.gained_views(heap, index, entry);
        if depth.is_none() && writeback.is_none() {
            return;
        }
        // The snapshot goes before the views change (`ViewSnapshotCache::rewrite`).
        self.view_snapshots.invalidate();
        if let Some(view) = depth {
            super::metal_render::part_cache::change_views(&heap.buffer, &mut heap.depth_views, index, |v| v.insert(index, view));
            heap.slot_meta.set_sides(index, super::metal_ordinary_flat_v5::SIDE_DEPTH_WB);
        }
        if let Some(view) = writeback {
            Arc::make_mut(&mut heap.writeback_views).insert(index, view);
            heap.slot_meta.set_sides(index, super::metal_ordinary_flat_v5::SIDE_DEPTH_WB);
        }
    }

    /// Takes a released texture's views out of every heap's slot views.
    pub(in crate::backend) fn forget_heap_views(&self, texture: &Arc<super::metal_texture::MetalTexture>, ids: &[u64]) -> usize {
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        self.heap_epoch.fetch_add(1, Ordering::Release);
        let MetalHeaps { heaps, encoded } = &mut *state;
        let mut forgotten = 0;
        for (ptr, slot) in ids.iter().flat_map(|&id| encoded.texture_cells.cells(id)) {
            let heap = heaps.get_mut(&ptr).expect("indexed heap");
            let writeback = heap.writeback_views.get(&slot).is_some_and(|v| Arc::ptr_eq(&v.texture, texture));
            let depth = heap.depth_views.get(&slot).is_some_and(|v| v.names(texture));
            // The snapshot goes before the first change (see `finish_write_record`).
            if forgotten == 0 && (writeback || depth) { self.view_snapshots.invalidate(); }
            if writeback {
                Arc::make_mut(&mut heap.writeback_views).remove(&slot);
                forgotten += 1;
            }
            if depth {
                super::metal_render::part_cache::change_views(&heap.buffer, &mut heap.depth_views, slot, |v| v.remove(&slot));
                forgotten += 1;
            }
        }
        forgotten
    }

    /// Reuse both maps until a heap's view membership changes.
    pub(in crate::backend) fn view_heaps(&self) -> HeapViewSnapshots {
        if let Some(snapshot) = self.view_snapshots.current() {
            return snapshot;
        }
        // The snapshot lock is never held while acquiring heaps.
        let state = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        if super::metal_plan_scratch::census() {
            super::metal_frame_profile::count(super::metal_frame_profile::Counter::ViewSnapshotRebuilds, 1);
        }
        self.snapshot_views_locked(&state)
    }

    /// The view snapshot of `state`, kept as current: under the heaps lock,
    /// which every change of view membership (and its generation) takes.
    fn snapshot_views_locked(&self, state: &MetalHeaps) -> HeapViewSnapshots {
        self.view_snapshots.store(|| {
            let depth = Arc::new(state.heaps.values().filter(|heap| !heap.depth_views.is_empty())
                .map(|heap| (heap.buffer.handle(), heap.depth_views.clone())).collect());
            let writeback = Arc::new(state.heaps.values().filter(|heap| !heap.writeback_views.is_empty())
                .map(|heap| (heap.buffer.handle(), heap.writeback_views.clone())).collect());
            (depth, writeback)
        })
    }

    /// `VICTORY_METAL_PLAN_SCRATCH_FAST`: at the end of a boundary, under
    /// its heaps lock, the snapshot `view_heaps` would rebuild under a
    /// second one if the boundary changed view membership. A later change
    /// moves the generation again, and `view_heaps` rebuilds as before.
    pub(super) fn prebuild_view_snapshot(&self, state: &MetalHeaps) {
        if !self.view_snapshots.is_current() {
            if super::metal_plan_scratch::census() {
                super::metal_frame_profile::count(super::metal_frame_profile::Counter::ViewSnapshotPrebuilt, 1);
            }
            drop(self.snapshot_views_locked(state));
        }
    }

    pub(in crate::backend) fn probe_descriptor(&self, cmd: &MetalCmd, index: u32) -> Option<(DescriptorEntry, Option<crate::descriptor::View>)> {
        self.probe_heap_descriptor(cmd.heap.as_deref()?, index)
    }

    pub(in crate::backend) fn probe_heap_descriptor(&self, buffer: &Buffer, index: u32) -> Option<(DescriptorEntry, Option<crate::descriptor::View>)> {
        let heaps = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let heap = heaps.heaps.values().find(|h| h.buffer.handle() == buffer.handle())?;
        Self::probe_locked(heap, index)
    }

    fn capture_slot_locked(heap: &MetalHeap, index: u32) -> Option<(DescriptorEntry, Option<crate::descriptor::View>)> {
        if index >= heap.freshness.memory_base {
            return None;
        }
        let (entry, view) = Self::slot_view_locked(heap, index, true, crate::descriptor::View::clone);
        Some((entry, super::metal_shader_capture::apply_capture_twin_view(index, heap.count, view)))
    }

    pub(in crate::backend) fn probe_capture_descriptor(&self, cmd: &MetalCmd, index: u32) -> Option<(DescriptorEntry, Option<crate::descriptor::View>)> {
        let buffer = cmd.heap.as_deref()?;
        let heaps = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let heap = heaps.heaps.values().find(|h| h.buffer.handle() == buffer.handle())?;
        Self::capture_slot_locked(heap, index)
    }

    pub(in crate::backend) fn probe_capture_heap_slot(&self, heap_addr: usize, index: u32) -> Option<(DescriptorEntry, Option<crate::descriptor::View>)> {
        let heaps = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let heap = heaps.heaps.get(&heap_addr)?;
        Self::capture_slot_locked(heap, index)
    }

    pub(in crate::backend) fn probe_capture_slots(&self, cmd: &MetalCmd, slots: &[u32]) -> (Vec<(u32, super::metal_shader_capture::CaptureSlotProbe)>, Option<u32>) {
        use super::metal_shader_capture::CaptureSlotProbe;
        let Some(buffer) = cmd.heap.as_deref() else {
            return (slots.iter().map(|&s| (s, CaptureSlotProbe::MissingHeap)).collect(), None);
        };
        let heaps = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let Some(heap) = heaps.heaps.values().find(|h| h.buffer.handle() == buffer.handle()) else {
            return (slots.iter().map(|&s| (s, CaptureSlotProbe::MissingHeap)).collect(), None);
        };
        let probes = slots.iter().map(|&slot| {
            let probe = if slot >= heap.freshness.memory_base {
                CaptureSlotProbe::PastMemoryBase { memory_base: heap.freshness.memory_base }
            } else {
                let (entry, view) = Self::slot_view_locked(heap, slot, true, crate::descriptor::View::clone);
                if entry == DescriptorEntry::NULL {
                    CaptureSlotProbe::Empty
                } else {
                    CaptureSlotProbe::Slot(entry, super::metal_shader_capture::apply_capture_twin_view(slot, heap.count, view))
                }
            };
            (slot, probe)
        }).collect();
        (probes, Some(heap.count))
    }

    pub(in crate::backend) fn scan_capture_heap_slots(&self, cmd: &MetalCmd, cap: u32) -> (Vec<u32>, Option<u32>) {
        let Some(buffer) = cmd.heap.as_deref() else { return (Vec::new(), None); };
        let heaps = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let Some(heap) = heaps.heaps.values().find(|h| h.buffer.handle() == buffer.handle()) else {
            return (Vec::new(), None);
        };
        let limit = heap.freshness.memory_base.min(cap);
        let mut active = Vec::new();
        for slot in 0..limit {
            // SAFETY: `slot < memory_base`, inside the allocation; heaps lock held.
            let entry = unsafe { heap.entries.add(slot as usize).read() };
            if entry.gpu_va != 0 || entry.texture_view_id != 0 {
                active.push(slot);
            }
        }
        (active, Some(heap.freshness.memory_base))
    }

    pub(in crate::backend) fn scan_capture_sampler_heap(&self, buffer: &Buffer, cap: u32) -> (Vec<(u32, DescriptorEntry, Option<crate::descriptor::View>)>, Option<u32>, bool) {
        let heaps = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let Some(heap) = heaps.heaps.values().find(|h| h.buffer.handle() == buffer.handle()) else {
            return (Vec::new(), None, true);
        };
        let limit = heap.count.min(cap);
        let mut out = Vec::new();
        for slot in 0..limit {
            let (entry, view) = Self::slot_view_locked(heap, slot, false, crate::descriptor::View::clone);
            if entry.gpu_va != 0 {
                out.push((slot, entry, view));
            }
        }
        (out, Some(heap.count), heap.count > cap)
    }

    pub(in crate::backend) fn probe_view_tables_strides(&self, cmd: &MetalCmd, captured_slots: &[u32], max_slot: u32) -> Option<(Buffer, u64, u64, u64)> {
        let buffer = cmd.heap.as_deref()?;
        let heaps = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let heap = heaps.heaps.values().find(|h| h.buffer.handle() == buffer.handle())?;
        let tables = heap.tables.as_ref()?;
        let strides_offset = super::metal_memory::ViewTables::strides_at(heap.count) as u64;
        let avail = tables.buffer.len.checked_sub(strides_offset)?;
        if avail == 0 {
            return None;
        }
        let strides_gpu_va = tables.buffer.gpu_address.checked_add(strides_offset)?;
        let copy_len = super::metal_shader_capture::compute_slot_strides_capture_bytes(
            captured_slots,
            max_slot,
            heap.count,
            avail,
            |slot| tables.tables.get_min_lod_word(slot) != 0,
        );
        Some((tables.buffer.clone(), strides_offset, copy_len, strides_gpu_va))
    }

    /// One heaps lock for every slot probe of one dispatch by the hazard
    /// planner ([`super::metal_ccs_hazards::collect`]): its exact slots and
    /// its deferred slots read under a single hold, not one lock per
    /// deferred slot. Each lock taken on the submit thread can wait behind
    /// the refresh-ahead helper's hold; per-slot locks cost W6-A ~3.4k heaps
    /// holds and ~1.8 ms of waits per frame (`wave7-3b-full-pack-abba`).
    pub(in crate::backend) fn slot_probe(&self) -> SlotProbe<'_> {
        SlotProbe { heaps: heaps_lock::lock(&self.heaps, HeapsSite::Other) }
    }

    /// The entry at `index` of `heap` and its view, with the heaps lock held.
    fn probe_locked(heap: &MetalHeap, index: u32) -> Option<(DescriptorEntry, Option<crate::descriptor::View>)> {
        Self::probe_locked_with(heap, index, false, crate::descriptor::View::clone)
    }

    /// The entry at `index` of `heap` and `read` of its view (run under the
    /// views lock), with the heaps lock held. `pool_keys`: a pure slot under
    /// the full pure index is named by its pool range record
    /// ([`super::metal_ccs_hazards::live_slot_key`]; the hazard planner).
    fn probe_locked_with<F>(heap: &MetalHeap, index: u32, pool_keys: bool, read: impl FnOnce(&crate::descriptor::View) -> F) -> Option<(DescriptorEntry, Option<F>)> {
        if index >= heap.count {
            return None;
        }
        Some(Self::slot_view_locked(heap, index, pool_keys, read))
    }

    /// The live entry of deferred slot `slot`'s physical slot (its twin, if
    /// any) and `read` of the view installed there, with the heaps lock
    /// held. That view is the one the submission boundary wrote last at the
    /// physical slot (`BoundarySlots::fill_with`), which may be another command's
    /// than `slot.handle`; the entry and its view are read together, as
    /// [`SlotProbe::view_slot`] reads them (`pool_keys` on). A
    /// sampler heap holds samplers alone, whichever command's record is
    /// installed: its slot's view is read from `slot.handle`'s record.
    /// `None`: no Metal heap, or the slot is past its title slots and twins.
    fn deferred_locked<F>(
        heaps: &MetalHeaps, slot: super::metal_submit_plan::DeferredSlot, read: impl FnOnce(&crate::descriptor::View) -> F,
    ) -> Option<(DescriptorEntry, Option<F>)> {
        let heap = heaps.heaps.get(&slot.heap)?;
        let index = slot.twin.unwrap_or(slot.index);
        if index >= heap.freshness.memory_base {
            return None;
        }
        // The title heap outlives its Metal heap, held under this lock.
        if crate::descriptor::heap(slot.heap as crate::object::This).samplers() {
            // SAFETY: the installed heap owns this slot and all CPU writers hold heaps.
            let entry = unsafe { heap.entries.add(index as usize).read() };
            let view = super::metal_ccs_hazards::deferred_sampler_view(entry.gpu_va, || {
                crate::descriptor::record_key(slot.handle)
                    .and_then(|[i, generation]| crate::descriptor::read_view_at(i, generation, read))
            });
            return Some((entry, view));
        }
        Some(Self::slot_view_locked(heap, index, true, read))
    }

    /// The entry at `index` of `heap` (a title slot or a twin: below
    /// `memory_base`) and `read` of the view its record key names, with the
    /// heaps lock held.
    fn slot_view_locked<F>(heap: &MetalHeap, index: u32, pool_keys: bool, read: impl FnOnce(&crate::descriptor::View) -> F) -> (DescriptorEntry, Option<F>) {
        // SAFETY: the caller checked the index against the heap's slots and
        // heap writes hold the same lock.
        let entry = unsafe { heap.entries.add(index as usize).read() };
        let key = Self::slot_key_locked(heap, index, entry.gpu_va, pool_keys, super::metal_pure_slots::index().gpu_pool());
        let view = key.and_then(|[i, generation]| crate::descriptor::read_view_at(i, generation, read));
        (entry, view)
    }

    /// The live record key of slot `index` whose entry names `gpu_va`
    /// ([`super::metal_ccs_hazards::live_slot_key`]), with the heaps lock held.
    fn slot_key_locked(heap: &MetalHeap, index: u32, gpu_va: u64, pool_keys: bool, gpu_pool: bool) -> Option<[u32; 2]> {
        super::metal_ccs_hazards::live_slot_key(
            gpu_va, || gpu_pool, pool_keys,
            super::metal_ccs_hazards::HeapKeys {
                texture: || heap.texture_keys.get(index),
                gpu: || heap.gpu_slots.key(index),
                pool: || heap.pool_ranges.key(index),
                guest: || heap.guest_slots.key(index),
            },
        )
    }

    /// W12-236: what [`Self::slot_view_locked`] reads of slot `index` (a
    /// title slot or a twin: below `memory_base`) with pool keys, before
    /// the view, for its lock-free cell; with the heaps lock held.
    fn slot_fact_locked(heap: &MetalHeap, index: u32) -> super::metal_lockfree_facts::SlotFact {
        // SAFETY: below `memory_base`, inside the allocation; heap writes
        // hold the same lock.
        let entry = unsafe { heap.entries.add(index as usize).read() };
        let gpu_pool = super::metal_pure_slots::index().gpu_pool();
        let (key, is_pool_key) = super::metal_ccs_hazards::live_slot_key_with_source(
            entry.gpu_va, || gpu_pool, true,
            super::metal_ccs_hazards::HeapKeys {
                texture: || heap.texture_keys.get(index),
                gpu: || heap.gpu_slots.key(index),
                pool: || heap.pool_ranges.key(index),
                guest: || heap.guest_slots.key(index),
            },
        );
        super::metal_lockfree_facts::SlotFact {
            gpu_va: entry.gpu_va,
            metadata: entry.metadata,
            key,
            gpu_pool,
            is_pool_key,
            is_null_entry: entry == DescriptorEntry::NULL,
        }
    }

    /// `gpu_va` of the ray-tracing entries (`rt_start..`) of title view heap
    /// `heap`'s Metal heap; none when it has none yet (never makes one).
    pub(crate) fn rt_heap_entries(&self, heap: usize) -> Option<Vec<u64>> {
        let state = heaps_lock::lock(&self.heaps, HeapsSite::Other);
        let h = state.heaps.get(&heap)?;
        // SAFETY: the rt slots lie inside the heap's allocation; writers hold the heaps lock.
        Some(h.layout.rt().map(|i| unsafe { h.entries.add(i as usize).read() }.gpu_va).collect())
    }

    pub(in crate::backend) fn trace_descriptor(&self, slot: super::metal_submit_plan::DeferredSlot) -> Option<DescriptorEntry> {
        Self::trace_locked(&heaps_lock::lock(&self.heaps, HeapsSite::Other), slot)
    }

    /// [`Self::trace_descriptor`] with the heaps lock held.
    fn trace_locked(heaps: &MetalHeaps, slot: super::metal_submit_plan::DeferredSlot) -> Option<DescriptorEntry> {
        let heap = heaps.heaps.get(&slot.heap)?;
        let index = slot.twin.unwrap_or(slot.index);
        if index >= heap.freshness.memory_base {
            return None;
        }
        // SAFETY: the installed heap owns this slot and all CPU writers hold heaps.
        Some(unsafe { heap.entries.add(index as usize).read() })
    }

    fn new_heap(&self, title: usize, count: u32) -> Option<MetalHeap> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        use super::metal_views::{HALF_TWINS, HalfTwins};
        // The title's slots, the clamp slot (empty, as an unwritten title
        // slot), the twins' (empty until given out), then the run of
        // title-memory views (`metal_memory`), every run slot the sentinel
        // until written (`HeapLayout`).
        let layout = super::metal_memory::HeapLayout::new(count, HALF_TWINS)?;
        let sentinel = self.memory.sentinel(&self.device, &self.chunks);
        let capacity = layout.capacity() as usize;
        let bytes = (capacity * size_of::<DescriptorEntry>()).next_multiple_of(64 << 10);
        // SAFETY: a fresh allocation (zero: every slot empty), never freed
        // (heaps live as long as the title's).
        let mem = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if mem.is_null() {
            return None;
        }
        let entries = mem.cast::<DescriptorEntry>();
        if let Some(sentinel) = sentinel {
            for i in layout.run() {
                // SAFETY: i < capacity, inside the allocation; no GPU use yet.
                unsafe { entries.add(i as usize).write(DescriptorEntry::buffer(sentinel, 0)) };
            }
        }
        // Contract C4: heap slots `rt().start + k` name slot k's
        // IRRaytracingAccelerationStructureGPUHeader. Written once; the
        // headers behind them change only by blits in command order.
        if let Some(rt) = super::metal_rt_bridge::slot_entries() {
            for (i, entry) in layout.rt().zip(rt) {
                // SAFETY: i < capacity, inside the allocation; no GPU use yet.
                unsafe { entries.add(i as usize).write(entry) };
            }
        }
        // SAFETY: as above.
        let buffer = unsafe { self.device.wrap(mem, bytes as u64) }.ok()?;
        victory_metal::credit_adds(1);
        self.pending_residency.lock().unwrap_or_else(|e| e.into_inner()).permanent.push(buffer.residency_allocation());
        let buffer = Arc::new(buffer);
        let twins = HalfTwins::new(layout.twins().start, layout.twins().len() as u32);
        // W12-236: made under the heaps lock (`heap_entry`), before any
        // slot is written; registered for the probes that find a heap by
        // its buffer or title heap with no lock.
        let facts = super::metal_lockfree_facts::FactsSink::new(
            (super::metal_lockfree_facts::mode() != super::metal_lockfree_facts::Mode::Off).then(|| {
                let samplers = crate::descriptor::heap(title as crate::object::This).samplers();
                let table = Arc::new(super::metal_lockfree_facts::SlotFactsTable::new(
                    title, buffer.handle(), count, layout.run().start, samplers));
                super::metal_lockfree_facts::register(table.clone());
                table
            }));
        // W12-238: the write-through cells, marked through the same sink.
        let wt = heap_wt::table_for(layout.run().start);
        let facts = facts.with_wt(wt.clone());
        let freshness = MetalSlotCache::new(buffer.clone(), count, layout.run().start, twins.snapshot());
        if let Some(wt) = wt {
            let _ = freshness.wt.set(wt);
        }
        Some(MetalHeap {
            freshness: Arc::new(freshness),
            buffer,
            entries,
            count,
            layout,
            aliases: AliasSlots::default(),
            tables: None,
            twins,
            depth_views: Arc::default(),
            writeback_views: Arc::default(),
            memory_slots: Default::default(),
            guest_slots: super::metal_retire::GuestSlots::new().with_facts(facts.clone()),
            gpu_slots: super::metal_retire::GuestSlots::new().with_facts(facts.clone()),
            evicted_slots: Default::default(),
            texture_retries: Default::default(),
            texture_keys: super::metal_tex_evict::SlotKeys::with_facts(facts.clone()),
            title,
            provisional: Default::default(),
            provisional_tokens: Default::default(),
            pool_marked: super::metal_pure_slots::SlotBits::with_wt(facts.wt_only()),
            pool_ranges: super::metal_pure_slots::PoolRanges::with_facts(facts.clone()),
            view_same: Default::default(),
            facts,
            slot_meta: super::metal_ordinary_flat_v5::SlotMetaTable::new(
                count,
                super::metal_ordinary_flat_v5::active(),
            ),
        })
    }
}
