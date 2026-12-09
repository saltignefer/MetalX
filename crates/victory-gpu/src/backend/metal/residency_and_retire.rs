//! Title memory and residency: title-memory change hooks, deferred frees, residency sets, wrapper
//! reclaim, VRAM admission, and texture retirement.
use super::*;

/// The runtime removed a guest mapping; its physical alias stays resident.
pub(crate) fn title_memory_remapped(at: u64, len: u64) {
    super::title_memory::unmap(at, len);
    title_memory_changed(at, len);
}

pub(crate) fn streamed_texture_bytes_written(at: u64, len: u64) {
    if let Some(backend) = BACKEND.get().and_then(Option::as_ref) {
        backend.streamed_bytes_written(at, len);
    }
}

pub(crate) fn title_memory_changed(at: u64, len: u64) {
    if mode().is_on() {
        if let Some(backend) = BACKEND.get().and_then(Option::as_ref) {
            // Title-filled textures there no longer show what the memory does.
            {
                // `VICTORY_METAL_DIRTY_HEAP_BOUNDARY`: announced before the
                // lock, withdrawn after the unlock (drop order).
                let _announced = super::metal_boundary_dirty::enabled().then(|| backend.texture_remaps_taken.announce());
                let mut remaps = backend.texture_remaps.lock().unwrap_or_else(|e| e.into_inner());
                let seq = backend.texture_remap_seq.fetch_add(1, Ordering::AcqRel) + 1;
                super::metal_retire::queue_texture_remap(&mut remaps, at, len, seq);
            }
            {
                let mut pending = backend.guest_remaps.lock().unwrap_or_else(|e| e.into_inner());
                // xmem reports one view per page: keep the queue coalesced.
                let add = |queued: &mut Vec<(u64, u64)>| match queued.last_mut() {
                    Some((start, size)) if start.saturating_add(*size) == at => *size += len,
                    _ => queued.push((at, len)),
                };
                pending.queued.push(crate::free_run::xmem::Queue::Guest, super::metal_remap_queue::mode(), add,
                    super::metal_retire::coalesce_remaps);
                backend.guest_changes.store(true, Ordering::Release);
            }
            // After the wrapper queue names the change: a slot
            // resolved under the new stamp evicts what the change made stale.
            crate::descriptor::slot_memory_changed_range(at, len, super::metal_refresh_ahead::BumpSource::Remap);
            // Pool alias slots (`metal_pure_slots`) follow remaps only.
            crate::descriptor::title_remapped_range(at, len);
        }
        if let Some(ranges) = REMAPPED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            ranges.push((at, len));
        }
    }
}

/// The catalogue's pages over `[at, at+len)` resolve again at its next use
/// (`VICTORY_METAL_DIRECT_PIN=sole`: a pin made or ended there).
pub(crate) fn catalogue_changed(at: u64, len: u64) {
    if let Some(ranges) = REMAPPED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        ranges.push((at, len));
    }
}

pub(crate) fn take_title_memory_changes() -> Vec<(u64, u64)> {
    std::mem::take(REMAPPED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Vec::new))
}

static REMAPPED: Mutex<Option<Vec<(u64, u64)>>> = Mutex::new(None);
static TITLE_RETIRE_WAKE: (Mutex<bool>, std::sync::Condvar) = (Mutex::new(false), std::sync::Condvar::new());
static RELEASED_ALIASES: Mutex<Vec<(u64, u64, AliasCleanup)>> = Mutex::new(Vec::new());
static RESOURCE_FREES: Mutex<victory_metal::retire::Retirement<crate::resource::TitleFree>> =
    Mutex::new(victory_metal::retire::Retirement::new());

pub(crate) fn defer_resource_free(free: crate::resource::TitleFree, bytes: u64) -> bool {
    if BACKEND.get().and_then(Option::as_ref).is_none() {
        return false;
    }
    RESOURCE_FREES.lock().unwrap_or_else(|e| e.into_inner()).retire(free, bytes);
    wake_title_retirement();
    true
}

fn reclaim_resource_frees() {
    let done = RESOURCE_FREES.lock().unwrap_or_else(|e| e.into_inner())
        .take(super::metal_render::completed_submission());
    if done.is_empty() { return; }
    // XMemFree may call VirtualFree, which in turn queues a synchronous
    // release on the submit thread. Never call it under the render locks
    // or on the submit thread itself.
    static WORKER: OnceLock<std::sync::mpsc::Sender<Vec<crate::resource::TitleFree>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Vec<crate::resource::TitleFree>>();
        std::thread::Builder::new().name("Metal resource frees".into()).spawn(move || {
            victory_metal::thread_qos::own_thread_start();
            while let Ok(frees) = receive.recv() {
                for free in frees { free.release(); }
            }
        }).expect("start resource free worker");
        send
    });
    worker.send(done).expect("resource free worker stopped");
}

pub(crate) fn release_alias_title_memory(at: u64, len: u64, cleanup: AliasCleanup) {
    if BACKEND.get().and_then(Option::as_ref).is_some() {
        RELEASED_ALIASES.lock().unwrap_or_else(|e| e.into_inner()).push((at, len, cleanup));
        wake_title_retirement();
    } else {
        cleanup();
    }
}

fn wake_title_retirement() {
    if crate::queue::queue_metal_retirement() { return; }
    static WORKER: OnceLock<()> = OnceLock::new();
    WORKER.get_or_init(|| {
        std::thread::Builder::new().name("Metal title retirement".into()).spawn(|| {
            victory_metal::thread_qos::own_thread_start();
            use super::metal_render::{latest_submission, wait_submission};
            loop {
                let (pending, changed) = &TITLE_RETIRE_WAKE;
                let mut pending = changed.wait_while(
                    pending.lock().unwrap_or_else(|e| e.into_inner()), |pending| !*pending,
                ).unwrap_or_else(|e| e.into_inner());
                *pending = false;
                drop(pending);
                let Some(backend) = BACKEND.get().and_then(Option::as_ref) else { continue };
                let _pool = victory_metal::Pool::new();
                let serial = super::metal_render::with_flushed_render(|| {
                    let _ring = backend.ring.lock().unwrap_or_else(|e| e.into_inner());
                    backend.seal_title_releases(true);
                    latest_submission()
                });
                // Wait outside the recording lock for released allocations.
                wait_submission(serial);
                backend.reclaim_title_backing();
                reclaim_resource_frees();
            }
        }).expect("start title backing retirement worker");
    });
    let (pending, changed) = &TITLE_RETIRE_WAKE;
    *pending.lock().unwrap_or_else(|e| e.into_inner()) = true;
    changed.notify_one();
}

/// A decommit of `[at, at+len)` (`title_memory_decommit_with`): if a
/// wrapper or title directory entry overlaps it, as a release
/// ([`release_direct_title_memory`]), counted. True when the pages may go.
pub(crate) fn decommit_title_memory(at: u64, len: u64) -> bool {
    use super::metal_decommit::{self as decommit, Count};
    let Some(backend) = BACKEND.get().and_then(Option::as_ref) else { return true; };
    let wrappers = backend.chunks().resident_overlapping(at, len);
    // A pin over the pages counts too: a size-0 decommit reaches here with
    // the whole allocation, wider than the pin guard's range in VirtualFree.
    if wrappers == 0 && !backend.memory.overlaps(at, len) && !super::metal_direct_pin::overlaps(at, len) {
        return true;
    }
    decommit::count(Count::Wrapped, 1);
    decommit::count(Count::Wrappers, wrappers as u64);
    release_direct_title_memory(at, len)
}

pub(crate) fn release_direct_title_memory(at: u64, len: u64) -> bool {
    let Some(backend) = BACKEND.get().and_then(Option::as_ref) else { return true; };
    // With the submit thread, the drain runs there, behind what was submitted.
    let _here = match crate::queue::queue_direct_release(at, len) {
        crate::queue::DirectRelease::Queued(freed) => return freed,
        // Holds the submit worker paused, if it was, until the release ends.
        crate::queue::DirectRelease::Here(here) => here,
    };
    super::metal_render::with_flushed_render(|| backend.release_direct_title_memory_on_submit(at, len))
}
fn wrapped_reclaim_floor(ceiling: victory_metal::retire::Ceiling) -> u64 {
    ceiling.reclaim_floor(victory_metal::host::strain())
}

/// Whether a boundary may evict `buffer`, given the heaps' live slots and
/// the typed views over wrappers ([`super::metal_retire::wrapper_evictable`]).
fn wrapper_evictable(
    heaps: &crate::fx::Map<usize, MetalHeap>, typed: &[(u64, u64)], idle: bool, current: Option<&super::metal_retire::HeapUse>, buffer: &Buffer,
) -> bool {
    let range = (buffer.gpu_address, buffer.gpu_address.saturating_add(buffer.len));
    super::metal_retire::wrapper_evictable(idle, current, typed, range,
        heaps.values().map(|heap| (heap.buffer.handle(), heap.gpu_slots.overlapping(range.0, range.1))))
}

/// Shadow (`VICTORY_METAL_PURE_INDEX=shadow`): `gpu_slots`' answer `old`
/// against the pool set's `new` for `ranges`, counted. A slot only `old`
/// names is missing from the pool set if its entry still names a range
/// (the pool set's retirement would leave it: a fault), else stale (its
/// record outlived its entry: harmless); a slot only `new` names is extra.
/// Pool slots are only those whose bit is set: a slot `gpu_slots` holds by
/// another path's write and never in the pool set is not the pool set's
/// to name, and both indexes keep it then.
pub(super) fn compare_pool_sets(heap: &MetalHeap, ranges: &[(u64, u64)], old: &[u32], new: &[u32], totals: &mut super::metal_pure_slots::LeanTotals) {
    let new_set: HashSet<u32> = new.iter().copied().collect();
    let names = |slot: u32| {
        // SAFETY: a title slot of this heap; CPU writes hold the heaps lock, as the caller does.
        let gpu = unsafe { heap.entries.add(slot as usize).read() }.gpu_va;
        gpu != 0 && ranges.iter().any(|&(start, len)| gpu >= start && gpu - start < len)
    };
    let mut pool_old = 0;
    for &slot in old.iter().filter(|&&slot| slot < heap.count) {
        if new_set.contains(&slot) { pool_old += 1; continue; }
        if !heap.pool_marked.contains(slot) { continue; }
        pool_old += 1;
        if names(slot) { totals.index_missing += 1 } else { totals.index_stale += 1 }
    }
    let old_set: HashSet<u32> = old.iter().copied().collect();
    totals.index_extra += new.iter().filter(|slot| !old_set.contains(slot)).count() as u64;
    totals.index_checks += 1;
    totals.index_old += pool_old;
    totals.index_new += new.len() as u64;
}

/// Shadow (`VICTORY_METAL_PURE_INDEX=shadow`) of the remap re-encode's
/// question: `guest_slots`' answer `old` against the pool ranges' `new`,
/// for the slots the pool ranges hold. A slot only `old` names is missing
/// if its pool range overlaps a change (the pool ranges would leave it
/// stale), else stale (another path rewrote it since); only `new`: extra.
pub(super) fn compare_guest_sets(heap: &MetalHeap, changes: &[(u64, u64)], old: &[(u32, [u32; 2])], new: &[u32],
    totals: &mut super::metal_pure_slots::LeanTotals) {
    let new_set: HashSet<u32> = new.iter().copied().collect();
    let overlaps = |slot: u32| heap.pool_ranges.get(slot).is_some_and(|(lo, hi)| {
        changes.iter().any(|&(at, len)| lo < at.saturating_add(len) && hi > at)
    });
    let mut pool_old = 0;
    for &(slot, _) in old {
        if heap.pool_ranges.get(slot).is_none() { continue; }
        pool_old += 1;
        if new_set.contains(&slot) { continue; }
        if overlaps(slot) { totals.guest_missing += 1 } else { totals.guest_stale += 1 }
    }
    let old_set: HashSet<u32> = old.iter().map(|&(slot, _)| slot).collect();
    totals.guest_extra += new.iter().filter(|slot| !old_set.contains(slot)).count() as u64;
    totals.guest_checks += 1;
    totals.guest_old += pool_old;
    totals.guest_new += new.len() as u64;
}
static LAST_RECLAIM_SERIAL: AtomicU64 = AtomicU64::new(0);
static FORCE_RETIREMENT: AtomicBool = AtomicBool::new(false);
/// How long a title thread at the VRAM ceiling waits for the submit
/// thread's reclaim before the allocation is denied.
const CEILING_RECLAIM_WAIT: std::time::Duration = std::time::Duration::from_millis(250);

fn retired_wait_limit() -> Option<u64> {
    static LIMIT: OnceLock<Option<u64>> = OnceLock::new();
    *LIMIT.get_or_init(|| super::metal_retire::retired_wait_limit(std::env::var("VICTORY_METAL_RETIRED_WAIT_MIB").ok().as_deref()))
}

/// The retired backlog that waits for the GPU under budget (reclaim on
/// present).
fn retired_backlog_limit() -> Option<u64> {
    retired_wait_limit()
}

/// The title released texture resource `resource`: the backend, if it was
/// made, lets go of what it holds for it.
pub(crate) fn texture_released(resource: usize) {
    if let Some(Some(backend)) = BACKEND.get() {
        backend.forget_texture(resource);
        backend.heap_epoch.fetch_add(1, Ordering::Release);
    }
}

impl MetalBackend {
    pub(in crate::backend) fn add_removable_residency(&self, allocation: victory_metal::ResidencyAllocation) {
        // The residency census counts the add under this thread's cause now.
        victory_metal::credit_adds(1);
        self.pending_residency.lock().unwrap_or_else(|e| e.into_inner()).removable.push(allocation);
    }

    pub(crate) fn add_texture_residency(&self, texture: &victory_metal::texture::Texture, removable: bool) {
        if let Some(allocation) = texture.residency_allocation() {
            victory_metal::credit_adds(1);
            let mut pending = self.pending_residency.lock().unwrap_or_else(|e| e.into_inner());
            if removable {
                pending.removable.push(allocation);
            } else {
                pending.permanent.push(allocation);
            }
        }
    }

    pub(crate) fn flush_texture_residency(&self) -> usize {
        // Do not apply pending remaps here. This only publishes allocations
        // already made, serialized against other changes to the set.
        let chunks = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        let mut pending = self.pending_residency.lock().unwrap_or_else(|e| e.into_inner());
        pending.flush(chunks.residency())
    }

    /// Returns the texture copies of `ops` the encoder leaves out ([`Self::prepare_texture_writes`]).
    pub(in crate::backend) fn flush_submission_residency(&self, ops: &[&super::metal_render::MetalOp]) -> super::metal_texture_content::UnreadyCopies {
        let unready = self.prepare_texture_writes(ops);
        let bindings = super::metal_guest::bound_spans(ops);
        let mut chunks = self.chunks();
        chunks.touch_spans(bindings);
        self.pending_residency.lock().unwrap_or_else(|e| e.into_inner()).flush(chunks.residency());
        unready
    }

    pub(in crate::backend) fn has_guest_changes(&self) -> bool { self.guest_changes.load(Ordering::Acquire) }

    /// Withdraw guest snapshots before any subsequent lookup can reuse
    /// them. Heap refresh consumes these same ranges independently of the
    /// directory's remap queue (directory pages still use stable aliases).
    pub(in crate::backend) fn evict_guest_changes_locked(&self, chunks: &mut Chunks) {
        if !self.guest_changes.load(Ordering::Acquire) { return; }
        let mut pending = self.guest_remaps.lock().unwrap_or_else(|e| e.into_inner());
        if pending.queued.is_empty() { return; }
        let queued = super::metal_retire::coalesce_remaps(
            pending.queued.take(crate::free_run::xmem::Queue::Guest, super::metal_retire::coalesce_remaps));
        for &(at, len) in &queued {
            let buffers = chunks.evict_guest(at, len);
            super::metal_frame_profile::count(super::metal_frame_profile::Counter::GuestRewraps, buffers.len() as u64);
            pending.evicted.extend(buffers);
        }
        super::metal_retire::merge_remaps(&mut pending.dirty, queued);
    }

    /// The caller holds the ring lock and has drained the GPU. Direct
    /// frees may have already withdrawn their overlapping chunk wrappers.
    fn retire_title_backing(&self, at: u64, len: u64, cleanup: Option<AliasCleanup>, mut buffers: Vec<Buffer>) {
        Chunks::wait_pending_wraps(&self.chunks, at, len);
        self.clear_persistent_windows();
        let mut heaps = heaps_lock::lock(&self.heaps, HeapsSite::RetireBacking);
        let directory = self.memory.evict(at, len);
        let mut chunks = self.chunks();
        buffers.extend(chunks.evict(at, len));
        // VICTORY_METAL_DIRECT_PIN: a pin with any page in the range ends
        // whole, its slots nulled below with the pool's (by the pool set,
        // or by gpu_slots with the index off).
        let pinned = super::metal_direct_pin::take_overlapping(at, len);
        let pins_ended = !pinned.is_empty();
        super::metal_direct_pin::count(super::metal_direct_pin::Count::EndedCall, pinned.len() as u64);
        let frame = super::metal_render::three_d_frame_count();
        for pin in &pinned { super::metal_direct_pin::cool((pin.start, pin.end), frame); }
        super::metal_direct_pin::note_retiring(&pinned);
        buffers.extend(pinned.into_iter().map(|pin| pin.buffer));
        // `sole`: chunk wrappers a make shelved over the range go with it.
        buffers.extend(super::metal_direct_pin::take_shelved_overlapping(at, len));
        for buffer in directory {
            if !buffers.iter().any(|b| b.handle() == buffer.handle()) {
                buffers.push(buffer);
            }
        }
        let gpu_ranges: Vec<_> = buffers.iter().map(|b| (b.gpu_address, b.len)).collect();
        let views = self.evict_typed_locked(&gpu_ranges).into_iter().map(|(view, _)| view).collect();
        drop(chunks);
        if !buffers.is_empty() {
            self.heap_epoch.fetch_add(1, Ordering::Release);
            crate::descriptor::slot_memory_changed_range(at, len, super::metal_refresh_ahead::BumpSource::Retire);
            // Entries containing retired GPU virtual addresses must stop
            // naming those allocations even before their next slot refresh.
            let index = super::metal_pure_slots::index();
            let pool_retired = pins_ended || (index != super::metal_pure_slots::Index::Off && buffers.iter().any(Buffer::in_pool));
            for heap in heaps.heaps.values_mut() {
                // VICTORY_METAL_PURE_INDEX: the pure pass's slots naming a
                // retired pool section, found by their entries in the pool
                // set (shadow: compared with gpu_slots' answer first; on:
                // these slots have no gpu_slots record, and are nulled here).
                let pooled = if pool_retired { pool_slots_naming(heap, &gpu_ranges) } else { Vec::new() };
                if index == super::metal_pure_slots::Index::Shadow && pool_retired {
                    let old: Vec<u32> = heap.gpu_slots.affected(&gpu_ranges).into_iter().map(|(slot, _)| slot).collect();
                    let mut totals = super::metal_pure_slots::LeanTotals::default();
                    compare_pool_sets(heap, &gpu_ranges, &old, &pooled, &mut totals);
                    super::metal_pure_slots::LEAN_TOTALS.lock().unwrap_or_else(|e| e.into_inner()).add(&totals);
                }
                for &slot in &pooled {
                    heap.pool_marked.clear(slot);
                    if index.gpu_pool() {
                        // SAFETY: a title slot of this heap; the caller drained
                        // the GPU and holds the heaps lock.
                        heap.facts.mark(slot);
                        unsafe { heap.entries.add(slot as usize).write(DescriptorEntry::NULL); }
                        heap.freshness.invalidate(slot);
                        heap.evicted_slots.remove(&slot);
                        heap.slot_meta.set_tag(slot, super::metal_ordinary_flat_v5::SlotTag::Empty);
                    }
                }
                for (slot, _) in heap.gpu_slots.affected(&gpu_ranges) {
                    // SAFETY: indexed title and twin cells are in this heap.
                    // The caller drained the GPU and holds the heaps lock.
                    heap.facts.mark(slot);
                    unsafe { heap.entries.add(slot as usize).write(DescriptorEntry::NULL); }
                    heap.freshness.invalidate(slot);
                    heap.gpu_slots.update(slot, None);
                    heap.evicted_slots.remove(&slot);
                    heap.slot_meta.set_tag(slot, super::metal_ordinary_flat_v5::SlotTag::Empty);
                }
                let mut removed = HashSet::new();
                for &(start, len) in &gpu_ranges {
                    heap.memory_slots.overlapping(start, start.saturating_add(len), &mut removed);
                }
                // VICTORY_METAL_DECOMMIT_RETIRE=shadow: after the directory
                // entries below, nothing may still name a retired buffer.
                let verify = super::metal_decommit::setting() == super::metal_decommit::Decommit::Shadow;
                for slot in removed {
                    // SAFETY: these indices were published by memory_run in
                    // the directory portion of this heap, under this lock.
                    let dst = unsafe { heap.entries.add(slot as usize) };
                    let old = unsafe { dst.replace(DescriptorEntry::NULL) };
                    heap.memory_slots.remove(old.gpu_va, old.gpu_va.saturating_add(1), slot);
                }
                if verify {
                    use super::metal_decommit::{self as decommit, Count};
                    decommit::count(Count::Scanned, 1);
                    let names = |gpu: u64| gpu != 0 && gpu_ranges.iter().any(|&(start, len)| gpu >= start && gpu - start < len);
                    for slot in (0..heap.count).chain(heap.layout.twins()) {
                        // SAFETY: a slot of this heap; the caller drained the GPU and holds the heaps lock.
                        let dst = unsafe { heap.entries.add(slot as usize) };
                        if names(unsafe { dst.read() }.gpu_va) {
                            decommit::count(Count::Left, 1);
                            heap.facts.mark(slot);
                            // SAFETY: as above.
                            unsafe { dst.write(DescriptorEntry::NULL); }
                            heap.slot_meta.set_tag(slot, super::metal_ordinary_flat_v5::SlotTag::Empty);
                            heap.freshness.invalidate(slot);
                        }
                    }
                }
            }
        }
        drop(heaps);
        // A pool section's buffer is not in the allocations admission reads
        // (`allocated_without_pool`), so its release frees none of them.
        let bytes = buffers.iter().filter(|b| !b.in_pool()).map(|b| b.len).sum();
        let mut retired = self.retired_title.lock().unwrap_or_else(|e| e.into_inner());
        retired.retire(RetiredTitleBacking { buffers, views, cleanup }, bytes);
        retired.seal(super::metal_render::latest_submission());
    }

    fn reclaim_title_backing(&self) {
        // Serialize taking and destroying the batches. A concurrent direct
        // VirtualFree must not return while another thread is still removing
        // its wrappers from residency.
        let mut retired = self.retired_title.lock().unwrap_or_else(|e| e.into_inner());
        // Pins ended under the heaps lock (pressure, the forced test), behind
        // every submission so far: their slots were nulled before.
        let ended = super::metal_direct_pin::take_ended();
        let views = super::metal_pure_typed::take_parked();
        if !ended.is_empty() || !views.is_empty() {
            let bytes = ended.iter().map(|b| b.len).sum();
            retired.retire(RetiredTitleBacking { buffers: ended, views, cleanup: None }, bytes);
            retired.seal(super::metal_render::latest_submission());
        }
        let done = retired.take(super::metal_render::completed_submission());
        for RetiredTitleBacking { buffers, views, cleanup } in done {
            let mut chunks = self.chunks();
            drop(views);
            let allocations: Vec<_> = buffers.iter().map(Buffer::residency_allocation).collect();
            chunks.residency().remove(&allocations);
            drop(allocations);
            chunks.release_spans(&buffers);
            super::metal_direct_pin::released(&buffers);
            self.allocation_generation.fetch_add(1, Ordering::Release);
            drop(buffers);
            drop(chunks);
            if let Some(cleanup) = cleanup {
                cleanup();
            }
        }
    }

    /// Admission is serialized by chunks. Recording only evicts what no
    /// heap slot names, without waiting for the GPU.
    pub(in crate::backend) fn try_reclaim_wrapped_pressure(&self) -> bool {
        use victory_metal::chunks::EVICT_MIN_AGE;
        // As at the boundary: a latched slow commit breaker pauses
        // eviction, which is a residency commit.
        if victory_metal::retire::growth_blocked() { return false; }
        if self.pressure_hint.load(Ordering::Acquire) == 0 || !self.chunks().pressure_ready(super::metal_render::completed_submission(), EVICT_MIN_AGE) { return false; }
        super::metal_render::try_committed_native_boundary(|| {
            let Ok(_ring) = self.ring.try_lock() else { return false; };
            self.reclaim_wrapped_pressure(EVICT_MIN_AGE, None)
        })
    }

    /// Evict LRU wrappers unused for `min_age` completed submissions. The
    /// caller holds the submission ring. Never wait for the GPU or another
    /// heap lock here: allocation callers may hold either lock.
    ///
    /// No GPU work in flight or recorded can lose a wrapper: recorded
    /// arguments hold it (`has_other_references`), and retirement keeps it
    /// resident until the newest submission completes. Live heap slots are
    /// nulled only with the GPU idle and, at a boundary (`current`: the
    /// submission being encoded), never those it names.
    pub(in crate::backend) fn reclaim_wrapped_pressure(&self, min_age: u64, current: Option<&super::metal_retire::HeapUse>) -> bool {
        use super::metal_render::{completed_submission, latest_submission, submissions_idle};
        let completed = completed_submission();
        if super::metal_shutdown::requested() || !self.chunks().pressure_ready(completed, min_age) { return false; }
        let Some(mut state) = heaps_lock::try_lock(&self.heaps, HeapsSite::Other) else { return false; };
        let Ok(_uploads) = self.texture_uploads.try_lock() else { return false; };
        let idle = current.is_some() && submissions_idle();
        // Typed views of a wrapper are named by texture ID, which heap slot
        // indexes do not track: such wrappers wait for an idle boundary.
        let typed: Vec<(u64, u64)> = if idle { Vec::new() } else {
            self.typed.lock().unwrap_or_else(|e| e.into_inner()).keys().map(|&(gpu, bytes, _)| (gpu, bytes)).collect()
        };
        let buffers = {
            let heaps = &state.heaps;
            let mut chunks = self.chunks();
            let floor = wrapped_reclaim_floor(chunks.ceiling());
            chunks.evict_lru(completed, min_age, floor, |buffer| wrapper_evictable(heaps, &typed, idle, current, buffer))
        };
        if buffers.is_empty() { return false; }
        let ranges: Vec<_> = buffers.iter().map(|b| (b.gpu_address, b.len)).collect();
        let views = self.evict_typed_locked(&ranges).into_iter().map(|(view, _)| view).collect();
        // Slots resolved through the evicted wrappers resolve again, idle
        // or not.
        for buffer in &buffers {
            if let Some(at) = buffer.cpu_address {
                crate::descriptor::slot_memory_changed_range(at, buffer.len, super::metal_refresh_ahead::BumpSource::Pressure);
            }
        }
        if idle {
            for heap in state.heaps.values_mut() {
                for (slot, key) in heap.gpu_slots.affected(&ranges) {
                    heap.freshness.invalidate(slot);
                    heap.gpu_slots.update(slot, None);
                    heap.evicted_slots.insert(slot, key);
                    heap.slot_meta.set_tag(slot, super::metal_ordinary_flat_v5::SlotTag::Empty);
                    heap.slot_meta.set_sides(slot, super::metal_ordinary_flat_v5::SIDE_EVICT_RETRY);
                    // SAFETY: the slot belongs to the heap, GPU work has
                    // completed, and all CPU writers hold the heaps lock.
                    heap.facts.mark(slot);
                    unsafe { heap.entries.add(slot as usize).write(DescriptorEntry::NULL); }
                }
            }
            self.heap_epoch.fetch_add(1, Ordering::Release);
        }
        drop(state);
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::WrappedEvictions, buffers.len() as u64);
        let bytes = buffers.iter().map(|b| b.len).sum();
        {
            let mut retired = self.retired_title.lock().unwrap_or_else(|e| e.into_inner());
            retired.retire(RetiredTitleBacking { buffers, views, cleanup: None }, bytes);
            retired.seal(latest_submission());
        }
        self.reclaim_title_backing();
        true
    }

    /// At a submission boundary, before encoding: recompute how far residency
    /// is over the total ceiling or the wrapped budget, with headroom, and
    /// evict wrappers unused for two frames, without waiting. The GPU is
    /// drained only as a backstop: when residency stays at the total
    /// ceiling after that, and a drain lets a wrapper go.
    pub(in crate::backend) fn reclaim_wrapped_at_boundary(&self, current: &super::metal_retire::HeapUse) {
        use super::metal_render::{completed_submission, latest_submission, wait_submission};
        use super::metal_retire::ReclaimPass;
        use victory_metal::chunks::EVICT_MIN_AGE;
        if super::metal_shutdown::requested() { return; }
        // A latched slow commit breaker pauses residency changes: evicting
        // a wrapper is a residency commit into a struggling kernel, and the
        // backstop below waits for the GPU. Reclaim resumes after the cooldown.
        if victory_metal::retire::growth_blocked() {
            self.chunks().clear_refused_ranges();
            static SKIPPED: AtomicU64 = AtomicU64::new(0);
            let count = SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
            if count.is_power_of_two() {
                tracing::info!(count, "Metal: boundary wrapper reclaim skipped while the slow commit breaker is latched");
            }
            return;
        }
        // Past the host's envelope on pinned memory, wrappers go as past the
        // ceiling: unwired, the host gets its memory back.
        let limit = victory_metal::host::pin_budget(system_limit(self.recommended)).bytes;
        // Sample outside the chunks mutex. Admission uses this reading plus
        // the wrappers added since it was taken.
        let wrapped = self.wrapped_snapshot.load(Ordering::Acquire);
        let device_allocated = victory_metal::pool::allocated_without_pool(&self.device);
        let allocated = {
            let mut chunks = self.chunks();
            chunks.refresh_admission(device_allocated, wrapped);
            device_allocated.max(chunks.residency().allocated_bytes().unwrap_or(0))
        };
        // Retirement locks before chunks: read what is already retired
        // without holding them, as over_total_after_release does below.
        let retired = self.retired_title.lock().unwrap_or_else(|e| e.into_inner()).pending_bytes();
        let target = self.chunks().retarget_pressure(allocated, limit, retired);
        if target != 0 || self.persistent_windows_must_clear() {
            self.clear_persistent_windows();
        }
        static LAST_WRAPPED_RECLAIM: AtomicU64 = AtomicU64::new(0);
        super::metal_retire::reclaim_at_boundary(
            target,
            |pass| self.reclaim_wrapped_pressure(if pass == ReclaimPass::Aged { EVICT_MIN_AGE } else { 0 }, Some(current)),
            || {
                // After reclaiming: Metal read again, never a reused reading (bridge diet).
                let allocated = victory_metal::pool::allocated_without_pool_fresh(&self.device)
                    .max(self.chunks().residency().allocated_bytes().unwrap_or(0));
                let retired = self.retired_title.lock().unwrap_or_else(|e| e.into_inner()).pending_bytes();
                super::metal_retire::over_total_after_release(allocated, retired, limit)
            },
            // What the Drained pass could take once the GPU is idle: never
            // a wrapper the submission being encoded names or holds.
            || {
                let Some(state) = heaps_lock::try_lock(&self.heaps, HeapsSite::Other) else { return false; };
                let heaps = &state.heaps;
                let chunks = self.chunks();
                let floor = wrapped_reclaim_floor(chunks.ceiling());
                chunks.has_evictable(latest_submission(), 0, floor, |buffer| wrapper_evictable(heaps, &[], true, Some(current), buffer))
            },
            || self.chunks().clear_pressure(),
            || {
                let latest = latest_submission();
                if !super::metal_retire::claim_reclaim(&LAST_WRAPPED_RECLAIM, latest) { return false; }
                if latest > completed_submission() {
                    super::metal_frame_profile::count(super::metal_frame_profile::Counter::VramDrains, 1);
                    wait_submission(latest);
                }
                !super::metal_shutdown::requested()
            },
        );
    }

    /// For the direct census: the device's allocated bytes, those without
    /// the pool's heaps (what admission reads), the recommended working
    /// set and the hard limit.
    pub(in crate::backend) fn residency_headroom(&self) -> [u64; 4] {
        let chunks = self.chunks();
        let hard = *HARD_VRAM_LIMIT.get_or_init(|| victory_metal::retire::Budget::from_env().hard_limit_bytes(self.recommended));
        let total = victory_metal::bridge_diet::current_allocated_size(&self.device);
        [total, self.allocated_bytes(&chunks), self.recommended, hard]
    }

    fn allocated_bytes(&self, chunks: &Chunks) -> u64 {
        victory_metal::pool::allocated_without_pool(&self.device)
            .max(chunks.residency().allocated_bytes().unwrap_or(0))
    }

    /// Called with an encoded command buffer that is committed regardless:
    /// dropping it would lose its draws and bottom-of-pipe writes. Residency
    /// over the ceiling is reclaimed at the next boundary.
    pub(in crate::backend) fn note_commit_residency(&self) {
        static OVER: AtomicU64 = AtomicU64::new(0);
        let mut chunks = self.chunks();
        let limit = system_limit(self.recommended);
        let allocated = self.allocated_bytes(&chunks);
        if let Some(count) = super::metal_retire::note_commit_residency(allocated, limit, &OVER, |bytes| chunks.request_pressure(bytes)) {
            tracing::warn!(count, allocated_mib = allocated >> 20, total_limit_mib = limit >> 20,
                "Metal submission committed over the total residency ceiling; reclaiming at the next boundary");
        }
    }

    fn seal_title_releases(&self, wait: bool) {
        use super::metal_render::{latest_submission, wait_submission};
        reclaim_resource_frees();
        // Released title memory is taken and sealed only at a retirement
        // boundary: no uncommitted native buffer may still name it.
        let Some(aliases) = crate::queue::at_metal_retirement_boundary(crate::queue::RetirementScope::TitleMemory, || {
            RESOURCE_FREES.lock().unwrap_or_else(|e| e.into_inner()).seal(latest_submission());
            std::mem::take(&mut *RELEASED_ALIASES.lock().unwrap_or_else(|e| e.into_inner()))
        }) else {
            self.reclaim_title_backing();
            return;
        };
        if !aliases.is_empty() {
            // Directory entries are shared with the GPU, so clear them only
            // once previous commands have finished.
            let serial = latest_submission();
            if wait { wait_submission(serial); }
            if super::metal_render::completed_submission() < serial {
                RELEASED_ALIASES.lock().unwrap_or_else(|e| e.into_inner()).extend(aliases);
                if !wait { wake_title_retirement(); }
                return;
            }
            for (at, len, cleanup) in aliases {
                self.retire_title_backing(at, len, Some(cleanup), Vec::new());
            }
        }
        crate::queue::at_metal_retirement_boundary(crate::queue::RetirementScope::TitleMemory, || {
            let mut retired = self.retired_title.lock().unwrap_or_else(|e| e.into_inner());
            let mut guests = self.guest_backings.lock().unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < guests.len() {
                if guests[i].buffers.iter().any(Buffer::has_other_references) {
                    i += 1;
                } else {
                    let item = guests.swap_remove(i);
                    let bytes = item.buffers.iter().map(|b| b.len).sum();
                    retired.retire(item, bytes);
                }
            }
            // Pool heaps whose alias is gone and whose last buffer clone
            // just went: released once what was submitted so far completes.
            for memory in super::metal_pool::take_unreferenced() {
                let cleanup: AliasCleanup = Box::new(move || drop(memory));
                retired.retire(RetiredTitleBacking { buffers: Vec::new(), views: Vec::new(), cleanup: Some(cleanup) }, 0);
            }
            retired.seal(latest_submission());
        });
        self.reclaim_title_backing();
    }

    /// Whether `at..at + len` may be freed: no GPU wrapper or directory
    /// entry names it, or the GPU finished all work that could.
    pub(crate) fn release_direct_title_memory_on_submit(&self, at: u64, len: u64) -> bool {
        // CPU work left to the completion worker (events only) runs first.
        super::metal_render::wait_cpu_work_over(at, len);
        Chunks::wait_pending_wraps(&self.chunks, at, len);
        let wrapped = self.chunks().overlaps_resident(at, len) || super::metal_direct_pin::overlaps(at, len);
        let directory_overlap = !wrapped && self.memory.overlaps(at, len);
        super::metal_retire::drain_if_wrapped(wrapped, directory_overlap, || {
            let _pool = victory_metal::Pool::new();
            // The wait below covers an open buffer naming the wrapper only
            // once it is committed (before the ring lock: an encoder takes
            // it inside).
            super::metal_render::commit_open_metal();
            // A VirtualFree cannot reuse the address while any old GPU
            // wrapper remains resident. The registry already blocks
            // wrapping this range.
            let _ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            let serial = super::metal_render::latest_submission();
            super::metal_render::wait_submission(serial);
            if super::metal_render::completed_submission() < serial {
                return false;
            }
            self.retire_title_backing(at, len, None, Vec::new());
            self.reclaim_title_backing();
            true
        })
    }

    /// A submission boundary has reclaim work that needs no buffer open:
    /// guest remaps to process, or wrapper pressure to relieve.
    pub(in crate::backend) fn boundary_reclaim_wanted(&self) -> bool {
        self.guest_changes.load(Ordering::Acquire) || self.pressure_hint.load(Ordering::Acquire) != 0
            || self.changed_color_targets.pending()
    }

    pub(crate) fn retirement_pending(&self) -> bool {
        super::metal_retire::pending()
            || RESOURCE_FREES.lock().unwrap_or_else(|e| e.into_inner()).pending() != 0
            || !RELEASED_ALIASES.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            || !self.guest_backings.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            || self.retired_title.lock().unwrap_or_else(|e| e.into_inner()).pending() != 0
    }

    fn due_retirements(&self) -> Vec<super::metal_retire::Retired> {
        use super::metal_render::{completed_submission, latest_submission};
        crate::queue::at_metal_retirement_boundary(crate::queue::RetirementScope::Textures, || {
            super::metal_retire::due(latest_submission(), completed_submission(), |cached| self.invalidate_reused_textures(cached, None))
        }).unwrap_or_default()
    }

    /// The submit thread's reclaim at a present: completed retired textures
    /// and title memory, but no wrapper, whose eviction waits for an idle
    /// submit thread (`reclaim_on_submit_thread`).
    pub(crate) fn reclaim_at_present(&self) {
        let _pool = victory_metal::Pool::new();
        let _ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        self.reclaim_retired();
        super::metal_retire::PRESENT_RECLAIMS.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn reclaim_retired(&self) {
        use super::metal_render::{completed_submission, latest_submission, wait_submission};
        use super::metal_retire::{BACKSTOP_WAITS, BACKSTOP_WAIT_US, RetiredWait};
        super::metal_rt_bridge::reclaim(completed_submission());
        self.seal_title_releases(crate::queue::on_submit_thread());
        if !super::metal_retire::pending() {
            return;
        }
        let force = FORCE_RETIREMENT.swap(false, Ordering::AcqRel);
        if force {
            let latest = latest_submission();
            if super::metal_retire::claim_reclaim(&LAST_RECLAIM_SERIAL, latest) {
                wait_submission(latest);
            }
        }
        let mut done = self.due_retirements();
        if let Some((fence, bytes)) = super::metal_retire::waiting_fence()
            && fence > completed_submission()
            && let Some(why) = super::metal_retire::retired_wait(bytes, retired_backlog_limit(), || self.over_budget())
        {
            let _stage = super::metal_frame_profile::nested(super::metal_frame_profile::Stage::FenceWait);
            let _site = super::metal_fence_sites::guard(super::metal_fence_sites::Site::Reclaim);
            let started = Instant::now();
            wait_submission(fence);
            if why == RetiredWait::Backlog {
                let count = BACKSTOP_WAITS.fetch_add(1, Ordering::Relaxed) + 1;
                let us = started.elapsed().as_micros() as u64;
                BACKSTOP_WAIT_US.fetch_add(us, Ordering::Relaxed);
                if count.is_power_of_two() {
                    tracing::info!(count, retired_mib = bytes >> 20, fence, wait_us = us,
                        "Metal: retired texture backlog past its limit; waited for the GPU");
                }
            }
            done.extend(self.due_retirements());
        }
        if !done.is_empty() {
            self.release_retired(done);
        }
    }

    /// A texture allocation by a caller that holds none of the descriptor
    /// heap, texture heap or submission ring locks.
    pub(in crate::backend) fn admit_allocation(&self, bytes: u64, texture_heaps_locked: bool) -> Result<std::sync::MutexGuard<'_, ()>, super::metal_retire::Refusal> {
        self.admit_allocation_with_heaps(bytes, texture_heaps_locked, None)
    }

    /// A texture allocation may run with the descriptor heaps, the texture
    /// heaps or the submission ring already locked. A caller holding the
    /// descriptor heaps lends their views (`heaps`) so pressure can still
    /// release retired textures; past the ceiling the allocation is denied
    /// ([`Refusal::Ceiling`](super::metal_retire::Refusal::Ceiling)). While
    /// the slow commit breaker is latched it is denied at once, nothing
    /// reclaimed ([`Refusal::Breaker`](super::metal_retire::Refusal::Breaker)).
    pub(in crate::backend) fn admit_allocation_with_heaps(&self, bytes: u64, texture_heaps_locked: bool, heaps: Option<&mut HeapViews>) -> Result<std::sync::MutexGuard<'_, ()>, super::metal_retire::Refusal> {
        use super::metal_retire::Refusal;
        if super::metal_shutdown::requested() { return Err(Refusal::Ceiling); }
        let hard_limit = *HARD_VRAM_LIMIT.get_or_init(|| {
            victory_metal::retire::Budget::from_env().hard_limit_bytes(self.recommended)
        });
        let pin = victory_metal::host::pin_budget(system_limit(self.recommended));
        let total_limit = super::metal_retire::texture_total_limit(system_limit(self.recommended), pin, victory_metal::retire::growth_blocked())
            .inspect_err(|_| victory_metal::host::note_breaker_refusal("texture", bytes))?;
        let mut permit = Some(self.allocation_gate.lock().unwrap_or_else(|e| e.into_inner()));
        let last = std::cell::Cell::new((0u64, 0u64));
        let measured = std::cell::Cell::new(false);
        let measure = || {
            // The re-check after reclaiming reads Metal again (bridge diet).
            let allocated = if measured.replace(true) {
                victory_metal::pool::allocated_without_pool_fresh(&self.device)
            } else {
                victory_metal::pool::allocated_without_pool(&self.device)
            };
            let wrapped = self.wrapped_snapshot.load(Ordering::Acquire);
            last.set((allocated, wrapped));
            (allocated, wrapped)
        };
        let admitted = super::metal_retire::admit(bytes, hard_limit, total_limit, measure, || {
            // Reclamation may acquire chunks, which are acquired before
            // allocation_gate on the wrapping path.
            drop(permit.take());
            let (allocated, wrapped) = last.get();
            let excess = super::metal_retire::texture_pressure_excess(bytes, allocated, wrapped, hard_limit, total_limit);
            if recording() {
                FORCE_RETIREMENT.store(true, Ordering::Release);
                if excess != 0 { self.chunks().request_pressure(excess); }
                crate::queue::queue_metal_retirement();
                permit = Some(self.allocation_gate.lock().unwrap_or_else(|e| e.into_inner()));
                return;
            }
            if crate::queue::async_metal_submit() && !crate::queue::on_submit_thread() {
                // Reclaim, wrapper eviction included, runs on the submit
                // thread, which owns the open buffer: an open buffer may
                // name the wrappers. Wait for it (without allocation_gate,
                // which the submit thread may need), so this allocation is
                // rechecked against what it frees, unless the heaps it
                // needs are held here.
                FORCE_RETIREMENT.store(true, Ordering::Release);
                if excess != 0 {
                    self.chunks().request_pressure(excess);
                }
                // Once per submission; its own claim, so the boundary's
                // forced reclaim still waits.
                static LAST_ADMIT_RECLAIM: AtomicU64 = AtomicU64::new(0);
                if super::metal_retire::claim_reclaim(&LAST_ADMIT_RECLAIM, super::metal_render::latest_submission())
                    && (texture_heaps_locked || heaps.is_some() || !crate::queue::reclaim_on_submit_and_wait(CEILING_RECLAIM_WAIT))
                {
                    crate::queue::queue_metal_retirement();
                }
                permit = Some(self.allocation_gate.lock().unwrap_or_else(|e| e.into_inner()));
                return;
            }
            if excess != 0 {
                self.chunks().request_pressure(excess);
                self.try_reclaim_wrapped_pressure();
            }
            self.relieve_allocation_pressure(texture_heaps_locked, heaps);
            permit = Some(self.allocation_gate.lock().unwrap_or_else(|e| e.into_inner()));
        });
        if !admitted {
            if let Some(spares) = &self.spare_heaps { spares.relieve_pressure(); }
            // VICTORY_METAL_DIRECT_PIN_FOREIGN: the pins go at the next boundary.
            super::metal_direct_pin::note_admission_refused();
            let (allocated, _) = last.get();
            if pin.limit.host() && allocated.saturating_add(bytes) > pin.bytes {
                victory_metal::host::note_refusal("texture", bytes, allocated, pin);
            }
            static DENIED: AtomicU64 = AtomicU64::new(0);
            let count = DENIED.fetch_add(1, Ordering::Relaxed) + 1;
            if count.is_power_of_two() {
                let (allocated, wrapped) = last.get();
                // The limit that refused it: the non-wrapped one, or the
                // total, which leaves the rest `total - wrapped`.
                let ceiling = victory_metal::retire::Ceiling::new(total_limit, hard_limit, u64::MAX);
                let refused = ceiling.refusal(bytes, allocated, wrapped).map_or("unknown", |limit| limit.name());
                tracing::warn!(allocated_mib = allocated >> 20, wrapped_mib = wrapped >> 20,
                    nonwrapped_mib = allocated.saturating_sub(wrapped) >> 20, requested_bytes = bytes,
                    limit = refused, active_limit_mib = ceiling.nonwrapped_limit(wrapped) >> 20,
                    hard_limit_mib = ceiling.nonwrapped >> 20, total_limit_mib = total_limit >> 20, count,
                    pin_limit = pin.limit.name(), "Metal: texture allocation denied by VRAM ceiling");
            }
        }
        match permit {
            Some(permit) if admitted && !super::metal_shutdown::requested() => Ok(permit),
            _ => Err(Refusal::Ceiling),
        }
    }

    /// A spare texture heap of `bytes` may be made now: not past shutdown,
    /// while the slow commit breaker is latched, over the memory budget or
    /// near the ceiling. It never reclaims or waits; the permit is held
    /// while the heap is made.
    pub(in crate::backend) fn admit_spare_heap(&self, bytes: u64) -> Option<std::sync::MutexGuard<'_, ()>> {
        if super::metal_shutdown::requested() || super::metal_retire::reuse_pressure() || self.over_budget() {
            return None;
        }
        let hard_limit = *HARD_VRAM_LIMIT.get_or_init(|| {
            victory_metal::retire::Budget::from_env().hard_limit_bytes(self.recommended)
        });
        let pin = victory_metal::host::pin_budget(system_limit(self.recommended));
        let total_limit = super::metal_retire::texture_total_limit(system_limit(self.recommended), pin, victory_metal::retire::growth_blocked()).ok()?;
        let permit = self.allocation_gate.lock().unwrap_or_else(|e| e.into_inner());
        let allocated = victory_metal::bridge_diet::current_allocated_size(&self.device);
        let wrapped = self.wrapped_snapshot.load(Ordering::Acquire);
        // Leave room for the next spare's worth of title allocations too.
        let fits = super::metal_retire::fits(bytes.saturating_mul(2), allocated, wrapped, hard_limit, total_limit);
        fits.then_some(permit)
    }

    /// Frees what an allocation past the VRAM ceiling can: completed
    /// retired textures when the lock order allows it
    /// (`metal_retire::relieve_pressure`). `heaps`: the caller holds the
    /// descriptor heaps lock, so it is not taken again.
    pub(in crate::backend) fn relieve_allocation_pressure(&self, texture_heaps_locked: bool, heaps: Option<&mut HeapViews>) {
        if recording() {
            FORCE_RETIREMENT.store(true, Ordering::Release);
            crate::queue::queue_metal_retirement();
            return;
        }
        use super::metal_render::{completed_submission, latest_submission, wait_submission};
        let released = super::metal_retire::relieve_pressure(texture_heaps_locked, heaps, || self.ring.try_lock().ok(), || heaps_lock::try_lock(&self.heaps, HeapsSite::Other), |heaps: &mut HeapViews| {
            let latest = latest_submission();
            super::metal_retire::reclaim_pressure(&LAST_RECLAIM_SERIAL, latest, |serial| {
                if super::metal_frame_profile::enabled() && serial > completed_submission() {
                    super::metal_frame_profile::count(super::metal_frame_profile::Counter::VramDrains, 1);
                }
                wait_submission(serial);
            }, || {
                // Sealed at a retirement boundary (an open buffer is
                // committed first), behind the newest submission.
                let done = crate::queue::at_metal_retirement_boundary(crate::queue::RetirementScope::Textures, || {
                    super::metal_retire::due(latest_submission(), completed_submission(), |cached| self.invalidate_reused_textures(cached, Some(&mut *heaps)))
                }).unwrap_or_default();
                if !done.is_empty() {
                    self.release_retired_with_heaps(done, Some(heaps), false);
                }
            });
        });
        if !released {
            // The next submission boundary can reclaim safely, even
            // when less than the usual 64 MiB is waiting.
            FORCE_RETIREMENT.store(true, Ordering::Release);
        }
    }

    fn over_budget(&self) -> bool {
        static BUDGET: OnceLock<victory_metal::retire::Budget> = OnceLock::new();
        let budget = BUDGET.get_or_init(victory_metal::retire::Budget::from_env);
        let allocated = victory_metal::pool::allocated_without_pool(&self.device);
        let wrapped = self.wrapped_snapshot.load(Ordering::Acquire);
        let over = allocated > system_limit(self.recommended) || budget.over(allocated.saturating_sub(wrapped));
        if over {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(
                allocated_mib = allocated >> 20,
                nonwrapped_mib = allocated.saturating_sub(wrapped) >> 20,
                wrapped_mib = wrapped >> 20,
                budget_mib = budget.bytes().unwrap_or(0) >> 20,
                total_limit_mib = system_limit(self.recommended) >> 20,
                "Metal: past the memory budget; submissions wait for the GPU to free released textures"
            ));
        }
        over
    }

    /// Cached placed allocations retain their Metal IDs, but the next title
    /// texture must resolve its own views and upload its own content.
    fn invalidate_reused_textures(&self, cached: &[super::metal_retire::Retired], heaps: Option<&mut HeapViews>) {
        let mut ids = HashSet::new();
        {
            let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
            for retired in cached {
                ids.insert(retired.id);
                for allocation in &retired.allocations {
                    ids.extend(views.values(allocation.handle()).map(|(_, id)| *id));
                }
            }
        }
        ids.remove(&0);
        let invalidate = |encoded: &mut HeapViews| {
            self.heap_epoch.fetch_add(1, Ordering::Release);
            encoded.invalidate(&ids, &HashSet::new());
        };
        if let Some(heaps) = heaps {
            invalidate(heaps);
        } else {
            invalidate(&mut heaps_lock::lock(&self.heaps, HeapsSite::Other).encoded);
        }
    }

    /// Takes `done`, their views and the descriptor entries cached for
    /// them out of every cache, then out of the residency set (committed),
    /// and releases them.
    fn release_retired(&self, done: Vec<super::metal_retire::Retired>) {
        self.release_retired_with_heaps(done, None, false);
    }

    /// Admission may already hold the descriptor heap lock. Completed cached
    /// textures had their descriptor entries invalidated before entering the
    /// reuse cache, so they can be released without reacquiring that lock.
    pub(in crate::backend) fn evict_texture_reuse(&self) {
        let done = super::metal_retire::drain_reuse();
        if !done.is_empty() {
            self.release_retired_with_heaps(done, None, true);
        }
    }

    fn release_retired_with_heaps(&self, mut done: Vec<super::metal_retire::Retired>, heaps: Option<&mut HeapViews>, cached_only: bool) {
        let mut allocations = Vec::new();
        let mut ids = HashSet::new();
        {
            let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
            for retired in &done {
                ids.insert(retired.id);
                for allocation in &retired.allocations {
                    for (view, id) in views.take(allocation.handle()) {
                        ids.insert(id);
                        allocations.push(view);
                    }
                }
            }
        }
        let views = allocations.len();
        let textures = done.len();
        let roots: Vec<_> = done.iter().flat_map(|retired| &retired.allocations)
            .filter_map(victory_metal::texture::Texture::residency_allocation).collect();
        ids.remove(&0);
        if !cached_only && !ids.is_empty() {
            // A cached entry would hand a freed texture's ID to the next
            // slot written with that record.
            let retain = |encoded: &mut HeapViews| {
                self.heap_epoch.fetch_add(1, Ordering::Release);
                encoded.invalidate(&ids, &HashSet::new());
            };
            if let Some(heaps) = heaps {
                retain(heaps);
            } else {
                retain(&mut heaps_lock::lock(&self.heaps, HeapsSite::Other).encoded);
            }
        }
        if !roots.is_empty() {
            let chunks = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
            let mut pending = self.pending_residency.lock().unwrap_or_else(|e| e.into_inner());
            chunks.residency().remove_with_pending(&roots, &mut pending.removable);
        }
        // Out of the set: these were the last holds.
        drop(allocations);
        drop(roots);
        let heap_refs: Vec<_> = done.iter_mut().filter_map(|retired| retired.heap_ref.take().map(|r| (r, retired.pruned))).collect();
        // Publish reclaimed space to the allocator only after dropping the
        // texture roots, without an allocation racing between those steps.
        let texture_heaps = (!heap_refs.is_empty())
            .then(|| self.texture_heaps.lock().unwrap_or_else(|e| e.into_inner()));
        drop(done);
        if let Some(mut texture_heaps) = texture_heaps {
            let pressure = cached_only || super::metal_retire::reuse_pressure() || self.over_budget();
            let empty: Vec<_> = heap_refs.into_iter().filter_map(|(reference, pruned)| {
                let size = reference.size();
                let heap = texture_heaps.release_ref(reference, pressure);
                // A pruned texture's space goes back to its heap; the heap
                // itself only once its last texture goes (and no other
                // empty one of its class is kept warm).
                if pruned && let Some(capacity) = super::metal_texture_heap::heap_capacity(size) {
                    super::metal_refresh_prune::note_released(size, capacity, heap.is_some());
                }
                heap
            }).collect();
            drop(texture_heaps);
            if pressure && let Some(spares) = &self.spare_heaps { spares.relieve_pressure(); }
            // A spare heap leaves its own set on the spare thread when dropped.
            let heaps: Vec<_> = empty.iter().filter(|heap| !heap.spare())
                .map(super::metal_texture_heap::PooledHeap::allocation).collect();
            if !heaps.is_empty() {
                let chunks = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
                let mut pending = self.pending_residency.lock().unwrap_or_else(|e| e.into_inner());
                chunks.residency().remove_with_pending(&heaps, &mut pending.removable);
            }
        }
        self.heap_epoch.fetch_add(1, Ordering::Release);
        self.allocation_generation.fetch_add(1, Ordering::Release);
        static RELEASED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let before = RELEASED.fetch_add(textures as u64, std::sync::atomic::Ordering::Relaxed);
        if (before + textures as u64).ilog2() > before.checked_ilog2().unwrap_or(0) || before == 0 {
            let (stats, pending, pending_bytes) = super::metal_retire::stats();
            tracing::info!(
                textures, views, released = stats.released, released_mib = stats.released_bytes >> 20,
                pending, pending_mib = pending_bytes >> 20,
                "Metal: released textures let go of after the GPU finished with them"
            );
        }
    }
}
