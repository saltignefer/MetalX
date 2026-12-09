//! The Metal side of `VICTORY_METAL_PREPARE_ORDINARY`
//! ([`super::super::metal_prepare_ordinary`] has the model and its tests):
//! the helper's descriptions of a list's ordinary rest slots, and their
//! lookup, hit-only bind, specialized write and shadow comparison at the
//! boundary.

use std::sync::{Arc, OnceLock};

use victory_metal::Buffer;
use victory_metal::ir::DescriptorEntry;

use super::super::metal_pending_fast::SlotSnapshot;
use super::super::metal_prepare_ordinary::{self as prep, Builder, Count, Found, Recipe, Refusal, Seen, Skip};
use super::{
    DESCRIPTOR_HOLES, FAST_WINDOWS, HeapViews, MetalBackend, MetalHeap, ResolvedSlot, SlotGuest, SlotRecord, SlotRequest,
    SlotWrite, finish_min_lod, snapshot_slot, write_live_entry,
};
use crate::descriptor::SlotScope;

fn words(entry: DescriptorEntry) -> [u64; 3] {
    [entry.gpu_va, entry.texture_view_id, entry.metadata]
}

/// The view-table words `write_slot` leaves for `recipe` (`None` without tables).
fn expected_tables(heap: &MetalHeap, index: u32, recipe: &Recipe) -> Option<(u64, u32, u32)> {
    heap.tables.as_ref().map(|tables| tables.tables.expected(index, recipe.table.0, recipe.table.1, 0.0))
}

impl MetalBackend {
    /// On the `metal-refresh-ahead` thread after it let the heaps lock go,
    /// or on the describe worker (B-thread): describes the pure pass's rest
    /// slots of list `job` into `builder`. Only what the pass handed over
    /// is read: the record key it read under the heaps lock, and the view
    /// and facts under the views lock through that record. Neither the
    /// handle nor the heap is read here (a source carries the heap's
    /// address only): a placed heap's bytes are the title's and may be
    /// unmapped by now. A slot handed over without a record is skipped.
    /// False once the submit thread has taken the list (nothing left to
    /// save) or the batch is full.
    pub(super) fn describe_rest(job: u64, rest: Rest, builder: &mut Builder) -> bool {
        use super::super::metal_refresh_ahead as ahead;
        if ahead::taken(job) { return false; }
        let clamp = crate::descriptor::raw_view::clamp_enabled();
        let typed = ahead::refresh_fast() && prep::mode() == prep::Mode::On;
        for (source, record) in rest {
            let Some(record) = record else { continue };
            let Some(key) = record.key.filter(|&key| crate::descriptor::record_is_live(key)) else { continue };
            // A record that died since: nothing to describe.
            let Some(((view, sampled), facts)) = record.resolved() else { continue };
            let described = if typed {
                prep::project_for(view, facts.buffer, *sampled, facts.table, clamp, true)
            } else {
                prep::project(view, facts.buffer, *sampled, facts.table, clamp)
            };
            if !builder.add(source, key, described) { return false; }
        }
        true
    }

    /// At a boundary miss: the description for exactly this source and
    /// live record, unless the slot is the pure pass's or pins are on.
    pub(super) fn prepared_recipe(&self, batch: &prep::PreparedBatch, heap: &crate::descriptor::Heap, index: u32, handle: u64,
        key: [u32; 2]) -> Option<Recipe> {
        let source = (std::ptr::from_ref(heap) as usize, index, handle);
        let recipe = match batch.lookup(source, key) {
            Found::Recipe(recipe) => recipe,
            Found::Absent => return none(Count::Unmatched),
            Found::KeyChanged => return none(Count::KeyChanged),
            Found::Refused(Refusal::Typed) => return none(Count::Typed),
            Found::Refused(_) => return none(Count::Refused),
        };
        Self::check_recipe(heap, index, key, recipe)
    }

    /// Reuse the pure pass's already-decoded remainder when the helper did
    /// not prepare this exact source. No additional view lookup on a miss.
    pub(super) fn prepared_from_record(heap: &crate::descriptor::Heap, index: u32, key: [u32; 2], record: &SlotRecord)
        -> Option<Recipe> {
        if record.key != Some(key) { return None; }
        record.cached()??;
        let ((view, sampled), facts) = record.resolved()?;
        let recipe = prep::project_for(view, facts.buffer, *sampled, facts.table,
            crate::descriptor::raw_view::clamp_enabled(), true).ok()?;
        Self::check_recipe(heap, index, key, recipe)
    }

    fn check_recipe(heap: &crate::descriptor::Heap, index: u32, key: [u32; 2], recipe: Recipe) -> Option<Recipe> {
        if !crate::descriptor::record_is_live(key) { return none(Count::KeyChanged); }
        if heap.metal_slots.get().and_then(|cache| cache.stamp(index)).is_some_and(crate::descriptor::SlotStampRef::is_pool) {
            return none(Count::PureOwned);
        }
        if super::super::metal_direct_pin::setting() != super::super::metal_direct_pin::Pin::Off {
            return none(Count::Pinned);
        }
        prep::count(Count::Matched, 1);
        Some(recipe)
    }

    /// The hit-only part of `descriptor_window`: the hole check, then this
    /// boundary's fast window over a Direct, non-pool, non-guest wrapper,
    /// with the title memory generation unchanged across the lookup. Records
    /// the same remap range and window scope (`SlotGuest::fast_hit`).
    /// `Err`: the full path resolves it.
    pub(super) fn descriptor_window_hit(va: u64, bytes: u64, guest: &mut SlotGuest) -> Result<(Buffer, u64), Count> {
        let generation = super::super::title_memory::title_memory_generation();
        if DESCRIPTOR_HOLES.with_borrow(|holes| holes.contains(va, bytes, generation)) { return Err(Count::Nonresident); }
        if !FAST_WINDOWS.with_borrow(Option::is_some) { return Err(Count::Nonresident); }
        let hit = match Self::fast_window_if(va, bytes, |hit| hit.direct && !hit.buffer.in_pool() && !hit.buffer.guest) {
            Ok(hit) => hit,
            Err(refused) => return Err(if refused { Count::Unstable } else { Count::Nonresident }),
        };
        if super::super::title_memory::title_memory_generation() != generation { return Err(Count::Unstable); }
        Ok(guest.fast_hit(va, bytes, hit))
    }

    /// `VICTORY_METAL_PREPARE_ORDINARY=1`: binds `recipe` by the hit-only
    /// path and writes it, through the specialized transition when
    /// [`prep::admit`] proves it ([`prep::check`], or [`prep::check_absolute`]
    /// with B-apply), else through the full writer with the bound resolution. `None`: not bound; the
    /// caller's full path runs as without the description.
    pub(super) fn write_prepared(&self, heap: &mut MetalHeap, encoded: &mut HeapViews, index: u32, key: [u32; 2], recipe: Recipe)
        -> Option<SlotWrite> {
        use super::super::metal_frame_profile::{self as frame_profile, DeferredSub};
        // A key encoded as a texture view this boundary: the full path's.
        if encoded.records.contains_key(&key) { return none(Count::Unstable); }
        let mut guest = SlotGuest { scope: Some(SlotScope::Global), ..SlotGuest::default() };
        let (buffer, offset) = match Self::descriptor_window_hit(recipe.va, recipe.bytes, &mut guest) {
            Ok(bound) => bound,
            Err(why) => return none(why),
        };
        let gpu = buffer.gpu_address + offset;
        if gpu == 0 { return none(Count::Unstable); }
        // A typed request may reuse only the canonical typed map's exact
        // (GPU address, length, format). Creation/refusal stays with the
        // full writer, including its diagnostics and retry handling.
        // W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4`): consult submit-thread
        // TypedMirror before locking `self.typed`.
        let entry = if let Some(format) = recipe.format {
            let Some(entry) = self.typed_existing_fast((gpu, recipe.bytes, format)) else {
                return none(Count::Typed);
            };
            entry
        } else {
            DescriptorEntry::buffer(gpu, recipe.bytes)
        };
        drop(buffer);
        // The diagnostic effects of the canonical encode, once. Its typed
        // bind runs after the Slot site's entry_named call returns.
        if recipe.uav {
            super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(recipe.va, Some(recipe.bytes), gpu);
        }
        {
            use super::super::metal_dual_name::{Site, at, note_resolved};
            if recipe.format.is_some() {
                note_resolved(recipe.va, recipe.bytes, gpu);
            } else {
                at(Site::Slot, recipe.uav, || note_resolved(recipe.va, recipe.bytes, gpu));
            }
        }
        if recipe.cut {
            super::super::metal_picture::count(super::super::metal_picture::Count::BufferViewCut, 1);
        }
        // W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4=1`): skip 10-table
        // `snapshot_slot` + `prep::admit` for clean Direct plain / typed writes.
        if super::super::metal_ordinary_fast_v4::on()
            && let Some(write) = self.write_direct_or_typed_fast(
                heap, encoded, index, key, entry, recipe.guest_range(), recipe.table,
                guest.scope.unwrap_or(SlotScope::Global),
            )
        {
            prep::count(Count::Committed, 1);
            return Some(write);
        }
        let before = snapshot_slot(heap, index);
        let write = prep::Write { key, entry: words(entry), guest_range: recipe.guest_range(), tables: expected_tables(heap, index, &recipe) };
        let checked = prep::admit(&before, &write);
        if let Ok(plan) = checked && plan.changed {
            prep::count(Count::EligibleChanged, 1);
            prep::count(Count::Committed, 1);
            let scope = guest.scope.unwrap_or(SlotScope::Global);
            let _bookkeeping = frame_profile::sub(DeferredSub::Bookkeeping);
            heap.freshness.invalidate(index);
            if super::super::metal_same_entry::mode() != super::super::metal_same_entry::Mode::Off {
                super::super::metal_same_entry::note_skip(super::super::metal_same_entry::Skip::Changed);
            }
            prep::apply(&mut prep::Tables {
                guest_slots: &mut heap.guest_slots,
                gpu_slots: &mut heap.gpu_slots,
                pool_ranges: &mut heap.pool_ranges,
            }, index, &plan);
            if let Some(tables) = &mut heap.tables { tables.tables.set(index, recipe.table.0, recipe.table.1); }
            finish_min_lod(heap, index, entry, false);
            drop(_bookkeeping);
            let _entry = frame_profile::sub(DeferredSub::EntryWrite);
            // SAFETY: `index` is a title slot in the shared allocation (the
            // snapshot read it) and the heaps lock serializes CPU writes. The
            // old entry (null, plain or typed buffer) may be read by the GPU:
            // the live write never shows an address with other bounds, and
            // over a null entry it leaves the bytes a plain store leaves.
            heap.facts.mark(index);
            unsafe { write_live_entry(heap.entries.add(index as usize), entry) };
            if heap.slot_meta.is_enabled() {
                heap.slot_meta.set(
                    index,
                    super::super::metal_ordinary_flat_v5::SlotTag::from_entry_words(Self::entry_words(entry)),
                    0,
                );
            }
            return Some(SlotWrite { entry, missing: None, guest_miss: Default::default(), scope, entry_written: true });
        }
        match checked {
            Ok(_) => prep::count(Count::EligibleSame, 1),
            Err(Skip::NotPlain | Skip::OldState) => {
                prep::count(Count::DirtyOld, 1);
                prep::count(prep::dirty_reason(&before, &write), 1);
            }
        }
        prep::count(Count::FullWriter, 1);
        if let Some(tables) = &mut heap.tables { tables.tables.set(index, recipe.table.0, recipe.table.1); }
        let resolved = ResolvedSlot {
            key: Some(key), entry, sampled_address: None, missing: None, provisional: None, provisional_token: None,
            denied: false, shown_nothing: None, guest,
        };
        Some(self.finish_write_record(heap, encoded, index, resolved, true, false).0)
    }
}

fn none<T>(why: Count) -> Option<T> {
    prep::count(why, 1);
    None
}

/// `VICTORY_METAL_PREPARE_ORDINARY=shadow`: the one ordinary write of a
/// matched miss left `write`; `before` is the slot copied before it and
/// `seen` how its window lookup answered. Only a clean fast hit is what
/// `1` would bind; for it, the prediction from `recipe` (with the GPU
/// address the writer bound) must equal the state the writer left, and
/// its scope must be the window over the description.
#[allow(clippy::too_many_arguments)]
pub(super) fn shadow(heap: &MetalHeap, heap_ptr: usize, index: u32, key: [u32; 2], recipe: &Recipe, before: &SlotSnapshot, seen: Seen,
    write: &SlotWrite) {
    if let Some(why) = prep::seen_miss(seen) {
        prep::count(why, 1);
        return;
    }
    if write.missing.is_some() || write.entry.gpu_va == 0 || write.guest_miss.contended {
        prep::count(Count::Unstable, 1);
        return;
    }
    let entry = DescriptorEntry::buffer(write.entry.gpu_va, recipe.bytes);
    let predicted = prep::Write { key, entry: words(entry), guest_range: recipe.guest_range(), tables: expected_tables(heap, index, recipe) };
    match prep::admit(before, &predicted) {
        Err(_) => {
            prep::count(Count::DirtyOld, 1);
            prep::count(prep::dirty_reason(before, &predicted), 1);
        }
        Ok(plan) => {
            prep::count(if plan.changed { Count::EligibleChanged } else { Count::EligibleSame }, 1);
            let end = recipe.va + recipe.bytes;
            let scope_ok = matches!(write.scope, SlotScope::Range(at, len, _) if at <= recipe.va && end <= at.saturating_add(len));
            prep::compare(heap_ptr, index, &prep::predict(before, &plan), &snapshot_slot(heap, index), scope_ok);
        }
    }
}

/// A batch's rest as handed over: each slot's source (heap address, slot,
/// full handle) and the record the pure pass read under the heaps lock.
/// No heap reference: the describer never reads a heap.
pub(super) type Rest = Vec<(prep::Source, Option<SlotRecord>)>;

/// The pure pass's rest as [`Rest`].
fn sources(rest: Vec<(SlotRequest, Option<SlotRecord>)>) -> Rest {
    rest.into_iter().map(|((heap, index, handle), record)| ((std::ptr::from_ref(heap) as usize, index, handle), record)).collect()
}

/// B-thread's describe worker, started on first use (`None`: it did not
/// start; the helper then describes inline). Never dropped: it ends at an
/// idle tick after shutdown was requested.
fn describe_worker() -> Option<&'static prep::DescribeWorker<Rest>> {
    static WORKER: OnceLock<Option<prep::DescribeWorker<Rest>>> = OnceLock::new();
    WORKER.get_or_init(|| {
        prep::DescribeWorker::<Rest>::start("metal-describe-rest", MetalBackend::describe_rest, super::super::metal_shutdown::requested)
            .inspect_err(|error| tracing::warn!(%error, "Metal: describe worker did not start: the helper describes inline"))
            .ok()
    }).as_ref()
}

/// How the refresh-ahead helper describes one list's rest
/// (`VICTORY_METAL_PREPARE_ORDINARY`).
pub(super) enum Describer<'a> {
    /// Between its pool batches, into its own batch (as at 78a1edca).
    Inline { builder: Builder, cell: &'a prep::Cell, describing: bool },
    /// B-thread: each batch's rest goes to the describe worker.
    Worker { worker: &'static prep::DescribeWorker<Rest>, cell: &'a prep::Cell, sent: bool, describing: bool },
}

impl<'a> Describer<'a> {
    pub(super) fn new(cell: &'a prep::Cell) -> Self {
        match prep::v2().thread.then(describe_worker).flatten() {
            Some(worker) => Self::Worker { worker, cell, sent: false, describing: true },
            None => Self::Inline { builder: Builder::default(), cell, describing: true },
        }
    }

    /// Whether the pure pass should capture the rest's records (`capture_rest`).
    pub(super) fn describing(&self) -> bool {
        match self {
            Self::Inline { describing, .. } => *describing,
            Self::Worker { describing, cell, .. } => *describing &&
                (!super::super::metal_refresh_ahead::refresh_fast() || cell.get().is_none()),
        }
    }

    /// After a batch let the heaps lock go: its rest. Never waits.
    pub(super) fn rest(&mut self, job: u64, rest: Vec<(SlotRequest, Option<SlotRecord>)>) {
        let fast = super::super::metal_refresh_ahead::refresh_fast();
        if fast && (rest.is_empty() || !self.describing()) { return; }
        match self {
            Self::Inline { builder, describing, .. } => {
                if *describing { *describing = MetalBackend::describe_rest(job, sources(rest), builder); }
            }
            Self::Worker { worker, cell, sent, describing } => {
                if !*describing { return; }
                if super::super::metal_refresh_ahead::taken(job) {
                    *describing = false;
                    return;
                }
                worker.offer(prep::Part { job, rest: sources(rest), cell: Arc::clone(*cell), last: false });
                *sent = true;
            }
        }
    }

    /// The helper is done with list `job`: the batch is published (inline:
    /// here, unless empty; worker: after the last part).
    pub(super) fn finish(self, job: u64) {
        match self {
            Self::Inline { builder, cell, .. } => {
                // An empty batch is not published: the boundary counts the list late.
                if !builder.is_empty() { builder.publish(cell); }
            }
            Self::Worker { worker, cell, sent, .. } => {
                if sent && (!super::super::metal_refresh_ahead::refresh_fast() || cell.get().is_none()) {
                    worker.offer(prep::Part { job, rest: Vec::new(), cell: Arc::clone(cell), last: true });
                }
            }
        }
    }
}
