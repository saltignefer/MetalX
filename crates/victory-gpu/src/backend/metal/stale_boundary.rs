//! #5918 `VICTORY_METAL_STALE_SLOTS` at the submission boundary: feeds the
//! plan's ordinary slots to `metal_stale_slots::Run` (verdicts, catch-up
//! condition, clears; host-tested there), refreshes what it hands back,
//! makes the shadow comparison and writes the census.
use super::*;
use super::super::metal_stale_slots::{self as stale, Mode as StaleMode, Run, Token};

/// One boundary's lever state, under `HeapsGuard`.
pub(super) struct StaleRun {
    run: Run,
    /// `shadow`: the clean slots' entries before the refresh.
    before: Vec<(usize, u32, [u32; 2], Option<DescriptorEntry>)>,
}

impl StaleRun {
    /// The skip list for `SkipClean` (`Run::skips`).
    pub(super) fn skips(run: Option<&Self>, positional: bool) -> Option<&[bool]> {
        run.and_then(|run| run.run.skips(positional))
    }

    pub(super) fn note_bypass(run: Option<&mut Self>) {
        if let Some(run) = run {
            run.run.note_bypass();
        }
    }
}

/// `MetalHeaps` as `Run` asks them.
struct BoundaryHeaps<'a> {
    state: &'a MetalHeaps,
    epoch: &'a AtomicU64,
}

impl stale::Heaps for BoundaryHeaps<'_> {
    fn tables(&self, each: &mut dyn FnMut(usize, &stale::StaleSlots)) {
        for (&ptr, heap) in &self.state.heaps {
            if let Some(table) = heap.freshness.stale_slots() {
                each(ptr, table);
            }
        }
    }

    fn with_slot<R>(&self, heap: usize, index: u32, f: impl FnOnce(&stale::StaleSlots, &dyn stale::StampRev) -> R) -> Option<R> {
        let heap = self.state.heaps.get(&heap)?;
        if index >= heap.count { return None; }
        let table = heap.freshness.stale_slots()?;
        Some(f(table, &stale::Stamps { stamp: |index| heap.freshness.stamp(index), epoch: self.epoch }))
    }
}

fn token_now(epoch: &AtomicU64) -> Token {
    let memory = crate::descriptor::SlotMemory::now();
    Token { epoch: epoch.load(Ordering::Acquire), memory: [memory.title, memory.wrappers] }
}

fn named(plan: &super::metal_submit_plan::BoundarySlots) -> impl Iterator<Item = (usize, u32, Option<[u32; 2]>)> + '_ {
    plan.ordinary().map(|slot| (slot.heap, slot.index, crate::descriptor::record_key(slot.handle)))
}

impl MetalBackend {
    fn boundary_heaps<'a>(&'a self, state: &'a MetalHeaps) -> BoundaryHeaps<'a> {
        BoundaryHeaps { state, epoch: &self.heap_epoch }
    }

    /// Before the deferred refresh, after the remap, alias and eviction
    /// phases. `None` with the lever off.
    pub(super) fn stale_slots_begin(&self, plan: &super::metal_submit_plan::BoundarySlots, state: &MetalHeaps) -> Option<StaleRun> {
        let mode = stale::mode();
        if mode == StaleMode::Off { return None; }
        let mut before = Vec::new();
        let run = Run::begin(mode, &self.boundary_heaps(state), token_now(&self.heap_epoch), named(plan), |ptr, index, key| {
            if mode == StaleMode::Shadow
                && let (Some(key), Some(heap)) = (key, state.heaps.get(&ptr))
            {
                before.push((ptr, index, key, entry_now(heap, index)));
            }
        });
        Some(StaleRun { run, before })
    }

    /// `1`, after the refresh: the slots `Run::catch_up` hands back are
    /// refreshed now, as the base would have found their stamps missing.
    pub(super) fn stale_slots_catch_up<'a>(&'a self, run: Option<&mut StaleRun>, plan: &super::metal_submit_plan::BoundarySlots,
        state: &mut MetalHeaps, uploads: &mut Option<super::metal_texture::TextureUploads<'a>>,
        publish: &mut Vec<(usize, u32, SlotPublication)>) {
        let Some(run) = run else { return };
        let left: Vec<SlotRequest> = run.run.catch_up(&self.boundary_heaps(state), token_now(&self.heap_epoch), plan.ordinary())
            .into_iter()
            .map(|slot| (crate::descriptor::heap(slot.heap as crate::object::This), slot.index, slot.handle))
            .collect();
        if left.is_empty() { return; }
        self.refresh_slots_locked(left.into_iter().map(|request| (request, None)), None, state, uploads, None,
            super::metal_refresh_ahead::Role::Submit, None, false, None, |heap, index, publication| {
                if let Some(publication) = publication { publish.push((heap, index, publication)); }
            });
    }

    /// After every write and publication of the boundary: the shadow
    /// comparison, then the clears (`Run::settle_all`), and the census.
    pub(super) fn stale_slots_finish(&self, run: Option<StaleRun>, plan: &super::metal_submit_plan::BoundarySlots, state: &MetalHeaps) {
        use super::metal_frame_profile::{self as frame_profile, Counter};
        let Some(StaleRun { mut run, before }) = run else { return };
        let now = token_now(&self.heap_epoch);
        for (ptr, index, key, was) in before {
            let Some(heap) = state.heaps.get(&ptr) else { continue };
            let moved = heap.freshness.stale_slots().is_none_or(|table| table.token_moved(now));
            let after = entry_now(heap, index);
            if !moved && after != was {
                run.census.shadow_mismatch += 1;
                stale::shadow_mismatch(ptr, index, key, was, after);
            }
        }
        run.settle_all(&self.boundary_heaps(state), named(plan));
        let c = run.census;
        for (counter, n) in [
            (Counter::StaleSlotsNamed, c.named),
            (Counter::StaleSlotsStale, c.stale),
            (Counter::StaleSlotsSkipped, c.skipped),
            (Counter::StaleSlotsShadowMismatch, c.shadow_mismatch),
            (Counter::StaleSlotsCleared, c.cleared),
            (Counter::StaleSlotsUnscoped, c.unscoped),
            (Counter::StaleSlotsEraMoves, c.era_moves),
            (Counter::StaleSlotsRevCaught, c.rev_caught),
            (Counter::StaleSlotsCatchUp, c.catch_up),
            (Counter::StaleSlotsBypass, c.bypass),
        ] {
            frame_profile::count(counter, n);
        }
    }
}
