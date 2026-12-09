//! W12-238 `VICTORY_METAL_LOCKFREE_HEAP_WT`: the parts of the lock-free
//! carry (`metal_lockfree_heap_wt`) that read a [`MetalHeap`]: a cell's
//! refill, the hold's drain, the shadow comparison and the title thread's
//! carry batch.
use std::sync::Arc;

use super::super::metal_lockfree_facts as facts;
use super::super::metal_lockfree_heap_wt::{self as wt, Held, Mode, Stat, Verdict};
use super::super::metal_record_prep2 as prep2;
use super::{MetalHeap, MetalHeaps, MetalSlotCache};
use crate::descriptor::{SlotMemory, SlotScope};

/// What the locked carry reads of slot `index` (below `memory_base`), with
/// the heaps lock held.
pub(super) fn held_locked(heap: &MetalHeap, index: u32) -> Held {
    // SAFETY: below `memory_base`, inside the allocation; heap writes hold
    // the same lock.
    let entry = unsafe { heap.entries.add(index as usize).read() };
    Held {
        entry: [entry.gpu_va, entry.texture_view_id, entry.metadata],
        range: heap.pool_ranges.get(index),
        key: heap.pool_ranges.key(index),
        pool_marked: heap.pool_marked.contains(index),
        table: heap.tables.as_ref().map(|tables| tables.tables.get(index)),
    }
}

/// The write-through table of a new heap (`slots`: its cells), with the
/// switch on.
pub(super) fn table_for(slots: u32) -> Option<Arc<wt::WtTable>> {
    (wt::mode() != Mode::Off).then(|| Arc::new(wt::WtTable::new(slots)))
}

/// The start of a heaps hold (`heaps_lock::HeapsGuard`), the mutex held:
/// with `1`, the gate closed (every title window gone) and every carried
/// slot drained.
pub(super) fn begin_hold(state: &mut MetalHeaps) {
    if wt::mode() != Mode::On { return; }
    if wt::GATE.close() != 0 { wt::count(Stat::GateWaits, 1); }
    if !wt::take_any_dirty() { return; }
    for heap in state.heaps.values_mut() {
        let Some(table) = heap.facts.wt().cloned() else { continue };
        let drained = table.drain(|index, cell| drain_slot(heap, index, cell));
        wt::count(Stat::Drained, drained);
    }
}

/// The end of a heaps hold, after the refill (the mutex still held).
pub(super) fn end_hold() {
    if wt::mode() == Mode::On {
        wt::GATE.open();
    }
}

/// One carried slot at a hold's start: the heap must still hold what its
/// cell held (no hold ran since the carry); its pool record key becomes
/// the carried record's, as the locked carry's `pure_write` leaves it.
fn drain_slot(heap: &mut MetalHeap, index: u32, cell: Held) {
    let real = wt::kept(held_locked(heap, index));
    wt::count(Stat::Checked, 1);
    let (Some(key), Some(range)) = (cell.key, cell.range) else { return };
    if (Held { key: real.key, ..cell }) != real {
        wt::mismatch(|| format!("drain slot={index} cell={cell:?} heap={real:?}"));
        heap.freshness.invalidate_if_published(index);
        heap.facts.mark(index);
        return;
    }
    if real.key != Some(key) {
        heap.pool_ranges.replace_key(index, range, key);
    }
}

/// The refill of a hold's marked cells (`MetalHeap::close_facts`).
pub(super) fn close(heap: &MetalHeap) {
    if let Some(table) = heap.facts.wt()
        && table.is_open()
    {
        let refilled = table.close(|index| held_locked(heap, index));
        wt::count(Stat::Refilled, refilled);
    }
}

fn answer_of(answer: &prep2::Prepared) -> wt::Answer {
    wt::Answer {
        key: answer.key, entry: answer.entry, va: answer.va, bytes: answer.bytes,
        table: answer.table, sampled: answer.sampled.is_some(),
    }
}

/// `shadow`, in the locked carry (heaps lock held, before it writes slot
/// `index`): the cell against the heap, and the lock-free verdict against
/// the locked one (`carried`: whether the locked carry takes the slot).
pub(super) fn shadow_compare(heap: &MetalHeap, index: u32, answer: &prep2::Prepared, carried: bool) {
    if wt::mode() != Mode::Shadow { return; }
    let Some(cell) = heap.facts.wt().and_then(|table| table.read(index)) else { return };
    wt::count(Stat::Checked, 1);
    let real = wt::kept(held_locked(heap, index));
    let lock_free = wt::verdict(&cell, &answer_of(answer)) == Verdict::Carried;
    if cell != real || lock_free != carried {
        wt::mismatch(|| format!("shadow slot={index} cell={cell:?} heap={real:?} lock_free={lock_free} locked={carried}"));
    }
    if lock_free { wt::count(Stat::Bypassed, 1); }
}

/// `1`, on the title's thread after `cbv_write_through` resolved `answers`
/// (slot, record handle, answer): each slot carried with no heaps lock
/// ([`wt::carry`]). Returns the ones left to the locked carry: no cell, a
/// busy cell, a closing gate, or a slot the window did not try. A slot whose
/// stamp already holds for its record is dropped, as the locked carry skips
/// it, and so is one the carry turned down for good (W12-236c).
pub(super) fn carry_batch(title: &crate::descriptor::Heap, cache: &MetalSlotCache, backend: &super::MetalBackend,
    answers: Vec<(u32, u64, prep2::Prepared)>) -> Vec<(u32, u64, prep2::Prepared)> {
    let Some(table) = cache.wt.get() else { return answers };
    wt::count(Stat::Offered, answers.len() as u64);
    let ptr = std::ptr::from_ref(title) as usize;
    let facts = (facts::mode() != facts::Mode::Off).then(|| facts::by_title(ptr)).flatten();
    // Read outside the window: what the locked carry reads under the lock
    // (`cbv_wt::judge`'s memory) and the stamps that already hold.
    let mut ready = Vec::with_capacity(answers.len());
    let mut left = Vec::new();
    for slot @ (index, _, answer) in answers {
        if index >= cache.count { left.push(slot); continue; }
        if backend.slot_holds(cache, index, answer.key) { continue; }
        if SlotMemory::for_pool_range(answer.va, answer.bytes) != answer.pool_memory { left.push(slot); continue; }
        ready.push(slot);
    }
    let mut carried = 0u64;
    if wt::GATE.enter() {
        let mut slots = ready.into_iter();
        for slot @ (index, at, answer) in slots.by_ref() {
            if wt::GATE.closing() {
                left.push(slot);
                break;
            }
            let still = || crate::descriptor::record_key(at) == Some(answer.key)
                && crate::descriptor::record_is_live(answer.key)
                && victory_metal::pool::section_retires() == answer.retires;
            let publish = || {
                cache.invalidate_if_published(index);
                cache.publish(index, answer.key, 1, None, SlotScope::Pool(answer.va, answer.bytes, answer.pool_memory));
            };
            let miss = || if let Some(facts) = facts { facts.withdraw_unlocked(index) };
            match wt::carry(table, index, &answer_of(&answer), still, publish, miss) {
                Verdict::Carried => carried += 1,
                // W12-236c: a final no. The cell is the heap as it stands
                // until this window leaves, and the locked carry tests the
                // same words and record: it would only say no again
                // (`Carry::Differs`/`NotPool`, `CarryMoved`/`Stale`), and
                // writes nothing when it does. The boundary writes the slot.
                Verdict::Differs | Verdict::NotPool | Verdict::Moved => wt::count(Stat::Rejected, 1),
                Verdict::NoCell | Verdict::Busy => left.push(slot),
            }
        }
        left.extend(slots);
        wt::GATE.exit();
    } else {
        left.extend(ready);
    }
    wt::count(Stat::Bypassed, carried);
    wt::count(Stat::Fallbacks, left.len() as u64);
    left
}
