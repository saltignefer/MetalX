//! `VICTORY_METAL_PART_CACHE_DELTA` (`0`, `shadow` or `1`; on by default,
//! `0` turns it off):
//! the whole-heap depth parts (`part_cache::Whole`, `WholeParts`) patched
//! from a journal of changed slots instead of a walk of every view.
//!
//! Off, `WholeParts::patch` walks the heap's whole view map (some 5000
//! views) and compares each slot's signature with the one recorded, about
//! 16 times a frame on `metal-submit`.
//!
//! `1`: every change of a heap's depth views (`part_cache::change_views`,
//! the only way they change) is logged here under the heaps
//! lock with a global `rev`, the slot and a `Weak` of the views allocation
//! the change left. The `Weak` makes the allocation immutable: `make_mut`
//! moves or copies the views away from it, `Arc::get_mut` refuses, and the
//! address is never reused while the `Weak` lives. So a logged allocation
//! holds exactly the views after its `rev`, and two logged allocations of a
//! heap differ at most in the slots logged between their `rev`s, provided
//! each change started from the allocation the previous one left (checked
//! per change; a break or a dropped entry raises the heap's `floor`).
//! `Whole` keeps the `rev` it is patched to and looks the snapshot's
//! allocation up: found, and both `rev`s at or above the floor, only the
//! logged slots are compared (`WholeParts::patch_slots`, the same per-slot
//! comparison and the same changes in the same order as `patch`); unknown,
//! the walk as before. `shadow`: both, the walk kept, the delta-patched
//! copy compared with it in full (`delta_checked`, `delta_mismatches`).

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Weak};

use super::metal_depth_access::{DepthHeapView, WholeParts};
use crate::fx::Map;

/// The lever's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `0`, `off` or any other value: as before the lever.
    Off,
    /// `shadow`: the walk used, the delta path run beside it and compared.
    Shadow,
    /// Unset, empty or `1` (the default): the delta path.
    On,
}

impl Mode {
    /// The mode of `value`, and whether it is a value the lever does not
    /// know (read as off, with a warning).
    pub(crate) fn parse(value: Option<&str>) -> (Self, bool) {
        match value.map(str::trim) {
            Some("0" | "off") => (Self::Off, false),
            None | Some("" | "1") => (Self::On, false),
            Some("shadow") => (Self::Shadow, false),
            Some(_) => (Self::Off, true),
        }
    }

    /// The line [`Self::get`] logs once, under `1` and `shadow` (none off).
    /// `part_cache_delta_active=1` is the lever's own counter for an A/B
    /// run's `lever_counter`.
    pub(crate) fn start_line(self) -> Option<String> {
        let active: u32 = 1;
        (self != Self::Off).then(|| {
            format!(
                "[vm-part-cache-delta] part_cache_delta_active={active} mode={self:?} whole-heap depth parts patched from a journal of changed slots (VICTORY_METAL_PART_CACHE_DELTA)"
            )
        })
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn get() -> Self {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = victory_flags::flag_var!("VICTORY_METAL_PART_CACHE_DELTA");
            let (mode, unknown) = Self::parse(value.as_deref());
            if unknown {
                tracing::warn!(value = value.as_deref().unwrap_or(""),
                    "[vm-part-cache-delta] VICTORY_METAL_PART_CACHE_DELTA takes `0`, `shadow` or `1`: this value is off");
            }
            if let Some(line) = mode.start_line() {
                tracing::info!("{line}");
            }
            mode
        })
    }
}

/// Entries kept per heap; an older one dropped raises the heap's floor.
pub(crate) const CAP: usize = 4096;

struct Entry<V> {
    rev: u64,
    slot: u32,
    /// The allocation the change left (pinned, so immutable).
    views: Weak<V>,
}

struct HeapLog<V> {
    entries: VecDeque<Entry<V>>,
    /// Allocations logged at a `rev` below it are not related by the
    /// entries: a change that did not start from the last logged
    /// allocation, or an entry dropped for the cap.
    floor: u64,
}

/// A span longer than one slot in this many views walks instead, on a heap
/// of at least [`SPAN_WALK_MIN_VIEWS`] ([`patch`]; host model, 5000 views:
/// parity near 1000 slots). A smaller heap's walk costs little either way.
pub(super) const SPAN_WALK_SHARE: usize = 5;
pub(super) const SPAN_WALK_MIN_VIEWS: usize = 1024;

/// Where a snapshot's views stand in the journal, and the slots to compare.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Span {
    /// The `rev` of the snapshot's allocation, when logged.
    pub(crate) rev: Option<u64>,
    /// Sorted, deduplicated: every slot whose view can differ between the
    /// allocation at the asked `rev` and the snapshot's. `None`: walk all.
    pub(crate) slots: Option<Vec<u32>>,
}

/// The changes of every heap's depth views (one per process, behind a
/// mutex taken last: under the heaps lock by writers, under the part cache
/// by `Whole::sync`).
pub(crate) struct Journal<V> {
    heaps: Map<u64, HeapLog<V>>,
    rev: u64,
    cap: usize,
}

impl<V> Default for Journal<V> {
    fn default() -> Self {
        Self::with_cap(CAP)
    }
}

impl<V> Journal<V> {
    pub(crate) fn with_cap(cap: usize) -> Self {
        Self { heaps: Map::default(), rev: 0, cap: cap.max(1) }
    }

    /// After one change of `slot` in `heap`'s views: `before` is the
    /// allocation the views were in before `make_mut`, `views` the one
    /// they are in now.
    pub(crate) fn record(&mut self, heap: u64, before: *const V, views: &Arc<V>, slot: u32) {
        self.rev += 1;
        let rev = self.rev;
        let log = self.heaps.entry(heap).or_insert_with(|| HeapLog { entries: VecDeque::new(), floor: rev });
        let continues = log.entries.back().is_some_and(|last| std::ptr::eq(last.views.as_ptr(), before));
        if !continues {
            log.floor = rev;
        }
        log.entries.push_back(Entry { rev, slot, views: Arc::downgrade(views) });
        if log.entries.len() > self.cap
            && let Some(dropped) = log.entries.pop_front()
        {
            log.floor = log.floor.max(dropped.rev);
        }
    }

    /// `heap`'s views `views` (a snapshot's allocation) against the
    /// allocation at `from` (the `rev` a `Whole` is patched to).
    pub(crate) fn span(&self, heap: u64, views: *const V, from: Option<u64>) -> Span {
        let Some(log) = self.heaps.get(&heap) else { return Span { rev: None, slots: None } };
        let Some(at) = log.entries.iter().rposition(|e| std::ptr::eq(e.views.as_ptr(), views)) else {
            return Span { rev: None, slots: None };
        };
        let rev = log.entries[at].rev;
        let Some(from) = from else { return Span { rev: Some(rev), slots: None } };
        let (lo, hi) = (from.min(rev), from.max(rev));
        if lo < log.floor {
            return Span { rev: Some(rev), slots: None };
        }
        let start = log.entries.partition_point(|e| e.rev <= lo);
        let mut slots: Vec<u32> = log.entries.range(start..).take_while(|e| e.rev <= hi).map(|e| e.slot).collect();
        slots.sort_unstable();
        slots.dedup();
        Span { rev: Some(rev), slots: Some(slots) }
    }

    /// Forgets `heap` (gone from the snapshots): its next change starts a
    /// new log, its old allocations are no longer found.
    pub(crate) fn forget(&mut self, heap: u64) {
        self.heaps.remove(&heap);
    }

    /// Entries kept, all heaps.
    pub(crate) fn len(&self) -> usize {
        self.heaps.values().map(|log| log.entries.len()).sum()
    }
}

/// How [`patch`] brought the parts to the views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Patched {
    /// Every view compared (`WholeParts::patch`).
    Walk,
    /// Only the journal's slots, this many.
    Journal(usize),
}

/// Brings `parts`, patched to the views logged at `*rev` (`None`: to views
/// the journal does not relate), to `views`, `heap`'s views in a snapshot:
/// by the journal's slots when it relates the two allocations, else by the
/// walk. `*rev` becomes the `rev` of `views`. Returns the slots changed.
///
/// `journal` is taken for the span alone and let go before the parts are
/// patched, so writers (under the heaps lock) never wait out a walk. More
/// than one slot in [`SPAN_WALK_SHARE`] of the views walks instead: the
/// per-slot patch costs about ten times a walk's step.
pub(super) fn patch<'a, V, T, S, J>(
    journal: impl FnOnce() -> J,
    heap: u64,
    parts: &mut WholeParts<T, S>,
    rev: &mut Option<u64>,
    views: &'a Arc<BTreeMap<u32, V>>,
    sig: impl Fn(&V) -> S,
    keep: impl Fn(V::Target) -> T,
) -> (usize, Patched)
where
    V: DepthHeapView<'a>,
    T: Copy,
    S: Copy + Eq,
    J: std::ops::Deref<Target = Journal<BTreeMap<u32, V>>>,
{
    let from = if parts.len() == 0 { None } else { *rev };
    let span = journal().span(heap, Arc::as_ptr(views), from);
    *rev = span.rev;
    let long = |slots: &Vec<u32>| views.len() >= SPAN_WALK_MIN_VIEWS && slots.len() * SPAN_WALK_SHARE > views.len();
    match span.slots.filter(|slots| !long(slots)) {
        Some(slots) => (parts.patch_slots(views.as_ref(), &slots, sig, keep), Patched::Journal(slots.len())),
        None => (parts.patch(views.as_ref(), sig, keep), Patched::Walk),
    }
}

#[cfg(test)]
#[path = "part_cache_delta_tests.rs"]
mod tests;
