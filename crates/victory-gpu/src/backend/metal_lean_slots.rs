//! A slot write updates only what its readers can see change.
//!
//! The title writes most buffer descriptors at new addresses every frame,
//! so each such write moves the slot in two range indexes
//! ([`super::metal_retire::GuestSlots`]: its guest range for remaps, its
//! entry's GPU address for wrapper eviction and retirement). Ordered sets
//! of the ranges made each move four tree updates. Those indexes are only
//! read to find the slots overlapping a range, so [`SlotRanges`] keeps the
//! slots by hashed bucket of where their range starts, and moves a slot in
//! O(1).

use std::sync::Mutex;

use super::metal_slotranges_resolve_fast::{self, Mode};

/// Ranges are bucketed by start in classes of length (`2^(class-1)` to
/// `2^class` bytes), with buckets at least this many bits wide.
const MIN_BUCKET_BITS: u32 = 16;
const CLASSES: usize = 65;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Record {
    range: (u64, u64),
    key: [u32; 2],
    /// Where the slot is listed in its range's bucket; empty ranges are not.
    at: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexedEntry {
    range: (u64, u64),
    at: u32,
}

/// Bucket `(class, start >> width)` of a range; none for an empty range.
fn place((lo, hi): (u64, u64)) -> Option<(usize, u64)> {
    let class = (lo < hi).then(|| 64 - (hi - lo - 1).leading_zeros())?;
    Some((class as usize, lo >> width(class as usize)))
}

fn width(class: usize) -> u32 {
    (class as u32).clamp(MIN_BUCKET_BITS, 63)
}

const PAGE_SLOTS: usize = 1024;
const DIRTY_WORDS_PER_PAGE: usize = PAGE_SLOTS / 64;

/// Records by slot, in pages made on first use: a heap's slots are
/// numbered densely, and a refresh writes runs of them.
#[derive(Default)]
struct Records {
    pages: Vec<Option<Box<[Option<Record>]>>>,
    len: usize,
}

impl Records {
    fn get(&self, slot: u32) -> Option<&Record> {
        let slot = slot as usize;
        self.pages.get(slot / PAGE_SLOTS)?.as_ref()?[slot % PAGE_SLOTS].as_ref()
    }

    fn get_mut(&mut self, slot: u32) -> Option<&mut Record> {
        let slot = slot as usize;
        self.pages.get_mut(slot / PAGE_SLOTS)?.as_mut()?[slot % PAGE_SLOTS].as_mut()
    }

    fn set(&mut self, slot: u32, record: Option<Record>) {
        let slot = slot as usize;
        let page = slot / PAGE_SLOTS;
        if record.is_none() && self.pages.get(page).is_none_or(Option::is_none) { return; }
        if page >= self.pages.len() { self.pages.resize_with(page + 1, || None); }
        let cell = &mut self.pages[page].get_or_insert_with(|| vec![None; PAGE_SLOTS].into_boxed_slice())[slot % PAGE_SLOTS];
        self.len = self.len + usize::from(record.is_some()) - usize::from(cell.is_some());
        *cell = record;
    }

    /// Single-lookup update for the lazy dirty-slot fast path.
    /// Returns `true` iff the slot's non-empty interval state changed and must
    /// be marked dirty for the next `overlapping()` flush.
    #[inline]
    fn update_lazy(&mut self, slot: u32, record: Option<((u64, u64), [u32; 2])>) -> bool {
        let slot = slot as usize;
        let page = slot / PAGE_SLOTS;
        let offset = slot % PAGE_SLOTS;
        let Some((range, key)) = record else {
            let Some(Some(p)) = self.pages.get_mut(page) else { return false };
            let Some(old) = p[offset].take() else { return false };
            self.len -= 1;
            return old.range.0 < old.range.1;
        };
        if page >= self.pages.len() {
            self.pages.resize_with(page + 1, || None);
        }
        let p = self.pages[page].get_or_insert_with(|| vec![None; PAGE_SLOTS].into_boxed_slice());
        match &mut p[offset] {
            Some(old) => {
                if old.range == range {
                    old.key = key;
                    return false;
                }
                let touches_index = old.range.0 < old.range.1 || range.0 < range.1;
                old.range = range;
                old.key = key;
                touches_index
            }
            cell => {
                self.len += 1;
                *cell = Some(Record { range, key, at: u32::MAX });
                range.0 < range.1
            }
        }
    }
}

#[derive(Default)]
struct IndexedRecords {
    pages: Vec<Option<Box<[Option<IndexedEntry>]>>>,
}

impl IndexedRecords {
    #[inline]
    fn get(&self, slot: u32) -> Option<&IndexedEntry> {
        let slot = slot as usize;
        self.pages.get(slot / PAGE_SLOTS)?.as_ref()?[slot % PAGE_SLOTS].as_ref()
    }

    #[inline]
    fn get_mut(&mut self, slot: u32) -> Option<&mut IndexedEntry> {
        let slot = slot as usize;
        self.pages.get_mut(slot / PAGE_SLOTS)?.as_mut()?[slot % PAGE_SLOTS].as_mut()
    }

    #[inline]
    fn set(&mut self, slot: u32, entry: Option<IndexedEntry>) {
        let slot = slot as usize;
        let page = slot / PAGE_SLOTS;
        if entry.is_none() && self.pages.get(page).is_none_or(Option::is_none) { return; }
        if page >= self.pages.len() { self.pages.resize_with(page + 1, || None); }
        let p = self.pages[page].get_or_insert_with(|| vec![None; PAGE_SLOTS].into_boxed_slice());
        p[slot % PAGE_SLOTS] = entry;
    }
}

/// Lazy dirty-slot interval index (`VICTORY_METAL_SLOTRANGES_RESOLVE_FAST`).
/// `update()` only sets a 1-bit dirty flag and appends `slot` once to
/// `dirty_slots`; `overlapping()` reconciles dirty slots into `classes` on demand.
struct LazyIndex {
    indexed: IndexedRecords,
    dirty_bits: Vec<Option<Box<[u64; DIRTY_WORDS_PER_PAGE]>>>,
    dirty_slots: Vec<u32>,
    classes: Vec<Class>,
}

impl LazyIndex {
    fn new() -> Self {
        Self {
            indexed: IndexedRecords::default(),
            dirty_bits: Vec::new(),
            dirty_slots: Vec::new(),
            classes: (0..CLASSES).map(|_| Class::default()).collect(),
        }
    }

    #[inline]
    fn mark_dirty(&mut self, slot: u32) {
        let s = slot as usize;
        let page = s / PAGE_SLOTS;
        let word = (s % PAGE_SLOTS) >> 6;
        let bit = 1u64 << (s & 63);
        if page >= self.dirty_bits.len() {
            self.dirty_bits.resize_with(page + 1, || None);
        }
        let bits = self.dirty_bits[page].get_or_insert_with(|| Box::new([0u64; DIRTY_WORDS_PER_PAGE]));
        if (bits[word] & bit) == 0 {
            bits[word] |= bit;
            self.dirty_slots.push(slot);
        }
    }

    fn list(&mut self, slot: u32, range: (u64, u64)) -> u32 {
        let Some((class, bucket)) = place(range) else { return u32::MAX };
        let class = &mut self.classes[class];
        let slots = class.buckets.entry(bucket).or_insert_with(|| {
            class.listed.insert(bucket);
            Vec::new()
        });
        slots.push((range.0, range.1, slot));
        (slots.len() - 1) as u32
    }

    fn unlist(&mut self, slot: u32, old: IndexedEntry) {
        let Some((class, bucket)) = place(old.range) else { return };
        let class = &mut self.classes[class];
        let Some(slots) = class.buckets.get_mut(&bucket) else { return lost(slot) };
        let Some(at) = listed_at(slots, old.at, slot) else { return lost(slot) };
        slots.swap_remove(at);
        if let Some(&(_, _, moved)) = slots.get(at) {
            match self.indexed.get_mut(moved) {
                Some(entry) => entry.at = at as u32,
                None => lost(moved),
            }
        }
        if slots.is_empty() {
            class.buckets.remove(&bucket);
            class.listed.remove(&bucket);
        }
    }

    fn flush(&mut self, records: &Records) {
        if self.dirty_slots.is_empty() {
            return;
        }
        let mut dirty = std::mem::take(&mut self.dirty_slots);
        metal_slotranges_resolve_fast::note_slot_flush(dirty.len() as u64);
        for &slot in &dirty {
            let s = slot as usize;
            let page = s / PAGE_SLOTS;
            let word = (s % PAGE_SLOTS) >> 6;
            let bit = 1u64 << (s & 63);
            if let Some(Some(bits)) = self.dirty_bits.get_mut(page) {
                bits[word] &= !bit;
            }
            let new_range = records.get(slot).map(|r| r.range).filter(|&(lo, hi)| lo < hi);
            let old_indexed = self.indexed.get(slot).copied();
            match (old_indexed, new_range) {
                (None, None) => {}
                (Some(old), Some(range)) if old.range == range => {}
                (Some(old), Some(range)) if place(old.range) == place(range) => {
                    if let Some((class_idx, bucket)) = place(range) {
                        let found = self.classes[class_idx]
                            .buckets
                            .get_mut(&bucket)
                            .and_then(|slots| listed_at(slots, old.at, slot).map(|at| (slots, at)));
                        let at = match found {
                            Some((slots, at)) => {
                                slots[at] = (range.0, range.1, slot);
                                at as u32
                            }
                            None => {
                                lost(slot);
                                self.list(slot, range)
                            }
                        };
                        self.indexed.set(slot, Some(IndexedEntry { range, at }));
                    }
                }
                (Some(old), Some(range)) => {
                    self.unlist(slot, old);
                    let at = self.list(slot, range);
                    self.indexed.set(slot, Some(IndexedEntry { range, at }));
                }
                (Some(old), None) => {
                    self.unlist(slot, old);
                    self.indexed.set(slot, None);
                }
                (None, Some(range)) => {
                    let at = self.list(slot, range);
                    self.indexed.set(slot, Some(IndexedEntry { range, at }));
                }
            }
        }
        dirty.clear();
        self.dirty_slots = dirty;
    }

    fn scan_overlapping(&self, lo: u64, hi: u64, mut found: impl FnMut(u32)) {
        for (n, class) in self.classes.iter().enumerate().filter(|(_, class)| !class.listed.is_empty()) {
            let first = lo.saturating_sub(1u64.checked_shl(n as u32).unwrap_or(u64::MAX) - 1);
            for bucket in class.listed.range(first >> width(n)..=(hi - 1) >> width(n)) {
                for &(start, end, slot) in &class.buckets[bucket] {
                    if start < hi && end > lo { found(slot); }
                }
            }
        }
    }
}

/// The record and range of each slot, and the slots whose ranges overlap
/// a range: the same answers as an interval index of the ranges.
pub(super) struct SlotRanges {
    mode: Mode,
    records: Records,
    classes: Vec<Class>,
    lazy: Option<Mutex<LazyIndex>>,
}

/// The slots of one length class by bucket, as `(start, end, slot)`, and
/// the buckets in order, which change only as a bucket fills or empties.
#[derive(Default)]
struct Class {
    buckets: crate::fx::Map<u64, Vec<(u64, u64, u32)>>,
    listed: std::collections::BTreeSet<u64>,
}

impl Default for SlotRanges {
    fn default() -> Self {
        Self::with_mode(metal_slotranges_resolve_fast::mode())
    }
}

impl SlotRanges {
    pub(super) fn with_mode(mode: Mode) -> Self {
        match mode {
            Mode::Off | Mode::Resolve => Self {
                mode,
                records: Default::default(),
                classes: (0..CLASSES).map(|_| Class::default()).collect(),
                lazy: None,
            },
            Mode::All => Self {
                mode,
                records: Default::default(),
                classes: Vec::new(),
                lazy: Some(Mutex::new(LazyIndex::new())),
            },
            Mode::Shadow => Self {
                mode,
                records: Default::default(),
                classes: (0..CLASSES).map(|_| Class::default()).collect(),
                lazy: Some(Mutex::new(LazyIndex::new())),
            },
        }
    }

    pub(super) fn update(&mut self, slot: u32, record: Option<((u64, u64), [u32; 2])>) {
        if self.mode == Mode::All {
            if self.records.update_lazy(slot, record)
                && let Some(lazy) = self.lazy.as_mut()
            {
                lazy.get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .mark_dirty(slot);
            }
            return;
        }
        let old = self.records.get(slot).copied();
        let Some((range, key)) = record else {
            if let Some(old) = old {
                self.unlist(slot, old);
                self.records.set(slot, None);
                if self.mode == Mode::Shadow
                    && old.range.0 < old.range.1
                    && let Some(lazy) = self.lazy.as_mut()
                {
                    lazy.get_mut()
                        .unwrap_or_else(|e| e.into_inner())
                        .mark_dirty(slot);
                }
            }
            return;
        };
        let range_changed = match old {
            Some(old) if old.range == range && old.key == key => return,
            Some(old) => old.range != range && (old.range.0 < old.range.1 || range.0 < range.1),
            None => range.0 < range.1,
        };
        let at = match old {
            Some(old) if place(old.range) == place(range) => match place(range) {
                Some((class, bucket)) => {
                    let found = self.classes[class].buckets.get_mut(&bucket)
                        .and_then(|slots| listed_at(slots, old.at, slot).map(|at| (slots, at)));
                    match found {
                        Some((slots, at)) => {
                            slots[at] = (range.0, range.1, slot);
                            at as u32
                        }
                        None => {
                            lost(slot);
                            self.list(slot, range)
                        }
                    }
                }
                None => old.at,
            },
            Some(old) => {
                self.unlist(slot, old);
                self.list(slot, range)
            }
            None => self.list(slot, range),
        };
        self.records.set(slot, Some(Record { range, key, at }));
        if self.mode == Mode::Shadow
            && range_changed
            && let Some(lazy) = self.lazy.as_mut()
        {
            lazy.get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .mark_dirty(slot);
        }
    }

    fn list(&mut self, slot: u32, range: (u64, u64)) -> u32 {
        let Some((class, bucket)) = place(range) else { return u32::MAX };
        let class = &mut self.classes[class];
        let slots = class.buckets.entry(bucket).or_insert_with(|| {
            class.listed.insert(bucket);
            Vec::new()
        });
        slots.push((range.0, range.1, slot));
        (slots.len() - 1) as u32
    }

    fn unlist(&mut self, slot: u32, old: Record) {
        let Some((class, bucket)) = place(old.range) else { return };
        let class = &mut self.classes[class];
        let Some(slots) = class.buckets.get_mut(&bucket) else { return lost(slot) };
        let Some(at) = listed_at(slots, old.at, slot) else { return lost(slot) };
        slots.swap_remove(at);
        if let Some(&(_, _, moved)) = slots.get(at) {
            match self.records.get_mut(moved) {
                Some(record) => record.at = at as u32,
                None => lost(moved),
            }
        }
        if slots.is_empty() {
            class.buckets.remove(&bucket);
            class.listed.remove(&bucket);
        }
    }

    pub(super) fn key(&self, slot: u32) -> Option<[u32; 2]> {
        self.records.get(slot).map(|record| record.key)
    }

    pub(super) fn range(&self, slot: u32) -> Option<(u64, u64)> {
        self.records.get(slot).map(|record| record.range)
    }

    /// Replaces `slot`'s record key in place in O(1) without touching bucket
    /// lists when `slot` already holds `range`. Returns `true` if updated.
    pub(super) fn replace_key_if_same_range(&mut self, slot: u32, range: (u64, u64), key: [u32; 2]) -> bool {
        if let Some(record) = self.records.get_mut(slot) && record.range == range {
            record.key = key;
            return true;
        }
        false
    }

    /// Calls `found` with each slot whose range overlaps `[lo, hi)`.
    pub(super) fn overlapping(&self, lo: u64, hi: u64, mut found: impl FnMut(u32)) {
        if lo >= hi { return; }
        match self.mode {
            Mode::Off | Mode::Resolve => {
                for (n, class) in self.classes.iter().enumerate().filter(|(_, class)| !class.listed.is_empty()) {
                    // A range of this class overlapping [lo, hi) starts in [first, hi).
                    let first = lo.saturating_sub(1u64.checked_shl(n as u32).unwrap_or(u64::MAX) - 1);
                    for bucket in class.listed.range(first >> width(n)..=(hi - 1) >> width(n)) {
                        for &(start, end, slot) in &class.buckets[bucket] {
                            if start < hi && end > lo { found(slot); }
                        }
                    }
                }
            }
            Mode::All => {
                // Collect matching slots under the mutex and invoke `found`
                // after dropping the guard so reentrant `overlapping()` calls
                // in callbacks can never deadlock.
                let mut matches = Vec::new();
                if let Some(lazy_mutex) = self.lazy.as_ref() {
                    let mut lazy = lazy_mutex.lock().unwrap_or_else(|e| e.into_inner());
                    lazy.flush(&self.records);
                    lazy.scan_overlapping(lo, hi, |slot| matches.push(slot));
                }
                for slot in matches {
                    found(slot);
                }
            }
            Mode::Shadow => {
                let mut base = Vec::new();
                for (n, class) in self.classes.iter().enumerate().filter(|(_, class)| !class.listed.is_empty()) {
                    let first = lo.saturating_sub(1u64.checked_shl(n as u32).unwrap_or(u64::MAX) - 1);
                    for bucket in class.listed.range(first >> width(n)..=(hi - 1) >> width(n)) {
                        for &(start, end, slot) in &class.buckets[bucket] {
                            if start < hi && end > lo { base.push(slot); }
                        }
                    }
                }
                let mut fast = Vec::new();
                if let Some(lazy_mutex) = self.lazy.as_ref() {
                    let mut lazy = lazy_mutex.lock().unwrap_or_else(|e| e.into_inner());
                    lazy.flush(&self.records);
                    lazy.scan_overlapping(lo, hi, |slot| fast.push(slot));
                }
                let mut base_sorted = base.clone();
                base_sorted.sort_unstable();
                fast.sort_unstable();
                if base_sorted != fast {
                    let count = metal_slotranges_resolve_fast::note_slot_shadow_mismatch();
                    if metal_slotranges_resolve_fast::should_log_shadow_mismatch(count) {
                        tracing::error!(lo, hi, count, base_len = base_sorted.len(), fast_len = fast.len(), "SlotRanges shadow mismatch");
                    }
                    debug_assert_eq!(base_sorted, fast, "SlotRanges shadow mismatch");
                }
                for slot in base {
                    found(slot);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::backend::metal_retire::GuestSlots;

    fn affected(slots: &GuestSlots, changes: &[(u64, u64)]) -> HashSet<(u32, [u32; 2])> {
        let found = slots.affected(changes);
        let set: HashSet<_> = found.iter().copied().collect();
        assert_eq!(set.len(), found.len(), "a slot found twice");
        set
    }

    fn rng() -> impl FnMut() -> u64 {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }

    /// The ranges written as the title rewrites buffer descriptors: small
    /// views at new addresses, whole guest wrappers shared by many slots,
    /// GPU addresses as one-byte points, empty ranges, slots cleared.
    #[test]
    fn answers_as_the_interval_index_through_random_rewrites() {
        let (mut base, mut lean) = (GuestSlots::default(), GuestSlots::new());
        let mut next = rng();
        for step in 0..60_000u32 {
            let slot = (next() % 3000) as u32;
            let roll = next() % 16;
            let lo = 0x2_0000_0000 + (next() % (64 << 20)) / 64 * 64;
            let len = match roll {
                0 => 0,
                1..=2 => 1,
                3..=10 => 256,
                11..=13 => 1 << (next() % 24),
                _ => 1 << (24 + next() % 8),
            };
            let record = (roll != 15).then_some(((lo, lo + len), [slot, step]));
            base.update(slot, record);
            lean.update(slot, record);
            assert_eq!((lean.key(slot), lean.range(slot)), (base.key(slot), base.range(slot)));
            if step % 97 == 0 {
                let changes: Vec<_> = (0..1 + next() % 3).map(|_| {
                    let at = 0x2_0000_0000 + next() % (80 << 20);
                    (at, match next() % 4 { 0 => 1, 1 => 1 << 16, 2 => 16 << 20, _ => 1 << 40 })
                }).collect();
                assert_eq!(affected(&lean, &changes), affected(&base, &changes), "step {step}: {changes:x?}");
                let (at, len) = changes[0];
                let mut found = lean.overlapping(at, at + len);
                found.sort_unstable();
                let mut expect = base.overlapping(at, at + len);
                expect.sort_unstable();
                assert_eq!(found, expect);
            }
        }
        assert_eq!(affected(&lean, &[(0, u64::MAX)]), affected(&base, &[(0, u64::MAX)]));
    }

    #[test]
    fn clearing_every_slot_leaves_nothing_listed() {
        let mut slots = SlotRanges::default();
        let mut next = rng();
        for slot in 0..5000u32 {
            let lo = next() % (1 << 36);
            slots.update(slot % 1500, Some(((lo, lo + 1 + next() % (1 << 26)), [slot, 1])));
        }
        for slot in 0..1500 { slots.update(slot, None); }
        assert_eq!(slots.records.len, 0);
        slots.overlapping(0, u64::MAX, |_| panic!("cleared slot still overlapping"));
        assert!(slots.classes.iter().all(|class| class.buckets.is_empty() && class.listed.is_empty()));
        if let Some(lazy) = &slots.lazy {
            let lazy = lazy.lock().unwrap();
            assert!(lazy.dirty_slots.is_empty());
            assert!(lazy.classes.iter().all(|class| class.buckets.is_empty() && class.listed.is_empty()));
        }
    }

    #[test]
    fn lazy_dirty_slot_matches_eager_across_dedup_revert_key_only_and_random_ops() {
        let mut eager = SlotRanges::with_mode(Mode::Off);
        let resolve_only = SlotRanges::with_mode(Mode::Resolve);
        assert!(resolve_only.lazy.is_none(), "Mode::Resolve must keep SlotRanges eager (no lazy index)");
        let mut lazy = SlotRanges::with_mode(Mode::All);
        let mut shadow = SlotRanges::with_mode(Mode::Shadow);
        let mut next = rng();

        // Edge cases before randomized fuzz:
        // 1. Multiple updates to the same slot before flush (dedup)
        // 2. A -> B -> A revert before flush
        // 3. None -> A -> None before flush
        // 4. Key-only update and replace_key_if_same_range
        // 5. Empty range transitions
        let a = (0x2_0000_0000u64, 0x2_0000_0200u64);
        let b = (0x2_0010_0000u64, 0x2_0010_0400u64);
        let c = (0x2_0020_0000u64, 0x2_0020_0100u64);
        let empty = (0x2_0030_0000u64, 0x2_0030_0000u64);

        for s in [&mut eager, &mut lazy, &mut shadow] {
            s.update(1, Some((a, [1, 1])));
            s.update(1, Some((b, [1, 2])));
            s.update(1, Some((c, [1, 3])));
            s.update(2, Some((a, [2, 1])));
            s.update(2, Some((b, [2, 2])));
            s.update(2, Some((a, [2, 3])));
            s.update(3, Some((b, [3, 1])));
            s.update(3, None);
            s.update(4, Some((empty, [4, 1])));
            assert!(s.replace_key_if_same_range(1, c, [1, 99]));
            assert!(!s.replace_key_if_same_range(1, a, [1, 100]));
        }
        // Verify dirty_slots deduplicated slot 1, 2, 3 (each appears at most once).
        {
            let guard = lazy.lazy.as_ref().unwrap().lock().unwrap();
            let mut d = guard.dirty_slots.clone();
            let raw_len = d.len();
            d.sort_unstable();
            d.dedup();
            assert_eq!(d.len(), raw_len, "dirty_slots must be deduplicated");
        }
        for (lo, hi) in [(a.0, a.1), (b.0, b.1), (c.0, c.1), (0, u64::MAX)] {
            let mut e_out = Vec::new();
            let mut l_out = Vec::new();
            let mut s_out = Vec::new();
            eager.overlapping(lo, hi, |slot| e_out.push(slot));
            lazy.overlapping(lo, hi, |slot| l_out.push(slot));
            shadow.overlapping(lo, hi, |slot| s_out.push(slot));
            e_out.sort_unstable();
            l_out.sort_unstable();
            s_out.sort_unstable();
            assert_eq!(l_out, e_out);
            assert_eq!(s_out, e_out);
        }

        // Clear a slot that is already flushed into `classes`: must unlist on next flush.
        for s in [&mut eager, &mut lazy, &mut shadow] {
            s.update(1, None);
        }
        let (mut e_clr, mut l_clr, mut s_clr) = (Vec::new(), Vec::new(), Vec::new());
        eager.overlapping(c.0, c.1, |x| e_clr.push(x));
        lazy.overlapping(c.0, c.1, |x| l_clr.push(x));
        shadow.overlapping(c.0, c.1, |x| s_clr.push(x));
        assert!(e_clr.is_empty() && l_clr.is_empty() && s_clr.is_empty());

        // Randomized differential sweep (40k ops)
        let before_mismatches = metal_slotranges_resolve_fast::telemetry().slot_shadow_mismatches;
        for step in 0..40_000u32 {
            let slot = (next() % 2048) as u32;
            let roll = next() % 16;
            let lo = 0x2_0000_0000 + (next() % (64 << 20)) / 64 * 64;
            let len = match roll {
                0 => 0,
                1..=2 => 1,
                3..=10 => 256,
                11..=13 => 1 << (next() % 24),
                _ => 1 << (24 + next() % 8),
            };
            let record = (roll != 15).then_some(((lo, lo + len), [slot, step]));
            eager.update(slot, record);
            lazy.update(slot, record);
            shadow.update(slot, record);
            assert_eq!((lazy.key(slot), lazy.range(slot)), (eager.key(slot), eager.range(slot)));
            assert_eq!((shadow.key(slot), shadow.range(slot)), (eager.key(slot), eager.range(slot)));
            if step % 199 == 0 {
                let at = 0x2_0000_0000 + next() % (80 << 20);
                let qlen = match next() % 4 { 0 => 1, 1 => 1 << 16, 2 => 16 << 20, _ => 1 << 40 };
                let (mut e_out, mut l_out, mut s_out) = (Vec::new(), Vec::new(), Vec::new());
                eager.overlapping(at, at + qlen, |s| e_out.push(s));
                lazy.overlapping(at, at + qlen, |s| l_out.push(s));
                shadow.overlapping(at, at + qlen, |s| s_out.push(s));
                e_out.sort_unstable();
                l_out.sort_unstable();
                s_out.sort_unstable();
                assert_eq!(l_out, e_out, "step {step}");
                assert_eq!(s_out, e_out, "step {step}");
            }
        }
        assert_eq!(
            metal_slotranges_resolve_fast::telemetry().slot_shadow_mismatches,
            before_mismatches,
            "zero shadow mismatches expected"
        );
    }

    #[test]
    fn reentrant_overlapping_does_not_deadlock_in_any_mode() {
        for mode in [Mode::Off, Mode::Resolve, Mode::All, Mode::Shadow] {
            let mut sr = SlotRanges::with_mode(mode);
            sr.update(1, Some(((0x2_0000_0000, 0x2_0000_0200), [1, 1])));
            sr.update(2, Some(((0x2_0000_0100, 0x2_0000_0300), [2, 1])));
            let mut outer = Vec::new();
            let mut inner = Vec::new();
            sr.overlapping(0x2_0000_0000, 0x2_0000_0300, |slot| {
                outer.push(slot);
                sr.overlapping(0x2_0000_0150, 0x2_0000_0250, |nested| inner.push(nested));
            });
            outer.sort_unstable();
            assert_eq!(outer, vec![1, 2], "mode={mode:?}");
            inner.sort_unstable();
            assert_eq!(inner, vec![1, 1, 2, 2], "mode={mode:?}");
        }
    }

    #[test]
    fn a_remap_of_a_slots_range_finds_it_until_the_slot_moves_away() {
        let mut slots = GuestSlots::new();
        let page = 1 << 16;
        let view = 0x3_0000_0000;
        slots.update(7, Some(((view, view + 256), [7, 1])));
        slots.update(8, Some(((view + 3 * page, view + 3 * page + 256), [8, 1])));
        assert_eq!(affected(&slots, &[(view - page, page + 1)]), [(7, [7, 1])].into());
        // A remapped page ending where the view starts does not reach it.
        assert!(affected(&slots, &[(view - page, page)]).is_empty());
        // Rewritten at a new address in the next frame: only the new range finds it.
        slots.update(7, Some(((view + 5 * page, view + 5 * page + 256), [7, 2])));
        assert!(affected(&slots, &[(view, page)]).is_empty());
        assert_eq!(affected(&slots, &[(view + 5 * page, page)]), [(7, [7, 2])].into());
        // A busy remap retries the slot over the range its entry names.
        assert_eq!(slots.range(7), Some((view + 5 * page, 256)));
        // A slot that bound a whole guest wrapper is found from any page of it.
        slots.update(9, Some(((view, view + (32 << 20)), [9, 1])));
        assert_eq!(affected(&slots, &[(view + (31 << 20), 1)]), [(9, [9, 1])].into());
        assert_eq!(affected(&slots, &[(view + 3 * page, 1), (view + 5 * page, 1)]),
            [(8, [8, 1]), (9, [9, 1]), (7, [7, 2])].into());
    }

    /// As `reclaim_wrapped_pressure` at an idle boundary: the slots naming
    /// an evicted wrapper are nulled, leave the index, and retry.
    #[test]
    fn evicting_a_wrapper_retries_every_slot_naming_an_address_in_it() {
        use crate::backend::metal_submit_plan::{RetryBudget, RetrySlots};
        let mut gpu = GuestSlots::new();
        let wrapper = (0x10_0000_0000u64, 256u64 << 20);
        // Many slots name one address, others addresses across the wrapper.
        for slot in 0..500u32 {
            let va = if slot % 2 == 0 { wrapper.0 } else { wrapper.0 + u64::from(slot) * 0x8_0000 };
            gpu.update(slot, Some(((va, va + 1), [slot, 1])));
        }
        let past = wrapper.0 + wrapper.1;
        gpu.update(1000, Some(((past, past + 1), [1000, 1])));
        let mut retry = RetrySlots::default();
        for (slot, key) in gpu.affected(&[wrapper]) {
            gpu.update(slot, None);
            retry.insert(slot, key);
        }
        let budget = RetryBudget { frame: 1, released: 0, limit: 0, wrapped: 0, breaker: false };
        let mut retried = retry.take(None, budget);
        retried.sort_unstable();
        assert_eq!(retried, (0..500).map(|slot| (slot, [slot, 1])).collect::<Vec<_>>());
        // Evicted again: nothing left naming it but the slot past its end.
        assert!(gpu.affected(&[wrapper]).is_empty());
        assert_eq!(gpu.overlapping(past, past + 1), [1000]);
    }

    /// `cargo test --release -p victory-gpu --lib -- --ignored lean_slot_update_cost --nocapture`
    #[test]
    #[ignore]
    fn lean_slot_update_cost() {
        const SLOTS: u32 = 1_245_184;
        const PER_FRAME: u32 = 32_000;
        // A refresh writes runs of slots (`ring`) or the same slots each frame,
        // each at the next address of an upload ring.
        for ring in [true, false] {
            for lean in [false, true] {
                let mut slots = if lean { GuestSlots::new() } else { GuestSlots::default() };
                let mut frame = |frame: u32| for i in 0..PER_FRAME {
                    let slot = if ring { (frame * PER_FRAME + i) % SLOTS } else { i * 37 % SLOTS };
                    let va = 0x2_0000_0000 + u64::from((frame * PER_FRAME + i) % (1 << 20)) * 256;
                    slots.update(slot, Some(((va, va + 256), [slot, 1])));
                };
                (0..SLOTS / PER_FRAME + 1).for_each(&mut frame);
                let start = std::time::Instant::now();
                (100..220).for_each(&mut frame);
                let ns = start.elapsed().as_nanos() as f64 / f64::from(120 * PER_FRAME);
                eprintln!("ring={ring:<5} lean={lean:<5} {ns:7.1} ns per slot update");
            }
        }
    }
}

/// What the pure pass pays per written slot in its two indexes: a title
/// range (`guest_slots`) and a GPU point (`gpu_slots`) per slot, the slots
/// in a ring as the boundary plans them, the GPU address of each title page
/// a pool section page of its own (`scatter`: pages shuffled, as the pool
/// hands them out; else in order), with and without other memory touched
/// between slots (`busy`: 8 lines of a 64 MiB table, as a slot's view,
/// stamp and entry are). Native, release.
/// `cargo test --release -p victory-gpu --lib -- --ignored pure_index_update_cost --nocapture`
#[cfg(test)]
#[test]
#[ignore]
fn pure_index_update_cost() {
    const SLOTS: u32 = 1_245_184;
    const PER_FRAME: u32 = 21_000;
    const PAGES: u64 = 75_000; // 4.6 GiB of pool sections in 64 KiB pages
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
    let mut order: Vec<u64> = (0..PAGES).collect();
    for i in (1..order.len()).rev() { order.swap(i, (next() % (i as u64 + 1)) as usize); }
    let other: Vec<u64> = vec![0; 8 << 20];
    for scatter in [false, true] {
        for busy in [false, true] {
            let (mut guest, mut gpu) = (SlotRanges::default(), SlotRanges::default());
            let mut sink = 0u64;
            let mut frame = |frame: u32, next: &mut dyn FnMut() -> u64| for i in 0..PER_FRAME {
                let n = frame * PER_FRAME + i;
                let slot = n % SLOTS;
                // Constants of a ring: 512 bytes a slot, 128 slots a page.
                let va = 0x2_0000_0000 + u64::from(n % (1 << 22)) * 512;
                let page = (va >> 16) % PAGES;
                let section_page = if scatter { order[page as usize] } else { page };
                let gpu_va = 0x40_0000_0000 + (section_page << 16) + (va & 0xffff);
                guest.update(slot, Some(((va, va + 512), [slot, n])));
                gpu.update(slot, Some(((gpu_va, gpu_va + 1), [slot, n])));
                if busy {
                    for _ in 0..8 { sink = sink.wrapping_add(other[(next() as usize) % other.len()]); }
                }
            };
            let mut rng = || next();
            (0..SLOTS / PER_FRAME + 1).for_each(|f| frame(f, &mut rng));
            let start = std::time::Instant::now();
            (100..220).for_each(|f| frame(f, &mut rng));
            let ns = start.elapsed().as_nanos() as f64 / f64::from(120 * PER_FRAME);
            std::hint::black_box(sink);
            eprintln!("scatter={scatter:<5} busy={busy:<5} {ns:7.1} ns per slot (both indexes)");
        }
    }
}

/// Where `slot` is listed in its bucket: at its recorded position, or found
/// by a search if that position holds another slot (never expected).
fn listed_at(slots: &[(u64, u64, u32)], at: u32, slot: u32) -> Option<usize> {
    match slots.get(at as usize) {
        Some(&(_, _, listed)) if listed == slot => Some(at as usize),
        _ => slots.iter().position(|&(_, _, listed)| listed == slot),
    }
}

/// A slot the index lost track of: logged (a remap or eviction could miss
/// it), never a panic under the heaps lock.
fn lost(slot: u32) {
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        tracing::error!(slot, "lean slot index: slot not where its record says");
    }
}
