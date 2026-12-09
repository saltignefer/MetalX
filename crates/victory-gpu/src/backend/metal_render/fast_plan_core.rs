//! `VICTORY_METAL_FAST_COMPUTE_PLAN=1` (W12-92, off by default): the compute
//! encoder planner of `metal_render` emits the same plan with less work on
//! the submit thread. Off, nothing below runs and every path is as before.
//!
//! On, three exact changes (proof and mutation table:
//! `ergo-wave/d-veha12-wave12/formal/fast-compute-plan/`):
//! - F1 [`RangeIndex`]: the hazard wave and the hoist guard
//!   (`metal_ccs_hazards::HazardWave`, `HoistGuard`) find overlapping
//!   accesses through an interval index by length class instead of scanning
//!   every wave access per access of the next dispatch, and deduplicate a
//!   join by key instead of by scan. The answer (and the first conflicting
//!   pair, which the diagnostics name) is the scan's.
//! - F2 [`PtrMemo`]: one compute encoder lists each title dispatch's
//!   accesses (`metal_ccs_hazards::collect`) once, shared by the interval
//!   hoist guard, the shadow plan and the live hazard order, instead of
//!   once per user.
//! - F3: the interval UAV guard and the indirect write list probe every
//!   heap slot of one dispatch under one heaps lock, as the hazard collect
//!   does since `dc6c251c`, instead of one lock (and one heap search) per
//!   slot.
//!
//! F2 and F3 read each slot once where the default reads it two or more
//! times. They give the default's answer because the slots one submission
//! reads do not change while it is encoded: the title rewrites no
//! descriptor that queued work uses until that work completes (D3D12
//! ordering, `metal_refresh_ahead` module docs), and the refresh-ahead
//! helper only writes such a slot with the same entry. A read taken under
//! one hold is the default's reads with no writer between them, one of the
//! interleavings the default already admits.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// What took a fast path, counted only on the switch's branches; the frame
/// profile prints them as `fast_compute_plan_*` with the switch on.
#[derive(Clone, Copy)]
pub(crate) enum Hit {
    /// A hazard wave built with its interval index (F1).
    F1Wave,
    /// A compute encoder given the shared access memo, or an interval
    /// hoist guard that reads it (F2).
    F2Memo,
    /// A UAV guard or indirect write list probed under one heaps lock (F3).
    F3Probe,
}

pub(crate) const HIT_KEYS: [&str; 3] =
    ["fast_compute_plan_f1_waves", "fast_compute_plan_f2_memo_hits", "fast_compute_plan_f3_probes"];

static HITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn hit(hit: Hit) {
    HITS[hit as usize].fetch_add(1, Ordering::Relaxed);
}

/// The hits since the last take, in [`HIT_KEYS`] order.
pub(crate) fn take_hits() -> [u64; 3] {
    std::array::from_fn(|i| HITS[i].swap(0, Ordering::Relaxed))
}

/// `VICTORY_METAL_FAST_COMPUTE_PLAN`: `1`, `on` or `true` turns it on.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(victory_flags::flag_var!("VICTORY_METAL_FAST_COMPUTE_PLAN").as_deref());
        if on {
            tracing::info!("Metal fast compute plan enabled (VICTORY_METAL_FAST_COMPUTE_PLAN=1)");
        }
        on
    })
}

pub(crate) fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// Half-open ranges `[start, end)` (`start <= end`), each with a
/// position, overlapping as `GpuRange::overlaps` says, by length class: class `c` holds the
/// ranges of `2^c <= end - start < 2^(c+1)`, sorted by start. A range of
/// class `c` that overlaps `[qs, qe)` starts in `[qs - 2^(c+1), qe)`, so a
/// query reads only that window of each non-empty class (the Z3 proof
/// `range_index.py` checks the window for every 64-bit range).
#[derive(Clone, Debug, Default)]
pub(crate) struct RangeIndex {
    /// Bit `c`: class `c` is not empty.
    classes: u64,
    buckets: Vec<Vec<(u64, u64, u32)>>,
}

impl RangeIndex {
    /// An empty range (`start == end`) goes to class 0: it overlaps
    /// `[qs, qe)` only when `qs < start < qe`, inside every window.
    pub(crate) fn class(start: u64, end: u64) -> usize {
        (63 - end.saturating_sub(start).max(1).leading_zeros()) as usize
    }

    /// The lowest start a range of class `class` that overlaps a query
    /// starting at `qs` may have.
    pub(crate) fn window_low(class: usize, qs: u64) -> u64 {
        match 1u64.checked_shl(class as u32 + 1) {
            Some(span) => qs.saturating_sub(span),
            None => 0,
        }
    }

    pub(crate) fn clear(&mut self) {
        let mut classes = self.classes;
        while classes != 0 {
            self.buckets[classes.trailing_zeros() as usize].clear();
            classes &= classes - 1;
        }
        self.classes = 0;
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.classes == 0
    }

    pub(crate) fn insert(&mut self, start: u64, end: u64, pos: u32) {
        let class = Self::class(start, end);
        if self.buckets.is_empty() {
            self.buckets.resize_with(64, Vec::new);
        }
        let bucket = &mut self.buckets[class];
        let at = bucket.partition_point(|&(s, _, _)| s <= start);
        bucket.insert(at, (start, end, pos));
        self.classes |= 1 << class;
    }

    /// Bulk-insert helper: appends without shifting; caller MUST call
    /// [`Self::finish_bulk`] before any query.
    #[inline]
    pub(crate) fn insert_unsorted(&mut self, start: u64, end: u64, pos: u32) {
        let class = Self::class(start, end);
        if self.buckets.is_empty() {
            self.buckets.resize_with(64, Vec::new);
        }
        self.buckets[class].push((start, end, pos));
        self.classes |= 1 << class;
    }

    /// Restores sorted-by-start order across all non-empty buckets after
    /// [`Self::insert_unsorted`] calls.
    pub(crate) fn finish_bulk(&mut self) {
        let mut classes = self.classes;
        while classes != 0 {
            let class = classes.trailing_zeros() as usize;
            classes &= classes - 1;
            self.buckets[class].sort_unstable_by_key(|&(s, _, _)| s);
        }
    }

    /// Calls `visit` with the position of every range that overlaps
    /// `[start, end)`, in no particular order, until it returns `false`.
    /// `false` when a call returned `false`.
    pub(crate) fn overlapping(&self, start: u64, end: u64, mut visit: impl FnMut(u32) -> bool) -> bool {
        let mut classes = self.classes;
        while classes != 0 {
            let class = classes.trailing_zeros() as usize;
            classes &= classes - 1;
            let bucket = &self.buckets[class];
            let low = Self::window_low(class, start);
            let from = bucket.partition_point(|&(s, _, _)| s < low);
            for &(s, e, pos) in &bucket[from..] {
                if s >= end {
                    break;
                }
                if e > start && !visit(pos) {
                    return false;
                }
            }
        }
        true
    }

    /// The lowest position of a range overlapping `[start, end)` that
    /// `keep` holds for.
    pub(crate) fn first(&self, start: u64, end: u64, mut keep: impl FnMut(u32) -> bool) -> Option<u32> {
        let mut first: Option<u32> = None;
        self.overlapping(start, end, |pos| {
            if first.is_none_or(|first| pos < first) && keep(pos) {
                first = Some(pos);
            }
            true
        });
        first
    }

    /// Whether a range overlapping `[start, end)` holds `keep`.
    pub(crate) fn any(&self, start: u64, end: u64, mut keep: impl FnMut(u32) -> bool) -> bool {
        !self.overlapping(start, end, |pos| !keep(pos))
    }
}

/// Values computed once per key within one compute encoder (F2), keyed by
/// the address of the command they were computed from. Each value is
/// stamped with the `metal_compute_encode_v2::provenance_epoch` read
/// before it was computed and is computed again once that epoch moved: a
/// list proves sole backing (`DispatchAccess::require_sole_backing`), and
/// a decommit may publish its release marker while the encoder is planned
/// (W12-244b Astra Max P1).
///
/// F2 alone ([`Self::default`]) hashes its keys and is dropped with its
/// encoder, as before W12-244. `VICTORY_METAL_COMPUTE_ENCODE_V2`
/// ([`Self::sorted`]) keeps a list sorted by address (an encoder holds a
/// few dozen), searched by bisection, whose room [`Self::drain`] keeps for
/// the next encoder.
pub(crate) struct PtrMemo<T> {
    store: Store<T>,
    epoch: fn() -> u64,
    pub(crate) computed: u64,
    pub(crate) reused: u64,
}

enum Store<T> {
    Map(HashMap<usize, (u64, T)>),
    Sorted(Vec<(usize, u64, T)>),
    Flat(FlatTable<T>),
}

/// Power-of-two open-addressed flat table keyed by non-zero pointer address
/// (`VICTORY_METAL_COMPUTE_ENCODE_V3`): O(1) lookup/insert with zero linear
/// `Vec::insert` memmoves, and O(used) `drain` keeping capacity across encoders.
struct FlatTable<T> {
    /// `key == 0` marks an empty slot.
    slots: Vec<(usize, u64, Option<T>)>,
    /// Indices of occupied slots so `drain` touches only live entries.
    occupied: Vec<u32>,
}

impl<T> FlatTable<T> {
    fn new() -> Self {
        Self { slots: Vec::new(), occupied: Vec::new() }
    }

    #[inline]
    fn hash(address: usize) -> usize {
        // Fibonacci hash of pointer address (shifted right by alignment bits).
        let x = (address as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (x ^ (x >> 32)) as usize
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(64);
        let mask = new_cap - 1;
        let mut new_slots: Vec<(usize, u64, Option<T>)> = Vec::with_capacity(new_cap);
        new_slots.resize_with(new_cap, || (0, 0, None));
        let mut new_occupied = Vec::with_capacity(self.occupied.len());
        for idx in self.occupied.drain(..) {
            let (key, epoch, val) = std::mem::take(&mut self.slots[idx as usize]);
            if key == 0 {
                continue;
            }
            let mut at = Self::hash(key) & mask;
            while new_slots[at].0 != 0 {
                at = (at + 1) & mask;
            }
            new_slots[at] = (key, epoch, val);
            new_occupied.push(at as u32);
        }
        self.slots = new_slots;
        self.occupied = new_occupied;
    }

    #[inline]
    fn get(&self, address: usize, epoch: u64) -> Option<&T> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut at = Self::hash(address) & mask;
        loop {
            let slot = &self.slots[at];
            if slot.0 == 0 {
                return None;
            }
            if slot.0 == address {
                return (slot.1 == epoch).then_some(slot.2.as_ref()).flatten();
            }
            at = (at + 1) & mask;
        }
    }

    fn get_or_insert_with(
        &mut self, address: usize, epoch: u64, make: impl FnOnce() -> T, computed: &mut u64, reused: &mut u64,
    ) -> &T {
        debug_assert_ne!(address, 0, "Rust reference address is never null");
        if self.occupied.len() * 2 >= self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut at = Self::hash(address) & mask;
        loop {
            let key = self.slots[at].0;
            if key == 0 {
                *computed += 1;
                self.slots[at] = (address, epoch, Some(make()));
                self.occupied.push(at as u32);
                return self.slots[at].2.as_ref().unwrap();
            }
            if key == address {
                let slot = &mut self.slots[at];
                if slot.1 == epoch && slot.2.is_some() {
                    *reused += 1;
                } else {
                    *computed += 1;
                    slot.1 = epoch;
                    slot.2 = Some(make());
                }
                return self.slots[at].2.as_ref().unwrap();
            }
            at = (at + 1) & mask;
        }
    }

    fn insert_stamped(&mut self, address: usize, epoch: u64, value: T, computed: &mut u64) -> Option<T> {
        debug_assert_ne!(address, 0, "Rust reference address is never null");
        if self.occupied.len() * 2 >= self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut at = Self::hash(address) & mask;
        loop {
            let key = self.slots[at].0;
            if key == 0 {
                *computed += 1;
                self.slots[at] = (address, epoch, Some(value));
                self.occupied.push(at as u32);
                return None;
            }
            if key == address {
                *computed += 1;
                self.slots[at].1 = epoch;
                return self.slots[at].2.replace(value);
            }
            at = (at + 1) & mask;
        }
    }

    fn drain(&mut self, mut done: impl FnMut(T)) {
        for idx in self.occupied.drain(..) {
            let slot = &mut self.slots[idx as usize];
            slot.0 = 0;
            if let Some(value) = slot.2.take() {
                done(value);
            }
        }
    }

    fn trim(&mut self, entries: usize) {
        let cap_limit = entries.saturating_mul(2).next_power_of_two();
        if self.slots.len() > cap_limit {
            self.slots.clear();
            self.slots.shrink_to(cap_limit);
            self.occupied.clear();
        }
        self.occupied.shrink_to(entries);
    }

    #[cfg(test)]
    fn room(&self) -> usize {
        self.slots.len()
    }
}

/// O(1) ordinal-indexed memo (`Vec<(u64, Option<T>)>`), ready for disjoint
/// mutable slice partitioning (E5 Fork-Join). Capacity is retained across
/// encoders via [`Self::drain`].
#[allow(dead_code)]
pub(crate) struct OrdinalMemo<T> {
    slots: Vec<(u64, Option<T>)>,
    epoch: fn() -> u64,
    pub(crate) computed: u64,
    pub(crate) reused: u64,
}

impl<T> Default for OrdinalMemo<T> {
    fn default() -> Self {
        Self::new(crate::backend::metal_compute_encode_v2::provenance_epoch)
    }
}

#[allow(dead_code)]
impl<T> OrdinalMemo<T> {
    pub(crate) fn new(epoch: fn() -> u64) -> Self {
        Self { slots: Vec::new(), epoch, computed: 0, reused: 0 }
    }

    /// Ensures `len` empty slots exist, reusing existing capacity.
    pub(crate) fn prepare(&mut self, len: usize) {
        self.slots.clear();
        self.slots.resize_with(len, || (0, None));
        (self.computed, self.reused) = (0, 0);
    }

    #[inline]
    pub(crate) fn get(&self, ordinal: usize) -> Option<&T> {
        let epoch = (self.epoch)();
        let (stamped, value) = self.slots.get(ordinal)?;
        (*stamped == epoch).then_some(value.as_ref()).flatten()
    }

    pub(crate) fn get_or_insert_with(&mut self, ordinal: usize, make: impl FnOnce() -> T) -> &T {
        let epoch = (self.epoch)();
        if ordinal >= self.slots.len() {
            self.slots.resize_with(ordinal + 1, || (0, None));
        }
        let slot = &mut self.slots[ordinal];
        if slot.0 == epoch && slot.1.is_some() {
            self.reused += 1;
        } else {
            self.computed += 1;
            slot.0 = epoch;
            slot.1 = Some(make());
        }
        self.slots[ordinal].1.as_ref().unwrap()
    }

    /// Disjoint mutable slice access for future E5 parallel pre-encode.
    pub(crate) fn as_mut_slice(&mut self) -> &mut [(u64, Option<T>)] {
        &mut self.slots
    }

    pub(crate) fn drain(&mut self, mut done: impl FnMut(T)) {
        for (_, value) in self.slots.drain(..) {
            if let Some(value) = value {
                done(value);
            }
        }
        (self.computed, self.reused) = (0, 0);
    }

    pub(crate) fn trim(&mut self, entries: usize) {
        self.slots.shrink_to(entries);
    }

    #[cfg(test)]
    pub(crate) fn room(&self) -> usize {
        self.slots.capacity()
    }
}

impl<T> Default for PtrMemo<T> {
    fn default() -> Self {
        Self::with(Store::Map(HashMap::new()), crate::backend::metal_compute_encode_v2::provenance_epoch)
    }
}

impl<T> PtrMemo<T> {
    fn with(store: Store<T>, epoch: fn() -> u64) -> Self {
        Self { store, epoch, computed: 0, reused: 0 }
    }

    /// `VICTORY_METAL_COMPUTE_ENCODE_V2`'s memo: sorted, its room kept.
    pub(crate) fn sorted() -> Self {
        Self::with(Store::Sorted(Vec::new()), crate::backend::metal_compute_encode_v2::provenance_epoch)
    }

    /// `VICTORY_METAL_COMPUTE_ENCODE_V3`'s memo: O(1) flat open-addressed
    /// table, its room kept across encoders with zero linear memmoves.
    pub(crate) fn flat() -> Self {
        Self::with(Store::Flat(FlatTable::new()), crate::backend::metal_compute_encode_v2::provenance_epoch)
    }

    /// Tests: a flat memo reading its provenance from `epoch`.
    #[cfg(test)]
    pub(crate) fn flat_with_epoch(epoch: fn() -> u64) -> Self {
        Self::with(Store::Flat(FlatTable::new()), epoch)
    }

    /// Tests: a memo whose provenance never moves, sorted or not, so a
    /// test elsewhere moving the process's epoch cannot change its counts.
    #[cfg(test)]
    pub(crate) fn pinned(sorted: bool) -> Self {
        Self::with(if sorted { Store::Sorted(Vec::new()) } else { Store::Map(HashMap::new()) }, || 0)
    }

    /// Tests: a memo reading its provenance from `epoch`.
    #[cfg(test)]
    pub(crate) fn with_epoch(sorted: bool, epoch: fn() -> u64) -> Self {
        Self::with(if sorted { Store::Sorted(Vec::new()) } else { Store::Map(HashMap::new()) }, epoch)
    }

    pub(crate) fn get_or_insert_with<K>(&mut self, key: &K, make: impl FnOnce() -> T) -> &T {
        let address = std::ptr::from_ref(key) as usize;
        // Read before `make` runs: a change while it runs moves it.
        let epoch = (self.epoch)();
        match &mut self.store {
            Store::Map(values) => match values.entry(address) {
                std::collections::hash_map::Entry::Occupied(entry) => {
                    let entry = entry.into_mut();
                    if entry.0 == epoch {
                        self.reused += 1;
                    } else {
                        self.computed += 1;
                        *entry = (epoch, make());
                    }
                    &entry.1
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    self.computed += 1;
                    &entry.insert((epoch, make())).1
                }
            },
            Store::Sorted(values) => match values.binary_search_by_key(&address, |&(at, ..)| at) {
                Ok(at) => {
                    let entry = &mut values[at];
                    if entry.1 == epoch {
                        self.reused += 1;
                    } else {
                        self.computed += 1;
                        (entry.1, entry.2) = (epoch, make());
                    }
                    &values[at].2
                }
                Err(at) => {
                    self.computed += 1;
                    values.insert(at, (address, epoch, make()));
                    &values[at].2
                }
            },
            Store::Flat(table) => table.get_or_insert_with(address, epoch, make, &mut self.computed, &mut self.reused),
        }
    }

    /// The value of `key`, if computed at the current provenance (`shadow`
    /// checks of a memo hit).
    pub(crate) fn get<K>(&self, key: &K) -> Option<&T> {
        let address = std::ptr::from_ref(key) as usize;
        let epoch = (self.epoch)();
        match &self.store {
            Store::Map(values) => values.get(&address).filter(|entry| entry.0 == epoch).map(|entry| &entry.1),
            Store::Sorted(values) => values
                .binary_search_by_key(&address, |&(at, ..)| at)
                .ok()
                .map(|at| &values[at])
                .filter(|entry| entry.1 == epoch)
                .map(|entry| &entry.2),
            Store::Flat(table) => table.get(address, epoch),
        }
    }

    /// Inserts a pre-computed value stamped with `epoch` (used by E5 Fork-Join
    /// parallel pre-encode during its deterministic serial join phase).
    #[allow(dead_code)]
    pub(crate) fn insert_stamped<K>(&mut self, key: &K, epoch: u64, value: T) -> Option<T> {
        let address = std::ptr::from_ref(key) as usize;
        match &mut self.store {
            Store::Map(values) => {
                self.computed += 1;
                values.insert(address, (epoch, value)).map(|(_, old)| old)
            }
            Store::Sorted(values) => {
                self.computed += 1;
                match values.binary_search_by_key(&address, |&(at, ..)| at) {
                    Ok(at) => {
                        values[at].1 = epoch;
                        Some(std::mem::replace(&mut values[at].2, value))
                    }
                    Err(at) => {
                        values.insert(at, (address, epoch, value));
                        None
                    }
                }
            }
            Store::Flat(table) => table.insert_stamped(address, epoch, value, &mut self.computed),
        }
    }

    /// Empties the memo for another encoder, each value given to `done`;
    /// the room and nothing else is kept.
    pub(crate) fn drain(&mut self, mut done: impl FnMut(T)) {
        match &mut self.store {
            Store::Map(values) => values.drain().for_each(|(_, (_, value))| done(value)),
            Store::Sorted(values) => values.drain(..).for_each(|(_, _, value)| done(value)),
            Store::Flat(table) => table.drain(done),
        }
        (self.computed, self.reused) = (0, 0);
    }

    /// Room for at most `entries` values kept (an empty memo: one encoder of
    /// thousands of dispatches does not pin its room for every later one).
    pub(crate) fn trim(&mut self, entries: usize) {
        match &mut self.store {
            Store::Map(values) => values.shrink_to(entries),
            Store::Sorted(values) => values.shrink_to(entries),
            Store::Flat(table) => table.trim(entries),
        }
    }

    /// Tests: the values this memo has room for.
    #[cfg(test)]
    pub(crate) fn room(&self) -> usize {
        match &self.store {
            Store::Map(values) => values.capacity(),
            Store::Sorted(values) => values.capacity(),
            Store::Flat(table) => table.room(),
        }
    }

    /// Whether this is `VICTORY_METAL_COMPUTE_ENCODE_V2`'s sorted memo.
    #[allow(dead_code)]
    pub(crate) fn is_sorted(&self) -> bool {
        matches!(self.store, Store::Sorted(_))
    }

    /// Whether this memo keeps its capacity across encoders (`Sorted` or `Flat`).
    pub(crate) fn is_kept(&self) -> bool {
        matches!(self.store, Store::Sorted(_) | Store::Flat(_))
    }

    /// Whether this is `VICTORY_METAL_COMPUTE_ENCODE_V3`'s O(1) flat memo.
    pub(crate) fn is_flat(&self) -> bool {
        matches!(self.store, Store::Flat(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*: deterministic, no dependency.
    pub(crate) struct Rng(pub(crate) u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        pub(crate) fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn range(rng: &mut Rng) -> (u64, u64) {
        // Mostly small ranges in a small space (many overlaps), some huge
        // ones and some at the top of the address space.
        match rng.below(12) {
            // Empty: overlaps what strictly contains its point.
            11 => {
                let at = rng.below(1 << 12).max(1);
                (at, at)
            }
            0 => {
                let start = rng.below(1 << 20).max(1);
                (start, start.saturating_add(rng.below(u64::MAX / 2).max(1)))
            }
            1 => {
                let start = u64::MAX - rng.below(1 << 12) - 1;
                (start, start.saturating_add(rng.below(1 << 13).max(1)))
            }
            _ => {
                let start = rng.below(1 << 12).max(1);
                let class = 1 + rng.below(12);
                (start, start + rng.below(1 << class).max(1))
            }
        }
    }

    #[test]
    fn parse_is_opt_in() {
        for on in ["1", "on", "TRUE", " true "] {
            assert!(parse(Some(on)));
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("2"), Some("yes")] {
            assert!(!parse(off));
        }
    }

    #[test]
    fn class_window_bounds_every_overlap() {
        assert_eq!(RangeIndex::class(10, 11), 0);
        assert_eq!(RangeIndex::class(10, 13), 1);
        assert_eq!(RangeIndex::class(0, 1 << 63), 63);
        assert_eq!(RangeIndex::class(1, u64::MAX), 63);
        assert_eq!(RangeIndex::class(7, 7), 0);
        assert_eq!(RangeIndex::window_low(63, u64::MAX), 0);
        assert_eq!(RangeIndex::window_low(2, 100), 92);
        assert_eq!(RangeIndex::window_low(2, 3), 0);
    }

    /// Differential: the index finds exactly the scan's overlaps, and the
    /// scan's first position under a filter.
    #[test]
    fn index_matches_linear_scan_randomized() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for round in 0..300 {
            let mut index = RangeIndex::default();
            let mut ranges = Vec::new();
            let n = rng.below(80) as u32;
            for pos in 0..n {
                let (s, e) = range(&mut rng);
                index.insert(s, e, pos);
                ranges.push((s, e));
            }
            for _ in 0..60 {
                let (qs, qe) = range(&mut rng);
                let mut want: Vec<u32> = ranges.iter().enumerate()
                    .filter(|&(_, &(s, e))| s < qe && qs < e).map(|(p, _)| p as u32).collect();
                let mut got = Vec::new();
                assert!(index.overlapping(qs, qe, |p| { got.push(p); true }));
                got.sort_unstable();
                want.sort_unstable();
                assert_eq!(got, want, "round {round} query {qs}..{qe}");
                let odd = |p: u32| p % 2 == 1;
                assert_eq!(index.first(qs, qe, odd), want.iter().copied().find(|&p| odd(p)));
                assert_eq!(index.any(qs, qe, odd), want.iter().any(|&p| odd(p)));
            }
            index.clear();
            assert!(index.is_empty());
            assert!(index.overlapping(1, u64::MAX, |_| panic!("cleared")));
        }
    }

    #[test]
    fn overlapping_stops_early() {
        let mut index = RangeIndex::default();
        for pos in 0..10 {
            index.insert(100, 200, pos);
        }
        let mut seen = 0;
        assert!(!index.overlapping(150, 160, |_| { seen += 1; seen < 3 }));
        assert_eq!(seen, 3);
    }

    #[test]
    fn memo_computes_once_per_key() {
        let keys = [1u8, 2, 3];
        let mut memo = PtrMemo::pinned(false);
        let mut calls = 0;
        for _ in 0..3 {
            for key in &keys {
                let value = *memo.get_or_insert_with(key, || { calls += 1; *key * 10 });
                assert_eq!(value, *key * 10);
            }
        }
        assert_eq!((calls, memo.computed, memo.reused), (3, 3, 6));
    }
}
