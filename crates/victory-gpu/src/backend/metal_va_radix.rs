//! A two-level radix index over the fast windows of one deferred refresh
//! (`VICTORY_METAL_RADIX_VA_CACHE=1`, default off).
//!
//! [`super::metal_fast_slots::FastWindows`] finds the window of a request
//! with an ordered-map walk over up to four windows below it, then reads the
//! mapping versions of the window's check range into a vector twice. Most
//! ordinary buffer misses of a refresh land in a few upload-ring windows the
//! refresh already filled. This index keys every window by the 2 MiB chunks
//! (`va >> 21`) its coverage touches: a chunk only one window touches
//! answers in two array reads, and the window is validated as
//! `FastWindows::lookup` validates it (mapping versions read on both sides
//! of the wrapper's liveness and the check range's
//! [`crate::descriptor::SlotMemory`]), and more strictly: the mapping
//! versions must also equal those read when the window was indexed.
//!
//! A hit is the hit the fast windows give for the same request. The index
//! follows every fill of the fast windows ([`RadixWindows::follow`]): their
//! restarts, and windows it never answers for (indexed while a writer was
//! inside, gone stale here, or over more than [`MAX_CHUNKS`] chunks) but
//! which the fast walk still sees. A window answers only when no window the
//! fast windows may hold starts in `(start, va]`: their walk down from `va`
//! then meets it first. A chunk two windows touch never answers. Past its
//! leaves or window ids the index answers nothing until the next restart.
//!
//! What a hit depends on, and what invalidates it:
//! - the request `[va, va + bytes)` lies inside the window's coverage
//!   (`checked_add`; a wrapping request misses);
//! - the mapping versions over the check range: an odd one (a writer
//!   inside) misses, a change since the window was indexed drops it, a
//!   change between the reads around the other checks misses;
//! - `SlotMemory::for_range(check)`: provenance epoch, mapping overlap epoch
//!   and wrapper generations (any remap, registration, release or wrapper
//!   eviction notice there makes the window stale and drops it);
//! - the wrapper's liveness.
//!
//! Requests over holes are answered before any window lookup
//! (`descriptor_window_from`), as with the index off.
//!
//! By default, like the fast windows, the index lives for one refresh on one
//! thread: its clones keep wrappers referenced, so it is cleared when the
//! refresh ends. Under `VICTORY_METAL_ORDINARY_FAST_V4=1`, `PersistentWindows`
//! may carry it across boundaries on the submit thread and clears it whenever
//! `PersistentWindows` clears or prunes idle windows (including before
//! `reclaim_wrapped_at_boundary` inspects `Chunks`, on `retire_title_backing`,
//! and on shutdown).

use super::metal_fast_slots::{Fill, Hit, Lookup, Validity};

/// Chunks are 2 MiB of title address space.
const CHUNK_SHIFT: u32 = 21;
/// A leaf holds 512 chunks: 1 GiB.
const LEAF_SHIFT: u32 = 9;
const LEAF_LEN: usize = 1 << LEAF_SHIFT;
/// Leaves before the index answers nothing until the next restart.
const MAX_LEAVES: usize = 64;
/// Window ids (replaced ones included) before the index answers nothing
/// until the next restart.
const MAX_WINDOWS: usize = 4 * super::metal_fast_slots::CAPACITY;
/// Wider windows (2 GiB) are not put in chunks: kept by their start only.
const MAX_CHUNKS: u64 = 1024;
/// Wide windows before the index answers nothing until the next restart.
const MAX_WIDE: usize = 64;

/// Whether `VICTORY_METAL_RADIX_VA_CACHE` turns the index on (read once).
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_METAL_RADIX_VA_CACHE").ok().as_deref()))
}

/// Off unless `1`, `on` or `true` (trimmed, any case).
fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// Which windows touch a chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Slot {
    Empty,
    One(u32),
    /// Two or more: left to the fast windows.
    Many,
}

type Leaf = Box<[Slot; LEAF_LEN]>;

/// A window the fast windows hold (or held: stale there, they drop it on
/// their own).
struct Window<B, V> {
    fill: Fill<B>,
    /// The mapping versions over its check range when it was indexed;
    /// `None`: it never answers here (a writer was inside, or it went stale).
    mapping: Option<V>,
    /// The lowest start, above this window's, of a window whose coverage
    /// holds that start inside this one's; requests at or past it miss.
    next: u64,
    /// W12-259b: set on a radix lookup hit so `FastWindows` idle/touch tracking
    /// syncs once per boundary with zero per-hit BTree descents.
    hit: bool,
}

/// Windows by chunk; `V` is the mapping version ([`Validity::Version`]).
pub(super) struct RadixWindows<B, V> {
    /// Leaves by `chunk >> LEAF_SHIFT`.
    leaves: Vec<(u64, Leaf)>,
    /// Windows by id; `None` once replaced (gone from the fast windows too).
    windows: Vec<Option<Window<B, V>>>,
    /// Coverages over more than [`MAX_CHUNKS`] chunks.
    wide: Vec<(u64, u64)>,
    /// Past a limit: nothing answers until [`Self::clear`].
    disabled: bool,
}

impl<B, V: PartialEq> RadixWindows<B, V> {
    pub(super) const fn new() -> Self {
        Self { leaves: Vec::new(), windows: Vec::new(), wide: Vec::new(), disabled: false }
    }

    /// Drops every window and the wrappers they reference: the fast windows
    /// started again (or the refresh began or ended).
    pub(super) fn clear(&mut self) {
        self.leaves.clear();
        self.windows.clear();
        self.wide.clear();
        self.disabled = false;
    }

    /// Answers nothing until the next [`Self::clear`]; the wrappers go now.
    fn disable(&mut self) {
        self.clear();
        self.disabled = true;
    }

    fn slot(&self, chunk: u64) -> Slot {
        let top = chunk >> LEAF_SHIFT;
        self.leaves.iter().find(|(key, _)| *key == top)
            .map_or(Slot::Empty, |(_, leaf)| leaf[(chunk as usize) & (LEAF_LEN - 1)])
    }

    /// The slot of `chunk`, its leaf made if needed; `None` past
    /// [`MAX_LEAVES`].
    fn slot_mut(leaves: &mut Vec<(u64, Leaf)>, chunk: u64) -> Option<&mut Slot> {
        let top = chunk >> LEAF_SHIFT;
        let at = match leaves.iter().position(|(key, _)| *key == top) {
            Some(at) => at,
            None if leaves.len() < MAX_LEAVES => {
                leaves.push((top, Box::new([Slot::Empty; LEAF_LEN])));
                leaves.len() - 1
            }
            None => return None,
        };
        Some(&mut leaves[at].1[(chunk as usize) & (LEAF_LEN - 1)])
    }

    /// Relates window `id` to a new window over `[start, end)`: drops it
    /// when the new one has its start (the fast windows replace it), lowers
    /// its `next` when the new start lies inside it, and gives the start
    /// above the new one's that the new window must stop at (`u64::MAX`:
    /// none).
    fn relate(&mut self, id: u32, (start, end): (u64, u64)) -> u64 {
        let entry = &mut self.windows[id as usize];
        let Some(window) = entry.as_mut() else { return u64::MAX };
        let (old_start, old_end) = window.fill.coverage;
        if old_start == start {
            *entry = None;
        } else if old_start < start && start < old_end {
            window.next = window.next.min(start);
        } else if start < old_start && old_start < end {
            return old_start;
        }
        u64::MAX
    }

    /// [`Self::relate`] over every window.
    fn relate_all(&mut self, coverage: (u64, u64)) -> u64 {
        (0..self.windows.len() as u32).fold(u64::MAX, |next, id| next.min(self.relate(id, coverage)))
    }

    /// Follows a fill of the fast windows: `restarted` as
    /// `FastWindows::fill` returned it, `mapping` the versions over the
    /// fill's check range read after it was resolved (`None` while a writer
    /// is inside: known, never answered for). A window with the same
    /// coverage start replaces the one there, as in the fast windows.
    pub(super) fn follow(&mut self, fill: Fill<B>, mapping: Option<V>, restarted: bool) {
        if restarted { self.clear(); }
        if self.disabled { return; }
        let coverage @ (start, end) = fill.coverage;
        self.wide.retain(|wide| wide.0 != start);
        if start >= end || self.windows.len() >= MAX_WINDOWS { return self.disable(); }
        let (first, last) = (start >> CHUNK_SHIFT, (end - 1) >> CHUNK_SHIFT);
        if last - first >= MAX_CHUNKS {
            // Only a window at its start is replaced; windows its start lies
            // in look it up at each request.
            match self.slot(first) {
                Slot::Empty => {}
                Slot::One(old) => { self.relate(old, coverage); }
                Slot::Many => { self.relate_all(coverage); }
            }
            if self.wide.len() >= MAX_WIDE { return self.disable(); }
            self.wide.push(coverage);
            return;
        }
        // Every window that shares its start or overlaps it shares a chunk.
        let mut next = u64::MAX;
        let mut many = false;
        for chunk in first..=last {
            match self.slot(chunk) {
                Slot::Empty => {}
                Slot::One(old) => next = next.min(self.relate(old, coverage)),
                Slot::Many => many = true,
            }
        }
        if many { next = next.min(self.relate_all(coverage)); }
        let id = self.windows.len() as u32;
        self.windows.push(Some(Window { fill, mapping, next, hit: false }));
        for chunk in first..=last {
            let Some(slot) = Self::slot_mut(&mut self.leaves, chunk) else {
                // Out of leaves: never half the window.
                return self.disable();
            };
            *slot = match *slot {
                Slot::Empty => Slot::One(id),
                Slot::One(old) if self.windows[old as usize].is_none() => Slot::One(id),
                Slot::One(_) | Slot::Many => Slot::Many,
            };
        }
    }

    /// The window the request's chunk names alone, if the fast windows
    /// would answer it too and it still holds and covers the request: the
    /// checks of `FastWindows::lookup`, and the mapping versions it was
    /// indexed under.
    pub(super) fn lookup(&mut self, va: u64, bytes: u64, validity: &impl Validity<B, Version = V>) -> Lookup<B>
    where B: Clone {
        let Some(end) = va.checked_add(bytes) else { return Lookup::Miss };
        let Slot::One(id) = self.slot(va >> CHUNK_SHIFT) else { return Lookup::Miss };
        let Some(window) = self.windows[id as usize].as_ref() else { return Lookup::Miss };
        let fill = &window.fill;
        let Some(indexed) = window.mapping.as_ref() else { return Lookup::Miss };
        if va < fill.coverage.0 || end > fill.coverage.1 || va >= window.next { return Lookup::Miss; }
        // A wide window starting in between comes first in the fast walk.
        if self.wide.iter().any(|&(start, _)| fill.coverage.0 < start && start <= va) { return Lookup::Miss; }
        let (at, len) = (fill.check.0, fill.check.1 - fill.check.0);
        let Some(before) = validity.mapping(at, len) else { return Lookup::Miss };
        if before != *indexed || !validity.live(&fill.buffer) || validity.memory(at, len) != fill.memory {
            // Still held by the fast windows until their own walk drops it.
            if let Some(window) = self.windows[id as usize].as_mut() { window.mapping = None; }
            return Lookup::Stale;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if validity.mapping(at, len).as_ref() != Some(&before) { return Lookup::Miss; }
        let window = self.windows[id as usize].as_mut().unwrap();
        window.hit = true;
        let fill = &window.fill;
        Lookup::Hit(Hit {
            buffer: fill.buffer.clone(),
            offset: fill.offset + (va - fill.coverage.0),
            check: fill.check,
            memory: fill.memory,
            direct: fill.direct,
        })
    }

    /// Lock-free read-only lookup for parallel workers (`VICTORY_METAL_PARALLEL_SYNC_HEAP`).
    /// Never mutates `window.hit` or `window.mapping`; on hit returns `Some((Hit<B>, coverage_start))`
    /// so post-join commit can record LRU touches deterministically.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn lookup_readonly(&self, va: u64, bytes: u64, validity: &impl Validity<B, Version = V>) -> Option<(Hit<B>, u64)>
    where B: Clone {
        let end = va.checked_add(bytes)?;
        let Slot::One(id) = self.slot(va >> CHUNK_SHIFT) else { return None };
        let window = self.windows[id as usize].as_ref()?;
        let fill = &window.fill;
        let indexed = window.mapping.as_ref()?;
        if va < fill.coverage.0 || end > fill.coverage.1 || va >= window.next { return None; }
        if self.wide.iter().any(|&(start, _)| fill.coverage.0 < start && start <= va) { return None; }
        let (at, len) = (fill.check.0, fill.check.1 - fill.check.0);
        let before = validity.mapping(at, len)?;
        if before != *indexed || !validity.live(&fill.buffer) || validity.memory(at, len) != fill.memory {
            return None;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if validity.mapping(at, len).as_ref() != Some(&before) { return None; }
        Some((
            Hit {
                buffer: fill.buffer.clone(),
                offset: fill.offset + (va - fill.coverage.0),
                check: fill.check,
                memory: fill.memory,
                direct: fill.direct,
            },
            fill.coverage.0,
        ))
    }

    /// W12-259b: drains coverage starts of all windows hit via [`Self::lookup`]
    /// during this boundary and resets their hit flags.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn drain_hit_starts(&mut self, mut each: impl FnMut(u64)) {
        for window in self.windows.iter_mut().flatten() {
            if std::mem::take(&mut window.hit) {
                each(window.fill.coverage.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::metal_fast_slots::{FastWindows, CAPACITY};
    use crate::descriptor::SlotMemory;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const BASE: u64 = 1 << 36;

    #[derive(Clone, Debug, PartialEq)]
    struct Wrapper { id: u32 }

    /// Title memory as the epochs see it: provenance, overlap and wrapper
    /// generations per 4 MiB bucket, a mapping sequence per bucket and
    /// wrappers' liveness.
    #[derive(Default)]
    struct World {
        provenance: RefCell<HashMap<u64, u64>>,
        overlap: RefCell<HashMap<u64, u64>>,
        wrappers: RefCell<HashMap<u64, u64>>,
        mapping: RefCell<HashMap<u64, u64>>,
        dead: RefCell<Vec<u32>>,
        reads: Cell<u32>,
    }

    fn bump(map: &RefCell<HashMap<u64, u64>>, at: u64, len: u64, by: u64) {
        for bucket in at >> 22..=(at + len - 1) >> 22 {
            *map.borrow_mut().entry(bucket).or_default() += by;
        }
    }

    fn mix(map: &RefCell<HashMap<u64, u64>>, at: u64, len: u64) -> u64 {
        let map = map.borrow();
        (at >> 22..=(at + len - 1) >> 22).fold(0, |m: u64, b| m.rotate_left(7) ^ map.get(&b).copied().unwrap_or(0))
    }

    impl Validity<Wrapper> for World {
        type Version = u64;
        fn mapping(&self, at: u64, len: u64) -> Option<u64> {
            self.reads.set(self.reads.get() + 1);
            let map = self.mapping.borrow();
            let mut sum = 0u64;
            for bucket in at >> 22..=(at + len - 1) >> 22 {
                let seq = map.get(&bucket).copied().unwrap_or(0);
                if seq & 1 != 0 { return None; }
                sum += seq;
            }
            Some(sum)
        }
        fn memory(&self, at: u64, len: u64) -> SlotMemory {
            let title = mix(&self.provenance, at, len).rotate_left(17) ^ mix(&self.overlap, at, len);
            SlotMemory { title, wrappers: mix(&self.wrappers, at, len) }
        }
        fn live(&self, buffer: &Wrapper) -> bool { !self.dead.borrow().contains(&buffer.id) }
    }

    fn fill(world: &World, id: u32, va: u64, offset: u64, len: u64, check: (u64, u64)) -> Fill<Wrapper> {
        let memory = world.memory(check.0, check.1 - check.0);
        Fill::new(va, 256, Wrapper { id }, offset, len, check, memory, false).unwrap().with_direct(true)
    }

    /// A 2 MiB wrapper at `BASE`, valid over it.
    fn ring(world: &World) -> Fill<Wrapper> { fill(world, 1, BASE + 64 * KIB, 64 * KIB, 2 * MIB, (BASE, BASE + 2 * MIB)) }

    type Radix = RadixWindows<Wrapper, u64>;

    fn index(radix: &mut Radix, world: &World, fill: Fill<Wrapper>) {
        let mapping = world.mapping(fill.check.0, fill.check.1 - fill.check.0);
        radix.follow(fill, mapping, false);
    }

    fn indexed(world: &World, fills: &[Fill<Wrapper>]) -> Radix {
        let mut radix = RadixWindows::new();
        for f in fills { index(&mut radix, world, f.clone()); }
        radix
    }

    fn hit(lookup: Lookup<Wrapper>) -> Hit<Wrapper> {
        match lookup { Lookup::Hit(hit) => hit, other => panic!("expected a hit, got {other:?}") }
    }

    #[test]
    fn requests_inside_a_window_hit_at_their_own_offsets() {
        let world = World::default();
        let mut radix = indexed(&world, &[ring(&world)]);
        let next = hit(radix.lookup(BASE + 64 * KIB + 256, 256, &world));
        assert_eq!((next.buffer.id, next.offset, next.check, next.direct), (1, 64 * KIB + 256, (BASE, BASE + 2 * MIB), true));
        assert_eq!(hit(radix.lookup(BASE, 64 * KIB, &world)).offset, 0);
        assert_eq!(hit(radix.lookup(BASE + 2 * MIB - 256, 256, &world)).offset, 2 * MIB - 256);
    }

    #[test]
    fn a_window_over_many_chunks_answers_in_each() {
        let world = World::default();
        // A 9 MiB stable wrapper starting mid-chunk: chunks 0..=4 from BASE.
        let check = (BASE + MIB, BASE + 10 * MIB);
        let mut radix = indexed(&world, &[fill(&world, 5, BASE + MIB, 0, 9 * MIB, check)]);
        for at in [BASE + MIB, BASE + 3 * MIB + 7, BASE + 6 * MIB, BASE + 10 * MIB - 512] {
            let hit = hit(radix.lookup(at, 512, &world));
            assert_eq!((hit.buffer.id, hit.offset), (5, at - (BASE + MIB)));
        }
        // A request spanning chunks inside it hits too.
        assert_eq!(hit(radix.lookup(BASE + 2 * MIB - 128, 4 * MIB, &world)).offset, MIB - 128);
    }

    #[test]
    fn past_the_coverage_or_wrapping_misses() {
        let world = World::default();
        let mut radix = indexed(&world, &[ring(&world)]);
        assert_eq!(radix.lookup(BASE + 2 * MIB, 256, &world), Lookup::Miss);
        assert_eq!(radix.lookup(BASE + 2 * MIB - 128, 256, &world), Lookup::Miss, "straddles the end");
        assert_eq!(radix.lookup(BASE - 256, 256, &world), Lookup::Miss);
        assert_eq!(radix.lookup(BASE + 4 * KIB, u64::MAX, &world), Lookup::Miss, "va + bytes wraps");
        assert_eq!(radix.lookup(u64::MAX - 8, 256, &world), Lookup::Miss);
        assert_eq!(radix.lookup(u64::MAX, 0, &world), Lookup::Miss);
        // A window ending at the top of the chunk does not answer the next chunk.
        let mut radix = indexed(&world, &[fill(&world, 2, BASE + 2 * MIB, 0, 2 * MIB, (BASE + 2 * MIB, BASE + 4 * MIB))]);
        assert_eq!(radix.lookup(BASE + 4 * MIB, 256, &world), Lookup::Miss);
        assert_eq!(radix.lookup(BASE + 2 * MIB - 256, 256, &world), Lookup::Miss);
    }

    #[test]
    fn each_epoch_invalidates_at_once() {
        type Change = fn(&World);
        let changes: [(&str, Change); 5] = [
            ("provenance", |w| bump(&w.provenance, BASE + MIB, 4 * KIB, 1)),
            ("overlap", |w| bump(&w.overlap, BASE, 4 * KIB, 1)),
            ("wrappers", |w| bump(&w.wrappers, BASE + MIB, 4 * KIB, 1)),
            ("eviction", |w| w.dead.borrow_mut().push(1)),
            ("mapping", |w| bump(&w.mapping, BASE, 4 * KIB, 2)),
        ];
        for (what, change) in changes {
            let world = World::default();
            let mut radix = indexed(&world, &[ring(&world)]);
            hit(radix.lookup(BASE + 4 * KIB, 256, &world));
            change(&world);
            assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Stale, "{what}");
            assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Miss, "{what}: dropped");
        }
    }

    #[test]
    fn a_change_elsewhere_keeps_the_window() {
        let world = World::default();
        let mut radix = indexed(&world, &[ring(&world)]);
        bump(&world.provenance, BASE + 64 * MIB, 4 * KIB, 1);
        bump(&world.wrappers, BASE + 64 * MIB, 4 * KIB, 1);
        hit(radix.lookup(BASE + 4 * KIB, 256, &world));
    }

    #[test]
    fn a_mapping_change_in_progress_or_in_between_misses() {
        let world = World::default();
        let mut radix = indexed(&world, &[ring(&world)]);
        bump(&world.mapping, BASE, 4 * KIB, 1);
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Miss, "odd sequence: a writer is inside");
        bump(&world.mapping, BASE, 4 * KIB, 1);
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Stale, "finished: not the indexed mapping");
        // Not indexed while a writer is inside.
        bump(&world.mapping, BASE, 4 * KIB, 1);
        let mut radix = indexed(&world, &[ring(&world)]);
        assert!(radix.windows[0].as_ref().is_some_and(|window| window.mapping.is_none()));
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Miss);
        bump(&world.mapping, BASE, 4 * KIB, 1);
        let mut radix = indexed(&world, &[ring(&world)]);
        hit(radix.lookup(BASE + 4 * KIB, 256, &world));

        /// A writer that finishes between the two version reads.
        struct Racing<'a>(&'a World, Cell<bool>);
        impl Validity<Wrapper> for Racing<'_> {
            type Version = u64;
            fn mapping(&self, at: u64, len: u64) -> Option<u64> {
                let version = self.0.mapping(at, len);
                if !self.1.replace(true) { bump(&self.0.mapping, at, 1, 2); }
                version
            }
            fn memory(&self, at: u64, len: u64) -> SlotMemory { self.0.memory(at, len) }
            fn live(&self, buffer: &Wrapper) -> bool { self.0.live(buffer) }
        }
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &Racing(&world, Cell::new(false))), Lookup::Miss);
        // The change finished: the window no longer answers.
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Stale);
    }

    #[test]
    fn a_window_filled_against_other_memory_never_answers() {
        let world = World::default();
        let stale = ring(&world);
        bump(&world.provenance, BASE, 4 * KIB, 1);
        let mut radix = indexed(&world, &[stale]);
        assert_eq!(radix.lookup(BASE + 256, 256, &world), Lookup::Stale);
    }

    #[test]
    fn a_chunk_two_windows_touch_is_left_to_the_fast_windows() {
        let world = World::default();
        let a = ring(&world);
        // A second wrapper over the upper half of the same chunk and the next.
        let b = fill(&world, 3, BASE + MIB, 0, 2 * MIB, (BASE + MIB, BASE + 3 * MIB));
        let mut radix = indexed(&world, &[a, b]);
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Miss);
        assert_eq!(radix.lookup(BASE + MIB + 4 * KIB, 256, &world), Lookup::Miss);
        // The next chunk only `b` touches.
        assert_eq!(hit(radix.lookup(BASE + 2 * MIB + 4 * KIB, 256, &world)).buffer.id, 3);
    }

    #[test]
    fn a_window_at_the_same_start_replaces_the_old_one() {
        let world = World::default();
        let mut radix = indexed(&world, &[ring(&world)]);
        bump(&world.wrappers, BASE, 4 * KIB, 1);
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Stale);
        // Resolved again: a new wrapper at the same start.
        index(&mut radix, &world, fill(&world, 7, BASE + 64 * KIB, 64 * KIB, 2 * MIB, (BASE, BASE + 2 * MIB)));
        assert_eq!(hit(radix.lookup(BASE + 4 * KIB, 256, &world)).buffer.id, 7);
        // Replaced while the old one still looked live.
        index(&mut radix, &world, fill(&world, 8, BASE + 64 * KIB, 64 * KIB, 2 * MIB, (BASE, BASE + 2 * MIB)));
        assert_eq!(hit(radix.lookup(BASE + 4 * KIB, 256, &world)).buffer.id, 8);
        // In a chunk another window touches too, the old one is still found
        // and replaced: the chunk it alone touches answers the new one.
        let a = fill(&world, 1, BASE + MIB, 0, 2 * MIB, (BASE + MIB, BASE + 3 * MIB));
        let mut radix = indexed(&world, &[ring(&world), a]);
        assert_eq!(hit(radix.lookup(BASE + 2 * MIB + 4 * KIB, 256, &world)).buffer.id, 1);
        index(&mut radix, &world, fill(&world, 9, BASE + MIB, 0, 2 * MIB, (BASE + MIB, BASE + 3 * MIB)));
        assert_eq!(hit(radix.lookup(BASE + 2 * MIB + 4 * KIB, 256, &world)).buffer.id, 9);
    }

    #[test]
    fn clearing_drops_every_window_and_limits_answer_nothing_until_then() {
        let world = World::default();
        let mut radix = indexed(&world, &[ring(&world)]);
        radix.clear();
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Miss);
        // Past the leaves a fill is never half-indexed: nothing answers.
        for i in 0..MAX_LEAVES as u64 + 1 {
            let at = BASE + i * GIB;
            index(&mut radix, &world, fill(&world, i as u32, at, 0, 64 * KIB, (at, at + 64 * KIB)));
        }
        assert!(radix.disabled && radix.leaves.is_empty() && radix.windows.is_empty());
        index(&mut radix, &world, ring(&world));
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Miss, "until the fast windows start again");
        let mapping = world.mapping(BASE, 2 * MIB);
        radix.follow(ring(&world), mapping, true);
        assert_eq!(hit(radix.lookup(BASE + 4 * KIB, 256, &world)).buffer.id, 1);
        // So past the window ids, replaced ones included.
        let mut radix: Radix = RadixWindows::new();
        for i in 0..MAX_WINDOWS as u32 { index(&mut radix, &world, fill(&world, i, BASE, 0, 64 * KIB, (BASE, BASE + 64 * KIB))); }
        assert_eq!(hit(radix.lookup(BASE + 4 * KIB, 256, &world)).buffer.id, MAX_WINDOWS as u32 - 1);
        index(&mut radix, &world, ring(&world));
        assert!(radix.disabled);
        assert_eq!(radix.lookup(BASE + 4 * KIB, 256, &world), Lookup::Miss);
    }

    #[test]
    fn a_hit_is_what_the_fast_windows_answer() {
        let world = World::default();
        let fills = [
            ring(&world),
            fill(&world, 2, BASE + 8 * MIB, 0, 6 * MIB, (BASE + 8 * MIB, BASE + 14 * MIB)),
            fill(&world, 3, BASE + 13 * MIB, MIB, 3 * MIB, (BASE + 12 * MIB, BASE + 15 * MIB)),
        ];
        let mut both = Both::new();
        for f in &fills { both.fill(&world, f.clone()); }
        let mut hits = 0;
        for step in 0..(16 * MIB / (64 * KIB)) {
            let va = BASE + step * 64 * KIB + 32;
            for bytes in [256, 64 * KIB, 3 * MIB] {
                hits += u32::from(matches!(both.lookup(&world, va, bytes).0, Lookup::Hit(_)));
            }
        }
        assert!(hits > 100, "{hits}");
    }

    /// The fast windows and the index as `fast_fill` and `fast_window_if`
    /// drive them.
    struct Both { fast: FastWindows<Wrapper>, radix: Radix }

    impl Both {
        fn new() -> Self { Self { fast: FastWindows::default(), radix: RadixWindows::new() } }

        fn fill(&mut self, world: &World, fill: Fill<Wrapper>) {
            let mapping = world.mapping(fill.check.0, fill.check.1 - fill.check.0);
            let restarted = self.fast.fill(fill.clone());
            self.radix.follow(fill, mapping, restarted);
        }

        /// The index's answer and the fast windows': an index hit must be
        /// theirs.
        fn lookup(&mut self, world: &World, va: u64, bytes: u64) -> (Lookup<Wrapper>, Lookup<Wrapper>) {
            let ours = self.radix.lookup(va, bytes, world);
            let theirs = self.fast.lookup(va, bytes, world);
            if let Lookup::Hit(hit) = &ours {
                let fast = match &theirs { Lookup::Hit(fast) => Some(fast), _ => None };
                assert_eq!(Some(hit), fast, "index hit at {va:#x}+{bytes:#x}");
            }
            (ours, theirs)
        }

        /// The buffer each side answers: (index, fast windows).
        fn ids(&mut self, world: &World, va: u64) -> (Option<u32>, Option<u32>) {
            let id = |lookup: Lookup<Wrapper>| match lookup { Lookup::Hit(hit) => Some(hit.buffer.id), _ => None };
            let (ours, theirs) = self.lookup(world, va, 256);
            (id(ours), id(theirs))
        }
    }

    #[test]
    fn a_wider_window_at_the_same_start_replaces_even_unindexed() {
        // Astra 1, busy shard: a narrow window, then a wider one at its
        // start while a writer is inside the wider one's check range.
        let world = World::default();
        let mut both = Both::new();
        both.fill(&world, fill(&world, 1, BASE, 0, 64 * KIB, (BASE, BASE + 64 * KIB)));
        assert_eq!(both.ids(&world, BASE + 4 * KIB), (Some(1), Some(1)));
        bump(&world.mapping, BASE + 5 * MIB, 4 * KIB, 1);
        both.fill(&world, fill(&world, 2, BASE, 0, 6 * MIB, (BASE, BASE + 6 * MIB)));
        assert_eq!(both.ids(&world, BASE + 4 * KIB), (None, None), "writer inside");
        bump(&world.mapping, BASE + 5 * MIB, 4 * KIB, 1);
        assert_eq!(both.ids(&world, BASE + 4 * KIB), (None, Some(2)), "the narrow window is gone");
        assert_eq!(both.ids(&world, BASE + 3 * MIB), (None, Some(2)));

        // Astra 1, over 1,024 chunks: a 3 GiB window replaces a narrow one.
        let world = World::default();
        let mut both = Both::new();
        both.fill(&world, fill(&world, 1, BASE, 0, 64 * KIB, (BASE, BASE + 64 * KIB)));
        both.fill(&world, fill(&world, 2, BASE, 0, 3 * GIB, (BASE, BASE + 3 * GIB)));
        assert_eq!(both.ids(&world, BASE + 4 * KIB), (None, Some(2)));
        // A window starting inside the wide one still answers: the fast walk meets it first.
        both.fill(&world, fill(&world, 3, BASE + GIB, 0, 2 * MIB, (BASE + GIB, BASE + GIB + 2 * MIB)));
        assert_eq!(both.ids(&world, BASE + GIB + 4 * KIB), (Some(3), Some(3)));
        // A wide window starting inside a narrower one wins the fast walk past its start.
        both.fill(&world, fill(&world, 4, BASE + 4 * GIB, 0, 4 * MIB, (BASE + 4 * GIB, BASE + 4 * GIB + 4 * MIB)));
        assert_eq!(both.ids(&world, BASE + 4 * GIB + 3 * MIB), (Some(4), Some(4)));
        both.fill(&world, fill(&world, 5, BASE + 4 * GIB + 2 * MIB, 0, 3 * GIB, (BASE + 4 * GIB + 2 * MIB, BASE + 7 * GIB)));
        assert_eq!(both.ids(&world, BASE + 4 * GIB + 3 * MIB), (None, Some(5)));
        assert_eq!(both.ids(&world, BASE + 4 * GIB + 4 * KIB), (Some(4), Some(4)), "below the wide start");
        // A same-start fill replaces the wide window too.
        both.fill(&world, fill(&world, 6, BASE + 4 * GIB + 2 * MIB, 0, 2 * MIB, (BASE + 4 * GIB + 2 * MIB, BASE + 4 * GIB + 4 * MIB)));
        assert!(both.radix.wide.iter().all(|wide| wide.0 != BASE + 4 * GIB + 2 * MIB));
    }

    #[test]
    fn the_index_starts_again_with_the_fast_windows_only() {
        // Astra 2a: the fast windows start again at their capacity while the
        // index holds fewer windows (the rest unindexed: a writer inside).
        let world = World::default();
        let mut both = Both::new();
        both.fill(&world, ring(&world));
        let far = BASE + 2 * GIB;
        bump(&world.mapping, far, CAPACITY as u64 * 2 * MIB, 1);
        for i in 1..CAPACITY as u64 {
            let at = far + i * 2 * MIB;
            both.fill(&world, fill(&world, 10, at, 0, 64 * KIB, (at, at + 64 * KIB)));
        }
        assert_eq!(both.ids(&world, BASE + 4 * KIB), (Some(1), Some(1)));
        both.fill(&world, fill(&world, 2, BASE + 64 * MIB, 0, 64 * KIB, (BASE + 64 * MIB, BASE + 65 * MIB)));
        assert_eq!(both.ids(&world, BASE + 4 * KIB), (None, None), "both started again");
        assert_eq!(both.ids(&world, BASE + 64 * MIB + 4 * KIB), (Some(2), Some(2)));

        // Astra 2b: out of leaves, the index never starts again alone: the
        // fast windows still hold the narrow window a later broad one covers.
        let world = World::default();
        let mut both = Both::new();
        both.fill(&world, fill(&world, 1, BASE + MIB, 0, 64 * KIB, (BASE + MIB, BASE + MIB + 64 * KIB)));
        for i in 1..=MAX_LEAVES as u64 {
            let at = BASE + i * GIB;
            both.fill(&world, fill(&world, 10, at, 0, 64 * KIB, (at, at + 64 * KIB)));
        }
        assert!(both.radix.disabled);
        both.fill(&world, fill(&world, 2, BASE, 0, 2 * MIB, (BASE, BASE + 2 * MIB)));
        assert_eq!(both.ids(&world, BASE + MIB + 4 * KIB), (None, Some(1)));
        assert_eq!(both.ids(&world, BASE + 4 * KIB), (None, Some(2)));
    }

    #[test]
    fn a_window_past_later_starts_misses_as_the_fast_walk_may() {
        // Astra 3: short windows above a wider window's start in its first
        // chunk; in its next chunk the fast walk gives up after four.
        for shorts in [4u64, 3] {
            for wide_first in [false, true] {
                let world = World::default();
                let mut both = Both::new();
                let wide = fill(&world, 9, BASE, 0, 3 * MIB, (BASE, BASE + 3 * MIB));
                if wide_first { both.fill(&world, wide.clone()); }
                for k in 1..=shorts {
                    let at = BASE + k * 64 * KIB;
                    both.fill(&world, fill(&world, k as u32, at, 0, 4 * KIB, (at, at + 4 * KIB)));
                }
                if !wide_first { both.fill(&world, wide); }
                let fast = (shorts < 4).then_some(9);
                assert_eq!(both.ids(&world, BASE + 2 * MIB + 4 * KIB), (None, fast), "{shorts} shorts, wide first: {wide_first}");
                // Below the first short start both answer the wider window.
                assert_eq!(both.ids(&world, BASE + 4 * KIB), (None, Some(9)), "chunk 0 has many");
            }
        }
        // Alone in its chunks, with nothing starting above it, it answers.
        let world = World::default();
        let mut both = Both::new();
        both.fill(&world, fill(&world, 9, BASE, 0, 3 * MIB, (BASE, BASE + 3 * MIB)));
        assert_eq!(both.ids(&world, BASE + 2 * MIB + 4 * KIB), (Some(9), Some(9)));
    }

    #[test]
    fn random_fills_and_changes_never_answer_other_than_the_fast_windows() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let mut hits = 0;
        for _ in 0..24 {
            let world = World::default();
            let mut both = Both::new();
            let mut filled = vec![(BASE, 256)];
            for id in 0..200u32 {
                match next(10) {
                    0 => bump(&world.mapping, BASE + next(128) * MIB, 4 * KIB, 1),
                    1 => bump(&world.provenance, BASE + next(128) * MIB, 4 * KIB, 1),
                    2 => world.dead.borrow_mut().push(next(u64::from(id) + 1) as u32),
                    _ => {
                        let start = BASE + next(2048) * 64 * KIB;
                        let len = match next(20) { 0 => 3 * GIB, 1..=8 => (1 + next(16)) * 4 * KIB, _ => (1 + next(48)) * 128 * KIB };
                        both.fill(&world, fill(&world, id, start, 0, len, (start, start + len)));
                        filled.push((start, len.min(8 * MIB)));
                    }
                }
                for _ in 0..4 {
                    // Inside a window filled before, or anywhere near.
                    let (start, len) = filled[next(filled.len() as u64) as usize];
                    let va = if next(2) == 0 { start + next(len / 256) * 256 } else { BASE + next(132 * MIB / 256) * 256 };
                    hits += u32::from(matches!(both.lookup(&world, va, [256, 4 * KIB, MIB][next(3) as usize]).0, Lookup::Hit(_)));
                }
            }
        }
        assert!(hits > 700, "{hits}");
    }

    #[test]
    fn the_switch_is_off_unless_asked() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("shadow"), Some("2")] {
            assert!(!parse(off), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "ON", "true", " True "] {
            assert!(parse(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn an_empty_index_reads_nothing() {
        // Off, the index is never filled; an empty one answers nothing and
        // reads no epoch, so the fast windows run as without it.
        let world = World::default();
        let mut radix: Radix = RadixWindows::new();
        assert_eq!(radix.lookup(BASE, 256, &world), Lookup::Miss);
        assert_eq!(world.reads.get(), 0);
    }
}
