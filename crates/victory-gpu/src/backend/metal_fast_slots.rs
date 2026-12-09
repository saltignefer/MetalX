//! Buffer descriptors of one deferred refresh reuse the title windows earlier descriptors of it resolved.
//!
//! The title writes most of its constant buffer views at new addresses
//! each frame, consecutive in a few upload rings, so a slot miss is
//! usually a new descriptor inside a wrapper the refresh has just found.
//! Resolving it again (provenance, freshness scope, wrapper lookup under
//! chunks) gives the same memory. A [`FastWindows`] remembers, for each
//! wrapper it saw, the title range it maps linearly (`coverage`) and the
//! generation of the range that validates it (`check`, the window the slow
//! path read its own generation over), and answers any request inside the
//! coverage while that generation, the mapping versions and the wrapper's
//! liveness hold: the same tests a slot published with
//! [`crate::descriptor::SlotScope::Range`] passes to be kept.
//!
//! By default the cache lives for one refresh on one thread: its clones keep
//! wrappers referenced, which wrapper eviction skips, so they must not outlive
//! it. Under `VICTORY_METAL_ORDINARY_FAST_V4=1`, `PersistentWindows` may carry
//! the cache across boundaries on the submit thread, dropping all wrapper
//! clones immediately before `reclaim_wrapped_at_boundary` inspects `Chunks`,
//! on `retire_title_backing`, on any `WindowEpochs` change, on shutdown, or
//! once a window goes untouched for `IDLE_WINDOW_BOUNDARIES` boundaries.

use std::collections::BTreeMap;

use crate::descriptor::SlotMemory;

/// What one slow resolution found, to answer later requests with.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Fill<B> {
    /// The title range the wrapper maps linearly, inside `check`.
    pub(super) coverage: (u64, u64),
    /// The title range whose [`SlotMemory`] validates the window.
    pub(super) check: (u64, u64),
    /// `SlotMemory::for_range(check)`, read before the wrapper was bound.
    pub(super) memory: SlotMemory,
    pub(super) buffer: B,
    /// The offset in `buffer` of title address `coverage.0`.
    pub(super) offset: u64,
    /// The window was a Direct (stable) range, not a section alias.
    pub(super) direct: bool,
}

impl<B> Fill<B> {
    /// The fill for a request `[va, va+bytes)` bound at `offset` in a
    /// wrapper of `len` bytes, valid over `check`: `None` unless the request
    /// lies in both, and for a guest wrapper. A guest wrapper spans a whole
    /// scatter run, whose linear parts the slow path names by their section
    /// buffer (or alias wrapper): reused, it would give those pages a second
    /// GPU name, chosen by which slot came first.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(va: u64, bytes: u64, buffer: B, offset: u64, len: u64, check: (u64, u64), memory: SlotMemory,
        guest: bool) -> Option<Self> {
        if guest { return None; }
        let end = va.checked_add(bytes)?;
        let image = (va.checked_sub(offset)?, va.checked_sub(offset)?.checked_add(len)?);
        let coverage = (image.0.max(check.0), image.1.min(check.1));
        (coverage.0 <= va && end <= coverage.1 && va < end).then(|| Self {
            coverage, check, memory, buffer, offset: offset - (va - coverage.0), direct: false,
        })
    }

    /// The fill, marked as a Direct window when `direct`.
    pub(super) fn with_direct(self, direct: bool) -> Self {
        Self { direct, ..self }
    }
}

/// The current state of what validates a window.
pub(super) trait Validity<B> {
    type Version: PartialEq;
    /// The mapping versions of `[at, at+len)`, `None` while one changes.
    fn mapping(&self, at: u64, len: u64) -> Option<Self::Version>;
    fn memory(&self, at: u64, len: u64) -> SlotMemory;
    /// Whether the wrapper is still cached (or retired but not evicted).
    fn live(&self, buffer: &B) -> bool;
}

#[derive(Debug, PartialEq)]
pub(super) struct Hit<B> {
    pub(super) buffer: B,
    pub(super) offset: u64,
    pub(super) check: (u64, u64),
    pub(super) memory: SlotMemory,
    /// From a Direct window ([`Fill::with_direct`]).
    pub(super) direct: bool,
}

#[derive(Debug, PartialEq)]
pub(super) enum Lookup<B> {
    Hit(Hit<B>),
    Miss,
    /// A window covered the request but no longer holds; it is dropped.
    Stale,
}

struct WindowEntry<B> {
    fill: Fill<B>,
    hit_this_boundary: bool,
    hit_since_touch: bool,
    idle_boundaries: u32,
}

/// Windows by the start of their coverage.
pub(super) struct FastWindows<B> {
    windows: BTreeMap<u64, WindowEntry<B>>,
}

impl<B> Default for FastWindows<B> {
    fn default() -> Self { Self { windows: BTreeMap::new() } }
}

/// Windows looked at below a request before it misses.
const PROBES: usize = 4;
/// Past this many windows a refresh starts again with none.
pub(super) const CAPACITY: usize = 4096;

impl<B: Clone> FastWindows<B> {
    pub(super) fn lookup(&mut self, va: u64, bytes: u64, validity: &impl Validity<B>) -> Lookup<B> {
        let Some(end) = va.checked_add(bytes) else { return Lookup::Miss };
        let stale_start = {
            let Some((&start, entry)) = self.windows.range_mut(..=va).rev().take(PROBES)
                .find(|(_, entry)| end <= entry.fill.coverage.1) else { return Lookup::Miss };
            let fill = &entry.fill;
            let (at, len) = (fill.check.0, fill.check.1 - fill.check.0);
            // As a resident guest lookup: a version read on either side of the
            // checks, so a change in between drops the hit.
            let Some(before) = validity.mapping(at, len) else { return Lookup::Miss };
            if !validity.live(&fill.buffer) || validity.memory(at, len) != fill.memory {
                Some(start)
            } else {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                if validity.mapping(at, len).as_ref() != Some(&before) { return Lookup::Miss; }
                entry.hit_this_boundary = true;
                entry.hit_since_touch = true;
                entry.idle_boundaries = 0;
                return Lookup::Hit(Hit {
                    buffer: fill.buffer.clone(),
                    offset: fill.offset + (va - fill.coverage.0),
                    check: fill.check,
                    memory: fill.memory,
                    direct: fill.direct,
                });
            }
        };
        if let Some(start) = stale_start {
            self.windows.remove(&start);
            return Lookup::Stale;
        }
        Lookup::Miss
    }

    /// Lock-free read-only lookup for parallel workers (`VICTORY_METAL_PARALLEL_SYNC_HEAP`).
    /// Never mutates `windows` or hit flags; on hit returns `Some((Hit<B>, coverage_start))`
    /// so the post-join commit can call [`Self::mark_hit_exact`] deterministically.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn lookup_readonly(&self, va: u64, bytes: u64, validity: &impl Validity<B>) -> Option<(Hit<B>, u64)> {
        let end = va.checked_add(bytes)?;
        let (&start, entry) = self.windows.range(..=va).rev().take(PROBES)
            .find(|(_, entry)| end <= entry.fill.coverage.1)?;
        let fill = &entry.fill;
        let (at, len) = (fill.check.0, fill.check.1 - fill.check.0);
        let before = validity.mapping(at, len)?;
        if !validity.live(&fill.buffer) || validity.memory(at, len) != fill.memory {
            return None;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if validity.mapping(at, len).as_ref() != Some(&before) {
            return None;
        }
        Some((
            Hit {
                buffer: fill.buffer.clone(),
                offset: fill.offset + (va - fill.coverage.0),
                check: fill.check,
                memory: fill.memory,
                direct: fill.direct,
            },
            start,
        ))
    }

    /// Marks the window at exact coverage `start` as hit during this boundary
    /// (synced once per boundary from `RadixWindows::drain_hit_starts`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn mark_hit_exact(&mut self, start: u64) {
        if let Some(entry) = self.windows.get_mut(&start) {
            entry.hit_this_boundary = true;
            entry.hit_since_touch = true;
            entry.idle_boundaries = 0;
        }
    }

    /// Iterates surviving window fills (used to re-index `RadixWindows` after
    /// idle-window pruning).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn fills(&self) -> impl Iterator<Item = &Fill<B>> {
        self.windows.values().map(|entry| &entry.fill)
    }

    /// Remembers `fill` (replacing a window at the same start); `true` when
    /// the windows started again with none first, which an index over them
    /// ([`super::metal_va_radix`]) must follow.
    pub(super) fn fill(&mut self, fill: Fill<B>) -> bool {
        let restarted = self.windows.len() >= CAPACITY;
        if restarted { self.windows.clear(); }
        self.windows.insert(fill.coverage.0, WindowEntry {
            fill,
            hit_this_boundary: false,
            hit_since_touch: false,
            idle_boundaries: 0,
        });
        restarted
    }

    /// Number of windows currently cached.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn len(&self) -> usize {
        self.windows.len()
    }

    /// Advances per-window idle counters at the end of a boundary, drops any
    /// window that went untouched for at least `idle_limit` consecutive
    /// boundaries, and (when `collect_touches` is true) collects clones ONLY
    /// for remaining windows that actually received a lookup hit since the
    /// last touch. Returns `(to_touch, dropped_idle)`.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn end_boundary(&mut self, idle_limit: u32, collect_touches: bool) -> (Vec<B>, Vec<B>) {
        let mut dropped_idle = Vec::new();
        let mut to_remove = Vec::new();
        for (&start, entry) in &mut self.windows {
            if entry.hit_this_boundary {
                entry.hit_this_boundary = false;
                entry.idle_boundaries = 0;
            } else {
                entry.idle_boundaries = entry.idle_boundaries.saturating_add(1);
                if entry.idle_boundaries >= idle_limit {
                    to_remove.push(start);
                }
            }
        }
        for start in to_remove {
            if let Some(entry) = self.windows.remove(&start) {
                dropped_idle.push(entry.fill.buffer);
            }
        }
        let mut to_touch = Vec::new();
        if collect_touches {
            for entry in self.windows.values_mut() {
                if entry.hit_since_touch {
                    entry.hit_since_touch = false;
                    to_touch.push(entry.fill.buffer.clone());
                }
            }
        }
        (to_touch, dropped_idle)
    }

    /// The wrappers the refresh used, to age once each.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn into_buffers(self) -> impl Iterator<Item = B> {
        self.windows.into_values().map(|entry| entry.fill.buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const BASE: u64 = 1 << 36;

    #[derive(Clone, Debug, PartialEq)]
    struct Wrapper { id: u32, gpu: u64 }

    /// Title memory as the epochs see it: a generation per 4 MiB bucket,
    /// mapping versions, and wrappers' liveness.
    #[derive(Default)]
    struct World {
        buckets: RefCell<HashMap<u64, u64>>,
        dead: RefCell<Vec<u32>>,
        writing: Cell<bool>,
        version: Cell<u64>,
    }

    impl World {
        fn change(&self, at: u64, len: u64) {
            for bucket in at >> 22..=(at + len - 1) >> 22 {
                *self.buckets.borrow_mut().entry(bucket).or_default() += 1;
            }
        }
    }

    impl Validity<Wrapper> for World {
        type Version = u64;
        fn mapping(&self, _: u64, _: u64) -> Option<u64> { (!self.writing.get()).then(|| self.version.get()) }
        fn memory(&self, at: u64, len: u64) -> SlotMemory {
            let buckets = self.buckets.borrow();
            let mix = (at >> 22..=(at + len - 1) >> 22).fold(0, |m: u64, b| m.rotate_left(7) ^ buckets.get(&b).copied().unwrap_or(0));
            SlotMemory { title: mix, wrappers: 1 }
        }
        fn live(&self, buffer: &Wrapper) -> bool { !self.dead.borrow().contains(&buffer.id) }
    }

    /// A 2 MiB wrapper at `BASE` resolved for a CBV at `BASE + 64 KiB`.
    fn filled(world: &World) -> FastWindows<Wrapper> {
        let check = (BASE, BASE + 2 * MIB);
        let memory = world.memory(check.0, check.1 - check.0);
        let fill = Fill::new(BASE + 64 * KIB, 256, Wrapper { id: 1, gpu: 0x9000_0000 }, 64 * KIB, 2 * MIB, check, memory, false).unwrap();
        let mut windows = FastWindows::default();
        windows.fill(fill);
        windows
    }

    fn hit(lookup: Lookup<Wrapper>) -> Hit<Wrapper> {
        match lookup { Lookup::Hit(hit) => hit, other => panic!("expected a hit, got {other:?}") }
    }

    #[test]
    fn consecutive_views_in_one_window_hit_at_their_own_offsets() {
        let world = World::default();
        let mut windows = filled(&world);
        let next = hit(windows.lookup(BASE + 64 * KIB + 256, 256, &world));
        assert_eq!(next.buffer.id, 1);
        assert_eq!(next.offset, 64 * KIB + 256);
        assert_eq!(next.check, (BASE, BASE + 2 * MIB));
        assert_eq!(hit(windows.lookup(BASE, 64 * KIB, &world)).offset, 0);
        assert_eq!(hit(windows.lookup(BASE + 2 * MIB - 256, 256, &world)).offset, 2 * MIB - 256);
        // Past the window, or straddling its end, the slow path resolves it.
        assert_eq!(windows.lookup(BASE + 2 * MIB, 256, &world), Lookup::Miss);
        assert_eq!(windows.lookup(BASE + 2 * MIB - 128, 256, &world), Lookup::Miss);
        assert_eq!(windows.lookup(BASE - 256, 256, &world), Lookup::Miss);
        assert_eq!(windows.lookup(u64::MAX - 8, 256, &world), Lookup::Miss);
    }

    #[test]
    fn a_hit_says_whether_its_window_was_direct() {
        let world = World::default();
        assert!(!hit(filled(&world).lookup(BASE + 4 * KIB, 256, &world)).direct, "unmarked: not direct");
        let check = (BASE, BASE + 2 * MIB);
        let memory = world.memory(check.0, check.1 - check.0);
        let mut windows = FastWindows::default();
        windows.fill(Fill::new(BASE, 256, Wrapper { id: 4, gpu: 0 }, 0, 2 * MIB, check, memory, false).unwrap().with_direct(true));
        assert!(hit(windows.lookup(BASE + 4 * KIB, 256, &world)).direct);
    }

    #[test]
    fn a_remap_or_registry_change_in_the_window_drops_it() {
        let world = World::default();
        let mut windows = filled(&world);
        // A change elsewhere leaves it.
        world.change(BASE + 64 * MIB, 64 * KIB);
        hit(windows.lookup(BASE + 4 * KIB, 256, &world));
        // A remap, wrapper eviction notice or provenance change inside it does not.
        world.change(BASE + MIB, 64 * KIB);
        assert_eq!(windows.lookup(BASE + 4 * KIB, 256, &world), Lookup::Stale);
        assert_eq!(windows.lookup(BASE + 4 * KIB, 256, &world), Lookup::Miss, "the stale window is gone");
    }

    #[test]
    fn an_evicted_wrapper_is_not_reused() {
        let world = World::default();
        let mut windows = filled(&world);
        world.dead.borrow_mut().push(1);
        assert_eq!(windows.lookup(BASE + 4 * KIB, 256, &world), Lookup::Stale);
    }

    #[test]
    fn a_mapping_change_in_progress_or_in_between_misses_without_dropping() {
        let world = World::default();
        let mut windows = filled(&world);
        world.writing.set(true);
        assert_eq!(windows.lookup(BASE + 4 * KIB, 256, &world), Lookup::Miss);
        world.writing.set(false);
        hit(windows.lookup(BASE + 4 * KIB, 256, &world));

        /// A writer that finishes between the two version reads.
        struct Racing<'a>(&'a World, Cell<bool>);
        impl Validity<Wrapper> for Racing<'_> {
            type Version = u64;
            fn mapping(&self, at: u64, len: u64) -> Option<u64> {
                let version = self.0.mapping(at, len);
                if !self.1.replace(true) { self.0.version.set(self.0.version.get() + 2); }
                version
            }
            fn memory(&self, at: u64, len: u64) -> SlotMemory { self.0.memory(at, len) }
            fn live(&self, buffer: &Wrapper) -> bool { self.0.live(buffer) }
        }
        assert_eq!(windows.lookup(BASE + 4 * KIB, 256, &Racing(&world, Cell::new(false))), Lookup::Miss);
        hit(windows.lookup(BASE + 4 * KIB, 256, &world));
    }

    #[test]
    fn a_window_filled_against_other_memory_never_answers_for_this_memory() {
        let world = World::default();
        let check = (BASE, BASE + 2 * MIB);
        // Resolved before a change the slow path did not see the end of.
        let old = world.memory(check.0, check.1 - check.0);
        world.change(BASE, 64 * KIB);
        let mut windows = FastWindows::default();
        windows.fill(Fill::new(BASE, 256, Wrapper { id: 2, gpu: 0 }, 0, 2 * MIB, check, old, false).unwrap());
        assert_eq!(windows.lookup(BASE + 256, 256, &world), Lookup::Stale);
    }

    #[test]
    fn coverage_is_the_wrapper_inside_its_check_range() {
        let memory = SlotMemory { title: 0, wrappers: 0 };
        // A wrapper starting before the check range is clipped to it.
        let fill = Fill::new(BASE + MIB, 256, 7u8, 3 * MIB, 4 * MIB, (BASE, BASE + 2 * MIB), memory, false).unwrap();
        assert_eq!(fill.coverage, (BASE, BASE + 2 * MIB));
        assert_eq!(fill.offset, 2 * MIB);
        // A request outside either gives nothing to reuse.
        assert!(Fill::new(BASE + 3 * MIB, 256, 7u8, 0, 4 * MIB, (BASE, BASE + 2 * MIB), memory, false).is_none());
        assert!(Fill::new(BASE, 256, 7u8, 0, 128, (BASE, BASE + 2 * MIB), memory, false).is_none());
        assert!(Fill::new(BASE, 256, 7u8, 4 * KIB, 2 * MIB, (BASE + 4 * KIB, BASE + 2 * MIB), memory, false).is_none());
    }

    #[test]
    fn overlapping_windows_and_capacity() {
        let world = World::default();
        let mut windows = filled(&world);
        let check = (BASE + MIB, BASE + MIB + 64 * KIB);
        let memory = world.memory(check.0, check.1 - check.0);
        windows.fill(Fill::new(BASE + MIB, 256, Wrapper { id: 3, gpu: 0 }, 0, 64 * KIB, check, memory, false).unwrap());
        // The nearest window below misses; an earlier one still covers.
        assert_eq!(hit(windows.lookup(BASE + MIB + 128 * KIB, 256, &world)).buffer.id, 1);
        assert_eq!(hit(windows.lookup(BASE + MIB + 256, 256, &world)).buffer.id, 3);
        for i in 0..CAPACITY as u64 {
            let check = (BASE + 64 * MIB + i * 64 * KIB, BASE + 64 * MIB + (i + 1) * 64 * KIB);
            windows.fill(Fill::new(check.0, 256, Wrapper { id: 9, gpu: 0 }, 0, 64 * KIB, check, memory, false).unwrap());
        }
        // Two windows were cached already: the fill that would pass the cap starts again.
        assert_eq!(windows.windows.len(), 2);
        assert_eq!(windows.into_buffers().count(), 2);
    }

    /// What the slow path binds for one request: the wrapper, the offset of
    /// the request in it, the wrapper's length and its check range.
    struct Slow { va: u64, bytes: u64, wrapper: Wrapper, offset: u64, len: u64, check: (u64, u64), guest: bool }

    /// One slot as `descriptor_window` names it: a window this refresh
    /// already filled, else the slow path's wrapper, remembered.
    fn name(windows: &mut FastWindows<Wrapper>, world: &World, slow: &Slow) -> u32 {
        if let Lookup::Hit(hit) = windows.lookup(slow.va, slow.bytes, world) { return hit.buffer.id; }
        let memory = world.memory(slow.check.0, slow.check.1 - slow.check.0);
        if let Some(fill) = Fill::new(slow.va, slow.bytes, slow.wrapper.clone(), slow.offset, slow.len, slow.check, memory, slow.guest) {
            windows.fill(fill);
        }
        slow.wrapper.id
    }

    #[test]
    fn slot_order_does_not_rename_a_linear_slot_inside_a_scatter_run() {
        const GUEST: u32 = 1;
        const SECTION: u32 = 2;
        // A 185 MiB title run over a pool section, linear up to 90 MiB.
        let run = (BASE, BASE + 185 * MIB);
        // A view across the scatter boundary binds a guest wrapper of the whole run.
        let scatter = Slow {
            va: BASE + 90 * MIB - 256, bytes: 512, wrapper: Wrapper { id: GUEST, gpu: 0x1_5635_0000 },
            offset: 90 * MIB - 256, len: run.1 - run.0, check: run, guest: true,
        };
        // A view in the linear part binds the section's heap buffer.
        let linear = Slow {
            va: BASE + 36 * MIB, bytes: 960_000, wrapper: Wrapper { id: SECTION, gpu: 0x1_0044_5d00_00 },
            offset: 36 * MIB, len: 185 * MIB, check: (BASE, BASE + 90 * MIB), guest: false,
        };
        for order in [[&scatter, &linear], [&linear, &scatter]] {
            let world = World::default();
            let mut windows = FastWindows::default();
            let names: Vec<_> = order.iter().map(|slow| (slow.va, name(&mut windows, &world, slow))).collect();
            assert!(names.contains(&(linear.va, SECTION)), "linear slot renamed: {names:?}");
            assert!(names.contains(&(scatter.va, GUEST)), "{names:?}");
            // Another linear view after both still gets the section's name.
            let next = Slow { va: BASE + 40 * MIB, bytes: 4 * KIB, offset: 40 * MIB, wrapper: linear.wrapper.clone(), ..linear };
            assert_eq!(name(&mut windows, &world, &next), SECTION);
        }
    }
}
