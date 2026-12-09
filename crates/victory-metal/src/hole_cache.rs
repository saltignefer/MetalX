//! Title address ranges `VirtualQuery` found unwrappable, so a span cache
//! miss over the same hole does not query every region again (the chunks
//! lock is held meanwhile). Valid for one generation: the backend's title
//! memory registry and VM-region epochs and the submission serial
//! ([`crate::chunks::Chunks::set_hole_generation`]); any change forgets all.

/// Bounded: a frame's distinct holes, not every range ever refused.
pub(crate) const HOLE_ENTRIES: usize = 512;

/// One region `VirtualQuery` reported as it was when refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Hole {
    pub(crate) start: u64,
    pub(crate) end: u64,
    /// Committed and accessible, but not plain read-write: refused only
    /// for guest snapshots. Never cached ([`HoleCache::insert`]).
    pub(crate) guest_only: bool,
}

#[derive(Default)]
pub(crate) struct HoleCache {
    generation: Option<[u64; 3]>,
    holes: Vec<Hole>,
    /// The ring position the next hole replaces once full.
    next: usize,
}

impl HoleCache {
    fn sync(&mut self, generation: [u64; 3]) {
        if self.generation != Some(generation) {
            self.holes.clear();
            self.next = 0;
            self.generation = Some(generation);
        }
    }

    /// Whether `[start, end)` overlaps a hole of this generation.
    pub(crate) fn refuses(&mut self, generation: [u64; 3], start: u64, end: u64) -> bool {
        self.sync(generation);
        self.holes.iter().any(|hole| hole.start < end && start < hole.end)
    }

    /// Only unmapped or inaccessible regions are kept. A guest-only hole
    /// (committed, not plain read-write) is a write-watch protection that
    /// `VirtualProtect` turns back to read-write without a VM-region
    /// change the generation sees: caching it would refuse the range after
    /// it wraps again.
    pub(crate) fn insert(&mut self, generation: [u64; 3], hole: Hole) {
        self.sync(generation);
        if hole.guest_only || hole.start >= hole.end || self.holes.contains(&hole) {
            return;
        }
        if self.holes.len() < HOLE_ENTRIES {
            self.holes.push(hole);
        } else {
            self.holes[self.next] = hole;
            self.next = (self.next + 1) % HOLE_ENTRIES;
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.holes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 64 << 10;

    #[test]
    fn holes_hit_in_their_generation_and_go_when_it_moves() {
        let mut cache = HoleCache::default();
        let generation = [40, 7, 3];
        let hole = Hole { start: 0x1_0000_0000 + PAGE, end: 0x1_0000_0000 + 3 * PAGE, guest_only: false };
        assert!(!cache.refuses(generation, hole.start, hole.end));
        cache.insert(generation, hole);
        // The same range, a range overlapping it, and a guest request.
        assert!(cache.refuses(generation, hole.start, hole.end));
        assert!(cache.refuses(generation, 0x1_0000_0000, 0x1_0000_0000 + 2 * PAGE));
        assert!(cache.refuses(generation, hole.start, hole.end));
        // Neighbours are queried as before.
        assert!(!cache.refuses(generation, 0x1_0000_0000, hole.start));
        assert!(!cache.refuses(generation, hole.end, hole.end + PAGE));
        // A title memory registry change, a VM-region change (a commit or
        // free) or a new submission: every hole is queried again.
        for moved in [[41, 7, 3], [40, 8, 3], [40, 7, 4]] {
            let mut cache = HoleCache::default();
            cache.insert(generation, hole);
            assert!(cache.refuses(generation, hole.start, hole.end));
            assert!(!cache.refuses(moved, hole.start, hole.end));
            assert_eq!(cache.len(), 0);
            assert!(!cache.refuses(generation, hole.start, hole.end));
        }
    }

    #[test]
    fn guest_only_holes_are_never_cached() {
        // A write-watched page read-only now is read-write again after its
        // fault, with no generation change: it is queried every time.
        let mut cache = HoleCache::default();
        let generation = [1, 1, 1];
        cache.insert(generation, Hole { start: 0, end: PAGE, guest_only: true });
        assert_eq!(cache.len(), 0);
        assert!(!cache.refuses(generation, 0, PAGE));
    }

    #[test]
    fn the_ring_keeps_the_newest_holes() {
        let mut cache = HoleCache::default();
        let generation = [1, 2, 3];
        let hole = |n: u64| Hole { start: n * 2 * PAGE, end: n * 2 * PAGE + PAGE, guest_only: false };
        for n in 0..HOLE_ENTRIES as u64 + 10 {
            cache.insert(generation, hole(n));
            cache.insert(generation, hole(n));
        }
        assert_eq!(cache.len(), HOLE_ENTRIES);
        for n in 0..10 {
            assert!(!cache.refuses(generation, hole(n).start, hole(n).end), "hole {n} was replaced");
        }
        for n in 10..HOLE_ENTRIES as u64 + 10 {
            assert!(cache.refuses(generation, hole(n).start, hole(n).end), "hole {n} is kept");
        }
        // Empty ranges are never holes.
        cache.insert(generation, Hole { start: 5, end: 5, guest_only: false });
        assert!(!cache.holes.iter().any(|hole| hole.start == 5));
    }
}
