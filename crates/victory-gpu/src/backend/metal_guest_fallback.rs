//! Why a guest buffer binding bound nothing
//! (`MetalBackend::title_window_reporting`), and when a descriptor slot
//! left null by that is encoded again.
//!
//! A title range has one GPU representation, its no-copy wrapper in place:
//! there is no copy to fall back to. A slot left null over a busy mapping
//! lock is retried at the next submission, where the free lock wraps the
//! range in place; one over an unmapped hole waits for the remap that
//! fills it (run 140f: one 182 MiB scatter pool, copied because the lock
//! was busy once, then gathered again ~1 355 times a frame).

/// Why a guest range bound nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GuestMiss {
    /// Only because its mapping lock was busy: it passes by itself.
    pub(crate) contended: bool,
    /// The mapping was usable, but admission refused its wrapper.
    pub(crate) denied: bool,
    /// The mapping itself refuses it: a page of the range has no view (an
    /// unmapped hole), or a scatter of views past the guest wrap cap. Only
    /// a remap of the range changes that, and that remap re-encodes every
    /// slot indexed over the range (`GuestSlots`, `process_guest_remaps`).
    pub(crate) awaits_remap: bool,
}

impl GuestMiss {
    /// Whether a buffer slot left null (`missing`) is encoded again at the
    /// next submission (`evicted_slots`). `indexed`: the slot's guest range
    /// is in `GuestSlots`. A busy lock is retried even on the slot's first
    /// encode, when it has no entry to keep; a hole waits for its remap
    /// instead of failing again at every submission.
    pub(crate) fn retries_next_submission(self, missing: bool, indexed: bool) -> bool {
        missing && indexed && (self.contended || !self.awaits_remap)
    }
}

/// A guest wrapper already cached over a range, found without the mapping
/// lock. The lock only keeps a new wrapper's snapshot from meeting a
/// change of mapping; a cached one needs only that every remap of its range
/// finished so far has evicted it (run 140f: one busy lock over the
/// resident 185 MiB pool wrapper staged a 182 MiB copy gathered 692 times
/// a frame).
///
/// `version` is the mapping version of the range and the title memory
/// generation (`None` while a change is under way: take the lock). Every
/// remap finished before the first read has queued its range, so `drain`
/// after it evicts those wrappers from `cache`; `resolves` checks the provenance is
/// unchanged; `cached` looks the wrapper up, never wraps. Unless the version
/// still holds after the lookup, a change began or ended in between and the
/// hit is dropped. A remap that begins later is one that could as well
/// have begun once the lock was let go: it re-encodes the slot.
pub(crate) fn resident_guest_lookup<S: ?Sized, V: PartialEq, T>(
    cache: &mut S,
    mut version: impl FnMut() -> Option<V>,
    drain: impl FnOnce(&mut S),
    resolves: impl FnOnce() -> bool,
    cached: impl FnOnce(&mut S) -> Option<T>,
) -> Option<T> {
    let before = version()?;
    drain(cache);
    if !resolves() {
        return None;
    }
    let hit = cached(cache)?;
    // The recheck reads no older version than the lookup saw.
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    (version() == Some(before)).then_some(hit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::metal_retire::GuestSlots;

    const PAGE: u64 = 64 << 10;

    #[test]
    fn a_contended_first_encode_retries_and_then_wraps_in_place() {
        // The first encode of a new slot: the lock is busy and the slot has
        // no previous entry. It must come back at the next submission,
        // where the free lock gives a guest wrapper.
        let busy = GuestMiss { contended: true, ..Default::default() };
        assert!(busy.retries_next_submission(true, true));
        let wrapped = GuestMiss::default();
        assert!(!wrapped.retries_next_submission(false, true), "bound: leaves evicted_slots");
        // Without an indexed guest range nothing could rebind it later.
        assert!(!busy.retries_next_submission(true, false));
    }

    #[test]
    fn an_unmapped_hole_waits_for_its_remap_instead_of_every_submission() {
        let hole = GuestMiss { awaits_remap: true, ..Default::default() };
        assert!(!hole.retries_next_submission(true, true));
        // A refused wrapper budget: transient, retried.
        assert!(GuestMiss::default().retries_next_submission(true, true));
        // A busy lock seen on the way still retries.
        assert!(GuestMiss { contended: true, awaits_remap: true, ..Default::default() }.retries_next_submission(true, true));

        // The hole's slot stays indexed over its guest range: a page mapped
        // there wakes it, a mapping elsewhere does not.
        let mut slots = GuestSlots::default();
        let va = 0xc_79cd_0000_u64;
        slots.update(7, Some(((va + 0xfec0, va + 0xff30), [1, 2])));
        assert!(slots.affected(&[(va + 4 * PAGE, PAGE)]).is_empty());
        assert!(slots.affected(&[(va - PAGE, PAGE)]).is_empty());
        assert_eq!(slots.affected(&[(va, PAGE)]), vec![(7, [1, 2])]);
    }

    /// A stand-in for the guest wrapper cache and the mapping it snapshots:
    /// `seq` odd while a change is under way, `queued` the ranges of
    /// finished remaps not yet drained, `wrappers` the cached guest spans.
    #[derive(Default)]
    struct Mapping {
        seq: std::rc::Rc<std::cell::Cell<u64>>,
        queued: Vec<(u64, u64)>,
        wrappers: Vec<(u64, u64)>,
        drained: bool,
    }

    impl Mapping {
        fn version(&self) -> Option<u64> {
            let seq = self.seq.get();
            (seq & 1 == 0).then_some(seq)
        }

        /// A remap of `[at, at + len)` from start to finish.
        fn remap(&mut self, at: u64, len: u64) {
            self.seq.set(self.seq.get() + 1);
            self.queued.push((at, len));
            self.seq.set(self.seq.get() + 1);
        }

        fn drain(&mut self) {
            self.drained = true;
            for (at, len) in std::mem::take(&mut self.queued) {
                self.wrappers.retain(|&(lo, hi)| hi <= at || at + len <= lo);
            }
        }

        fn cached(&self, va: u64) -> Option<(u64, u64)> {
            self.wrappers.iter().copied().find(|&(lo, hi)| lo <= va && va < hi)
        }
    }

    fn lookup(m: &mut Mapping, va: u64, resolves: bool, during: impl FnOnce(&Mapping)) -> Option<(u64, u64)> {
        let seq = m.seq.clone();
        resident_guest_lookup(m, || Some(seq.get()).filter(|seq| seq & 1 == 0), Mapping::drain, || resolves, |m| {
            assert!(m.drained, "wrappers are looked up only after remaps are drained");
            let hit = m.cached(va);
            during(m);
            hit
        })
    }

    #[test]
    fn a_resident_guest_wrapper_is_found_without_the_mapping_lock() {
        let mut m = Mapping { wrappers: vec![(0x10_0000, 0x20_0000)], ..Default::default() };
        assert_eq!(m.version(), Some(0));
        assert_eq!(lookup(&mut m, 0x18_0000, true, |_| {}), Some((0x10_0000, 0x20_0000)));
        // Not cached: only the locked path may wrap it.
        assert_eq!(lookup(&mut m, 0x30_0000, true, |_| {}), None);
    }

    #[test]
    fn a_remapped_guest_wrapper_is_never_found_stale() {
        // A remap finished before the lookup: drained first, so the stale
        // wrapper is gone and the range wraps again under the lock.
        let mut m = Mapping { wrappers: vec![(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000)], ..Default::default() };
        m.remap(0x1f_0000, 0x1_0000);
        assert_eq!(lookup(&mut m, 0x18_0000, true, |_| {}), None);
        assert!(m.queued.is_empty());
        // A disjoint remap leaves the other wrapper usable.
        assert_eq!(lookup(&mut m, 0x48_0000, true, |_| {}), Some((0x40_0000, 0x50_0000)));

        // A change under way: no lookup at all, the lock decides.
        let mut m = Mapping { wrappers: vec![(0x10_0000, 0x20_0000)], ..Default::default() };
        m.seq.set(1);
        assert_eq!(resident_guest_lookup(&mut m, || None::<u64>, |_| panic!("drained"), || true, |_| -> Option<()> { panic!("looked up") }), None);

        // A remap that begins (or begins and ends) during the lookup: the
        // hit is dropped though the wrapper was still cached.
        let mut m = Mapping { wrappers: vec![(0x10_0000, 0x20_0000)], ..Default::default() };
        assert_eq!(lookup(&mut m, 0x18_0000, true, |m| m.seq.set(m.seq.get() + 1)), None);
        let mut m = Mapping { wrappers: vec![(0x10_0000, 0x20_0000)], ..Default::default() };
        assert_eq!(lookup(&mut m, 0x18_0000, true, |m| m.seq.set(m.seq.get() + 2)), None);

        // The provenance changed (a view registered or released): no lookup.
        let mut m = Mapping { wrappers: vec![(0x10_0000, 0x20_0000)], ..Default::default() };
        assert_eq!(resident_guest_lookup(&mut m, || Some(0u64), Mapping::drain, || false, |_| -> Option<()> { panic!("looked up") }), None);
    }
}
