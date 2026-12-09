use std::collections::BTreeMap;
use std::sync::Arc;

use super::*;
use super::super::metal_depth_access::{DepthReads, DepthTargetsOf, DepthWrites};
use super::super::metal_depth_sync::{DepthSubresource, DepthWriteKinds};

#[test]
fn parse_and_start_line() {
    assert_eq!(Mode::parse(None), (Mode::On, false), "unset is on");
    assert_eq!(Mode::parse(Some("")), (Mode::On, false), "empty is on");
    assert_eq!(Mode::parse(Some("0")), (Mode::Off, false));
    assert_eq!(Mode::parse(Some("off")), (Mode::Off, false));
    assert_eq!(Mode::parse(Some(" 1 ")), (Mode::On, false));
    assert_eq!(Mode::parse(Some("shadow")), (Mode::Shadow, false));
    assert_eq!(Mode::parse(Some("2")), (Mode::Off, true));
    assert_eq!(Mode::Off.start_line(), None);
    for mode in [Mode::On, Mode::Shadow] {
        assert!(mode.start_line().unwrap().contains("part_cache_delta_active=1"));
    }
}

/// A depth view naming `levels` x `slices` of `texture`'s `plane`.
#[derive(Clone, Debug, PartialEq)]
struct View {
    texture: u64,
    shadow: bool,
    plane: usize,
    level: u16,
    slices: (u16, u16),
}

type Sig = (u64, bool, usize, u16, (u16, u16));

impl<'a> DepthHeapView<'a> for View {
    type Target = u64;

    fn shadow(&self) -> bool {
        self.shadow
    }

    fn write_kind(&self) -> DepthWriteKinds {
        if self.slices.1 == 1 { DepthWriteKinds::D2 } else { DepthWriteKinds::D2_ARRAY }
    }

    fn add_targets(&'a self, targets: &mut DepthTargetsOf<u64>) {
        for slice in self.slices.0..self.slices.0 + self.slices.1 {
            targets.insert(DepthSubresource { texture: self.texture, level: self.level, slice, plane: self.plane }, self.texture);
        }
    }
}

type Views = BTreeMap<u32, View>;

fn sig(v: &View) -> Sig {
    (v.texture, v.shadow, v.plane, v.level, v.slices)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % bound
    }
}

/// One heap of the model: its current views and the two `Whole`s of a
/// part cache, one walked (the old path), one patched by the journal.
struct Heap {
    handle: u64,
    views: Arc<Views>,
    walk: WholeParts<u64, Sig>,
    delta: WholeParts<u64, Sig>,
    rev: Option<u64>,
}

/// A journaled change, as `part_cache::change_views` makes it.
fn change(journal: &mut Journal<Views>, heap: &mut Heap, slot: u32, view: Option<View>) {
    let before = Arc::as_ptr(&heap.views);
    let views = Arc::make_mut(&mut heap.views);
    match view {
        Some(view) => {
            views.insert(slot, view);
        }
        None => {
            views.remove(&slot);
        }
    }
    journal.record(heap.handle, before, &heap.views, slot);
}

fn check(heap: &mut Heap, journal: &Journal<Views>, snapshot: &Arc<Views>, stats: &mut [u64; 3]) {
    let walked = heap.walk.patch(snapshot.as_ref(), sig, |t| t);
    let (changed, how) = patch(|| journal, heap.handle, &mut heap.delta, &mut heap.rev, snapshot, sig, |t| t);
    match how {
        Patched::Walk => stats[0] += 1,
        Patched::Journal(n) => {
            stats[1] += 1;
            stats[2] += n as u64;
        }
    }
    assert_eq!(heap.delta.diff(&heap.walk), None, "delta vs walk");
    if heap.delta.len() != 0 && heap.walk.len() != 0 {
        assert_eq!(changed, walked, "changed slots ({how:?})");
    }
    let fresh = DepthReads::of(snapshot.as_ref(), None);
    assert!(heap.delta.reads().same(&fresh, |a, b| a == b), "reads");
    for kinds in [DepthWriteKinds::D2, DepthWriteKinds::D2_ARRAY, DepthWriteKinds::ALL, DepthWriteKinds::OTHER] {
        let fresh = DepthWrites::of(snapshot.as_ref(), None, kinds, |_| true);
        assert!(heap.delta.writes(kinds).same(&fresh, |a, b| a == b), "writes {kinds:?}");
    }
    let mut built = WholeParts::default();
    built.patch(snapshot.as_ref(), sig, |t| t);
    assert_eq!(heap.delta.diff(&built), None, "delta vs fresh build");
}

/// Random view changes (journaled, repeated, bypassing the journal, heaps
/// made again), snapshots held and synced out of order, journal overflow:
/// the journal-patched parts equal the walked ones and a fresh build after
/// every sync, element for element.
fn fuzz(seed: u64, steps: usize, cap: usize) -> [u64; 3] {
    let mut rng = Rng(seed);
    let mut journal = Journal::with_cap(cap);
    let mut heaps: Vec<Heap> = (0..3u64).map(|i| Heap {
        handle: 0x1000 + i, views: Arc::default(), walk: WholeParts::default(), delta: WholeParts::default(), rev: None,
    }).collect();
    // Snapshots of submissions in flight: (heap index, views).
    let mut held: Vec<(usize, Arc<Views>)> = Vec::new();
    let mut stats = [0u64; 3];
    for step in 0..steps {
        let h = rng.next(heaps.len() as u64) as usize;
        let heap = &mut heaps[h];
        match rng.next(100) {
            0..=44 => {
                let slot = rng.next(40) as u32;
                let slices = if rng.next(2) == 0 { (rng.next(2) as u16, 1) } else { (0, 1 + rng.next(3) as u16) };
                let view = View {
                    texture: 10 + rng.next(4), shadow: rng.next(3) != 0, plane: rng.next(2) as usize,
                    level: rng.next(2) as u16, slices,
                };
                change(&mut journal, heap, slot, Some(view));
            }
            45..=59 => {
                // Removal, of a present slot or not.
                let slot = rng.next(40) as u32;
                change(&mut journal, heap, slot, None);
            }
            60..=64 => {
                // The same view written again.
                if let Some((&slot, view)) = heap.views.iter().nth(rng.next(heap.views.len().max(1) as u64) as usize) {
                    let view = view.clone();
                    change(&mut journal, heap, slot, Some(view));
                }
            }
            65 => {
                // A change the journal never hears of: must be caught.
                let slot = rng.next(40) as u32;
                Arc::make_mut(&mut heap.views).remove(&slot);
            }
            66 => {
                // The heap made again (same handle, new allocation).
                heap.views = Arc::default();
            }
            67 => {
                journal.forget(heap.handle);
            }
            68 => {
                // The cache dropped the heap's parts.
                heap.walk = WholeParts::default();
                heap.delta = WholeParts::default();
                heap.rev = None;
            }
            69..=79 => {
                held.push((h, Arc::clone(&heap.views)));
                if held.len() > 4 {
                    held.remove(rng.next(held.len() as u64) as usize);
                }
            }
            80..=84 => {
                // An older snapshot synced after a newer one.
                if !held.is_empty() {
                    let (i, snapshot) = held[rng.next(held.len() as u64) as usize].clone();
                    check(&mut heaps[i], &journal, &snapshot, &mut stats);
                }
            }
            _ => {
                let snapshot = Arc::clone(&heap.views);
                check(heap, &journal, &snapshot, &mut stats);
            }
        }
        let _ = step;
    }
    stats
}

#[test]
fn journal_patched_parts_equal_walked_and_fresh_builds() {
    const SEED: u64 = 0x5eed_0de1_7a00_c0de;
    // Default cap, and a small one so entries drop and the floor rises.
    let wide = fuzz(SEED, 160_000, CAP);
    let narrow = fuzz(SEED ^ 0x9e37_79b9_7f4a_7c15, 60_000, 6);
    for (name, [walks, journaled, slots]) in [("wide", wide), ("narrow", narrow)] {
        eprintln!("{name}: walks={walks} journaled={journaled} journal_slots={slots}");
        assert!(journaled > 0 && walks > 0, "{name}: both paths taken");
    }
    assert!(wide[1] > 2 * wide[0], "the journal serves most syncs while it keeps up");
}

/// A change made from an allocation other than the last logged one (made
/// past the journal) raises the floor: the old `rev` is no longer related.
#[test]
fn a_change_the_journal_missed_forces_the_walk() {
    let mut journal = Journal::<Views>::with_cap(16);
    let mut heap = Heap { handle: 7, views: Arc::default(), walk: WholeParts::default(), delta: WholeParts::default(), rev: None };
    let view = View { texture: 1, shadow: false, plane: 0, level: 0, slices: (0, 1) };
    change(&mut journal, &mut heap, 1, Some(view.clone()));
    let first = Arc::clone(&heap.views);
    let mut stats = [0; 3];
    check(&mut heap, &journal, &first, &mut stats);
    change(&mut journal, &mut heap, 2, Some(view.clone()));
    let second = Arc::clone(&heap.views);
    check(&mut heap, &journal, &second, &mut stats);
    assert_eq!(stats, [1, 1, 1], "first walked, then one journaled slot");
    // Past the journal: slot 3 changes, then a journaled change of slot 4.
    Arc::make_mut(&mut heap.views).insert(3, view.clone());
    change(&mut journal, &mut heap, 4, Some(view));
    let third = Arc::clone(&heap.views);
    check(&mut heap, &journal, &third, &mut stats);
    assert_eq!(stats[0], 2, "walked again");
    assert_eq!(heap.delta.len(), 4);
}

/// Entries of a heap past the cap: the oldest dropped, a `rev` older than
/// what is kept walks.
#[test]
fn overflow_raises_the_floor() {
    let mut journal = Journal::<Views>::with_cap(2);
    let mut heap = Heap { handle: 7, views: Arc::default(), walk: WholeParts::default(), delta: WholeParts::default(), rev: None };
    let view = |t| View { texture: t, shadow: true, plane: 0, level: 0, slices: (0, 1) };
    change(&mut journal, &mut heap, 0, Some(view(1)));
    let snapshot = Arc::clone(&heap.views);
    let mut stats = [0; 3];
    check(&mut heap, &journal, &snapshot, &mut stats);
    for slot in 1..4 {
        change(&mut journal, &mut heap, slot, Some(view(2)));
    }
    assert_eq!(journal.len(), 2);
    let snapshot = Arc::clone(&heap.views);
    check(&mut heap, &journal, &snapshot, &mut stats);
    assert_eq!(stats[..2], [2, 0]);
}
