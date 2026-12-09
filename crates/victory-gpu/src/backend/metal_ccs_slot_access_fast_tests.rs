use super::*;
use crate::backend::metal_ccs_summary::{AtomicOp, CommutativeMap, MapRef, SlotAccess};

/// The differential fuzz's seed and case count (each case: one random
/// `SlotAccess`, every probed slot × every `reached` × both `same_atomics`).
const SEED: u64 = 0x5107_ACCE_55FA_5701;
const CASES: usize = 15_000;

/// xorshift64*: a fixed stream for a seed, no dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const OPS: [AtomicOp; 9] = {
    use AtomicOp::*;
    [Add, Sub, SMin, SMax, UMin, UMax, And, Or, Xor]
};

/// Read, Write, or one of `maps` atomics (few, so equal maps meet often).
fn access(rng: &mut Rng, maps: u64) -> BindingAccess {
    match rng.below(4) {
        0 => BindingAccess::Read,
        1 => BindingAccess::Write,
        _ => BindingAccess::Atomic(MapRef::new(CommutativeMap::Uniform(OPS[rng.below(maps) as usize]))),
    }
}

/// A random slot list: empty, small, or hundreds of slots, over a narrow or
/// a wide range (duplicates or not), shuffled.
fn slots(rng: &mut Rng) -> Vec<(u32, BindingAccess)> {
    let len = match rng.below(8) {
        0 => 0,
        1 => 1,
        2 | 3 | 4 => 1 + rng.below(12) as usize,
        5 | 6 => 1 + rng.below(64) as usize,
        _ => 100 + rng.below(400) as usize,
    };
    let range = [2, 8, 64, 1 << 20][rng.below(4) as usize];
    let maps = 1 + rng.below(3);
    let mut slots: Vec<_> = (0..len).map(|_| (rng.below(range) as u32, access(rng, maps))).collect();
    // A run of one slot's bindings, all atomics of one map, now and then:
    // the case where `same_atomics` keeps the atomic.
    if rng.below(4) == 0 && !slots.is_empty() {
        let at = rng.below(slots.len() as u64) as usize;
        let slot = slots[at].0;
        let atomic = BindingAccess::Atomic(MapRef::new(CommutativeMap::Uniform(OPS[0])));
        for _ in 0..rng.below(5) {
            slots.push((slot, atomic.clone()));
        }
        for i in (1..slots.len()).rev() {
            slots.swap(i, rng.below(i as u64 + 1) as usize);
        }
    }
    slots
}

fn slot_access(slots: Vec<(u32, BindingAccess)>, unlisted: BindingAccess, mode: Mode) -> SlotAccess {
    let index = SlotIndex::build(&slots, mode);
    SlotAccess { heap: 1, slots, unlisted, raw_write: false, index }
}

/// Every `reached` the callers pass for `slot` named `count` times.
fn reaches(count: usize, rng: &mut Rng) -> [Option<usize>; 6] {
    [None, Some(0), Some(count.saturating_sub(1)), Some(count), Some(count + 1), Some(rng.below(1000) as usize)]
}

/// The old `of_in` (a scan) and the indexed one agree on every slot the
/// list names and some it does not, for every `reached` and both
/// `same_atomics`, unlisted read, write or atomic.
#[test]
fn indexed_of_in_equals_the_scan() {
    let mut rng = Rng(SEED);
    let mut compared = 0u64;
    for _ in 0..CASES {
        let slots = slots(&mut rng);
        let unlisted = access(&mut rng, 3);
        let fast = slot_access(slots, unlisted, Mode::On);
        let mut probes: Vec<u32> = fast.slots.iter().map(|(slot, _)| *slot).collect();
        probes.extend([0, 1, u32::MAX, rng.next() as u32]);
        if let Some(max) = probes.iter().copied().filter(|&s| s != u32::MAX).max() {
            probes.push(max + 1);
        }
        for slot in probes {
            let count = fast.slots.iter().filter(|(s, _)| *s == slot).count();
            for reached in reaches(count, &mut rng) {
                for same_atomics in [false, true] {
                    let old = fast.of_in_scan(slot, reached, same_atomics);
                    let new = fast.of_in(slot, reached, same_atomics);
                    assert_eq!(new, old, "seed {SEED:#x} slot {slot} reached {reached:?} same_atomics {same_atomics} {fast:?}");
                    compared += 1;
                }
            }
        }
    }
    eprintln!("slot access fuzz: cases {CASES} seed {SEED:#x} compared {compared} mismatches 0");
    assert!(compared > 1_000_000, "{compared}");
}

/// The locked probes' `reached` by the sorted list equals the scan, on the
/// list it was built for; another list (by address or length) scans.
#[test]
fn indexed_reached_equals_the_scan() {
    let mut rng = Rng(SEED ^ 0xFEED);
    for _ in 0..CASES {
        let list: Vec<u32> = slots(&mut rng).into_iter().map(|(slot, _)| slot).collect();
        let cache = ReachedCache::default();
        let mut probes = list.clone();
        probes.extend([0, 1, u32::MAX, rng.next() as u32]);
        for index in probes {
            let old = list.iter().filter(|&&s| s == index).count();
            assert_eq!(reached(&cache, Mode::On, &list, index), old, "seed {:#x} index {index} {list:?}", SEED ^ 0xFEED);
            assert_eq!(reached(&ReachedCache::default(), Mode::Off, &list, index), old);
        }
        let other: Vec<u32> = list.iter().map(|s| s.wrapping_add(1)).collect();
        if let Some(&index) = other.first() {
            let old = other.iter().filter(|&&s| s == index).count();
            assert_eq!(reached(&cache, Mode::On, &other, index), old);
        }
    }
}

/// Off builds no index and answers by the scan; `shadow` keeps the scan's
/// answer.
#[test]
fn off_builds_nothing_and_shadow_keeps_the_old_answer() {
    let slots = vec![(3, BindingAccess::Read), (3, BindingAccess::Write), (5, BindingAccess::Read)];
    assert!(SlotIndex::build(&slots, Mode::Off).0.is_none());
    let shadow = slot_access(slots.clone(), BindingAccess::Read, Mode::Shadow);
    let before = MISMATCHES.load(Ordering::Relaxed);
    for slot in [3, 5, 9] {
        for reached in [None, Some(0), Some(1), Some(2), Some(3)] {
            for same in [false, true] {
                assert_eq!(shadow.of_in(slot, reached, same), shadow.of_in_scan(slot, reached, same));
            }
        }
    }
    assert_eq!(MISMATCHES.load(Ordering::Relaxed), before);
    // A stale index under `shadow` still answers as before: the old answer is kept.
    let stale = SlotAccess { slots: vec![(3, BindingAccess::Read)], ..shadow };
    assert_eq!(stale.of_in(3, Some(1), false), BindingAccess::Read);
    assert!(MISMATCHES.load(Ordering::Relaxed) > before);
}

/// The index takes no part in equality or `Debug`: an access with one
/// prints and compares as without.
#[test]
fn the_index_is_neither_compared_nor_printed() {
    let slots = vec![(3, BindingAccess::Read)];
    let on = slot_access(slots.clone(), BindingAccess::Write, Mode::On);
    let off = slot_access(slots, BindingAccess::Write, Mode::Off);
    assert_eq!(on, off);
    assert_eq!(format!("{on:?}"), format!("{off:?}"));
    assert_eq!(format!("{off:?}"), "SlotAccess { heap: 1, slots: [(3, Read)], unlisted: Write, raw_write: false }");
}

#[test]
fn mode_parses_and_logs_its_counter() {
    assert_eq!(Mode::parse(None), (Mode::On, false), "unset is on");
    assert_eq!(Mode::parse(Some("")), (Mode::On, false), "empty is on");
    assert_eq!(Mode::parse(Some("0")), (Mode::Off, false));
    assert_eq!(Mode::parse(Some("off")), (Mode::Off, false));
    assert_eq!(Mode::parse(Some("1")), (Mode::On, false));
    assert_eq!(Mode::parse(Some(" shadow ")), (Mode::Shadow, false));
    assert_eq!(Mode::parse(Some("on")), (Mode::Off, true));
    assert_eq!(Mode::Off.start_line(), None);
    for mode in [Mode::On, Mode::Shadow] {
        assert!(mode.start_line().is_some_and(|line| line.contains(" ccs_slot_access_fast_active=1 ")));
    }
    assert_eq!(counts_line(16, 0), "[vm-ccs-slot-access] shadow checked=16 mismatches=0");
}
