//! W12-189: the helper's protocol around one coarse lock, with the real
//! [`Prefetch`], against a model of what it guards (`MAP.md` in
//! `scripts/formal/heaps_lock_diet` maps it to the code).
//!
//! The model: `slots` pool slots behind one heaps lock. A slot's entry is a
//! pure function ([`truth`]) of the slot, the pool's section map (`mapping`,
//! changed only under the lock and always with a `heap_epoch` bump, as a
//! remap or a section move under heaps is) and the range's pool memory
//! (`memory`, bumped by the title with no lock, as a title write is). A
//! written slot is published with the pool memory its answer read and the
//! epoch of its hold (`Stamp`). `retires` moves with no lock (a section
//! retiring).
//!
//! Checked at every write and every boundary of the submit thread: a slot
//! whose stamp holds (its epoch the current one, its memory the current
//! one) holds the entry [`truth`] gives for them (no stale publication),
//! and no answer is taken across a retire or an epoch move.
//!
//! No test sleeps: interleavings are forced with barriers, and the stress
//! runs end on counts, not time.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Barrier, Mutex};
use std::time::{Duration, Instant};

use super::*;

/// A deterministic cost of `iters` rounds, standing in for a resolve (or a write).
fn work(seed: u64, iters: u32) -> u64 {
    let mut x = seed | 1;
    for _ in 0..iters {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
    }
    std::hint::black_box(x)
}

fn truth(slot: u32, mapping: u64, memory: u64, iters: u32) -> u64 {
    work(u64::from(slot) << 40 ^ mapping << 20 ^ memory, iters)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Answer {
    value: u64,
    memory: u64,
    retires: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stamp {
    epoch: u64,
    memory: u64,
}

struct Locked {
    mapping: u64,
    entries: Vec<u64>,
    stamps: Vec<Option<Stamp>>,
}

struct World {
    heaps: Mutex<Locked>,
    epoch: AtomicU64,
    retires: AtomicU64,
    memory: Vec<AtomicU64>,
    resolve_iters: u32,
    write_iters: u32,
}

impl World {
    fn new(slots: u32, resolve_iters: u32, write_iters: u32) -> Self {
        Self {
            heaps: Mutex::new(Locked { mapping: 0, entries: vec![0; slots as usize], stamps: vec![None; slots as usize] }),
            epoch: AtomicU64::new(1),
            retires: AtomicU64::new(0),
            memory: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            resolve_iters,
            write_iters,
        }
    }

    /// Resolve: pool memory and retires read first, as `pure_resolve` and
    /// `diet_resolve` read them, then the section map as given (`mapping`:
    /// under the lock its value; off it the mirror [`remap`] stores before
    /// it moves the epoch).
    fn resolve(&self, slot: u32, mapping: u64) -> Answer {
        let memory = self.memory[slot as usize].load(Ordering::Acquire);
        let retires = self.retires.load(Ordering::Acquire);
        Answer { value: truth(slot, mapping, memory, self.resolve_iters), memory, retires }
    }

    /// W12-70 rule 5 (`par::accept`): memory and retires as the resolve read them.
    fn accept(&self, slot: u32, answer: &Answer) -> bool {
        answer.memory == self.memory[slot as usize].load(Ordering::Acquire)
            && answer.retires == self.retires.load(Ordering::Acquire)
    }

    /// Under the lock: every slot whose stamp holds names [`truth`] for it.
    fn check(&self, locked: &Locked) {
        let epoch = self.epoch.load(Ordering::Acquire);
        for (slot, stamp) in locked.stamps.iter().enumerate() {
            let Some(stamp) = stamp else { continue };
            if stamp.epoch != epoch || stamp.memory != self.memory[slot].load(Ordering::Acquire) { continue; }
            assert_eq!(locked.entries[slot], truth(slot as u32, locked.mapping, stamp.memory, self.resolve_iters),
                "slot {slot}: a stamp that holds over a stale entry");
        }
    }
}

/// The helper's job over `slots`, in holds of `hold`, as
/// `refresh_ahead_pool` runs it: with `diet`, the hold's answers before the
/// lock; under it, each slot taken from them or resolved there, written,
/// published with the hold's epoch, all checked. Its lock holds go to `holds`.
fn helper(world: &World, mirror: &AtomicU64, diet: bool, hold: usize, holds: &mut Vec<Duration>, mut between: impl FnMut()) -> Tally {
    helper_checked(world, mirror, diet, hold, holds, true, &mut between)
}

/// [`helper`]; `checking` false (the benchmark) leaves out the check after
/// each write, which costs a resolve per stamped slot.
fn helper_checked(world: &World, mirror: &AtomicU64, diet: bool, hold: usize, holds: &mut Vec<Duration>, checking: bool,
    between: &mut dyn FnMut()) -> Tally {
    let slots: Vec<u32> = (0..world.memory.len() as u32).collect();
    let mut prefetch = diet.then(|| Prefetch::new(false));
    for batch in slots.chunks(hold) {
        if let Some(prefetch) = prefetch.as_mut() {
            prefetch.fill(batch, world.epoch.load(Ordering::Acquire), |&slot| Some((0, slot)),
                |&slot| Some(world.resolve(slot, mirror.load(Ordering::Acquire))));
        }
        between();
        let mut locked = world.heaps.lock().unwrap();
        let held = Instant::now();
        let epoch = world.epoch.load(Ordering::Acquire);
        for &slot in batch {
            let taken = prefetch.as_mut().and_then(|prefetch| prefetch.take((0, slot), world.epoch.load(Ordering::Acquire),
                |answer| world.accept(slot, answer)));
            let answer = taken.unwrap_or_else(|| world.resolve(slot, locked.mapping));
            work(answer.value, world.write_iters);
            locked.entries[slot as usize] = answer.value;
            locked.stamps[slot as usize] = Some(Stamp { epoch, memory: answer.memory });
            if checking { world.check(&locked); }
        }
        holds.push(held.elapsed());
        drop(locked);
    }
    prefetch.as_ref().map_or_else(Tally::default, |prefetch| prefetch.tally)
}

/// Under the lock: the section map moves and the epoch with it, as a
/// remap processed under heaps moves `heap_epoch`.
fn remap(world: &World, mirror: &AtomicU64) {
    let mut locked = world.heaps.lock().unwrap();
    locked.mapping += 1;
    mirror.store(locked.mapping, Ordering::Release);
    world.epoch.fetch_add(1, Ordering::Release);
    world.check(&locked);
}

#[test]
fn an_answer_made_before_a_remap_under_the_lock_is_not_taken() {
    let world = World::new(4, 8, 0);
    let mirror = AtomicU64::new(0);
    let mut prefetch = Prefetch::new(false);
    prefetch.fill(&[0u32, 1, 2, 3], world.epoch.load(Ordering::Acquire), |&slot| Some((0, slot)),
        |&slot| Some(world.resolve(slot, mirror.load(Ordering::Acquire))));
    remap(&world, &mirror);
    let locked = world.heaps.lock().unwrap();
    for slot in 0..4 {
        assert_eq!(prefetch.take((0, slot), world.epoch.load(Ordering::Acquire), |a| world.accept(slot, a)), None);
    }
    drop(locked);
    assert_eq!(prefetch.tally.rejected, 4);
}

#[test]
fn an_answer_made_before_a_title_write_or_a_retire_is_not_taken() {
    let world = World::new(3, 8, 0);
    let mut prefetch = Prefetch::new(false);
    prefetch.fill(&[0u32, 1, 2], world.epoch.load(Ordering::Acquire), |&slot| Some((0, slot)),
        |&slot| Some(world.resolve(slot, 0)));
    world.memory[1].fetch_add(1, Ordering::Release);
    let _locked = world.heaps.lock().unwrap();
    let epoch = world.epoch.load(Ordering::Acquire);
    assert!(prefetch.take((0, 0), epoch, |a| world.accept(0, a)).is_some(), "untouched: taken");
    assert_eq!(prefetch.take((0, 1), epoch, |a| world.accept(1, a)), None, "its pool memory moved");
    world.retires.fetch_add(1, Ordering::Release);
    assert_eq!(prefetch.take((0, 2), epoch, |a| world.accept(2, a)), None, "a section began retiring");
}

/// The negative control: without the guards an answer made before a remap
/// is taken, and the check catches the stale entry it publishes.
#[test]
fn without_the_epoch_guard_a_stale_entry_is_caught() {
    let world = World::new(2, 8, 0);
    let mirror = AtomicU64::new(0);
    let mut prefetch = Prefetch::new(false);
    let before = world.epoch.load(Ordering::Acquire);
    prefetch.fill(&[0u32, 1], before, |&slot| Some((0, slot)), |&slot| Some(world.resolve(slot, mirror.load(Ordering::Acquire))));
    remap(&world, &mirror);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut locked = world.heaps.lock().unwrap_or_else(|e| e.into_inner());
        // The mutated take: the epoch it compares is the one read before.
        let answer = prefetch.take((0, 0), before, |_| true).expect("taken");
        locked.entries[0] = answer.value;
        locked.stamps[0] = Some(Stamp { epoch: world.epoch.load(Ordering::Acquire), memory: answer.memory });
        world.check(&locked);
    }));
    assert!(caught.is_err(), "the stale entry must be caught");
}

/// Barrier-paced: each of the helper's holds meets one remap and one title
/// write between its answers and its lock; every write is checked.
#[test]
fn every_hold_meets_a_remap_and_a_title_write_and_publishes_nothing_stale() {
    for diet in [false, true] {
        let world = World::new(64, 16, 0);
        let mirror = AtomicU64::new(0);
        let gate = Barrier::new(2);
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut round = 0u64;
                loop {
                    gate.wait();
                    if done.load(Ordering::Acquire) { break; }
                    // Between the helper's answers and its lock.
                    if round % 2 == 0 { remap(&world, &mirror); }
                    world.memory[(round as usize * 7) % 64].fetch_add(1, Ordering::Release);
                    if round % 3 == 0 { world.retires.fetch_add(1, Ordering::Release); }
                    round += 1;
                    gate.wait();
                }
            });
            let mut holds = Vec::new();
            let tally = helper(&world, &mirror, diet, 8, &mut holds, || {
                gate.wait();
                gate.wait();
            });
            done.store(true, Ordering::Release);
            gate.wait();
            if diet {
                assert!(tally.rejected > 0, "{tally:?}");
                assert!(tally.taken > 0, "{tally:?}");
            }
        });
        world.check(&world.heaps.lock().unwrap());
    }
}

/// Free-running: the helper, a submit thread that remaps under the lock and
/// checks at every boundary, and a title thread writing pool memory and
/// retiring sections; runs end on counts.
#[test]
fn concurrent_stress_publishes_nothing_stale() {
    for diet in [false, true] {
        let world = World::new(256, 32, 4);
        let mirror = AtomicU64::new(0);
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut i = 0u64;
                while !stop.load(Ordering::Acquire) {
                    if i % 4 == 0 { remap(&world, &mirror); } else { world.check(&world.heaps.lock().unwrap()); }
                    i += 1;
                    std::thread::yield_now();
                }
            });
            scope.spawn(|| {
                let mut i = 0usize;
                while !stop.load(Ordering::Acquire) {
                    world.memory[(i * 31) % 256].fetch_add(1, Ordering::Release);
                    if i % 64 == 0 { world.retires.fetch_add(1, Ordering::Release); }
                    i += 1;
                    std::thread::yield_now();
                }
            });
            for _ in 0..20 {
                helper(&world, &mirror, diet, 16, &mut Vec::new(), || {});
            }
            stop.store(true, Ordering::Release);
        });
    }
}

#[derive(Debug)]
struct Run {
    hold_max: Duration,
    hold_mean: Duration,
    wait_max: Duration,
    wait_mean: Duration,
    wait_total: Duration,
}

/// One job of `slots` with a contending submit thread taking the lock
/// `boundaries` times; the helper's holds and the submit thread's waits.
fn bench_once(diet: bool, slots: u32, resolve_iters: u32, write_iters: u32, boundaries: usize) -> Run {
    let world = World::new(slots, resolve_iters, write_iters);
    let mirror = AtomicU64::new(0);
    let started = Barrier::new(2);
    let helper_done = AtomicBool::new(false);
    let mut holds = Vec::new();
    let mut waits = Vec::new();
    std::thread::scope(|scope| {
        let submit = scope.spawn(|| {
            started.wait();
            let mut waits = Vec::with_capacity(boundaries);
            for i in 0..boundaries {
                if helper_done.load(Ordering::Acquire) { break; }
                let asked = Instant::now();
                let locked = world.heaps.lock().unwrap();
                waits.push(asked.elapsed());
                work(i as u64, 200);
                drop(locked);
                work(i as u64, 2_000);
            }
            waits
        });
        started.wait();
        for _ in 0..8 {
            helper_checked(&world, &mirror, diet, 32, &mut holds, false, &mut || {});
        }
        helper_done.store(true, Ordering::Release);
        waits = submit.join().unwrap();
    });
    let mean = |v: &[Duration]| if v.is_empty() { Duration::ZERO } else { v.iter().sum::<Duration>() / v.len() as u32 };
    Run {
        hold_max: holds.iter().copied().max().unwrap_or_default(),
        hold_mean: mean(&holds),
        wait_max: waits.iter().copied().max().unwrap_or_default(),
        wait_mean: mean(&waits),
        wait_total: waits.iter().sum(),
    }
}

/// The microbenchmark (`--ignored --nocapture`): off and on interleaved,
/// medians of 7 pairs. A resolve costs ~10x a write here, a ratio the
/// census does not give; the numbers say what the lever moves, not how
/// much it saves in a frame.
#[test]
#[ignore = "microbenchmark: run with --ignored --nocapture"]
fn bench_hold_and_wait_before_and_after() {
    let (slots, resolve, write, boundaries) = (512, 400, 40, 4_000);
    let mut off = Vec::new();
    let mut on = Vec::new();
    for _ in 0..7 {
        off.push(bench_once(false, slots, resolve, write, boundaries));
        on.push(bench_once(true, slots, resolve, write, boundaries));
    }
    let median = |runs: &[Run], f: fn(&Run) -> Duration| {
        let mut v: Vec<Duration> = runs.iter().map(f).collect();
        v.sort();
        v[v.len() / 2]
    };
    for (name, runs) in [("off", &off), ("diet", &on)] {
        println!("heaps_lock_diet bench {name:4}: hold max {:>9.1?} mean {:>8.1?} | submit wait max {:>9.1?} mean {:>8.1?} total {:>9.1?}",
            median(runs, |r| r.hold_max), median(runs, |r| r.hold_mean),
            median(runs, |r| r.wait_max), median(runs, |r| r.wait_mean), median(runs, |r| r.wait_total));
    }
}
