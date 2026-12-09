//! `VICTORY_METAL_HEAP_FIT_PRUNE` ([`FitPrune`]): what `On` skips, what it
//! keeps, and random allocate/release streams against the base.

use std::cell::{Cell, RefCell};

use proptest::prelude::*;

use super::*;

const MIB: u64 = 1 << 20;
const MEDIUM: u64 = 256 << 20;

fn pool(prune: FitPrune) -> HeapPool<u64> {
    HeapPool { prune, ..HeapPool::default() }
}

#[test]
fn the_switch_reads_one_and_shadow_and_nothing_else() {
    assert_eq!(FitPrune::parse(Some("1")), FitPrune::On);
    assert_eq!(FitPrune::parse(Some(" 1 ")), FitPrune::On);
    assert_eq!(FitPrune::parse(Some("shadow")), FitPrune::Shadow);
    for off in [None, Some(""), Some("0"), Some("on"), Some("2"), Some("SHADOW")] {
        assert_eq!(FitPrune::parse(off), FitPrune::Off, "{off:?}");
    }
}

#[test]
fn the_counters_have_their_own_line_only_with_the_lever() {
    let stats = FitStats { probes: 9, made: 4, skipped_full: 3, recheck_skipped: 2 };
    assert_eq!(stats.line(FitPrune::Off), None);
    assert_eq!(stats.line(FitPrune::On).as_deref(),
        Some("heap_fit_prune=1 heap_fit_probes=9 heap_textures_made=4 heap_fit_skipped_full=3 heap_fit_recheck_skipped=2"));
    assert!(stats.line(FitPrune::Shadow).unwrap().starts_with("heap_fit_prune=shadow heap_fit_probes=9"));
}

#[test]
fn the_line_is_due_every_4096_textures_or_600_frames() {
    let at = |made| FitStats { made, ..FitStats::default() };
    // The first texture: nothing printed yet.
    assert!(at(1).due(0, u64::MAX));
    assert!(!at(0).due(0, u64::MAX), "nothing made, nothing to print");
    assert!(!at(4096).due(1, 599));
    assert!(at(4097).due(1, 0));
    assert!(at(2).due(1, 600));
    assert!(!at(1).due(1, 6000), "no new texture since the last line");
}

/// Fills medium heap 0 with eight 32 MiB textures (its whole capacity).
fn full_medium_heap(pool: &mut HeapPool<u64>) -> Vec<HeapRef> {
    (0..8).map(|_| pool.allocate((32 * MIB, 1), |&id| (MEDIUM, Some(id)), |_| Some(0), |_| {}).unwrap().1).collect()
}

/// Mutant (a): without the `live_bytes` test `On` probes the full heap.
#[test]
fn on_does_not_probe_a_heap_its_live_textures_fill() {
    for prune in [FitPrune::Off, FitPrune::On, FitPrune::Shadow] {
        let mut pool = pool(prune);
        full_medium_heap(&mut pool);
        let probes = RefCell::new(Vec::new());
        let (id, _) = pool.allocate((32 * MIB, 1), |&id| {
            probes.borrow_mut().push(id);
            if id == 0 { (0, None) } else { (MEDIUM, Some(id)) }
        }, |_| Some(1), |_| {}).unwrap();
        assert_eq!(id, 1);
        let expected: &[u64] = if prune == FitPrune::On { &[1] } else { &[0, 1] };
        assert_eq!(*probes.borrow(), expected, "{prune:?}");
        if prune != FitPrune::Off {
            assert_eq!(pool.stats.skipped_full, 1, "{prune:?}");
        }
    }
}

/// A small heap read as full by Metal (heap 0) and a second one: `On`
/// rechecks heap 0 only once the small class freed the size.
fn stale_small_heap(pool: &mut HeapPool<u64>) -> (HeapRef, HeapRef) {
    let (_, a) = pool.allocate((256 << 10, 1), |&id| (64 * MIB, Some(id)), |_| Some(0), |_| {}).unwrap();
    // Metal reads heap 0 as full: heap 1 is made.
    let (id, b) = pool.allocate((256 << 10, 1), |&id| if id == 0 { (0, None) } else { (64 * MIB, Some(id)) }, |_| Some(1), |_| {}).unwrap();
    assert_eq!(id, 1);
    (a, b)
}

fn probes_of(pool: &mut HeapPool<u64>, size: u64, fits: u64, next: u64) -> Vec<u64> {
    let probes = RefCell::new(Vec::new());
    pool.allocate((size, 1), |&id| {
        probes.borrow_mut().push(id);
        if id == fits { (64 * MIB, Some(id)) } else { (0, None) }
    }, |_| Some(next), |_| {}).unwrap();
    probes.into_inner()
}

/// Mutant (c): freed bytes counted for all classes together would recheck
/// the small heap after a medium retirement.
#[test]
fn on_rechecks_only_after_the_class_itself_freed_the_size() {
    let mut pool = pool(FitPrune::On);
    let (_, medium) = pool.allocate((32 * MIB, 1), |&id| (MEDIUM, Some(id)), |_| Some(100), |_| {}).unwrap();
    let (_a, b) = stale_small_heap(&mut pool);
    // Heap 1 refuses: heap 0's reading is older, the class freed nothing.
    assert_eq!(probes_of(&mut pool, 256 << 10, 2, 2), [1, 2]);
    assert_eq!(pool.stats.recheck_skipped, 1);
    // 32 MiB freed in the medium class does not recheck small heap 0.
    assert!(pool.release_ref(medium, false).is_none());
    assert_eq!(probes_of(&mut pool, 256 << 10, 3, 3), [2, 3]);
    // 256 KiB freed in heap 1: heap 0 is rechecked before growing.
    assert!(pool.release_ref(b, false).is_none());
    assert_eq!(probes_of(&mut pool, 256 << 10, 0, 4), [1, 3, 0]);
}

/// Mutant (d): the base and `Shadow` recheck as before and `Off` counts nothing.
#[test]
fn off_and_shadow_recheck_after_any_refusal() {
    for prune in [FitPrune::Off, FitPrune::Shadow] {
        let mut pool = pool(prune);
        let (_a, _b) = stale_small_heap(&mut pool);
        assert_eq!(probes_of(&mut pool, 256 << 10, 0, 2), [1, 0], "{prune:?}");
        let expected = if prune == FitPrune::Off {
            FitStats::default()
        } else {
            FitStats { probes: 5, made: 3, skipped_full: 0, recheck_skipped: 1 }
        };
        assert_eq!(pool.stats, expected, "{prune:?}");
    }
}

/// Denials work as in the base under every mode: any retirement in the
/// class lifts them (`release_ref` is the base's), so growth is asked again.
#[test]
fn a_retirement_lifts_the_denial_in_every_mode() {
    for prune in [FitPrune::Off, FitPrune::On, FitPrune::Shadow] {
        let mut pool = pool(prune);
        let mut refs = full_medium_heap(&mut pool);
        // Growth is denied: the class is exhausted at 32 MiB.
        assert!(pool.allocate::<u64>((32 * MIB, 1), |_| (0, None), |_| None, |_| {}).is_none());
        let asked = Cell::new(false);
        assert!(pool.allocate::<u64>((32 * MIB, 1), |_| (0, None), |_| { asked.set(true); None }, |_| {}).is_none());
        assert!(!asked.get(), "{prune:?}: the denial stands");
        // 32 MiB retire: the next request asks for growth again.
        assert!(pool.release_ref(refs.pop().unwrap(), false).is_none());
        assert!(pool.allocate::<u64>((32 * MIB, 1), |_| (0, None), |_| { asked.set(true); None }, |_| {}).is_none());
        assert!(asked.get(), "{prune:?}: a retirement lifts the denial");
    }
}

/// Fills `heap` with `count` textures of `size`; other heaps read as full.
fn fill(pool: &mut HeapPool<u64>, heap: u64, size: u64, count: usize) -> Vec<HeapRef> {
    (0..count).map(|_| {
        let (id, reference) = pool.allocate((size, 1), |&id| if id == heap { (MEDIUM, Some(id)) } else { (0, None) },
            |_| Some(heap), |_| {}).unwrap();
        assert_eq!(id, heap);
        reference
    }).collect()
}

/// A 32 MiB request per round, growth denied. Heap 0 holds 32 MiB that
/// Metal freed after the pool read it; heaps 1 and 2 retire 8 MiB a round,
/// and `release_retired_with_heaps` moves `allocation_generation` after
/// each (the denials clear). Where each request went, how often heap 0 was
/// read; stops at the first placement.
fn starve(prune: FitPrune) -> (Vec<Option<u64>>, u64) {
    let mut pool = pool(prune);
    let mut zero = fill(&mut pool, 0, 32 * MIB, 8);
    let mut one = fill(&mut pool, 1, 8 * MIB, 32);
    let mut two = fill(&mut pool, 2, 8 * MIB, 32);
    // A texture of heap 0 retires while Metal still holds its storage.
    assert!(pool.release_ref(zero.pop().unwrap(), false).is_none());
    assert!(pool.allocate::<u64>((32 * MIB, 1), |_| (0, None), |_| None, |_| {}).is_none());
    // Metal frees it: heap 0 takes 32 MiB from here on.
    let probes_of_zero = Cell::new(0);
    let mut placed = Vec::new();
    for round in 0..6 {
        let retired = if round % 2 == 0 { one.pop() } else { two.pop() }.unwrap();
        assert!(pool.release_ref(retired, false).is_none());
        pool.exhausted_gen = [None; 2];
        for sizes in &mut pool.denied_sizes { sizes.clear(); }
        let got = pool.allocate((32 * MIB, 1), |&id| {
            if id != 0 { return (0, None); }
            probes_of_zero.set(probes_of_zero.get() + 1);
            (32 * MIB, Some(id))
        }, |_| None, |_| {});
        placed.push(got.map(|(id, _)| id));
        if placed.last().is_some_and(Option::is_some) { break; }
    }
    (placed, probes_of_zero.get())
}

/// Review P2-1: a refusal whose second pass was skipped keeps the bytes
/// retired since that pass last ran. Without it each refusal forgot them
/// and all six requests were refused while 48 MiB retired.
#[test]
fn on_keeps_the_retired_bytes_across_refusals_without_a_second_pass() {
    assert_eq!(starve(FitPrune::Off), (vec![Some(0)], 1), "the base rechecks heap 0 at once");
    assert_eq!(starve(FitPrune::Shadow), (vec![Some(0)], 1));
    // Rounds 0-2 retire 8, 16, 24 MiB: heap 0 is not read. Round 3: 32 MiB.
    assert_eq!(starve(FitPrune::On), (vec![None, None, None, Some(0)], 1));
}

/// The miss `On` may make: heap 0's space was freed after the pool read it
/// as full, and the class retired nothing since. The base rechecks heap 0;
/// `On` makes a heap instead.
#[test]
fn on_makes_a_heap_where_the_base_rechecks_space_freed_unread() {
    for prune in [FitPrune::Off, FitPrune::On] {
        let mut pool = pool(prune);
        let (_a, _b) = stale_small_heap(&mut pool);
        // Heap 1 is full now; Metal freed 256 KiB in heap 0 unseen.
        let grew = Cell::new(false);
        let (id, _) = pool.allocate((256 << 10, 1), |&id| if id == 1 { (0, None) } else { (256 << 10, Some(id)) },
            |_| { grew.set(true); Some(2) }, |_| {}).unwrap();
        if prune == FitPrune::On {
            assert_eq!((id, grew.get()), (2, true));
        } else {
            assert_eq!((id, grew.get()), (0, false));
        }
    }
}

/// Review mutant r04: placements between refusals keep the credit (the
/// mark moves only when the stale heaps are read).
#[test]
fn on_keeps_the_retired_bytes_across_placements() {
    let mut pool = pool(FitPrune::On);
    let (_a, _b) = stale_small_heap(&mut pool);
    let heap_one = |&id: &u64| if id == 1 { (64 * MIB, Some(id)) } else { (0, None) };
    let mut half: Vec<_> = (0..2).map(|_| pool.allocate((128 << 10, 1), heap_one, |_| panic!("heap 1 has room"), |_| {}).unwrap().1).collect();
    // 128 KiB retire, a placement, another 128 KiB: 256 KiB since heap 0 was read.
    assert!(pool.release_ref(half.pop().unwrap(), false).is_none());
    pool.allocate((16 << 10, 1), heap_one, |_| panic!("heap 1 has room"), |_| {}).unwrap();
    assert!(pool.release_ref(half.pop().unwrap(), false).is_none());
    assert_eq!(probes_of(&mut pool, 256 << 10, 0, 2), [1, 0], "heap 0 is rechecked before growing");
}

/// An exhausted class's first pass reads every heap, so it moves the mark:
/// the bytes retired before it do not buy a second pass afterwards.
#[test]
fn an_exhausted_pass_moves_the_mark() {
    let mut pool = pool(FitPrune::On);
    pool.allocate((32 * MIB, 1), |&id| (MEDIUM, Some(id)), |_| Some(0), |_| {}).unwrap();
    // Heap 0 reads as full; heap 1 takes seven 32 MiB and two 16 MiB textures.
    let heap_one = |&id: &u64| if id == 1 { (MEDIUM, Some(id)) } else { (0, None) };
    for _ in 0..7 { pool.allocate((32 * MIB, 1), heap_one, |_| Some(1), |_| {}).unwrap(); }
    let mut halves: Vec<_> = (0..2).map(|_| pool.allocate((16 * MIB, 1), heap_one, |_| panic!("heap 1 has room"), |_| {}).unwrap().1).collect();
    let none = |_: &u64| (0, None::<u64>);
    assert!(pool.release_ref(halves.pop().unwrap(), false).is_none());
    // 16 MiB retired: a 32 MiB request is refused without a second pass, growth denied.
    assert!(pool.allocate((32 * MIB, 1), none, |_| None, |_| {}).is_none());
    assert_eq!(pool.refused_at[1], 0);
    // The exhausted class's first pass reads heap 0 for 24 MiB.
    assert!(pool.allocate((24 * MIB, 1), none, |_| panic!("growth is denied"), |_| {}).is_none());
    assert_eq!(pool.refused_at[1], 16 * MIB);
    // Another 16 MiB: 16 MiB since heap 0 was read, short of 32.
    assert!(pool.release_ref(halves.pop().unwrap(), false).is_none());
    let probes = RefCell::new(Vec::new());
    assert!(pool.allocate((32 * MIB, 1), |&id| { probes.borrow_mut().push(id); (0, None::<u64>) }, |_| None, |_| {}).is_none());
    assert_eq!(probes.into_inner(), [1], "heap 0 is not read again");
}

/// Review mutant r20: a heap its live textures fill counts as full even in
/// a skipped second pass, so `recheck_skipped` is only what the gate saves.
#[test]
fn a_full_heap_counts_as_full_in_a_skipped_second_pass() {
    let mut pool = pool(FitPrune::Shadow);
    full_medium_heap(&mut pool);
    // Heap 0 is read as full and heap 1 made.
    pool.allocate((32 * MIB, 1), |&id| if id == 0 { (0, None) } else { (MEDIUM, Some(id)) }, |_| Some(1), |_| {}).unwrap();
    assert_eq!((pool.stats.skipped_full, pool.stats.recheck_skipped), (1, 0));
    // Heap 1 refuses; heap 0's older reading is due a second pass the class
    // freed nothing for, but its live textures fill it.
    pool.allocate((32 * MIB, 1), |&id| if id == 2 { (MEDIUM, Some(id)) } else { (0, None) }, |_| Some(2), |_| {}).unwrap();
    assert_eq!((pool.stats.skipped_full, pool.stats.recheck_skipped), (2, 0));
}

/// Review mutant r28: the running totals wrap; the bytes retired since the
/// mark are their wrapping difference.
#[test]
fn the_retired_bytes_survive_the_totals_wrapping() {
    let mut pool = HeapPool { prune: FitPrune::On, freed: [u64::MAX - (64 << 10); 2], refused_at: [u64::MAX - (64 << 10); 2], ..HeapPool::default() };
    let (_a, b) = stale_small_heap(&mut pool);
    assert!(pool.release_ref(b, false).is_none());
    assert!(pool.freed[0] < pool.refused_at[0], "the total wrapped");
    assert_eq!(probes_of(&mut pool, 256 << 10, 0, 2), [1, 0]);
}

// --- random streams -----------------------------------------------------------

/// The mock Metal a stream runs against.
#[derive(Clone, Copy, Debug)]
struct World {
    /// Metal frees some retired textures late (`Op::Release`'s flag).
    lag: bool,
    /// Fragmentation: a heap's last few thirty-seconds never fit.
    waste: bool,
    /// Heaps a class may hold (admission).
    limit: usize,
    /// Requests at three alignments, not one.
    aligns: bool,
    /// `allocation_generation` moves after every retirement, as
    /// `release_retired_with_heaps` does: the next request finds the
    /// denials cleared (`TextureHeaps::allocate`).
    gen_after_release: bool,
    /// Small textures of 128 and 256 KiB only, so small heaps fill too.
    big_small: bool,
}

const ALIGNS: [u64; 3] = [1, 16 << 10, 64 << 10];

/// A heap like Metal's: `used` holds the live textures and the retired ones
/// Metal has not freed yet (`lagged`); `waste` is fragmentation.
struct Heap {
    id: u64,
    capacity: u64,
    used: Cell<u64>,
    lagged: Cell<u64>,
    waste: u64,
    /// By alignment: Metal freed lagged bytes after the pool last read the
    /// heap at it.
    unseen: Cell<[bool; 3]>,
}

impl Heap {
    fn available(&self, align: u64) -> u64 {
        self.capacity.saturating_sub(self.used.get() + self.waste) & !(align - 1)
    }
}

#[derive(Clone, Debug)]
enum Op {
    /// Small (`false`) or medium class, a size index and an alignment index.
    Allocate(bool, usize, usize),
    /// A live texture by index; pressure; whether Metal frees it later.
    Release(usize, bool, bool),
    /// Metal frees one heap's lagged bytes.
    Reclaim(usize),
    /// `allocation_generation` moved: `TextureHeaps` clears the denials.
    Generation,
}

/// Streaming: textures come faster than they go, the heaps stay near full.
fn streaming_op() -> impl Strategy<Value = Op> {
    prop_oneof![
        8 => (any::<bool>(), 0usize..5, 0usize..3).prop_map(|(medium, i, a)| Op::Allocate(medium, i, a)),
        5 => (0usize..64, Just(false), prop::bool::weighted(0.3)).prop_map(|(i, p, l)| Op::Release(i, p, l)),
        1 => (0usize..8).prop_map(Op::Reclaim),
    ]
}

const SMALL_SIZES: [u64; 4] = [16 << 10, 64 << 10, 128 << 10, 256 << 10];
const BIG_SMALL_SIZES: [u64; 4] = [128 << 10, 256 << 10, 256 << 10, 256 << 10];
const MEDIUM_SIZES: [u64; 5] = [4 * MIB, 8 * MIB, 16 * MIB, 24 * MIB, 32 * MIB];

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        5 => (any::<bool>(), 0usize..5, 0usize..3).prop_map(|(medium, i, a)| Op::Allocate(medium, i, a)),
        3 => (0usize..64, prop::bool::weighted(0.1), any::<bool>()).prop_map(|(i, p, l)| Op::Release(i, p, l)),
        1 => (0usize..8).prop_map(Op::Reclaim),
        1 => Just(Op::Generation),
    ]
}

/// One allocate's result: the heap, or `None`; whether it made a heap; fit calls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Step {
    heap: Option<u64>,
    grew: bool,
    probes: u64,
}

#[derive(Debug, Default)]
struct Trace {
    steps: Vec<Step>,
    made: u64,
    probes: u64,
    /// Allocations that grew or refused while an existing heap would have
    /// taken the texture, by a standing denial (no probe, no growth asked:
    /// the base's own rule) or otherwise.
    denied_misses: u64,
    misses: u64,
    refused: u64,
    stats: FitStats,
}

impl World {
    fn run(&self, prune: FitPrune, ops: &[Op]) -> Trace {
        let mut pool = HeapPool::<Heap> { prune, ..HeapPool::default() };
        let mut live: Vec<(HeapRef, u64)> = Vec::new();
        let mut trace = Trace::default();
        let next_id = Cell::new(0);
        let mut generation_moved = false;
        for op in ops {
            match *op {
                Op::Allocate(medium, i, a) => {
                    if std::mem::take(&mut generation_moved) {
                        pool.exhausted_gen = [None; 2];
                        for sizes in &mut pool.denied_sizes { sizes.clear(); }
                    }
                    let size = if medium {
                        MEDIUM_SIZES[i]
                    } else if self.big_small {
                        BIG_SMALL_SIZES[i % 4]
                    } else {
                        SMALL_SIZES[i % 4]
                    };
                    let a = if self.aligns { a } else { 0 };
                    let align = ALIGNS[a];
                    let class = SizeClass::for_size(size).unwrap();
                    // The heaps that would take it, before the call.
                    let fitting: Vec<(u64, bool)> = pool.slots.iter()
                        .filter(|slot| slot.class == class && slot.heap.available(align) >= size)
                        .map(|slot| (slot.heap.id, slot.heap.unseen.get()[a])).collect();
                    let held = pool.slots.iter().filter(|slot| slot.class == class).count();
                    let (probes, grew, asked) = (Cell::new(0), Cell::new(false), Cell::new(false));
                    let got = pool.allocate((size, align), |heap: &Heap| {
                        probes.set(probes.get() + 1);
                        let mut unseen = heap.unseen.get();
                        unseen[a] = false;
                        heap.unseen.set(unseen);
                        let bytes = heap.available(align);
                        if bytes < size { return (bytes, None); }
                        heap.used.set(heap.used.get() + size);
                        (bytes, Some(heap.id))
                    }, |capacity| {
                        asked.set(true);
                        (held < self.limit).then(|| {
                            let id = next_id.get();
                            next_id.set(id + 1);
                            grew.set(true);
                            let waste = if self.waste { (id * 7919 % 5) * capacity / 32 } else { 0 };
                            Heap { id, capacity, used: Cell::new(0), lagged: Cell::new(0), waste, unseen: Cell::new([false; 3]) }
                        })
                    }, |_| {});
                    let heap = got.map(|(id, reference)| {
                        live.push((reference, id));
                        id
                    });
                    let existing = heap.is_some() && !grew.get();
                    if !existing && !fitting.is_empty() {
                        if heap.is_none() && probes.get() == 0 && !asked.get() {
                            trace.denied_misses += 1;
                        } else {
                            // Only space Metal freed unread at this alignment is given up.
                            assert!(prune == FitPrune::On && fitting.iter().all(|&(_, unseen)| unseen),
                                "{prune:?} gave up {fitting:?} for {size} at {align} ({op:?})");
                            trace.misses += 1;
                        }
                    }
                    trace.made += u64::from(grew.get() && heap.is_some());
                    trace.refused += u64::from(heap.is_none());
                    trace.probes += probes.get();
                    trace.steps.push(Step { heap, grew: grew.get(), probes: probes.get() });
                }
                Op::Release(i, pressure, later) if !live.is_empty() => {
                    let (reference, id) = live.swap_remove(i % live.len());
                    let size = reference.size();
                    let heap = &pool.slots.iter().find(|slot| slot.heap.id == id).unwrap().heap;
                    if self.lag && later {
                        heap.lagged.set(heap.lagged.get() + size);
                    } else {
                        heap.used.set(heap.used.get() - size);
                    }
                    // `release_ref` drops the heap's readings.
                    heap.unseen.set([false; 3]);
                    pool.release_ref(reference, pressure);
                    generation_moved |= self.gen_after_release;
                }
                Op::Release(..) => {}
                Op::Reclaim(i) if !pool.slots.is_empty() => {
                    let heap = &pool.slots[i % pool.slots.len()].heap;
                    if heap.lagged.get() != 0 {
                        heap.used.set(heap.used.get() - heap.lagged.get());
                        heap.lagged.set(0);
                        heap.unseen.set([true; 3]);
                    }
                }
                Op::Reclaim(_) => {}
                Op::Generation => generation_moved = true,
            }
            for slot in &pool.slots {
                assert!(slot.heap.used.get() >= slot.live_bytes, "Metal holds at least the live textures");
            }
        }
        if prune != FitPrune::Off {
            assert_eq!((pool.stats.probes, pool.stats.made), (trace.probes, trace.steps.iter().filter(|s| s.heap.is_some()).count() as u64));
        }
        trace.stats = pool.stats;
        trace
    }
}

fn world(lag: bool, waste: bool) -> World {
    World { lag, waste, limit: 3, aligns: false, gen_after_release: false, big_small: false }
}

/// Production order under pressure: two heaps a class, three alignments,
/// the generation moved after every retirement, small heaps that fill.
fn pressed(lag: bool, waste: bool) -> World {
    World { lag, waste, limit: 2, aligns: true, gen_after_release: true, big_small: true }
}

/// `Shadow` against `Off`, and `On` against `Off` with no late frees: the
/// same placements and heaps; `On` probes no more at any step, unless
/// fragmentation hides a heap it did not read (`waste`).
fn on_places_as_the_base(world: World, ops: &[Op]) -> Result<(), TestCaseError> {
    let base = world.run(FitPrune::Off, ops);
    let on = world.run(FitPrune::On, ops);
    let shadow = world.run(FitPrune::Shadow, ops);
    prop_assert_eq!(&shadow.steps, &base.steps);
    prop_assert_eq!(on.steps.len(), base.steps.len());
    for (i, (on, base)) in on.steps.iter().zip(&base.steps).enumerate() {
        prop_assert_eq!((on.heap, on.grew), (base.heap, base.grew), "step {}", i);
        if !world.waste {
            prop_assert!(on.probes <= base.probes, "step {}: {} > {}", i, on.probes, base.probes);
        }
    }
    prop_assert_eq!(on.misses, 0);
    Ok(())
}

proptest! {
    // No seed file in the tree: a failure prints its minimal input.
    #![proptest_config(ProptestConfig { cases: 512, failure_persistence: None, ..ProptestConfig::default() })]

    /// Metal frees at retirement and wastes nothing: a heap takes a
    /// texture exactly when its live bytes leave room.
    #[test]
    fn on_matches_the_base_when_live_bytes_are_exact(ops in prop::collection::vec(op(), 1..160)) {
        on_places_as_the_base(world(false, false), &ops)?;
    }

    /// The same under pressure: denials, full small heaps, three alignments.
    #[test]
    fn on_matches_the_base_under_pressure(ops in prop::collection::vec(streaming_op(), 300..900), waste in any::<bool>()) {
        on_places_as_the_base(pressed(false, waste), &ops)?;
    }

    /// Metal frees some retired textures late and wastes space: every mode
    /// gives up a heap that would take the texture only by a standing
    /// denial, and `On` besides only for space Metal freed unread at the
    /// request's alignment (checked inside `run`).
    #[test]
    fn on_gives_up_only_space_metal_freed_unseen(ops in prop::collection::vec(op(), 1..160)) {
        world(true, true).run(FitPrune::On, &ops);
    }

    #[test]
    fn on_gives_up_only_space_metal_freed_unseen_under_pressure(ops in prop::collection::vec(streaming_op(), 300..900)) {
        let world = pressed(true, true);
        for prune in [FitPrune::Off, FitPrune::On] { world.run(prune, &ops); }
    }
}

/// Fixed streams of the proptests' ops: fit calls, heaps made, refusals and
/// what the pressed regime reaches, base against `On` (`--nocapture`).
#[test]
fn on_corpus_counts() {
    use proptest::strategy::ValueTree;
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
    let mut gated_somewhere = false;
    for (name, streaming, world) in [
        ("mixed exact <=3", false, world(false, false)),
        ("mixed waste <=3", false, world(false, true)),
        ("mixed lag+waste <=3", false, world(true, true)),
        ("pressed exact", true, pressed(false, false)),
        ("pressed waste", true, pressed(false, true)),
        ("pressed lag+waste", true, pressed(true, true)),
    ] {
        let mut runner = TestRunner::new_with_rng(Config::default(), TestRng::from_seed(RngAlgorithm::ChaCha, &[7; 32]));
        let (mut base, mut on) = ([0u64; 5], [0u64; 5]);
        let mut stats = FitStats::default();
        for _ in 0..1000 {
            let ops = if streaming {
                prop::collection::vec(streaming_op(), 600).new_tree(&mut runner).unwrap().current()
            } else {
                prop::collection::vec(op(), 160).new_tree(&mut runner).unwrap().current()
            };
            let (b, o) = (world.run(FitPrune::Off, &ops), world.run(FitPrune::On, &ops));
            for (sum, t) in [(&mut base, &b), (&mut on, &o)] {
                for (k, v) in [t.probes, t.made, t.refused, t.misses, t.denied_misses].into_iter().enumerate() { sum[k] += v; }
            }
            stats.skipped_full += o.stats.skipped_full;
            stats.recheck_skipped += o.stats.recheck_skipped;
        }
        println!("heap fit corpus [{name}]: base probes={} heaps_made={} refused={} denied_misses={} | on probes={} heaps_made={} refused={} misses={} denied_misses={} skipped_full={} recheck_skipped={}",
            base[0], base[1], base[2], base[4], on[0], on[1], on[2], on[3], on[4], stats.skipped_full, stats.recheck_skipped);
        assert!(on[0] < base[0], "On probes less");
        assert!(on[1] <= base[1] + on[3], "On makes no heap beyond its misses");
        if streaming {
            assert!(base[2] > 1000 && stats.skipped_full > 0, "the pressed regime reaches refusals and full heaps");
            gated_somewhere |= stats.recheck_skipped > 0;
        }
        if world.lag && streaming { assert!(on[3] > 0, "late frees reach misses"); }
    }
    assert!(gated_somewhere, "a second pass is skipped somewhere");
}
