use super::*;
use std::sync::Mutex;

fn fact(gpu_va: u64, metadata: u64, key: Option<[u32; 2]>) -> SlotFact {
    SlotFact { gpu_va, metadata, key, gpu_pool: false, is_pool_key: false, is_null_entry: gpu_va == 0 && metadata == 0 }
}

#[test]
fn the_switch_reads_shadow_and_on() {
    assert_eq!(parse(None), Mode::Off);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some(" shadow ")), Mode::Shadow);
    assert_eq!(parse(Some("1")), Mode::On);
    assert_eq!(parse(Some("on")), Mode::On);
    assert_eq!(parse(Some("2")), Mode::Off);
}

#[test]
fn a_cell_is_32_bytes_and_holds_one_slot() {
    assert_eq!(std::mem::size_of::<SlotFactCell>(), 32);
    assert_eq!(std::mem::align_of::<SlotFactCell>(), 32);
    let cell = SlotFactCell::default();
    assert_eq!(cell.read(), CellRead::Miss);
    let with_key = SlotFact {
        gpu_va: 0x1000,
        metadata: 0x8000_0000_0000_0040,
        key: Some([7, u32::MAX]),
        gpu_pool: true,
        is_pool_key: true,
        is_null_entry: false,
    };
    cell.fill(with_key);
    assert_eq!(cell.read(), CellRead::Hit(with_key));
    let tex_zero = SlotFact {
        gpu_va: 0,
        metadata: 0,
        key: Some([3, 1]),
        gpu_pool: true,
        is_pool_key: false,
        is_null_entry: false,
    };
    cell.fill(tex_zero);
    assert_eq!(cell.read(), CellRead::Hit(tex_zero));
    // A key of [0, 0] is a key, not none.
    let zero = fact(0, 0, Some([0, 0]));
    cell.fill(zero);
    assert_eq!(cell.read(), CellRead::Hit(zero));
    cell.fill(fact(0, 0, None));
    assert_eq!(cell.read(), CellRead::Hit(fact(0, 0, None)));
}

#[test]
fn a_cell_being_written_reads_torn() {
    let cell = SlotFactCell::default();
    cell.fill(fact(1, 2, None));
    cell.seq.fetch_add(1, Ordering::Relaxed);
    assert_eq!(cell.read(), CellRead::Torn);
    cell.seq.fetch_add(1, Ordering::Relaxed);
    assert_eq!(cell.read(), CellRead::Hit(fact(1, 2, None)));
}

/// The slots `close` would refill now, without refilling them (legacy mode).
fn listed(table: &SlotFactsTable) -> Vec<u32> {
    let dirty = table.legacy_dirty().expect("listed() is for legacy DirtyBits mode");
    let mut slots = Vec::new();
    dirty.take(|slot| slots.push(slot));
    for &slot in &slots {
        dirty.set(slot);
    }
    slots
}

#[test]
fn a_marked_slot_misses_until_the_hold_refills_it() {
    let table = SlotFactsTable::new_with_flat_v5(1, 2, 10, 12, false, false);
    assert_eq!(table.read(3), Some(CellRead::Miss));
    assert_eq!(table.read(12), None);
    table.fill(3, fact(0x30, 64, Some([3, 1])));
    assert!(!table.is_open(), "a fill lists nothing");
    table.close(|_| unreachable!("nothing marked"));
    assert_eq!(table.read(3), Some(CellRead::Hit(fact(0x30, 64, Some([3, 1])))));
    // A write: emptied at once and listed.
    table.mark(3);
    assert_eq!(table.read(3), Some(CellRead::Miss));
    assert!(table.is_open());
    // A second mark of the same slot finds it empty: listed once.
    table.mark(3);
    assert_eq!(listed(&table), [3]);
    // A slot of a made page never filled has no answer to take back:
    // nothing written, nothing listed. One past the cells neither.
    let seq = table.cell(11).unwrap().seq.load(Ordering::Relaxed);
    table.mark(11);
    table.mark(12);
    assert_eq!(table.cell(11).unwrap().seq.load(Ordering::Relaxed), seq, "an empty cell is not written");
    assert_eq!(listed(&table), [3]);
    table.close(|index| fact(u64::from(index) << 8, 32, None));
    assert_eq!(table.read(3), Some(CellRead::Hit(fact(0x300, 32, None))));
    assert_eq!(table.read(11), Some(CellRead::Miss));
    assert_eq!(table.read(12), None);
    assert!(!table.is_open());
    assert!(listed(&table).is_empty());
    // A close without a change refills nothing.
    table.close(|_| unreachable!());
}

#[test]
fn a_filled_dirty_slot_is_refilled_once_at_close() {
    let table = SlotFactsTable::new_with_flat_v5(1, 2, 4, 4, false, false);
    table.fill(0, fact(1, 1, None));
    table.close(|_| unreachable!());
    table.mark(0);
    // A probe's miss under the same hold (after the write) fills it again;
    // the next write marks it again. One refill at the close.
    table.fill(0, fact(2, 2, None));
    table.mark(0);
    let mut refills = 0;
    table.close(|_| { refills += 1; fact(3, 3, None) });
    assert_eq!(refills, 1);
    assert_eq!(table.read(0), Some(CellRead::Hit(fact(3, 3, None))));
}

/// W12-238's title carry empties a filled cell with no heaps lock and lists
/// it, so the next hold refills it; an empty one stays as it is.
#[test]
fn a_withdrawn_cell_is_refilled_by_the_next_hold() {
    let table = SlotFactsTable::new_with_flat_v5(1, 2, 8, 8, false, false);
    table.fill(2, fact(1, 1, Some([2, 1])));
    table.withdraw_unlocked(2);
    table.withdraw_unlocked(5);
    assert_eq!(table.read(2), Some(CellRead::Miss));
    assert!(table.is_open());
    assert!(take_any_open());
    assert_eq!(listed(&table), [2]);
    // The next hold's drain moves the key (a mark: the cell is empty).
    table.mark(2);
    table.close(|_| fact(1, 1, Some([2, 9])));
    assert_eq!(table.read(2), Some(CellRead::Hit(fact(1, 1, Some([2, 9])))));
    assert_eq!(table.read(5), Some(CellRead::Miss));
}

#[test]
fn a_torn_cell_is_read_again_then_missed() {
    let table = SlotFactsTable::new(1, 2, 4, 4, false);
    table.fill(1, fact(7, 7, None));
    let cell = table.cell(1).unwrap();
    cell.seq.fetch_add(1, Ordering::Relaxed);
    assert_eq!(table.read_counted(1), Some((CellRead::Torn, TORN_SPINS)));
    cell.seq.fetch_add(1, Ordering::Relaxed);
    assert_eq!(table.read_counted(1), Some((CellRead::Hit(fact(7, 7, None)), 0)));
}

fn truth_free(index: u32) -> SlotFact {
    fact(u64::from(index), 1, None)
}

#[test]
fn pages_are_made_on_first_fill_and_never_move() {
    let slots = (PAGE * 3 + 5) as u32;
    let table = SlotFactsTable::new_with_flat_v5(9, 9, slots, slots, false, false);
    assert_eq!(table.pages.len(), 4);
    table.fill(0, fact(1, 1, None));
    let first = std::ptr::from_ref(table.cell(0).unwrap());
    table.fill(slots - 1, fact(2, 2, None));
    table.fill((PAGE * 2) as u32, fact(3, 3, None));
    assert_eq!(std::ptr::from_ref(table.cell(0).unwrap()), first);
    assert!(table.pages[1].get().is_none());
    // Unmade pages have nothing to take back: nothing listed.
    table.close(|index| truth_free(index));
    table.mark(PAGE as u32 + 1);
    assert!(!table.is_open());
    assert!(listed(&table).is_empty());
    assert_eq!(table.read(slots - 1), Some(CellRead::Hit(fact(2, 2, None))));
    assert_eq!(table.read(PAGE as u32), Some(CellRead::Miss));
}

#[test]
fn the_registry_finds_tables_by_buffer_and_title() {
    let table = Arc::new(SlotFactsTable::new(0xdead_0000, 0xbeef_0000, 4, 4, false));
    register(table.clone());
    assert!(std::ptr::eq(by_buffer(0xbeef_0000).unwrap(), table.as_ref()));
    assert!(std::ptr::eq(by_title(0xdead_0000).unwrap(), table.as_ref()));
    assert!(by_buffer(0xbeef_0001).is_none());
}

#[test]
fn the_sink_marks_only_with_a_table() {
    FactsSink::default().mark(3);
    let table = Arc::new(SlotFactsTable::new_with_flat_v5(1, 1, 8, 8, false, false));
    table.fill(3, fact(1, 1, None));
    table.close(|_| unreachable!());
    let mut sink = FactsSink::new(Some(table.clone()));
    sink.mark(3);
    assert_eq!(table.read(3), Some(CellRead::Miss));
    assert_eq!(format!("{sink:?}"), "FactsSink(true)");
    assert_eq!(listed(&table), [3]);
}

#[test]
fn flat_v5_sink_refills_only_probed_slots_via_detached_dirty_log() {
    let table = Arc::new(SlotFactsTable::new_with_flat_v5(1, 1, 16, 16, false, true));
    table.fill(2, fact(0x20, 64, Some([2, 1])));
    table.fill(5, fact(0x50, 64, Some([5, 1])));
    // Probe slot 5 only; leave slot 2 unprobed.
    assert_eq!(table.read(5), Some(CellRead::Hit(fact(0x50, 64, Some([5, 1])))));

    let mut sink = FactsSink::new(Some(table.clone()));
    sink.mark(2);
    sink.mark(5);
    sink.mark(5); // deduped because FILLED was cleared
    assert_eq!(table.read(2), Some(CellRead::Miss));
    assert_eq!(table.read(5), Some(CellRead::Miss));

    let detached = sink.take_flat_dirty();
    assert_eq!(detached, [5]);
    assert!(sink.take_flat_dirty().is_empty(), "detached buffer must leave sink empty before callback");
    let mut refilled = Vec::new();
    table.close_flat(&[&detached], |idx| {
        refilled.push(idx);
        fact(0x500, 64, Some([idx, 2]))
    });
    sink.restore_flat_dirty(detached);
    assert_eq!(refilled, [5]);
    assert_eq!(table.read(5), Some(CellRead::Hit(fact(0x500, 64, Some([5, 2])))));
    // Slot 2 was unprobed when marked, so it stayed Miss (never stale).
    assert_eq!(table.read(2), Some(CellRead::Miss));
}

#[test]
fn reached_counts_as_the_scan_did() {
    let slots = [5, 1, 5, 9, 5, 1, 0, 42];
    let reached = Reached::new(&slots);
    for index in 0..50 {
        assert_eq!(reached.count(index), slots.iter().filter(|&&slot| slot == index).count(), "{index}");
    }
    assert_eq!(Reached::new(&[]).count(3), 0);
    // Up to 64 slots on the stack; more still count right.
    assert!(!Reached::new(&[7; REACHED_INLINE]).spilled());
    let many: Vec<u32> = (0..200).map(|i| i % 50).collect();
    let reached = Reached::new(&many);
    assert!(reached.spilled());
    assert_eq!(reached.count(49), 4);
}

fn buffer_facts(va: u64, bytes: u64) -> ViewFacts {
    ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(va, bytes), counter: None, texture: None, is_uav: false }
}

#[test]
fn record_facts_follow_the_locked_read() {
    let cache = RecordFacts::new();
    let facts = buffer_facts(0x4000, 256);
    let live = AtomicBool::new(true);
    let locks = AtomicU32::new(0);
    let locked = |answer: Option<ViewFacts>| { locks.fetch_add(1, Ordering::Relaxed); answer };
    // A constant or placed record: read as before, nothing cached.
    assert_eq!(record_facts(&cache, [1, 1 << 30], false, || true, || locked(Some(facts))), (Some(facts), false));
    assert_eq!(cache.read([1, 1 << 30]), RecordRead::Miss);
    // A table record: one locked read, then none while it lives.
    let key = [5, 3];
    assert_eq!(record_facts(&cache, key, true, || live.load(Ordering::Relaxed), || locked(Some(facts))), (Some(facts), true));
    for _ in 0..3 {
        assert_eq!(record_facts(&cache, key, true, || live.load(Ordering::Relaxed), || unreachable!()), (Some(facts), false));
    }
    // Freed: no view, as the locked read finds none.
    live.store(false, Ordering::Relaxed);
    assert_eq!(record_facts(&cache, key, true, || live.load(Ordering::Relaxed), || unreachable!()), (None, false));
    // The index reused by a new generation: the old answer is not taken.
    let other = ViewFacts { class: ViewClass::Texture, title: TitleRange::Unknown, counter: None, texture: None, is_uav: false };
    assert_eq!(record_facts(&cache, [5, 4], true, || true, || locked(Some(other))), (Some(other), true));
    assert_eq!(record_facts(&cache, [5, 4], true, || true, || unreachable!()), (Some(other), false));
    // A record freed before its read: nothing kept.
    assert_eq!(record_facts(&cache, [6, 1], true, || false, || locked(None)), (None, true));
    assert_eq!(cache.read([6, 1]), RecordRead::Miss);
    // A counter: read locked every time.
    let counter = ViewFacts { counter: Some(Some(0x10)), ..facts };
    assert_eq!(record_facts(&cache, [7, 1], true, || true, || locked(Some(counter))), (Some(counter), true));
    assert_eq!(cache.read([7, 1]), RecordRead::Slow);
    assert_eq!(record_facts(&cache, [7, 1], true, || true, || locked(Some(counter))), (Some(counter), true));
    assert_eq!(locks.load(Ordering::Relaxed), 6);
}

#[test]
fn every_cacheable_fact_round_trips() {
    let cell = RecordCell::default();
    for class in [ViewClass::Sampler, ViewClass::Texture, ViewClass::NoResource, ViewClass::Buffer] {
        for title in [TitleRange::Null, TitleRange::Unknown, TitleRange::Range(0xffff_ffff_0000, u64::from(u32::MAX)), TitleRange::Range(1, 0)] {
            for is_uav in [false, true] {
                cell.write(9, Some((class, title, is_uav)));
                assert_eq!(cell.read(9), RecordRead::Hit((class, title, is_uav)));
                assert_eq!(cell.read(8), RecordRead::Miss);
            }
        }
    }
    let texture = ViewFacts { texture: Some(None), ..buffer_facts(1, 1) };
    assert_eq!(compact(&texture), None);
    assert_eq!(expand(compact(&buffer_facts(1, 1)).unwrap()), buffer_facts(1, 1));
}

/// Version 0: never written. Odd versions model a retired (null) slot,
/// multiples of 3 a remap of the key alone. Every field is derived from the
/// version, so a cell mixing two writes is caught.
fn truth(slot: u32, version: u64) -> SlotFact {
    match version {
        0 => fact(0, 0, None),
        v if v % 2 == 1 => fact(0, 0, None),
        v => SlotFact {
            gpu_va: (v << 20) | u64::from(slot),
            metadata: v ^ 0x5a5a_0000_0000,
            key: Some([slot, (v % 3 == 0) as u32 + (v as u32)]),
            gpu_pool: v % 4 == 0,
            is_pool_key: v % 6 == 0,
            is_null_entry: false,
        },
    }
}

/// The version a hit was written from (`None`: a null slot), checking
/// every field against it: a torn cell panics.
fn version_of(slot: u32, got: SlotFact) -> Option<u64> {
    if got == fact(0, 0, None) {
        return None;
    }
    let v = got.gpu_va >> 20;
    assert_eq!(got, truth(slot, v), "torn cell at slot {slot}");
    Some(v)
}

/// Stops a stress test's threads when the main thread leaves its scope,
/// panicking included (a failed assertion fails the test, never hangs it).
struct Stop<'a>(&'a AtomicBool);

impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// A stress world: per slot the heap's version (under `heap`, the "heaps
/// lock"), the version a hold began writing (`started`, before its mark)
/// and the one it committed (`committed`, after its refill).
struct World {
    table: SlotFactsTable,
    heap: Mutex<Vec<u64>>,
    started: Vec<AtomicU64>,
    committed: Vec<AtomicU64>,
}

impl World {
    fn new(slots: u32) -> Self {
        Self {
            table: SlotFactsTable::new(1, 1, slots, slots, false),
            heap: Mutex::new(vec![0; slots as usize]),
            started: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            committed: (0..slots).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// One hold writing `slots` with `version`: started, marked, written,
    /// refilled, committed, as `HeapsGuard` and the mark sites run it.
    fn hold(&self, slots: impl Iterator<Item = u32> + Clone, version: u64) {
        let mut heap = self.heap.lock().unwrap();
        for slot in slots.clone() {
            self.started[slot as usize].store(version, Ordering::Release);
            self.table.mark(slot);
            heap[slot as usize] = version;
        }
        self.table.close(|slot| truth(slot, heap[slot as usize]));
        for slot in slots {
            self.committed[slot as usize].store(version, Ordering::Release);
        }
    }

    /// A probe's locked miss: the hold fills the cell from the heap.
    fn locked_fill(&self, slot: u32) -> SlotFact {
        let heap = self.heap.lock().unwrap();
        let fact = truth(slot, heap[slot as usize]);
        self.table.fill(slot, fact);
        self.table.close(|_| unreachable!("a probe hold marks nothing"));
        fact
    }

    /// A lock-free read of `slot` checked as linearizable: the version is
    /// one the slot held at some moment of the read (committed before it
    /// began at the earliest, begun before it ended at the latest).
    fn read_checked(&self, slot: u32) -> (CellRead, u32) {
        let lo = self.committed[slot as usize].load(Ordering::Acquire);
        let (read, spins) = self.table.read_counted(slot).unwrap();
        let hi = self.started[slot as usize].load(Ordering::Acquire);
        if let CellRead::Hit(got) = read {
            match version_of(slot, got) {
                Some(v) => assert!(lo <= v && v <= hi, "slot {slot}: version {v} outside the read's [{lo}, {hi}]"),
                // A null slot: version 0 or an odd one, at or after `lo`.
                None => assert!(lo == 0 || lo % 2 == 1 || hi > lo, "slot {slot}: a stale null in [{lo}, {hi}]"),
            }
        }
        (read, spins)
    }
}

#[test]
fn concurrent_writes_remaps_and_retires_never_tear_or_go_stale() {
    const SLOTS: u32 = (PAGE as u32) * 3;
    const GROUP: u32 = 8;
    let world = World::new(SLOTS);
    let done = AtomicBool::new(false);
    let (reads, hits) = (AtomicU64::new(0), AtomicU64::new(0));
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let mut rng = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
            let mut version = 2u64;
            while !done.load(Ordering::Relaxed) {
                version += 1;
                let base = (next() % u64::from(SLOTS / GROUP)) as u32 * GROUP;
                world.hold(base..base + GROUP, version);
                // A miss filled under the lock, as `collect_in` does (pages
                // grow under the readers).
                world.locked_fill((next() % u64::from(SLOTS)) as u32);
            }
        });
        let readers: Vec<_> = (0..3u32).map(|seed| {
            let (world, done, reads, hits) = (&world, &done, &reads, &hits);
            scope.spawn(move || {
                let mut at = seed * GROUP * 97;
                while !done.load(Ordering::Relaxed) {
                    at = (at + GROUP * 13 + 1) % SLOTS;
                    if let (CellRead::Hit(_), _) = world.read_checked(at) {
                        hits.fetch_add(1, Ordering::Relaxed);
                    }
                    reads.fetch_add(1, Ordering::Relaxed);
                }
            })
        }).collect();
        let _stop = Stop(&done);
        let target = if cfg!(debug_assertions) { 1_200_000 } else { 4_000_000 };
        while reads.load(Ordering::Relaxed) < target && !writer.is_finished() && !readers.iter().any(|r| r.is_finished()) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        done.store(true, Ordering::Relaxed);
    });
    assert!(reads.load(Ordering::Relaxed) >= 1_000_000);
    assert!(hits.load(Ordering::Relaxed) > 0);
    // Quiescent: every filled cell equals the heap; no hold left one listed.
    let heap = world.heap.lock().unwrap();
    assert!(!world.table.is_open());
    for slot in 0..SLOTS {
        if let Some(CellRead::Hit(got)) = world.table.read(slot) {
            assert_eq!(got, truth(slot, heap[slot as usize]));
        }
    }
}

/// W12-236c: the Wave 12.8 retry storm. A refresh-ahead helper writes
/// 10,000 slots no dispatch reads, hold after hold, while metal-submit runs
/// 100,000 dispatches of 60 slots each with no lock. With a table-wide
/// moment most dispatches overlapped a hold and read again or took the
/// lock (80.4% on the Mac); per cell, only the first read of each slot
/// misses (and a cell caught mid-write spins).
#[test]
fn unrelated_holds_send_no_dispatch_to_the_lock() {
    const AHEAD: u32 = 10_000;
    const READ: u32 = 4_096;
    const PER: usize = 60;
    const DISPATCHES: u64 = 100_000;
    let world = World::new(AHEAD + READ);
    let done = AtomicBool::new(false);
    let holds = AtomicU64::new(0);
    let (mut locked, mut spins, mut slots_read) = (0u64, 0u64, 0u64);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut version = 2u64;
            let mut at = 0u32;
            while !done.load(Ordering::Relaxed) {
                // The helper fills the cells it writes (a probe would).
                version += 2;
                world.hold(at..at + 64, version);
                at = (at + 64) % (AHEAD - 64);
                holds.fetch_add(1, Ordering::Relaxed);
            }
        });
        let _stop = Stop(&done);
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..DISPATCHES {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            let base = AHEAD + (rng % u64::from(READ - PER as u32)) as u32;
            // One dispatch: every slot from the table, the lock on a miss.
            let mut missed = None;
            for slot in base..base + PER as u32 {
                let (read, n) = world.read_checked(slot);
                spins += u64::from(n);
                slots_read += 1;
                if !matches!(read, CellRead::Hit(_)) {
                    missed = Some(slot);
                    break;
                }
            }
            if missed.is_some() {
                locked += 1;
                for slot in base..base + PER as u32 {
                    if !matches!(world.table.read(slot), Some(CellRead::Hit(_))) {
                        world.locked_fill(slot);
                    }
                }
            }
        }
        done.store(true, Ordering::Relaxed);
    });
    let holds = holds.load(Ordering::Relaxed);
    let pct = 100.0 * locked as f64 / DISPATCHES as f64;
    eprintln!("dispatches={DISPATCHES} slots_read={slots_read} holds={holds} locked={locked} ({pct:.3}%) spins={spins}");
    assert!(holds > 100, "the helper ran alongside: {holds} holds");
    assert!(pct < 1.0, "{locked} of {DISPATCHES} dispatches took the lock");
    assert_eq!(spins, 0, "no dispatch slot is ever written");
}

/// W12-236c with W12-238: `LOCKFREE_FACTS=1` beside `LOCKFREE_HEAP_WT=1`.
/// Two title threads carry keys with no heaps lock inside a write-through
/// gate (the facts cell emptied, then the key published, then the slot left
/// for the drain); holds close the gate, drain the carried keys into the
/// heap (a mark each), write other slots and refill; a reader probes the
/// facts with no lock and fills misses under a hold. A hit's key is never
/// older than the key published before the read began.
#[test]
fn title_carries_holds_and_lock_free_probes_agree() {
    const SLOTS: u32 = 256;
    let table = SlotFactsTable::new(1, 1, SLOTS, SLOTS, false);
    let gate = super::super::metal_lockfree_heap_wt::Gate::new();
    let heap = Mutex::new(vec![0u64; SLOTS as usize]);
    // The key a title published last (the stamp's record), and the carry
    // waiting for the drain (0: none).
    let logical: Vec<AtomicU64> = (0..SLOTS).map(|_| AtomicU64::new(0)).collect();
    let carried: Vec<AtomicU64> = (0..SLOTS).map(|_| AtomicU64::new(0)).collect();
    let key_fact = |slot: u32, key: u64| SlotFact {
        gpu_va: 0x1000 + u64::from(slot),
        metadata: 64,
        key: Some([slot, key as u32]),
        gpu_pool: false,
        is_pool_key: false,
        is_null_entry: false,
    };
    let next_key = AtomicU64::new(1);
    // One heaps hold: the gate closed (no title inside), the carried keys
    // drained, then its own write of `write` (the boundary resolving the
    // slot, under a key taken inside the hold) and a probe's fill of `fill`.
    let hold = |write: Option<u32>, fill: Option<u32>| {
        let mut heap = heap.lock().unwrap();
        gate.close();
        for slot in 0..SLOTS {
            let key = carried[slot as usize].swap(0, Ordering::Acquire);
            if key != 0 {
                table.mark(slot);
                heap[slot as usize] = key;
            }
        }
        if let Some(slot) = write {
            let key = next_key.fetch_add(1, Ordering::Relaxed) + 1;
            table.mark(slot);
            heap[slot as usize] = key;
            logical[slot as usize].store(key, Ordering::Release);
        }
        if let Some(slot) = fill {
            table.fill(slot, key_fact(slot, heap[slot as usize]));
        }
        table.close(|slot| key_fact(slot, heap[slot as usize]));
        gate.open();
    };
    let done = AtomicBool::new(false);
    let (hits, misses, carries) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    std::thread::scope(|scope| {
        for t in 0..2u32 {
            let (table, gate, logical, carried, next_key, done, carries) = (&table, &gate, &logical, &carried, &next_key, &done, &carries);
            scope.spawn(move || {
                let mut slot = t;
                while !done.load(Ordering::Relaxed) {
                    slot = (slot + 2 * 7) % SLOTS;
                    if !gate.enter() {
                        std::hint::spin_loop();
                        continue;
                    }
                    // carry: the facts cell a miss, then the stamp published.
                    let key = next_key.fetch_add(1, Ordering::Relaxed) + 1;
                    table.withdraw_unlocked(slot);
                    logical[slot as usize].store(key, Ordering::Release);
                    carried[slot as usize].store(key, Ordering::Release);
                    carries.fetch_add(1, Ordering::Relaxed);
                    gate.exit();
                }
            });
        }
        scope.spawn(|| {
            let mut n = 0u32;
            while !done.load(Ordering::Relaxed) {
                n = n.wrapping_add(1);
                hold(Some(n % SLOTS), None);
            }
        });
        let _stop = Stop(&done);
        let mut slot = 0u32;
        for _ in 0..400_000 {
            slot = (slot + 13) % SLOTS;
            let lo = logical[slot as usize].load(Ordering::Acquire);
            match table.read(slot) {
                Some(CellRead::Hit(got)) => {
                    let key = u64::from(got.key.unwrap()[1]);
                    assert!(key >= lo, "slot {slot}: the facts kept key {key} after {lo} was published");
                    hits.fetch_add(1, Ordering::Relaxed);
                }
                _ => {
                    misses.fetch_add(1, Ordering::Relaxed);
                    hold(None, Some(slot));
                }
            }
        }
        done.store(true, Ordering::Relaxed);
    });
    // Quiet: one more hold drains every carry; every filled cell is the
    // heap, and the heap holds each slot's last published key.
    hold(None, None);
    let heap = heap.lock().unwrap();
    for slot in 0..SLOTS {
        assert_eq!(heap[slot as usize], logical[slot as usize].load(Ordering::Relaxed), "slot {slot}");
        if let Some(CellRead::Hit(got)) = table.read(slot) {
            assert_eq!(got, key_fact(slot, heap[slot as usize]));
        }
    }
    eprintln!("hits={} misses={} carries={}", hits.load(Ordering::Relaxed), misses.load(Ordering::Relaxed),
        carries.load(Ordering::Relaxed));
    assert!(hits.load(Ordering::Relaxed) > 0 && carries.load(Ordering::Relaxed) > 0);
}

#[test]
fn concurrent_record_fills_never_tear() {
    let cache = Arc::new(RecordFacts::new());
    let done = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicU64::new(0));
    let facts_of = |generation: u32| (ViewClass::Buffer, TitleRange::Range(u64::from(generation) << 12, u64::from(generation)), generation & 1 != 0);
    let fillers: Vec<_> = (0..2).map(|_| {
        let (cache, done) = (cache.clone(), done.clone());
        std::thread::spawn(move || {
            let mut generation = 1u32;
            while !done.load(Ordering::Relaxed) {
                generation = generation % 1000 + 1;
                cache.fill([3, generation], Some(facts_of(generation)));
            }
        })
    }).collect();
    let mut generation = 1u32;
    while reads.fetch_add(1, Ordering::Relaxed) < 1_000_000 {
        generation = generation % 1000 + 1;
        match cache.read([3, generation]) {
            RecordRead::Hit(got) => assert_eq!(got, facts_of(generation)),
            RecordRead::Miss => {}
            RecordRead::Slow => panic!("never slow"),
        }
    }
    done.store(true, Ordering::Relaxed);
    for filler in fillers {
        filler.join().unwrap();
    }
}

#[test]
fn slow_pages_lazy_when_off_and_shadow_verifies_against_locked() {
    use super::super::metal_ccs_hazards::TextureExtent;
    use super::super::metal_e5_parallel_compute::{Mode as E5Mode, THREAD_MISMATCHES};

    let tex_facts = ViewFacts {
        class: ViewClass::Texture,
        title: TitleRange::Null,
        counter: None,
        texture: Some(Some(TextureExtent {
            backing: 0x1000,
            resource: 0x2000,
            mips: (1, 4),
            slices: (0, 2),
        })),
        is_uav: true,
    };
    let differing_facts = ViewFacts {
        texture: Some(Some(TextureExtent {
            backing: 0x1000,
            resource: 0x2000,
            mips: (2, 5),
            slices: (0, 2),
        })),
        ..tex_facts
    };

    // 1. E5_COMPUTE_V2=Off: RecordFacts::new() and slow record misses allocate 0 slow_pages.
    let off_cache = RecordFacts::new();
    assert!(off_cache.slow_pages.get().is_none(), "slow_pages must stay unallocated on new()");
    let (got, was_locked) = record_facts_in(&off_cache, [7, 1], true, E5Mode::Off, || true, || Some(tex_facts));
    assert_eq!(got, Some(tex_facts));
    assert!(was_locked);
    assert!(off_cache.slow_pages.get().is_none(), "slow_pages must stay unallocated when V2=Off");

    // 2. E5_COMPUTE_V2=Shadow: populates slow_pages lazily, ALWAYS calls `locked()`,
    //    returns `locked()`, and flags a mismatch if `read_slow` differs from `locked()`.
    let shadow_cache = RecordFacts::new();
    THREAD_MISMATCHES.with(|c| c.set(0));
    let (got1, locked1) = record_facts_in(&shadow_cache, [7, 1], true, E5Mode::Shadow, || true, || Some(tex_facts));
    assert_eq!(got1, Some(tex_facts));
    assert!(locked1);
    assert!(shadow_cache.slow_pages.get().is_some());

    // Matching slow read vs locked: returns locked, locked=true, 0 mismatches.
    let mut locked_called = false;
    let (got2, locked2) = record_facts_in(&shadow_cache, [7, 1], true, E5Mode::Shadow, || true, || {
        locked_called = true;
        Some(tex_facts)
    });
    assert!(locked_called, "Shadow mode must call locked() for ground truth");
    assert_eq!(got2, Some(tex_facts));
    assert!(locked2);
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 0);

    // Divergent locked answer vs cached SlowRecordCell: must return locked() AND record a mismatch.
    let (got3, locked3) = record_facts_in(&shadow_cache, [7, 1], true, E5Mode::Shadow, || true, || Some(differing_facts));
    assert_eq!(got3, Some(differing_facts), "Shadow mode must return locked() reference");
    assert!(locked3);
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 1, "Shadow mode must detect SlowRecordCell divergence");

    // 3. E5_COMPUTE_V2=On: hits SlowRecordCell without calling locked().
    let (got4, locked4) = record_facts_in(&shadow_cache, [7, 1], true, E5Mode::On(4), || true, || {
        panic!("On mode must hit warm SlowRecordCell without calling locked()");
    });
    assert_eq!(got4, Some(tex_facts));
    assert!(!locked4);
}
