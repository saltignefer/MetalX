use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex};

use super::*;

fn held(entry: u64, range: (u64, u64), key: [u32; 2]) -> Held {
    Held { entry: [entry, 0, 7], range: Some(range), key: Some(key), pool_marked: true, table: Some((0x9000, 16)) }
}

fn answer_for(held: &Held, key: [u32; 2]) -> Answer {
    let (va, end) = held.range.unwrap();
    Answer { key, entry: held.entry, va, bytes: end - va, table: held.table.unwrap(), sampled: false }
}

#[test]
fn parse_reads_the_three_modes() {
    assert_eq!(parse(None), Mode::Off);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some(" shadow ")), Mode::Shadow);
    assert_eq!(parse(Some("1")), Mode::On);
    assert_eq!(parse(Some("on")), Mode::On);
    assert_eq!(parse(Some("yes")), Mode::Off);
}

#[test]
fn a_cell_is_one_line_and_round_trips() {
    assert_eq!(std::mem::size_of::<WtCell>(), 64);
    assert_eq!(std::mem::align_of::<WtCell>(), 64);
    let table = WtTable::new(5000);
    assert!(table.read(4097).is_none(), "no page yet");
    table.mark(4097);
    assert!(table.read(4097).is_none(), "marked: no answer");
    let want = held(0x1_0000, (0x2000, 0x2100), [3, 9]);
    assert_eq!(table.close(|_| want), 1);
    assert_eq!(table.read(4097), Some(want));
    assert_eq!(table.close(|_| unreachable!()), 0, "nothing marked since");
    // A bulk change: every cell filled before is no answer.
    table.new_era();
    assert_eq!(table.read(4097), None);
    table.mark(4097);
    table.close(|_| want);
    assert_eq!(table.read(4097), Some(want));
    // Past the cells: nothing kept.
    table.mark(5000);
    assert!(!table.is_open());
}

#[test]
fn a_range_past_4_gib_is_not_kept() {
    let table = WtTable::new(8);
    let big = held(1, (0x1000, 0x1000 + (1 << 33)), [1, 1]);
    table.mark(2);
    table.close(|_| big);
    let read = table.read(2).unwrap();
    assert_eq!(read.range, None);
    assert_eq!(read, kept(big));
    assert_eq!(verdict(&read, &answer_for(&big, [1, 2])), Verdict::NotPool);
}

#[test]
fn the_verdict_is_the_locked_carrys_on_structure() {
    use super::super::metal_cbv_wt as cbv_wt;
    use super::super::metal_record_prep2::Prepared;
    use crate::descriptor::SlotMemory;
    let base = held(0x4_0000, (0x8000, 0x8100), [5, 1]);
    let variants: Vec<Held> = vec![
        base,
        Held { entry: [0x4_0001, 0, 7], ..base },
        Held { range: Some((0x8000, 0x8200)), ..base },
        Held { range: None, ..base },
        Held { pool_marked: false, ..base },
        Held { table: None, ..base },
        Held { table: Some((0x9000, 32)), ..base },
    ];
    let memory = SlotMemory { title: 1, wrappers: 2 };
    for (bytes, sampled) in [(0x100, false), (0, false), (0x100, true)] {
        let answer = Answer { bytes, sampled, ..answer_for(&base, [6, 1]) };
        let prepared = Prepared {
            key: answer.key, entry: answer.entry, va: answer.va, bytes: answer.bytes, pool_memory: memory, retires: 4,
            table: answer.table, sampled: sampled.then_some(0x55),
        };
        for held in &variants {
            let locked = cbv_wt::carry(&prepared, cbv_wt::Held {
                entry: held.entry, pool_range: held.range, pool_marked: held.pool_marked, table: held.table,
            }, 4, |_, _| memory);
            let lock_free = verdict(held, &answer);
            assert_eq!(locked == cbv_wt::Carry::Carried, lock_free == Verdict::Carried, "{held:?} {answer:?}");
            assert_eq!(locked == cbv_wt::Carry::NotPool, lock_free == Verdict::NotPool, "{held:?} {answer:?}");
        }
    }
}

#[test]
fn the_gate_shuts_windows_out_and_waits_for_the_ones_inside() {
    let gate = Gate::new();
    assert!(gate.enter());
    assert_eq!(gate.inside(), 1);
    std::thread::scope(|scope| {
        let closer = scope.spawn(|| {
            gate.close();
            assert_eq!(gate.inside(), 0, "closed only once the window left");
        });
        while !gate.closing() { std::hint::spin_loop(); }
        assert!(!gate.enter(), "no window enters a closing gate");
        gate.exit();
        closer.join().unwrap();
    });
    assert!(!gate.enter());
    gate.open();
    assert!(gate.enter());
    gate.exit();
    assert_eq!(gate.inside(), 0);
}

#[test]
fn a_carry_takes_its_cell_and_leaves_a_bit_the_drain_finds() {
    let table = WtTable::new(300);
    let old = held(0x7000, (0x100, 0x180), [1, 1]);
    for slot in [5, 200] {
        table.mark(slot);
    }
    table.close(|_| old);
    // Busy: another title thread holds the cell.
    let cell = table.cell(5).unwrap();
    let seq = cell.take().unwrap();
    assert_eq!(carry(&table, 5, &answer_for(&old, [2, 1]), || true, || panic!(), || panic!()), Verdict::Busy);
    cell.give(seq, false);
    // Differs and Moved publish nothing.
    let wrong = Answer { entry: [1, 2, 3], ..answer_for(&old, [2, 1]) };
    assert_eq!(carry(&table, 5, &wrong, || true, || panic!(), || panic!()), Verdict::Differs);
    assert_eq!(carry(&table, 5, &answer_for(&old, [2, 1]), || false, || panic!(), || panic!()), Verdict::Moved);
    assert_eq!(carry(&table, 6, &answer_for(&old, [2, 1]), || true, || panic!(), || panic!()), Verdict::NoCell);
    let published = AtomicU64::new(0);
    for (slot, key) in [(5, [2, 1]), (200, [3, 1]), (5, [4, 1])] {
        let verdict = carry(&table, slot, &answer_for(&old, key), || true,
            || { published.fetch_add(1, Ordering::Relaxed); }, || {});
        assert_eq!(verdict, Verdict::Carried);
    }
    assert_eq!(published.load(Ordering::Relaxed), 3);
    assert!(take_any_dirty());
    let mut drained = Vec::new();
    assert_eq!(table.drain(|slot, cell| drained.push((slot, cell.key))), 2);
    assert_eq!(drained, [(5, Some([4, 1])), (200, Some([3, 1]))], "each slot once, its last carry's key");
    assert_eq!(table.drain(|_, _| panic!()), 0);
}

#[test]
fn bits_are_taken_in_order_across_summary_words() {
    let bits = DirtyBits::new(1 << 20);
    let slots = [0u32, 63, 64, 4095, 4096, 70_000, (1 << 20) - 1];
    for &slot in slots.iter().rev() {
        bits.set(slot);
    }
    bits.set(64);
    let mut taken = Vec::new();
    assert_eq!(bits.take(|slot| taken.push(slot)), slots.len() as u64);
    assert_eq!(taken, slots);
    assert_eq!(bits.take(|_| panic!()), 0);
    assert_eq!(bits.word_bytes(), 128 * 1024);
}

#[test]
fn the_line_names_every_count() {
    let mut c = [0u64; STATS];
    c[Stat::Writes as usize] = 200;
    c[Stat::Bypassed as usize] = 50;
    let line = line(Mode::On, c);
    for name in ["mode=1", "writes=200", "bypassed=50", "fallbacks=0", "checked=0", "mismatches=0", "drained=0", "bypass_of_writes=25.00%"] {
        assert!(line.contains(name), "{line}");
    }
}

/// A stamp as `descriptor::SlotStamp` publishes one: withdrawn (epoch 0,
/// revision moved), the words, then the epoch and the revision.
#[derive(Default)]
struct Stamp {
    epoch: AtomicU64,
    key: AtomicU64,
    entry: AtomicU64,
    revision: AtomicU64,
}

impl Stamp {
    fn invalidate(&self) {
        self.epoch.store(0, Ordering::Release);
        self.revision.fetch_add(1, Ordering::Release);
    }

    fn publish(&self, key: [u32; 2], entry: u64) {
        self.key.store(pack_key(key), Ordering::Relaxed);
        self.entry.store(entry, Ordering::Relaxed);
        self.epoch.store(1, Ordering::Release);
        self.revision.fetch_add(1, Ordering::Release);
    }

    /// `(revision, key, entry)` if published.
    fn read(&self) -> Option<(u64, [u32; 2], u64)> {
        let revision = self.revision.load(Ordering::Acquire);
        if self.epoch.load(Ordering::Acquire) == 0 { return None; }
        let key = unpack_key(self.key.load(Ordering::Relaxed));
        let entry = self.entry.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        (self.revision.load(Ordering::Relaxed) == revision && self.epoch.load(Ordering::Relaxed) == 1)
            .then_some((revision, key, entry))
    }

    fn still(&self, revision: u64) -> bool {
        fence(Ordering::Acquire);
        self.revision.load(Ordering::Relaxed) == revision
    }
}

/// The heap under its lock: per slot the entry version, the pool key, and
/// the view table words' version (one per heap, the bulk change).
struct Heap {
    entries: Vec<u64>,
    keys: Vec<Option<[u32; 2]>>,
    pooled: Vec<bool>,
    table: u32,
    next: u64,
}

const SLOTS: u32 = 256;

fn range_of(slot: u32) -> (u64, u64) {
    let va = 0x10_0000 + u64::from(slot) * 0x1000;
    (va, va + 0x100)
}

fn heap_held(heap: &Heap, slot: u32) -> Held {
    let s = slot as usize;
    Held {
        entry: [heap.entries[s], 0, 0],
        range: heap.pooled[s].then(|| range_of(slot)),
        key: heap.keys[s],
        pool_marked: heap.pooled[s],
        table: Some((u64::from(heap.table), 16)),
    }
}

struct World {
    heap: Mutex<Heap>,
    gate: Gate,
    table: WtTable,
    stamps: Vec<Stamp>,
    /// What the GPU reads: the entry version, stored after its stamp went.
    gpu: Vec<AtomicU64>,
    /// The record each slot's descriptor names now.
    records: Vec<AtomicU64>,
    /// The table words' version, as the title resolves views.
    table_now: AtomicU64,
}

#[derive(Default)]
struct Tally {
    attempts: AtomicU64,
    carried: AtomicU64,
    holds: AtomicU64,
    drained: AtomicU64,
    mismatches: AtomicU64,
    lost: AtomicU64,
    reads: AtomicU64,
    torn: AtomicU64,
    closed: AtomicU64,
    differs: AtomicU64,
    nocell: AtomicU64,
    other: AtomicU64,
}

fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

impl World {
    fn new() -> Self {
        let mut heap = Heap { entries: vec![0; SLOTS as usize], keys: vec![None; SLOTS as usize], pooled: vec![false; SLOTS as usize], table: 1, next: 1 };
        let table = WtTable::new(SLOTS);
        let stamps: Vec<Stamp> = (0..SLOTS).map(|_| Stamp::default()).collect();
        let gpu: Vec<AtomicU64> = (0..SLOTS).map(|_| AtomicU64::new(0)).collect();
        for slot in 0..SLOTS {
            heap.entries[slot as usize] = heap.next;
            gpu[slot as usize].store(heap.next, Ordering::Release);
            heap.next += 1;
            heap.pooled[slot as usize] = true;
            heap.keys[slot as usize] = Some([slot, 1]);
            stamps[slot as usize].publish([slot, 1], heap.entries[slot as usize]);
            table.mark(slot);
        }
        table.close(|slot| heap_held(&heap, slot));
        Self {
            heap: Mutex::new(heap), gate: Gate::new(), table, stamps, gpu,
            records: (0..SLOTS).map(|slot| AtomicU64::new(pack_key([slot, 1]))).collect(),
            table_now: AtomicU64::new(1),
        }
    }

    /// One heaps hold: the gate closed, the drain, the no-lost-write check,
    /// one change of the heap, the refill, the gate opened.
    fn hold(&self, seed: &mut u64, tally: &Tally) {
        let mut heap = self.heap.lock().unwrap();
        self.gate.close();
        let drained = self.table.drain(|slot, cell| {
            let real = heap_held(&heap, slot);
            if (Held { key: real.key, ..cell }) != real {
                tally.mismatches.fetch_add(1, Ordering::Relaxed);
                self.stamps[slot as usize].invalidate();
                self.table.mark(slot);
                return;
            }
            heap.keys[slot as usize] = cell.key;
            self.table.mark(slot);
        });
        tally.drained.fetch_add(drained, Ordering::Relaxed);
        // NoLostWrite: a published stamp's record is the heap's pool key.
        for slot in 0..SLOTS {
            let stood = self.stamps[slot as usize].read();
            if stood.is_some_and(|(_, key, _)| heap.keys[slot as usize] != Some(key)) {
                tally.lost.fetch_add(1, Ordering::Relaxed);
            }
        }
        let slot = (rng(seed) % u64::from(SLOTS)) as u32;
        let s = slot as usize;
        let entry = heap.next;
        heap.next += 1;
        match rng(seed) % 128 {
            // Remap: the entry moves, the key stays.
            0..=47 => {
                self.stamps[s].invalidate();
                self.table.mark(slot);
                heap.entries[s] = entry;
                self.gpu[s].store(entry, Ordering::Release);
            }
            // Retire: nulled, the pool bit and range gone.
            48..=63 => {
                self.stamps[s].invalidate();
                self.table.mark(slot);
                heap.entries[s] = 0;
                heap.pooled[s] = false;
                heap.keys[s] = None;
                self.gpu[s].store(0, Ordering::Release);
            }
            // The boundary writes the slot for the record it names.
            64..=126 => {
                let key = unpack_key(self.records[s].load(Ordering::Acquire));
                self.stamps[s].invalidate();
                self.table.mark(slot);
                heap.entries[s] = entry;
                heap.pooled[s] = true;
                heap.keys[s] = Some(key);
                self.gpu[s].store(entry, Ordering::Release);
                self.stamps[s].publish(key, entry);
            }
            // A bulk change no mark covers (view tables made): every stamp
            // withdrawn, every cell of another era.
            _ => {
                for stamp in &self.stamps { stamp.invalidate(); }
                heap.table += 1;
                self.table_now.store(u64::from(heap.table), Ordering::Release);
                self.table.new_era();
            }
        }
        self.table.close(|slot| heap_held(&heap, slot));
        tally.holds.fetch_add(1, Ordering::Relaxed);
        self.gate.open();
    }

    /// One title write of slot `slot` with a new record, its answer the
    /// entry the GPU reads now (or, one time in eight, another).
    fn write(&self, id: u32, n: u32, seed: &mut u64, tally: &Tally) {
        let slot = (rng(seed) % u64::from(SLOTS)) as u32;
        let s = slot as usize;
        let key = [id << 24 | (n & 0xff_ffff), 1 + (n >> 24)];
        // The title's write and `note_title_write` (no lock, no gate).
        self.records[s].store(pack_key(key), Ordering::Release);
        if self.stamps[s].read().is_none_or(|(_, held, _)| held != key) {
            self.stamps[s].invalidate();
        }
        let entry = if rng(seed) % 8 == 0 { u64::MAX } else { self.gpu[s].load(Ordering::Acquire) };
        let (va, end) = range_of(slot);
        let table = self.table_now.load(Ordering::Acquire);
        let answer = Answer { key, entry: [entry, 0, 0], va, bytes: end - va, table: (table, 16), sampled: false };
        tally.attempts.fetch_add(1, Ordering::Relaxed);
        if !self.gate.enter() {
            tally.closed.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let verdict = carry(&self.table, slot, &answer, || self.records[s].load(Ordering::Acquire) == pack_key(key),
            || {
                self.stamps[s].invalidate();
                self.stamps[s].publish(key, entry);
            }, || {});
        self.gate.exit();
        match verdict {
            Verdict::Carried => tally.carried.fetch_add(1, Ordering::Relaxed),
            Verdict::Differs | Verdict::NotPool => tally.differs.fetch_add(1, Ordering::Relaxed),
            Verdict::NoCell => tally.nocell.fetch_add(1, Ordering::Relaxed),
            _ => tally.other.fetch_add(1, Ordering::Relaxed),
        };
    }

    /// A lock-free reader of a published stamp and the entry the GPU reads.
    fn read(&self, seed: &mut u64, tally: &Tally) {
        let s = (rng(seed) % u64::from(SLOTS)) as usize;
        let Some((revision, _, entry)) = self.stamps[s].read() else { return };
        let now = self.gpu[s].load(Ordering::Acquire);
        if !self.stamps[s].still(revision) { return; }
        tally.reads.fetch_add(1, Ordering::Relaxed);
        if now != entry {
            tally.torn.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// 6 title writers, a holder (drain, remap, retire, boundary writes, bulk
/// changes) and 2 lock-free readers, over 2.1M writes: no stamp ever
/// stands for an entry the GPU does not read, and no carried record key is
/// lost to a hold.
#[test]
fn stress_writers_holder_and_readers_lose_nothing_and_tear_nothing() {
    const WRITES: u64 = 2_100_000;
    let world = Arc::new(World::new());
    let tally = Arc::new(Tally::default());
    let done = Arc::new(AtomicBool::new(false));
    std::thread::scope(|scope| {
        let writers: Vec<_> = (0..6u32).map(|id| {
            let (world, tally) = (&world, &tally);
            scope.spawn(move || {
                let mut seed = 0x9E37_79B9_7F4A_7C15 ^ u64::from(id + 1) * 0x1000_0001;
                for n in 0..(WRITES / 6) as u32 {
                    world.write(id + 1, n, &mut seed, tally);
                }
            })
        }).collect();
        let holder = {
            let (world, tally, done) = (&world, &tally, &done);
            scope.spawn(move || {
                let mut seed = 0xD1B5_4A32_D192_ED03u64;
                while !done.load(Ordering::Acquire) {
                    world.hold(&mut seed, tally);
                    // Holds come and go: the title's windows run in between.
                    for _ in 0..2_000 { std::hint::spin_loop(); }
                }
                world.hold(&mut seed, tally);
            })
        };
        let readers: Vec<_> = (0..2u64).map(|id| {
            let (world, tally, done) = (&world, &tally, &done);
            scope.spawn(move || {
                let mut seed = 0xA076_1D64_78BD_642F ^ (id + 1);
                while !done.load(Ordering::Acquire) {
                    world.read(&mut seed, tally);
                }
            })
        }).collect();
        for writer in writers { writer.join().unwrap(); }
        done.store(true, Ordering::Release);
        holder.join().unwrap();
        for reader in readers { reader.join().unwrap(); }
    });
    let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let (attempts, carried, holds, drained) = (get(&tally.attempts), get(&tally.carried), get(&tally.holds), get(&tally.drained));
    eprintln!("attempts={attempts} carried={carried} closed={} differs={} nocell={} other={} holds={holds} drained={drained} reads={} torn={} lost={} mismatches={}",
        get(&tally.closed), get(&tally.differs), get(&tally.nocell), get(&tally.other),
        get(&tally.reads), get(&tally.torn), get(&tally.lost), get(&tally.mismatches));
    assert_eq!(attempts, WRITES);
    // Under a loaded test run the holder takes more of the time: still thousands.
    assert!(carried > 10_000, "{carried}");
    assert!(holds > 10 && drained > 0, "{holds} {drained}");
    assert!(get(&tally.reads) > 1000);
    assert_eq!(get(&tally.torn), 0, "a stamp stood for an entry the GPU did not read");
    assert_eq!(get(&tally.lost), 0, "a carried record key was lost");
    assert_eq!(get(&tally.mismatches), 0, "a drained cell no longer matched its heap");
    // Quiet: one more hold drains everything; every published stamp is its
    // slot's pool key and entry.
    let heap = world.heap.lock().unwrap();
    for slot in 0..SLOTS as usize {
        if let Some((_, key, entry)) = world.stamps[slot].read() {
            assert_eq!(heap.keys[slot], Some(key), "slot {slot}");
            assert_eq!(heap.entries[slot], entry, "slot {slot}");
        }
    }
}

/// Without the gate (a hold that does not shut the windows out), a carry
/// that read its cell before a remap publishes a stamp for the old entry:
/// what the gate is for, shown on one interleaving.
#[test]
fn without_the_gate_a_carry_publishes_a_stale_stamp() {
    let world = World::new();
    let slot = 7u32;
    let s = slot as usize;
    let entry = world.gpu[s].load(Ordering::Acquire);
    let (va, end) = range_of(slot);
    let answer = Answer { key: [99, 1], entry: [entry, 0, 0], va, bytes: end - va, table: (1, 16), sampled: false };
    world.records[s].store(pack_key([99, 1]), Ordering::Release);
    let verdict = carry(&world.table, slot, &answer, || {
        // A hold's remap between the cell's read and the publication.
        let mut heap = world.heap.lock().unwrap();
        world.stamps[s].invalidate();
        heap.entries[s] = 12345;
        world.gpu[s].store(12345, Ordering::Release);
        true
    }, || world.stamps[s].publish([99, 1], entry), || {});
    assert_eq!(verdict, Verdict::Carried);
    let (_, _, published) = world.stamps[s].read().unwrap();
    assert_ne!(published, world.gpu[s].load(Ordering::Acquire), "stale: the gate keeps this hold out");
}
