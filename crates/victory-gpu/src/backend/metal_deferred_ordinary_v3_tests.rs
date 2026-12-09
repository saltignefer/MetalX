use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

use super::*;
use crate::backend::metal_refresh_ahead::DemandCut;
use crate::descriptor::{SlotMemory, SlotScope};

#[test]
fn the_switch_reads_one_on_and_shadow() {
    for on in ["1", "on", "TRUE", " true "] {
        assert_eq!(mode_for(Some(on)), Mode::On, "{on}");
    }
    assert_eq!(mode_for(Some("shadow")), Mode::Shadow);
    for off in [None, Some(""), Some("0"), Some("off"), Some("2")] {
        assert_eq!(mode_for(off), Mode::Off, "{off:?}");
    }
}

#[test]
fn lined_stamps_each_start_a_line() {
    let page = StampPage::new(64, true);
    let StampPage::Lined(lined) = &page else { panic!("lined") };
    assert_eq!(size_of::<LinedStamp>(), 128);
    for i in 0..64 {
        let at = std::ptr::from_ref(page.get(i).unwrap()) as usize;
        assert_eq!(at % 128, 0, "stamp {i}");
        assert_eq!(at, std::ptr::from_ref(&lined[i]) as usize);
    }
    assert!(page.get(64).is_none());
    assert!(StampPage::new(4, false).get(4).is_none());
}

/// A record key the descriptor tables count live without a table entry
/// (a kind in the generation's top bits, as typed handles have).
fn live_key(i: u32) -> [u32; 2] {
    [i, (1 << 30) | (i & 0xff) | 1]
}

/// Process-wide generations that `SlotStamp` publications and checks read.
#[derive(Clone, Copy, PartialEq, Eq)]
struct GenerationSnapshot {
    memory: SlotMemory,
    pool: SlotMemory,
    range: SlotMemory,
    texture: u64,
}

impl GenerationSnapshot {
    fn now() -> Self {
        Self {
            memory: SlotMemory::now(),
            pool: SlotMemory::for_pool_range(0x1000, 0x100),
            range: SlotMemory::for_range(0x2000, 0x40),
            texture: crate::backend::metal_retire::texture_epoch(3),
        }
    }
}

/// Every non-destructive answer a stamp gives, read in the order a boundary
/// reads them (`take_ahead` mutates the stamp and is checked separately).
fn observe(stamp: &crate::descriptor::SlotStamp, key: [u32; 2], other: [u32; 2], pool: SlotMemory) -> [u64; 8] {
    let epoch = || 7;
    [
        u64::from(stamp.is_published()),
        u64::from(stamp.holds_scoped_with(key, epoch, false)),
        u64::from(stamp.holds_scoped_with(key, epoch, true)),
        u64::from(stamp.holds_scoped_with(other, epoch, true)),
        stamp.miss_class(key) as u64,
        stamp.scope_kind() as u64,
        u64::from(stamp.is_pool()),
        u64::from(stamp.is_pool_publication(key, 0x1000, 0x100, pool)),
    ]
}

/// The lined page gives every answer the packed page gives, step by step,
/// over a seeded run of publications of every scope, invalidations, title
/// writes and marks.
#[test]
fn lined_and_packed_pages_answer_alike() {
    const SLOTS: usize = 32;
    let packed = StampPage::new(SLOTS, false);
    let lined = StampPage::new(SLOTS, true);
    let mut seed = 0x2431_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for step in 0..20_000 {
        let i = (next() % SLOTS as u64) as usize;
        let key = live_key((next() % 4) as u32);
        let other = live_key(9);
        let op = next() % 9;
        let snap = GenerationSnapshot::now();
        for page in [&packed, &lined] {
            let stamp = page.get(i).unwrap();
            match op {
                0 => stamp.publish(key, 7, Some(snap.memory)),
                1 => stamp.publish_scoped(key, 7, None, SlotScope::Static),
                2 => stamp.publish_scoped(key, 1, Some(snap.memory), SlotScope::Pool(0x1000, 0x100, snap.pool)),
                3 => stamp.publish_scoped(key, 1, Some(snap.memory), SlotScope::Range(0x2000, 0x40, snap.range)),
                4 => stamp.publish_scoped(key, 1, None, SlotScope::Texture(3, snap.texture)),
                5 => stamp.invalidate(),
                6 => stamp.note_title_write(Some(key)),
                7 => stamp.mark_ahead(),
                _ => {}
            }
        }
        for at in 0..SLOTS {
            let (a, b) = (packed.get(at).unwrap(), lined.get(at).unwrap());
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                let before = GenerationSnapshot::now();
                let (qa, qb) = (observe(a, key, other, before.pool), observe(b, key, other, before.pool));
                if qa == qb {
                    break;
                }
                let shifted = GenerationSnapshot::now() != before;
                if (!shifted && !cfg!(windows)) || Instant::now() >= deadline {
                    assert_eq!(qa, qb, "step {step} op {op} slot {at}");
                }
                if !shifted {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            assert_eq!(a.take_ahead(), b.take_ahead(), "step {step} op {op} slot {at} take_ahead");
        }
    }
}

#[test]
fn a_hold_cut_before_its_first_slot_serves_none() {
    let slots = [1u32, 2, 3, 4];
    let served = Cell::new(0);
    // As at c25d2d1a: the first slot is always served.
    let got: Vec<u32> = DemandCut::with_first(&slots, &served, true, false, || true).collect();
    assert_eq!((got, served.get()), (vec![1], 1));
    // V3: asked before the first slot too.
    let got: Vec<u32> = DemandCut::with_first(&slots, &served, true, true, || true).collect();
    assert_eq!((got, served.get()), (vec![], 0));
    // Nobody waits: every slot, either way.
    let got: Vec<u32> = DemandCut::with_first(&slots, &served, true, true, || false).collect();
    assert_eq!((got, served.get()), (slots.to_vec(), 4));
    // Off: never cut.
    let got: Vec<u32> = DemandCut::with_first(&slots, &served, false, true, || true).collect();
    assert_eq!(got, slots.to_vec());
}

fn try_mutex<T>(mutex: &Mutex<T>) -> Option<std::sync::MutexGuard<'_, T>> {
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

#[test]
fn the_spin_takes_a_lock_let_go_within_its_budget_and_gives_up_after() {
    let mutex = Mutex::new(0u32);
    assert!(spin_with(|| try_mutex(&mutex), Duration::from_micros(50)).is_some(), "free: taken at once");
    {
        let _held = mutex.lock().unwrap();
        let started = Instant::now();
        assert!(spin_with(|| try_mutex(&mutex), Duration::from_micros(200)).is_none(), "held throughout");
        assert!(started.elapsed() >= Duration::from_micros(200));
    }
    let locked = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let _held = mutex.lock().unwrap();
            locked.wait();
            std::thread::sleep(Duration::from_millis(2));
        });
        locked.wait();
        let mut guard = spin_with(|| try_mutex(&mutex), Duration::from_secs(5)).expect("let go within the budget");
        *guard += 1;
    });
    assert_eq!(*mutex.lock().unwrap(), 1);
}

/// Busy work of about `units` small steps, not optimised away.
fn work(units: u32) -> u64 {
    let mut acc = 0u64;
    for i in 0..units * 64 {
        acc = std::hint::black_box(acc.wrapping_mul(6364136223846793005).wrapping_add(u64::from(i)));
    }
    acc
}

/// A seeded sweep of `hits` slots of a 1,048,576-slot heap whose stamps are
/// pool publications, with a 64 MiB scrub between frames (each frame
/// starts cold, as a boundary after a frame's other work does). The
/// median ns per held check, packed or lined.
fn stamp_sweep(lined: bool, hits: usize, frames: usize) -> (f64, u64) {
    const PAGE: usize = 1024;
    let pages: Vec<StampPage> = (0..1024).map(|_| StampPage::new(PAGE, lined)).collect();
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut slots: Vec<usize> = (0..hits).map(|_| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % (pages.len() * PAGE) as u64) as usize
    }).collect();
    slots.sort_unstable();
    slots.dedup();
    let memory = SlotMemory::for_pool_range(0x1000, 0x100);
    for &slot in &slots {
        let stamp = pages[slot / PAGE].get(slot % PAGE).unwrap();
        stamp.publish_scoped(live_key(slot as u32), 1, None, SlotScope::Pool(0x1000, 0x100, memory));
        // The first full check keeps the token.
        assert!(stamp.holds_scoped_with(live_key(slot as u32), || 1, true));
    }
    let mut scrub = vec![0u8; 64 << 20];
    let mut times = Vec::with_capacity(frames);
    let mut held = 0u64;
    for frame in 0..frames {
        for line in scrub.chunks_mut(64) { line[0] = line[0].wrapping_add(frame as u8); }
        let started = Instant::now();
        for &slot in &slots {
            let stamp = pages[slot / PAGE].get(slot % PAGE).unwrap();
            held += u64::from(stamp.holds_scoped_with(live_key(slot as u32), || 1, true));
            held += u64::from(stamp.take_ahead());
        }
        times.push(started.elapsed().as_nanos() as f64 / slots.len() as f64);
    }
    std::hint::black_box(&scrub);
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], held)
}

/// `cargo test -p victory-gpu --lib deferred_ordinary_v3 -- --ignored --nocapture`
/// (best under `bench-run`): 19,000 held checks a frame, packed and lined
/// pages interleaved A B A B; the same answers either way.
#[test]
#[ignore = "microbench"]
fn bench_stamp_sweep_packed_vs_lined() {
    let mut packed = Vec::new();
    let mut lined = Vec::new();
    for _ in 0..4 {
        let (p, held_p) = stamp_sweep(false, 19_000, 15);
        let (l, held_l) = stamp_sweep(true, 19_000, 15);
        assert_eq!(held_p, held_l, "lined pages hold exactly the stamps packed ones do");
        packed.push(p);
        lined.push(l);
    }
    packed.sort_by(f64::total_cmp);
    lined.sort_by(f64::total_cmp);
    let (p, l) = (packed[packed.len() / 2], lined[lined.len() / 2]);
    println!("stamp sweep, 19k held pool checks, cold frame: packed {p:.1} ns/slot ({:.2} ms/frame), lined {l:.1} ns/slot ({:.2} ms/frame), {:.2}x",
        p * 19_000.0 / 1e6, l * 19_000.0 / 1e6, p / l);
}

/// What one run of the contention model measured.
#[derive(Debug, Default)]
struct Contention {
    waits: u64,
    wait_us: u64,
    max_wait_us: u64,
    helper_slots: u64,
    helper_holds: u64,
    written: Vec<u64>,
}

/// The submit thread's slot sync (`holds` short holds of the heaps lock
/// with work between, then `encode` of work without it, per frame) against
/// a helper that serves 32-slot holds of ~`slot` work each, cut once the
/// submit thread waits (`AHEAD_DEMAND_YIELD`) or, with `v3`, intends to;
/// with `v3` the submit thread spins before it blocks. Every slot of a
/// frame is written once, by the helper or else by the submit thread; the
/// slot values are the same either way.
fn contention(v3: bool, frames: usize) -> Contention {
    const SLOTS: usize = 2_048;
    const HOLDS: usize = 300;
    let lock = Mutex::new(vec![0u64; SLOTS]);
    let wants = AtomicBool::new(false);
    let intent = AtomicBool::new(false);
    let stop = AtomicBool::new(false);
    let frame_no = AtomicU64::new(0);
    let next_slot = AtomicU64::new(0);
    let (helper_slots, helper_holds) = (AtomicU64::new(0), AtomicU64::new(0));
    let mut out = Contention::default();
    let value = |frame: u64, slot: usize| frame.wrapping_mul(1_000_003).wrapping_add(slot as u64);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let waiting = || wants.load(Ordering::Relaxed) || (v3 && intent.load(Ordering::Relaxed));
            while !stop.load(Ordering::Relaxed) {
                let started = Instant::now();
                while waiting() && started.elapsed() < Duration::from_millis(2) { std::thread::yield_now(); }
                let at = next_slot.load(Ordering::Acquire) as usize;
                if at >= SLOTS { std::thread::yield_now(); continue; }
                let Some(mut heap) = try_mutex(&lock) else { std::thread::yield_now(); continue };
                // Under the lock: the frame's queue as it stands (the submit thread moves it only under the lock).
                let at = next_slot.load(Ordering::Acquire) as usize;
                let frame = frame_no.load(Ordering::Acquire);
                let batch: Vec<usize> = (at..SLOTS.min(at + 32)).collect();
                let served = Cell::new(0);
                for slot in DemandCut::with_first(&batch, &served, true, v3, waiting) {
                    std::hint::black_box(work(20));
                    heap[slot] = value(frame, slot);
                }
                next_slot.store((at + served.get()) as u64, Ordering::Release);
                helper_slots.fetch_add(served.get() as u64, Ordering::Relaxed);
                helper_holds.fetch_add(1, Ordering::Relaxed);
                drop(heap);
            }
        });
        for frame in 1..=frames as u64 {
            {
                // A new frame's slots: the helper's to take from the start.
                let mut heap = lock.lock().unwrap();
                heap.iter_mut().for_each(|v| *v = 0);
                frame_no.store(frame, Ordering::Release);
                next_slot.store(0, Ordering::Release);
            }
            // Encoding without the lock: the helper's time.
            std::hint::black_box(work(4_000));
            intent.store(true, Ordering::Relaxed);
            for hold in 0..HOLDS {
                std::hint::black_box(work(3));
                let mut heap = match try_mutex(&lock) {
                    Some(heap) => heap,
                    None => {
                        let waited = Instant::now();
                        wants.store(true, Ordering::Relaxed);
                        let heap = v3.then(|| spin_with(|| try_mutex(&lock), SPIN_BUDGET)).flatten()
                            .unwrap_or_else(|| lock.lock().unwrap());
                        wants.store(false, Ordering::Relaxed);
                        let us = waited.elapsed().as_micros() as u64;
                        out.waits += 1;
                        out.wait_us += us;
                        out.max_wait_us = out.max_wait_us.max(us);
                        heap
                    }
                };
                std::hint::black_box(work(10));
                if hold == HOLDS - 1 {
                    // The boundary: the slots the helper did not write, written here; the queue taken.
                    let at = next_slot.swap(SLOTS as u64, Ordering::AcqRel) as usize;
                    for slot in at..SLOTS { heap[slot] = value(frame, slot); }
                    out.written.push(heap.iter().fold(0u64, |acc, &v| acc.rotate_left(5) ^ v));
                }
            }
            intent.store(false, Ordering::Relaxed);
        }
        stop.store(true, Ordering::Relaxed);
    });
    out.helper_slots = helper_slots.load(Ordering::Relaxed);
    out.helper_holds = helper_holds.load(Ordering::Relaxed);
    out
}

#[test]
fn the_contention_model_writes_the_same_slots_either_way() {
    let off = contention(false, 3);
    let on = contention(true, 3);
    assert_eq!(off.written, on.written);
}

/// `cargo test -p victory-gpu --lib deferred_ordinary_v3 -- --ignored --nocapture`:
/// submit waits behind the helper per frame, off against V3, A B A B.
#[test]
#[ignore = "microbench"]
fn bench_contention_off_vs_v3() {
    const FRAMES: usize = 60;
    for round in 0..2 {
        for v3 in [false, true] {
            let run = contention(v3, FRAMES);
            let f = FRAMES as f64;
            println!("round {round} {}: waits {:.1}/f, wait {:.1} us/f, max {} us, helper slots {:.0}/f in {:.0} holds/f",
                if v3 { "v3 " } else { "off" }, run.waits as f64 / f, run.wait_us as f64 / f, run.max_wait_us,
                run.helper_slots as f64 / f, run.helper_holds as f64 / f);
        }
    }
    assert_eq!(contention(false, 4).written, contention(true, 4).written);
}

/// O1: the frame profile's intent window is open under `shadow` too (the
/// switch on raises `INTENT`, read the same way), and closes with the guard.
#[test]
fn the_profile_intent_window_follows_the_shadow_intent() {
    assert!(!intent_window());
    SHADOW_INTENT.fetch_add(1, Ordering::AcqRel);
    let raised = Intent(&SHADOW_INTENT);
    assert!(intent_window());
    assert!(!intent_now(), "shadow raises no real intent");
    drop(raised);
    assert!(!intent_window());
}
