use super::*;

const RETIRES: u64 = 7;
const MEMORY: SlotMemory = SlotMemory { title: 11, wrappers: 12 };

fn answer(key: [u32; 2]) -> prep2::Prepared {
    prep2::Prepared {
        key,
        entry: [0xA000_0040 + u64::from(key[0]) * 0x100, 0, 0x100],
        va: 0x2_0000_0040 + u64::from(key[0]) * 0x100,
        bytes: 0x100,
        pool_memory: MEMORY,
        retires: RETIRES,
        table: (0x2_0000_0040, 0x100),
        sampled: None,
    }
}

fn same(_: u64, _: u64) -> SlotMemory { MEMORY }

const VARIANTS: [Variant; 2] = [Variant::V1, Variant::V2];

#[test]
fn switch_is_off_unless_asked() {
    assert_eq!(mode_for(None), Mode::Off);
    assert_eq!(mode_for(Some("")), Mode::Off);
    assert_eq!(mode_for(Some("0")), Mode::Off);
    assert_eq!(mode_for(Some("off")), Mode::Off);
    assert_eq!(mode_for(Some("1")), Mode::On);
    assert_eq!(mode_for(Some(" ON ")), Mode::On);
    assert_eq!(mode_for(Some("true")), Mode::On);
    assert_eq!(mode_for(Some("shadow")), Mode::Shadow);
}

#[test]
fn an_answer_stands_for_its_key_only() {
    for variant in VARIANTS {
        let mut memo = Memo::new(variant);
        memo.insert(3, answer([1, 9]));
        assert_eq!(memo.lookup([1, 9], 3, RETIRES, same), (Some(answer([1, 9])), Lookup::Hit));
        // Another generation of the same entry: another record.
        assert_eq!(memo.lookup([1, 10], 3, RETIRES, same), (None, Lookup::Absent));
        assert_eq!(memo.lookup([2, 9], 3, RETIRES, same), (None, Lookup::Absent));
        // Still there for its own key.
        assert_eq!(memo.lookup([1, 9], 3, RETIRES, same).1, Lookup::Hit);
    }
}

#[test]
fn an_answer_stands_in_its_own_epoch_only() {
    for variant in VARIANTS {
        let mut memo = Memo::new(variant);
        memo.insert(3, answer([1, 9]));
        memo.insert(3, answer([2, 9]));
        assert_eq!(memo.lookup([1, 9], 4, RETIRES, same), (None, Lookup::Epoch));
        // It left; going back to the old epoch finds nothing either.
        assert_eq!(memo.lookup([1, 9], 3, RETIRES, same), (None, Lookup::Absent));
        assert_eq!(memo.lookup([2, 9], 4, RETIRES, same), (None, Lookup::Epoch));
        assert_eq!(memo.counts.stale_epoch, 2);
        assert_eq!(memo.len(), 0);
    }
}

#[test]
fn an_answer_resolved_under_an_older_epoch_is_never_taken() {
    for variant in VARIANTS {
        let mut memo = Memo::new(variant);
        // The epoch moved from 4 to 5 while it resolved.
        memo.insert(4, answer([2, 9]));
        assert_eq!(memo.lookup([2, 9], 5, RETIRES, same).1, Lookup::Epoch);
        memo.insert(5, answer([2, 9]));
        assert_eq!(memo.lookup([2, 9], 5, RETIRES, same).1, Lookup::Hit);
    }
}

#[test]
fn no_record_is_never_kept() {
    for variant in VARIANTS {
        let mut memo = Memo::new(variant);
        memo.insert(0, answer([0, 0]));
        assert_eq!(memo.len(), 0);
        assert_eq!(memo.lookup([0, 0], 0, RETIRES, same).1, Lookup::Absent);
    }
}

#[test]
fn a_section_retiring_since_drops_the_answer() {
    for variant in VARIANTS {
        let mut memo = Memo::new(variant);
        memo.insert(3, answer([1, 9]));
        assert_eq!(memo.lookup([1, 9], 3, RETIRES + 1, same), (None, Lookup::Retire));
        // It left: even with the old count, nothing is taken.
        assert_eq!(memo.lookup([1, 9], 3, RETIRES, same), (None, Lookup::Absent));
    }
}

#[test]
fn pool_memory_moved_drops_the_answer_and_is_asked_of_its_range() {
    for variant in VARIANTS {
        let mut memo = Memo::new(variant);
        let kept = answer([1, 9]);
        memo.insert(3, kept);
        let mut asked = None;
        let moved = |va, bytes| {
            asked = Some((va, bytes));
            SlotMemory { title: 11, wrappers: 13 }
        };
        assert_eq!(memo.lookup([1, 9], 3, RETIRES, moved), (None, Lookup::Memory));
        assert_eq!(asked, Some((kept.va, kept.bytes)));
        assert_eq!(memo.lookup([1, 9], 3, RETIRES, same).1, Lookup::Absent);
    }
}

#[test]
fn memory_is_not_asked_once_another_guard_failed() {
    for variant in VARIANTS {
        let mut memo = Memo::new(variant);
        memo.insert(3, answer([1, 9]));
        let never = |_, _| -> SlotMemory { panic!("memory asked after the retire guard failed") };
        assert_eq!(memo.lookup([1, 9], 3, RETIRES + 1, never).1, Lookup::Retire);
    }
}

#[test]
fn a_record_sharing_a_line_takes_it() {
    let mut memo = Memo::default();
    let first = [1u32, 9];
    let other = (2..).map(|i| [i, 9]).find(|&key| line_of(key) == line_of(first)).unwrap();
    memo.insert(3, answer(first));
    memo.insert(3, answer(other));
    assert_eq!(memo.counts.replaced, 1);
    assert_eq!(memo.lookup(first, 3, RETIRES, same).1, Lookup::Absent);
    assert_eq!(memo.lookup(other, 3, RETIRES, same), (Some(answer(other)), Lookup::Hit));
    // The same record again replaces nothing.
    memo.insert(3, answer(other));
    assert_eq!(memo.counts.replaced, 1);
}

#[test]
fn the_memo_never_holds_more_than_its_lines() {
    for variant in VARIANTS {
        let mut memo = Memo::new(variant);
        for i in 0..(4 * LINES) as u32 {
            memo.insert(1, answer([i, 1]));
        }
        assert!(memo.len() <= LINES);
        // Whatever it holds answers its own record only.
        for i in 0..(4 * LINES) as u32 {
            if let (Some(found), _) = memo.lookup([i, 1], 1, RETIRES, same) {
                assert_eq!(found, answer([i, 1]));
            }
        }
    }
}

#[test]
fn shadow_compares_everything_but_the_pool_memory() {
    for variant in VARIANTS {
        let mut memo = Memo::new(variant);
        let kept = answer([1, 9]);
        memo.compare(&kept, &kept, 0);
        memo.compare(&kept, &prep2::Prepared { pool_memory: SlotMemory { title: 1, wrappers: 1 }, ..kept }, 0);
        assert_eq!((memo.counts.compared, memo.counts.mismatch), (2, 0));
        for fresh in [
            prep2::Prepared { entry: [kept.entry[0] + 0x40, 0, 0x100], ..kept },
            prep2::Prepared { va: kept.va + 0x40, ..kept },
            prep2::Prepared { bytes: 0x80, ..kept },
            prep2::Prepared { table: (kept.table.0, 16), ..kept },
            prep2::Prepared { sampled: Some(0x3_0000_0000), ..kept },
        ] {
            memo.compare(&kept, &fresh, 0);
        }
        assert_eq!((memo.counts.compared, memo.counts.mismatch), (7, 5));
    }
}

#[test]
fn the_thread_memo_survives_between_passes() {
    let mut memo = take();
    memo.insert(1, answer([1, 1]));
    give_back(memo);
    let mut memo = take();
    assert_eq!(memo.lookup([1, 1], 1, RETIRES, same).1, Lookup::Hit);
    // The counts were added up when it was given back.
    assert_eq!(memo.counts.inserted, 0);
    give_back(memo);
    // Another thread has its own.
    std::thread::spawn(|| assert_eq!(take().len(), 0)).join().unwrap();
}

/// Model of the pass's use: every destination looks up first and, on no
/// answer, resolves (`resolve`) and keeps what it found. Against a world
/// whose answers move with the guards, no taken answer differs from the
/// fresh one at that moment (the TLC model's invariant, randomized).
#[test]
fn taken_answers_equal_fresh_ones_under_random_moves() {
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    // World: per range (key), a pool memory word; a retire count; an epoch.
    // The fresh answer of a key depends on all three.
    let mut memory = [1u64; 16];
    let (mut retires, mut epoch) = (0u64, 1u64);
    let fresh = |key: u32, memory: &[u64; 16], retires: u64, epoch: u64| prep2::Prepared {
        key: [key, 1],
        entry: [memory[key as usize] * 0x1000 + retires * 0x10 + epoch, 0, 0x100],
        va: 0x1000 * u64::from(key),
        bytes: 0x100,
        pool_memory: SlotMemory { title: memory[key as usize], wrappers: 0 },
        retires,
        table: (0, 0),
        sampled: None,
    };
    for variant in VARIANTS {
    let mut memo = Memo::new(variant);
    let (mut taken, mut resolved) = (0u64, 0u64);
    for _ in 0..200_000 {
        match next() % 40 {
            0 => memory[(next() % 16) as usize] += 1,
            1 => retires += 1,
            2 => epoch += 1,
            _ => {
                let key = (next() % 16) as u32;
                let now = fresh(key, &memory, retires, epoch);
                let (answer, _) = memo.lookup([key, 1], epoch, retires,
                    |va, _| SlotMemory { title: memory[(va / 0x1000) as usize], wrappers: 0 });
                match answer {
                    Some(answer) => {
                        taken += 1;
                        assert_eq!(answer, now, "a taken answer differs from the fresh one");
                    }
                    None => {
                        resolved += 1;
                        memo.insert(epoch, now);
                    }
                }
            }
        }
    }
    assert!(taken > resolved, "the model should mostly take ({taken} taken, {resolved} resolved)");
    }
}

/// Frame-sized cost of the memo on the submit thread: `DESTINATIONS`
/// destinations a frame over `BOUNDARIES` passes, record keys drawn from
/// `keys` distinct records (descriptor rings copy one view into many
/// slots), of which a share `renew` is new every frame (constant buffer
/// records at new addresses), every lookup judged with the real
/// `SlotMemory::for_pool_range`. Prints what the memo itself costs per
/// destination (lookups, inserts, guards) and its hit rate; each hit
/// saves one record resolve and pool lookup of the pass.
/// `cargo test --release -p victory-gpu --lib -- --ignored ordinary_memo_cost --nocapture`
#[test]
#[ignore]
fn ordinary_memo_cost() {
    const DESTINATIONS: usize = 40_000;
    const BOUNDARIES: usize = 47;
    const FRAMES: u32 = 60;
    for (keys, renew) in [(2_000u32, 0.0), (8_000, 0.0), (8_000, 0.5), (8_000, 1.0), (20_000, 0.5), (40_000, 1.0)] {
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let picks: Vec<u32> = (0..DESTINATIONS).map(|_| (next() % u64::from(keys)) as u32).collect();
        let renewed = (f64::from(keys) * renew) as u32;
        let mut memo = Memo::default();
        let (mut hits, mut misses) = (0u64, 0u64);
        let start = std::time::Instant::now();
        for frame in 0..FRAMES {
            // A renewed record has a new generation each frame.
            let key = |i: u32| [i, if i < renewed { 3 + frame } else { 3 }];
            for pass in picks.chunks(DESTINATIONS.div_ceil(BOUNDARIES)) {
                for &pick in pass {
                    let key = key(pick);
                    let (answer, _) = memo.lookup(key, 1, 0, SlotMemory::for_pool_range);
                    match answer {
                        Some(answer) => {
                            hits += 1;
                            std::hint::black_box(answer);
                        }
                        None => {
                            misses += 1;
                            let va = 0x10_0000 + u64::from(key[0]) * 0x100;
                            memo.insert(1, prep2::Prepared {
                                key, entry: [va, 0, 0x100], va, bytes: 0x100,
                                pool_memory: SlotMemory::for_pool_range(va, 0x100), retires: 0,
                                table: (0, 0), sampled: None,
                            });
                        }
                    }
                }
            }
        }
        let ns = start.elapsed().as_nanos() as f64;
        // Without the memo: what every destination's stand-in resolve costs here.
        let start = std::time::Instant::now();
        for frame in 0..FRAMES {
            let key = |i: u32| [i, if i < renewed { 3 + frame } else { 3 }];
            for &pick in &picks {
                let key = key(pick);
                let va = 0x10_0000 + u64::from(key[0]) * 0x100;
                std::hint::black_box(prep2::Prepared {
                    key, entry: [va, 0, 0x100], va, bytes: 0x100,
                    pool_memory: SlotMemory::for_pool_range(va, 0x100), retires: 0,
                    table: (0, 0), sampled: None,
                });
            }
        }
        let base = start.elapsed().as_nanos() as f64;
        let frames = f64::from(FRAMES);
        let per = ns / (frames * DESTINATIONS as f64);
        let base_per = base / (frames * DESTINATIONS as f64);
        let rate = hits as f64 / (hits + misses) as f64;
        eprintln!("ordinary memo: {keys:>6} keys, {:>3.0}% new a frame: hit rate {rate:.3}; memo path {per:6.1} ns/dest ({:.3} ms/frame); \
            stand-in resolve every destination {base_per:5.1} ns/dest",
            renew * 100.0, ns / frames / 1e6);
    }
}

#[test]
fn v2_on_leaves_the_memo_to_the_fast_switch_and_shadow_compares() {
    use Mode::{Off, On, Shadow};
    assert_eq!(memo_mode(Off, Off), Off);
    assert_eq!(memo_mode(Off, On), Off);
    assert_eq!(memo_mode(Off, Shadow), Shadow);
    assert_eq!(memo_mode(On, Off), On);
    assert_eq!(memo_mode(On, On), On);
    assert_eq!(memo_mode(Shadow, On), Shadow);
    assert_eq!(memo_mode(Shadow, Shadow), Shadow);
}

/// `_FAST=1` with `_V2=shadow`: the memo still only compares (no answer
/// taken from it), as `pure_pass` takes answers in `Mode::On` alone.
#[test]
fn v2_shadow_keeps_fast_compare_only() {
    assert_eq!(memo_mode(mode_for(Some("1")), mode_for(Some("shadow"))), Mode::Shadow);
    assert_eq!(memo_mode(mode_for(Some("on")), mode_for(Some(" Shadow "))), Mode::Shadow);
    assert_eq!(memo_mode(mode_for(Some("true")), mode_for(Some("shadow"))), Mode::Shadow);
}

/// Shadow: an accepted answer whose fresh resolve fell back is a mismatch,
/// so a stale hit never reports `mismatch=0`.
#[test]
fn shadow_hit_without_fresh_answer_is_a_mismatch() {
    let mut memo = Memo::new(Variant::V2);
    let kept = answer([1, 9]);
    memo.compare(&kept, &kept, 0);
    assert_eq!((memo.counts.compared, memo.counts.mismatch, memo.counts.fallback_mismatch), (1, 0, 0));
    memo.compare_missing(&kept, 1);
    assert_eq!((memo.counts.compared, memo.counts.mismatch, memo.counts.fallback_mismatch), (2, 1, 1));
}

#[test]
fn v2_switch_is_off_unless_asked_and_fast_keeps_v1() {
    // The parse is shared; which store a mode keeps is `variant`'s.
    assert_eq!(mode_for(Some("shadow")), Mode::Shadow);
    assert_eq!(Memo::new(Variant::V2).variant(), Variant::V2);
    assert_eq!(Memo::default().variant(), Variant::V1);
    assert_eq!(size_of::<Set>(), 64);
    assert_eq!(SETS * WAYS, LINES);
}

/// Keys of one V2 set, from `first`.
fn set_mates(first: [u32; 2], n: usize) -> Vec<[u32; 2]> {
    std::iter::once(first).chain((2..).map(|i| [i, 9]).filter(|&key| key != first && set_of(key) == set_of(first)))
        .take(n).collect()
}

#[test]
fn v2_keeps_records_sharing_a_set_side_by_side() {
    let mut memo = Memo::new(Variant::V2);
    let keys = set_mates([1, 9], WAYS);
    for &key in &keys { memo.insert(3, answer(key)); }
    assert_eq!(memo.counts.replaced, 0);
    for &key in &keys {
        assert_eq!(memo.lookup(key, 3, RETIRES, same), (Some(answer(key)), Lookup::Hit));
    }
    // The same record again takes its own way, replacing nothing.
    memo.insert(3, answer(keys[2]));
    assert_eq!(memo.counts.replaced, 0);
    assert_eq!(memo.len(), WAYS);
}

#[test]
fn v2_a_full_set_gives_up_one_way_and_answers_the_rest() {
    let mut memo = Memo::new(Variant::V2);
    let keys = set_mates([1, 9], WAYS + 1);
    for &key in &keys { memo.insert(3, answer(key)); }
    assert_eq!(memo.counts.replaced, 1);
    assert_eq!(memo.len(), WAYS);
    let hits = keys.iter().filter(|&&key| memo.lookup(key, 3, RETIRES, same).1 == Lookup::Hit).count();
    assert_eq!(hits, WAYS);
    // The newest is always kept.
    assert_eq!(memo.lookup(keys[WAYS], 3, RETIRES, same).1, Lookup::Hit);
}

#[test]
fn v2_an_answer_of_another_epoch_goes_before_a_live_one() {
    let mut memo = Memo::new(Variant::V2);
    let keys = set_mates([1, 9], WAYS + 1);
    memo.insert(2, answer(keys[0]));
    for &key in &keys[1..WAYS] { memo.insert(3, answer(key)); }
    memo.insert(3, answer(keys[WAYS]));
    for &key in &keys[1..] {
        assert_eq!(memo.lookup(key, 3, RETIRES, same).1, Lookup::Hit, "{key:?}");
    }
    assert_eq!(memo.lookup(keys[0], 3, RETIRES, same).1, Lookup::Absent);
}

#[test]
fn v2_a_stale_way_is_emptied_and_taken_first() {
    let mut memo = Memo::new(Variant::V2);
    let keys = set_mates([1, 9], WAYS + 1);
    for &key in &keys[..WAYS] { memo.insert(3, answer(key)); }
    assert_eq!(memo.lookup(keys[1], 3, RETIRES + 1, same).1, Lookup::Retire);
    assert_eq!(memo.len(), WAYS - 1);
    memo.insert(3, answer(keys[WAYS]));
    assert_eq!(memo.counts.replaced, 0);
    for &key in keys.iter().filter(|&&key| key != keys[1]) {
        assert_eq!(memo.lookup(key, 3, RETIRES, same).1, Lookup::Hit);
    }
}

#[test]
fn v2_prefetch_changes_nothing() {
    let mut memo = Memo::new(Variant::V2);
    memo.insert(3, answer([1, 9]));
    // Hints at any address never fault (the pass names only lines inside
    // the arrays it hints).
    prefetch(std::ptr::null());
    prefetch(usize::MAX as *const u8);
    assert_eq!(memo.counts, Counts { inserted: 1, ..Counts::default() });
    assert_eq!(memo.lookup([1, 9], 3, RETIRES, same).1, Lookup::Hit);
}

#[test]
fn the_thread_memo_follows_the_variant() {
    let mut memo = take_variant(Variant::V2);
    memo.insert(1, answer([1, 1]));
    give_back(memo);
    // Another store: a new memo, not the other's lines.
    let memo = take_variant(Variant::V1);
    assert_eq!((memo.variant(), memo.len()), (Variant::V1, 0));
    give_back(memo);
    let memo = take_variant(Variant::V1);
    assert_eq!(memo.variant(), Variant::V1);
    give_back(memo);
}

/// The V2 store against V1 on the same stream: whatever either takes is
/// the fresh answer; V2 takes at least as often on a cyclic working set
/// larger than V1 keeps apart (ring records recurring every few frames).
#[test]
fn v2_takes_only_fresh_answers_and_no_less_often_on_rings() {
    let mut takes = [0u64; 2];
    for (n, variant) in VARIANTS.into_iter().enumerate() {
        let mut memo = Memo::new(variant);
        for frame in 0..12u32 {
            let epoch = u64::from(frame / 4) + 1;
            for i in 0..20_000u32 {
                // A three-frame ring of 6,000 records, and 2,000 new ones a frame.
                let key = if i % 10 < 9 { [(frame % 3) * 6_000 + i % 6_000, 1] } else { [100_000 + frame * 2_000 + i / 10, 1] };
                let fresh = prep2::Prepared { pool_memory: MEMORY, ..answer(key) };
                match memo.lookup(key, epoch, RETIRES, same) {
                    (Some(found), _) => {
                        assert_eq!(found, fresh);
                        takes[n] += 1;
                    }
                    (None, _) => memo.insert(epoch, fresh),
                }
            }
        }
    }
    assert!(takes[1] >= takes[0], "V2 took {} against V1's {}", takes[1], takes[0]);
}

/// W12-149: a frame of the boundary's pure pass on the submit thread, as
/// the Series S heavy frames measured it (`MetalPureLean` and
/// `MetalFrameProfile` of a live run: about 16,900 pool slots a frame over
/// 46 boundaries, in runs of about four slots, in heaps of about a million
/// slots, almost every slot written with a new record). Each slot reads its
/// record and stamp, resolves (a stand-in: the real `for_pool_range` before
/// and after, as `pool_gpu` reads it) unless the memo answers, and writes
/// what the write path writes (stamp, pool range, view table word, the
/// live entry with its fences, the publication). Records: constant buffer
/// rings recurring every three frames, a share new every frame, the heap
/// epoch moving every second frame. Configurations, interleaved, medians:
/// `off`; `v1` (direct-mapped memo taking answers); `v2` (`V2=1`: the
/// lines of the slots ahead hinted); and the 4-way memo taking answers,
/// with the hints and alone.
/// `cargo test --release -p victory-gpu --lib -- --ignored ordinary_v2_cost --nocapture`
#[test]
#[ignore]
fn ordinary_v2_cost() {
    use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};
    const HEAP: usize = 1 << 20;
    const SLOTS: usize = 16_900;
    const BOUNDARIES: usize = 46;
    const RUN: usize = 4;
    const FRAMES: u32 = 40;
    const ROUNDS: usize = 7;
    #[derive(Default)]
    #[repr(C)]
    struct Stamp([AtomicU64; 12]);
    #[derive(Clone, Copy, Default)]
    #[repr(C)]
    struct Entry([u64; 3]);
    struct World {
        handles: Vec<[u32; 8]>,
        stamps: Vec<Stamp>,
        entries: Vec<Entry>,
        ranges: Vec<(u64, u64, [u32; 2])>,
        tables: Vec<u64>,
    }
    let mut world = World {
        handles: vec![[0; 8]; HEAP],
        stamps: (0..HEAP).map(|_| Stamp::default()).collect(),
        entries: vec![Entry::default(); HEAP],
        ranges: vec![(0, 0, [0, 0]); HEAP],
        tables: vec![0; HEAP],
    };
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    // Each frame's destinations: runs of `RUN` slots at random places.
    let destinations: Vec<Vec<u32>> = (0..3).map(|_| (0..SLOTS / RUN)
        .flat_map(|_| { let at = (next() % (HEAP - RUN) as u64) as u32; at..at + RUN as u32 }).collect()).collect();
    // A record for each destination of a frame: 80% drawn from 14,500
    // records two frames share (one heap epoch: it moves every second
    // frame), 20% new. As measured live: about 37% of lookups answered,
    // 55% absent, the rest stale.
    let record = |frame: u32, _i: usize, fresh: u64| -> [u32; 2] {
        if !fresh.is_multiple_of(5) { [(frame / 2) * 20_000 + ((fresh >> 8) % 14_500) as u32, 1 << 30] }
        else { [0x4000_0000 + frame * SLOTS as u32 + (fresh >> 40) as u32 % SLOTS as u32, 1 << 30] }
    };
    // Per frame, each destination's draw (the record it names).
    let freshness: Vec<Vec<u64>> = (0..FRAMES + 3).map(|_| (0..SLOTS).map(|_| next()).collect()).collect();
    // The resolve's registry walk (`title_memory_resolve`: a range map of
    // the title's reservations and views) and pool section lookup.
    let registry: std::collections::BTreeMap<u64, u64> = (0..200_000u64).map(|page| (0x2_0000_0000 + page * 0x1_0000, page)).collect();
    #[derive(Clone, Copy, PartialEq)]
    enum Config { Off, V1, V2, V2MemoOnly, V2HintsOnly }
    let configs = [Config::Off, Config::V1, Config::V2HintsOnly, Config::V2, Config::V2MemoOnly];
    let names = ["off", "v1 (FAST=1, direct memo)", "v2 (V2=1: hints)", "hints + 4-way memo taking", "4-way memo taking alone"];
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); configs.len()];
    let mut hit_rates = vec![0.0; configs.len()];
    let mut checks = vec![0u64; configs.len()];
    let resolve = |key: [u32; 2]| -> prep2::Prepared {
        let va = 0x2_0000_0000 + u64::from(key[0] % 0x8_0000) * 0x100;
        let before = SlotMemory::for_pool_range(va, 0x100);
        let (&page, &section) = registry.range(..=va).next_back().unwrap();
        let gpu = 0xA_0000_0000 + section * 0x1_0000 + (va - page);
        let after = SlotMemory::for_pool_range(va, 0x100);
        assert_eq!(before, after);
        prep2::Prepared { key, entry: [gpu, 0, 0x100], va, bytes: 0x100, pool_memory: before, retires: 0, table: (va, 0x100), sampled: None }
    };
    for round in 0..ROUNDS {
        for (c, &config) in configs.iter().enumerate() {
            let memo_variant = match config {
                Config::Off | Config::V2HintsOnly => None,
                Config::V1 => Some(Variant::V1),
                Config::V2 | Config::V2MemoOnly => Some(Variant::V2),
            };
            let hints = matches!(config, Config::V2 | Config::V2HintsOnly);
            let mut memo = memo_variant.map(Memo::new);
            // Each configuration starts from the same heap: no stamp stands.
            for stamp in &world.stamps { stamp.0[1].store(0, Relaxed); }
            let mut sum = 0u64;
            // Frames the memo warms on, then frames timed.
            let mut timed = 0.0;
            for frame in 0..FRAMES + 3 {
                let slots = &destinations[(frame % 3) as usize];
                // The title wrote this frame's records.
                for (i, &slot) in slots.iter().enumerate() {
                    let [a, b] = record(frame, i, freshness[frame as usize][i]);
                    world.handles[slot as usize][..3].copy_from_slice(&[0x5649_4556, a, b]);
                }
                let start = std::time::Instant::now();
                for chunk in slots.chunks(slots.len().div_ceil(BOUNDARIES)) {
                    let epoch = u64::from(frame / 2) + 1;
                    for (n, &slot) in chunk.iter().enumerate() {
                        if hints && let Some(&far) = chunk.get(n + AHEAD) {
                            let far = far as usize;
                            prefetch(world.handles[far..].as_ptr().cast());
                            let stamp = world.stamps[far..].as_ptr().cast::<u8>();
                            prefetch(stamp);
                            prefetch(stamp.wrapping_add(size_of::<Stamp>() - 1));
                            prefetch(world.entries[far..].as_ptr().cast());
                            prefetch(world.ranges[far..].as_ptr().cast());
                            prefetch(world.tables[far..].as_ptr().cast());
                        }
                        let slot = slot as usize;
                        let h = world.handles[slot];
                        let key = [h[1], h[2]];
                        let packed = u64::from(key[0]) | u64::from(key[1]) << 32;
                        let stamp = &world.stamps[slot].0;
                        // The stamp check: revision, epoch, key.
                        let _revision = stamp[8].load(Acquire);
                        if stamp[1].load(Acquire) == epoch && stamp[0].load(Relaxed) == packed { continue; }
                        let answer = match memo.as_mut() {
                            Some(memo) => match memo.lookup(key, epoch, 0, SlotMemory::for_pool_range).0 {
                                Some(answer) => answer,
                                None => {
                                    let answer = resolve(key);
                                    memo.insert(epoch, answer);
                                    answer
                                }
                            },
                            None => resolve(key),
                        };
                        // The write: stamp withdrawn, pool range, table word, live entry, publication.
                        stamp[1].store(0, Release);
                        world.ranges[slot] = (answer.va, answer.va + answer.bytes, key);
                        world.tables[slot] = answer.table.0;
                        let dst = &mut world.entries[slot];
                        let entry = Entry(answer.entry);
                        if dst.0 != entry.0 {
                            // SAFETY: a slot of our own entries.
                            unsafe {
                                let at = std::ptr::from_mut(dst).cast::<u64>();
                                at.add(2).write_volatile(0);
                                std::sync::atomic::fence(Release);
                                at.write_volatile(entry.0[0]);
                                at.add(1).write_volatile(entry.0[1]);
                                std::sync::atomic::fence(Release);
                                at.add(2).write_volatile(entry.0[2]);
                            }
                        }
                        stamp[0].store(packed, Relaxed);
                        stamp[3].store(answer.pool_memory.title, Relaxed);
                        stamp[4].store(answer.pool_memory.wrappers, Relaxed);
                        stamp[6].store(answer.va, Relaxed);
                        stamp[7].store(answer.bytes, Relaxed);
                        stamp[8].fetch_add(1, Release);
                        stamp[1].store(epoch, Release);
                        sum = sum.wrapping_add(entry.0[0]);
                    }
                }
                if frame >= 3 { timed += start.elapsed().as_nanos() as f64; }
            }
            times[c].push(timed / f64::from(FRAMES));
            if let Some(memo) = &memo {
                hit_rates[c] = memo.counts.hits as f64 / memo.counts.lookups.max(1) as f64;
            }
            // Every configuration wrote the same entries.
            if round == 0 { checks[c] = sum; }
            std::hint::black_box(sum);
        }
    }
    let median = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let base = median(&mut times[0].clone());
    for (c, name) in names.iter().enumerate() {
        let ns = median(&mut times[c]);
        eprintln!("ordinary v2: {name:<26} {:8.3} ms/frame ({:6.1} ns/slot), {:+6.1}% against off, memo hit rate {:.3}",
            ns / 1e6, ns / SLOTS as f64, (ns / base - 1.0) * 100.0, hit_rates[c]);
    }
    assert!(checks.iter().all(|&check| check == checks[0]), "configurations wrote different entries: {checks:?}");
}
