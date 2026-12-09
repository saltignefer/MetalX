use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use super::*;
use crate::backend::metal_ccs_hazards::{DispatchAccess, HazardFast, HazardWave, Kind as HazardKind, Origin};
use crate::backend::metal_compute_encode_v2::same_list;
use crate::backend::metal_fast_plan::OrdinalMemo;
use crate::backend::metal_lockfree_facts::{CellRead, SlotFact, SlotFactsTable};

#[test]
fn parse_modes_and_caps() {
    assert_eq!(parse(None), Mode::Off);
    assert_eq!(parse(Some("")), Mode::Off);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some("OFF")), Mode::Off);
    assert_eq!(parse(Some("false")), Mode::Off);
    assert_eq!(parse(Some("bogus")), Mode::Off);

    assert_eq!(parse(Some("shadow")), Mode::Shadow);
    assert_eq!(parse(Some("  SHADOW ")), Mode::Shadow);
    assert_eq!(Mode::Shadow.workers(), DEFAULT_WORKERS);
    assert_eq!(Mode::Shadow.helper_count(), DEFAULT_WORKERS - 1);

    assert_eq!(parse(Some("1")), Mode::On(DEFAULT_WORKERS));
    assert_eq!(parse(Some("on")), Mode::On(DEFAULT_WORKERS));
    assert_eq!(parse(Some("true")), Mode::On(DEFAULT_WORKERS));
    assert_eq!(parse(Some("2")), Mode::On(2));
    assert_eq!(parse(Some("3")), Mode::On(3));
    assert_eq!(parse(Some("4")), Mode::On(4));
    // Capped at MAX_WORKERS (4).
    assert_eq!(parse(Some("5")), Mode::On(MAX_WORKERS));
    assert_eq!(parse(Some("16")), Mode::On(MAX_WORKERS));

    assert_eq!(Mode::Off.workers(), 1);
    assert_eq!(Mode::Off.helper_count(), 0);
    assert_eq!(Mode::On(4).workers(), 4);
    assert_eq!(Mode::On(4).helper_count(), 3);
}

#[test]
fn chunk_range_is_disjoint_complete_and_balanced() {
    for workers in 1..=MAX_WORKERS {
        for len in 0..=128 {
            let mut cursor = 0usize;
            let mut min_sz = usize::MAX;
            let mut max_sz = 0usize;
            for w in 0..workers {
                let r = chunk_range(len, w, workers);
                assert_eq!(r.start, cursor, "gap or overlap for len={len} w={w}/{workers}");
                assert!(r.start <= r.end);
                cursor = r.end;
                let sz = r.len();
                min_sz = min_sz.min(sz);
                max_sz = max_sz.max(sz);
            }
            assert_eq!(cursor, len, "incomplete cover for len={len} workers={workers}");
            assert!(max_sz - min_sz <= 1, "unbalanced for len={len} workers={workers}");
        }
    }
}

#[test]
fn threshold_gate_and_single_worker_stay_inline() {
    let pool1 = ForkJoinPool::new(1, || false);
    assert_eq!(pool1.helper_count(), 0);
    let mut out = vec![0usize; 64];
    let forked = pool1.parallel_fill_slice(&mut out, |w, start, sub| {
        assert_eq!(w, 0);
        for (i, v) in sub.iter_mut().enumerate() {
            *v = start + i + 1;
        }
    });
    assert!(!forked, "1-worker pool must run inline");
    assert_eq!(out, (1..=64).collect::<Vec<_>>());

    let pool2 = ForkJoinPool::new(2, || false);
    assert_eq!(pool2.helper_count(), 1);
    let mut small = vec![0usize; MIN_DISPATCHES_FOR_PARALLEL - 1];
    let forked_small = pool2.parallel_fill_slice(&mut small, |w, start, sub| {
        assert_eq!(w, 0);
        for (i, v) in sub.iter_mut().enumerate() {
            *v = start + i + 10;
        }
    });
    assert!(!forked_small, "batches below MIN_DISPATCHES_FOR_PARALLEL must stay inline");
    assert_eq!(small, (10..10 + MIN_DISPATCHES_FOR_PARALLEL - 1).collect::<Vec<_>>());

    let mut big = vec![0usize; MIN_DISPATCHES_FOR_PARALLEL];
    let forked_big = pool2.parallel_fill_slice(&mut big, |_w, start, sub| {
        for (i, v) in sub.iter_mut().enumerate() {
            *v = start + i + 100;
        }
    });
    assert!(forked_big, "batches >= MIN_DISPATCHES_FOR_PARALLEL must fork");
    assert_eq!(big, (100..100 + MIN_DISPATCHES_FOR_PARALLEL).collect::<Vec<_>>());
}

#[test]
fn fork_join_stress_200_rounds_including_park_and_wakeup() {
    for workers in 2..=MAX_WORKERS {
        let pool = ForkJoinPool::new(workers, || false);
        let mut out = vec![0u64; 192];
        for round in 0..200u64 {
            // Periodically pause long enough for helpers to finish spinning and park
            // on the Condvar, proving zero lost wakeups on subsequent forks.
            if round % 50 == 25 {
                thread::sleep(Duration::from_millis(2));
            }
            let len = MIN_DISPATCHES_FOR_PARALLEL + ((round as usize * 13) % 160);
            let slice = &mut out[..len];
            slice.fill(0);
            let worker_hits = Arc::new(AtomicUsize::new(0));
            let hits_ref = Arc::clone(&worker_hits);
            let forked = pool.parallel_fill_slice(slice, move |wid, start, sub| {
                hits_ref.fetch_or(1usize << wid, Ordering::Relaxed);
                for (i, cell) in sub.iter_mut().enumerate() {
                    let ord = (start + i) as u64;
                    *cell = round.wrapping_mul(0x9e37_79b9) ^ ord.wrapping_mul(0x517c_c1b7);
                }
            });
            assert!(forked);
            for (ord, &val) in slice.iter().enumerate() {
                let expected = round.wrapping_mul(0x9e37_79b9) ^ (ord as u64).wrapping_mul(0x517c_c1b7);
                assert_eq!(val, expected, "round={round} ord={ord} workers={workers}");
            }
            // All `workers` must have participated.
            let expected_mask = (1usize << workers) - 1;
            assert_eq!(worker_hits.load(Ordering::Relaxed), expected_mask);
        }
    }
}

#[test]
fn fork_join_concurrent_slot_facts_invalidation_and_bit_exact_barriers() {
    const SLOTS: u32 = 256;
    const DISPATCHES: usize = 128;

    let table = Arc::new(SlotFactsTable::new(0x1000, 0x2000, SLOTS, SLOTS, false));
    let canonical_fact = |slot: u32| -> SlotFact {
        let gpu_va = 0x4_0000_0000u64 + u64::from(slot) * 4096;
        SlotFact {
            gpu_va,
            metadata: 256,
            key: None,
            gpu_pool: false,
            is_pool_key: false,
            is_null_entry: false,
        }
    };
    for s in 0..SLOTS {
        table.fill(s, canonical_fact(s));
    }

    // Background writer continuously invalidates & refills a rotating window of
    // slots, exercising Torn / Miss -> NeedsSerialFallback concurrently with
    // Fork-Join workers.
    let stop = Arc::new(AtomicBool::new(false));
    let tbl_bg = Arc::clone(&table);
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        let mut cursor = 0u32;
        while !stop_bg.load(Ordering::Relaxed) {
            let s = cursor % SLOTS;
            tbl_bg.withdraw_unlocked(s);
            thread::yield_now();
            tbl_bg.fill(s, canonical_fact(s));
            cursor = cursor.wrapping_add(7);
        }
    });

    let build_access = |ord: usize, read_fact: &dyn Fn(u32) -> Result<SlotFact, ()>| -> Result<DispatchAccess, ()> {
        let mut acc = DispatchAccess::default();
        for p in 0..8u32 {
            let slot = ((ord as u32 * 5 + p * 11) % SLOTS) as u32;
            let fact = read_fact(slot)?;
            let kind = if p == 0 && ord % 4 == 0 {
                HazardKind::Write
            } else {
                HazardKind::Read
            };
            acc.push_from_in(
                HazardFast::On,
                Origin::Slot,
                (fact.gpu_va, fact.metadata & 0xffff_ffff),
                (fact.gpu_va, fact.metadata & 0xffff_ffff),
                kind,
            );
        }
        Ok(acc)
    };

    // Compute ground-truth serial barrier sequence from canonical facts.
    let mut serial_wave = HazardWave::default().with_fast(HazardFast::On);
    let mut serial_decisions = Vec::with_capacity(DISPATCHES);
    for ord in 0..DISPATCHES {
        let acc = build_access(ord, &|s| Ok(canonical_fact(s))).unwrap();
        let dec = serial_wave.decide_shader(&acc, "4e7bba07ffbe5625", false, None).0;
        serial_decisions.push(dec);
        acc.recycle();
    }

    // Run 120 rounds of 4-worker Fork-Join under concurrent invalidation,
    // verifying 100% bit-exact barrier equivalence and shadow parity.
    let pool = ForkJoinPool::new(4, || false);
    let mut pre_slots = Vec::new();
    let mut ordinal_memo = OrdinalMemo::<DispatchAccess>::new(|| 1);
    let mut total_parallel = 0u64;
    let mut total_fallback = 0u64;

    for _round in 0..120 {
        let tbl_ref = &*table;
        let forked = pool.preencode_batch(DISPATCHES, &mut pre_slots, || 1, |_cache, ord| {
            build_access(ord, &|slot| match tbl_ref.read_counted(slot) {
                Some((CellRead::Hit(fact), _)) => Ok(fact),
                _ => Err(()),
            })
        });
        assert!(forked);

        ordinal_memo.prepare(DISPATCHES);
        let mut par_wave = HazardWave::default().with_fast(HazardFast::On);
        for (ord, slot) in pre_slots.drain(..).enumerate() {
            let expected = build_access(ord, &|s| Ok(canonical_fact(s))).unwrap();
            let access = match slot {
                PreEncodeSlot::Ready { epoch: 1, access } => {
                    assert!(same_list(&access, &expected), "parallel DispatchAccess diverged at ord={ord}");
                    total_parallel += 1;
                    access
                }
                other => {
                    if let PreEncodeSlot::Ready { access, .. } = other {
                        access.recycle();
                    }
                    total_fallback += 1;
                    build_access(ord, &|s| Ok(canonical_fact(s))).unwrap()
                }
            };
            expected.recycle();
            let stored = ordinal_memo.get_or_insert_with(ord, || access);
            let dec = par_wave.decide_shader(stored, "4e7bba07ffbe5625", false, None).0;
            assert_eq!(dec, serial_decisions[ord], "barrier decision mismatch at ord={ord}");
        }
        ordinal_memo.drain(DispatchAccess::recycle);
    }

    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    assert!(total_parallel > 0, "expected lock-free parallel hits");
    // Under active invalidation, fallbacks may occur; either way every decision matched.
    let _ = total_fallback;
}

#[test]
fn stale_provenance_epoch_triggers_serial_fallback() {
    static TEST_EPOCH: AtomicU64 = AtomicU64::new(10);
    let epoch_fn = || TEST_EPOCH.load(Ordering::Acquire);

    let pool = ForkJoinPool::new(2, || false);
    let mut slots = Vec::new();
    let forked = pool.preencode_batch(32, &mut slots, epoch_fn, |_cache, _ord| {
        Ok(DispatchAccess::default())
    });
    assert!(forked);

    // Bump epoch after fork-join completes: every Ready slot now has epoch 10 != 11.
    TEST_EPOCH.store(11, Ordering::Release);
    let cur = epoch_fn();
    let mut stale_rejected = 0usize;
    for slot in slots.drain(..) {
        match slot {
            PreEncodeSlot::Ready { epoch, access } => {
                assert_ne!(epoch, cur);
                stale_rejected += 1;
                access.recycle();
            }
            _ => panic!("expected Ready slot"),
        }
    }
    assert_eq!(stale_rejected, 32);
}

#[test]
fn shutdown_signal_exits_helpers_cleanly_without_deadlock() {
    // 1. Direct `notify_shutdown()` (even when `shutdown_fn` returns false).
    let pool_notify = ForkJoinPool::new(2, || false);
    let mut out = vec![0usize; 64];
    assert!(pool_notify.parallel_fill_slice(&mut out, |_w, start, sub| {
        for (i, v) in sub.iter_mut().enumerate() {
            *v = start + i + 1;
        }
    }));
    pool_notify.notify_shutdown();
    let forked_after_notify = pool_notify.parallel_fill_slice(&mut out, |_w, start, sub| {
        for (i, v) in sub.iter_mut().enumerate() {
            *v = start + i + 777;
        }
    });
    assert!(!forked_after_notify, "after notify_shutdown(), work must stay inline");
    assert_eq!(out[0], 777);
    drop(pool_notify);

    // 2. External `shutdown_fn` returning true mid-run.
    static SHUTDOWN_FLAG: AtomicBool = AtomicBool::new(false);
    SHUTDOWN_FLAG.store(false, Ordering::SeqCst);

    let pool = ForkJoinPool::new(4, || SHUTDOWN_FLAG.load(Ordering::Acquire));
    for round in 0..20 {
        let forked = pool.parallel_fill_slice(&mut out, |_w, start, sub| {
            for (i, v) in sub.iter_mut().enumerate() {
                *v = start + i + round;
            }
        });
        assert!(forked);
    }

    // Trigger shutdown while pool is live and attempt another call: must run inline and never hang.
    SHUTDOWN_FLAG.store(true, Ordering::SeqCst);
    pool.notify_shutdown();
    let forked_after = pool.parallel_fill_slice(&mut out, |_w, start, sub| {
        for (i, v) in sub.iter_mut().enumerate() {
            *v = start + i + 999;
        }
    });
    assert!(!forked_after, "after shutdown, work must stay inline");
    assert_eq!(out[0], 999);
    assert_eq!(out[63], 999 + 63);
    drop(pool);
}

#[test]
fn shadow_mismatch_counter_tracks_divergence() {
    THREAD_MISMATCHES.with(|c| c.set(0));
    mismatch(true, "same");
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 0);
    mismatch(false, "diverged");
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 1);
}

#[test]
fn batched_fallback_acquires_at_most_one_probe_lock_and_matches_serial() {
    use std::cell::Cell;

    use crate::backend::metal_compute_encode_v2 as v2;

    const CUR_EPOCH: u64 = 42;
    const N: usize = 32;
    let dropped = |ord: usize| ord % 7 == 0;
    let make_access = |ord: usize| {
        let mut a = DispatchAccess::default();
        let va = 0x1_0000_0000u64 + (ord as u64) * 0x1000;
        let kind = if ord % 3 == 0 { HazardKind::Write } else { HazardKind::Read };
        a.push_from_in(HazardFast::On, Origin::Slot, (va, 256), (va, 256), kind);
        a
    };

    // Mix of Ready(fresh), Ready(stale), NeedsSerialFallback, Empty, and Dropped.
    let mut slots: Vec<PreEncodeSlot> = (0..N)
        .map(|ord| match ord % 4 {
            0 => PreEncodeSlot::Ready { epoch: CUR_EPOCH, access: make_access(ord) },
            1 => PreEncodeSlot::NeedsSerialFallback,
            2 => PreEncodeSlot::Ready { epoch: CUR_EPOCH - 1, access: DispatchAccess::default() },
            _ => PreEncodeSlot::Empty,
        })
        .collect();

    let lock_acquisitions = Cell::new(0u64);
    let expected_fallbacks: u64 = (0..N)
        .filter(|&ord| !dropped(ord) && ord % 4 != 0)
        .count() as u64;
    assert!(expected_fallbacks >= 16);

    let (fb_count, locks_saved) = PreEncodeSlot::resolve_fallbacks_batched(
        slots.as_mut_slice(),
        CUR_EPOCH,
        dropped,
        || CUR_EPOCH,
        |probe, ord| {
            let token = *probe.get_or_insert_with(|| {
                lock_acquisitions.set(lock_acquisitions.get() + 1);
                0xBEEF_u64
            });
            assert_eq!(token, 0xBEEF_u64);
            (make_access(ord), true)
        },
    );

    assert_eq!(lock_acquisitions.get(), 1, "all N slot-miss fallbacks must share ONE probe lock");
    assert_eq!(fb_count, expected_fallbacks);
    assert_eq!(locks_saved, expected_fallbacks - 1);

    // Verify exact parity with serial collection for every non-dropped ordinal.
    for (ord, slot) in slots.into_iter().enumerate() {
        if dropped(ord) {
            continue;
        }
        let PreEncodeSlot::Ready { epoch, access } = slot else {
            panic!("ordinal {ord} was not populated");
        };
        assert_eq!(epoch, CUR_EPOCH);
        let expected = make_access(ord);
        assert!(v2::same_list(&access, &expected), "access mismatch at ord={ord}");
    }
}

#[test]
fn batched_fallback_zero_locks_when_all_ready() {
    use std::cell::Cell;

    const CUR_EPOCH: u64 = 7;
    let mut slots: Vec<PreEncodeSlot> = (0..24)
        .map(|ord| {
            if ord == 5 {
                // Dropped slot with NeedsSerialFallback must NOT trigger a lock.
                PreEncodeSlot::NeedsSerialFallback
            } else {
                PreEncodeSlot::Ready { epoch: CUR_EPOCH, access: DispatchAccess::default() }
            }
        })
        .collect();

    let lock_acquisitions = Cell::new(0u64);
    let (fb_count, locks_saved) = PreEncodeSlot::resolve_fallbacks_batched::<()>(
        slots.as_mut_slice(),
        CUR_EPOCH,
        |ord| ord == 5,
        || CUR_EPOCH,
        |probe, _| {
            probe.get_or_insert_with(|| {
                lock_acquisitions.set(lock_acquisitions.get() + 1);
            });
            unreachable!("no fallback expected")
        },
    );

    assert_eq!(lock_acquisitions.get(), 0, "zero fallbacks must acquire zero probe locks");
    assert_eq!((fb_count, locks_saved), (0, 0));
}

#[test]
fn batched_fallback_lazy_probe_skips_lock_on_views_only_and_counts_slot_misses_only() {
    use std::cell::Cell;

    const CUR_EPOCH: u64 = 11;

    // Case 1: 8 fallback dispatches that only missed VIEWS (never need heaps.lock()).
    let mut views_only: Vec<PreEncodeSlot> = (0..8)
        .map(|_| PreEncodeSlot::NeedsSerialFallback)
        .collect();
    let locks = Cell::new(0u64);
    let (fb_count, locks_saved) = PreEncodeSlot::resolve_fallbacks_batched::<u64>(
        views_only.as_mut_slice(),
        CUR_EPOCH,
        |_| false,
        || CUR_EPOCH,
        |probe, _| {
            assert!(probe.is_none(), "VIEWS-only fallbacks must never acquire probe");
            (DispatchAccess::default(), false)
        },
    );
    assert_eq!(locks.get(), 0);
    assert_eq!((fb_count, locks_saved), (8, 0));

    // Case 2: Mixed batch — ordinals 0,1 miss VIEWS only; ordinals 2,4,6 miss slots;
    // ordinals 3,5,7 hit SlotFactsTable under the already-held probe.
    // Probe must be acquired lazily at ordinal 2, dropped before return, and
    // locks_saved must equal slot_miss_dispatches - 1 == 2 (not 8 - 1 == 7).
    struct DropGuard<'a>(&'a Cell<bool>);
    impl Drop for DropGuard<'_> {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }

    let mut mixed: Vec<PreEncodeSlot> = (0..8)
        .map(|_| PreEncodeSlot::NeedsSerialFallback)
        .collect();
    let dropped_flag = Cell::new(false);
    let acquisitions = Cell::new(0u64);
    let (fb_count, locks_saved) = PreEncodeSlot::resolve_fallbacks_batched(
        mixed.as_mut_slice(),
        CUR_EPOCH,
        |_| false,
        || CUR_EPOCH,
        |probe, ord| {
            let slot_miss = matches!(ord, 2 | 4 | 6);
            if ord < 2 {
                assert!(probe.is_none(), "probe must stay None before first slot miss");
            }
            if slot_miss {
                probe.get_or_insert_with(|| {
                    acquisitions.set(acquisitions.get() + 1);
                    DropGuard(&dropped_flag)
                });
            }
            (DispatchAccess::default(), slot_miss)
        },
    );
    assert!(dropped_flag.get(), "probe must be dropped before resolve_fallbacks_batched returns");
    assert_eq!(acquisitions.get(), 1, "at most one probe acquisition for all slot misses");
    assert_eq!(fb_count, 8);
    assert_eq!(locks_saved, 2, "locks_saved must count only avoided slot-miss lock re-acquisitions");
}

#[test]
fn v2_parse_modes_caps_and_effective_workers() {
    assert_eq!(parse_v2(None), Mode::Off);
    assert_eq!(parse_v2(Some("")), Mode::Off);
    assert_eq!(parse_v2(Some("0")), Mode::Off);
    assert_eq!(parse_v2(Some("off")), Mode::Off);
    assert_eq!(parse_v2(Some("false")), Mode::Off);
    assert_eq!(parse_v2(Some("bogus")), Mode::Off);
    assert_eq!(parse_v2(Some("shadow")), Mode::Shadow);
    assert_eq!(parse_v2(Some("1")), Mode::On(V2_DEFAULT_WORKERS));
    assert_eq!(parse_v2(Some("on")), Mode::On(V2_DEFAULT_WORKERS));
    assert_eq!(parse_v2(Some("2")), Mode::On(2));
    assert_eq!(parse_v2(Some("6")), Mode::On(6));
    assert_eq!(parse_v2(Some("8")), Mode::On(8));
    assert_eq!(parse_v2(Some("32")), Mode::On(V2_MAX_WORKERS));

    assert_eq!(v2_effective_workers(Mode::Off, Mode::On(4)), 4);
    assert_eq!(v2_effective_workers(Mode::On(6), Mode::On(4)), 6);
    assert_eq!(v2_effective_workers(Mode::On(2), Mode::On(4)), 4);
    assert_eq!(v2_effective_workers(Mode::Shadow, Mode::Off), V2_DEFAULT_WORKERS);
}

#[test]
fn slow_record_facts_caches_texture_extents_and_uav_counters_lockfree() {
    use crate::backend::metal_ccs_hazards::{TextureExtent, TitleRange, ViewClass, ViewFacts};
    use crate::backend::metal_lockfree_facts::{RecordFacts, RecordRead, record_facts_lockfree, record_facts_lockfree_v2};

    let cache = RecordFacts::new();

    // 1. Texture view under `PRECISE_HAZARDS=1` (`texture: Some(Some(ext))`)
    let tex_key = [42u32, 7u32];
    let tex_facts = ViewFacts {
        class: ViewClass::Texture,
        title: TitleRange::Unknown,
        counter: None,
        texture: Some(Some(TextureExtent {
            backing: 0x1000_0000,
            resource: 0x2000_0000,
            mips: (1, 4),
            slices: (0, 6),
        })),
        is_uav: true,
    };
    cache.fill_full(tex_key, &tex_facts);
    assert_eq!(cache.read(tex_key), RecordRead::Slow);
    // V1 lock-free falls back (`Err(())`) on Slow records!
    assert_eq!(record_facts_lockfree(&cache, tex_key, true, || true, || None), Err(()));
    // V2 lock-free resolves `TextureExtent` cleanly with ZERO locks!
    assert_eq!(
        record_facts_lockfree_v2(&cache, tex_key, true, || true, || None),
        Ok(Some(tex_facts))
    );
    // Stale generation returns `Ok(None)` without falling back.
    assert_eq!(
        record_facts_lockfree_v2(&cache, tex_key, true, || false, || None),
        Ok(None)
    );
    // Mismatched generation misses cleanly.
    assert_eq!(
        record_facts_lockfree_v2(&cache, [42u32, 8u32], true, || true, || None),
        Err(())
    );

    // 2. Buffer UAV with counter (`counter: Some(Some(va))`)
    let cnt_key = [100u32, 3u32];
    let cnt_facts = ViewFacts {
        class: ViewClass::Buffer,
        title: TitleRange::Range(0x4_0000_0000, 65536),
        counter: Some(Some(0x5_0000_0080)),
        texture: None,
        is_uav: true,
    };
    cache.fill_full(cnt_key, &cnt_facts);
    assert_eq!(cache.read(cnt_key), RecordRead::Slow);
    assert_eq!(record_facts_lockfree(&cache, cnt_key, true, || true, || None), Err(()));
    assert_eq!(
        record_facts_lockfree_v2(&cache, cnt_key, true, || true, || None),
        Ok(Some(cnt_facts))
    );

    // 3. Unknown texture extent (`texture: Some(None)`) & unknown counter (`counter: Some(None)`)
    let unk_tex_key = [101u32, 9u32];
    let unk_tex = ViewFacts {
        class: ViewClass::Texture,
        title: TitleRange::Unknown,
        counter: None,
        texture: Some(None),
        is_uav: false,
    };
    cache.fill_full(unk_tex_key, &unk_tex);
    assert_eq!(
        record_facts_lockfree_v2(&cache, unk_tex_key, true, || true, || None),
        Ok(Some(unk_tex))
    );
}

#[test]
fn v2_submission_coalescer_120_randomized_frames_bit_exact_barriers() {
    THREAD_MISMATCHES.with(|c| c.set(0));
    const SLOTS: u32 = 256;

    let table = SlotFactsTable::new(0x1000, 0x2000, SLOTS, SLOTS, false);
    for s in 0..SLOTS {
        table.fill(
            s,
            SlotFact {
                gpu_va: 0x8_0000_0000u64 + u64::from(s) * 4096,
                metadata: 256,
                key: None,
                gpu_pool: false,
                is_pool_key: false,
                is_null_entry: false,
            },
        );
    }

    let pool = ForkJoinPool::new_capped(4, V2_MAX_WORKERS, "test-v2-coalesce", || false);
    let mut sub_pre = SubmissionComputePreEncode::default();

    for frame in 0..120u64 {
        // Construct a submission of many SMALL encoders (sizes 2..14, all < 16!)
        // separated by non-compute ops (barriers/draws/RT runs).
        let mut op_is_compute = Vec::new();
        let mut items = Vec::new();
        let mut encoders: Vec<(Vec<usize>, bool)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ frame.wrapping_mul(0x517c_c1b7);
        for enc_idx in 0..12usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let enc_len = 2 + (rng as usize % 13); // 2..=14 (100% inline under v1!)
            let rt_wave = (enc_idx % 4) == 0;
            let mut enc_ops = Vec::with_capacity(enc_len);
            for _ in 0..enc_len {
                let op_idx = op_is_compute.len();
                op_is_compute.push(true);
                items.push((op_idx, rt_wave));
                enc_ops.push(op_idx);
            }
            encoders.push((enc_ops, rt_wave));
            op_is_compute.push(false); // separator (RT/draw/blit)
        }

        let build_for_op = |op_idx: usize, rt: bool| -> DispatchAccess {
            let mut acc = DispatchAccess::default();
            for p in 0..6u32 {
                let slot = ((op_idx as u32 * 7 + p * 13 + frame as u32) % SLOTS) as u32;
                let CellRead::Hit(fact) = table.read(slot).unwrap() else { unreachable!() };
                let kind = if p == 0 && (op_idx % 3 == 0) {
                    HazardKind::Write
                } else {
                    HazardKind::Read
                };
                acc.push_from_in(
                    HazardFast::On,
                    if rt { Origin::Root } else { Origin::Slot },
                    (fact.gpu_va, fact.metadata & 0xffff_ffff),
                    (fact.gpu_va, fact.metadata & 0xffff_ffff),
                    kind,
                );
            }
            acc
        };

        // Coalesced single Fork-Join across ALL 12 small encoders in the submission!
        sub_pre.prepare(op_is_compute.len(), &items);
        let forked = pool.parallel_fill_slice_min(
            sub_pre.entries_mut(),
            V2_MIN_DISPATCHES_FOR_PARALLEL,
            |_wid, _start, slice| {
                for entry in slice.iter_mut() {
                    entry.access = build_for_op(entry.op_index, entry.meta.rt_resolve);
                    entry.epoch = frame + 1;
                    entry.ready = true;
                }
            },
        );
        sub_pre.set_forked(forked);
        assert!(forked, "submission coalescing must fork across small encoders");

        // Replay every encoder in exact order and compare against serial `HazardWave`.
        for (enc_ops, rt_wave) in &encoders {
            let mut ser_wave = HazardWave::default().with_fast(HazardFast::On);
            let mut par_wave = HazardWave::default().with_fast(HazardFast::On);
            for &op_idx in enc_ops {
                let expected = build_for_op(op_idx, *rt_wave);
                let (slot, _meta) = sub_pre.take_op(op_idx, *rt_wave).expect("coalesced slot present");
                let PreEncodeSlot::Ready { epoch, access } = slot else {
                    panic!("expected Ready slot");
                };
                assert_eq!(epoch, frame + 1);
                let same = same_list(&access, &expected);
                v2_mismatch(same, "v2 coalesced stress");
                assert!(same);
                let ser_d = ser_wave.decide_shader(&expected, "4e7bba07ffbe5625", false, None).0;
                let par_d = par_wave.decide_shader(&access, "4e7bba07ffbe5625", false, None).0;
                assert_eq!(ser_d, par_d);
                access.recycle();
                expected.recycle();
            }
        }
        sub_pre.clear();
    }
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 0);
}

#[test]
fn v2_reclaim_keeps_capacity_warm_and_telemetry_does_not_pollute_v1() {
    let mut sub_pre = SubmissionComputePreEncode::default();
    let items = vec![(0usize, false), (1usize, true)];
    sub_pre.prepare(2, &items);
    for entry in sub_pre.entries_mut() {
        entry.access.reset_in_place();
        entry.access.push_from_in(
            HazardFast::On,
            Origin::Slot,
            (0x1_0000, 64),
            (0x1_0000, 64),
            HazardKind::Read,
        );
        entry.epoch = 1;
        entry.ready = true;
    }

    assert!(sub_pre.has_any(&[0, 1]));
    let (slot0, _) = sub_pre.take_op(0, false).expect("slot 0");
    let PreEncodeSlot::Ready { access: acc0, .. } = slot0 else { panic!("expected Ready") };
    assert!(acc0.has_capacity());
    // Reclaiming returns the buffer to `sub_pre` (None leftover).
    assert!(sub_pre.reclaim_access(acc0).is_none());

    // Next submission's entry 0 still has warm pre-allocated capacity.
    sub_pre.prepare(2, &items);
    assert!(sub_pre.entries_mut()[0].access.has_capacity());

    // Borrow in place retains capacity directly without moving.
    sub_pre.entries_mut()[1].access.push_from_in(
        HazardFast::On,
        Origin::Slot,
        (0x2_0000, 64),
        (0x2_0000, 64),
        HazardKind::Write,
    );
    sub_pre.entries_mut()[1].ready = true;
    {
        let entry1 = sub_pre.borrow_op(1, true).expect("borrow 1");
        assert!(entry1.ready);
        assert!(entry1.access.has_capacity());
    }
    assert!(sub_pre.entries_mut()[1].access.has_capacity());

    // V2 telemetry must not increment V1 `COUNTERS`.
    let v1_before = (
        COUNTERS.batches_forked.load(Ordering::Relaxed),
        COUNTERS.batches_inline.load(Ordering::Relaxed),
        COUNTERS.dispatches_parallel.load(Ordering::Relaxed),
        COUNTERS.dispatches_fallback.load(Ordering::Relaxed),
        COUNTERS.fallback_locks_saved.load(Ordering::Relaxed),
        COUNTERS.mismatches.load(Ordering::Relaxed),
    );
    note_v2_batch(true, 10, 2);
    note_v2_fallback_locks_saved(3);
    THREAD_MISMATCHES.with(|c| c.set(0));
    v2_mismatch(false, "v2 isolation test");
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 1);
    let v1_after = (
        COUNTERS.batches_forked.load(Ordering::Relaxed),
        COUNTERS.batches_inline.load(Ordering::Relaxed),
        COUNTERS.dispatches_parallel.load(Ordering::Relaxed),
        COUNTERS.dispatches_fallback.load(Ordering::Relaxed),
        COUNTERS.fallback_locks_saved.load(Ordering::Relaxed),
        COUNTERS.mismatches.load(Ordering::Relaxed),
    );
    assert_eq!(v1_before, v1_after, "V2 telemetry must never pollute V1 COUNTERS");
}
