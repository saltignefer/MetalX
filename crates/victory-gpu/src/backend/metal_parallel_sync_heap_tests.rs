use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use super::bench::{
    BenchConfig, BenchHeap, DeferredClass, DeferredRequest, PendingClass, Rng, Workload,
    run_frame_parallel, run_frame_serial, run_frame_shadow, verify_bit_exact,
};
use super::*;

#[test]
fn lever_parsing_covers_all_modes_and_bounds() {
    assert_eq!(parse(None), Mode::Off);
    assert_eq!(parse(Some("")), Mode::Off);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some("OFF")), Mode::Off);
    assert_eq!(parse(Some("false")), Mode::Off);
    assert_eq!(parse(Some("bogus")), Mode::Off);
    assert_eq!(parse(Some("shadow")), Mode::Shadow);
    assert_eq!(parse(Some("  SHADOW  ")), Mode::Shadow);
    assert_eq!(parse(Some("1")), Mode::On(DEFAULT_WORKERS));
    assert_eq!(parse(Some("on")), Mode::On(DEFAULT_WORKERS));
    assert_eq!(parse(Some("true")), Mode::On(DEFAULT_WORKERS));
    assert_eq!(parse(Some("2")), Mode::On(2));
    assert_eq!(parse(Some("4")), Mode::On(4));
    assert_eq!(parse(Some("6")), Mode::On(6));
    assert_eq!(parse(Some("8")), Mode::On(8));
    assert_eq!(parse(Some("32")), Mode::On(MAX_WORKERS));
    assert_eq!(Mode::Off.workers(), 1);
    assert_eq!(Mode::Shadow.workers(), DEFAULT_WORKERS);
    assert_eq!(Mode::On(6).workers(), 6);
}

#[test]
fn chunk_range_is_disjoint_contiguous_and_complete() {
    for workers in 1..=MAX_WORKERS {
        for len in [0usize, 1, 2, 7, 127, 128, 129, 1024, 32_000] {
            let mut cursor = 0usize;
            let mut min_sz = usize::MAX;
            let mut max_sz = 0usize;
            for w in 0..workers {
                let r = chunk_range(len, w, workers);
                assert_eq!(r.start, cursor, "gap/overlap for len={len} workers={workers} w={w}");
                cursor = r.end;
                min_sz = min_sz.min(r.len());
                max_sz = max_sz.max(r.len());
            }
            assert_eq!(cursor, len);
            assert!(max_sz - min_sz <= 1, "imbalanced partition for len={len} workers={workers}");
        }
    }
}

#[test]
fn disjoint_verifier_detects_unique_and_preserves_last_writer_wins() {
    let mut verifier = DisjointVerifier::default();
    let unique = [(1usize, 10u32), (1, 11), (2, 10), (1, 12)];
    assert_eq!(verifier.check_or_dedup(unique.into_iter()), DisjointCheck::AllUnique);

    // Duplicate on (1, 10) at positions 0 and 3, and on (2, 5) at positions 1 and 4.
    let dups = [(1usize, 10u32), (2, 5), (1, 99), (1, 10), (2, 5), (3, 7)];
    assert_eq!(
        verifier.check_or_dedup(dups.into_iter()),
        DisjointCheck::Deduped(vec![3, 4, 2, 5])
    );

    // Empty and singleton are always unique.
    let empty: [(usize, u32); 0] = [];
    assert_eq!(verifier.check_or_dedup(empty.into_iter()), DisjointCheck::AllUnique);
    let single = [(1usize, 0u32)];
    assert_eq!(verifier.check_or_dedup(single.into_iter()), DisjointCheck::AllUnique);
}

#[test]
fn pool_threshold_gate_inline_vs_forked_and_shutdown_cleanup() {
    static SHUTDOWN: AtomicBool = AtomicBool::new(false);
    SHUTDOWN.store(false, Ordering::SeqCst);

    let pool = SyncHeapPool::new(4, || SHUTDOWN.load(Ordering::Acquire));
    assert_eq!(pool.total_workers(), 4);
    assert_eq!(pool.helper_count(), 3);
    assert_eq!(pool.wait_ready(Duration::from_secs(2)), 3);

    // Below threshold (< 128): MUST run inline (forked == false).
    let mut small = vec![0usize; MIN_SLOTS_FOR_PARALLEL - 1];
    let forked_small = pool.parallel_fill_slice(&mut small, |_wid, start, sub| {
        for (i, v) in sub.iter_mut().enumerate() {
            *v = (start + i) * 3 + 1;
        }
    });
    assert!(!forked_small);
    for (i, &v) in small.iter().enumerate() {
        assert_eq!(v, i * 3 + 1);
    }

    // At/above threshold (>= 128): MUST fork across workers.
    let mut large = vec![0usize; MIN_SLOTS_FOR_PARALLEL * 4];
    let workers_seen = AtomicUsize::new(0);
    let forked_large = pool.parallel_fill_slice(&mut large, |wid, start, sub| {
        workers_seen.fetch_or(1 << wid, Ordering::Relaxed);
        for (i, v) in sub.iter_mut().enumerate() {
            *v = (start + i) * 7 + 5;
        }
    });
    assert!(forked_large);
    assert_eq!(workers_seen.load(Ordering::Relaxed), 0b1111);
    for (i, &v) in large.iter().enumerate() {
        assert_eq!(v, i * 7 + 5);
    }

    // Shutdown cleanly wakes parked workers and falls back inline.
    SHUTDOWN.store(true, Ordering::SeqCst);
    pool.notify_shutdown();
    let mut after = vec![0usize; 256];
    let forked_after = pool.parallel_fill_slice(&mut after, |_wid, start, sub| {
        for (i, v) in sub.iter_mut().enumerate() {
            *v = start + i;
        }
    });
    assert!(!forked_after);
    assert_eq!(after[255], 255);
    drop(pool);
}

#[test]
fn pool_parallel_for_chunks_visits_every_index_exactly_once() {
    let pool = SyncHeapPool::new(4, || false);
    pool.wait_ready(Duration::from_secs(2));
    let n = 1024usize;
    let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let forked = pool.parallel_for_chunks(n, MIN_SLOTS_FOR_PARALLEL, |_wid, range| {
        for i in range {
            hits[i].fetch_add(1, Ordering::Relaxed);
        }
    });
    assert!(forked);
    for (i, c) in hits.iter().enumerate() {
        assert_eq!(c.load(Ordering::Relaxed), 1, "index {i} visited wrong count");
    }
}

#[test]
fn shadow_comparator_detects_mismatches_and_accepts_exact() {
    THREAD_MISMATCHES.with(|c| c.set(0));
    let pred = OrdinaryShadowPrediction {
        heap_ptr: 0x1000,
        index: 42,
        entry_words: [0x100, 0, 256],
        slot_meta: 1,
        expects_published: true,
        key: [42, 1],
        is_fallback: false,
    };
    assert!(check_ordinary_shadow(&pred, [0x100, 0, 256], Some(1), true));
    assert!(!check_ordinary_shadow(&pred, [0x200, 0, 256], Some(1), true));
    assert!(!check_ordinary_shadow(&pred, [0x100, 0, 256], Some(2), true));
    assert!(!check_ordinary_shadow(&pred, [0x100, 0, 256], Some(1), false));
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 3);

    let ppred = PendingShadowPrediction {
        heap_ptr: 0x1000,
        index: 7,
        held: false,
        fast_safe: true,
        pool_taken: false,
        entry_words: [0x300, 0, 512],
        key: [7, 2],
    };
    assert!(check_pending_shadow(&ppred, [0x300, 0, 512], true));
    assert!(!check_pending_shadow(&ppred, [0x300, 0, 512], false));
    assert!(!check_pending_shadow(&ppred, [0x400, 0, 512], true));
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 5);
}

#[test]
fn shadow_live_remap_0x1f000_pingpong_and_meta_fallback_moved_classified_without_false_negatives() {
    use crate::backend::metal_ordinary_flat_v5::{SlotTag, pack_meta};

    THREAD_MISMATCHES.with(|c| c.set(0));
    THREAD_RACED.with(|c| c.set(0));

    let entry_a = [0x1019a268000u64, 0x0, 0x1f000];
    let entry_b = [0x1019a470000u64, 0x0, 0x1f000];
    let pool_meta = pack_meta(SlotTag::Pool, 0); // 0x01
    let direct_meta = pack_meta(SlotTag::DirectPlain, 0); // 0x02
    let tex_meta = pack_meta(SlotTag::Texture, 0); // 0x04

    // 1. Live GTA VI scenario: 4 simultaneous slots pointing at the same 0x1f000
    // ping-pong VA flip A -> B (and reverse B -> A) between t1 (parallel shadow)
    // and t2 (serial). When THIS slot's SlotMemory moved, classify as Raced (0 mismatches).
    for &idx in &[338229u32, 340261, 340637, 338866] {
        let pred_a = OrdinaryShadowPrediction {
            heap_ptr: 0x52f0000,
            index: idx,
            entry_words: entry_a,
            slot_meta: pool_meta,
            expects_published: true,
            key: [idx, 1],
            is_fallback: false,
        };
        assert_eq!(
            check_ordinary_shadow_with_race(
                &pred_a,
                entry_b,
                Some(pool_meta),
                true,
                ShadowRaceContext {
                    slot_range_moved: true,
                    serial_hit_moved: false,
                    key_died: false,
                },
            ),
            ShadowCheckResult::Raced,
        );
        let pred_b = OrdinaryShadowPrediction { entry_words: entry_b, ..pred_a };
        assert_eq!(
            check_ordinary_shadow_with_race(
                &pred_b,
                entry_a,
                Some(pool_meta),
                true,
                ShadowRaceContext {
                    slot_range_moved: true,
                    serial_hit_moved: false,
                    key_died: false,
                },
            ),
            ShadowCheckResult::Raced,
        );
    }
    assert_eq!(THREAD_RACED.with(|c| c.get()), 8);
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 0);

    // Zero false negatives: even if serial hit Fallback::Moved on this slot,
    // an entry diff with slot_range_moved == false && key_died == false MUST still report Mismatch!
    let pred_unraced = OrdinaryShadowPrediction {
        heap_ptr: 0x52f0000,
        index: 340261,
        entry_words: entry_a,
        slot_meta: pool_meta,
        expects_published: true,
        key: [340261, 1],
        is_fallback: false,
    };
    assert_eq!(
        check_ordinary_shadow_with_race(
            &pred_unraced,
            entry_b,
            Some(pool_meta),
            true,
            ShadowRaceContext {
                slot_range_moved: false,
                serial_hit_moved: true,
                key_died: false,
            },
        ),
        ShadowCheckResult::Mismatch,
    );
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 1);

    // 2. Live GTA VI scenario: index=341404 has identical entry_words, pred_meta=0x01
    // (Pool) vs actual_meta=0x02 (DirectPlain) when serial pure_pass actually hit
    // Fallback::Moved on THIS exact slot and fell through to the general path.
    let pred_meta = OrdinaryShadowPrediction {
        heap_ptr: 0x52f0000,
        index: 341404,
        entry_words: entry_b,
        slot_meta: pool_meta,
        expects_published: true,
        key: [341404, 1],
        is_fallback: false,
    };
    assert_eq!(
        check_ordinary_shadow_with_race(
            &pred_meta,
            entry_b,
            Some(direct_meta),
            true,
            ShadowRaceContext {
                slot_range_moved: false,
                serial_hit_moved: true,
                key_died: false,
            },
        ),
        ShadowCheckResult::Raced,
    );
    assert_eq!(THREAD_RACED.with(|c| c.get()), 9);
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 1);

    // Without serial_hit_moved (or for non-DirectPlain meta like Texture 0x04), it MUST Mismatch!
    assert_eq!(
        check_ordinary_shadow_with_race(
            &pred_meta,
            entry_b,
            Some(direct_meta),
            true,
            ShadowRaceContext::default(),
        ),
        ShadowCheckResult::Mismatch,
    );
    assert_eq!(
        check_ordinary_shadow_with_race(
            &pred_meta,
            entry_b,
            Some(tex_meta),
            true,
            ShadowRaceContext {
                slot_range_moved: false,
                serial_hit_moved: true,
                key_died: false,
            },
        ),
        ShadowCheckResult::Mismatch,
    );
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 3);
}

#[test]
fn hs_pending_gate_and_offlock_v2_pending_v2_parallel_fork_and_shadow() {
    // 1. Live GTA VI production stack (`HS_PENDING_V2=1`, `PENDING_OFFLOCK_V2=1`,
    // `CBV_WRITE_THROUGH=1`, `early` populated) MUST pass `HsPendingGate::eligible()`
    // both with `pending_fast_on = true` AND with `pending_fast_on = false`.
    let prod_gate = HsPendingGate {
        par_enabled: true,
        pending_fast_on: true,
        pending_v2_on: true,
        stamps_shadow: false,
        po2_shadow: false,
        hsu_active: false,
        cbv_write_through: true,
        pending_v2_shadow: false,
        pending_exact_on: false,
        direct_pin_on: false,
        trace_on: false,
        diag_shadow: false,
    };
    assert!(prod_gate.eligible());
    assert!((HsPendingGate { pending_fast_on: false, ..prod_gate }).eligible());
    assert!((HsPendingGate { pending_v2_on: false, ..prod_gate }).eligible());
    assert!((HsPendingGate { cbv_write_through: false, ..prod_gate }).eligible());
    // Every diagnostic/incompatible sub-lever (or neither fast nor v2 enabled)
    // must cleanly disable parallel hs_pending.
    assert!(!(HsPendingGate { par_enabled: false, ..prod_gate }).eligible());
    assert!(!(HsPendingGate { pending_fast_on: false, pending_v2_on: false, ..prod_gate }).eligible());
    assert!(!(HsPendingGate { stamps_shadow: true, ..prod_gate }).eligible());
    assert!(!(HsPendingGate { po2_shadow: true, ..prod_gate }).eligible());
    assert!(!(HsPendingGate { hsu_active: true, ..prod_gate }).eligible());
    assert!(!(HsPendingGate { pending_v2_shadow: true, ..prod_gate }).eligible());
    assert!(!(HsPendingGate { pending_exact_on: true, ..prod_gate }).eligible());
    assert!(!(HsPendingGate { direct_pin_on: true, ..prod_gate }).eligible());
    assert!(!(HsPendingGate { trace_on: true, ..prod_gate }).eligible());
    assert!(!(HsPendingGate { diag_shadow: true, ..prod_gate }).eligible());

    // 2. Combined `early` (PENDING_OFFLOCK_V2=1) + `late_only` batch with
    // `HS_PENDING_V2=1` (`PoolTaken`, `FastSafe`, `Held`, `Fallback`) must fork
    // across workers, update `hs_batches_forked` / `hs_slots_parallel`, and
    // verify bit-exact in Shadow mode with 0 mismatches.
    let pool = SyncHeapPool::new(4, || false);
    pool.wait_ready(Duration::from_secs(2));

    let early_n = if cfg!(miri) { 16usize } else { 220usize };
    let late_n = if cfg!(miri) { 8usize } else { 40usize };
    let min_slots = if cfg!(miri) { 8usize } else { MIN_SLOTS_FOR_PARALLEL };
    let mut combined: Vec<(u32, bool)> = Vec::with_capacity(early_n + late_n);
    for i in 0..early_n {
        combined.push((i as u32, true)); // from PENDING_OFFLOCK_V2 `early`
    }
    for i in 0..late_n {
        combined.push(((early_n + i) as u32, false)); // from `late_only`
    }
    // Inject a duplicate slot index to exercise DisjointVerifier dedup.
    combined.push((5, false));

    let mut verifier = DisjointVerifier::default();
    if let DisjointCheck::Deduped(winners) =
        verifier.check_or_dedup(combined.iter().map(|&(idx, _)| (0x52f0000usize, idx)))
    {
        combined = winners.into_iter().map(|i| combined[i]).collect();
    }
    assert_eq!(combined.len(), early_n + late_n);

    #[derive(Clone, Copy)]
    enum SimOut {
        Held([u64; 3]),
        PoolTaken([u64; 3]),
        FastSafe([u64; 3]),
        Fallback,
    }

    let mut outcomes = vec![SimOut::Fallback; combined.len()];
    let combined_ref = &combined;
    let forked = pool.parallel_fill_slice_with_min(&mut outcomes, min_slots, |_wid, start, sub| {
        for (off, out) in sub.iter_mut().enumerate() {
            let (idx, _from_early) = combined_ref[start + off];
            let words = [0x1019a470000u64 + u64::from(idx) * 256, 0, 0x1000];
            *out = match idx % 4 {
                0 => SimOut::PoolTaken(words), // HS_PENDING_V2 pool take
                1 => SimOut::FastSafe(words),  // view_same fast safe
                2 => SimOut::Held(words),      // freshness stamp held
                _ => SimOut::Fallback,         // slow fallback
            };
        }
    });
    assert!(forked, "combined early+late_only batch must fork parallel hs_pending");

    let before = telemetry_snapshot();
    let par_cnt = outcomes.iter().filter(|o| !matches!(o, SimOut::Fallback)).count() as u64;
    let fb_cnt = outcomes.len() as u64 - par_cnt;
    note_hs_batch(forked, par_cnt, fb_cnt);
    let after = telemetry_snapshot();
    assert!(after.hs_batches_forked > before.hs_batches_forked);
    assert!(after.hs_slots_parallel >= before.hs_slots_parallel + par_cnt);
    assert!(after.hs_slots_fallback >= before.hs_slots_fallback + fb_cnt);

    // Verify Shadow comparator on all 4 classes (0 mismatches).
    THREAD_MISMATCHES.with(|c| c.set(0));
    THREAD_RACED.with(|c| c.set(0));
    for (&(idx, _), &out) in combined.iter().zip(outcomes.iter()) {
        match out {
            SimOut::Held(words) => {
                let p = PendingShadowPrediction {
                    heap_ptr: 0x52f0000,
                    index: idx,
                    held: true,
                    fast_safe: false,
                    pool_taken: false,
                    entry_words: words,
                    key: [idx, 1],
                };
                assert_eq!(
                    check_pending_shadow_with_race(&p, words, false, false, ShadowRaceContext::default()),
                    ShadowCheckResult::Exact,
                );
            }
            SimOut::PoolTaken(words) => {
                let p = PendingShadowPrediction {
                    heap_ptr: 0x52f0000,
                    index: idx,
                    held: false,
                    fast_safe: false,
                    pool_taken: true,
                    entry_words: words,
                    key: [idx, 1],
                };
                assert_eq!(
                    check_pending_shadow_with_race(&p, words, false, true, ShadowRaceContext::default()),
                    ShadowCheckResult::Exact,
                );
            }
            SimOut::FastSafe(words) => {
                let p = PendingShadowPrediction {
                    heap_ptr: 0x52f0000,
                    index: idx,
                    held: false,
                    fast_safe: true,
                    pool_taken: false,
                    entry_words: words,
                    key: [idx, 1],
                };
                assert_eq!(
                    check_pending_shadow_with_race(&p, words, true, false, ShadowRaceContext::default()),
                    ShadowCheckResult::Exact,
                );
            }
            SimOut::Fallback => {}
        }
    }
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 0);

    // Verify `PoolTaken` race vs real mismatch discrimination.
    let pool_pred = PendingShadowPrediction {
        heap_ptr: 0x52f0000,
        index: 12,
        held: false,
        fast_safe: false,
        pool_taken: true,
        entry_words: [0x1019a470000, 0, 0x1f000],
        key: [12, 1],
    };
    // Concurrent Fallback::Moved in serial pending_v2_slot on THIS slot -> Raced.
    assert_eq!(
        check_pending_shadow_with_race(
            &pool_pred,
            [0x1019a470000, 0, 0x1f000],
            false,
            false,
            ShadowRaceContext { slot_range_moved: false, serial_hit_moved: true, key_died: false },
        ),
        ShadowCheckResult::Raced,
    );
    // Un-raced pool_taken divergence -> Mismatch.
    assert_eq!(
        check_pending_shadow_with_race(
            &pool_pred,
            [0x1019a470000, 0, 0x1f000],
            false,
            false,
            ShadowRaceContext::default(),
        ),
        ShadowCheckResult::Mismatch,
    );
    assert_eq!(THREAD_RACED.with(|c| c.get()), 1);
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 1);
}

#[test]
fn hs_pending_live_gta6_prod_config_cbv_wt_and_pending_v2_parity() {
    // Production GTA VI Series S / Series X Native RT configuration:
    // - VICTORY_METAL_PARALLEL_SYNC_HEAP = 4 / shadow (`par_enabled = true`)
    // - VICTORY_METAL_HS_PENDING_FAST = 0 (`hpf_active = false`), and even
    //   `pending_fast_on = false`
    // - VICTORY_METAL_HS_PENDING_V2 = 1 (`pending_v2_on = true`)
    // - VICTORY_METAL_PENDING_OFFLOCK_V2 = 1 (`early = Some(...)`, `po2_shadow = false`)
    // - VICTORY_METAL_CBV_WRITE_THROUGH = 1 (`cbv_write_through = true`)
    let prod_gate = HsPendingGate {
        par_enabled: true,
        pending_fast_on: false,
        pending_v2_on: true,
        stamps_shadow: false,
        po2_shadow: false,
        hsu_active: false,
        cbv_write_through: true,
        pending_v2_shadow: false,
        pending_exact_on: false,
        direct_pin_on: false,
        trace_on: false,
        diag_shadow: false,
    };
    assert!(prod_gate.eligible());

    // Verify `cbv_wt_needs_serial` matches `metal_hs_pending_fast::route`
    // across all `(cbv_write_through, hpf_active, is_constant, is_table)` cases.
    assert!(!cbv_wt_needs_serial(false, false, true, false));
    assert!(!cbv_wt_needs_serial(false, true, false, true));
    // Live GTA VI config (`cbv_write_through=true, hpf_active=false`):
    // ONLY inline CONSTANT CBVs fall back to serial `cbv_wt_pending`;
    // TABLE and PLACED slots run in parallel.
    assert!(cbv_wt_needs_serial(true, false, true, false));
    assert!(!cbv_wt_needs_serial(true, false, false, true));
    assert!(!cbv_wt_needs_serial(true, false, false, false));
    // With `VICTORY_METAL_HS_PENDING_FAST=1|shadow` (`hpf_active=true`):
    // both CONSTANT and TABLE slots fall back; PLACED still runs in parallel.
    assert!(cbv_wt_needs_serial(true, true, true, false));
    assert!(cbv_wt_needs_serial(true, true, false, true));
    assert!(!cbv_wt_needs_serial(true, true, false, false));

    // Build a combined `early = Some(...)` + `late_only` batch exercising all
    // live slot classes under `pending_fast_on=false, pending_v2_on=true,
    // cbv_write_through=true, hpf_active=false`.
    #[derive(Clone, Copy)]
    struct SimSlot {
        index: u32,
        has_handle: bool,
        held: bool,
        is_constant: bool,
        is_table: bool,
        cbv_wt_ready: bool,
        is_pool: bool,
        cbv_entry: [u64; 3],
        pool_entry: [u64; 3],
        general_entry: [u64; 3],
        old_entry: [u64; 3],
    }

    let early_n = if cfg!(miri) { 20usize } else { 240usize };
    let late_n = if cfg!(miri) { 8usize } else { 40usize };
    let total_n = early_n + late_n;
    let min_slots = if cfg!(miri) { 8usize } else { MIN_SLOTS_FOR_PARALLEL };
    let early_slots: Option<Vec<u32>> = Some((0..early_n as u32).collect());
    let late_slots: Vec<u32> = (early_n as u32..total_n as u32).collect();
    assert!(early_slots.is_some());

    let slots: Vec<SimSlot> = early_slots
        .into_iter()
        .flatten()
        .chain(late_slots)
        .map(|idx| {
            let old_entry = [0x1000_0000 + u64::from(idx) * 16, 0, 0x100];
            let cbv_entry = [0x2000_0000 + u64::from(idx) * 64, 0, 0x200];
            let pool_entry = [0x3000_0000 + u64::from(idx) * 64, 0, 0x400];
            let general_entry = [0x4000_0000 + u64::from(idx) * 64, 7, 0x800];
            match idx % 7 {
                0 => SimSlot {
                    // Empty handle -> Skip (parallel)
                    index: idx,
                    has_handle: false,
                    held: false,
                    is_constant: false,
                    is_table: false,
                    cbv_wt_ready: false,
                    is_pool: false,
                    cbv_entry,
                    pool_entry,
                    general_entry,
                    old_entry,
                },
                1 => SimSlot {
                    // Held inline CONSTANT CBV -> Held runs BEFORE cbv_wt_pending (parallel)
                    index: idx,
                    has_handle: true,
                    held: true,
                    is_constant: true,
                    is_table: false,
                    cbv_wt_ready: true,
                    is_pool: true,
                    cbv_entry,
                    pool_entry,
                    general_entry,
                    old_entry,
                },
                2 => SimSlot {
                    // Non-held inline CONSTANT CBV with ready cbv_wt answer -> Fallback -> serial cbv_wt_pending takes it
                    index: idx,
                    has_handle: true,
                    held: false,
                    is_constant: true,
                    is_table: false,
                    cbv_wt_ready: true,
                    is_pool: true,
                    cbv_entry,
                    pool_entry,
                    general_entry,
                    old_entry,
                },
                3 => SimSlot {
                    // Non-held inline CONSTANT CBV with unready cbv_wt -> Fallback -> serial cbv_wt looks, pending_v2 takes it
                    index: idx,
                    has_handle: true,
                    held: false,
                    is_constant: true,
                    is_table: false,
                    cbv_wt_ready: false,
                    is_pool: true,
                    cbv_entry,
                    pool_entry,
                    general_entry,
                    old_entry,
                },
                4 => SimSlot {
                    // PLACED pool buffer -> PoolTaken in parallel!
                    index: idx,
                    has_handle: true,
                    held: false,
                    is_constant: false,
                    is_table: false,
                    cbv_wt_ready: false,
                    is_pool: true,
                    cbv_entry,
                    pool_entry,
                    general_entry,
                    old_entry,
                },
                5 => SimSlot {
                    // TABLE pool buffer (hpf_active=false) -> PoolTaken in parallel!
                    index: idx,
                    has_handle: true,
                    held: false,
                    is_constant: false,
                    is_table: true,
                    cbv_wt_ready: true,
                    is_pool: true,
                    cbv_entry,
                    pool_entry,
                    general_entry,
                    old_entry,
                },
                _ => SimSlot {
                    // Non-pool TABLE texture with pending_fast_on=false -> Fallback -> serial general path
                    index: idx,
                    has_handle: true,
                    held: false,
                    is_constant: false,
                    is_table: true,
                    cbv_wt_ready: false,
                    is_pool: false,
                    cbv_entry,
                    pool_entry,
                    general_entry,
                    old_entry,
                },
            }
        })
        .collect();

    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    struct SimCounters {
        pending_slots: u64,
        pending_held: u64,
        cbv_wt_looked: u64,
        cbv_wt_taken: u64,
        v2_taken: u64,
        general_written: u64,
    }

    // 1) Reference pure serial execution matching `metal.rs:4690-4877`.
    let mut serial_entries: Vec<[u64; 3]> = slots.iter().map(|s| s.old_entry).collect();
    let mut serial_taken_flags = vec![false; slots.len()];
    let mut serial_counts = SimCounters::default();
    let hpf_active = false;
    for (pos, s) in slots.iter().enumerate() {
        serial_counts.pending_slots += 1;
        if !s.has_handle {
            continue;
        }
        if s.held {
            serial_counts.pending_held += 1;
            continue;
        }
        if cbv_wt_needs_serial(prod_gate.cbv_write_through, hpf_active, s.is_constant, s.is_table) {
            serial_counts.cbv_wt_looked += 1;
            if s.cbv_wt_ready {
                serial_entries[pos] = s.cbv_entry;
                serial_counts.cbv_wt_taken += 1;
                continue;
            }
        }
        if prod_gate.pending_v2_on && s.is_pool {
            serial_entries[pos] = s.pool_entry;
            serial_counts.v2_taken += 1;
            serial_taken_flags[pos] = true;
            continue;
        }
        serial_entries[pos] = s.general_entry;
        serial_counts.general_written += 1;
    }

    // 2) Parallel execution mirroring `parallel_classify_hs_pending` + post-join + serial fallback.
    #[derive(Clone, Copy)]
    enum ParOut {
        Skip,
        Held([u64; 3]),
        PoolTaken([u64; 3]),
        Fallback,
    }

    let pool = SyncHeapPool::new(4, || false);
    pool.wait_ready(Duration::from_secs(2));
    let mut outcomes = vec![ParOut::Fallback; slots.len()];
    let slots_ref = &slots;
    let forked = pool.parallel_fill_slice_with_min(&mut outcomes, min_slots, |_wid, start, sub| {
        for (off, out) in sub.iter_mut().enumerate() {
            let s = slots_ref[start + off];
            if !s.has_handle {
                *out = ParOut::Skip;
                continue;
            }
            if s.held {
                *out = ParOut::Held(s.old_entry);
                continue;
            }
            if cbv_wt_needs_serial(prod_gate.cbv_write_through, hpf_active, s.is_constant, s.is_table)
            {
                *out = ParOut::Fallback;
                continue;
            }
            if prod_gate.pending_v2_on && s.is_pool {
                *out = ParOut::PoolTaken(s.pool_entry);
                continue;
            }
            // `pending_fast_on == false`: do NOT emit FastSafe; fall back to serial.
            *out = ParOut::Fallback;
        }
    });
    assert!(forked, "live GTA VI prod config must fork parallel hs_pending");

    let mut par_entries: Vec<[u64; 3]> = slots.iter().map(|s| s.old_entry).collect();
    let mut par_counts = SimCounters::default();
    let mut fallbacks: Vec<usize> = Vec::new();
    let mut par_cnt = 0u64;
    let mut fb_cnt = 0u64;
    for (pos, &out) in outcomes.iter().enumerate() {
        match out {
            ParOut::Skip => {
                par_counts.pending_slots += 1;
                par_cnt += 1;
            }
            ParOut::Held(_) => {
                par_counts.pending_slots += 1;
                par_counts.pending_held += 1;
                par_cnt += 1;
            }
            ParOut::PoolTaken(words) => {
                par_entries[pos] = words;
                par_counts.pending_slots += 1;
                par_counts.v2_taken += 1;
                par_cnt += 1;
            }
            ParOut::Fallback => {
                fb_cnt += 1;
                fallbacks.push(pos);
            }
        }
    }
    // Serial fallback pass handles CBV write-through and non-pool general slots.
    for pos in fallbacks {
        let s = slots[pos];
        par_counts.pending_slots += 1;
        if cbv_wt_needs_serial(prod_gate.cbv_write_through, hpf_active, s.is_constant, s.is_table) {
            par_counts.cbv_wt_looked += 1;
            if s.cbv_wt_ready {
                par_entries[pos] = s.cbv_entry;
                par_counts.cbv_wt_taken += 1;
                continue;
            }
        }
        if prod_gate.pending_v2_on && s.is_pool {
            par_entries[pos] = s.pool_entry;
            par_counts.v2_taken += 1;
            continue;
        }
        par_entries[pos] = s.general_entry;
        par_counts.general_written += 1;
    }

    let before = telemetry_snapshot();
    note_hs_batch(forked, par_cnt, fb_cnt);
    let after = telemetry_snapshot();
    assert!(after.hs_batches_forked > before.hs_batches_forked);
    assert!(par_cnt > 0 && after.hs_slots_parallel >= before.hs_slots_parallel + par_cnt);
    assert_eq!(par_entries, serial_entries, "parallel + CBV WT fallback must match serial bit-for-bit");
    assert_eq!(par_counts, serial_counts, "CBV WT, v2, held, and general counters must match serial identically");
    assert!(par_counts.cbv_wt_taken > 0, "CBV write-through slots must be exercised");
    assert!(par_counts.v2_taken > par_counts.cbv_wt_looked, "non-CBV PoolTaken slots must run in parallel");

    // 3) Shadow verification against serial results must report 0 mismatches.
    THREAD_MISMATCHES.with(|c| c.set(0));
    THREAD_RACED.with(|c| c.set(0));
    for ((pos, s), &out) in slots.iter().enumerate().zip(outcomes.iter()) {
        let actual_entry = serial_entries[pos];
        let actual_pool_taken = serial_taken_flags[pos];
        match out {
            ParOut::Held(words) => {
                let p = PendingShadowPrediction {
                    heap_ptr: 0x52f0000,
                    index: s.index,
                    held: true,
                    fast_safe: false,
                    pool_taken: false,
                    entry_words: words,
                    key: [s.index, 1],
                };
                assert_eq!(
                    check_pending_shadow_with_race(
                        &p,
                        actual_entry,
                        false,
                        actual_pool_taken,
                        ShadowRaceContext::default(),
                    ),
                    ShadowCheckResult::Exact,
                );
            }
            ParOut::PoolTaken(words) => {
                let p = PendingShadowPrediction {
                    heap_ptr: 0x52f0000,
                    index: s.index,
                    held: false,
                    fast_safe: false,
                    pool_taken: true,
                    entry_words: words,
                    key: [s.index, 1],
                };
                assert_eq!(
                    check_pending_shadow_with_race(
                        &p,
                        actual_entry,
                        false,
                        actual_pool_taken,
                        ShadowRaceContext::default(),
                    ),
                    ShadowCheckResult::Exact,
                );
            }
            ParOut::Skip | ParOut::Fallback => {}
        }
    }
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 0);
    assert_eq!(THREAD_RACED.with(|c| c.get()), 0);
}

#[test]
fn stress_120_randomized_frames_bit_exact_and_shadow_zero_mismatches() {
    let _pages_guard = crate::backend::metal_view_same::pages_test_read_guard();
    let pool = SyncHeapPool::new(4, || false);
    pool.wait_ready(Duration::from_secs(2));
    let mut rng = Rng::new(0xdead_beef_cafe_0310);
    let mut ord_out = Vec::new();
    let mut pend_out = Vec::new();
    let mut verifier = DisjointVerifier::default();

    // 120 randomized frames covering:
    // - empty batches (0 slots)
    // - tiny batches (< 128, staying inline)
    // - boundary batches (127, 128, 129)
    // - medium & large mixed hit/miss batches
    // - 100% fallback batches
    // - batches with injected duplicate destinations (last-writer-wins)
    for frame in 0..120usize {
        let (def_n, pend_n) = match frame % 12 {
            0 => (0, 0),
            1 => (1, 1),
            2 => (16, 12),
            3 => (127, 127),
            4 => (128, 128),
            5 => (129, 129),
            6 => (512, 0),
            7 => (0, 512),
            8 => (400, 300),
            9 => (1024, 512),
            10 => (2048, 768),
            _ => (64 + rng.next_usize(1500), 32 + rng.next_usize(800)),
        };

        let mut w = Workload::generate(BenchConfig {
            deferred_slots: def_n,
            pending_slots: pend_n,
            heap_slots: ((def_n + pend_n) as u32 + 512).max(1024),
            warmup_frames: 0,
            measured_frames: 1,
            seed: rng.next_u64(),
        });

        // Frame class: 100% fallback stress on every 15th frame.
        if frame % 15 == 14 {
            for r in &mut w.deferred {
                r.class = DeferredClass::SlowFallback;
            }
            for p in &mut w.pending {
                p.class = PendingClass::FallbackReencode;
            }
        }

        // Frame class: inject duplicate destinations on every 10th frame to
        // verify deterministic last-writer-wins parity between serial & parallel.
        if frame % 10 == 9 && w.deferred.len() >= 16 {
            let dup_count = (w.deferred.len() / 8).clamp(2, 32);
            for d in 0..dup_count {
                let src = w.deferred[d];
                w.deferred.push(DeferredRequest {
                    key: [src.key[0], src.key[1].wrapping_add(77)],
                    table: (src.table.0 ^ 0x80, src.table.1),
                    ..src
                });
            }
        }

        let mut serial_heap = BenchHeap::new_from(&w);
        let mut par_heap = BenchHeap::new_from(&w);
        let mut shadow_heap = BenchHeap::new_from(&w);

        let _ = run_frame_serial(&w, &mut serial_heap);
        let (_, _, ord_forked, hs_forked) = run_frame_parallel(
            &w,
            &mut par_heap,
            &pool,
            &mut ord_out,
            &mut pend_out,
            &mut verifier,
        );
        let report = verify_bit_exact(&w, &serial_heap, &par_heap);
        assert_eq!(
            report.total_diffs(),
            0,
            "frame={frame} def_n={def_n} pend_n={pend_n}: bit-exact diff: {report:?}"
        );

        // Verify threshold gate behavior on clean non-dup frames.
        if frame % 10 != 9 {
            assert_eq!(ord_forked, w.deferred.len() >= MIN_SLOTS_FOR_PARALLEL);
            assert_eq!(hs_forked, w.pending.len() >= MIN_SLOTS_FOR_PARALLEL);
        }

        // Shadow mode verification on non-dup frames must have 0 mismatches.
        if frame % 10 != 9 {
            let mismatches = run_frame_shadow(&w, &mut shadow_heap, &pool);
            assert_eq!(mismatches, 0, "frame={frame}: shadow mismatches={mismatches}");
        }
    }
}

#[test]
fn pool_immediate_dispatch_without_wait_ready_no_race() {
    // Spawns fresh pools and IMMEDIATELY dispatches multiple rounds WITHOUT
    // calling `wait_ready()`, exercising the exact startup window where some
    // helpers are enrolled in a round while late-starting helpers are not.
    // Under Miri, keep iterations modest so it completes quickly while still
    // exercising concurrent spawn + immediate dispatch; natively, run 500
    // randomized spawn + multi-round immediate-dispatch iterations.
    let iterations: usize = if cfg!(miri) { 8 } else { 500 };
    let mut rng = Rng::new(0x0310_face_beef_cafe);

    for iter in 0..iterations {
        let workers = match iter % 4 {
            0 => 2,
            1 => 4,
            2 => 6,
            _ => 8,
        };
        let pool = SyncHeapPool::new(workers, || false);
        let rounds = if cfg!(miri) { 4 } else { 4 + rng.next_usize(6) };

        for round in 0..rounds {
            let len = if cfg!(miri) {
                16 + (round * 7)
            } else {
                MIN_SLOTS_FOR_PARALLEL + rng.next_usize(384)
            };
            let min_slots = if cfg!(miri) { 4 } else { MIN_SLOTS_FOR_PARALLEL };
            let mut out = vec![0u64; len];
            let salt = ((iter as u64) << 16) ^ (round as u64);
            let _forked = pool.parallel_fill_slice_with_min(&mut out, min_slots, |_wid, start, sub| {
                for (i, dst) in sub.iter_mut().enumerate() {
                    let idx = (start + i) as u64;
                    *dst = idx.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ salt;
                }
            });
            for (i, &val) in out.iter().enumerate() {
                let expected = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ salt;
                assert_eq!(
                    val, expected,
                    "iter={iter} workers={workers} round={round} idx={i}: mismatch"
                );
            }
        }
        drop(pool);
    }
}

#[test]
fn pool_ranges_disjoint_parallel_updates_are_sound_and_exact() {
    use crate::backend::metal_pure_slots::{POOL_RANGE_PAGE, PoolRanges};

    let n = if cfg!(miri) { 32u32 } else { 512u32 };
    let mut ranges = PoolRanges::default();
    let base_va = POOL_RANGE_PAGE * 10;
    for i in 0..n {
        let lo = base_va + u64::from(i) * 64;
        ranges.set(i, Some(((lo, lo + 32), [i, 1])));
    }

    let pool = SyncHeapPool::new(4, || false);
    pool.wait_ready(Duration::from_secs(2));
    let mut flags = vec![false; n as usize];
    let min_slots = if cfg!(miri) { 4 } else { MIN_SLOTS_FOR_PARALLEL };
    let ranges_ref = &ranges;
    let forked = pool.parallel_fill_slice_with_min(&mut flags, min_slots, |_wid, start, sub| {
        for (off, done) in sub.iter_mut().enumerate() {
            let slot = (start + off) as u32;
            let page = (base_va + u64::from(slot) * 64) / POOL_RANGE_PAGE;
            let lo = page * POOL_RANGE_PAGE + (u64::from(slot) % 64) * 32;
            let mut dirty = false;
            *done = ranges_ref.try_set_same_page_disjoint(slot, lo, lo + 64, [slot, 99], &mut dirty);
        }
    });
    assert!(forked);
    for slot in 0..n {
        assert!(flags[slot as usize], "slot {slot} should have updated in-place on same page");
        let page = (base_va + u64::from(slot) * 64) / POOL_RANGE_PAGE;
        let lo = page * POOL_RANGE_PAGE + (u64::from(slot) % 64) * 32;
        assert_eq!(ranges.get(slot), Some((lo, lo + 64)));
        assert_eq!(ranges.key(slot), Some([slot, 99]));
    }
}

#[test]
fn gta6_heavy_frame_32k_deferred_7500_pending_bit_exact() {
    let _pages_guard = crate::backend::metal_view_same::pages_test_read_guard();
    let cfg = BenchConfig {
        deferred_slots: bench::DEFAULT_DEFERRED_SLOTS,
        pending_slots: bench::DEFAULT_PENDING_SLOTS,
        heap_slots: bench::HEAP_SLOTS,
        warmup_frames: 1,
        measured_frames: 2,
        seed: 0x51a7_310c_9e37_79b9,
    };
    let (rows, shadow_mismatches) =
        bench::run_suite(cfg, &[2, 4]).expect("32k deferred + 7.5k pending suite must pass");
    assert_eq!(shadow_mismatches, 0);
    assert_eq!(rows.len(), 3); // 1T, 2T, 4T
    for r in &rows {
        assert_eq!(r.verify_diffs, 0, "row {} had diffs", r.label);
    }
}

#[test]
fn unrelated_title_memory_gen_bump_does_not_mask_shadow_mismatches() {
    use crate::backend::metal_ordinary_flat_v5::{SlotTag, pack_meta};
    use crate::backend::metal_pure_slots::PoolRanges;
    use crate::backend::metal_retire::GuestSlots;
    use crate::backend::title_memory;

    THREAD_MISMATCHES.with(|c| c.set(0));
    THREAD_RACED.with(|c| c.set(0));

    let slot = 42u32;
    let target_va = 0x0101_9a47_0000_u64;
    let target_bytes = 0x1f000u64;
    let unrelated_va = 0x5000_0000_0000usize;

    let mut pool_ranges = PoolRanges::default();
    let guest_slots = GuestSlots::default();
    pool_ranges.set(slot, Some(((target_va, target_va + target_bytes), [slot, 1])));

    let gen_before = title_memory::title_memory_generation();
    let snap = ShadowRangeSnap::snapshot_ranges(&pool_ranges, &guest_slots, slot)
        .expect("pool slot must produce a ShadowRangeSnap");

    // Simulate a concurrent title-CPU remap on an UNRELATED VA that bumps
    // global `TITLE_MEMORY_GEN`, while serial did NOT observe `Fallback::Moved`
    // on this slot (`serial_hit_moved == false`).
    title_memory::bump_for_test(unrelated_va, 0x1000);
    assert!(
        title_memory::title_memory_generation() > gen_before,
        "global TITLE_MEMORY_GEN must have incremented"
    );
    assert!(
        !snap.has_moved(),
        "unrelated VA bump must not mark target slot's SlotMemory as moved"
    );

    let race_unrelated = ShadowRaceContext {
        slot_range_moved: snap.has_moved(),
        serial_hit_moved: false,
        key_died: false,
    };

    // 1. `check_ordinary_shadow_with_race`: Pool -> DirectPlain meta mismatch
    //    MUST NOT be excused by an unrelated global `TITLE_MEMORY_GEN` bump.
    let ord_pred = OrdinaryShadowPrediction {
        heap_ptr: 0x52f0000,
        index: slot,
        entry_words: [target_va, 0, target_bytes],
        slot_meta: pack_meta(SlotTag::Pool, 0),
        expects_published: true,
        key: [slot, 1],
        is_fallback: false,
    };
    assert_eq!(
        check_ordinary_shadow_with_race(
            &ord_pred,
            [target_va, 0, target_bytes],
            Some(pack_meta(SlotTag::DirectPlain, 0)),
            true,
            race_unrelated,
        ),
        ShadowCheckResult::Mismatch,
    );

    // 2. `check_pending_shadow_with_race`: `pool_taken = true` vs serial
    //    `actual_pool_taken = false` MUST NOT be excused by an unrelated bump.
    let pend_pred = PendingShadowPrediction {
        heap_ptr: 0x52f0000,
        index: slot,
        held: false,
        fast_safe: false,
        pool_taken: true,
        entry_words: [target_va, 0, target_bytes],
        key: [slot, 1],
    };
    assert_eq!(
        check_pending_shadow_with_race(
            &pend_pred,
            [target_va, 0, target_bytes],
            false,
            false,
            race_unrelated,
        ),
        ShadowCheckResult::Mismatch,
    );
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 2);
    assert_eq!(THREAD_RACED.with(|c| c.get()), 0);

    // 3. When serial ACTUALLY observed `Fallback::Moved` on THIS exact slot
    //    (`serial_hit_moved == true`), both comparators classify it as `Raced`.
    let race_exact_moved = ShadowRaceContext {
        slot_range_moved: false,
        serial_hit_moved: true,
        key_died: false,
    };
    assert_eq!(
        check_ordinary_shadow_with_race(
            &ord_pred,
            [target_va, 0, target_bytes],
            Some(pack_meta(SlotTag::DirectPlain, 0)),
            true,
            race_exact_moved,
        ),
        ShadowCheckResult::Raced,
    );
    assert_eq!(
        check_pending_shadow_with_race(
            &pend_pred,
            [target_va, 0, target_bytes],
            false,
            false,
            race_exact_moved,
        ),
        ShadowCheckResult::Raced,
    );
    assert_eq!(THREAD_RACED.with(|c| c.get()), 2);
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 2);
}

#[test]
fn shadow_range_snap_unpacks_high_64bit_guest_va_and_pool_ranges() {
    use crate::backend::metal_pure_slots::PoolRanges;
    use crate::backend::metal_retire::GuestSlots;
    use crate::backend::title_memory;
    use crate::descriptor::SlotMemory;

    let mut pool_ranges = PoolRanges::default();
    let mut guest_slots = GuestSlots::default();

    // Realistic high 64-bit Xbox/GTA VI guest VA where `bytes < va` (previously
    // broken when `guest_slots.range(index)` `(va, bytes)` was mistakenly
    // treated as `(lo, hi)` and `hi.saturating_sub(lo)` evaluated to `0`).
    let guest_slot = 100u32;
    let guest_va = 0x0101_9a47_0000_u64;
    let guest_bytes = 0x1f000u64;
    guest_slots.update(
        guest_slot,
        Some(((guest_va, guest_va + guest_bytes), [guest_slot, 7])),
    );
    assert_eq!(guest_slots.range(guest_slot), Some((guest_va, guest_bytes)));
    assert_eq!(
        guest_slots.bounds(guest_slot),
        Some((guest_va, guest_va + guest_bytes))
    );

    let guest_snap = ShadowRangeSnap::snapshot_ranges(&pool_ranges, &guest_slots, guest_slot)
        .expect("Direct/Guest slot with high 64-bit VA must snapshot Some(...)");
    assert_eq!(guest_snap.va, guest_va);
    assert_eq!(guest_snap.bytes, guest_bytes);
    assert!(!guest_snap.is_pool);
    assert_eq!(guest_snap.mem, SlotMemory::for_range(guest_va, guest_bytes));
    assert!(!guest_snap.has_moved());

    // Bumping provenance on THIS exact guest VA flips `has_moved()` to `true`.
    title_memory::bump_for_test(guest_va as usize, guest_bytes as usize);
    assert!(guest_snap.has_moved());

    // Pool range slot with high 64-bit VA also snapshots accurately.
    let pool_slot = 200u32;
    let pool_va = 0x0201_0800_0000_u64;
    let pool_bytes = 0x4000u64;
    pool_ranges.set(
        pool_slot,
        Some(((pool_va, pool_va + pool_bytes), [pool_slot, 3])),
    );
    let pool_snap = ShadowRangeSnap::snapshot_ranges(&pool_ranges, &guest_slots, pool_slot)
        .expect("Pool slot with high 64-bit VA must snapshot Some(...)");
    assert_eq!(pool_snap.va, pool_va);
    assert_eq!(pool_snap.bytes, pool_bytes);
    assert!(pool_snap.is_pool);
    assert_eq!(pool_snap.mem, SlotMemory::for_pool_range(pool_va, pool_bytes));

    // Unpopulated slot returns `None`.
    assert_eq!(ShadowRangeSnap::snapshot_ranges(&pool_ranges, &guest_slots, 999), None);
}

#[test]
fn pool_move_check_and_shadow_moved_slots_do_not_inherit_unrelated_global_gen() {
    use crate::backend::metal_ordinary_flat_v5::{SlotTag, pack_meta};
    use crate::backend::title_memory;
    use crate::descriptor::SlotMemory;

    THREAD_MISMATCHES.with(|c| c.set(0));
    THREAD_RACED.with(|c| c.set(0));

    let heap_ptr = 0x7100_0000usize;
    let slot = 77u32;
    let target_va = 0x0103_4000_0000_u64;
    let target_bytes = 0x4000u64;
    let unrelated_va = 0x6000_0000_0000usize;

    let gen_before = title_memory::title_memory_generation();
    let mem_before = SlotMemory::for_pool_range(target_va, target_bytes);
    let lean_before = SlotMemory::for_pool_range_lean(target_va, target_bytes);

    // 1. Before any remap: both pool_gpu and lean slow_fallback checks are Stable.
    assert_eq!(
        PoolMoveCheck::check_pool_range(target_va, target_bytes, gen_before, mem_before),
        PoolMoveCheck::Stable,
    );
    assert_eq!(
        PoolMoveCheck::check_pool_range_lean(target_va, target_bytes, gen_before, lean_before),
        PoolMoveCheck::Stable,
    );

    // 2. End-to-end wiring: bump global `TITLE_MEMORY_GEN` on an UNRELATED VA.
    //    `pool_gpu` / `slow_fallback` still see `is_moved() == true` (so they
    //    fall back to the general path as before), BUT `is_range_moved()` MUST
    //    be `false` so `ShadowMovedSlots` / `PendingV2Slot::Moved` NEVER sets
    //    `serial_hit_moved = true` for this untouched slot.
    title_memory::bump_for_test(unrelated_va, 0x1000);
    let check_full = PoolMoveCheck::check_pool_range(target_va, target_bytes, gen_before, mem_before);
    let check_lean = PoolMoveCheck::check_pool_range_lean(target_va, target_bytes, gen_before, lean_before);
    assert_eq!(check_full, PoolMoveCheck::GenOnlyMoved);
    assert_eq!(check_lean, PoolMoveCheck::GenOnlyMoved);
    assert!(check_full.is_moved());
    assert!(!check_full.is_range_moved());
    assert!(check_lean.is_moved());
    assert!(!check_lean.is_range_moved());

    let mut moved_slots = ShadowMovedSlots::default();
    moved_slots.clear_slot(heap_ptr, slot);
    moved_slots.record_outcome(heap_ptr, slot, check_full);
    assert!(
        !moved_slots.contains(heap_ptr, slot),
        "unrelated TITLE_MEMORY_GEN bump must NOT populate ShadowMovedSlots"
    );

    // Wiring through both shadow comparators must report Mismatch, not Raced.
    let ord_pred = OrdinaryShadowPrediction {
        heap_ptr,
        index: slot,
        entry_words: [target_va, 0, target_bytes],
        slot_meta: pack_meta(SlotTag::Pool, 0),
        expects_published: true,
        key: [slot, 1],
        is_fallback: false,
    };
    let race_ord = ShadowRaceContext {
        slot_range_moved: SlotMemory::for_pool_range(target_va, target_bytes) != mem_before,
        serial_hit_moved: moved_slots.contains(heap_ptr, slot),
        key_died: false,
    };
    assert_eq!(
        check_ordinary_shadow_with_race(
            &ord_pred,
            [target_va, 0, target_bytes],
            Some(pack_meta(SlotTag::DirectPlain, 0)),
            true,
            race_ord,
        ),
        ShadowCheckResult::Mismatch,
    );

    let pend_pred = PendingShadowPrediction {
        heap_ptr,
        index: slot,
        held: false,
        fast_safe: false,
        pool_taken: true,
        entry_words: [target_va, 0, target_bytes],
        key: [slot, 1],
    };
    let race_pend = ShadowRaceContext {
        slot_range_moved: SlotMemory::for_pool_range(target_va, target_bytes) != mem_before,
        serial_hit_moved: check_lean.is_range_moved(),
        key_died: false,
    };
    assert_eq!(
        check_pending_shadow_with_race(
            &pend_pred,
            [target_va, 0, target_bytes],
            false,
            false,
            race_pend,
        ),
        ShadowCheckResult::Mismatch,
    );
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 2);
    assert_eq!(THREAD_RACED.with(|c| c.get()), 0);

    // 3. Now bump the ACTUAL target slot's VA range: both checks report
    //    `RangeMoved` (`is_range_moved() == true`) and populate `serial_hit_moved`.
    title_memory::bump_for_test(target_va as usize, target_bytes as usize);
    let check_target = PoolMoveCheck::check_pool_range(target_va, target_bytes, gen_before, mem_before);
    let check_target_lean = PoolMoveCheck::check_pool_range_lean(target_va, target_bytes, gen_before, lean_before);
    assert_eq!(check_target, PoolMoveCheck::RangeMoved);
    assert_eq!(check_target_lean, PoolMoveCheck::RangeMoved);
    assert!(check_target.is_range_moved());
    assert!(check_target_lean.is_range_moved());

    moved_slots.record_outcome(heap_ptr, slot, check_target);
    assert!(moved_slots.contains(heap_ptr, slot));
    assert_eq!(
        check_ordinary_shadow_with_race(
            &ord_pred,
            [target_va, 0, target_bytes],
            Some(pack_meta(SlotTag::DirectPlain, 0)),
            true,
            ShadowRaceContext {
                slot_range_moved: false,
                serial_hit_moved: moved_slots.contains(heap_ptr, slot),
                key_died: false,
            },
        ),
        ShadowCheckResult::Raced,
    );
    assert_eq!(
        check_pending_shadow_with_race(
            &pend_pred,
            [target_va, 0, target_bytes],
            false,
            false,
            ShadowRaceContext {
                slot_range_moved: false,
                serial_hit_moved: check_target_lean.is_range_moved(),
                key_died: false,
            },
        ),
        ShadowCheckResult::Raced,
    );
    assert_eq!(THREAD_RACED.with(|c| c.get()), 2);
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 2);
}

#[test]
fn shadow_moved_slots_clears_earlier_duplicate_when_later_request_succeeds() {
    use crate::backend::metal_ordinary_flat_v5::{SlotTag, pack_meta};

    THREAD_MISMATCHES.with(|c| c.set(0));
    THREAD_RACED.with(|c| c.set(0));

    let heap_ptr = 0x7200_0000usize;
    let dup_slot = 11u32;
    let other_slot = 12u32;
    let mut moved_slots = ShadowMovedSlots::default();

    // First request for `dup_slot` and `other_slot` both hit exact-slot RangeMoved.
    moved_slots.clear_slot(heap_ptr, dup_slot);
    moved_slots.record_outcome(heap_ptr, dup_slot, PoolMoveCheck::RangeMoved);
    moved_slots.clear_slot(heap_ptr, other_slot);
    moved_slots.record_outcome(heap_ptr, other_slot, PoolMoveCheck::RangeMoved);
    assert!(moved_slots.contains(heap_ptr, dup_slot));
    assert!(moved_slots.contains(heap_ptr, other_slot));

    // Later duplicate request for `dup_slot` runs in the same batch and succeeds
    // cleanly (never hits RangeMoved): `clear_slot` at loop top removes the
    // losing earlier duplicate's entry while keeping `other_slot` intact.
    moved_slots.clear_slot(heap_ptr, dup_slot);
    assert!(!moved_slots.contains(heap_ptr, dup_slot));
    assert!(moved_slots.contains(heap_ptr, other_slot));

    // Therefore a mismatch on the winning request for `dup_slot` is NOT excused.
    let pred = OrdinaryShadowPrediction {
        heap_ptr,
        index: dup_slot,
        entry_words: [0x1000, 0, 0x100],
        slot_meta: pack_meta(SlotTag::Pool, 0),
        expects_published: true,
        key: [dup_slot, 1],
        is_fallback: false,
    };
    assert_eq!(
        check_ordinary_shadow_with_race(
            &pred,
            [0x1000, 0, 0x100],
            Some(pack_meta(SlotTag::DirectPlain, 0)),
            true,
            ShadowRaceContext {
                slot_range_moved: false,
                serial_hit_moved: moved_slots.contains(heap_ptr, dup_slot),
                key_died: false,
            },
        ),
        ShadowCheckResult::Mismatch,
    );
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 1);
    assert_eq!(THREAD_RACED.with(|c| c.get()), 0);
}
