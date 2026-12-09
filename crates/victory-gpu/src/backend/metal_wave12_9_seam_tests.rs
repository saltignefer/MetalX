//! Wave 12.9 joint integration test (Seam E): exercises all four CPU runtime levers
//! (`VICTORY_METAL_LOCKFREE_HEAP_WT`, `VICTORY_METAL_LOCKFREE_FACTS`,
//! `VICTORY_METAL_DEFERRED_ORDINARY_V3`, `VICTORY_METAL_COMPUTE_ENCODE_V2`)
//! simultaneously across concurrent slot publication/invalidation, lock-free fact probes
//! with `DispatchAccess::checkpoint`/`rewind`, and compute-encoder `SoleCache` +
//! `PtrMemo` provenance invalidation.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::metal_ccs_hazards::{DispatchAccess, WaveDecision, decision_after_unrelated_read, sole_store};
use super::metal_compute_encode_v2::{SoleCache, SoleKey};
use super::metal_deferred_ordinary_v3::StampPage;
use super::metal_fast_plan::PtrMemo;
use super::metal_lockfree_facts::{CellRead, SlotFact, SlotFactsTable};
use super::metal_lockfree_heap_wt::{Answer, Gate, Held, Verdict, WtTable, carry, kept};
use crate::descriptor::{SlotMemory, SlotScope};

#[test]
fn wave12_9_all_four_cpu_levers_joint_parity_and_provenance() {
    const SLOTS: u32 = 64;
    const VA_BASE: u64 = 0x1_0000_0000;
    const GPU_BASE: u64 = 0x2_0000_0000;
    // A generation of a kind: live whatever records the other tests make (`descriptor::record_is_live`).
    const LIVE: u32 = 1 << 30;

    // Shared heap model guarded by a mutex (mirrors `MetalHeaps` + `HeapsGuard`).
    struct SimHeap {
        keys: Vec<[u32; 2]>,
        gpu_vas: Vec<u64>,
        ranges: Vec<(u64, u64)>,
    }

    let heap = Arc::new(Mutex::new(SimHeap {
        keys: (0..SLOTS).map(|i| [i + 1, LIVE | 1]).collect(),
        gpu_vas: (0..SLOTS).map(|i| GPU_BASE + u64::from(i) * 0x1000).collect(),
        ranges: (0..SLOTS).map(|i| (VA_BASE + u64::from(i) * 0x1000, 0x1000)).collect(),
    }));

    // 1. DEFERRED_ORDINARY_V3: Lined stamp page (128-byte aligned slots) vs Packed oracle.
    let lined_stamps = Arc::new(StampPage::new(SLOTS as usize, true));
    let packed_oracle = Arc::new(StampPage::new(SLOTS as usize, false));

    // 2. LOCKFREE_FACTS + 3. LOCKFREE_HEAP_WT tables and gate.
    let facts = Arc::new(SlotFactsTable::new(0x1000, 0x2000, SLOTS, SLOTS, false));
    let wt = Arc::new(WtTable::new(SLOTS));
    let gate = Arc::new(Gate::new());

    // Initial locked fill of all slots into SlotFacts, WtTable, and both stamp pages.
    {
        let h = heap.lock().unwrap();
        for i in 0..SLOTS {
            let idx = i as usize;
            let fact = SlotFact {
                gpu_va: h.gpu_vas[idx],
                metadata: 0x1000,
                key: Some(h.keys[idx]),
                gpu_pool: true,
                is_pool_key: false,
                is_null_entry: false,
            };
            facts.fill(i, fact);
            wt.mark(i);
            let mem = SlotMemory::for_pool_range(h.ranges[idx].0, h.ranges[idx].1);
            let scope = SlotScope::Pool(h.ranges[idx].0, h.ranges[idx].1, mem);
            lined_stamps[idx].publish_scoped(h.keys[idx], 1, None, scope);
            packed_oracle[idx].publish_scoped(h.keys[idx], 1, None, scope);
        }
        wt.close(|i| {
            let idx = i as usize;
            Held {
                entry: [h.gpu_vas[idx], 0, 0x1000],
                range: Some((h.ranges[idx].0, h.ranges[idx].0 + h.ranges[idx].1)),
                key: Some(h.keys[idx]),
                pool_marked: true,
                table: Some((0x5000, i)),
            }
        });
        for slot in 0..SLOTS {
            let _ = facts.read_counted(slot);
        }
    }

    // Concurrent phase:
    // - Title worker carries updates through `Gate` + `WtTable::carry`, publishing into
    //   `StampPage::Lined` and withdrawing from `SlotFacts` on miss.
    // - Submit thread takes `Mutex`, closes `Gate`, drains `WtTable`, updates `SlotFacts`,
    //   and opens `Gate`, while probing `SlotFacts::read_counted` with `DispatchAccess::checkpoint`/`rewind`.
    let stop = Arc::new(AtomicBool::new(false));
    let carried_ok = Arc::new(AtomicUsize::new(0));

    std::thread::scope(|scope| {
        let heap_t = Arc::clone(&heap);
        let lined_t = Arc::clone(&lined_stamps);
        let packed_t = Arc::clone(&packed_oracle);
        let facts_t = Arc::clone(&facts);
        let wt_t = Arc::clone(&wt);
        let gate_t = Arc::clone(&gate);
        let stop_t = Arc::clone(&stop);
        let carried_t = Arc::clone(&carried_ok);

        scope.spawn(move || {
            let mut generation = 2u32;
            while !stop_t.load(Ordering::Relaxed) {
                if gate_t.enter() {
                    for slot in 0..8u32 {
                        if gate_t.closing() {
                            break;
                        }
                        let new_key = [slot + 1, LIVE | (generation & 0xffff)];
                        let va = VA_BASE + u64::from(slot) * 0x1000;
                        let gpu_va = GPU_BASE + u64::from(slot) * 0x1000;
                        let answer = Answer {
                            key: new_key,
                            entry: [gpu_va, 0, 0x1000],
                            va,
                            bytes: 0x1000,
                            table: (0x5000, slot),
                            sampled: false,
                        };
                        let mem = SlotMemory::for_pool_range(va, 0x1000);
                        let res = carry(
                            &wt_t,
                            slot,
                            &answer,
                            || true,
                            || {
                                let scope = SlotScope::Pool(va, 0x1000, mem);
                                lined_t[slot as usize].invalidate();
                                lined_t[slot as usize].publish_scoped(new_key, 1, None, scope);
                                packed_t[slot as usize].invalidate();
                                packed_t[slot as usize].publish_scoped(new_key, 1, None, scope);
                            },
                            || facts_t.withdraw_unlocked(slot),
                        );
                        if res == Verdict::Carried {
                            carried_t.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    gate_t.exit();
                }
                generation = generation.wrapping_add(1).max(2);
                std::thread::yield_now();
            }
            let _ = heap_t;
        });

        // Submit thread: 40 rounds of HeapsGuard-equivalent drain/close + lock-free probe + rewind.
        while carried_ok.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        let (mut rewound, mut drained) = (0u32, 0u32);
        for round in 0..40u32 {
            // Lock-free probe + DispatchAccess checkpoint/rewind outside heaps lock.
            let mut access = sole_store((GPU_BASE + 0x9000, 64), (VA_BASE + 0x9000, 64), |_, _| true);
            let mark = access.checkpoint();
            let mut missed = false;
            for slot in 0..8u32 {
                match facts.read_counted(slot) {
                    Some((CellRead::Hit(fact), _)) => {
                        assert_eq!(fact.gpu_va, GPU_BASE + u64::from(slot) * 0x1000);
                        assert!(fact.gpu_pool);
                    }
                    _ => {
                        access.require_sole_backing(true, |_, _| false);
                        missed = true;
                        break;
                    }
                }
            }
            if missed {
                rewound += 1;
                assert!(access.unknown());
                access.rewind(mark);
                // Rewound state must match a fresh DispatchAccess with only the pre-probe store.
                let oracle = sole_store((GPU_BASE + 0x9000, 64), (VA_BASE + 0x9000, 64), |_, _| true);
                assert_eq!(format!("{access:?}"), format!("{oracle:?}"));
                assert!(!access.unknown());
                oracle.recycle();
            }
            access.recycle();

            // Locked hold: close gate, drain carried slots, refill facts & wt, open gate.
            {
                let mut h = heap.lock().unwrap();
                let _ = gate.close();
                wt.drain(|slot, cell| {
                    drained += 1;
                    let idx = slot as usize;
                    let real = kept(Held {
                        entry: [h.gpu_vas[idx], 0, 0x1000],
                        range: Some((h.ranges[idx].0, h.ranges[idx].0 + h.ranges[idx].1)),
                        key: Some(h.keys[idx]),
                        pool_marked: true,
                        table: Some((0x5000, slot)),
                    });
                    assert_eq!(Held { key: real.key, ..cell }, real, "carried cell must match heap");
                    if let Some(key) = cell.key {
                        h.keys[idx] = key;
                        facts.mark(slot);
                    }
                });
                // Also test explicit locked mutation of slot 10 every round.
                let s = 10usize;
                h.keys[s] = [11, LIVE | (round + 100)];
                let scope = SlotScope::Pool(h.ranges[s].0, h.ranges[s].1, SlotMemory::for_pool_range(h.ranges[s].0, h.ranges[s].1));
                for page in [&lined_stamps, &packed_oracle] {
                    page[s].invalidate();
                    page[s].publish_scoped(h.keys[s], 1, None, scope);
                }
                facts.mark(s as u32);
                wt.mark(s as u32);
                facts.close(|slot| {
                    let idx = slot as usize;
                    SlotFact {
                        gpu_va: h.gpu_vas[idx],
                        metadata: 0x1000,
                        key: Some(h.keys[idx]),
                        gpu_pool: true,
                        is_pool_key: false,
                        is_null_entry: false,
                    }
                });
                wt.close(|slot| {
                    let idx = slot as usize;
                    Held {
                        entry: [h.gpu_vas[idx], 0, 0x1000],
                        range: Some((h.ranges[idx].0, h.ranges[idx].0 + h.ranges[idx].1)),
                        key: Some(h.keys[idx]),
                        pool_marked: true,
                        table: Some((0x5000, slot)),
                    }
                });
                gate.open();
            }
        }
        stop.store(true, Ordering::Relaxed);
        assert!(rewound >= 1 && drained >= 1, "rewound {rewound} drained {drained}");
    });
    assert!(carried_ok.load(Ordering::Relaxed) >= 1);

    // The last hold: what the worker carried after round 39 is drained and its facts refilled.
    {
        let mut h = heap.lock().unwrap();
        let _ = gate.close();
        wt.drain(|slot, cell| {
            if let Some(key) = cell.key {
                h.keys[slot as usize] = key;
                facts.mark(slot);
            }
        });
        facts.close(|slot| SlotFact {
            gpu_va: h.gpu_vas[slot as usize],
            metadata: 0x1000,
            key: Some(h.keys[slot as usize]),
            gpu_pool: true,
            is_pool_key: false,
            is_null_entry: false,
        });
        gate.open();
        for slot in 0..SLOTS {
            assert_eq!(
                facts.read_counted(slot).map(|(read, _)| read),
                Some(CellRead::Hit(SlotFact {
                    gpu_va: h.gpu_vas[slot as usize],
                    metadata: 0x1000,
                    key: Some(h.keys[slot as usize]),
                    gpu_pool: true,
                    is_pool_key: false,
                    is_null_entry: false,
                })),
                "slot {slot}"
            );
        }
    }

    // After worker stops, both stamp pages hold every slot for the record the heap names.
    {
        let h = heap.lock().unwrap();
        for i in 0..SLOTS as usize {
            let k = h.keys[i];
            let (va, len) = h.ranges[i];
            let lined_holds = lined_stamps[i].holds(k, 1, || SlotMemory::for_pool_range(va, len));
            let packed_holds = packed_oracle[i].holds(k, 1, || SlotMemory::for_pool_range(va, len));
            assert!(lined_holds && packed_holds, "slot {i}: lined {lined_holds} packed {packed_holds}");
        }
    }

    // 4. COMPUTE_ENCODE_V2: SoleCache + PtrMemo + provenance bump invalidation.
    let mut sole_cache = SoleCache::default();
    // The test's own provenance: `title_memory::tests` move the process's epoch and rely on it
    // standing still (`EPOCH_MOVERS`), so this test neither reads nor bumps it.
    static EPOCH: AtomicU64 = AtomicU64::new(1);
    fn provenance_epoch() -> u64 {
        EPOCH.load(Ordering::Acquire)
    }
    let mut memo: PtrMemo<DispatchAccess> = PtrMemo::with_epoch(true, provenance_epoch);
    let key: SoleKey = [GPU_BASE, GPU_BASE + 0x1000, VA_BASE, VA_BASE + 0x1000];
    let dispatch_token = 0xDEAD_BEEFu64;

    let epoch_before = provenance_epoch();
    assert_eq!(sole_cache.get(&key, epoch_before), None);
    sole_cache.insert(key, true, epoch_before);
    assert_eq!(sole_cache.get(&key, epoch_before), Some(true));

    let cached_store = memo.get_or_insert_with(&dispatch_token, || {
        sole_store((GPU_BASE, 0x1000), (VA_BASE, 0x1000), |_, _| {
            sole_cache.get(&key, epoch_before).unwrap_or(false)
        })
    });
    assert_eq!(decision_after_unrelated_read(cached_store), WaveDecision::Concurrent);
    assert!(memo.get(&dispatch_token).is_some());

    // Provenance bump (simulates concurrent stable-span / title-memory change during encode).
    EPOCH.fetch_add(1, Ordering::AcqRel);
    let epoch_after = provenance_epoch();
    assert_ne!(epoch_after, epoch_before);

    // Neither SoleCache nor PtrMemo may return stale entries from `epoch_before`.
    assert_eq!(sole_cache.get(&key, epoch_after), None, "SoleCache must invalidate on provenance bump");
    assert!(memo.get(&dispatch_token).is_none(), "PtrMemo must invalidate on provenance bump");

    // Recompute under `epoch_after` with sole=false (e.g., aliased after remap): must force Barrier.
    sole_cache.insert(key, false, epoch_after);
    let fresh_store = memo.get_or_insert_with(&dispatch_token, || {
        sole_store((GPU_BASE, 0x1000), (VA_BASE, 0x1000), |_, _| {
            sole_cache.get(&key, epoch_after).unwrap()
        })
    });
    assert_eq!(decision_after_unrelated_read(fresh_store), WaveDecision::Barrier);
    memo.drain(DispatchAccess::recycle);
}

#[test]
fn wave_12_10a_multi_lever_smoke_and_interop() {
    use super::{
        metal_cb_coalesce_v3, metal_compute_encode_v3,
        metal_deferred_ordinary_v3::{self, StampPage},
        metal_depth_uav_scope, metal_lockfree_facts::{CellRead, SlotFact, SlotFactsTable},
        metal_ordinary_fast_v4::{self, FastDirectSideTables, TypedMirror, fast_direct_eligible},
        metal_pending_offlock_v2::{self, is_noop_alias_refresh, should_bump_alias_epoch},
    };

    // 4 of the 5 Wave 12.10a pure-runtime levers default to Off when unset;
    // PENDING_OFFLOCK_V2 is on by default (`0` turns it off).
    assert_eq!(metal_compute_encode_v3::mode(), metal_compute_encode_v3::Mode::Off);
    assert_eq!(metal_ordinary_fast_v4::mode(), metal_ordinary_fast_v4::Mode::Off);
    assert_eq!(metal_pending_offlock_v2::parse(None), metal_pending_offlock_v2::Mode::On);
    assert_eq!(metal_cb_coalesce_v3::mode(), metal_cb_coalesce_v3::Mode::Off);
    assert_eq!(metal_depth_uav_scope::mode(), metal_depth_uav_scope::Mode::Off);

    // Side-table / state interop across LOCKFREE_FACTS + DEFERRED_ORDINARY_V3 +
    // COMPUTE_ENCODE_V2 + COMPUTE_ENCODE_V3 + ORDINARY_FAST_V4 + PENDING_OFFLOCK_V2.
    let _stamp_page = StampPage::new(8, metal_deferred_ordinary_v3::Mode::On == metal_deferred_ordinary_v3::Mode::On);
    let table = SlotFactsTable::new(0x1000, 0x2000, 8, 8, false);
    let mut flat_memo: PtrMemo<u64> = PtrMemo::flat_with_epoch(|| 1);
    let mut typed_mirror = TypedMirror::default();
    typed_mirror.sync(1, 0);

    // ORDINARY_FAST_V4 fast_direct_eligible + LOCKFREE_FACTS fill/mark/close with V3 flags.
    let old_words = [0u64, 0, 0];
    let new_words = [0x4000_0000u64, 0, 0x1000];
    assert!(fast_direct_eligible(old_words, new_words, &FastDirectSideTables::default()));
    table.fill(0, SlotFact {
        gpu_va: old_words[0],
        metadata: old_words[2],
        key: None,
        gpu_pool: false,
        is_pool_key: false,
        is_null_entry: true,
    });
    let _ = table.read_counted(0);
    table.mark(0);
    table.close(|_| SlotFact {
        gpu_va: new_words[0],
        metadata: new_words[2],
        key: Some([1, 0x8000_0001]),
        gpu_pool: false,
        is_pool_key: false,
        is_null_entry: false,
    });
    assert!(matches!(table.read_counted(0), Some((CellRead::Hit(f), _)) if f.gpu_va == new_words[0] && !f.is_pool_key && !f.is_null_entry));

    // COMPUTE_ENCODE_V3 flat PtrMemo insert + drain.
    let token = 0xCAFEu64;
    assert_eq!(*flat_memo.get_or_insert_with(&token, || 42), 42);
    let mut drained = 0usize;
    flat_memo.drain(|v| {
        assert_eq!(v, 42);
        drained += 1;
    });
    assert_eq!(drained, 1);

    // PENDING_OFFLOCK_V2 alias epoch elision predicate.
    assert!(is_noop_alias_refresh(0, 0));
    assert!(!should_bump_alias_epoch(metal_pending_offlock_v2::Mode::On, 0, 0));
    assert!(should_bump_alias_epoch(metal_pending_offlock_v2::Mode::On, 0, 1));
}
