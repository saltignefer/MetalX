use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::*;
use crate::backend::metal_ccs_hazards::{
    Dedup, DispatchAccess, HazardFast, HeapKeys, TitleRange, ViewClass, ViewFacts, live_slot_key,
    live_slot_key_with_source,
};
use crate::backend::metal_fast_plan::{OrdinalMemo, PtrMemo};
use crate::backend::metal_lockfree_facts::{REACHED_INLINE, Reached, RecordFacts, SlotFact, SlotFactsTable, record_facts};
use crate::backend::metal_submit_plan::{DeferredSlot, GpuRange, IndirectMemoryRange};

fn slot_fact(gpu_va: u64, metadata: u64, key: Option<[u32; 2]>, gpu_pool: bool) -> SlotFact {
    SlotFact { gpu_va, metadata, key, gpu_pool, is_pool_key: false, is_null_entry: false }
}

/// Deterministic xorshift64* PRNG for randomized differential tests.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn mode_parse_is_opt_in_and_supports_shadow() {
    assert_eq!(parse(None), Mode::Off);
    assert_eq!(parse(Some("")), Mode::Off);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some("false")), Mode::Off);
    assert_eq!(parse(Some("2")), Mode::Off);
    for on in ["1", "on", "ON", "true", " True "] {
        assert_eq!(parse(Some(on)), Mode::On, "{on}");
    }
    for sh in ["shadow", "SHADOW", " shadow "] {
        assert_eq!(parse(Some(sh)), Mode::Shadow, "{sh}");
    }
}

#[test]
fn record_facts_preserves_is_uav_bit() {
    let cache = RecordFacts::new();
    let uav_key = [10, 1];
    let srv_key = [11, 1];
    let tex_uav_key = [12, 1];

    let uav = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x1000, 256), counter: None, texture: None, is_uav: true };
    let srv = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x2000, 128), counter: None, texture: None, is_uav: false };
    let tex_uav = ViewFacts { class: ViewClass::Texture, title: TitleRange::Unknown, counter: None, texture: None, is_uav: true };

    // First read populates cache (locked = true), second read hits lock-free (locked = false).
    let (got1, locked1) = record_facts(&cache, uav_key, true, || true, || Some(uav));
    assert!(locked1);
    assert_eq!(got1, Some(uav));
    let (got2, locked2) = record_facts(&cache, uav_key, true, || true, || panic!("must hit lock-free cache"));
    assert!(!locked2);
    assert_eq!(got2, Some(uav));
    assert!(got2.unwrap().is_uav);

    let (got_srv1, _) = record_facts(&cache, srv_key, true, || true, || Some(srv));
    assert_eq!(got_srv1, Some(srv));
    let (got_srv2, locked_srv) = record_facts(&cache, srv_key, true, || true, || panic!("must hit lock-free cache"));
    assert!(!locked_srv);
    assert_eq!(got_srv2, Some(srv));
    assert!(!got_srv2.unwrap().is_uav);

    let (got_tex1, _) = record_facts(&cache, tex_uav_key, true, || true, || Some(tex_uav));
    assert_eq!(got_tex1, Some(tex_uav));
    let (got_tex2, locked_tex) = record_facts(&cache, tex_uav_key, true, || true, || panic!("must hit lock-free cache"));
    assert!(!locked_tex);
    assert_eq!(got_tex2, Some(tex_uav));
    assert!(got_tex2.unwrap().is_uav);
}

#[test]
fn uav_entries_lockfree_matches_reference_warm_and_cold() {
    let table = SlotFactsTable::new(0x1000, 0xbeef, 64, 64, false);
    let mut records: HashMap<[u32; 2], ViewFacts> = HashMap::new();

    // Populate mixed slots: buffer UAV, buffer SRV, texture UAV, null key, and leave slot 20 cold.
    let k_buf_uav = [1, 1];
    let k_buf_srv = [2, 1];
    let k_tex_uav = [3, 1];
    records.insert(k_buf_uav, ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x10_000, 256), counter: None, texture: None, is_uav: true });
    records.insert(k_buf_srv, ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x20_000, 256), counter: None, texture: None, is_uav: false });
    records.insert(k_tex_uav, ViewFacts { class: ViewClass::Texture, title: TitleRange::Unknown, counter: None, texture: None, is_uav: true });

    table.fill(0, slot_fact(0x4000, 256, Some(k_buf_uav), true));
    table.fill(1, slot_fact(0x5000, 256, Some(k_buf_srv), true));
    table.fill(2, slot_fact(0x6000, 64, Some(k_tex_uav), true));
    table.fill(3, slot_fact(0x7000, 128, None, true));
    table.fill(4, slot_fact(0x7800, 256, Some(k_buf_srv), true));
    table.fill(5, slot_fact(0x8000, 512, Some(k_buf_uav), true));
    table.fill(6, slot_fact(0x9000, 64, Some(k_buf_uav), false)); // wrong gpu_pool

    let deferred = [
        DeferredSlot { heap: 0x1000, index: 0, twin: None, handle: 1 },
        // Duplicate physical slot via twin -> must be skipped
        DeferredSlot { heap: 0x1000, index: 99, twin: Some(0), handle: 1 },
        // Non-UAV deferred -> skipped
        DeferredSlot { heap: 0x1000, index: 1, twin: None, handle: 2 },
    ];
    let heap_slots = [0u32, 1, 2, 3, 4, 5, 99]; // 0 & 1 already seen in deferred; 4 is heap-only SRV; 99 out of bounds

    // Warm path: 0, 2, 5 produce UAV entries in exact order!
    let got = resolve_uav_entries_lockfree(
        &deferred,
        Some(&heap_slots),
        true,
        |s| Some(s.handle == 1),
        |_heap, physical| read_table_slot_lockfree(&table, physical),
        |slot| read_table_slot_lockfree(&table, slot),
        |key| records.get(&key).copied(),
    )
    .expect("all warm slots resolve lock-free");
    assert_eq!(got.as_slice(), &[(0x4000, 256), (0x6000, 64), (0x8000, 512)]);

    // Cold slot (20 never filled) -> returns Err(()) to trigger locked fallback.
    let cold = resolve_uav_entries_lockfree(
        &[],
        Some(&[0, 20]),
        true,
        |_| Some(true),
        |_, _| Ok(None),
        |slot| read_table_slot_lockfree(&table, slot),
        |key| records.get(&key).copied(),
    );
    assert!(cold.is_err(), "cold cell must trigger fallback");

    // Wrong gpu_pool (slot 6) on heap_slots -> returns Err(()) to trigger locked fallback.
    let wrong_pool = resolve_uav_entries_lockfree(
        &[],
        Some(&[6]),
        true,
        |_| Some(true),
        |_, _| Ok(None),
        |slot| read_table_slot_lockfree(&table, slot),
        |key| records.get(&key).copied(),
    );
    assert!(wrong_pool.is_err(), "heap gpu_pool mismatch must trigger fallback");

    // Wrong gpu_pool (slot 6) on deferred_slots -> returns Err(()) to trigger locked fallback.
    let wrong_deferred_pool = resolve_uav_entries_lockfree(
        &[DeferredSlot { heap: 0x1000, index: 6, twin: None, handle: 1 }],
        None,
        true,
        |_| Some(true),
        |_heap, physical| read_table_slot_lockfree(&table, physical),
        |_| Ok(None),
        |key| records.get(&key).copied(),
    );
    assert!(wrong_deferred_pool.is_err(), "deferred gpu_pool mismatch must trigger fallback");
}

#[test]
fn indirect_writes_heap_binding_lockfree_covers_all_cases() {
    let k = [1, 1];
    let fact_ok = slot_fact(0x1_0000, 128, Some(k), true);

    // 1. Valid buffer UAV range
    let vf_ok = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x2_0000, 256), counter: None, texture: None, is_uav: true };
    let res = resolve_indirect_heap_binding_lockfree(Some(fact_ok), true, |_| Some(vf_ok));
    assert_eq!(
        res,
        Ok(Some(Some(IndirectMemoryRange {
            gpu: GpuRange::new(0x1_0000, 128).unwrap(),
            title: Some(GpuRange::new(0x2_0000, 256).unwrap()),
        })))
    );

    // 1b. Typed buffer metadata has upper bits set (bit 63 + tex view offset) -> MUST mask & 0xffff_ffff (kills R03).
    let typed_metadata: u64 = 128 | (5u64 << 32) | (1u64 << 63);
    assert_ne!(typed_metadata, 128);
    let fact_typed = slot_fact(0x1_0000, typed_metadata, Some(k), true);
    let res_typed = resolve_indirect_heap_binding_lockfree(Some(fact_typed), true, |_| Some(vf_ok));
    assert_eq!(
        res_typed,
        Ok(Some(Some(IndirectMemoryRange {
            gpu: GpuRange::new(0x1_0000, 128).unwrap(),
            title: Some(GpuRange::new(0x2_0000, 256).unwrap()),
        }))),
        "metadata upper bits must be masked to lower 32-bit size"
    );

    // 2. NULL descriptor entry -> Ok(Some(None)) (continue)
    let fact_null = SlotFact { gpu_va: 0, metadata: 0, key: None, gpu_pool: true, is_pool_key: false, is_null_entry: true };
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_null), true, |_| None), Ok(Some(None)));

    // 2b. Slot without key (non-NULL) -> MUST return Ok(None), NOT Ok(Some(None)) (kills R01).
    let fact_no_key = slot_fact(0x1_0000, 128, None, true);
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_no_key), true, |_| Some(vf_ok)), Ok(None));

    // 2c. Dead record (`read_record` returns None) -> MUST return Ok(None), NOT Ok(Some(None)) (kills R02).
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_ok), true, |_| None), Ok(None));

    // 2d. Invalid GPU range (size 0 on non-NULL entry) -> MUST return Ok(None), NOT Ok(Some(None)) (kills R13).
    let fact_zero_len = slot_fact(0x1_0000, 0, Some(k), true);
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_zero_len), true, |_| Some(vf_ok)), Ok(None));

    // 3. UAV with counter -> Ok(None) (unknown/non-disjoint)
    let vf_counter = ViewFacts { counter: Some(Some(0x9000)), ..vf_ok };
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_ok), true, |_| Some(vf_counter)), Ok(None));

    // 4. Title range shorter than GPU range -> Ok(None)
    let vf_short = ViewFacts { title: TitleRange::Range(0x2_0000, 64), ..vf_ok };
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_ok), true, |_| Some(vf_short)), Ok(None));

    // 5. Texture / Unknown / Null title -> Ok(None)
    let vf_unk = ViewFacts { class: ViewClass::Texture, title: TitleRange::Unknown, ..vf_ok };
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_ok), true, |_| Some(vf_unk)), Ok(None));
    let vf_null = ViewFacts { class: ViewClass::NoResource, title: TitleRange::Null, ..vf_ok };
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_ok), true, |_| Some(vf_null)), Ok(None));

    // 6. Out-of-bounds slot (None) -> Ok(None)
    assert_eq!(resolve_indirect_heap_binding_lockfree(None, true, |_| Some(vf_ok)), Ok(None));

    // 7. u32::MAX-capped title -> Err(()) fallback
    let vf_max = ViewFacts { title: TitleRange::Range(0x2_0000, u32::MAX as u64), ..vf_ok };
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_ok), true, |_| Some(vf_max)), Err(()));

    // 8. gpu_pool mismatch -> Err(()) fallback
    assert_eq!(resolve_indirect_heap_binding_lockfree(Some(fact_ok), false, |_| Some(vf_ok)), Err(()));
}

#[test]
fn flat_and_ordinal_memo_parity_550_dispatches_and_epoch_bump() {
    thread_local! {
        static EPOCH: Cell<u64> = const { Cell::new(1) };
    }
    EPOCH.with(|e| e.set(1));

    let keys: Vec<u64> = (0..550).collect();
    let mut sorted = PtrMemo::<u64>::with_epoch(true, || EPOCH.with(Cell::get));
    let mut flat = PtrMemo::<u64>::flat_with_epoch(|| EPOCH.with(Cell::get));
    let mut ordinal = OrdinalMemo::<u64>::new(|| EPOCH.with(Cell::get));
    ordinal.prepare(keys.len());

    // First pass: insert all 550 keys in scrambled order (worst case for Sorted)
    let mut order: Vec<usize> = (0..keys.len()).collect();
    let mut rng = Rng(0x1234_5678_9abc_def0);
    for i in (1..order.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        order.swap(i, j);
    }

    for &idx in &order {
        let k = &keys[idx];
        let v_s = *sorted.get_or_insert_with(k, || idx as u64 * 17 + 1);
        let v_f = *flat.get_or_insert_with(k, || idx as u64 * 17 + 1);
        let v_o = *ordinal.get_or_insert_with(idx, || idx as u64 * 17 + 1);
        assert_eq!(v_s, v_f);
        assert_eq!(v_s, v_o);
    }
    assert_eq!((sorted.computed, flat.computed, ordinal.computed), (550, 550, 550));
    assert_eq!((sorted.reused, flat.reused, ordinal.reused), (0, 0, 0));

    // Second pass: all 550 hit
    for (idx, k) in keys.iter().enumerate() {
        assert_eq!(sorted.get(k), flat.get(k));
        assert_eq!(sorted.get(k), ordinal.get(idx));
        let v_s = *sorted.get_or_insert_with(k, || panic!("sorted must hit"));
        let v_f = *flat.get_or_insert_with(k, || panic!("flat must hit"));
        let v_o = *ordinal.get_or_insert_with(idx, || panic!("ordinal must hit"));
        assert_eq!(v_s, v_f);
        assert_eq!(v_s, v_o);
    }
    assert_eq!((sorted.reused, flat.reused, ordinal.reused), (550, 550, 550));

    // Provenance epoch bump -> every memo invalidates immediately and recomputes!
    EPOCH.with(|e| e.set(2));
    for (idx, k) in keys.iter().enumerate() {
        assert!(sorted.get(k).is_none());
        assert!(flat.get(k).is_none(), "flat memo must invalidate on epoch bump");
        assert!(ordinal.get(idx).is_none(), "ordinal memo must invalidate on epoch bump");
        let v_f = *flat.get_or_insert_with(k, || idx as u64 * 17 + 2);
        let v_o = *ordinal.get_or_insert_with(idx, || idx as u64 * 17 + 2);
        assert_eq!(v_f, idx as u64 * 17 + 2);
        assert_eq!(v_o, idx as u64 * 17 + 2);
    }
    assert_eq!((flat.computed, ordinal.computed), (1100, 1100));

    // Drain preserves capacity (zero reallocs on next encoder)
    let flat_room = flat.room();
    let ord_room = ordinal.room();
    let mut drained_flat = 0usize;
    let mut drained_ord = 0usize;
    flat.drain(|_| drained_flat += 1);
    ordinal.drain(|_| drained_ord += 1);
    assert_eq!(drained_flat, 550);
    assert_eq!(drained_ord, 550);
    assert_eq!(flat.room(), flat_room, "flat drain keeps capacity");
    assert_eq!(ordinal.room(), ord_room, "ordinal drain keeps capacity");
    assert!(flat.get(&keys[0]).is_none());

    // Trim caps oversized capacity
    flat.trim(64);
    ordinal.trim(64);
    assert!(flat.room() <= 128);
    assert!(ordinal.room() <= 64);
}

#[test]
fn reached_inline_128_inline_and_overflow_parity() {
    assert_eq!(REACHED_INLINE, 128);

    // 85-slot GTA VI dispatch (sorted & unsorted) stays completely on stack!
    let sorted_85: Vec<u32> = (0..85).map(|i| i * 3).collect();
    let r_sorted = Reached::new(&sorted_85);
    assert!(!r_sorted.spilled(), "85 slots must stay inline");
    for idx in 0..260 {
        let want = sorted_85.iter().filter(|&&s| s == idx).count();
        assert_eq!(r_sorted.count(idx), want);
    }

    // Exact boundary: 128 slots stays inline
    let boundary_128: Vec<u32> = (0..128).map(|i| (i * 7) % 40).collect();
    let r_128 = Reached::new(&boundary_128);
    assert!(!r_128.spilled(), "128 slots must stay inline");
    for idx in 0..45 {
        let want = boundary_128.iter().filter(|&&s| s == idx).count();
        assert_eq!(r_128.count(idx), want);
    }

    // Overflow: 129 slots spills cleanly and still matches linear scan
    let overflow_129: Vec<u32> = (0..129).map(|i| (i * 11) % 37).collect();
    let r_129 = Reached::new(&overflow_129);
    assert!(r_129.spilled(), "129 slots must spill to heap");
    for idx in 0..40 {
        let want = overflow_129.iter().filter(|&&s| s == idx).count();
        assert_eq!(r_129.count(idx), want);
    }
}

#[test]
fn translated_cached_root_layout_matches_uncached() {
    let host = victory_shader::emit::HostShader {
        stage: victory_shader::HwStage::Cs,
        dxil: Vec::new(),
        user_data: vec![
            victory_shader::emit::UserData { index: 0, slot: 0, root: victory_shader::RootType::Constants, dword: 0 },
            victory_shader::emit::UserData { index: 1, slot: 0, root: victory_shader::RootType::Constants, dword: 1 },
        ],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: vec![0, 1, 2],
        root_srvs: vec![0, victory_shader::emit::SLOT_MEMORY, 4],
        root_uavs: vec![1, victory_shader::emit::SLOT_FAULTS, 3],
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        constant_windows: Vec::new(),
    };
    let expected = root_layout(&host);
    let translated = crate::pipeline::Translated {
        host,
        triangle_attributes: false,
        threads: Some([64, 1, 1]),
        used: Vec::new(),
        stores: true,
        image_stores: false,
        #[cfg(windows)]
        depth_images: Default::default(),
        #[cfg(windows)]
        cbv_image_writes: None,
        #[cfg(windows)]
        exact_image_refs: None,
        root_layout: OnceLock::new(),
        msc_bounds: false,
    };

    let first = translated.cached_root_layout();
    assert_eq!(first, expected.as_slice());
    let ptr_first = first.as_ptr();
    for _ in 0..64 {
        let cached = translated.cached_root_layout();
        assert_eq!(cached.as_ptr(), ptr_first);
        assert_eq!(cached, expected.as_slice());
    }
}

/// P1-1: A pure pool slot whose key lives only in `pool_ranges` (`pool_keys = true`)
/// has no key under default `probe_locked(pool_keys = false)`. V3 must match default
/// on both `record_slot_uavs` and `compute_indirect_writes` (warm and cold).
#[test]
fn pure_pool_slot_matches_default_pool_keys_false() {
    let pool_key = [42, 7];
    let gpu_va = 0x5000u64;
    let metadata = 64u64;

    // `live_slot_key_with_source` with `pool_keys = true` tags the key as `is_pool_key = true`,
    // whereas default `pool_keys = false` returns `None`.
    let default_key = live_slot_key(
        gpu_va,
        || true,
        false,
        HeapKeys { texture: || None, gpu: || None, pool: || Some(pool_key), guest: || None },
    );
    assert_eq!(default_key, None);
    let (v3_key, is_pool_key) = live_slot_key_with_source(
        gpu_va,
        || true,
        true,
        HeapKeys { texture: || None, gpu: || None, pool: || Some(pool_key), guest: || None },
    );
    assert_eq!(v3_key, Some(pool_key));
    assert!(is_pool_key);
    let (gpu_src_key, gpu_is_pool) = live_slot_key_with_source(
        gpu_va,
        || true,
        true,
        HeapKeys { texture: || None, gpu: || Some(pool_key), pool: || None, guest: || None },
    );
    assert_eq!(gpu_src_key, Some(pool_key));
    assert!(!gpu_is_pool, "gpu_slots source must not set is_pool_key");
    let (guest_src_key, guest_is_pool) = live_slot_key_with_source(
        gpu_va,
        || true,
        true,
        HeapKeys { texture: || None, gpu: || None, pool: || None, guest: || Some(pool_key) },
    );
    assert_eq!(guest_src_key, Some(pool_key));
    assert!(!guest_is_pool, "guest_slots source must not set is_pool_key");

    // Pack into a real 32-byte `SlotFactCell` in `SlotFactsTable` and verify round-trip.
    let table = SlotFactsTable::new(0x1000, 0xbeef, 8, 8, false);
    let pure_fact = SlotFact {
        gpu_va,
        metadata,
        key: v3_key,
        gpu_pool: true,
        is_pool_key,
        is_null_entry: false,
    };
    table.fill(0, pure_fact);
    assert_eq!(read_table_slot_lockfree(&table, 0), Ok(Some(pure_fact)));

    let uav_view = ViewFacts {
        class: ViewClass::Buffer,
        title: TitleRange::Range(0x20_000, 256),
        counter: None,
        texture: None,
        is_uav: true,
    };

    // Warm `record_slot_uavs`: default skips slot 0 (no key with `pool_keys = false`); V3 must skip too.
    let uav_warm = resolve_uav_entries_lockfree(
        &[],
        Some(&[0]),
        true,
        |_| Some(false),
        |_, _| Ok(None),
        |slot| read_table_slot_lockfree(&table, slot),
        |k| (k == pool_key).then_some(uav_view),
    )
    .expect("warm pure pool slot resolves lock-free");
    assert!(uav_warm.as_slice().is_empty(), "pure pool slot must not be emitted when pool_keys=false");

    // Cold `record_slot_uavs`: slot 1 never filled -> falls back to locked path (`Err(())`).
    let uav_cold = resolve_uav_entries_lockfree(
        &[],
        Some(&[1]),
        true,
        |_| Some(false),
        |_, _| Ok(None),
        |slot| read_table_slot_lockfree(&table, slot),
        |k| (k == pool_key).then_some(uav_view),
    );
    assert!(uav_cold.is_err(), "cold slot must fall back to locked probe");

    // Warm `compute_indirect_writes`: default returns `None` (`view` is `None`); V3 must return `Ok(None)`.
    let ind_warm = resolve_indirect_heap_binding_lockfree(
        read_table_slot_lockfree(&table, 0).unwrap(),
        true,
        |k| (k == pool_key).then_some(uav_view),
    );
    assert_eq!(ind_warm, Ok(None), "pure pool slot must return Ok(None) matching default probe_locked");

    // Cold `compute_indirect_writes`: slot 1 never filled -> `read_table_slot_lockfree` returns `Err(())`.
    assert_eq!(read_table_slot_lockfree(&table, 1), Err(()));
}

/// P2-1: `read_table_slot_lockfree` must bound exact probes by `table.count` (not `table.slots`),
/// matching `MetalBackend::probe_locked_with` and `Facts::view_slot`. Deferred probes use
/// `read_deferred_slot_lockfree` bounded by `table.slots` (including twins).
#[test]
fn read_table_slot_lockfree_respects_count_bound_not_slots() {
    let table = SlotFactsTable::new(0x1000, 0xbeef, 4, 8, false);
    let twin = slot_fact(0x9000, 256, Some([7, 1]), true);
    table.fill(5, twin);

    // Exact probe at index 5 (>= count=4, < slots=8) must return Ok(None).
    let got = read_table_slot_lockfree(&table, 5);
    assert_eq!(got, Ok(None), "index >= table.count must return Ok(None)");

    let uav = ViewFacts {
        class: ViewClass::Buffer,
        title: TitleRange::Range(0x20_000, 256),
        counter: None,
        texture: None,
        is_uav: true,
    };
    assert_eq!(resolve_indirect_heap_binding_lockfree(got.unwrap(), true, |_| Some(uav)), Ok(None));

    // Deferred probe at twin slot 5 (< slots=8) succeeds; past slots (8) returns Ok(None).
    assert_eq!(read_deferred_slot_lockfree(&table, 5), Ok(Some(twin)));
    assert_eq!(read_deferred_slot_lockfree(&table, 8), Ok(None));
}

/// P3: A live `DescriptorEntry::texture(id, 0.0, 0)` has `gpu_va == 0 && metadata == 0`
/// but `texture_view_id != 0`, so it is NOT `DescriptorEntry::NULL` and must return `Ok(None)`.
#[test]
fn texture_entry_with_zero_va_and_metadata_is_not_null() {
    #[cfg(windows)]
    use victory_metal::ir::DescriptorEntry;
    #[cfg(not(windows))]
    use crate::backend::metal_const_window::DescriptorEntry;
    let entry = DescriptorEntry { gpu_va: 0, texture_view_id: 77, metadata: 0 };
    assert_ne!(entry, DescriptorEntry::NULL);
    assert_eq!((entry.gpu_va, entry.metadata), (0, 0));

    let fact = SlotFact {
        gpu_va: entry.gpu_va,
        metadata: entry.metadata,
        key: Some([3, 1]),
        gpu_pool: true,
        is_pool_key: false,
        is_null_entry: entry == DescriptorEntry::NULL,
    };
    let tex = ViewFacts {
        class: ViewClass::Texture,
        title: TitleRange::Unknown,
        counter: None,
        texture: None,
        is_uav: true,
    };
    assert_eq!(
        resolve_indirect_heap_binding_lockfree(Some(fact), true, |_| Some(tex)),
        Ok(None),
        "live texture entry must return Ok(None), not Ok(Some(None))"
    );
}

/// P3 + R16: Explicit `VICTORY_METAL_HAZARD_WAVE_FAST=0`/`off` always overrides V3,
/// and unset + `V3=shadow` resolves `Dedup` to `HazardFast::Shadow` (not `On`).
#[test]
fn hazard_fast_explicit_off_overrides_v3_and_v3_shadow_maps_to_shadow() {
    // Unset or empty is the default `2`: V3 no longer picks the mode from the environment.
    assert_eq!(HazardFast::parse_explicit(None), Some(HazardFast::V2));
    assert_eq!(HazardFast::parse_explicit(Some("")), Some(HazardFast::V2));
    assert_eq!(HazardFast::parse_explicit(Some("   ")), Some(HazardFast::V2));
    assert_eq!(HazardFast::parse_explicit(Some("0")), Some(HazardFast::Off));
    assert_eq!(HazardFast::parse_explicit(Some("off")), Some(HazardFast::Off));
    assert_eq!(HazardFast::parse_explicit(Some("1")), Some(HazardFast::On));

    assert_eq!(Dedup::resolve_mode(Some(HazardFast::Off), Mode::On), HazardFast::Off);
    assert_eq!(Dedup::resolve_mode(Some(HazardFast::Off), Mode::Shadow), HazardFast::Off);
    assert_eq!(Dedup::resolve_mode(None, Mode::Off), HazardFast::Off);
    assert_eq!(Dedup::resolve_mode(None, Mode::On), HazardFast::On);
    assert_eq!(Dedup::resolve_mode(None, Mode::Shadow), HazardFast::Shadow);
    assert_eq!(Dedup::resolve_mode(Some(HazardFast::V2), Mode::On), HazardFast::V2);
}

/// R11 & R12: `cached_by_buffer` must not return a cached table for a different buffer handle,
/// and dropping `EncoderScope` must clear `ENCODER_ACTIVE` and `VIEW_TABLE_CACHE`.
#[test]
fn cached_by_buffer_checks_handle_and_scope_drop_clears_cache() {
    let h1 = 0x7a01_0001_0000_0001u64;
    let h2 = 0x7a01_0001_0000_0002u64;
    lf::register(Arc::new(SlotFactsTable::new(0x7a01_1, h1, 8, 8, false)));
    lf::register(Arc::new(SlotFactsTable::new(0x7a01_2, h2, 8, 8, false)));

    {
        VIEW_TABLE_CACHE.with(|c| c.set(None));
        ENCODER_ACTIVE.with(|a| a.set(true));
        let _scope = EncoderScope { active: true };

        let t1 = cached_by_buffer(h1).expect("table 1 registered");
        assert_eq!(t1.buffer, h1);
        // Must NOT return table 1 when querying handle 2 (kills R11).
        let t2 = cached_by_buffer(h2).expect("table 2 registered");
        assert_eq!(t2.buffer, h2);
        assert_ne!(t1.title, t2.title);
    }
    // Dropping active EncoderScope must clear both thread-local flags (kills R12).
    assert!(!ENCODER_ACTIVE.with(Cell::get), "EncoderScope::drop must clear ENCODER_ACTIVE");
    assert!(VIEW_TABLE_CACHE.with(Cell::get).is_none(), "EncoderScope::drop must clear VIEW_TABLE_CACHE");
}

/// R18 + P3 trim: `FlatTable::drain` must clear slot keys so re-inserting the same key
/// in a subsequent encoder tracks it in `occupied` and drains it cleanly; `trim` without
/// `drain` must also clear `occupied` so subsequent `drain`/`get` never panics.
#[test]
fn flat_memo_drain_clears_keys_and_trim_without_drain_is_safe() {
    let keys: Vec<u64> = (0..128).collect();
    let mut flat = PtrMemo::<u64>::flat_with_epoch(|| 1);

    // Encoder 1: insert keys[0], drain.
    assert_eq!(*flat.get_or_insert_with(&keys[0], || 10), 10);
    let mut drained = 0usize;
    flat.drain(|v| {
        assert_eq!(v, 10);
        drained += 1;
    });
    assert_eq!(drained, 1);

    // Encoder 2: re-insert the same key; if `drain` forgot to clear `slot.0 = 0` (R18),
    // `get_or_insert_with` takes the existing-key branch without pushing to `occupied`,
    // so the second `drain` misses it and `get` still sees the stale value!
    assert_eq!(*flat.get_or_insert_with(&keys[0], || 20), 20);
    let mut drained2 = 0usize;
    flat.drain(|v| {
        assert_eq!(v, 20);
        drained2 += 1;
    });
    assert_eq!(drained2, 1, "re-inserted key after drain must be drained again (R18)");
    assert_eq!(flat.get(&keys[0]), None, "drained key must not remain visible");

    // P3: Calling `trim` without `drain` when shrinking must clear `occupied` too.
    for (i, k) in keys.iter().enumerate() {
        let _ = flat.get_or_insert_with(k, || i as u64);
    }
    flat.trim(8);
    assert_eq!(flat.get(&keys[0]), None);
    let mut drained_after_trim = 0usize;
    flat.drain(|_| drained_after_trim += 1);
    assert_eq!(drained_after_trim, 0);
    assert_eq!(*flat.get_or_insert_with(&keys[0], || 99), 99);
}

#[test]
fn push_from_in_bloom_dedup_matches_linear_scan_1000_randomized_sequences() {
    let mut rng = Rng(0xdead_beef_cafe_babe);
    for seq in 0..1000 {
        let mut linear = DispatchAccess::for_test_mode(HazardFast::Off);
        let mut bloom = DispatchAccess::for_test_mode(HazardFast::On);
        let mut shadow = DispatchAccess::for_test_mode(HazardFast::Shadow);

        let ops = 8 + (rng.below(96) as usize);
        for _ in 0..ops {
            // Small pool of addresses so duplicates and near-collisions happen frequently.
            let gpu_base = 0x10_0000 + rng.below(24) * 0x100;
            let title_base = 0x80_0000 + rng.below(24) * 0x100;
            let len = match rng.below(4) {
                0 => 64,
                1 => 256,
                2 => 4096,
                _ => 0, // BadRange test
            };
            let write = rng.below(2) == 1;
            let indirect = rng.below(4) == 0;
            linear.test_push(gpu_base, len, title_base, len, write, indirect);
            bloom.test_push(gpu_base, len, title_base, len, write, indirect);
            shadow.test_push(gpu_base, len, title_base, len, write, indirect);
        }
        assert!(
            bloom.same_plan_as(&linear),
            "Bloom dedup diverged from linear scan on sequence {seq}"
        );
        assert!(
            shadow.same_plan_as(&linear),
            "Shadow dedup diverged from linear scan on sequence {seq}"
        );
    }
}

/// Focused host microbenchmark measuring 500-dispatch encoder:
/// - `PtrMemo::Sorted` (V2) vs `PtrMemo::Flat` (V3)
/// - `push_from_in` linear scan (V3=0) vs Bloom dedup (V3=1)
/// - `Reached` with `REACHED_INLINE=128` (0 heap spills on 85-slot dispatches)
#[test]
fn v3_host_microbench_500_dispatch_encoder() {
    const DISPATCHES: usize = 500;
    const SLOTS_PER_DISPATCH: usize = 85;
    const ROUNDS: usize = 20;

    let keys: Vec<u64> = (0..DISPATCHES as u64).collect();
    // Reverse order exposes worst-case O(N^2) Vec::insert memmove in Sorted.
    let order: Vec<usize> = (0..DISPATCHES).rev().collect();
    let slots_85: Vec<u32> = (0..SLOTS_PER_DISPATCH as u32).map(|i| i * 2).collect();

    // Baseline (V3=0): PtrMemo::Sorted + linear push_from_in
    let mut sorted = PtrMemo::<DispatchAccess>::pinned(true);
    let t0 = Instant::now();
    for _ in 0..ROUNDS {
        for &idx in &order {
            let k = &keys[idx];
            let _ = sorted.get_or_insert_with(k, || {
                let mut access = DispatchAccess::for_test_mode(HazardFast::Off);
                for &s in &slots_85 {
                    let va = 0x10_0000 + u64::from(s) * 0x100;
                    access.test_push(va, 128, va + 0x80_0000, 128, s % 7 == 0, false);
                }
                access
            });
        }
        for k in &keys {
            let _ = sorted.get(k);
        }
        sorted.drain(|_| {});
    }
    let v0_us = t0.elapsed().as_micros();

    // V3=1: PtrMemo::Flat + Bloom push_from_in + Reached inline (128)
    let mut flat = PtrMemo::<DispatchAccess>::flat_with_epoch(|| 0);
    // Warm one encoder so steady-state Flat memo does 0 allocations.
    for &idx in &order {
        let _ = flat.get_or_insert_with(&keys[idx], || DispatchAccess::for_test_mode(HazardFast::On));
    }
    flat.drain(|_| {});
    let room_before = flat.room();

    let t1 = Instant::now();
    for _ in 0..ROUNDS {
        for &idx in &order {
            let k = &keys[idx];
            let _ = flat.get_or_insert_with(k, || {
                let r = Reached::new(&slots_85);
                debug_assert!(!r.spilled());
                let mut access = DispatchAccess::for_test_mode(HazardFast::On);
                for &s in &slots_85 {
                    let va = 0x10_0000 + u64::from(s) * 0x100;
                    access.test_push(va, 128, va + 0x80_0000, 128, s % 7 == 0, false);
                }
                access
            });
        }
        for k in &keys {
            let _ = flat.get(k);
        }
        flat.drain(|_| {});
    }
    let v3_us = t1.elapsed().as_micros();
    assert_eq!(flat.room(), room_before, "steady-state Flat memo must perform 0 reallocations");

    let speedup = if v3_us > 0 { v0_us as f64 / v3_us as f64 } else { 1.0 };
    eprintln!(
        "[v3-microbench] 500d x {ROUNDS} rounds (85 slots/d): V3=0 {v0_us} us, V3=1 {v3_us} us, speedup={speedup:.2}x, steady_state_memo_allocs=0"
    );
}

#[test]
fn w12_258b_fallback_fill_warms_cold_slot_and_mark_invalidates() {
    let table = SlotFactsTable::new(0x2000, 0xcafe, 32, 32, false);
    let uav_key = [7, 1];
    let uav_vf = ViewFacts {
        class: ViewClass::Buffer,
        title: TitleRange::Range(0x40_000, 256),
        counter: None,
        texture: None,
        is_uav: true,
    };

    // 1. Cold slot misses lock-free probe (triggers record_slot_uavs_fast fallback).
    assert!(read_table_slot_lockfree(&table, 5).is_err());
    assert!(
        resolve_uav_entries_lockfree(
            &[],
            Some(&[5]),
            true,
            |_| Some(true),
            |_, _| Ok(None),
            |slot| read_table_slot_lockfree(&table, slot),
            |k| (k == uav_key).then_some(uav_vf),
        )
        .is_err()
    );

    // 2. Fallback path fills SlotFactsTable while holding HeapsGuard.
    let fact_v1 = slot_fact(0x50_000, 256, Some(uav_key), true);
    table.fill(5, fact_v1);

    // 3. Next probe hits lock-free with zero fallback.
    assert_eq!(read_table_slot_lockfree(&table, 5), Ok(Some(fact_v1)));
    let entries = resolve_uav_entries_lockfree(
        &[],
        Some(&[5]),
        true,
        |_| Some(true),
        |_, _| Ok(None),
        |slot| read_table_slot_lockfree(&table, slot),
        |k| (k == uav_key).then_some(uav_vf),
    )
    .expect("warmed slot must resolve lock-free");
    assert_eq!(entries.as_slice(), &[(0x50_000, 256)]);

    // 4. Subsequent slot write calls table.mark(5) -> immediately invalidates cell (lock-free misses).
    table.mark(5);
    assert!(read_table_slot_lockfree(&table, 5).is_err(), "marked slot must not return stale fact");

    // 5. HeapsGuard drop calls table.close(...) -> refills slot 5 with updated fact, warm again.
    let fact_v2 = slot_fact(0x60_000, 512, Some(uav_key), true);
    table.close(|idx| {
        assert_eq!(idx, 5);
        fact_v2
    });
    let entries2 = resolve_uav_entries_lockfree(
        &[],
        Some(&[5]),
        true,
        |_| Some(true),
        |_, _| Ok(None),
        |slot| read_table_slot_lockfree(&table, slot),
        |k| (k == uav_key).then_some(uav_vf),
    )
    .expect("closed slot must stay warm with new fact");
    assert_eq!(entries2.as_slice(), &[(0x60_000, 512)]);
}
