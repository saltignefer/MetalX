use super::*;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::Arc;

#[test]
fn mode_defaults_off_and_parses_values() {
    assert_eq!(parse_mode(None), Mode::Off);
    assert_eq!(parse_mode(Some("")), Mode::Off);
    assert_eq!(parse_mode(Some("0")), Mode::Off);
    assert_eq!(parse_mode(Some("off")), Mode::Off);
    assert_eq!(parse_mode(Some("1")), Mode::On);
    assert_eq!(parse_mode(Some("on")), Mode::On);
    assert_eq!(parse_mode(Some(" ON ")), Mode::On);
    assert_eq!(parse_mode(Some("shadow")), Mode::Shadow);
    assert_eq!(parse_mode(Some("SHADOW")), Mode::Shadow);
}

#[test]
fn epoch_slot_table_handles_over_1m_slots_with_zero_overflow() {
    let mut table = EpochSlotTable::default();
    // P3-6: lazy allocation — 0 bytes allocated before first begin().
    assert_eq!(table.capacity(), 0);
    assert_eq!(table.position(0x1000, 0), None);
    table.begin(64);
    assert_eq!(table.capacity(), EPOCH_TABLE_INITIAL_CAP);

    let mut expected: HashMap<(usize, u32), usize> = HashMap::new();
    let slots = [
        (0x1000usize, 0u32),
        (0x1000, 1_048_576),
        (0x1000, 1_224_702),
        (0x1000, 1_245_183),
        (0x1000, (1 << 24) - 1),
        (0x2000, 1_224_702),
        (0x1000, 1_224_702), // dup
        // P3-7: 2-heap key packing collision check: (h1, a) vs (h0, a | (1 << 16))
        // catches a consistent `<< 16` shift mutation in BOTH claim() and position().
        (0x2000, 42),
        (0x1000, 42 | (1 << 16)),
        (0x2000, 42), // dup of (h1, 42)
    ];
    let mut writes = 0usize;
    for &(heap, at) in &slots {
        let (idx, hit) = table.claim(heap, at, writes);
        let ref_entry = expected.get(&(heap, at)).copied();
        match ref_entry {
            Some(prev) => {
                assert!(hit);
                assert_eq!(idx, prev);
            }
            None => {
                assert!(!hit);
                assert_eq!(idx, writes);
                expected.insert((heap, at), writes);
                writes += 1;
            }
        }
    }
    assert_eq!(table.overflow_len(), 0);
    for (&(heap, at), &pos) in &expected {
        assert_eq!(table.position(heap, at), Some(pos));
    }
    assert_ne!(
        table.position(0x2000, 42),
        table.position(0x1000, 42 | (1 << 16)),
        "distinct (heap, slot) pairs must not collide in packed key"
    );
    assert_eq!(table.position(0x1000, 999_999), None);
    assert_eq!(table.position(0x3000, 1_224_702), None);
}

#[test]
fn epoch_slot_table_claim_before_begin_works_without_epoch_zero_hang() {
    let mut table = EpochSlotTable::default();
    assert_eq!(table.claim(0x1000, 7, 0), (0, false));
    assert_eq!(table.claim(0x1000, 7, 1), (0, true));
    assert_eq!(table.position(0x1000, 7), Some(0));
}

#[test]
fn epoch_slot_table_wraparound_clears_stale_entries() {
    let mut table = EpochSlotTable::default();
    // Force epoch == 1 directly so the stale stamp matches the post-wrap epoch (1).
    table.force_epoch_for_test(u32::MAX);
    table.begin(8); // wraps to epoch == 1
    assert_eq!(table.claim(1, 42, 0), (0, false));
    assert_eq!(table.position(1, 42), Some(0));

    // Advance to u32::MAX so the next begin() wraps back to epoch == 1.
    // The stale entry from epoch == 1 MUST be cleared.
    table.force_epoch_for_test(u32::MAX);
    table.begin(8);
    assert_eq!(table.position(1, 42), None);
    assert_eq!(table.claim(1, 42, 7), (7, false));
    assert_eq!(table.position(1, 42), Some(7));
}

#[test]
fn epoch_slot_table_auto_grows_for_large_batches_and_preserves_parity() {
    let mut table = EpochSlotTable::default();
    // Simulate a 12,000-write boundary starting from small hint=0 so mid-batch grow triggers.
    table.begin(0);
    let mut expected: HashMap<(usize, u32), usize> = HashMap::new();
    let mut writes = 0usize;
    for i in 0..12_000u32 {
        let heap = if i % 7 == 0 { 0xAAAA } else { 0xBBBB };
        let at = (i * 113) % 1_245_184;
        let (idx, hit) = table.claim(heap, at, writes);
        if let Some(&prev) = expected.get(&(heap, at)) {
            assert!(hit, "expected dedup hit at i={i}");
            assert_eq!(idx, prev);
        } else {
            assert!(!hit, "expected fresh claim at i={i}");
            assert_eq!(idx, writes);
            expected.insert((heap, at), writes);
            writes += 1;
        }
    }
    assert_eq!(table.overflow_len(), 0);
    for (&(heap, at), &pos) in &expected {
        assert_eq!(table.position(heap, at), Some(pos));
    }
    let grown_len = table.large_len_for_test();
    assert!(grown_len >= 16_384);

    // Next large boundary with small hint=64 stays in large_entries via prev_occupied.
    table.begin(64);
    assert_eq!(table.large_len_for_test(), grown_len);
    for i in 0..5_000u32 {
        let (idx, hit) = table.claim(0xAAAA, i * 3, i as usize);
        assert!(!hit);
        assert_eq!(idx, i as usize);
    }
    assert_eq!(table.large_len_for_test(), grown_len);

    // 128+ consecutive small boundaries drop back to small_entries, then a subsequent
    // large boundary with small hint=64 reuses existing large_entries without shrinking it!
    for _ in 0..129 {
        table.begin(64);
        assert_eq!(table.claim(0xAAAA, 1, 0), (0, false));
    }
    table.begin(64); // now in small_entries
    for i in 0..5_000u32 {
        let (idx, hit) = table.claim(0xBBBB, i * 5, i as usize);
        assert!(!hit);
        assert_eq!(idx, i as usize);
    }
    assert_eq!(
        table.large_len_for_test(),
        grown_len,
        "grow() from small_entries must reuse existing large_entries without shrinking"
    );
    for i in 0..5_000u32 {
        assert_eq!(table.position(0xBBBB, i * 5), Some(i as usize));
    }
}

#[test]
fn epoch_slot_table_overflow_fallback_past_16m() {
    let mut table = EpochSlotTable::default();
    table.begin(8);
    assert_eq!(table.claim(7, EPOCH_TABLE_MAX_SLOT, 0), (0, false));
    assert_eq!(table.claim(7, EPOCH_TABLE_MAX_SLOT, 1), (0, true));
    assert_eq!(table.position(7, EPOCH_TABLE_MAX_SLOT), Some(0));
    assert_eq!(table.overflow_len(), 1);
    table.begin(8);
    assert_eq!(table.position(7, EPOCH_TABLE_MAX_SLOT), None);
    assert_eq!(table.overflow_len(), 0);
}

#[test]
fn pso_l1_cache_checks_full_key_equality_on_collision_and_epoch() {
    let mut cache: PsoL1Cache<GraphicsPsoL1Key, Arc<u32>> = PsoL1Cache::new();
    let k1 = GraphicsPsoL1Key {
        pipeline_ptr: 0x1000,
        strides: [0; 32],
        colors: [1, 0, 0, 0, 0, 0, 0, 0],
        depth: 40,
        stencil: 0,
        rects: false,
        masked: false,
        blend_hash: 0,
        ds_hash: 0,
    };
    let k2 = GraphicsPsoL1Key {
        pipeline_ptr: 0x2000,
        ..k1
    };
    let k3 = GraphicsPsoL1Key {
        pipeline_ptr: 0x3000,
        ..k1
    };
    let v1 = Arc::new(101u32);
    let v2 = Arc::new(202u32);
    let v3 = Arc::new(303u32);

    // Force exact same hash so k1 and k2 map to the exact same slot!
    let forced_hash = 0x1234_5678_9ABC_DEF0u64;
    cache.insert(1, forced_hash, k1, Arc::clone(&v1));
    assert_eq!(cache.get(1, forced_hash, &k1).map(|v| **v), Some(101));
    // Hash collision with different key MUST miss!
    assert!(cache.get(1, forced_hash, &k2).is_none());
    // Stale epoch MUST miss!
    assert!(cache.get(2, forced_hash, &k1).is_none());
    assert_eq!(Arc::strong_count(&v1), 2);

    // P3-9: inserting at a new epoch in a DIFFERENT slot must evict stale epoch Arcs!
    let other_hash = forced_hash ^ 0x5555_5555_5555_5555;
    cache.insert(2, other_hash, k3, Arc::clone(&v3));
    assert_eq!(
        Arc::strong_count(&v1),
        1,
        "stale-epoch Arc must be dropped when epoch advances"
    );
    assert_eq!(cache.get(2, other_hash, &k3).map(|v| **v), Some(303));

    // Overwriting slot replaces entry cleanly.
    cache.insert(2, forced_hash, k2, Arc::clone(&v2));
    assert_eq!(cache.get(2, forced_hash, &k2).map(|v| **v), Some(202));
    assert!(cache.get(2, forced_hash, &k1).is_none());
}

#[test]
fn small_inline_map_and_set_spill_seamlessly_past_8() {
    type SimpleHash = BuildHasherDefault<std::collections::hash_map::DefaultHasher>;
    let mut map: SmallInlineMap<u32, SimpleHash> = SmallInlineMap::new();
    let mut set: SmallInlineSet<u32, SimpleHash> = SmallInlineSet::new();

    for i in 0..DEPTH_INLINE_CAP as u32 {
        assert_eq!(map.get(&i), None);
        map.insert(i, i as usize * 10);
        assert_eq!(map.get(&i), Some(i as usize * 10));
        assert!(!map.is_spilled());

        assert!(set.insert(i));
        assert!(!set.insert(i));
        assert!(!set.is_spilled());
    }

    // 9th unique key triggers spill while preserving all 8 prior entries.
    let ninth = DEPTH_INLINE_CAP as u32;
    map.insert(ninth, 999);
    assert!(map.is_spilled());
    assert!(set.insert(ninth));
    assert!(!set.insert(ninth));
    assert!(set.is_spilled());

    for i in 0..=ninth {
        let expected = if i == ninth { 999 } else { i as usize * 10 };
        assert_eq!(map.get(&i), Some(expected));
        assert!(!set.insert(i));
    }

    // Clear resets back to inline mode.
    map.clear();
    set.clear();
    assert!(!map.is_spilled());
    assert!(!set.is_spilled());
    assert_eq!(map.get(&0), None);
    assert!(set.insert(0));
}

#[test]
fn pre_dedup_deferred_slots_matches_boundary_slots_last_writer_wins() {
    use super::super::metal_submit_plan::{BoundarySlots, DeferredSlot};

    // 1. Small slice (<= 8): linear scan path, twins vs ordinary slots, multiple heaps.
    let small_orig = vec![
        DeferredSlot { heap: 0x100, index: 5, handle: 10, twin: None },
        DeferredSlot { heap: 0x100, index: 5, handle: 11, twin: Some(500) },
        DeferredSlot { heap: 0x200, index: 5, handle: 20, twin: None },
        DeferredSlot { heap: 0x100, index: 5, handle: 30, twin: None },
        DeferredSlot { heap: 0x100, index: 5, handle: 31, twin: Some(500) },
    ];
    let mut small_dedup = small_orig.clone();
    let dropped_small = pre_dedup_deferred_slots(&mut small_dedup);
    assert_eq!(dropped_small, 2);
    assert_eq!(small_dedup.len(), 3);
    let mut ref_plan = BoundarySlots::default();
    ref_plan.fill_groups_with([small_orig.as_slice()], false);
    let mut fast_plan = BoundarySlots::default();
    fast_plan.fill_groups_with([small_dedup.as_slice()], false);
    assert_eq!(fast_plan.writes, ref_plan.writes);

    // 2. Large slice (> 8): 64-entry stack direct-mapped table with forced hash collisions
    //    and twin vs ordinary slot separation.
    let mut large_orig = Vec::new();
    for i in 0..96u32 {
        let heap = if i % 3 == 0 { 0x1000 } else { 0x2000 };
        let index = i % 16;
        let twin = if i % 5 == 0 { Some(1000 + (i % 8)) } else { None };
        large_orig.push(DeferredSlot {
            heap,
            index,
            handle: u64::from(i) * 16 + 1,
            twin,
        });
    }
    let mut large_dedup = large_orig.clone();
    let dropped_large = pre_dedup_deferred_slots(&mut large_dedup);
    assert!(dropped_large > 0, "expected duplicates collapsed in >8 slice");
    assert_eq!(large_dedup.len() + dropped_large, large_orig.len());

    ref_plan.fill_groups_with([large_orig.as_slice()], false);
    fast_plan.fill_groups_with([large_dedup.as_slice()], false);
    assert_eq!(
        fast_plan.writes, ref_plan.writes,
        "pre_dedup_deferred_slots must preserve exact BoundarySlots writes and order"
    );
}
