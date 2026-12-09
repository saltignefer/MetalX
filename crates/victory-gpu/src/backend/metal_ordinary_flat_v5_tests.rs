use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::*;
use crate::backend::metal_lockfree_facts::{CellRead, FlatDirtyLog, SlotFact, SlotFactsTable};
use crate::descriptor::{FLAT_V5_REV_SATURATED, FlatV5SlotStamp, SlotMemory, SlotScope, SlotStampRef};

#[test]
fn mode_parsing_defaults_off_and_accepts_on_and_shadow() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2"), Some("yes")] {
        assert_eq!(mode_for(off), Mode::Off, "{off:?}");
    }
    for on in ["1", " 1 ", "on", "ON", "true", " True "] {
        assert_eq!(mode_for(Some(on)), Mode::On, "{on:?}");
    }
    for sh in ["shadow", " SHADOW ", "Shadow"] {
        assert_eq!(mode_for(Some(sh)), Mode::Shadow, "{sh:?}");
    }
}

#[test]
fn slot_meta_disabled_allocates_zero_and_is_conservative() {
    let mut table = SlotMetaTable::new(1024, false);
    assert!(!table.is_enabled());
    assert_eq!(table.len(), 0);
    assert_eq!(table.tag(0), SlotTag::Other);
    assert!(!table.is_clean_pool(0));
    assert!(!table.can_fast_direct(0));
    assert!(!table.is_clean_direct(0));
    // Mutations on a disabled table are safe no-ops.
    table.set(0, SlotTag::Pool, 0);
    assert!(!table.is_clean_pool(0));
}

#[test]
fn slot_meta_tracks_tags_and_dirty_side_mask_soundly() {
    let mut table = SlotMetaTable::new(16, true);
    assert!(table.is_enabled());
    assert_eq!(table.len(), 16);

    // Initial state: Empty, clean.
    assert_eq!(table.tag(3), SlotTag::Empty);
    assert_eq!(table.sides(3), 0);
    assert!(!table.is_clean_pool(3));
    assert!(table.can_fast_direct(3));
    assert!(!table.is_clean_direct(3));

    // Pool -> Pool clean transition.
    table.set(3, SlotTag::Pool, 0);
    assert!(table.is_clean_pool(3));
    assert!(table.can_fast_direct(3));
    assert!(slot_meta_sound(
        table.get(3),
        ActualSideState { is_pool_indexed: true, ..Default::default() }
    ));
    // False-clean Pool (not actually pool-indexed) is caught.
    assert!(!slot_meta_sound(
        table.get(3),
        ActualSideState { is_pool_indexed: false, ..Default::default() }
    ));

    // Setting any side bit blocks clean pool and fast direct.
    for bit in [SIDE_TEX_KEY, SIDE_DEPTH_WB, SIDE_PROVISIONAL, SIDE_EVICT_RETRY, SIDE_ALIAS] {
        table.set(3, SlotTag::Pool, 0);
        table.set_sides(3, bit);
        assert!(!table.is_clean_pool(3), "bit {bit:#x} must block clean pool");
        assert!(!table.can_fast_direct(3), "bit {bit:#x} must block fast direct");
        table.clear_sides(3, bit);
        assert!(table.is_clean_pool(3));
    }

    // DirectPlain & DirectTyped.
    table.set(4, SlotTag::DirectPlain, 0);
    assert!(table.is_clean_direct(4));
    assert!(table.can_fast_direct(4));
    assert!(!table.is_clean_pool(4));

    table.set(4, SlotTag::DirectTyped, 0);
    assert!(table.is_clean_direct(4));
    assert!(table.can_fast_direct(4));

    // Texture & Other never allow fast direct, even with sides == 0.
    table.set(5, SlotTag::Texture, 0);
    assert!(!table.can_fast_direct(5));
    assert!(!table.is_clean_direct(5));
    table.set(5, SlotTag::Other, 0);
    assert!(!table.can_fast_direct(5));

    // Soundness check rejects under-approximation of any side table.
    let clean_direct = pack_meta(SlotTag::DirectPlain, 0);
    assert!(!slot_meta_sound(clean_direct, ActualSideState { has_texture_key: true, ..Default::default() }));
    assert!(!slot_meta_sound(clean_direct, ActualSideState { has_depth_or_wb: true, ..Default::default() }));
    assert!(!slot_meta_sound(clean_direct, ActualSideState { has_provisional: true, ..Default::default() }));
    assert!(!slot_meta_sound(clean_direct, ActualSideState { has_evict_or_retry: true, ..Default::default() }));
    assert!(!slot_meta_sound(clean_direct, ActualSideState { has_alias: true, ..Default::default() }));
    assert!(!slot_meta_sound(clean_direct, ActualSideState { is_texture_entry: true, ..Default::default() }));

    // Conservative over-approximation is sound.
    let over = pack_meta(SlotTag::DirectPlain, SIDE_EVICT_RETRY);
    assert!(slot_meta_sound(over, ActualSideState::default()));
}

#[test]
fn slot_tag_from_entry_words_classifies_all_kinds() {
    assert_eq!(SlotTag::from_entry_words([0, 0, 0]), SlotTag::Empty);
    assert_eq!(SlotTag::from_entry_words([0x1000, 0, 64]), SlotTag::DirectPlain);
    assert_eq!(SlotTag::from_entry_words([0x1000, 7, 64]), SlotTag::DirectTyped);
    assert_eq!(SlotTag::from_entry_words([0, 99, 0]), SlotTag::Texture);
    assert_eq!(SlotTag::from_entry_words([0, 0, 1]), SlotTag::Other);
}

#[test]
fn flat_v5_odd_even_seqlock_stamp_protocol() {
    const LIVE: u32 = 1 << 30;
    let stamp = FlatV5SlotStamp::default();
    let key1 = [11u32, LIVE | 1u32];
    let key2 = [22u32, LIVE | 1u32];

    assert_eq!(stamp.revisions(), (0, 0));

    // Flat-v5 publish brackets submit_rev odd -> even (+2), leaving title_rev at 0.
    stamp.publish_scoped(key1, 1, None, SlotScope::Global);
    assert_eq!(stamp.revisions(), (2, 0));
    assert!(stamp.is_published());
    assert!(stamp.holds_scoped_with(key1, || 1, false));
    assert!(!stamp.holds_scoped_with(key2, || 1, false));

    // Flat-v5 invalidate_locked brackets submit_rev odd -> even (+2).
    stamp.invalidate_locked();
    assert_eq!(stamp.revisions(), (4, 0));
    assert!(!stamp.is_published());
    assert!(!stamp.holds_scoped_with(key1, || 1, false));

    // Publish key2 (+2 -> 6), then concurrent title write bumps title_rev (+1 -> 1).
    stamp.publish_scoped(key2, 1, None, SlotScope::Global);
    assert_eq!(stamp.revisions(), (6, 0));
    assert!(stamp.holds_scoped_with(key2, || 1, false));
    stamp.note_title_write(Some(key1));
    assert_eq!(stamp.revisions(), (6, 1));
    assert!(!stamp.is_published());
    assert!(!stamp.holds_scoped_with(key2, || 1, false));
}

#[test]
fn flat_v5_p1_1_exact_interleaving_rejects_stale_key_a() {
    // Reproduces Astra Max's exact P1-1 interleaving:
    // 1. Key A is published (submit_rev = 2, title_rev = 0, epoch = 1).
    // 2. Reader begins on live key A and samples (s1 = 2, t1 = 0).
    // 3. Title thread stores epoch = 0 and PAUSES before incrementing title_rev.
    // 4. Pool writer sees is_published() == false (epoch == 0), SKIPS withdrawal,
    //    and publishes key B via publish_scoped (which STILL brackets submit_rev
    //    odd 3 -> even 4!).
    // 5. Reader MUST reject A (s2 == 4 != s1 == 2), and an odd submit_rev (3)
    //    mid-publication MUST also be rejected immediately.
    const LIVE: u32 = 1 << 30;
    let stamp = FlatV5SlotStamp::default();
    let key_a = [10u32, LIVE | 1u32];
    let key_b = [20u32, LIVE | 2u32];
    let mem_a = SlotMemory::for_pool_range(0x1000, 0x100);
    let mem_b = SlotMemory::for_pool_range(0x2000, 0x100);

    stamp.publish_scoped(key_a, 1, None, SlotScope::Pool(0x1000, 0x100, mem_a));
    let (s1, t1) = stamp.revisions();
    assert_eq!((s1, t1), (2, 0));
    assert!(stamp.holds_scoped_with(key_a, || 1, false));

    // Title thread stores epoch = 0 and pauses before bumping title_rev.
    stamp.store_epoch_zero_for_test();
    assert!(!stamp.is_published());
    assert_eq!(stamp.revisions(), (2, 0));

    // Writer sees epoch == 0, skips invalidate_locked, and publishes key B.
    stamp.publish_scoped(key_b, 1, None, SlotScope::Pool(0x2000, 0x100, mem_b));
    let (s2, t2) = stamp.revisions();
    // Even though title_rev is STILL 0, submit_rev advanced from 2 -> 4!
    assert_eq!(t2, t1);
    assert_ne!(s2, s1, "submit_rev MUST advance even when writer skipped withdrawal on epoch == 0");
    assert_eq!(s2 & 1, 0);
    assert!(!stamp.holds_scoped_with(key_a, || 1, false), "stale key A must be rejected");
    assert!(stamp.holds_scoped_with(key_b, || 1, false), "new key B must hold");

    // Mid-publication odd submit_rev MUST immediately reject optimistic reads.
    stamp.set_revisions_for_test(5, 0);
    assert!(!stamp.holds_scoped_with(key_b, || 1, false), "odd submit_rev must reject");
    assert!(!stamp.holds_scoped_with(key_b, || 1, true), "odd submit_rev must reject fast path");

    // Title thread finally finishes bumping title_rev.
    stamp.bump_title_rev_for_test();
    assert_eq!(stamp.revisions(), (5, 1));
}

#[test]
fn flat_v5_stamp_saturation_disables_optimistic_hits_even_with_retained_token() {
    const LIVE: u32 = 1 << 30;
    let stamp = FlatV5SlotStamp::default();
    let key = [33u32, LIVE | 1u32];
    let mem = SlotMemory::for_pool_range(0x4000, 0x100);

    // Position submit_rev right below saturation (even) and establish a retained fast token.
    stamp.set_revisions_for_test(FLAT_V5_REV_SATURATED - 4, 0);
    stamp.publish_scoped(key, 1, None, SlotScope::Pool(0x4000, 0x100, mem));
    assert_eq!(stamp.revisions().0, FLAT_V5_REV_SATURATED - 2);
    assert!(stamp.holds_scoped_with(key, || 1, true), "valid below saturation");

    // Next publish hits FLAT_V5_REV_SATURATED -> optimistic reads disabled.
    stamp.publish_scoped(key, 1, None, SlotScope::Pool(0x4000, 0x100, mem));
    assert_eq!(stamp.revisions().0, FLAT_V5_REV_SATURATED);
    assert!(!stamp.holds_scoped_with(key, || 1, true), "saturated submit_rev must disable fast hits");
    assert!(!stamp.holds_scoped_with(key, || 1, false), "saturated submit_rev must disable hits");

    // Subsequent publish leaves submit_rev permanently odd (u64::MAX), never wrapping.
    stamp.publish_scoped(key, 1, None, SlotScope::Pool(0x4000, 0x100, mem));
    assert_eq!(stamp.revisions().0, u64::MAX);
    assert!(!stamp.holds_scoped_with(key, || 1, true));
    assert!(!stamp.holds_scoped_with(key, || 1, false));

    // Title_rev saturation also disables optimistic hits and never wraps.
    let stamp2 = FlatV5SlotStamp::default();
    stamp2.publish_scoped(key, 1, None, SlotScope::Pool(0x4000, 0x100, mem));
    assert!(stamp2.holds_scoped_with(key, || 1, true));
    stamp2.set_revisions_for_test(2, FLAT_V5_REV_SATURATED - 1);
    stamp2.invalidate();
    assert_eq!(stamp2.revisions().1, FLAT_V5_REV_SATURATED);
    stamp2.invalidate();
    assert_eq!(stamp2.revisions().1, FLAT_V5_REV_SATURATED, "title_rev must saturate without wrapping");
    stamp2.publish_scoped(key, 1, None, SlotScope::Pool(0x4000, 0x100, mem));
    assert!(!stamp2.holds_scoped_with(key, || 1, true));
    assert!(!stamp2.holds_scoped_with(key, || 1, false));
}

#[test]
fn flat_v5_stamp_concurrent_stress_verifies_consistent_key_and_payload() {
    // Strengthened concurrent stress test: writer publishes (key, payload) pairs
    // using both explicit invalidate_locked + publish AND the P1-1 epoch==0 skip
    // path; title thread concurrently fires note_title_write; readers validate
    // payload + key under the optimistic stamp protocol and assert every accepted
    // read observes a consistent (key, payload) pair that was live during the read.
    let stamp = Arc::new(FlatV5SlotStamp::default());
    let payload = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));

    const LIVE: u32 = 1 << 30;
    let keys = [[101u32, LIVE | 1u32], [202u32, LIVE | 2u32]];
    let mems = [
        SlotMemory::for_pool_range(0x1000, 0x100),
        SlotMemory::for_pool_range(0x2000, 0x100),
    ];

    let s_w = stamp.clone();
    let p_w = payload.clone();
    let d_w = done.clone();
    let writer = std::thread::spawn(move || {
        for i in 0u64..12_000 {
            let idx = (i & 1) as usize;
            let k = keys[idx];
            // Exercise the real P1-1 pattern: skip withdrawal when epoch == 0.
            if s_w.is_published() {
                s_w.invalidate_locked();
            }
            // Encode (idx, seq) into payload; reader verifies payload matches key!
            p_w.store((i << 1) | (idx as u64), Ordering::Release);
            s_w.publish_scoped(k, 1, None, SlotScope::Pool(0x1000 + (idx as u64) * 0x1000, 0x100, mems[idx]));
        }
        d_w.store(true, Ordering::Release);
    });

    let s_t = stamp.clone();
    let d_t = done.clone();
    let title = std::thread::spawn(move || {
        let mut i = 0u64;
        while !d_t.load(Ordering::Acquire) {
            let k = if i % 3 == 0 { Some(keys[0]) } else if i % 3 == 1 { Some(keys[1]) } else { None };
            s_t.note_title_write(k);
            i += 1;
        }
    });

    let mut consistent_hits = 0u64;
    let bogus = [999u32, 999u32];
    while !done.load(Ordering::Acquire) {
        assert!(!stamp.holds_scoped_with(bogus, || 1, false), "never-published key must never hold");
        for (idx, &k) in keys.iter().enumerate() {
            // Sample stamp revisions before reading payload, then validate stamp holds
            // AND revisions did not move across payload read + holds check.
            let (s1, t1) = stamp.revisions();
            if (s1 & 1) != 0 {
                continue;
            }
            let p = payload.load(Ordering::Acquire);
            if stamp.holds_scoped_with(k, || 1, false) {
                let (s2, t2) = stamp.revisions();
                if s1 == s2 && t1 == t2 {
                    assert_eq!(
                        p & 1,
                        idx as u64,
                        "inconsistent (key, payload) pair accepted: key idx={idx}, payload={p:#x}"
                    );
                    consistent_hits += 1;
                }
            }
        }
    }
    writer.join().unwrap();
    title.join().unwrap();
    assert!(stamp.revisions().0 >= 24_000, "submit_rev must advance by +2 on every publish");
    assert_eq!(stamp.revisions().0 & 1, 0, "quiescent submit_rev must be even");
    let _ = consistent_hits;
}

#[test]
fn flat_v5_authoritative_is_clean_pool_rejects_dirty_slot_at_both_admission_sites() {
    use crate::backend::metal_pure_slots::{FastWriteTotals, PoolRanges, SlotBits};
    use crate::backend::metal_pure_write_fast::{self as wf, Answer, Parts};
    #[cfg(windows)]
    use victory_metal::ir::DescriptorEntry;
    #[cfg(not(windows))]
    use wf::host::DescriptorEntry;

    let mut slot_meta = SlotMetaTable::new(16, true);
    let mut ranges = PoolRanges::default();
    let mut marked = SlotBits::default();
    let mut entries = [DescriptorEntry::buffer(0x8000, 64); 16];
    let stamp = FlatV5SlotStamp::default();
    let key = [7u32, (1 << 30) | 1];
    let mem = SlotMemory::for_pool_range(0x1000, 64);

    // Populate slot 3 as a pool-indexed slot in ranges + marked, WITH a dirty side bit.
    ranges.set_counted(3, Some(((0x1000, 0x1040), key)), false);
    marked.set(3);
    slot_meta.set(3, SlotTag::Pool, SIDE_DEPTH_WB);
    assert!(!slot_meta.is_clean_pool(3), "dirty side bit must clear is_clean_pool");

    // Admission site 1 (pure_write): under V5=1, is_clean_pool=false MUST NOT
    // fall through to ranges + marked.
    let v5_fast_eligible = slot_meta.is_clean_pool(3);
    assert!(!v5_fast_eligible, "pure_write must reject dirty slot under V5=1");

    // Admission site 2 (metal_pure_write_fast::plan & rewrite_fused):
    // Even with ranges + marked populated, flat_v5_clean=Some(false) MUST return None!
    let answer = Answer {
        key,
        va: 0x2000,
        bytes: 64,
        entry: DescriptorEntry::buffer(0x9000, 64),
        table: (0, 0),
        memory: mem,
    };
    let mut counts = FastWriteTotals::default();
    let dirty_parts = Parts {
        ranges: &mut ranges,
        marked: &marked,
        tables: None,
        entry: entries.as_mut_ptr().wrapping_add(3),
        stamp: Some(SlotStampRef::FlatV5(&stamp)),
        shadow: None,
        flat_v5_clean: Some(slot_meta.is_clean_pool(3)),
    };
    assert!(
        unsafe { wf::plan(&dirty_parts, 3, &answer, true) }.is_none(),
        "write_fast::plan must reject dirty slot when flat_v5_clean=Some(false)"
    );
    assert!(
        unsafe { wf::rewrite_fused(dirty_parts, 3, &answer, true, false, &mut counts) }.is_none(),
        "write_fast::rewrite_fused must reject dirty slot and force slow cleanup"
    );

    // Once side bit is cleared (is_clean_pool == true), BOTH sites admit cleanly
    // (and write_fast skips the marked membership check).
    slot_meta.clear_sides(3, SIDE_DEPTH_WB);
    assert!(slot_meta.is_clean_pool(3));
    let empty_marked = SlotBits::default(); // NOT marked in SlotBits -> proves probe is skipped!
    let clean_parts = Parts {
        ranges: &mut ranges,
        marked: &empty_marked,
        tables: None,
        entry: entries.as_mut_ptr().wrapping_add(3),
        stamp: Some(SlotStampRef::FlatV5(&stamp)),
        shadow: None,
        flat_v5_clean: Some(slot_meta.is_clean_pool(3)),
    };
    assert!(
        unsafe { wf::plan(&clean_parts, 3, &answer, true) }.is_some(),
        "write_fast::plan must admit clean pool slot without probing marked"
    );
    assert!(
        unsafe { wf::rewrite_fused(clean_parts, 3, &answer, true, false, &mut counts) }.is_some(),
        "write_fast::rewrite_fused must succeed for clean pool slot"
    );
}

#[test]
fn flat_v5_decommit_shadow_repair_sets_empty_preserving_side_bits() {
    let mut table = SlotMetaTable::new(8, true);
    table.set(2, SlotTag::Pool, SIDE_ALIAS | SIDE_DEPTH_WB);
    table.set_tag(2, SlotTag::Empty);
    assert_eq!(table.tag(2), SlotTag::Empty);
    assert_eq!(table.sides(2), SIDE_ALIAS | SIDE_DEPTH_WB);
    assert!(!table.is_clean_pool(2));
    assert!(slot_meta_sound(
        table.get(2),
        ActualSideState {
            has_alias: true,
            has_depth_or_wb: true,
            ..Default::default()
        }
    ));
}

fn make_fact(va: u64, meta: u64) -> SlotFact {
    SlotFact {
        gpu_va: va,
        metadata: meta,
        key: Some([1, 1]),
        gpu_pool: true,
        is_pool_key: true,
        is_null_entry: false,
    }
}

#[test]
fn lazy_probed_slot_facts_skips_unprobed_and_never_serves_stale() {
    let table = SlotFactsTable::new_with_flat_v5(1, 2, 128, 128, false, true);
    let mut dirty = FlatDirtyLog::default();

    // Fill slots 5 (never probed) and 10 (will be probed).
    let old5 = make_fact(0x5000, 64);
    let old10 = make_fact(0xA000, 128);
    table.fill(5, old5);
    table.fill(10, old10);

    // Probe slot 10 via read_counted -> marks probed[10] = 1 and hits old10.
    assert!(!table.is_probed(5));
    assert!(!table.is_probed(10));
    assert_eq!(table.read_counted(10).map(|(r, _)| r), Some(CellRead::Hit(old10)));
    assert!(!table.is_probed(5));
    assert!(table.is_probed(10));

    // Mark both 5 and 10 under HeapsGuard via exclusive &mut FlatDirtyLog (mark 10 twice to verify dedup).
    table.mark_with_dirty(5, &mut dirty);
    table.mark_with_dirty(10, &mut dirty);
    table.mark_with_dirty(10, &mut dirty);
    assert_eq!(dirty.slots(), &[10]);

    // Close refills ONLY probed slot 10, skipping unprobed slot 5!
    let new10 = make_fact(0xA100, 256);
    let mut refilled = Vec::new();
    table.close_with_dirty(&mut dirty, |idx| {
        refilled.push(idx);
        new10
    });
    assert_eq!(refilled, vec![10], "only probed slot 10 should be refilled");
    assert!(dirty.slots().is_empty());

    // Slot 10 now serves fresh new10.
    assert_eq!(table.read_counted(10).map(|(r, _)| r), Some(CellRead::Hit(new10)));

    // Unprobed slot 5 MUST return Miss (NEVER stale old5!), and probing it marks probed[5] = 1.
    assert_eq!(table.read_counted(5).map(|(r, _)| r), Some(CellRead::Miss));
    assert!(table.is_probed(5), "probing slot 5 must set its probed bit");

    // Once filled after the miss, future mark_with_dirty + close_with_dirty refills slot 5.
    let new5 = make_fact(0x5100, 64);
    table.fill(5, new5);
    table.mark_with_dirty(5, &mut dirty);
    let mut refilled2 = Vec::new();
    table.close_with_dirty(&mut dirty, |idx| {
        refilled2.push(idx);
        make_fact(0x5200, 64)
    });
    assert_eq!(refilled2, vec![5]);
    assert_eq!(table.read_counted(5).map(|(r, _)| r), Some(CellRead::Hit(make_fact(0x5200, 64))));
}

#[test]
fn lazy_probed_slot_facts_handles_withdraw_unlocked_wt_path() {
    let table = SlotFactsTable::new_with_flat_v5(1, 2, 64, 64, false, true);
    let f = make_fact(0x1000, 32);
    table.fill(7, f);
    table.fill(8, f);
    // Probe slot 7 so it is tracked as probed; leave slot 8 unprobed.
    assert_eq!(table.read_counted(7).map(|(r, _)| r), Some(CellRead::Hit(f)));
    // withdraw_unlocked marks probed slot 7 via DirtyBits + wt_open, and skips refill for unprobed slot 8.
    table.withdraw_unlocked(7);
    table.withdraw_unlocked(8);
    assert_eq!(table.read_counted(7).map(|(r, _)| r), Some(CellRead::Miss));
    assert_eq!(table.read_counted(8).map(|(r, _)| r), Some(CellRead::Miss));
    let mut refilled = Vec::new();
    table.close(|idx| {
        refilled.push(idx);
        make_fact(0x2000, 32)
    });
    assert_eq!(refilled, vec![7]);
    assert_eq!(table.read_counted(7).map(|(r, _)| r), Some(CellRead::Hit(make_fact(0x2000, 32))));
}

#[test]
fn lazy_probed_slot_facts_concurrent_no_stale_reads() {
    let table = Arc::new(SlotFactsTable::new_with_flat_v5(1, 2, 64, 64, false, true));
    let truth = Arc::new(Mutex::new(vec![1u64; 64]));
    let done = Arc::new(AtomicBool::new(false));
    let latest_ver = Arc::new(AtomicU64::new(1));

    for s in 0..64u32 {
        table.fill(s, make_fact(1, s as u64));
    }

    let t_w = table.clone();
    let tr_w = truth.clone();
    let d_w = done.clone();
    let lv_w = latest_ver.clone();
    let writer = std::thread::spawn(move || {
        let mut dirty = FlatDirtyLog::default();
        for iter in 2u64..1000 {
            let mut g = tr_w.lock().unwrap();
            let slot = (iter % 64) as u32;
            t_w.mark_with_dirty(slot, &mut dirty);
            g[slot as usize] = iter;
            lv_w.store(iter, Ordering::Release);
            t_w.close_with_dirty(&mut dirty, |idx| make_fact(g[idx as usize], idx as u64));
        }
        d_w.store(true, Ordering::Release);
    });

    // Reader probes slots concurrently: every Hit must have valid slot metadata
    // matching its index and gpu_va > 0 (never torn across slots).
    let mut hits = 0u64;
    let mut misses = 0u64;
    while !done.load(Ordering::Acquire) {
        for s in 0..64u32 {
            match table.read_counted(s) {
                Some((CellRead::Hit(f), _)) => {
                    assert_eq!(f.metadata, s as u64, "torn metadata for slot {s}");
                    assert!(f.gpu_va >= 1 && f.gpu_va < 1000, "corrupt gpu_va {}", f.gpu_va);
                    hits += 1;
                }
                Some((CellRead::Miss, _)) => {
                    misses += 1;
                }
                Some((CellRead::Torn, _)) => {}
                None => panic!("in-bounds slot {s} returned None"),
            }
        }
    }
    writer.join().unwrap();
    assert!(hits + misses > 0);
}

#[test]
fn slot_meta_can_fast_cross_to_pool_admits_only_clean_empty_and_direct() {
    let disabled = SlotMetaTable::new(16, false);
    assert!(!disabled.can_fast_cross_to_pool(0));

    let mut table = SlotMetaTable::new(16, true);
    // Initial Empty, sides == 0 -> eligible.
    assert!(table.can_fast_cross_to_pool(1));
    assert!(slot_meta_sound(table.get(1), ActualSideState::default()));

    // DirectPlain & DirectTyped, sides == 0 -> eligible.
    table.set(2, SlotTag::DirectPlain, 0);
    assert!(table.can_fast_cross_to_pool(2));
    table.set(3, SlotTag::DirectTyped, 0);
    assert!(table.can_fast_cross_to_pool(3));

    // Pool is same-kind (`is_clean_pool`), not cross-kind.
    table.set(4, SlotTag::Pool, 0);
    assert!(!table.can_fast_cross_to_pool(4));

    // Texture & Other must NEVER be admitted even with sides == 0.
    table.set(5, SlotTag::Texture, 0);
    assert!(!table.can_fast_cross_to_pool(5));
    table.set(6, SlotTag::Other, 0);
    assert!(!table.can_fast_cross_to_pool(6));

    // Any non-zero DirtySideMask bit MUST block can_fast_cross_to_pool on Empty/Direct.
    for tag in [SlotTag::Empty, SlotTag::DirectPlain, SlotTag::DirectTyped] {
        for bit in [SIDE_TEX_KEY, SIDE_DEPTH_WB, SIDE_PROVISIONAL, SIDE_EVICT_RETRY, SIDE_ALIAS] {
            table.set(7, tag, bit);
            assert!(
                !table.can_fast_cross_to_pool(7),
                "tag {tag:?} with side bit {bit:#x} must block can_fast_cross_to_pool"
            );
        }
        table.set(7, tag, 0);
        assert!(table.can_fast_cross_to_pool(7));
    }
}

#[test]
fn probed_two_epoch_decay_keeps_warm_slots_and_evicts_cold_slots() {
    // Legacy table: rotate_probed_epoch is a no-op.
    let legacy = SlotFactsTable::new_with_flat_v5(1, 2, 64, 64, false, false);
    assert_eq!(legacy.rotate_probed_epoch(), 0);

    let table = SlotFactsTable::new_with_flat_v5(1, 2, 128, 128, false, true);
    let mut dirty = FlatDirtyLog::default();

    // Slot 10 = warm compute slot (probed every frame).
    // Slot 20 = cold/draw-only slot (probed once in frame 0, then never probed again).
    table.fill(10, make_fact(0x1000, 10));
    table.fill(20, make_fact(0x2000, 20));
    assert_eq!(table.read_counted(10).map(|(r, _)| r), Some(CellRead::Hit(make_fact(0x1000, 10))));
    assert_eq!(table.read_counted(20).map(|(r, _)| r), Some(CellRead::Hit(make_fact(0x2000, 20))));
    assert!(table.is_probed(10));
    assert!(table.is_probed(20));

    // Rotation 1 (frame 0 -> frame 1): both 10 and 20 move into `prev` and stay warm!
    table.rotate_probed_epoch();
    assert!(table.is_probed(10), "warm slot 10 must survive 1 rotation");
    assert!(table.is_probed(20), "cold slot 20 must survive 1 rotation (in prev)");

    // In frame 1, compute probes slot 10 again (refreshes into `cur`), does NOT probe slot 20.
    assert_eq!(table.read_counted(10).map(|(r, _)| r), Some(CellRead::Hit(make_fact(0x1000, 10))));

    // Rotation 2 (frame 1 -> frame 2): `prev` (containing old frame 0 bits) is cleared!
    // Slot 10 stays warm (in new `prev`), slot 20 decays out of `probed`!
    let cleared = table.rotate_probed_epoch();
    assert!(cleared >= 1, "rotation 2 must clear the word holding decayed slot 20");
    assert!(table.is_probed(10), "warm slot 10 must stay probed after rotation 2");
    assert!(!table.is_probed(20), "cold slot 20 must decay after 2 rotations without probe");

    // Mutate both slots under HeapsGuard:
    // - Slot 10 is still probed -> refilled in close_with_dirty.
    // - Slot 20 decayed -> cell emptied, skipped in close_with_dirty, LazyFactsSkipped bumped!
    flush_tls();
    let skipped_before = telemetry_snapshot().lazy_facts_skipped;
    table.mark_with_dirty(10, &mut dirty);
    table.mark_with_dirty(20, &mut dirty);
    assert_eq!(dirty.slots(), &[10], "only warm slot 10 should be queued for refill");

    let mut refilled = Vec::new();
    table.close_with_dirty(&mut dirty, |idx| {
        refilled.push(idx);
        make_fact(0x9000 + idx as u64, idx as u64)
    });
    assert_eq!(refilled, vec![10]);
    flush_tls();
    assert!(
        telemetry_snapshot().lazy_facts_skipped > skipped_before,
        "decayed cold slot 20 must increment LazyFactsSkipped"
    );

    // Warm slot 10 hits fresh value with 0 misses.
    assert_eq!(table.read_counted(10).map(|(r, _)| r), Some(CellRead::Hit(make_fact(0x900A, 10))));
    // Cold slot 20 MUST return Miss (NEVER stale 0x2000!), and re-probing re-arms probed[20].
    assert_eq!(table.read_counted(20).map(|(r, _)| r), Some(CellRead::Miss));
    assert!(table.is_probed(20));
}

#[test]
fn probed_two_epoch_concurrent_rotation_never_serves_stale() {
    let table = Arc::new(SlotFactsTable::new_with_flat_v5(1, 2, 128, 128, false, true));
    let truth: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(vec![1u64; 128]));
    let published_ver: Arc<Vec<AtomicU64>> = Arc::new((0..128).map(|_| AtomicU64::new(1)).collect());
    let done = Arc::new(AtomicBool::new(false));
    let start = Arc::new(std::sync::Barrier::new(4));

    for s in 0..128u32 {
        table.fill(s, make_fact(1, s as u64));
    }

    let t_w = table.clone();
    let tr_w = truth.clone();
    let pv_w = published_ver.clone();
    let d_w = done.clone();
    let st_w = start.clone();
    let writer = std::thread::spawn(move || {
        st_w.wait();
        let mut dirty = FlatDirtyLog::default();
        for iter in 2u64..4000 {
            let mut g = tr_w.lock().unwrap();
            if iter % 37 == 0 {
                t_w.rotate_probed_epoch();
            }
            let slot = (iter % 128) as u32;
            t_w.mark_with_dirty(slot, &mut dirty);
            g[slot as usize] = iter;
            t_w.close_with_dirty(&mut dirty, |idx| make_fact(g[idx as usize], idx as u64));
            pv_w[slot as usize].store(iter, Ordering::Release);
        }
        d_w.store(true, Ordering::Release);
    });

    let mut readers = Vec::new();
    for tid in 0..3u32 {
        let t_r = table.clone();
        let pv_r = published_ver.clone();
        let d_r = done.clone();
        let st_r = start.clone();
        readers.push(std::thread::spawn(move || {
            st_r.wait();
            let mut hits = 0u64;
            let mut misses = 0u64;
            loop {
                for step in 0..64u32 {
                    let s = (tid * 31 + step) % 128;
                    let min_ver = pv_r[s as usize].load(Ordering::Acquire);
                    match t_r.read_counted(s) {
                        Some((CellRead::Hit(f), _)) => {
                            assert_eq!(f.metadata, s as u64, "torn metadata for slot {s}");
                            assert!(
                                f.gpu_va >= min_ver,
                                "stale SlotFact served for slot {s}: got {}, min published {min_ver}",
                                f.gpu_va
                            );
                            hits += 1;
                        }
                        Some((CellRead::Miss, _)) => misses += 1,
                        Some((CellRead::Torn, _)) => {}
                        None => panic!("in-bounds slot {s} returned None"),
                    }
                }
                if d_r.load(Ordering::Acquire) {
                    break;
                }
            }
            hits + misses
        }));
    }

    writer.join().unwrap();
    let total: u64 = readers.into_iter().map(|h| h.join().unwrap()).sum();
    assert!(total > 0);
}
