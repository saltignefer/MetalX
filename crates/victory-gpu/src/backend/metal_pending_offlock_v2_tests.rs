use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Barrier};

use super::*;
use crate::backend::metal_retire::texture_bucket;
use crate::backend::metal_view_same::{GuardEnv, MissReason, ViewGuard};
use crate::descriptor::{SlotMemory, SlotScope};

#[derive(Default)]
struct V2MockEnv {
    buffers: RefCell<HashMap<usize, (usize, u64)>>,
    range_gens: RefCell<HashMap<(u64, u64), SlotMemory>>,
    tex_epochs: RefCell<HashMap<usize, u64>>,
    mapping_ver: Cell<u64>,
    mapping_busy: Cell<bool>,
    race_next_mapping: Cell<bool>,
    aliases_clean: Cell<bool>,
    v2_on: Cell<bool>,
    per_tex_gen: PerTextureGen,
}

impl V2MockEnv {
    fn new(v2_on: bool) -> Self {
        let env = Self {
            per_tex_gen: PerTextureGen::new(),
            ..Self::default()
        };
        env.aliases_clean.set(true);
        env.v2_on.set(v2_on);
        env
    }
}

impl GuardEnv for V2MockEnv {
    type MappingVersion = u64;

    fn buffer_bytes(&self, resource: usize) -> Option<(usize, u64)> {
        self.buffers.borrow().get(&resource).copied()
    }

    fn mapping_version(&self, _at: u64, _len: u64) -> Option<u64> {
        if self.mapping_busy.get() {
            return None;
        }
        let v = self.mapping_ver.get();
        if self.race_next_mapping.replace(false) {
            self.mapping_ver.set(v + 1);
        }
        Some(v)
    }

    fn range_memory(&self, at: u64, len: u64) -> SlotMemory {
        self.range_gens.borrow().get(&(at, len)).copied().unwrap_or(SlotMemory { title: 1, wrappers: 1 })
    }

    fn texture_epoch(&self, bucket: usize) -> u64 {
        self.tex_epochs.borrow().get(&bucket).copied().unwrap_or(1)
    }

    fn aliases_clean(&self) -> bool {
        self.aliases_clean.get()
    }

    fn texture_gen_holds(&self, key: usize, stamp: TexGenStamp) -> bool {
        self.per_tex_gen.holds(key, stamp)
    }

    fn pending_offlock_v2_on(&self) -> bool {
        self.v2_on.get()
    }
}

#[test]
fn mode_parsing_defaults_on_and_accepts_off_and_shadow() {
    assert_eq!(parse(None), Mode::On, "unset is on");
    assert_eq!(parse(Some("")), Mode::On, "empty is on");
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some("2")), Mode::Off);
    assert_eq!(parse(Some("1")), Mode::On);
    assert_eq!(parse(Some(" on ")), Mode::On);
    assert_eq!(parse(Some("shadow")), Mode::Shadow);
    assert_eq!(parse(Some(" shadow ")), Mode::Shadow);
}

#[test]
fn telemetry_format_lists_all_six_fields_in_order() {
    let counts = [11, 2, 7, 19, 0, 0];
    let formatted = format_fields(counts);
    assert_eq!(
        formatted,
        "offlock_staged=11 offlock_raced=2 noop_alias_epoch_elided=7 tex_gen_hits=19 pool_excl_saved=0 mismatches=0"
    );
    let mut batch = BatchCounts::default();
    batch.add(Count::OfflockStaged, 3);
    batch.add(Count::TexGenHits, 5);
    assert_eq!(batch.counts[Count::OfflockStaged as usize], 3);
    assert_eq!(batch.counts[Count::TexGenHits as usize], 5);
}

#[test]
fn offlock_stage_predicate_covers_uncached_dirty_regrow_src_finer_mip_and_skips_format_recreate() {
    // Uncached texture always needs off-lock creation + staging.
    assert!(texture_needs_offlock_stage(false, false, false, false, 0, 0, false));
    // Cached clean GPU-written texture at mip 0 needs no staging.
    assert!(!texture_needs_offlock_stage(true, false, false, false, 0, 0, false));
    // Cached title-filled texture with dirty flag or pending regrow src needs staging.
    assert!(texture_needs_offlock_stage(true, true, true, false, 0, 0, false));
    assert!(texture_needs_offlock_stage(true, true, false, true, 0, 0, false));
    // Cached trimmed texture (alloc_first_mip=2) with view asking for mip 0 or 1 needs regrow.
    assert!(texture_needs_offlock_stage(true, false, false, false, 0, 2, false));
    assert!(texture_needs_offlock_stage(true, true, false, false, 1, 2, false));
    // Cached trimmed texture (alloc_first_mip=2) with view asking for mip 2 or 3 does not.
    assert!(!texture_needs_offlock_stage(true, true, false, false, 2, 2, false));
    assert!(!texture_needs_offlock_stage(true, true, false, false, 3, 2, false));
    // P1-1: Any slot requiring ViewPlan::Recreate MUST skip off-lock staging so it
    // falls through to the locked LateCopy::Defer path (never LateCopy::Now).
    assert!(!texture_needs_offlock_stage(false, true, true, true, 0, 2, true));
    assert!(!texture_needs_offlock_stage(true, true, true, false, 0, 0, true));
    assert!(!texture_needs_offlock_stage(true, false, false, false, 0, 2, true));
}

#[test]
fn offlock_revalidation_detects_every_race_condition() {
    assert_eq!(validate_offlock_pre(false, true, true, true, true), OfflockValidation::Valid);
    // Re-queued in late drain while off-lock.
    assert_eq!(validate_offlock_pre(true, true, true, true, true), OfflockValidation::Raced);
    // Slot descriptor key changed while off-lock.
    assert_eq!(validate_offlock_pre(false, false, true, true, true), OfflockValidation::Raced);
    // Record died while off-lock.
    assert_eq!(validate_offlock_pre(false, true, false, true, true), OfflockValidation::Raced);
    // Backing VA remapped (`texture_remap_seq` moved) while off-lock.
    assert_eq!(validate_offlock_pre(false, true, true, false, true), OfflockValidation::Raced);
    // Per-texture generation moved (evicted/forgotten/regrown) while off-lock.
    assert_eq!(validate_offlock_pre(false, true, true, true, false), OfflockValidation::Raced);
}

#[test]
fn per_texture_gen_isolates_unrelated_textures_even_in_same_hash_bucket_and_invalidates_on_bulk() {
    let env = V2MockEnv::new(true);

    // Find two distinct texture keys A and B that collide in the 4096-entry `texture_bucket`.
    let key_a: usize = 0x1_0000_0040;
    let mut key_b: usize = key_a + 0x10;
    while texture_bucket(key_b) != texture_bucket(key_a) {
        key_b += 0x10;
    }
    let shared_bucket = texture_bucket(key_a);
    assert_eq!(shared_bucket, texture_bucket(key_b));
    assert_ne!(key_a, key_b);

    let alias_x: usize = 0x2_0000_0000;
    let alias_y: usize = 0x2_0001_0000;

    let gen_a = env.per_tex_gen.snapshot(key_a);
    let gen_b = env.per_tex_gen.snapshot(key_b);
    let gen_x = env.per_tex_gen.snapshot(alias_x);
    let gen_y = env.per_tex_gen.snapshot(alias_y);

    let guard_a = ViewGuard::Texture {
        resource_bucket: shared_bucket,
        resource_epoch: 1,
        alias: Some((texture_bucket(alias_x), 1)),
        resource_key: key_a,
        resource_gen: gen_a,
        alias_exact: Some((alias_x, gen_x)),
    };
    let guard_b = ViewGuard::Texture {
        resource_bucket: shared_bucket,
        resource_epoch: 1,
        alias: Some((texture_bucket(alias_y), 1)),
        resource_key: key_b,
        resource_gen: gen_b,
        alias_exact: Some((alias_y, gen_y)),
    };

    assert_eq!(guard_a.holds_detailed(&env), Ok(()));
    assert_eq!(guard_b.holds_detailed(&env), Ok(()));

    // Mutate A + bump shared coarse bucket + dirty global `aliases_clean`:
    // A must be invalidated immediately; unrelated B must stay VALID under V2!
    env.per_tex_gen.bump(key_a);
    env.tex_epochs.borrow_mut().insert(shared_bucket, 2);
    env.aliases_clean.set(false);

    assert_eq!(guard_a.holds_detailed(&env), Err(MissReason::TexEpoch));
    assert_eq!(guard_b.holds_detailed(&env), Ok(()), "unrelated texture B survives A's mutation and bucket collision");

    // Verify legacy path (v2_on=false) would have falsely missed on B due to aliases_clean / bucket collision.
    env.v2_on.set(false);
    assert_eq!(guard_b.holds_detailed(&env), Err(MissReason::AliasesClean));
    env.v2_on.set(true);

    // Mutating alias_y invalidates B immediately.
    env.per_tex_gen.bump(alias_y);
    assert_eq!(guard_b.holds_detailed(&env), Err(MissReason::TexEpoch));

    // Re-snapshot both A and B, then run bulk purge/decommit: BOTH must invalidate immediately!
    let guard_a2 = ViewGuard::Texture {
        resource_bucket: shared_bucket,
        resource_epoch: 2,
        alias: None,
        resource_key: key_a,
        resource_gen: env.per_tex_gen.snapshot(key_a),
        alias_exact: None,
    };
    let guard_b2 = ViewGuard::Texture {
        resource_bucket: shared_bucket,
        resource_epoch: 2,
        alias: None,
        resource_key: key_b,
        resource_gen: env.per_tex_gen.snapshot(key_b),
        alias_exact: None,
    };
    assert_eq!(guard_a2.holds_detailed(&env), Ok(()));
    assert_eq!(guard_b2.holds_detailed(&env), Ok(()));

    env.per_tex_gen.bulk_invalidate();
    assert_eq!(guard_a2.holds_detailed(&env), Err(MissReason::TexEpoch));
    assert_eq!(guard_b2.holds_detailed(&env), Err(MissReason::TexEpoch));
}

#[test]
fn noop_alias_refresh_elides_heap_epoch_only_when_zero_invalidated_and_zero_rewritten() {
    assert!(is_noop_alias_refresh(0, 0));
    assert!(!is_noop_alias_refresh(1, 0));
    assert!(!is_noop_alias_refresh(0, 1));
    assert!(!is_noop_alias_refresh(3, 5));

    // Mode::On elides ONLY when (0, 0).
    assert!(!should_bump_alias_epoch(Mode::On, 0, 0));
    assert!(should_bump_alias_epoch(Mode::On, 1, 0));
    assert!(should_bump_alias_epoch(Mode::On, 0, 1));
    assert!(should_bump_alias_epoch(Mode::On, 2, 4));

    // Mode::Off and Mode::Shadow always bump.
    for mode in [Mode::Off, Mode::Shadow] {
        assert!(should_bump_alias_epoch(mode, 0, 0));
        assert!(should_bump_alias_epoch(mode, 1, 0));
        assert!(should_bump_alias_epoch(mode, 0, 1));
    }
}

#[test]
fn pool_buffer_remains_excluded_in_v2_while_direct_buffer_validates() {
    let env = V2MockEnv::new(true);
    let mem = SlotMemory { title: 11, wrappers: 4 };
    env.range_gens.borrow_mut().insert((0x4000_0000, 0x1000), mem);
    env.buffers.borrow_mut().insert(0x7700, (0x4000_0000, 0x1000));

    // P1-2: BufferPool stays unconditionally excluded in PENDING_OFFLOCK_V2=1.
    let pool_guard = ViewGuard::Buffer {
        check_at: 0x4000_0000,
        check_len: 0x1000,
        memory: mem,
        resource_buf: Some((0x7700, 0x4000_0000, 0x1000)),
        is_pool: true,
    };
    assert_eq!(pool_guard.holds_detailed(&env), Err(MissReason::PoolExcluded));
    assert_eq!(pool_guard.holds_detailed_v2(&env), Err(MissReason::PoolExcluded));

    // Non-pool direct buffer continues to validate cleanly under V2.
    let direct_guard = ViewGuard::Buffer {
        check_at: 0x4000_0000,
        check_len: 0x1000,
        memory: mem,
        resource_buf: Some((0x7700, 0x4000_0000, 0x1000)),
        is_pool: false,
    };
    assert_eq!(direct_guard.holds_detailed(&env), Ok(()));

    env.race_next_mapping.set(true);
    assert_eq!(direct_guard.holds_detailed(&env), Err(MissReason::BufSnapshot));
    assert_eq!(direct_guard.holds_detailed(&env), Ok(()));

    env.range_gens.borrow_mut().insert((0x4000_0000, 0x1000), SlotMemory { title: 12, wrappers: 4 });
    assert_eq!(direct_guard.holds_detailed(&env), Err(MissReason::BufMemory));
}

#[test]
fn per_texture_gen_shard_overflow_triggers_bulk_invalidation() {
    let table = PerTextureGen::new();

    // Capture a stamp for a key in shard 1.
    let mut other_key = 0x10usize;
    while PerTextureGen::shard_idx(other_key) != 1 {
        other_key += 0x10;
    }
    table.bump(other_key);
    let other_stamp = table.snapshot(other_key);
    assert!(table.holds(other_key, other_stamp));
    let bulk_before = other_stamp.bulk;

    // Fill shard 0 to SHARD_CAP distinct keys (must NOT trigger bulk_invalidate yet).
    let mut k = 0usize;
    let mut filled = 0usize;
    while filled < PerTextureGen::SHARD_CAP {
        if PerTextureGen::shard_idx(k) == 0 {
            table.bump(k);
            filled += 1;
        }
        k += 0x10;
    }
    assert!(table.holds(other_key, other_stamp), "reaching SHARD_CAP without overflow must not bulk-invalidate");

    // Insert one more distinct key into shard 0 -> MUST overflow and bulk-invalidate all shards!
    while PerTextureGen::shard_idx(k) != 0 {
        k += 0x10;
    }
    let overflow_key = k;
    let g = table.bump(overflow_key);
    assert!(!table.holds(other_key, other_stamp), "shard overflow must bulk-invalidate stamps in other shards");

    let after = table.snapshot(overflow_key);
    assert_eq!(after.bulk, bulk_before + 2, "bulk_gen must advance by 2 (even -> odd -> even)");
    assert_eq!(after.seq, g, "overflow key must retain its bumped generation after bulk clear");
    assert!(table.holds(overflow_key, after));
}

#[test]
fn per_texture_gen_snapshot_retries_while_bulk_gen_is_odd() {
    let table = Arc::new(PerTextureGen::new());
    let key = 0x5000_0040usize;
    table.bump(key);

    // Put bulk_gen into an odd transitioning state (as during bulk_invalidate).
    table.bulk_gen.store(3, Ordering::SeqCst);
    let finished = Arc::new(AtomicBool::new(false));
    let t_clone = Arc::clone(&table);
    let f_clone = Arc::clone(&finished);
    let handle = std::thread::spawn(move || {
        let stamp = t_clone.snapshot(key);
        f_clone.store(true, Ordering::SeqCst);
        stamp
    });

    // While bulk_gen is odd, snapshot must spin rather than returning an odd bulk stamp.
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert!(!finished.load(Ordering::SeqCst), "snapshot must not complete while bulk_gen is odd");

    // Transition bulk_gen to even (4); snapshot must now complete with bulk == 4.
    table.bulk_gen.store(4, Ordering::SeqCst);
    let stamp = handle.join().unwrap();
    assert_eq!(stamp.bulk, 4);
}

#[test]
fn per_texture_gen_snapshot_second_bulk_read_catches_mid_read_bulk_advance() {
    let table = Arc::new(PerTextureGen::new());
    let key = 0x6000_0080usize;
    let idx = PerTextureGen::shard_idx(key);

    // Hold shard write lock so snapshot() reads b1=2 and then blocks on shard.read().
    let mut guard = table.shards[idx].write().unwrap();
    let t_clone = Arc::clone(&table);
    let handle = std::thread::spawn(move || t_clone.snapshot(key));

    // Give the reader thread time to load b1=2 and block on shard.read().
    std::thread::sleep(std::time::Duration::from_millis(5));
    // Simulate bulk_invalidate + bump completing while reader waited for shard lock.
    guard.clear();
    guard.insert(key, 99);
    table.bulk_gen.store(4, Ordering::SeqCst);
    drop(guard);

    let stamp = handle.join().unwrap();
    assert_eq!(
        stamp,
        TexGenStamp { bulk: 4, seq: 99 },
        "snapshot must re-read bulk_gen after shard read and never return torn (b1=2, seq=99)"
    );
}

#[test]
fn per_texture_gen_holds_second_bulk_read_catches_mid_read_bulk_advance() {
    let table = Arc::new(PerTextureGen::new());
    let key = 0x7000_00c0usize;
    let idx = PerTextureGen::shard_idx(key);

    // Capture stamp (bulk=2, seq=0) for an absent key.
    let stamp = table.snapshot(key);
    assert_eq!(stamp, TexGenStamp { bulk: 2, seq: 0 });

    // Hold shard write lock so holds() passes the first bulk_gen==2 check, then blocks on shard.read().
    let guard = table.shards[idx].write().unwrap();
    let t_clone = Arc::clone(&table);
    let handle = std::thread::spawn(move || t_clone.holds(key, stamp));

    // Give holds() time to pass the first bulk_gen check and block on shard.read().
    std::thread::sleep(std::time::Duration::from_millis(5));
    // Advance bulk_gen while key remains absent (seq still reads 0 == stamp.seq).
    table.bulk_gen.store(4, Ordering::SeqCst);
    drop(guard);

    assert!(
        !handle.join().unwrap(),
        "holds must re-read bulk_gen after shard read and reject stamp after mid-read bulk invalidation"
    );
}

#[test]
fn per_texture_gen_concurrent_bumps_and_bulk_invalidations_never_allow_stale_stamp() {
    let table = Arc::new(PerTextureGen::new());
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();

    for tid in 0..4usize {
        let table = Arc::clone(&table);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for iter in 0..500usize {
                let key = 0x1000_0000 + ((tid * 17 + iter) % 32) * 0x40;
                let before = table.snapshot(key);
                assert_eq!(before.bulk & 1, 0, "snapshot must never observe odd transitioning bulk_gen");
                table.bump(key);
                assert!(!table.holds(key, before), "stamp captured before bump must never hold after bump");
                if iter % 75 == 0 {
                    let s = table.snapshot(key);
                    table.bulk_invalidate();
                    assert!(!table.holds(key, s), "stamp captured before bulk_invalidate must never hold after");
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn per_texture_gen_overlapping_bulk_invalidations_keep_snapshot_waiting() {
    let table = Arc::new(PerTextureGen::new());
    let key = 0usize;
    let last = PerTextureGen::SHARDS - 1;
    assert_ne!(PerTextureGen::shard_idx(key), last);

    // Park the first bulk_invalidate on the last shard, mid-clear.
    let guard = table.shards[last].write().unwrap();
    let spawn_bulk = |table: &Arc<PerTextureGen>| {
        let table = Arc::clone(table);
        std::thread::spawn(move || table.bulk_invalidate())
    };
    let first = spawn_bulk(&table);
    while table.bulk_gen.load(Ordering::SeqCst) == 2 {
        std::hint::spin_loop();
    }
    let second = spawn_bulk(&table);
    std::thread::sleep(std::time::Duration::from_millis(5));

    let finished = Arc::new(AtomicBool::new(false));
    let reader = {
        let table = Arc::clone(&table);
        let finished = Arc::clone(&finished);
        std::thread::spawn(move || {
            let stamp = table.snapshot(key);
            finished.store(true, Ordering::SeqCst);
            stamp
        })
    };
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert!(
        !finished.load(Ordering::SeqCst),
        "snapshot must not complete while an overlapping bulk_invalidate is still clearing shards"
    );

    drop(guard);
    let ends = [first.join().unwrap(), second.join().unwrap()];
    assert!(ends.iter().all(|end| end & 1 == 0), "each bulk_invalidate must return an even bulk_gen: {ends:?}");
    let stamp = reader.join().unwrap();
    assert!(stamp.bulk >= 4 && stamp.bulk & 1 == 0, "snapshot must return a settled bulk_gen: {stamp:?}");
    assert_eq!(table.bulk_gen.load(Ordering::SeqCst), 6);
}

#[test]
fn parity_with_lockfree_facts_and_deferred_ordinary_v3_lined_stamps() {
    use crate::backend::metal_deferred_ordinary_v3::StampPage;
    use crate::backend::metal_lockfree_facts::{CellRead, SlotFact, SlotFactsTable};

    let slots = 64u32;
    let facts = SlotFactsTable::new(0x1000, 0x2000, slots, slots, false);
    let stamps = StampPage::new(slots as usize, true);
    let env = V2MockEnv::new(true);

    // Publish texture slot 5 and direct buffer slot 9 with epoch-sensitive SlotScope::Global
    // lined stamps + facts marks + V2 guards.
    let tex_key_addr: usize = 0x5000_0080;
    let tex_stamp = env.per_tex_gen.snapshot(tex_key_addr);
    let tex_guard = ViewGuard::Texture {
        resource_bucket: texture_bucket(tex_key_addr),
        resource_epoch: 1,
        alias: None,
        resource_key: tex_key_addr,
        resource_gen: tex_stamp,
        alias_exact: None,
    };

    let direct_mem = SlotMemory { title: 5, wrappers: 2 };
    env.range_gens.borrow_mut().insert((0x8000_0000, 0x200), direct_mem);
    let direct_guard = ViewGuard::Buffer {
        check_at: 0x8000_0000,
        check_len: 0x200,
        memory: direct_mem,
        resource_buf: None,
        is_pool: false,
    };

    const LIVE: u32 = 1 << 30;
    let key5 = [5, LIVE | 1];
    let key9 = [9, LIVE | 1];

    // Seed initial facts cells (as on first probe), then simulate boundary writes
    // under LOCKFREE_FACTS=1 + DEFERRED_ORDINARY_V3=1 + PENDING_OFFLOCK_V2=1.
    facts.fill(5, SlotFact { gpu_va: 0, metadata: 0, key: Some([5, LIVE]), gpu_pool: false, is_pool_key: false, is_null_entry: false });
    facts.fill(9, SlotFact { gpu_va: 0x8000_0000, metadata: 0x200, key: Some([9, LIVE]), gpu_pool: false, is_pool_key: false, is_null_entry: false });
    let _ = facts.read(5);
    let _ = facts.read(9);
    facts.mark(5);
    facts.mark(9);
    facts.close(|slot| match slot {
        5 => SlotFact { gpu_va: 0, metadata: 0, key: Some(key5), gpu_pool: false, is_pool_key: false, is_null_entry: false },
        _ => SlotFact { gpu_va: 0x8000_0000, metadata: 0x200, key: Some(key9), gpu_pool: false, is_pool_key: false, is_null_entry: false },
    });
    assert!(matches!(facts.read(5), Some(CellRead::Hit(f)) if f.key == Some(key5)));
    assert!(matches!(facts.read(9), Some(CellRead::Hit(f)) if f.key == Some(key9)));

    // Use real epoch-sensitive SlotScope::Global (NOT SlotScope::Static!).
    stamps[5].publish_scoped(key5, 10, None, SlotScope::Global);
    stamps[9].publish_scoped(key9, 10, None, SlotScope::Global);
    assert!(stamps[5].holds_scoped(key5, || 10));
    assert!(stamps[9].holds_scoped(key9, || 10));
    assert_eq!(tex_guard.holds_detailed(&env), Ok(()));
    assert_eq!(direct_guard.holds_detailed(&env), Ok(()));

    // No-op alias refresh elides epoch bump -> epoch-sensitive Global lined stamps remain valid!
    let mut epoch = 10u64;
    if should_bump_alias_epoch(Mode::On, 0, 0) {
        epoch += 1;
    }
    assert_eq!(epoch, 10);
    assert!(stamps[5].holds_scoped(key5, || epoch));
    assert!(stamps[9].holds_scoped(key9, || epoch));
    assert_eq!(tex_guard.holds_detailed(&env), Ok(()));
    assert_eq!(direct_guard.holds_detailed(&env), Ok(()));

    // Non-empty alias refresh bumps epoch + target texture gen -> epoch-sensitive Global stamps
    // AND texture 5 guard invalidate immediately!
    if should_bump_alias_epoch(Mode::On, 0, 1) {
        epoch += 1;
    }
    assert_eq!(epoch, 11);
    assert!(!stamps[5].holds_scoped(key5, || epoch), "Global lined stamp must invalidate when heap_epoch bumps");
    assert!(!stamps[9].holds_scoped(key9, || epoch), "Global lined stamp must invalidate when heap_epoch bumps");
    env.per_tex_gen.bump(tex_key_addr);
    assert_eq!(tex_guard.holds_detailed(&env), Err(MissReason::TexEpoch));
    assert_eq!(direct_guard.holds_detailed(&env), Ok(()));
}

#[test]
fn w12_260b_mode_on_vs_stage_split_and_alias_elision() {
    assert_eq!(parse(Some("1")), Mode::On);
    assert_eq!(parse(Some("on")), Mode::On);
    assert_eq!(parse(Some("stage")), Mode::Stage);
    assert_eq!(parse(Some("shadow")), Mode::Shadow);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(None), Mode::On);

    // Mode::On enables PerTextureGen + alias elision WITHOUT pending_before_lock.
    assert!(Mode::On.is_active());
    assert!(!Mode::On.stages_offlock());
    assert!(!should_bump_alias_epoch(Mode::On, 0, 0));
    assert!(should_bump_alias_epoch(Mode::On, 1, 0));
    assert!(should_bump_alias_epoch(Mode::On, 0, 1));

    // Mode::Stage opts into pending_before_lock in addition to PerTextureGen + alias elision.
    assert!(Mode::Stage.is_active());
    assert!(Mode::Stage.stages_offlock());
    assert!(!should_bump_alias_epoch(Mode::Stage, 0, 0));
    assert!(should_bump_alias_epoch(Mode::Stage, 1, 0));
    assert!(should_bump_alias_epoch(Mode::Stage, 0, 1));

    // Mode::Off and Mode::Shadow neither activate nor stage off-lock.
    assert!(!Mode::Off.is_active() && !Mode::Off.stages_offlock());
    assert!(!Mode::Shadow.is_active() && !Mode::Shadow.stages_offlock());
    assert!(should_bump_alias_epoch(Mode::Shadow, 0, 0));
}
