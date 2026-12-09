//! Behavior-only characterization and AAA-scale contract tests for `metal.rs`
//! (Stage 1 of the MetalRS Arena clean-slate modular rewrite).
//!
//! Every test asserts **observable behavioral contracts** across the host-testable
//! subsystems backing `metal.rs` — never private internal field names that a clean
//! modular rewrite may rename:
//! 1. Eviction generation monotonicity (`typed_evict_gen` + `TypedMirror` + `revalidate_pre_resolved`
//!    visibility across threads, plus cache liveness/recovery after churn).
//! 2. Heap range overlap, pinning, and eviction boundary semantics (AAA-scale `> 128 MiB`
//!    fragmented allocations and `> 5,000` range churn updates across 12 simulated frames/flights,
//!    plus VRAM ceiling admission & boundary reclaim liveness).
//! 3. Descriptor & slot-fact seqlock / deferred-sync contract (`SlotFactsTable` Legacy & FlatV5
//!    and `title_memory::BenchTitleMemory` wait-free seqlock: zero torn reads, zero missed
//!    invalidations on remap/evict, sound `SlotMetaTable` & `fast_direct_eligible` gating).
//! 4. Archive prefix & shader cache-key isolation (every active lever produces a distinct
//!    cache key / archive stem; default OFF matches baseline; shard byte preserved).
//! 5. Command-buffer / flight retirement ordering (`Retirement`, `RemapRetirement`, `FlightQueue`:
//!    resources stay parked until the GPU completion fence advances, FIFO reclamation order,
//!    and refused commits drop payloads strictly unlocked).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use crate::descriptor::SlotMemory;

use super::metal_archive_files::{
    archive_file_name, archive_prefix, compute_archive_prefix, mesh_tg_cap_prefix, native_fcmp_prefix,
    render_save_due, tg_cap_prefix,
};
use super::metal_direct_msl_agx_fp16_sat;
use super::metal_direct_msl_agx_uniform;
use super::metal_direct_msl_agx_vec_ballot;
use super::metal_direct_msl_bounds_v2;
use super::metal_direct_msl_bounds_v3;
use super::metal_direct_msl_cache;
use super::metal_direct_msl_fast_bounds;
use super::metal_direct_msl_lean;
use super::metal_direct_msl_ps_forms;
use super::metal_direct_msl_ps_opt;
use super::metal_direct_msl_remat_v3;
use super::metal_direct_msl_tex_read;
use super::metal_direct_msl_typed_buf_cse;
use super::metal_flight_queue::FlightQueue;
use super::metal_lockfree_facts::{CellRead, FlatDirtyLog, SlotFact, SlotFactsTable};
use super::metal_ordinary_fast_v4::{
    EntryWords, FastDirectSideTables, PreResolvedMeta, RevalidateResult, TypedMirror, WindowEpochs,
    fast_direct_eligible, revalidate_pre_resolved,
};
use super::metal_ordinary_flat_v5::{
    ActualSideState, SIDE_ALIAS, SIDE_DEPTH_WB, SIDE_EVICT_RETRY, SIDE_PROVISIONAL, SIDE_TEX_KEY,
    SlotMetaTable, SlotTag, slot_meta_sound,
};
use super::metal_retire::{
    GuestSlots, IntervalIndex, ReclaimPass, Refusal, RemapRetirement, TextureMap, ViewCache, admit,
    evict_typed, over_total_after_release, ranges_overlap, reclaim_at_boundary, reuse_candidates,
    texture_total_limit,
};
use super::metal_slotranges_resolve_fast::{BenchSlotRanges, Mode as ResolveMode};
use super::title_memory::{BenchRecentResolution, BenchTitleMemory, BenchTitleRange};

// ============================================================================
// 1. Eviction generation monotonicity & view invalidation visibility
// ============================================================================

/// Reader iterations every concurrent contract test waits for before its
/// writer stops, and the writer rounds it always runs.
const TARGET_READER_ITERS: u64 = 16;
const MIN_WRITER_ROUNDS: u64 = 40;
/// Safety net only: a run that cannot reach `TARGET_READER_ITERS` fails here
/// instead of hanging.
const PROGRESS_DEADLINE: Duration = Duration::from_secs(10);

/// Runs `round` (from 1) until every counter in `progress` reached
/// `TARGET_READER_ITERS` and at least `min_rounds` rounds ran, yielding the
/// CPU between rounds so readers progress on a single CPU (`taskset -c 0`).
/// Returns the number of rounds run.
fn run_writer_until_readers_progress(progress: &[AtomicU64], min_rounds: u64, mut round: impl FnMut(u64)) -> u64 {
    let start = std::time::Instant::now();
    let mut rounds = 0u64;
    loop {
        let readers_done = progress.iter().all(|p| p.load(Ordering::Acquire) >= TARGET_READER_ITERS);
        if readers_done && rounds >= min_rounds {
            return rounds;
        }
        assert!(
            start.elapsed() < PROGRESS_DEADLINE,
            "readers made {:?} iterations after {rounds} writer rounds in {PROGRESS_DEADLINE:?}",
            progress.iter().map(|p| p.load(Ordering::Acquire)).collect::<Vec<_>>(),
        );
        rounds += 1;
        round(rounds);
        std::thread::yield_now();
    }
}

type TypedMap = HashMap<(u64, u64, u32), EntryWords>;

/// The `evict_typed_locked` protocol: remove overlapping entries and, if any
/// went, bump the eviction generation (`Release`) before unlocking.
fn evict_and_bump(map: &Mutex<TypedMap>, generation: &AtomicU64, ranges: &[(u64, u64)]) -> Vec<EntryWords> {
    let mut map = map.lock().unwrap();
    let removed = evict_typed(&mut map, ranges);
    if !removed.is_empty() {
        generation.fetch_add(1, Ordering::Release);
    }
    removed
}

/// Contract: `evict_typed` removes exactly the `(gpu_va, bytes, format)` entries
/// overlapping an evicted range and leaves every other entry intact; bumping
/// `typed_evict_gen` (`Release`) before unlocking guarantees `TypedMirror`
/// readers never serve an entry the map no longer holds — while the cache
/// still recovers its hit rate once eviction churn subsides (liveness).
#[test]
fn contract_evict_gen_monotonic_visibility_and_recovery_across_threads() {
    const BACKEND_ID: usize = 0x51A9_0001;
    const SLOTS: u64 = 16;
    const STRIDE: u64 = 0x10_0000; // 1 MiB per slot
    const BASE: u64 = 0x1_0000_0000;
    const READERS: usize = 2;
    let slot_va = |slot: u64| BASE + slot * STRIDE;
    let key_of = move |slot: u64| (slot_va(slot), 4096u64, 28u32);

    let typed_map: Arc<Mutex<TypedMap>> = Arc::new(Mutex::new(HashMap::new()));
    let typed_evict_gen = Arc::new(AtomicU64::new(1));
    {
        let mut map = typed_map.lock().unwrap();
        for i in 0..SLOTS {
            map.insert(key_of(i), [slot_va(i), 1000 + i, 1]);
        }
    }

    // Deterministic phase: a mirror filled at generation `g` must miss every
    // entry once an eviction replaced it, which only the generation bump makes
    // visible to the mirror.
    {
        let gen_before = typed_evict_gen.load(Ordering::Acquire);
        let mut mirror = TypedMirror::with_cap(64);
        let old = typed_map.lock().unwrap()[&key_of(0)];
        assert!(mirror.insert(BACKEND_ID, gen_before, gen_before, key_of(0), old));
        let removed = evict_and_bump(&typed_map, &typed_evict_gen, &[(slot_va(0), STRIDE)]);
        assert_eq!(removed, vec![old]);
        typed_map.lock().unwrap().insert(key_of(0), [slot_va(0), 1000, 2]);
        let gen_now = typed_evict_gen.load(Ordering::Acquire);
        assert!(gen_now > gen_before, "an eviction must advance typed_evict_gen");
        assert_eq!(mirror.get(BACKEND_ID, gen_now, key_of(0)), None, "mirror served an evicted entry");
    }

    let done = Arc::new(AtomicBool::new(false));
    let progress: Arc<[AtomicU64; READERS]> = Arc::new([const { AtomicU64::new(0) }; READERS]);
    let start_barrier = Arc::new(Barrier::new(READERS + 1));

    // Readers follow Acquire(gen_before) -> lookup -> Acquire(gen_after) -> insert, and
    // check every mirror hit against the map under its lock: if the generation is
    // still the one the hit was served at, the map must hold that very entry.
    let mut readers = Vec::new();
    for reader_id in 0..READERS {
        let map = Arc::clone(&typed_map);
        let evict_gen = Arc::clone(&typed_evict_gen);
        let done = Arc::clone(&done);
        let progress = Arc::clone(&progress);
        let barrier = Arc::clone(&start_barrier);
        readers.push(std::thread::spawn(move || {
            let mut mirror = TypedMirror::with_cap(64);
            let mut lookups = 0u64;
            barrier.wait();
            while !done.load(Ordering::Acquire) {
                let slot = (lookups + reader_id as u64) % SLOTS;
                let key = key_of(slot);
                let gen_before = evict_gen.load(Ordering::Acquire);
                if let Some(entry) = mirror.get(BACKEND_ID, gen_before, key) {
                    assert_eq!(entry[0], key.0);
                    let map = map.lock().unwrap();
                    if evict_gen.load(Ordering::Acquire) == gen_before {
                        assert_eq!(map.get(&key), Some(&entry), "mirror hit on a replaced entry at gen {gen_before}");
                    }
                } else {
                    let locked_entry = map.lock().unwrap().get(&key).copied();
                    let gen_after = evict_gen.load(Ordering::Acquire);
                    if let Some(entry) = locked_entry {
                        assert_eq!(entry[0], key.0);
                        let inserted = mirror.insert(BACKEND_ID, gen_before, gen_after, key, entry);
                        assert_eq!(inserted, gen_before == gen_after, "mirror insert must follow the generation check");
                    }
                }
                lookups += 1;
                progress[reader_id].store(lookups, Ordering::Release);
            }
            lookups
        }));
    }

    // Writer: evicts two adjacent slots per round, checks exactly those went, then
    // re-populates them with a new tag.
    start_barrier.wait();
    let mut prev_gen = typed_evict_gen.load(Ordering::Acquire);
    run_writer_until_readers_progress(&progress[..], MIN_WRITER_ROUNDS, |round| {
        let first = (round * 3) % SLOTS;
        let evict_lo = slot_va(first);
        let evict_len = 2 * STRIDE;
        let expected: Vec<u64> = (first..first + 2).filter(|&s| s < SLOTS).collect();
        let removed = evict_and_bump(&typed_map, &typed_evict_gen, &[(evict_lo, evict_len)]);
        let mut removed_slots: Vec<u64> = removed.iter().map(|e| (e[0] - BASE) / STRIDE).collect();
        removed_slots.sort_unstable();
        assert_eq!(removed_slots, expected, "round {round}: evict_typed must remove exactly the overlapping entries");
        let next = typed_evict_gen.load(Ordering::Acquire);
        assert!(next > prev_gen, "typed_evict_gen must be strictly monotonic");
        prev_gen = next;
        let mut map = typed_map.lock().unwrap();
        assert_eq!(map.len() as u64, SLOTS - expected.len() as u64, "round {round}: entries outside the range were lost");
        for &slot in &expected {
            map.insert(key_of(slot), [slot_va(slot), 10_000 * round + slot, round + 1]);
        }
    });
    done.store(true, Ordering::Release);

    for handle in readers {
        assert!(handle.join().unwrap() >= TARGET_READER_ITERS);
    }

    // Liveness / cache recovery after churn: once evictions stop, a mirror synced to the
    // final generation populates cleanly and achieves 100% hit rate (no sticky-disabled state).
    let final_gen = typed_evict_gen.load(Ordering::Acquire);
    let mut mirror = TypedMirror::with_cap(64);
    let map = typed_map.lock().unwrap();
    assert_eq!(map.len() as u64, SLOTS);
    for (&key, &entry) in map.iter() {
        assert!(mirror.insert(BACKEND_ID, final_gen, final_gen, key, entry));
    }
    for (&key, &entry) in map.iter() {
        assert_eq!(mirror.get(BACKEND_ID, final_gen, key), Some(entry));
        assert_eq!(mirror.get_readonly(BACKEND_ID, final_gen, key), Some(entry));
    }
    // Any subsequent eviction generation bump immediately invalidates every mirrored entry.
    assert_eq!(mirror.get_readonly(BACKEND_ID, final_gen + 1, key_of(0)), None);
    assert_eq!(mirror.get(BACKEND_ID, final_gen + 1, key_of(0)), None);
    assert_eq!(mirror.len(), 0);
    assert_eq!(mirror.evict_gen(), final_gen + 1);
}

/// Contract: `revalidate_pre_resolved` rejects off-lock pre-resolved typed/plain
/// entries whenever any provenance epoch, `typed_evict_gen`, slot memory, record
/// liveness, encoded texture set, or pool stamp changed between pre-resolve and
/// commit under `HeapsGuard`.
#[test]
fn contract_pre_resolved_revalidation_catches_every_race_class() {
    let base_epochs = WindowEpochs {
        title_memory_gen: 10,
        wrapper_gen: 20,
        allocation_gen: 30,
        pool_retires: 40,
    };
    let mem = SlotMemory { title: 1, wrappers: 2 };
    let pre = PreResolvedMeta {
        heap_ptr: 0x2000,
        index: 7,
        handle: 0xDEAD,
        key: [42, 3],
        entry: [0x8_0000_0000, 99, 0x1000],
        va: 0x4000_0000,
        bytes: 4096,
        table: (0x4000_0000, 16),
        uav: false,
        cut: false,
        is_typed: true,
        check: (0x4000_0000, 0x4000_1000),
        window_memory: mem,
        window_epochs: base_epochs,
        typed_gen: Some(5),
    };

    assert_eq!(
        revalidate_pre_resolved(&pre, Some([42, 3]), true, base_epochs, mem, 5, false, false),
        RevalidateResult::Valid,
    );
    assert_eq!(
        revalidate_pre_resolved(&pre, Some([42, 4]), true, base_epochs, mem, 5, false, false),
        RevalidateResult::RacedKey,
    );
    assert_eq!(
        revalidate_pre_resolved(&pre, Some([42, 3]), false, base_epochs, mem, 5, false, false),
        RevalidateResult::RacedDeadRecord,
    );
    assert_eq!(
        revalidate_pre_resolved(
            &pre,
            Some([42, 3]),
            true,
            WindowEpochs { pool_retires: 41, ..base_epochs },
            mem,
            5,
            false,
            false,
        ),
        RevalidateResult::RacedWindowEpoch,
    );
    assert_eq!(
        revalidate_pre_resolved(
            &pre,
            Some([42, 3]),
            true,
            base_epochs,
            SlotMemory { title: 2, wrappers: 2 },
            5,
            false,
            false,
        ),
        RevalidateResult::RacedSlotMemory,
    );
    assert_eq!(
        revalidate_pre_resolved(&pre, Some([42, 3]), true, base_epochs, mem, 6, false, false),
        RevalidateResult::RacedTypedEvict,
    );
    assert_eq!(
        revalidate_pre_resolved(&pre, Some([42, 3]), true, base_epochs, mem, 5, true, false),
        RevalidateResult::RacedEncodedTexture,
    );
    assert_eq!(
        revalidate_pre_resolved(&pre, Some([42, 3]), true, base_epochs, mem, 5, false, true),
        RevalidateResult::RacedPoolStamp,
    );
}

/// Contract: `ViewCache` and `reuse_candidates` scope view invalidation strictly to
/// retired parent allocations and invalidate reuse candidates BEFORE returning them.
#[test]
fn contract_view_cache_invalidation_scoped_to_parent() {
    let mut views = ViewCache::<u32, u64>::default();
    views.insert(100, 1, 9001);
    views.insert(100, 2, 9002);
    views.insert(200, 1, 9101);
    assert_eq!(views.len(), 3);

    let mut invalidated = Vec::new();
    let (candidates, release) = reuse_candidates(
        vec![(100u64, true), (300u64, false)],
        |(_, poolable)| *poolable,
        |cands| invalidated.extend(cands.iter().map(|(id, _)| *id)),
    );
    assert_eq!(candidates, vec![(100, true)]);
    assert_eq!(release, vec![(300, false)]);
    assert_eq!(invalidated, vec![100]);

    let taken = views.take(100);
    assert_eq!(taken.len(), 2);
    assert!(views.values(100).next().is_none());
    assert_eq!(views.get(200, &1), Some(&9101));
    assert_eq!(views.len(), 1);
}

// ============================================================================
// 2. Heap range overlap, pinning, eviction boundaries (AAA-scale + liveness)
// ============================================================================

/// AAA-scale contract: `> 128 MiB` (`192 MiB`) fragmented allocations and `> 5,000`
/// (`6,000`) range churn updates across 12 simulated frames/flights across
/// `GuestSlots`, `IntervalIndex`, `TextureMap`, and `BenchSlotRanges` (`Mode::Off`
/// vs `Mode::SlotRanges` / `Mode::All`). Verifies exact half-open `[lo, hi)` overlap
/// boundaries, zero stale hits, and post-churn recovery.
#[test]
fn contract_heap_ranges_aaa_scale_fragmentation_and_churn() {
    // 1. Half-open `(start, len)` boundary semantics for `ranges_overlap`.
    assert!(!ranges_overlap((0x1000, 0x1000), (0x2000, 0x1000))); // touching [0x1000,0x2000) & [0x2000,0x3000)
    assert!(ranges_overlap((0x1000, 0x1000), (0x1FFF, 0x1000)));  // 1-byte overlap
    assert!(!ranges_overlap((0x1000, 0), (0x1000, 0x1000)));      // empty range at left boundary
    assert!(!ranges_overlap((0x1000, 0x1000), (0x2000, 0)));      // empty query at right boundary
    assert!(ranges_overlap((0x1000, 0x1000), (0x1500, 0)));       // interior point satisfies a.0 < b_end && b.0 < a_end

    // 2. > 128 MiB fragmented allocation pool (192 MiB across 192 fragmented spans
    //    with 256 KiB gaps) + 6,000 slot range churn operations over 12 frames.
    const FRAMES: u32 = 12;
    const CHURN_PER_FRAME: u32 = 500; // 12 * 500 = 6,000 > 5,000
    const BASE_VA: u64 = 0x2_0000_0000;
    const SPAN_BYTES: u64 = 1 << 20; // 1 MiB
    const GAP_BYTES: u64 = 256 << 10; // 256 KiB fragmentation gap
    const FRAGMENTED_SPANS: u64 = 192; // 192 MiB total live footprint (> 128 MiB)

    let mut guest_slots = GuestSlots::new();
    let mut intervals = IntervalIndex::default();
    let mut textures = TextureMap::<u64>::default();
    let mut texture_values = HashMap::<usize, u64>::new();
    let mut baseline_ranges = BenchSlotRanges::new(ResolveMode::Off);
    let mut lazy_ranges = BenchSlotRanges::new(ResolveMode::All);

    let mut total_bytes_allocated = 0u64;
    for i in 0..FRAGMENTED_SPANS {
        let lo = BASE_VA + i * (SPAN_BYTES + GAP_BYTES);
        let hi = lo + SPAN_BYTES;
        total_bytes_allocated += SPAN_BYTES;
        let slot = i as u32;
        let key = [slot + 1, 1];
        guest_slots.update(slot, Some(((lo, hi), key)));
        intervals.insert(lo, hi, u64::from(slot));
        textures.insert(slot as usize, Some(i), Some((lo, hi)), i + 1);
        texture_values.insert(slot as usize, i);
        baseline_ranges.update(slot, Some(((lo, hi), key)));
        lazy_ranges.update(slot, Some(((lo, hi), key)));
    }
    assert!(total_bytes_allocated > (128 << 20), "must exceed 128 MiB fragmented footprint");

    let mut total_churn = 0u32;
    let mut seq = FRAGMENTED_SPANS + 1;
    for frame in 0..FRAMES {
        for step in 0..CHURN_PER_FRAME {
            let slot = (frame * 37 + step) % 512;
            let span_idx = u64::from((frame * 13 + step) % FRAGMENTED_SPANS as u32);
            let lo = BASE_VA + span_idx * (SPAN_BYTES + GAP_BYTES) + u64::from((step % 4) * 4096);
            let hi = lo + 64 * 1024;
            let key = [slot + 1, frame + 2];

            if let Some((old_lo, old_hi)) = guest_slots.bounds(slot) {
                intervals.remove(old_lo, old_hi, u64::from(slot));
            }
            if step.is_multiple_of(7) {
                guest_slots.update(slot, None);
                baseline_ranges.update(slot, None);
                lazy_ranges.update(slot, None);
            } else {
                guest_slots.update(slot, Some(((lo, hi), key)));
                intervals.insert(lo, hi, u64::from(slot));
                baseline_ranges.update(slot, Some(((lo, hi), key)));
                lazy_ranges.update(slot, Some(((lo, hi), key)));
            }
            total_churn += 1;
        }

        // End-of-frame remap eviction probe: verify exact parity between `GuestSlots`,
        // `IntervalIndex`, `BenchSlotRanges(Off)`, and `BenchSlotRanges(All)`.
        let probe_span = u64::from((frame * 11) % FRAGMENTED_SPANS as u32);
        let probe_lo = BASE_VA + probe_span * (SPAN_BYTES + GAP_BYTES);
        let probe_hi = probe_lo + SPAN_BYTES;

        let mut gs_hits: Vec<u32> = guest_slots.overlapping(probe_lo, probe_hi);
        gs_hits.sort_unstable();

        let mut idx_set = HashSet::new();
        intervals.overlapping(probe_lo, probe_hi, &mut idx_set);
        let mut idx_hits: Vec<u32> = idx_set.into_iter().map(|v| v as u32).collect();
        idx_hits.sort_unstable();

        let mut base_hits = Vec::new();
        baseline_ranges.overlapping(probe_lo, probe_hi, |s| base_hits.push(s));
        base_hits.sort_unstable();

        let mut lazy_hits = Vec::new();
        lazy_ranges.overlapping(probe_lo, probe_hi, |s| lazy_hits.push(s));
        lazy_hits.sort_unstable();

        assert_eq!(gs_hits, idx_hits, "frame {frame}: GuestSlots vs IntervalIndex mismatch");
        assert_eq!(base_hits, lazy_hits, "frame {frame}: BenchSlotRanges Off vs All mismatch");
        assert_eq!(gs_hits, base_hits, "frame {frame}: GuestSlots vs BenchSlotRanges mismatch");

        // Verify touching gap after `probe_hi` never spuriously matches `probe_span`.
        let gap_lo = probe_hi;
        let gap_hi = probe_hi + GAP_BYTES;
        assert!(guest_slots.overlapping(gap_lo, gap_hi).is_empty(), "fragmentation gap must be empty");

        // Evict placed textures in `[probe_lo, probe_hi)`: exactly the one texture made
        // from that span goes (the gaps keep its neighbours out), then a fresh one is made.
        seq += 1;
        let key = probe_span as usize;
        let evicted = textures.evict_remapped(&[(probe_lo, SPAN_BYTES, seq)]);
        assert_eq!(evicted, vec![(key, probe_lo, texture_values[&key])], "frame {frame}: remap eviction");
        assert!(textures.get(&key).is_none());
        assert_eq!(textures.len() as u64, FRAGMENTED_SPANS - 1, "frame {frame}: a remap evicted a neighbour");
        seq += 1;
        textures.insert(key, Some(seq), Some((probe_lo, probe_hi)), seq);
        texture_values.insert(key, seq);
        assert_eq!(textures.get(&key), Some(&Some(seq)));
        // A remap made before the fresh texture leaves it.
        assert!(textures.evict_remapped(&[(probe_lo, SPAN_BYTES, seq)]).is_empty());
    }
    assert_eq!(total_churn, 6_000);
}

/// Contract: VRAM ceiling admission & boundary reclaim obey aged-first ordering,
/// refuse immediately when the slow-commit breaker is latched, drain only as a
/// backstop when evictable wrappers remain, and recover once pressure clears.
#[test]
fn contract_vram_ceiling_admission_and_boundary_reclaim_liveness() {
    use victory_metal::retire::{PinBudget, PinLimit};

    let pin = PinBudget { bytes: 8 << 30, limit: PinLimit::Ceiling };
    assert_eq!(texture_total_limit(8 << 30, pin, true), Err(Refusal::Breaker));
    assert_eq!(texture_total_limit(8 << 30, pin, false), Ok(8 << 30));

    // Admission reclaims once when initially over ceiling, then succeeds on re-measure.
    let allocated = std::cell::Cell::new(7_500u64 << 20);
    let mut reclaimed = false;
    let admitted = admit(
        1_024 << 20,
        8_000 << 20,
        8_000 << 20,
        || (allocated.get(), 1_000 << 20),
        || {
            reclaimed = true;
            allocated.set(5_000 << 20);
        },
    );
    assert!(reclaimed);
    assert!(admitted);

    // Boundary reclaim: aged pass runs first; if it resolves over-total, GPU drain is skipped.
    let mut passes = Vec::new();
    let mut drained = false;
    let mut pressure_cleared = false;
    reclaim_at_boundary(
        512 << 20,
        |pass| {
            passes.push(pass);
            true
        },
        || false, // no longer over total after aged pass
        || true,
        || pressure_cleared = true,
        || {
            drained = true;
            true
        },
    );
    assert_eq!(passes, vec![ReclaimPass::Aged]);
    assert!(!drained, "must not drain GPU when aged pass suffices");
    assert!(!pressure_cleared);

    // When aged pass leaves residency over total and evictable wrappers exist, backstop drains once.
    passes.clear();
    let over = std::cell::Cell::new(true);
    reclaim_at_boundary(
        512 << 20,
        |pass| {
            passes.push(pass);
            if pass == ReclaimPass::Drained {
                over.set(false);
            }
            true
        },
        || over.get(),
        || true,
        || pressure_cleared = true,
        || {
            drained = true;
            true
        },
    );
    assert_eq!(passes, vec![ReclaimPass::Aged, ReclaimPass::Drained]);
    assert!(drained);
    assert!(!over_total_after_release(7 << 30, 1 << 30, 8 << 30));
    assert!(over_total_after_release(9 << 30, 512 << 20, 8 << 30));
}

// ============================================================================
// 3. Descriptor & slot-fact seqlock / deferred-sync contract
// ============================================================================

/// Contract: `SlotFactsTable` (both Legacy and FlatV5 with `rotate_probed_epoch`)
/// provides tear-free lock-free reads under concurrent mark/mutate/close cycles
/// and never serves a stale `SlotFact` after a hold closes.
#[test]
fn contract_slot_facts_seqlock_concurrent_no_torn_reads_or_missed_invalidations() {
    for flat_v5 in [false, true] {
        const SLOTS: u32 = 64;
        const EPOCHS: u64 = 30;
        let table = Arc::new(SlotFactsTable::new_with_flat_v5(0x1000, 0x2000, SLOTS, SLOTS, false, flat_v5));
        let truth = Arc::new(Mutex::new(vec![0u64; SLOTS as usize]));
        let done = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(3));

        let encode_fact = |slot: u32, epoch: u64| SlotFact {
            gpu_va: 0x1000_0000 + epoch * 0x10_0000 + u64::from(slot) * 0x100,
            metadata: (epoch << 16) | u64::from(slot),
            key: Some([slot, epoch as u32]),
            gpu_pool: (epoch & 1) == 1,
            is_pool_key: false,
            is_null_entry: false,
        };

        // Initial fill & probe so FlatV5 marks slots probed.
        for s in 0..SLOTS {
            table.fill(s, encode_fact(s, 1));
            let _ = table.read_counted(s);
            truth.lock().unwrap()[s as usize] = 1;
        }

        let mut readers = Vec::new();
        for tid in 0..2u32 {
            let table = Arc::clone(&table);
            let done = Arc::clone(&done);
            let barrier = Arc::clone(&barrier);
            readers.push(std::thread::spawn(move || {
                let mut hits = 0u64;
                let mut iter = 0u32;
                barrier.wait();
                while !done.load(Ordering::Acquire) {
                    let s = (iter + tid * 7) % SLOTS;
                    match table.read_counted(s).expect("in bounds").0 {
                        CellRead::Hit(fact) => {
                            // Torn-read check: `gpu_va`, `metadata`, `key`, and `gpu_pool`
                            // must all belong to the exact same `(s, epoch)` tuple!
                            let [k_slot, k_epoch] = fact.key.expect("filled slot carries key");
                            assert_eq!(k_slot, s, "torn key slot");
                            let epoch = u64::from(k_epoch);
                            let expected = encode_fact(s, epoch);
                            assert_eq!(fact, expected, "torn SlotFact read (flat_v5={flat_v5})");
                            hits += 1;
                        }
                        CellRead::Miss | CellRead::Torn => {}
                    }
                    iter = iter.wrapping_add(1);
                }
                hits
            }));
        }

        barrier.wait();
        let mut dirty = FlatDirtyLog::default();
        for epoch in 2..=EPOCHS {
            if flat_v5 && epoch.is_multiple_of(5) {
                table.rotate_probed_epoch();
            }
            for s in 0..SLOTS {
                if (s as u64 + epoch).is_multiple_of(3) {
                    table.mark_with_dirty(s, &mut dirty);
                    truth.lock().unwrap()[s as usize] = epoch;
                } else if (s as u64 + epoch).is_multiple_of(11) {
                    // Simulated title thread write-through withdrawal.
                    table.withdraw_unlocked(s);
                    truth.lock().unwrap()[s as usize] = epoch;
                }
            }
            let snapshot = truth.lock().unwrap().clone();
            table.close_with_dirty(&mut dirty, |s| encode_fact(s, snapshot[s as usize]));
        }
        done.store(true, Ordering::Release);

        for r in readers {
            let _hits = r.join().unwrap();
        }

        // Quiescent post-close check: zero stale facts may survive in any slot.
        let final_truth = truth.lock().unwrap().clone();
        for s in 0..SLOTS {
            let expected = encode_fact(s, final_truth[s as usize]);
            match table.read(s).expect("in bounds") {
                CellRead::Hit(actual) => {
                    assert_eq!(actual, expected, "stale SlotFact after close (flat_v5={flat_v5}, slot={s})");
                }
                CellRead::Miss => {
                    // Permitted ONLY in FlatV5 when a cold slot decayed past `rotate_probed_epoch`.
                    assert!(flat_v5, "Legacy SlotFactsTable must refill every marked slot on close");
                }
                CellRead::Torn => panic!("quiescent SlotFactsTable must never return Torn"),
            }
        }
    }
}

/// Contract: `title_memory::BenchTitleMemory` wait-free seqlock (`TITLE_MEMORY_SEQ`)
/// guarantees even quiescent sequence numbers, tear-free concurrent resolution, and
/// zero missed invalidations between `Mode::Resolve`, `Mode::Shadow`, and uncached truth.
#[test]
fn contract_title_memory_seqlock_concurrent_remap_invalidation() {
    const BASE: u64 = 0x10_0000_0000;
    const ALIAS_BASE: u64 = 0x20_0000_0000;
    const VIEW_LEN: u64 = 64 << 10;
    const SLOTS: u64 = 16;
    /// Aliases live at once: round `r` maps slot `r % SLOTS` and unmaps the slot
    /// mapped `LIVE` rounds before.
    const LIVE: u64 = SLOTS / 2;
    const READERS: usize = 2;
    let slot_va = |slot: u64| BASE + slot * VIEW_LEN;
    let alias_of = |round: u64| ALIAS_BASE + round * VIEW_LEN;

    let mem = Arc::new(BenchTitleMemory::new());
    for i in 0..SLOTS {
        mem.insert_reservation(slot_va(i), VIEW_LEN, true);
    }
    let done = Arc::new(AtomicBool::new(false));
    let progress: Arc<[AtomicU64; READERS]> = Arc::new([const { AtomicU64::new(0) }; READERS]);
    let barrier = Arc::new(Barrier::new(READERS + 1));

    let mut readers = Vec::new();
    for (reader_id, mode) in [ResolveMode::Resolve, ResolveMode::Shadow].into_iter().enumerate() {
        let mem = Arc::clone(&mem);
        let done = Arc::clone(&done);
        let progress = Arc::clone(&progress);
        let barrier = Arc::clone(&barrier);
        readers.push(std::thread::spawn(move || {
            let recent = BenchRecentResolution::new();
            let mut count = 0u64;
            barrier.wait();
            while !done.load(Ordering::Acquire) {
                let slot = count % SLOTS;
                let range = mem.resolve(&recent, slot_va(slot), 4096, mode);
                // A slot is either unmapped (a remappable reservation) or a whole alias
                // view of one round that mapped this slot; anything else is torn or stale.
                match range {
                    BenchTitleRange::Remappable => {}
                    BenchTitleRange::Alias { address, start, end } => {
                        assert_eq!(address, start, "slot {slot}: alias offset");
                        assert_eq!(end - start, VIEW_LEN, "slot {slot}: alias section length");
                        assert!(address >= ALIAS_BASE && (address - ALIAS_BASE).is_multiple_of(VIEW_LEN));
                        assert_eq!((address - ALIAS_BASE) / VIEW_LEN % SLOTS, slot, "slot {slot}: alias of another slot");
                    }
                    other => panic!("slot {slot}: unexpected resolution {other:?}"),
                }
                count += 1;
                progress[reader_id].store(count, Ordering::Release);
            }
            count
        }));
    }

    barrier.wait();
    let rounds = run_writer_until_readers_progress(&progress[..], 200, |round| {
        let r = round - 1;
        mem.insert_alias_view(slot_va(r % SLOTS), VIEW_LEN, alias_of(r), VIEW_LEN, 0);
        if r >= LIVE {
            mem.remove_alias_view(slot_va((r - LIVE) % SLOTS));
        }
    });
    done.store(true, Ordering::Release);
    for r in readers {
        assert!(r.join().unwrap() >= TARGET_READER_ITERS);
    }

    // Quiescent invariants: seq is even, exactly the last `LIVE` rounds' aliases are
    // mapped, and every cached lookup matches uncached truth.
    assert_eq!(mem.seq() & 1, 0, "seqlock must return to even quiescent state");
    let mut expected = vec![BenchTitleRange::Remappable; SLOTS as usize];
    for r in rounds.saturating_sub(LIVE)..rounds {
        let alias = alias_of(r);
        expected[(r % SLOTS) as usize] = BenchTitleRange::Alias { address: alias, start: alias, end: alias + VIEW_LEN };
    }
    let recent = BenchRecentResolution::new();
    for i in 0..SLOTS {
        let va = slot_va(i);
        let truth = mem.resolve_uncached(va, 4096);
        assert_eq!(truth, expected[i as usize], "slot {i} after {rounds} rounds");
        assert_eq!(mem.resolve(&recent, va, 4096, ResolveMode::Off), truth);
        assert_eq!(mem.resolve(&recent, va, 4096, ResolveMode::Resolve), truth);
        assert_eq!(mem.resolve(&recent, va, 4096, ResolveMode::Shadow), truth);
    }
    // Remap one slot and verify the ALREADY-WARM `recent` TLS cache immediately sees it.
    let target_va = slot_va((rounds - 1) % SLOTS);
    let new_alias = 0x30_0000_0000;
    mem.remove_alias_view(target_va);
    assert_eq!(mem.resolve(&recent, target_va, 4096, ResolveMode::Resolve), BenchTitleRange::Remappable);
    mem.insert_alias_view(target_va, VIEW_LEN, new_alias, VIEW_LEN, 0);
    assert_eq!(
        mem.resolve(&recent, target_va, 4096, ResolveMode::Resolve),
        BenchTitleRange::Alias { address: new_alias, start: new_alias, end: new_alias + VIEW_LEN },
        "warm TLS seqlock cache must never miss a remap invalidation",
    );
}

/// Contract: `SlotMetaTable` and `fast_direct_eligible` reject fast-direct overwrites
/// whenever any dirty side table bit is set, and allow fast writes once cleaned.
#[test]
fn contract_slot_meta_soundness_and_fast_direct_eligibility() {
    let mut meta = SlotMetaTable::new(16, true);
    let buf_entry: EntryWords = [0x8000_0000, 0, 0x1000];
    let tex_entry: EntryWords = [0, 0xABCD, 0];

    let clean_direct = ActualSideState::default();
    meta.set(0, SlotTag::DirectPlain, 0);
    assert!(slot_meta_sound(meta.get(0), clean_direct));
    assert!(meta.can_fast_direct(0));
    assert!(fast_direct_eligible(buf_entry, buf_entry, &FastDirectSideTables::default()));

    // Setting ANY dirty side-table bit disables `can_fast_direct` and `fast_direct_eligible`.
    for bit in [SIDE_TEX_KEY, SIDE_DEPTH_WB, SIDE_PROVISIONAL, SIDE_EVICT_RETRY, SIDE_ALIAS] {
        meta.set(1, SlotTag::DirectPlain, bit);
        assert!(!meta.can_fast_direct(1), "side bit {bit:#x} must block fast direct");
    }
    assert!(!fast_direct_eligible(tex_entry, buf_entry, &FastDirectSideTables::default()));
    assert!(!fast_direct_eligible(
        buf_entry,
        buf_entry,
        &FastDirectSideTables { has_depth_view: true, ..Default::default() },
    ));
    assert!(!fast_direct_eligible(
        buf_entry,
        buf_entry,
        &FastDirectSideTables { in_encoded_records: true, ..Default::default() },
    ));

    // Soundness check detects stale clean meta when actual side tables are non-empty.
    meta.set(2, SlotTag::DirectPlain, 0);
    let dirty_actual = ActualSideState { has_evict_or_retry: true, ..Default::default() };
    assert!(!slot_meta_sound(meta.get(2), dirty_actual));
    meta.set_sides(2, SIDE_EVICT_RETRY);
    assert!(slot_meta_sound(meta.get(2), dirty_actual));
}

// ============================================================================
// 4. Archive prefix & shader cache-key isolation contract
// ============================================================================

/// Contract: Every active optimization lever produces a unique, non-empty archive
/// suffix / stem / PSO cache key; every lever's default OFF state matches baseline;
/// and derived PSO keys preserve shard byte `key[0]` while never colliding.
#[test]
fn contract_archive_prefix_and_shader_cache_key_isolation() {
    use victory_shader::emit::agx_fp16_sat::AgxFp16SatOpt;
    use victory_shader::msl::{AgxVecBallotOpt, Binding, Location, MathMode, TexReadOpt};

    // 1. Default OFF matches exact baseline stems.
    assert_eq!(compute_archive_prefix(false, false, false), "compute-pso");
    assert_eq!(compute_archive_prefix(true, false, false), "compute-pso-dmsl-v2");
    assert_eq!(archive_prefix("render-pso", false), "render-pso");
    assert_eq!(archive_prefix("mesh-pso", false), "mesh-pso");
    assert_eq!(tg_cap_prefix("compute-pso", false), "compute-pso");
    assert_eq!(mesh_tg_cap_prefix("mesh-pso".into(), false), "mesh-pso");
    assert_eq!(native_fcmp_prefix("compute-pso-dmsl-v2".into(), false), "compute-pso-dmsl-v2");
    assert_eq!(archive_file_name("render-pso", 0, false), "render-pso.metallib");
    assert_eq!(archive_file_name("render-pso", 3, false), "render-pso-3.metallib");
    assert_eq!(archive_file_name("compute-pso", 0, true), "compute-pso-0.metallib");
    assert!(render_save_due(64, Duration::from_secs(1), None, false));
    assert!(!render_save_due(0, Duration::from_secs(999), None, true));

    // 2. Every base compute combination produces a distinct stem.
    let compute_stems: Vec<String> = [false, true]
        .into_iter()
        .flat_map(|flags| {
            [false, true].into_iter().flat_map(move |rays| {
                [false, true].into_iter().map(move |nfcmp| {
                    native_fcmp_prefix(compute_archive_prefix(true, flags, rays).into(), nfcmp).into_owned()
                })
            })
        })
        .collect();
    let unique_compute: HashSet<&str> = compute_stems.iter().map(String::as_str).collect();
    assert_eq!(unique_compute.len(), compute_stems.len(), "compute archive stems must be pairwise distinct");

    // 3. Every Direct MSL lever's OFF suffix is empty, and all active suffixes are pairwise distinct.
    assert_eq!(metal_direct_msl_lean::archive_suffix(false), "");
    assert_eq!(metal_direct_msl_fast_bounds::archive_suffix(false), "");
    assert_eq!(metal_direct_msl_bounds_v2::archive_suffix(false), "");
    assert_eq!(metal_direct_msl_bounds_v3::archive_suffix(false), "");
    assert_eq!(metal_direct_msl_tex_read::archive_suffix(TexReadOpt::Off), "");
    assert_eq!(metal_direct_msl_remat_v3::archive_suffix(false), "");
    assert_eq!(metal_direct_msl_typed_buf_cse::archive_suffix(false), "");
    assert_eq!(metal_direct_msl_agx_uniform::archive_suffix(false), "");
    assert_eq!(metal_direct_msl_agx_fp16_sat::archive_suffix(AgxFp16SatOpt::Off), "");
    assert_eq!(metal_direct_msl_agx_vec_ballot::archive_suffix(AgxVecBallotOpt::Off), "");
    assert_eq!(metal_direct_msl_ps_forms::archive_suffix(metal_direct_msl_ps_forms::Forms::default()), "");
    assert_eq!(metal_direct_msl_ps_opt::archive_suffix(false), "");

    let active_suffixes = [
        metal_direct_msl_lean::archive_suffix(true),
        metal_direct_msl_fast_bounds::archive_suffix(true),
        metal_direct_msl_bounds_v2::archive_suffix(true),
        metal_direct_msl_bounds_v3::archive_suffix(true),
        metal_direct_msl_tex_read::archive_suffix(TexReadOpt::Hoist),
        metal_direct_msl_tex_read::archive_suffix(TexReadOpt::Hw),
        metal_direct_msl_remat_v3::archive_suffix(true),
        metal_direct_msl_typed_buf_cse::archive_suffix(true),
        metal_direct_msl_agx_uniform::archive_suffix(true),
        metal_direct_msl_agx_fp16_sat::archive_suffix(AgxFp16SatOpt::All),
        metal_direct_msl_agx_vec_ballot::archive_suffix(AgxVecBallotOpt::All),
        metal_direct_msl_ps_forms::archive_suffix(metal_direct_msl_ps_forms::Forms { wave_first: true, compact: false }),
        metal_direct_msl_ps_forms::archive_suffix(metal_direct_msl_ps_forms::Forms { wave_first: false, compact: true }),
        metal_direct_msl_ps_forms::archive_suffix(metal_direct_msl_ps_forms::Forms { wave_first: true, compact: true }),
        metal_direct_msl_ps_opt::archive_suffix(true),
    ];
    let mut seen = HashSet::new();
    for suffix in active_suffixes {
        assert!(!suffix.is_empty(), "active lever must produce non-empty archive suffix");
        assert!(suffix.starts_with('-'), "archive suffix '{suffix}' must start with '-'");
        assert!(seen.insert(suffix), "duplicate archive suffix '{suffix}' across distinct levers");
    }

    // 4. PSO domain keys: pairwise distinct across MSC / Compute(Safe/Fast) / Fragment(Safe/Fast),
    //    preserving shard routing byte `key[0]`.
    let msc = [0x5Au8; 32];
    let keys = [
        msc,
        metal_direct_msl_cache::pso_key(msc, MathMode::Safe),
        metal_direct_msl_cache::pso_key(msc, MathMode::Fast),
        metal_direct_msl_cache::fragment_pso_key(msc, MathMode::Safe),
        metal_direct_msl_cache::fragment_pso_key(msc, MathMode::Fast),
    ];
    let unique_keys: HashSet<[u8; 32]> = keys.into_iter().collect();
    assert_eq!(unique_keys.len(), keys.len(), "PSO keys must be domain-isolated");
    for k in keys {
        assert_eq!(k[0], msc[0], "derived PSO keys must preserve archive shard byte");
    }

    // 5. `.vmsl` source cache key sensitivity to every input dimension.
    let ver = [1u8; 32];
    let ver2 = [2u8; 32];
    let layout = [Location { binding: Binding::RootCbv(0), offset: 0 }];
    let layout2 = [Location { binding: Binding::RootSrv(0), offset: 0 }];
    let k_base = metal_direct_msl_cache::key(&ver, b"DXIL_A", &layout, [64, 1, 1], MathMode::Safe);
    assert_ne!(k_base, metal_direct_msl_cache::key(&ver2, b"DXIL_A", &layout, [64, 1, 1], MathMode::Safe));
    assert_ne!(k_base, metal_direct_msl_cache::key(&ver, b"DXIL_B", &layout, [64, 1, 1], MathMode::Safe));
    assert_ne!(k_base, metal_direct_msl_cache::key(&ver, b"DXIL_A", &layout2, [64, 1, 1], MathMode::Safe));
    assert_ne!(k_base, metal_direct_msl_cache::key(&ver, b"DXIL_A", &layout, [32, 1, 1], MathMode::Safe));
    assert_ne!(k_base, metal_direct_msl_cache::key(&ver, b"DXIL_A", &layout, [64, 1, 1], MathMode::Fast));
}

// ============================================================================
// 5. Command-buffer / flight retirement ordering contract
// ============================================================================

/// Contract: Retired resources remain parked until the GPU completion fence reaches
/// their sealed submission serial, reclaim in FIFO submission order once completed,
/// `RemapRetirement` holds until a newer submission exists, and `FlightQueue` drops
/// refused payloads strictly unlocked (verifying `NoDropUnderLock`).
#[test]
fn contract_flight_retirement_ordering_and_fence_parking() {
    use victory_metal::retire::Retirement;

    const FLIGHTS: u64 = 16;
    let mut retirement = Retirement::<(u64, u64)>::new();
    let mut remap_hold = RemapRetirement::<u64>::default();
    let mut expected_bytes = 0u64;

    // Retire 16 flights worth of resources sealed behind serials 1..=16.
    for serial in 1..=FLIGHTS {
        let bytes = serial * (4 << 20); // 4 MiB .. 64 MiB
        retirement.retire((serial, bytes), bytes);
        retirement.seal(serial);
        expected_bytes += bytes;
        remap_hold.hold(serial, [serial * 10]);
    }
    assert_eq!(retirement.pending(), FLIGHTS as usize);
    assert_eq!(retirement.pending_bytes(), expected_bytes);
    assert_eq!(retirement.last_fence(), Some(FLIGHTS));

    // Before GPU completes serial 1, zero resources may be released.
    assert!(retirement.take(0).is_empty());
    assert_eq!(retirement.pending(), FLIGHTS as usize);

    // Advance GPU completion fence incrementally and verify strict FIFO release.
    let mut reclaimed_serials = Vec::new();
    for completed in [3u64, 3, 7, 12, FLIGHTS] {
        let due = retirement.take(completed);
        for (serial, bytes) in due {
            assert!(serial <= completed, "never release flight {serial} before completion {completed}");
            expected_bytes -= bytes;
            reclaimed_serials.push(serial);
        }
        assert_eq!(retirement.pending_bytes(), expected_bytes);
    }
    let expected_order: Vec<u64> = (1..=FLIGHTS).collect();
    assert_eq!(reclaimed_serials, expected_order);
    assert_eq!(retirement.pending(), 0);
    assert_eq!(retirement.pending_bytes(), 0);

    // RemapRetirement: items held at `latest` stay parked while `latest` has not advanced,
    // then release once a newer submission serial exists.
    assert!(remap_hold.release(1).is_empty());
    let released_mid = remap_hold.release(10);
    assert_eq!(released_mid, (1..10).map(|s| s * 10).collect::<Vec<_>>());
    let released_rest = remap_hold.release(FLIGHTS + 1);
    assert_eq!(released_rest, (10..=FLIGHTS).map(|s| s * 10).collect::<Vec<_>>());
    assert_eq!(remap_hold.len(), 0);

    // FlightQueue: strict publication order + unlocked drop of refused payloads.
    let queue = FlightQueue::new(VecDeque::<u64>::new());
    for serial in 1..=4u64 {
        let published = queue.commit(|| Some(serial), |q, s| {
            q.push_back(s);
            s
        });
        assert_eq!(published, Some(serial));
    }
    assert_eq!(*queue.lock(), VecDeque::from([1, 2, 3, 4]));

    // Refused commit MUST drop `publish` payload with neither `submit` nor `state` locked.
    struct DropLockProbe<'a> {
        queue: &'a FlightQueue<VecDeque<u64>>,
        observed_unlocked: &'a AtomicBool,
    }
    impl Drop for DropLockProbe<'_> {
        fn drop(&mut self) {
            let unlocked = !self.queue.committing() && self.queue.lock().len() == 4;
            self.observed_unlocked.store(unlocked, Ordering::Release);
        }
    }
    let unlocked = AtomicBool::new(false);
    let probe = DropLockProbe { queue: &queue, observed_unlocked: &unlocked };
    let res: Option<()> = queue.commit(
        || Option::<u64>::None,
        move |_q, _val| {
            let _keep = probe;
        },
    );
    assert!(res.is_none());
    assert!(unlocked.load(Ordering::Acquire), "refused FlightQueue commit must drop payload unlocked");
}
