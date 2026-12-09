//! Unit tests for `VICTORY_METAL_HAZARD_WAVE_V3` (`metal_hazard_wave_v3.rs` +
//! `HazardWave::with_v3` in `metal_ccs_hazards.rs`).

use super::metal_ccs_hazards::hazard_fast::HazardFast;
use super::metal_ccs_hazards::{
    Backing, Conflict, DispatchAccess, HazardWave, Kind, Origin, ShaderTag, TextureExtent,
    Unknown, WaveDecision,
};
use super::metal_ccs_summary::{AtomicOp, BindingAccess, CommutativeMap, MapRef};
use super::metal_hazard_wave_v3::{
    Mode, PROMOTE_INDEX_AT, SingleWavePlanner, WaveState, WorkerLocalAccessPool,
    decompose_encoder_at_conflict_cuts, should_promote_index, snapshot_telemetry,
};
use super::metal_submit_plan::GpuRange;

fn buf_dispatch(entries: &[(u64, u64, Kind)]) -> DispatchAccess {
    let mut d = DispatchAccess::default();
    for &(addr, len, kind) in entries {
        d.push_from_in(HazardFast::Off, Origin::Slot, (addr, len), (addr, len), kind);
    }
    d
}

fn indirect_dispatch(addr: u64, len: u64, kind: Kind) -> DispatchAccess {
    let mut d = DispatchAccess::default();
    d.push_from_in(HazardFast::Off, Origin::Indirect, (addr, len), (addr, len), kind);
    d
}

fn unknown_dispatch() -> DispatchAccess {
    let mut d = DispatchAccess::default();
    d.mark(Unknown::NoSummary);
    d
}

#[test]
fn mode_parse_defaults_strictly_off() {
    assert_eq!(Mode::parse(None), Mode::Off);
    assert_eq!(Mode::parse(Some("")), Mode::Off);
    assert_eq!(Mode::parse(Some("0")), Mode::Off);
    assert_eq!(Mode::parse(Some("off")), Mode::Off);
    assert_eq!(Mode::parse(Some("false")), Mode::Off);
    assert_eq!(Mode::parse(Some("bogus")), Mode::Off);
    assert_eq!(Mode::parse(Some("1")), Mode::On);
    assert_eq!(Mode::parse(Some("on")), Mode::On);
    assert_eq!(Mode::parse(Some("TRUE")), Mode::On);
    assert_eq!(Mode::parse(Some(" shadow ")), Mode::Shadow);
}

#[test]
fn single_wave_direct_hazards_all_kinds() {
    // Write-Write (WAW), Write-Read (RAW), Read-Write (WAR), Read-Read (Concurrent),
    // Unknown-Wave, Unknown-Next, Indirect overlap, Null/Empty (Concurrent).
    let w_a = buf_dispatch(&[(0x1000, 64, Kind::Write)]);
    let r_a = buf_dispatch(&[(0x1000, 64, Kind::Read)]);
    let w_b = buf_dispatch(&[(0x2000, 64, Kind::Write)]);
    let ind_r_a = indirect_dispatch(0x1000, 64, Kind::Read);
    let unk = unknown_dispatch();
    let empty = DispatchAccess::default();

    // WAW
    let mut wave = HazardWave::default().with_v3(Mode::On);
    assert_eq!(wave.v3_state(), Some(WaveState::Empty));
    assert_eq!(wave.record(&w_a), WaveDecision::First);
    assert_eq!(wave.v3_state(), Some(WaveState::Single(0)));
    assert_eq!(wave.record(&w_a), WaveDecision::Barrier);
    assert_eq!(wave.v3_state(), Some(WaveState::Single(1)));

    // RAW (Write -> Read)
    let mut wave = HazardWave::default().with_v3(Mode::On);
    assert_eq!(wave.record(&w_a), WaveDecision::First);
    assert_eq!(wave.record(&r_a), WaveDecision::Barrier);
    assert_eq!(wave.v3_state(), Some(WaveState::Single(1)));

    // WAR (Read -> Write)
    let mut wave = HazardWave::default().with_v3(Mode::On);
    assert_eq!(wave.record(&r_a), WaveDecision::First);
    assert_eq!(wave.record(&w_a), WaveDecision::Barrier);
    assert_eq!(wave.v3_state(), Some(WaveState::Single(1)));

    // Read-Read overlaps commute -> Concurrent + materializes HotRows
    let mut wave = HazardWave::default().with_v3(Mode::On);
    assert_eq!(wave.record(&r_a), WaveDecision::First);
    assert_eq!(wave.record(&r_a), WaveDecision::Concurrent);
    assert_eq!(wave.v3_state(), Some(WaveState::HotRows));
    // Now a Write to 0x1000 must Barrier against the materialized HotRows wave!
    assert_eq!(wave.record(&w_a), WaveDecision::Barrier);
    assert_eq!(wave.v3_state(), Some(WaveState::Single(2)));

    // Unknown wave & unknown next both force Barrier
    let mut wave = HazardWave::default().with_v3(Mode::On);
    assert_eq!(wave.record(&unk), WaveDecision::First);
    assert_eq!(wave.record(&w_b), WaveDecision::Barrier);
    assert_eq!(wave.v3_state(), Some(WaveState::Single(1)));
    assert_eq!(wave.record(&unk), WaveDecision::Barrier);
    assert_eq!(wave.v3_state(), Some(WaveState::Single(2)));

    // Indirect read after write must Barrier
    let mut wave = HazardWave::default().with_v3(Mode::On);
    assert_eq!(wave.record(&w_a), WaveDecision::First);
    assert_eq!(wave.record(&ind_r_a), WaveDecision::Barrier);

    // Empty/null dispatches run concurrently and do not falsely barrier
    let mut wave = HazardWave::default().with_v3(Mode::On);
    assert_eq!(wave.record(&empty), WaveDecision::First);
    assert_eq!(wave.record(&w_b), WaveDecision::Concurrent);
    assert_eq!(wave.v3_state(), Some(WaveState::HotRows));
}

#[test]
fn single_reset_after_barrier_does_not_keep_stale_first() {
    // Dispatch 0 writes A; Dispatch 1 writes A (Barrier -> wave now only holds B? Wait:
    // Dispatch 0 writes A, Dispatch 1 writes A+B -> Barrier (now wave holds A+B),
    // Dispatch 2 writes C (Concurrent -> HotRows holds A+B+C),
    // Dispatch 3 writes A -> Barrier (now wave holds ONLY A, NOT B or C!),
    // Dispatch 4 writes B -> MUST be Concurrent with wave={A}!
    let d0 = buf_dispatch(&[(0x1000, 64, Kind::Write)]);
    let d1 = buf_dispatch(&[(0x1000, 64, Kind::Write), (0x2000, 64, Kind::Write)]);
    let d2 = buf_dispatch(&[(0x3000, 64, Kind::Write)]);
    let d3 = buf_dispatch(&[(0x1000, 64, Kind::Write)]);
    let d4 = buf_dispatch(&[(0x2000, 64, Kind::Write)]);

    let seq = [&d0, &d1, &d2, &d3, &d4];
    let mut ref_w = HazardWave::default();
    let mut v3_w = HazardWave::default().with_v3(Mode::On);
    for d in seq {
        assert_eq!(v3_w.record(d), ref_w.record(d));
    }
    // After d3 (Barrier), wave was Single({A}); d4 ({B}) was Concurrent -> HotRows!
    assert_eq!(v3_w.v3_state(), Some(WaveState::HotRows));
}

#[test]
fn concurrent_materializes_hotrows_and_preserves_first_dispatch_hazards() {
    // Dispatch 0 writes A; Dispatch 1 writes B (Concurrent -> HotRows holds {A, B});
    // Dispatch 2 reads A -> MUST Barrier against Dispatch 0!
    // If Single forgot to materialize HotRows or dropped Dispatch 0, Dispatch 2 would falsely be Concurrent.
    let d0 = buf_dispatch(&[(0x1000, 64, Kind::Write)]);
    let d1 = buf_dispatch(&[(0x2000, 64, Kind::Write)]);
    let d2 = buf_dispatch(&[(0x1000, 64, Kind::Read)]);

    let mut v3_w = HazardWave::default().with_v3(Mode::On);
    assert_eq!(v3_w.record(&d0), WaveDecision::First);
    assert_eq!(v3_w.v3_state(), Some(WaveState::Single(0)));
    assert_eq!(v3_w.record(&d1), WaveDecision::Concurrent);
    assert_eq!(v3_w.v3_state(), Some(WaveState::HotRows));
    assert_eq!(v3_w.record(&d2), WaveDecision::Barrier);
    assert_eq!(v3_w.v3_state(), Some(WaveState::Single(2)));

    // Same check for SingleWavePlanner
    let dispatches = vec![d0, d1, d2];
    let mut planner = SingleWavePlanner::new();
    let mut barriers = Vec::new();
    let total = planner.plan_encoder_slice(&dispatches, &mut barriers);
    assert_eq!(total, 1);
    assert_eq!(barriers, vec![false, false, true]);
    assert_eq!(planner.single_wave_concurrent, 1);
    assert_eq!(planner.hotrows_materialized, 1);
}

#[test]
fn promotion_threshold_exact_at_1024() {
    assert!(!should_promote_index(PROMOTE_INDEX_AT - 1));
    assert!(should_promote_index(PROMOTE_INDEX_AT));
    assert!(should_promote_index(PROMOTE_INDEX_AT + 1));

    // Build 1023 distinct disjoint dispatches (1 access each) -> stays HotRows.
    let mut v3_w = HazardWave::default().with_v3(Mode::On);
    let mut ref_w = HazardWave::default();
    let mut dispatches = Vec::with_capacity(PROMOTE_INDEX_AT + 2);
    for i in 0..PROMOTE_INDEX_AT {
        let addr = 0x10_0000 + (i as u64) * 0x100;
        dispatches.push(buf_dispatch(&[(addr, 64, Kind::Write)]));
    }
    for (i, d) in dispatches.iter().enumerate() {
        let r = ref_w.record(d);
        let v = v3_w.record(d);
        assert_eq!(v, r, "mismatch at dispatch {i}");
        if i == 0 {
            assert_eq!(v3_w.v3_state(), Some(WaveState::Single(0)));
        } else if i + 1 < PROMOTE_INDEX_AT {
            assert_eq!(v3_w.v3_state(), Some(WaveState::HotRows));
        } else {
            assert_eq!(v3_w.v3_state(), Some(WaveState::Indexed));
        }
    }

    // Now a dispatch that reads dispatch 0's range must Barrier in Indexed state,
    // and transition cleanly back to Single!
    let conflict = buf_dispatch(&[(0x10_0000, 64, Kind::Read)]);
    assert_eq!(v3_w.record(&conflict), ref_w.record(&conflict));
    assert_eq!(v3_w.record(&conflict), WaveDecision::Concurrent); // Read-Read
    assert_eq!(v3_w.v3_state(), Some(WaveState::HotRows));
}

#[test]
fn shadow_mode_exact_parity_zero_mismatches() {
    let before_mismatches = snapshot_telemetry().mismatches;
    let mut shadow_w = HazardWave::default().with_v3(Mode::Shadow);
    let mut ref_w = HazardWave::default();
    let mut planner = SingleWavePlanner::new();

    // Deterministic pseudo-random workload with mixed WAW/WAR/RAW/RR/unknown/disjoint
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut dispatches = Vec::with_capacity(400);
    for i in 0..400usize {
        let r = next_u64();
        let d = if r % 19 == 0 {
            unknown_dispatch()
        } else {
            let n_acc = (r % 6) as usize + 1;
            let mut entries = Vec::with_capacity(n_acc);
            for _ in 0..n_acc {
                let slot = next_u64() % 24;
                let addr = 0x10_0000 + slot * 0x100;
                let kind = if next_u64() % 3 == 0 { Kind::Write } else { Kind::Read };
                entries.push((addr, 64, kind));
            }
            buf_dispatch(&entries)
        };
        let dec_ref = ref_w.decide_shader(&d, "0000000000000000", i % 5 == 0, None).0;
        let dec_sh = shadow_w.decide_shader(&d, "0000000000000000", i % 5 == 0, None).0;
        assert_eq!(dec_sh, dec_ref, "shadow returned different decision at {i}");
        dispatches.push(d);
    }

    let mut out_barriers = Vec::new();
    let (_ref_b, mismatches) = planner.plan_encoder_slice_shadow(&dispatches, &mut out_barriers);
    assert_eq!(mismatches, 0, "SingleWavePlanner shadow had mismatches");
    assert_eq!(
        snapshot_telemetry().mismatches,
        before_mismatches,
        "HazardWave V3 shadow recorded mismatches"
    );
}

#[test]
fn worker_local_pool_reuse() {
    let mut pool = WorkerLocalAccessPool::with_capacity(8);
    let mut d = pool.take();
    d.push_from_in(HazardFast::Off, Origin::Slot, (0x1000, 64), (0x1000, 64), Kind::Write);
    pool.recycle(d);
    let d2 = pool.take();
    assert!(d2.accesses_slice().is_empty());
}

struct FuzzRng(u64);

impl FuzzRng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

const FUZZ_SHADERS: [&str; 3] = ["c9da71da01234567", "f8f50ab889abcdef", "4e7bba07ffbe5625"];

fn fuzz_maps() -> [MapRef; 3] {
    [
        MapRef::new(CommutativeMap::Uniform(AtomicOp::Add)),
        MapRef::new(CommutativeMap::Uniform(AtomicOp::UMax)),
        MapRef::new(CommutativeMap::Fields {
            period: Some(32),
            fields: vec![(0, AtomicOp::SMin), (4, AtomicOp::SMax)],
        }),
    ]
}

fn fuzz_two_views(title: GpuRange) -> Backing {
    let offset = if title.start < 0x1200 { title.start - 0x1000 } else { title.start - 0x1200 };
    GpuRange::new(0xF000_0000 + offset, title.end - title.start)
        .map_or(Backing::Private, Backing::Section)
}

fn fuzz_dispatch(rng: &mut FuzzRng, maps: &[MapRef; 3], spread: u64) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    let n_acc = rng.below(9);
    for _ in 0..n_acc {
        let title = 0x1000 + 4 * rng.below(spread);
        let bytes = match rng.below(14) {
            0 => 1 << (10 + rng.below(20)),
            1 => u64::MAX - title,
            2 => 32 * (1 + rng.below(8)),
            _ => 4 * (1 + rng.below(8)),
        };
        let gpu = match rng.below(8) {
            0 | 1 => title + 0x10_0000,
            2 => u64::MAX - bytes.min(u64::MAX - 1),
            _ => title,
        };
        let kind = match rng.below(5) {
            0 | 1 => Kind::Read,
            2 => Kind::Write,
            _ => Kind::Atomic(maps[rng.below(3) as usize]),
        };
        let origin = Origin::ALL[rng.below(Origin::COUNT as u64) as usize];
        access.push_from_in(HazardFast::V2, origin, (gpu, bytes), (title, bytes), kind);
    }
    if rng.chance(4) {
        access.mark(Unknown::NoSummary);
    }
    let (mut tex_read, mut tex_write) = (false, false);
    match rng.below(20) {
        0 => tex_read = true,
        1 => tex_write = true,
        2 => {
            let addr = 0x50_0000 + rng.below(4) * 0x1000;
            let extent = TextureExtent {
                backing: addr,
                resource: addr,
                mips: (0, 1),
                slices: (0, 1),
            };
            let acc = if rng.chance(50) { BindingAccess::Write } else { BindingAccess::Read };
            access.texture(Some(Some(extent)), &acc);
        }
        _ => {}
    }
    access.set_v3_fuzz_flags(
        tex_read,
        tex_write,
        rng.chance(6),
        rng.chance(5),
        rng.chance(4),
        rng.chance(40),
        rng.chance(80),
    );
    if rng.chance(50) {
        access.prove_backing(fuzz_two_views);
    }
    access
}

/// Randomized differential fuzz test: compares `HazardWave::with_v3(Mode::On)`
/// against reference `HazardWave` across WAW/RAW/WAR/RR, commutative &
/// non-commutative atomics, textures (broad + named), any-read, unknown,
/// indirect, particle/rt batches, and narrow barriers, checking exact decision,
/// conflict, barrier scope, and `same_state` on every step.
#[test]
fn hazard_wave_v3_matches_reference_randomized() {
    let maps = fuzz_maps();
    let mut rng = FuzzRng(0x9e37_79b9_7f4a_7c15 ^ 0x0000_0003_279b_u64);
    let (mut barriers, mut narrow_b, mut buffer_c, mut tex_c, mut any_read_c, mut concurrent, mut elided) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);

    for round in 0..1200 {
        let (batch, rt, narrow) = (rng.chance(40), rng.chance(30), rng.chance(60));
        let (mut reference, mut v3) = HazardWave::v3_fuzz_pair(batch, rt, narrow);
        let spread = [16, 256, 4096][rng.below(3) as usize];
        for step in 0..rng.below(80) {
            if rng.chance(4) {
                reference.clear();
                v3.clear();
                continue;
            }
            let next = fuzz_dispatch(&mut rng, &maps, spread);
            let shader = FUZZ_SHADERS[rng.below(3) as usize];
            let indirect = rng.chance(50);
            let diagnose = rng.chance(70).then(|| ShaderTag::of(shader));
            for record in 0..1 + rng.below(3) {
                let a = reference.decide_record(&next, shader, indirect, record > 0, diagnose);
                let b = v3.decide_record(&next, shader, indirect, record > 0, diagnose);
                assert_eq!(a, b, "round {round} step {step} record {record}");
                assert_eq!(
                    reference.barrier_buffers_only(),
                    v3.barrier_buffers_only(),
                    "round {round} step {step}"
                );
                assert!(v3.same_state(&reference), "round {round} step {step}");
                assert_eq!(reference.batch_pending(), v3.batch_pending());
                barriers += u64::from(a.0 == WaveDecision::Barrier);
                narrow_b += u64::from(a.0 == WaveDecision::Barrier && reference.barrier_buffers_only());
                buffer_c += u64::from(matches!(a.1, Some(Conflict::Buffer { .. })));
                tex_c += u64::from(matches!(a.1, Some(Conflict::Texture)));
                any_read_c += u64::from(matches!(a.1, Some(Conflict::AnyRead)));
                concurrent += u64::from(a.0 == WaveDecision::Concurrent);
                elided += u64::from(matches!(
                    a.0,
                    WaveDecision::ParticleBatchElided | WaveDecision::RtResolveBatchElided
                ));
            }
        }
    }
    assert!(
        barriers > 3_000
            && narrow_b > 300
            && buffer_c > 1_500
            && tex_c > 100
            && any_read_c > 100
            && concurrent > 3_000
            && elided > 50,
        "barriers={barriers} narrow={narrow_b} buffer={buffer_c} tex={tex_c} any_read={any_read_c} concurrent={concurrent} elided={elided}"
    );
}

fn assert_cut_chunks_match_reference(
    dispatches: &[DispatchAccess],
    target_chunks: usize,
    min_chunk_len: usize,
    planner: &mut SingleWavePlanner,
    label: &str,
) -> (usize, u64) {
    let cuts = decompose_encoder_at_conflict_cuts(dispatches, target_chunks, min_chunk_len);
    if dispatches.is_empty() {
        assert!(cuts.is_empty(), "{label}: expected empty cuts");
        return (0, 0);
    }

    // Verify gap-free, overlap-free partition of `0..dispatches.len()`.
    let mut cursor = 0usize;
    let mut chunked_barriers = Vec::with_capacity(dispatches.len());
    let mut chunked_total = 0u64;
    let mut tmp = Vec::new();
    for (ci, &(cs, ce, swb)) in cuts.iter().enumerate() {
        assert_eq!(cs, cursor, "{label}: chunk {ci} gap/overlap");
        assert!(cs < ce && ce <= dispatches.len(), "{label}: invalid chunk {cs}..{ce}");
        assert_eq!(swb, ci > 0, "{label}: chunk {ci} starts_with_barrier={swb}");
        chunked_total += planner.plan_encoder_chunk(&dispatches[cs..ce], swb, &mut tmp);
        assert_eq!(tmp.len(), ce - cs, "{label}: chunk {ci} output len mismatch");
        chunked_barriers.extend_from_slice(&tmp);
        cursor = ce;
    }
    assert_eq!(cursor, dispatches.len(), "{label}: partition did not cover encoder");

    let mut ref_wave = HazardWave::default();
    let mut ref_barriers = Vec::with_capacity(dispatches.len());
    let mut ref_total = 0u64;
    for d in dispatches {
        let b = ref_wave.decide_shader(d, "0000000000000000", false, None).0 == WaveDecision::Barrier;
        ref_total += u64::from(b);
        ref_barriers.push(b);
    }

    assert_eq!(chunked_total, ref_total, "{label}: barrier count mismatch");
    assert_eq!(chunked_barriers, ref_barriers, "{label}: per-dispatch barrier mismatch");
    (cuts.len(), ref_total)
}

/// Randomized equivalence test (>= 1,200 encoders) proving that exact conflict
/// cut-point decomposition (`decompose_encoder_at_conflict_cuts` +
/// `SingleWavePlanner::plan_encoder_chunk`) is bit-for-bit identical to serial
/// `HazardWave` across large encoders, all-concurrent encoders (0 cuts),
/// multi-wave `HotRows`/`Indexed` encoders, atomics, textures, `any_read`,
/// and `unknown`.
#[test]
fn hazard_wave_v3_conflict_cut_chunks_match_reference() {
    let maps = fuzz_maps();
    let mut rng = FuzzRng(0x7f4a_7c15_9e37_79b9 ^ 0x0000_0003_279c_u64);
    let mut planner = SingleWavePlanner::new();

    let mut total_chunks = 0usize;
    let mut total_barriers = 0u64;
    let mut multi_chunk_encoders = 0usize;

    // 1. All-concurrent encoder (0 conflicts -> must remain 1 chunk, 0 barriers).
    let all_concurrent: Vec<DispatchAccess> = (0..200u64)
        .map(|i| buf_dispatch(&[(0x10_0000 + i * 0x100, 64, Kind::Write)]))
        .collect();
    let (n_cuts, b_all_conc) =
        assert_cut_chunks_match_reference(&all_concurrent, 8, 16, &mut planner, "all_concurrent");
    assert_eq!(n_cuts, 1, "all-concurrent encoder must not split without a conflict cut");
    assert_eq!(b_all_conc, 0);

    // 2. Large multi-wave encoder promoting into `WaveState::Indexed` (>= 1024 accesses)
    //    both before and after conflict cuts.
    let mut indexed_enc = Vec::with_capacity(280);
    for i in 0..135u64 {
        let mut entries = Vec::with_capacity(8);
        for j in 0..8u64 {
            entries.push((0x40_0000 + (i * 8 + j) * 0x100, 64, Kind::Write));
        }
        indexed_enc.push(buf_dispatch(&entries));
    }
    // Force a conflict cut with dispatch 134's first range, then another concurrent run.
    indexed_enc.push(buf_dispatch(&[(0x40_0000 + (134 * 8) * 0x100, 64, Kind::Read)]));
    for i in 0..140u64 {
        let mut entries = Vec::with_capacity(8);
        for j in 0..8u64 {
            entries.push((0x80_0000 + (i * 8 + j) * 0x100, 64, Kind::Write));
        }
        indexed_enc.push(buf_dispatch(&entries));
    }
    let (idx_cuts, idx_b) =
        assert_cut_chunks_match_reference(&indexed_enc, 4, 32, &mut planner, "indexed_multi_wave");
    assert!(idx_cuts >= 2, "expected conflict cut after indexed wave, got {idx_cuts}");
    assert_eq!(idx_b, 1);

    // 3. 1,200 randomized encoders with mixed sizes, densities, atomics, textures, any_read, unknown.
    for round in 0..1200usize {
        let len = match rng.below(5) {
            0 => (rng.below(30) + 1) as usize,
            1 | 2 => (rng.below(96) + 32) as usize,
            _ => (rng.below(192) + 128) as usize,
        };
        let spread = [4, 16, 128, 2048][rng.below(4) as usize];
        let target_chunks = [2, 4, 6, 8][rng.below(4) as usize];
        let min_chunk_len = [1, 8, 32][rng.below(3) as usize];

        let mut dispatches = Vec::with_capacity(len);
        for _ in 0..len {
            dispatches.push(fuzz_dispatch(&mut rng, &maps, spread));
        }
        let (cuts, bars) = assert_cut_chunks_match_reference(
            &dispatches,
            target_chunks,
            min_chunk_len,
            &mut planner,
            &format!("round_{round}"),
        );
        total_chunks += cuts;
        total_barriers += bars;
        if cuts > 1 {
            multi_chunk_encoders += 1;
        }
    }

    assert!(
        multi_chunk_encoders > 500 && total_chunks > 2_000 && total_barriers > 5_000,
        "multi_chunk_encoders={multi_chunk_encoders} total_chunks={total_chunks} total_barriers={total_barriers}"
    );
}
