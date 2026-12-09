//! `VICTORY_METAL_RT_RESOLVE_SCOPE` (R1): an encoder's plan is its scope's,
//! whatever its head. A model of the encoder loop with the real deciders:
//! the scope ([`decide`]), the chooser (`ConcurrentCsConfig`), the forced
//! hoist guard ([`HoistGuard`], `mark_interval_early`'s loop as the W12-104c
//! test mirrors it), the plan ([`fill_compute_pass_plan`]) and the RT wave
//! ([`HazardWave::of_head`] with `VICTORY_METAL_RT_RESOLVE_BATCH=1`).

use super::super::metal_rt_resolve_scope::{MIN_RESOLVE, Mode, decide, listing, resolve_count, round_key};
use super::super::metal_submit_plan::{ComputeStep, ConcurrentCsConfig, DispatchGrid, RT_RESOLVE_BATCH_HEAD, fill_compute_pass_plan};
use super::{DispatchAccess, HazardWave, HoistGuard, Kind, Origin, RtRefusal, Unknown, WaveDecision};

const CHAIN: &str = "aab1b3c7d0e1f203";
/// The ray-resolve shader of every dispatch.
const RESOLVE: &str = "a5e1000000000000";
const BINS: u64 = 20;
/// The bin whose store is not proven its bytes' sole GPU name.
const UNBACKED: u64 = 7;

/// Bin `k`: reads its indirect arguments, stores to the shared resolve
/// target; `sole`: the encoder requires sole backing ([`decide`]'s `sole`).
fn bin(k: u64, listed: bool, sole: bool) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    access.store_probe = true;
    access.write((0x5000_0000, 4096), (0x7000_0000, 4096));
    access.store_probe = false;
    access.push_from(Origin::Indirect, (0x6000_0000 + 12 * k, 12), (0x8000_0000 + 12 * k, 12), Kind::Read);
    if listed {
        access.qualify_rt(true, |_, _| k != UNBACKED);
    } else {
        // Not listed through `resolve_slots`: its bindless stores are unknown.
        access.mark(Unknown::HeapUnresolved);
    }
    // `hazard_access`: after the collect.
    access.require_sole_backing(sole, |_, _| k != UNBACKED);
    access
}

fn args(k: u64) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    access.push_from(Origin::Indirect, (0x6000_0000 + 12 * k, 12), (0x8000_0000 + 12 * k, 12), Kind::Read);
    access
}

#[derive(Debug, PartialEq, Eq)]
struct Plan {
    hazards: bool,
    grids: Vec<DispatchGrid>,
    steps: Vec<ComputeStep>,
    decisions: Vec<(WaveDecision, Option<Result<(), RtRefusal>>)>,
}

/// The plan of an encoder headed by `head` holding [`BINS`] indirect
/// ray-resolve dispatches, with the scope switch at `mode`.
fn plan(mode: Mode, head: &str) -> Plan {
    let scope = decide(mode, head, || resolve_count((0..BINS).map(|_| true)), || false);
    let hazards = ConcurrentCsConfig::rt_cull_for_tests().hazards_shadow(BINS as usize, scope.head);
    if !hazards {
        let grids = vec![DispatchGrid::Indirect; BINS as usize];
        let mut steps = Vec::new();
        fill_compute_pass_plan(grids.iter().copied(), false, false, &mut steps);
        return Plan { hazards, grids, steps, decisions: Vec::new() };
    }
    let mut wave = HazardWave::of_head(scope.head, true);
    let rt = listing(wave.rt_resolve_batch_on());
    let mut hoist = HoistGuard::default();
    let mut kept = false;
    let mut grids = Vec::new();
    for k in 0..BINS {
        kept |= hoist.unknown(&args(k)) || hoist.overlaps(&args(k));
        grids.push(if kept { DispatchGrid::Indirect } else { DispatchGrid::IndirectEarly });
        if rt.hoist { hoist.add_rt(&bin(k, true, scope.sole)) } else { hoist.add(&bin(k, false, scope.sole)) }
    }
    let mut steps = Vec::new();
    fill_compute_pass_plan(grids.iter().copied(), true, true, &mut steps);
    let mut decisions = Vec::new();
    for step in &steps {
        match *step {
            ComputeStep::Barrier => wave.clear(),
            ComputeStep::Dispatch(n) => {
                let decision = wave.decide_record(&bin(n as u64, rt.wave, scope.sole), RESOLVE, true, false, None).0;
                decisions.push((decision, wave.last_rt));
            }
            _ => {}
        }
    }
    Plan { hazards, grids, steps, decisions }
}

#[test]
fn chain_plans_the_chain_as_the_rt_head() {
    let rt_head = plan(Mode::Chain, RT_RESOLVE_BATCH_HEAD);
    assert_eq!(plan(Mode::Chain, CHAIN), rt_head);
    assert_eq!(plan(Mode::Chain, &CHAIN.to_ascii_uppercase()), rt_head);
    // Off and in shadow the RT head plans as in the base.
    let base = plan(Mode::Off, RT_RESOLVE_BATCH_HEAD);
    assert_eq!(plan(Mode::Shadow, RT_RESOLVE_BATCH_HEAD), base);
    // Off and in shadow the chain stays serial, as in the base.
    for mode in [Mode::Off, Mode::Shadow] {
        let own = plan(mode, CHAIN);
        assert!(!own.hazards && own.decisions.is_empty(), "{mode:?}");
        assert!(own.steps.iter().all(|step| *step != ComputeStep::Barrier), "{mode:?}");
    }

    // What the shared plan is. The guard lists each resolve, so the
    // translations up to the bin not proven its bytes' sole name hoist as one
    // site and their WAW barriers go; that bin keeps its barrier
    // (`qualify_rt`), and turns the interval unknown to the guard (`add_rt`):
    // every later translation stays in place, fenced on both sides (the
    // risk `shadow` measures as `dry_kept`). Under `chain` that bin's store
    // is unknown too (sole backing), its barrier for that reason.
    assert!(rt_head.hazards);
    assert_eq!((&base.grids, &base.steps), (&rt_head.grids, &rt_head.steps));
    let unbacked = UNBACKED as usize;
    let mut grids = vec![DispatchGrid::IndirectEarly; unbacked + 1];
    grids.resize(BINS as usize, DispatchGrid::Indirect);
    assert_eq!(rt_head.grids, grids);
    assert_eq!(rt_head.steps[..2], [ComputeStep::TranslateSite { first: 0, end: unbacked + 1 }, ComputeStep::Barrier]);
    assert_eq!(rt_head.steps.iter().filter(|step| matches!(step, ComputeStep::Translate(_))).count(), BINS as usize - unbacked - 1);
    let elided = (WaveDecision::RtResolveBatchElided, Some(Ok(())));
    let mut decisions = vec![(WaveDecision::First, None)];
    decisions.extend(std::iter::repeat_n(elided, unbacked - 1));
    decisions.push((WaveDecision::Barrier, Some(Err(RtRefusal::Reason))));
    decisions.resize(BINS as usize, (WaveDecision::First, None));
    assert_eq!(rt_head.decisions, decisions);
    decisions[unbacked].1 = Some(Err(RtRefusal::Unqualified));
    assert_eq!(base.decisions, decisions);
}

/// Loopy R1 SPEC §1.1 (IdRound): two binning rounds of one resolve shader
/// into one view are no batch. Bins of one round read one argument buffer;
/// the second round's first bin keeps its barrier.
#[test]
fn two_rounds_of_one_resolve_shader_into_one_view_keep_their_barrier() {
    let round = |k: u64, buffer: u64| DispatchAccess { rt_round: buffer, ..bin(k, true, true) };
    let mut wave = HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true);
    let decisions: Vec<_> = [round(0, 0x4000_0000), round(1, 0x4000_0000), round(2, 0x4100_0000), round(3, 0x4100_0000)]
        .iter()
        .map(|access| (wave.decide_record(access, RESOLVE, true, false, None).0, wave.last_rt))
        .collect();
    assert_eq!(decisions, [
        (WaveDecision::First, None),
        (WaveDecision::RtResolveBatchElided, Some(Ok(()))),
        (WaveDecision::Barrier, Some(Err(RtRefusal::Round))),
        (WaveDecision::RtResolveBatchElided, Some(Ok(()))),
    ]);
}

/// Loopy R1 SPEC §1.2: a chain under a head that is no ray-resolve program,
/// a resolve storing to bytes a second mapping names apart (`A`, `B`), and
/// another dispatch reading them as `B`. The wave compares names; the
/// encoders `chain` takes require sole backing, so the unproven store is
/// unknown and the read keeps its barrier.
#[test]
fn chain_fences_a_read_of_a_store_through_another_mapping() {
    let decisions = |sole: bool| {
        let scope = decide(Mode::Chain, CHAIN, || MIN_RESOLVE, || false);
        assert_eq!(scope.head, RT_RESOLVE_BATCH_HEAD);
        let mut wave = HazardWave::of_head(scope.head, true);
        let mut head = DispatchAccess::default();
        head.write((0x3000_0000, 64), (0x9000_0000, 64));
        head.qualify_rt(false, |_, _| true);
        let mut res = DispatchAccess::default();
        res.store_probe = true;
        res.write((0x1000_0000, 64), (0xa000_0000, 64));
        res.store_probe = false;
        res.push_from(Origin::Indirect, (0x6000_0000, 12), (0x8000_0000, 12), Kind::Read);
        // `A` is not its bytes' sole GPU name: `B` maps them too.
        res.qualify_rt(true, |_, _| false);
        res.require_sole_backing(sole && scope.sole, |_, _| false);
        let mut oth = DispatchAccess::default();
        oth.read((0x2000_0000, 64), (0xb000_0000, 64));
        oth.qualify_rt(false, |_, _| true);
        [("0123456789abcdef", false, head), (RESOLVE, true, res), ("fedcba9876543210", false, oth)]
            .iter()
            .map(|(shader, indirect, access)| wave.decide_record(access, shader, *indirect, false, None).0)
            .collect::<Vec<_>>()
    };
    assert_eq!(decisions(true), [WaveDecision::First, WaveDecision::Barrier, WaveDecision::Barrier]);
    // The hole the rule closes: by names alone the read runs beside the store.
    assert_eq!(decisions(false)[2], WaveDecision::Concurrent);
}

/// Fable P1-1: two binning rounds whose argument buffers share one 2 MiB
/// title-memory wrapper are keyed by their title resources' bases
/// ([`round_key`]), not by the wrapper's address: the second round keeps its
/// barrier. A round of unknown base is refused outright.
#[test]
fn rounds_in_one_wrapper_key_on_their_resources() {
    let round = |k: u64, base: u64| DispatchAccess { rt_round: round_key(true, base), ..bin(k, true, true) };
    let decide = |accesses: &[DispatchAccess]| {
        let mut wave = HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true);
        accesses.iter().map(|access| (wave.decide_record(access, RESOLVE, true, false, None).0, wave.last_rt)).collect::<Vec<_>>()
    };
    // Round 2's resource starts 480 KB after round 1's, inside one wrapper.
    let split = decide(&[round(0, 0x1_0000), round(1, 0x1_0000), round(40_000, 0x8_5000), round(40_001, 0x8_5000)]);
    assert_eq!(split[2], (WaveDecision::Barrier, Some(Err(RtRefusal::Round))));
    assert_eq!(split[3], (WaveDecision::RtResolveBatchElided, Some(Ok(()))));
    // Unknown base: no batch.
    let unknown = decide(&[round(0, 0), round(1, 0)]);
    assert_eq!(unknown[1], (WaveDecision::Barrier, Some(Err(RtRefusal::Round))));
}

/// Control for W12-104b P1-4 under IdRound: a batch a write-after-write was
/// left out of ends with a barrier before a bin of another round, even one
/// that meets no access of the wave.
#[test]
fn control_another_round_ends_the_batch() {
    let round = |k: u64, buffer: u64| DispatchAccess { rt_round: buffer, ..bin(k, true, true) };
    let mut other = DispatchAccess::default();
    other.store_probe = true;
    other.write((0x5800_0000, 4096), (0x7800_0000, 4096));
    other.store_probe = false;
    other.push_from(Origin::Indirect, (0x6100_0000, 12), (0x8100_0000, 12), Kind::Read);
    other.qualify_rt(true, |_, _| true);
    other.require_sole_backing(true, |_, _| true);
    other.rt_round = 0x4100_0000;
    let mut wave = HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true);
    let decisions: Vec<_> = [round(0, 0x4000_0000), round(1, 0x4000_0000), other]
        .iter()
        .map(|access| wave.decide_record(access, RESOLVE, true, false, None).0)
        .collect();
    assert_eq!(decisions, [WaveDecision::First, WaveDecision::RtResolveBatchElided, WaveDecision::Barrier]);
}

/// Control for the wave before a batch under IdRound: round 2 begins beside
/// round 1's store (another view, no conflict), and a later bin of round 2
/// that stores where round 1 did meets the wave as it was when round 2 began.
#[test]
fn control_a_round_meets_the_wave_before_it() {
    let round = |k: u64, buffer: u64| DispatchAccess { rt_round: buffer, ..bin(k, true, true) };
    let mut other = DispatchAccess::default();
    other.store_probe = true;
    other.write((0x5800_0000, 4096), (0x7800_0000, 4096));
    other.store_probe = false;
    other.push_from(Origin::Indirect, (0x6100_0000, 12), (0x8100_0000, 12), Kind::Read);
    other.qualify_rt(true, |_, _| true);
    other.require_sole_backing(true, |_, _| true);
    other.rt_round = 0x4100_0000;
    let mut wave = HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true);
    // No barrier was left out yet, so round 2's first bin runs beside round 1's.
    let decisions: Vec<_> = [round(0, 0x4000_0000), other, round(2, 0x4100_0000)]
        .iter()
        .map(|access| (wave.decide_record(access, RESOLVE, true, false, None).0, wave.last_rt))
        .collect();
    assert_eq!(decisions, [
        (WaveDecision::First, None),
        (WaveDecision::Concurrent, None),
        (WaveDecision::Barrier, Some(Err(RtRefusal::Before))),
    ]);
}

/// R1 review P3: a recycled access (`reset_in_place`, E5 V2 workers) carries
/// no round of the dispatch it held before.
#[test]
fn a_recycled_access_forgets_its_round() {
    let mut access = DispatchAccess { rt_round: 0x4000_0000, ..bin(0, true, true) };
    access.reset_in_place();
    assert_eq!(access.rt_round, 0);
}
