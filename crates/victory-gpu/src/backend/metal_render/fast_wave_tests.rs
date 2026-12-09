//! Differential tests of `VICTORY_METAL_FAST_COMPUTE_PLAN` (F1 and F2)
//! against the default planner: random hazard-heavy encoders (writes,
//! reads, commutative atomics over aliased Metal and title ranges, indirect
//! argument reads, unknown and texture dispatches, particle batches, title
//! barriers, multi-record indirect dispatches) must give the same
//! decisions, conflicts, waves, hoisted grids and emitted steps.


use super::*;
use crate::backend::metal_ccs_summary::AtomicOp;
use crate::backend::metal_fast_plan::{self, PtrMemo};
use crate::backend::metal_submit_plan::{ComputeStep, DispatchGrid, fill_compute_pass_plan};

/// xorshift64*: deterministic, no dependency.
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

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

const SPRITE: &str = "c9da71da01234567";
const DRAW_BATCH: &str = "f8f50ab889abcdef";
const OTHER: &str = "4e7bba07ffbe5625";
const SHADERS: [&str; 3] = [SPRITE, DRAW_BATCH, OTHER];

fn maps() -> [MapRef; 3] {
    [
        MapRef::new(CommutativeMap::Uniform(AtomicOp::Add)),
        MapRef::new(CommutativeMap::Uniform(AtomicOp::UMax)),
        MapRef::new(CommutativeMap::Fields { period: Some(32), fields: vec![(0, AtomicOp::SMin), (4, AtomicOp::SMax)] }),
    ]
}

/// Two title views of one section: titles from 0x1000 and from 0x1200 name
/// the same section bytes, so a pair disjoint by Metal and title range can
/// still meet by backing ([`DispatchAccess::prove_backing`]).
fn two_views(title: GpuRange) -> Backing {
    let offset = if title.start < 0x1200 { title.start - 0x1000 } else { title.start - 0x1200 };
    GpuRange::new(0xF000_0000 + offset, title.end - title.start).map_or(Backing::Private, Backing::Section)
}

/// One random dispatch: a few buffer accesses in a small space (most
/// overlap something), some through a second Metal alias of the title
/// bytes, some huge; now and then unknown, a texture user, a counter, any
/// read, or its accesses named by their backing too.
fn dispatch(rng: &mut Rng, maps: &[MapRef; 3]) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    for _ in 0..rng.below(7) {
        let title = 0x1000 + 4 * rng.below(256);
        let bytes = match rng.below(12) {
            0 => 1 << (10 + rng.below(20)),
            1 => 32 * (1 + rng.below(8)),
            _ => 4 * (1 + rng.below(8)),
        };
        let gpu = if rng.chance(25) { title + 0x10_0000 } else { title };
        let kind = match rng.below(5) {
            0 | 1 => Kind::Read,
            2 => Kind::Write,
            _ => Kind::Atomic(maps[rng.below(3) as usize]),
        };
        let origin = Origin::ALL[rng.below(Origin::COUNT as u64) as usize];
        access.push_from(origin, (gpu, bytes), (title, bytes), kind);
    }
    if rng.chance(4) {
        access.mark(Unknown::NoSummary);
    }
    match rng.below(20) {
        0 => access.texture_read = true,
        1 => access.texture_write = true,
        _ => {}
    }
    access.counter |= rng.chance(5);
    access.any_read |= rng.chance(3);
    if rng.chance(50) {
        access.prove_backing(two_views);
    }
    access
}

/// Every field of the wave's accesses, origin and indirect flag included.
fn snapshot(access: &DispatchAccess) -> Vec<(GpuRange, GpuRange, Kind, Origin, bool, Option<GpuRange>)> {
    access.accesses.iter().map(|a| (a.gpu, a.title, a.kind, a.origin, a.indirect, a.backing)).collect()
}

fn same_flags(a: &DispatchAccess, b: &DispatchAccess) {
    assert_eq!(
        (a.unknown, a.why, a.counter, a.any_read, a.texture_read, a.texture_write, a.typed_buffer, &a.textures),
        (b.unknown, b.why, b.counter, b.any_read, b.texture_read, b.texture_write, b.typed_buffer, &b.textures),
    );
}

#[test]
fn fast_wave_matches_scan_randomized() {
    let maps = maps();
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let (mut barriers, mut elided, mut buffer_conflicts) = (0, 0, 0);
    for round in 0..400 {
        let batch = rng.chance(60);
        let all = rng.chance(30);
        let mut slow = HazardWave { particle_batch_enabled: batch, all, ..HazardWave::default() };
        let mut fast = HazardWave { particle_batch_enabled: batch, all, ..HazardWave::default() }.indexed();
        for step in 0..rng.below(120) {
            if rng.chance(5) {
                slow.clear();
                fast.clear();
                continue;
            }
            let next = dispatch(&mut rng, &maps);
            let shader = SHADERS[rng.below(3) as usize];
            let indirect = rng.chance(40);
            let diagnose = rng.chance(70).then(|| ShaderTag::of(shader));
            // A multi-record indirect dispatch decides each record in turn.
            for _record in 0..1 + rng.below(3) {
                let a = slow.decide_shader(&next, shader, indirect, diagnose);
                let b = fast.decide_shader(&next, shader, indirect, diagnose);
                assert_eq!(a, b, "round {round} step {step}");
                barriers += u64::from(a.0 == WaveDecision::Barrier);
                elided += u64::from(a.0 == WaveDecision::ParticleBatchElided);
                buffer_conflicts += u64::from(matches!(a.1, Some(Conflict::Buffer { .. })));
                assert_eq!(snapshot(&slow.accesses), snapshot(&fast.accesses), "round {round} step {step}");
                same_flags(&slow.accesses, &fast.accesses);
                assert_eq!(slow.batch_pending(), fast.batch_pending());
                assert_eq!(slow.found_all, fast.found_all);
                assert_eq!(slow.before_batch.as_ref().map(snapshot), fast.before_batch.as_ref().map(snapshot));
            }
        }
    }
    // The generator reaches every decision kind and named buffer conflicts.
    assert!(barriers > 1000 && elided > 50 && buffer_conflicts > 200, "{barriers} {elided} {buffer_conflicts}");
}

/// The frame profile's `fast_compute_plan_f1_waves` counts every wave
/// built indexed over a compute series, and nothing with the switch off.
#[test]
fn fast_plan_counts_indexed_waves_only_when_on() {
    let maps = maps();
    for on in [true, false] {
        let mut rng = Rng(0x5eed_0000_f1f1_0001);
        metal_fast_plan::take_hits();
        for _encoder in 0..20 {
            let shader = SHADERS[rng.below(3) as usize];
            let mut wave = HazardWave::of_head_with(shader, false, LoopFast::Off, on);
            for _ in 0..8 {
                wave.decide_shader(&dispatch(&mut rng, &maps), shader, false, None);
            }
        }
        assert_eq!(metal_fast_plan::take_hits(), [if on { 20 } else { 0 }, 0, 0]);
    }
}

#[test]
fn fast_hoist_guard_matches_scan_randomized() {
    let maps = maps();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut overlaps, mut queries) = (0, 0);
    for _ in 0..300 {
        let mut slow = HoistGuard::default();
        let mut fast = HoistGuard::new(true);
        for _ in 0..rng.below(60) {
            match rng.below(10) {
                0 => {
                    slow.clear();
                    fast.clear();
                }
                1..=5 => {
                    let earlier = dispatch(&mut rng, &maps);
                    slow.add(&earlier);
                    fast.add(&earlier);
                }
                _ => {
                    let args = dispatch(&mut rng, &maps);
                    queries += 1;
                    overlaps += u64::from(slow.overlaps(&args));
                    assert_eq!(slow.overlaps(&args), fast.overlaps(&args));
                    assert_eq!(slow.unknown(&args), fast.unknown(&args));
                    assert_eq!(slow.refuses(&args), fast.refuses(&args));
                }
            }
            assert_eq!(slow.earlier_unknown(), fast.earlier_unknown());
            assert_eq!(snapshot(&slow.earlier), snapshot(&fast.earlier));
        }
    }
    assert!(overlaps > 100 && overlaps < queries, "{overlaps}/{queries}");
}

/// One random title dispatch of a model encoder: its accesses, pipeline,
/// grid and native records (0: an indirect dispatch whose translation
/// produced none).
struct Cmd {
    access: DispatchAccess,
    args: DispatchAccess,
    shader: &'static str,
    pipeline: u8,
    heap: Option<u8>,
    indirect: bool,
    records: u64,
    ambient: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Step {
    Pipeline(u8),
    Heap(Option<u8>),
    Barrier,
    Dispatch(usize, u64),
}

/// The live loop of one hazard-ordered compute encoder, as
/// `metal_render`'s compute branch runs it: the interval hoist with the
/// exact guard (`mark_interval_early`, `exact`), the shadow plan's
/// decisions, then the steps: binding diffs, a barrier before each record
/// its wave refuses, the records. `fast`: F1 and F2. Returns the steps,
/// the grids, the shadow decisions and how many times the accesses of a
/// dispatch were listed.
fn plan(cmds: &[Cmd], ops: &[Option<usize>], fast: bool) -> (Vec<Step>, Vec<DispatchGrid>, Vec<WaveDecision>, u64) {
    let mut memo = PtrMemo::<DispatchAccess>::pinned(false);
    plan_with(cmds, ops, fast, if fast { Lister::Memo(&mut memo) } else { Lister::Fresh })
}

/// How [`plan_with`] lists a dispatch's accesses: each time (the default),
/// through an encoder memo (F2, `VICTORY_METAL_COMPUTE_ENCODE_V2`), or
/// through a broken memo (mutants the differential tests must catch).
pub(super) enum Lister<'a> {
    Fresh,
    Memo(&'a mut PtrMemo<DispatchAccess>),
    /// Mutant: keyed by pipeline, not by command.
    ByPipeline(std::collections::HashMap<u8, DispatchAccess>),
    /// Mutant: keyed by position in the encoder's command list and never
    /// emptied between encoders.
    Stale(&'a mut std::collections::HashMap<usize, DispatchAccess>),
}

/// [`plan`] with the F1 index where `index`, listing through `lister`.
fn plan_with(cmds: &[Cmd], ops: &[Option<usize>], index: bool, mut lister: Lister<'_>) -> (Vec<Step>, Vec<DispatchGrid>, Vec<WaveDecision>, u64) {
    let fast = index;
    let mut listed = 0;
    let mut memo = ();
    let base = cmds.as_ptr() as usize;
    let mut collect = |_: &mut (), cmd: &Cmd| -> DispatchAccess {
        let mut list = || {
            listed += 1;
            cmd.access.clone()
        };
        match &mut lister {
            Lister::Fresh => list(),
            Lister::Memo(memo) => memo.get_or_insert_with(cmd, list).clone(),
            Lister::ByPipeline(memo) => memo.entry(cmd.pipeline).or_insert_with(list).clone(),
            Lister::Stale(memo) => {
                let at = (std::ptr::from_ref(cmd) as usize - base) / size_of::<Cmd>();
                memo.entry(at).or_insert_with(list).clone()
            }
        }
    };
    // `mark_interval_early` with `exact`: hoist an indirect dispatch's
    // translation when no earlier dispatch of its interval is unknown or
    // writes its argument bytes; one site per interval.
    let mut grids: Vec<DispatchGrid> = ops.iter().flatten()
        .map(|&n| if cmds[n].indirect { DispatchGrid::Indirect } else { DispatchGrid::Direct }).collect();
    let mut hoist = HoistGuard::new(fast);
    let (mut d, mut collected, mut site_open, mut site_closed) = (0, 0, false, false);
    for (k, op) in ops.iter().enumerate() {
        let Some(n) = *op else {
            hoist.clear();
            (collected, site_open, site_closed) = (k + 1, false, false);
            continue;
        };
        let index = d;
        d += 1;
        if grids[index] != DispatchGrid::Indirect {
            continue;
        }
        while collected < k {
            if let Some(prev) = ops[collected] && !hoist.earlier_unknown() {
                let access = collect(&mut memo, &cmds[prev]);
                hoist.add(&access);
            }
            collected += 1;
        }
        if hoist.unknown(&cmds[n].args) || hoist.overlaps(&cmds[n].args) {
            site_closed = site_open;
        } else if !site_closed {
            grids[index] = DispatchGrid::IndirectEarly;
            site_open = true;
        } else {
            site_closed = site_open;
        }
    }
    let pass_grids = ops.iter().map(|op| match op {
        None => DispatchGrid::Barrier,
        Some(_) => DispatchGrid::Direct,
    });
    let mut title_plan = Vec::new();
    fill_compute_pass_plan(pass_grids, true, true, &mut title_plan);
    let order: Vec<usize> = ops.iter().flatten().copied().collect();
    // The shadow plan's decisions over the same dispatches.
    let mut shadow = Vec::new();
    let mut wave = HazardWave::default();
    if fast {
        wave = wave.indexed();
    }
    for step in &title_plan {
        match *step {
            ComputeStep::Barrier => wave.clear(),
            ComputeStep::Dispatch(i) => {
                let cmd = &cmds[order[i]];
                let access = collect(&mut memo, cmd);
                for _ in 0..cmd.records {
                    shadow.push(wave.decide_shader(&access, cmd.shader, cmd.indirect, None).0);
                }
            }
            _ => unreachable!("title plan"),
        }
    }
    // The live steps.
    let mut steps = Vec::new();
    let (mut pipeline, mut heap) = (None, None);
    let mut wave = HazardWave::default();
    if fast {
        wave = wave.indexed();
    }
    for step in &title_plan {
        match *step {
            ComputeStep::Barrier => {
                steps.push(Step::Barrier);
                wave.clear();
            }
            ComputeStep::Dispatch(i) => {
                let n = order[i];
                let cmd = &cmds[n];
                if pipeline != Some(cmd.pipeline) {
                    pipeline = Some(cmd.pipeline);
                    steps.push(Step::Pipeline(cmd.pipeline));
                }
                if heap != Some(cmd.heap) {
                    heap = Some(cmd.heap);
                    steps.push(Step::Heap(cmd.heap));
                }
                let access = collect(&mut memo, cmd);
                for record in 0..cmd.records {
                    let tag = Some(ShaderTag::of(cmd.shader));
                    if wave.decide_shader(&access, cmd.shader, cmd.indirect, tag).0 == WaveDecision::Barrier {
                        steps.push(Step::Barrier);
                    }
                    steps.push(Step::Dispatch(n, record));
                }
                if cmd.ambient {
                    steps.push(Step::Barrier);
                    wave.clear();
                }
            }
            _ => unreachable!("title plan"),
        }
    }
    (steps, grids, shadow, listed)
}

fn encoder(rng: &mut Rng, maps: &[MapRef; 3]) -> (Vec<Cmd>, Vec<Option<usize>>) {
    let count = 1 + rng.below(40) as usize;
    let cmds: Vec<Cmd> = (0..count).map(|_| {
        let indirect = rng.chance(50);
        let mut args = DispatchAccess::default();
        if indirect {
            let at = 0x1000 + 4 * rng.below(256);
            args.push_from(Origin::Indirect, (at, 12), (at, 12), Kind::Read);
        }
        let mut access = dispatch(rng, maps);
        access.join(&args);
        Cmd {
            access,
            args,
            shader: SHADERS[rng.below(3) as usize],
            pipeline: rng.below(3) as u8,
            heap: rng.chance(80).then(|| rng.below(2) as u8),
            indirect,
            records: if indirect { rng.below(4) } else { 1 },
            ambient: rng.chance(3),
        }
    }).collect();
    // Dispatches in title order, some more than once (one command recorded
    // twice), with title barriers between some.
    let mut ops = Vec::new();
    for n in 0..count {
        if rng.chance(15) {
            ops.push(None);
        }
        ops.push(Some(n));
        if rng.chance(5) {
            ops.push(Some(rng.below(count as u64) as usize));
        }
    }
    (cmds, ops)
}

#[test]
fn fast_plan_emits_the_default_steps_randomized() {
    let maps = maps();
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let (mut slow_lists, mut fast_lists, mut hoisted, mut barriers) = (0, 0, 0, 0);
    for round in 0..500 {
        let (cmds, ops) = encoder(&mut rng, &maps);
        let (slow_steps, slow_grids, slow_shadow, slow_listed) = plan(&cmds, &ops, false);
        let (fast_steps, fast_grids, fast_shadow, fast_listed) = plan(&cmds, &ops, true);
        assert_eq!(slow_grids, fast_grids, "round {round}");
        assert_eq!(slow_shadow, fast_shadow, "round {round}");
        assert_eq!(slow_steps, fast_steps, "round {round}");
        assert!(fast_listed <= slow_listed && fast_listed <= cmds.len() as u64);
        slow_lists += slow_listed;
        fast_lists += fast_listed;
        hoisted += slow_grids.iter().filter(|&&g| g == DispatchGrid::IndirectEarly).count();
        barriers += slow_steps.iter().filter(|s| **s == Step::Barrier).count();
    }
    // The model reaches hoisting and hazard barriers, and F2 lists each
    // dispatch once where the default lists it up to three times.
    assert!(hoisted > 100 && barriers > 1000, "{hoisted} {barriers}");
    assert!(fast_lists * 2 < slow_lists, "{fast_lists} vs {slow_lists}");
}

/// `VICTORY_METAL_COMPUTE_ENCODE_V2=1`: the encoder memo without F2's
/// index (`mark_interval_early` passes the memo alone), its room kept and
/// drained between encoders as `PassScratch::access_memo` is. Every
/// encoder must plan the default's grids, shadow decisions and steps, and
/// list each command at most once.
#[test]
fn encode_v2_memo_emits_the_default_steps_randomized() {
    let maps = maps();
    let mut rng = Rng(0x2440_0000_dead_beef);
    let mut memo = PtrMemo::<DispatchAccess>::pinned(true);
    let (mut slow_lists, mut v2_lists, mut hoisted, mut barriers) = (0, 0, 0, 0);
    for round in 0..800 {
        let (cmds, ops) = encoder(&mut rng, &maps);
        let slow = plan_with(&cmds, &ops, false, Lister::Fresh);
        memo.drain(DispatchAccess::recycle);
        let v2 = plan_with(&cmds, &ops, false, Lister::Memo(&mut memo));
        assert_eq!(slow.1, v2.1, "grids, round {round}");
        assert_eq!(slow.2, v2.2, "shadow decisions, round {round}");
        assert_eq!(slow.0, v2.0, "steps, round {round}");
        assert_eq!(v2.3, memo.computed);
        assert!(v2.3 <= cmds.len() as u64 && v2.3 <= slow.3, "round {round}");
        slow_lists += slow.3;
        v2_lists += v2.3;
        hoisted += slow.1.iter().filter(|&&g| g == DispatchGrid::IndirectEarly).count();
        barriers += slow.0.iter().filter(|s| **s == Step::Barrier).count();
    }
    assert!(hoisted > 100 && barriers > 1000, "{hoisted} {barriers}");
    assert!(v2_lists * 2 < slow_lists, "{v2_lists} vs {slow_lists}");
}

/// The differential test above catches a memo keyed wrongly or kept
/// across encoders: each mutant plans another encoder within 800 rounds.
#[test]
fn encode_v2_memo_mutants_are_caught() {
    let maps = maps();
    for mutant in 0..2 {
        let mut rng = Rng(0x2440_0000_dead_beef);
        let mut stale = std::collections::HashMap::new();
        let caught = (0..800).any(|_| {
            let (cmds, ops) = encoder(&mut rng, &maps);
            let slow = plan_with(&cmds, &ops, false, Lister::Fresh);
            let lister = if mutant == 0 { Lister::ByPipeline(std::collections::HashMap::new()) } else { Lister::Stale(&mut stale) };
            let bad = plan_with(&cmds, &ops, false, lister);
            (slow.0, slow.1, slow.2) != (bad.0, bad.1, bad.2)
        });
        assert!(caught, "mutant {mutant} not caught");
    }
}

/// `VICTORY_METAL_COMPUTE_ENCODE_V2`'s pooled list room: a list built in
/// it is the list built fresh.
#[test]
fn encode_v2_pooled_lists_list_as_fresh() {
    let maps = maps();
    let mut rng = Rng(0x0002_4405);
    for _ in 0..200 {
        let fresh = dispatch(&mut rng, &maps);
        keep_pooled(fresh.accesses.clone());
        let mut pooled = DispatchAccess { accesses: take_pooled(), ..fresh.clone() };
        assert!(pooled.accesses.is_empty());
        for access in &fresh.accesses {
            pooled.accesses.push(*access);
        }
        assert_eq!(format!("{fresh:?}"), format!("{pooled:?}"));
    }
}

/// The particle encoder's shape: one long wave of same-shader emitters
/// over a shared pool, each with its own slice and indirect arguments.
#[test]
fn fast_wave_matches_scan_on_a_long_particle_batch() {
    // `note_all` adds to the process-wide census: keep it from other tests.
    let _census = CONFLICT_ALL_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut slow = HazardWave { particle_batch_enabled: true, all: true, ..HazardWave::default() };
    let mut fast = HazardWave { particle_batch_enabled: true, all: true, ..HazardWave::default() }.indexed();
    for (shader, count, base) in [(SPRITE, 300u64, 0x10_0000u64), (DRAW_BATCH, 200, 0x20_0000)] {
        for emitter in 0..count {
            let mut next = DispatchAccess::default();
            next.write((0x100, 64), (0x100, 64));
            next.read((0x8000, 1 << 16), (0x8000, 1 << 16));
            next.write((base + 64 * emitter, 64), (base + 64 * emitter, 64));
            next.push_from(Origin::Indirect, (0x4_0000 + 12 * emitter, 12), (0x4_0000 + 12 * emitter, 12), Kind::Read);
            let tag = Some(ShaderTag::of(shader));
            assert_eq!(slow.decide_shader(&next, shader, true, tag), fast.decide_shader(&next, shader, true, tag));
            slow.note_all(false, 1);
            fast.note_all(false, 1);
        }
        assert_eq!(snapshot(&slow.accesses), snapshot(&fast.accesses));
    }
    // A reader of one emitter's slice conflicts with the batch in both.
    let reader = {
        let mut reader = DispatchAccess::default();
        reader.read((0x10_0000 + 64 * 7, 4), (0x10_0000 + 64 * 7, 4));
        reader
    };
    assert_eq!(slow.decide_shader(&reader, OTHER, false, None), fast.decide_shader(&reader, OTHER, false, None));
}

/// A wave access first named by a shader read, then again as an indirect
/// argument read (a join hit that sets its indirect flag): a later writer
/// of the same particle batch is still fenced (TLC
/// `mut_index_skips_indirect_flip`; the randomized tests rarely repeat a
/// range exactly).
#[test]
fn fast_wave_keeps_an_indirect_flag_set_by_a_join_hit() {
    for fast in [false, true] {
        let mut wave = HazardWave { particle_batch_enabled: true, ..HazardWave::default() };
        if fast {
            wave = wave.indexed();
        }
        let mut read = DispatchAccess::default();
        read.read((0x100, 12), (0x100, 12));
        let mut args = DispatchAccess::default();
        args.push_from(Origin::Indirect, (0x100, 12), (0x100, 12), Kind::Read);
        let mut writer = DispatchAccess::default();
        writer.write((0x100, 4), (0x100, 4));
        assert_eq!(wave.decide_shader(&read, SPRITE, true, None).0, WaveDecision::First);
        assert_eq!(wave.decide_shader(&args, SPRITE, true, None).0, WaveDecision::Concurrent);
        assert!(wave.accesses.accesses[0].indirect, "fast={fast}");
        assert_eq!(wave.decide_shader(&writer, SPRITE, true, None).0, WaveDecision::Barrier, "fast={fast}");
    }
}

/// W12.3 P2-2: a wave write merged from a plain store and a mixed one (a
/// load and a store through one binding) is no plain store, indexed (F1) or
/// not. In an RT wave the next bin storing the same bytes then keeps its
/// barrier in both, where an index that kept `store_only` would elide it.
#[test]
fn fast_wave_merges_store_only_as_the_scan_does_in_an_rt_wave() {
    const RT: &str = "a5e1000000000000";
    let store = |plain: bool| {
        let mut access = DispatchAccess { store_probe: plain, ..DispatchAccess::default() };
        access.write((0x5000_0000, 4096), (0x7000_0000, 4096));
        access.store_probe = false;
        access.qualify_rt(true, |_, _| true);
        access
    };
    for (first, second) in [(true, false), (false, true), (true, true), (false, false)] {
        let mut slow = DispatchAccess::default();
        slow.join(&store(first));
        slow.join(&store(second));
        let (mut fast, mut index) = (DispatchAccess::default(), WaveIndex::default());
        fast.join_indexed(&store(first), &mut index);
        fast.join_indexed(&store(second), &mut index);
        assert_eq!((slow.accesses.len(), fast.accesses.len()), (1, 1));
        assert_eq!(slow.accesses[0].store_only, first && second);
        assert_eq!(fast.accesses[0].store_only, first && second, "{first} {second}");
    }
    let mut decisions = Vec::new();
    for fast in [false, true] {
        let mut wave = HazardWave { rt_batch: true, ..HazardWave::default() };
        if fast {
            wave = wave.indexed();
        }
        for plain in [true, false] {
            match &mut wave.index {
                Some(index) => wave.accesses.join_indexed(&store(plain), index),
                None => wave.accesses.join(&store(plain)),
            }
        }
        wave.pending = true;
        wave.rt_identity = Some((shader_digest(RT).unwrap(), true, 0));
        decisions.push(wave.decide_shader(&store(true), RT, true, None).0);
    }
    assert_eq!(decisions, [WaveDecision::Barrier; 2]);
}

/// `VICTORY_METAL_ENCODE_LOOP_FAST` (W12-158): a lazily indexed wave, an
/// eagerly indexed one (F1) and the scan give the same decisions, conflicts,
/// wave lists and batch state, over waves long enough to cross
/// `LAZY_INDEX_AT` many times and short ones that never do, with title
/// barriers, particle batches and multi-record dispatches.
#[test]
fn lazy_wave_matches_scan_and_index_randomized() {
    use super::fast_wave::LAZY_INDEX_AT;
    let maps = maps();
    let mut rng = Rng(0x0dd1_5ea5_e5ca_1ab1);
    let (mut crossed, mut barriers, mut buffer_conflicts) = (0, 0, 0);
    for round in 0..600 {
        let batch = rng.chance(60);
        let all = rng.chance(30);
        let make = || HazardWave { particle_batch_enabled: batch, all, ..HazardWave::default() };
        // Small thresholds cross often; the production one too, in long waves.
        let at = [1, 2, 5, 9, 16, 33, LAZY_INDEX_AT][rng.below(7) as usize];
        let (mut scan, mut eager, mut lazy) = (make(), make().indexed(), make().lazy_from(at));
        // Long rounds draw fewer barriers so waves cross the threshold.
        let clear_pct = if round % 3 == 0 { 1 } else { 6 };
        for step in 0..rng.below(240) {
            if rng.chance(clear_pct) {
                scan.clear();
                eager.clear();
                lazy.clear();
                continue;
            }
            let next = dispatch(&mut rng, &maps);
            let shader = SHADERS[rng.below(3) as usize];
            let indirect = rng.chance(40);
            let diagnose = rng.chance(70).then(|| ShaderTag::of(shader));
            for _record in 0..1 + rng.below(3) {
                let a = scan.decide_shader(&next, shader, indirect, diagnose);
                let b = eager.decide_shader(&next, shader, indirect, diagnose);
                let c = lazy.decide_shader(&next, shader, indirect, diagnose);
                assert_eq!(a, b, "round {round} step {step}");
                assert_eq!(a, c, "round {round} step {step}");
                barriers += u64::from(a.0 == WaveDecision::Barrier);
                buffer_conflicts += u64::from(matches!(a.1, Some(Conflict::Buffer { .. })));
                assert_eq!(snapshot(&scan.accesses), snapshot(&lazy.accesses), "round {round} step {step}");
                same_flags(&scan.accesses, &lazy.accesses);
                assert_eq!(scan.batch_pending(), lazy.batch_pending());
                assert_eq!(scan.found_all, lazy.found_all);
                assert_eq!(scan.before_batch.as_ref().map(snapshot), lazy.before_batch.as_ref().map(snapshot));
                // Indexed exactly from the threshold on.
                assert_eq!(lazy.index.is_some(), lazy.accesses.accesses.len() >= at, "round {round} step {step}");
                crossed += u64::from(lazy.index.is_some());
            }
        }
    }
    assert!(crossed > 2_000 && barriers > 1_000 && buffer_conflicts > 200, "{crossed} {barriers} {buffer_conflicts}");
}

/// The lazy index after a barrier reuses the kept one (`spare`) and indexes
/// only the new wave: a stale position would name an access of the old
/// wave and break the scan's answers.
#[test]
fn lazy_wave_reuses_its_index_across_barriers() {
    let maps = maps();
    let mut rng = Rng(7);
    let mut scan = HazardWave::default();
    let mut lazy = HazardWave::default().lazy();
    for wave in 0..40 {
        // Disjoint reads only: the wave grows past the threshold.
        for k in 0..300u64 {
            let mut next = DispatchAccess::default();
            let at = 0x10_0000 * (1 + wave) + 0x100 * k;
            next.read((at, 64), (at, 64));
            assert_eq!(scan.decide_shader(&next, OTHER, false, None), lazy.decide_shader(&next, OTHER, false, None));
        }
        assert!(lazy.index.is_some());
        // A random dispatch against the full wave, then a title barrier.
        let next = dispatch(&mut rng, &maps);
        assert_eq!(scan.decide_shader(&next, OTHER, false, None), lazy.decide_shader(&next, OTHER, false, None));
        scan.clear();
        lazy.clear();
        assert!(lazy.index.is_none() && lazy.spare.is_some());
    }
}

/// `shadow`: the live wave plans as the scan (its answers unchanged) and
/// its lazy twin agrees on every decision (`mismatch` stays 0).
#[test]
fn shadow_twin_agrees_and_leaves_the_live_plan_alone() {
    let maps = maps();
    let mut rng = Rng(0x5eed);
    let (_, mismatch_before) = super::fast_wave::shadow_counts();
    let mut scan = HazardWave { particle_batch_enabled: true, ..HazardWave::default() };
    let mut shadowed = HazardWave { particle_batch_enabled: true, ..HazardWave::default() }.shadowed();
    // A small threshold, so the twin plans indexed waves too.
    shadowed.twin.as_mut().expect("twin").lazy_at = Some(3);
    let mut checked = 0;
    for step in 0..20_000 {
        if rng.chance(2) {
            scan.clear();
            shadowed.clear();
            continue;
        }
        let next = dispatch(&mut rng, &maps);
        let shader = SHADERS[rng.below(3) as usize];
        let indirect = rng.chance(40);
        let a = scan.decide_shader(&next, shader, indirect, None);
        let b = shadowed.decide_shader(&next, shader, indirect, None);
        assert_eq!(a, b, "step {step}");
        assert_eq!(snapshot(&scan.accesses), snapshot(&shadowed.accesses));
        checked += 1;
    }
    assert!(checked > 15_000);
    let twin = shadowed.twin.as_ref().expect("twin");
    assert!(twin.lazy_at.is_some() && twin.split_shadow && shadowed.lazy_at.is_none());
    // Other tests share the counters; none of them mismatches.
    assert_eq!(super::fast_wave::shadow_counts().1, mismatch_before);
}

#[test]
fn loop_fast_parses_its_values() {
    use super::fast_wave::LoopFast;
    for (value, mode) in [
        (None, LoopFast::Off), (Some("0"), LoopFast::Off), (Some("off"), LoopFast::Off), (Some(""), LoopFast::Off),
        (Some("1"), LoopFast::On), (Some(" ON "), LoopFast::On), (Some("true"), LoopFast::On),
        (Some("shadow"), LoopFast::Shadow), (Some(" Shadow"), LoopFast::Shadow),
    ] {
        assert_eq!(LoopFast::parse(value), mode, "{value:?}");
    }
}
