//! Differential tests of `VICTORY_METAL_HAZARD_WAVE_FAST` (W12-176) against
//! the default planner: random hazard-heavy encoders (writes, reads,
//! commutative atomics over aliased Metal, title and section ranges,
//! indirect argument reads, store-only writes, typed buffer views, unknown,
//! any-read and texture dispatches, particle and ray-resolve batches, title
//! barriers, narrow barriers, lazy and eager indexes) must give the same
//! decisions, conflicts, barrier scopes, narrow debts and wave lists; and
//! `push_from` the same lists with and without its filter. Under `2`
//! (W12-190) too: probes prepared once per decision, lists recycled.


use super::hazard_fast::{Dedup, HazardFast, HotRows};
use super::*;
use crate::backend::metal_ccs_summary::AtomicOp;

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

const SHADERS: [&str; 3] = ["c9da71da01234567", "f8f50ab889abcdef", "4e7bba07ffbe5625"];

fn maps() -> [MapRef; 3] {
    [
        MapRef::new(CommutativeMap::Uniform(AtomicOp::Add)),
        MapRef::new(CommutativeMap::Uniform(AtomicOp::UMax)),
        MapRef::new(CommutativeMap::Fields { period: Some(32), fields: vec![(0, AtomicOp::SMin), (4, AtomicOp::SMax)] }),
    ]
}

/// Titles from 0x1000 and from 0x1200 name the same section bytes.
fn two_views(title: GpuRange) -> Backing {
    let offset = if title.start < 0x1200 { title.start - 0x1000 } else { title.start - 0x1200 };
    GpuRange::new(0xF000_0000 + offset, title.end - title.start).map_or(Backing::Private, Backing::Section)
}

type Raw = Vec<(Origin, (u64, u64), (u64, u64), Kind)>;

fn raw(rng: &mut Rng, maps: &[MapRef; 3], spread: u64) -> Raw {
    (0..rng.below(9)).map(|_| {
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
        (Origin::ALL[rng.below(Origin::COUNT as u64) as usize], (gpu, bytes), (title, bytes), kind)
    }).collect()
}

/// A list made under `mode` as the encode loop makes one: the mode kept
/// by the list ([`Dedup::of`]), each access through `push_from`.
fn build(raw: &Raw, mode: HazardFast, store_probe: bool) -> DispatchAccess {
    let mut access = DispatchAccess { store_probe, dedup: Dedup::of(mode), ..DispatchAccess::default() };
    for &(origin, gpu, title, kind) in raw {
        access.push_from(origin, gpu, title, kind);
    }
    access.store_probe = false;
    access
}

fn dispatch(rng: &mut Rng, maps: &[MapRef; 3], spread: u64) -> DispatchAccess {
    let mut access = build(&raw(rng, maps, spread), HazardFast::Off, rng.chance(30));
    if rng.chance(4) {
        access.mark(Unknown::NoSummary);
    }
    match rng.below(20) {
        0 => access.texture_read = true,
        1 => access.texture_write = true,
        _ => {}
    }
    access.typed_buffer |= rng.chance(6);
    access.counter |= rng.chance(5);
    access.any_read |= rng.chance(3);
    access.rt_resolve = rng.chance(40);
    access.rt_backed = rng.chance(80);
    if rng.chance(50) {
        access.prove_backing(two_views);
    }
    access
}

/// A default wave and its fast copy under the same switches, both
/// recording their first conflicts ([`HazardWave::same_state`] compares
/// them) and counting nothing.
fn pair(rng: &mut Rng, v2: bool) -> (HazardWave, HazardWave) {
    let (batch, rt, narrow) = (rng.chance(40), rng.chance(30), rng.chance(60));
    let how = rng.below(6);
    let wave = |fast: bool| {
        let wave = HazardWave {
            particle_batch_enabled: batch,
            rt_batch: rt,
            narrow_barriers: narrow,
            split_shadow: true,
            lazy_twin: true,
            hot: fast.then(|| Box::new(HotRows::new(v2))),
            ..HazardWave::default()
        };
        match how {
            0 => wave,
            1 => wave.indexed(),
            2 => wave.lazy(),
            _ => wave.lazy_from(4 + how as usize),
        }
    };
    (wave(false), wave(true))
}

#[test]
fn hazard_fast_wave_matches_default_randomized() {
    wave_matches_default_randomized(false);
}

#[test]
fn hazard_fast_v2_wave_matches_default_randomized() {
    wave_matches_default_randomized(true);
}

fn wave_matches_default_randomized(v2: bool) {
    let maps = maps();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ u64::from(v2));
    let (mut barriers, mut narrow, mut buffer, mut concurrent, mut elided) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for round in 0..1500 {
        let (mut slow, mut fast) = pair(&mut rng, v2);
        let spread = [16, 256, 4096][rng.below(3) as usize];
        for step in 0..rng.below(80) {
            if rng.chance(4) {
                slow.clear();
                fast.clear();
                continue;
            }
            let next = dispatch(&mut rng, &maps, spread);
            let shader = SHADERS[rng.below(3) as usize];
            let indirect = rng.chance(50);
            let diagnose = rng.chance(70).then(|| ShaderTag::of(shader));
            for record in 0..1 + rng.below(3) {
                let a = slow.decide_record(&next, shader, indirect, record > 0, diagnose);
                let b = fast.decide_record(&next, shader, indirect, record > 0, diagnose);
                assert_eq!(a, b, "round {round} step {step}");
                assert_eq!(slow.barrier_buffers_only(), fast.barrier_buffers_only(), "round {round} step {step}");
                assert!(fast.same_state(&slow), "round {round} step {step}");
                assert!(fast.hot_in_step(), "round {round} step {step}");
                assert!(!fast.hot.as_ref().is_some_and(|hot| hot.ready()), "round {round} step {step}: probes outlive their decision");
                assert_eq!(slow.batch_pending(), fast.batch_pending());
                barriers += u64::from(a.0 == WaveDecision::Barrier);
                narrow += u64::from(a.0 == WaveDecision::Barrier && slow.barrier_buffers_only());
                buffer += u64::from(matches!(a.1, Some(Conflict::Buffer { .. })));
                concurrent += u64::from(a.0 == WaveDecision::Concurrent);
                elided += u64::from(matches!(a.0, WaveDecision::ParticleBatchElided | WaveDecision::RtResolveBatchElided));
            }
        }
    }
    // Every outcome the fast scan can change is exercised.
    assert!(barriers > 5_000 && narrow > 500 && buffer > 2_000 && concurrent > 5_000 && elided > 100,
        "barriers={barriers} narrow={narrow} buffer={buffer} concurrent={concurrent} elided={elided}");
}

#[test]
fn hazard_fast_push_from_matches_default_randomized() {
    let maps = maps();
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for round in 0..20_000 {
        let spread = [2, 16, 4096][rng.below(3) as usize];
        let mut raw = raw(&mut rng, &maps, spread);
        // Repeats of earlier accesses, with other origins.
        for _ in 0..rng.below(4) {
            let at = rng.below(raw.len().max(1) as u64) as usize;
            let origin = Origin::ALL[rng.below(Origin::COUNT as u64) as usize];
            if let Some((_, gpu, title, kind)) = raw.get(at).cloned() {
                raw.push((origin, gpu, title, kind));
            }
        }
        let probe = rng.chance(30);
        let off = build(&raw, HazardFast::Off, probe);
        for mode in [HazardFast::On, HazardFast::Shadow, HazardFast::V2, HazardFast::ShadowV2] {
            let on = build(&raw, mode, probe);
            assert!(on.same_list(&off), "round {round} {mode:?}");
            assert_eq!(on.accesses.iter().map(|a| a.store_only).collect::<Vec<_>>(), off.accesses.iter().map(|a| a.store_only).collect::<Vec<_>>());
            assert_eq!(on.dedup.len as usize, on.accesses.len());
            // The next list starts from this one's room, never its accesses.
            if mode.v2() {
                hazard_fast::keep_spare(on.accesses);
            }
        }
    }
}

#[test]
fn hazard_fast_push_from_falls_back_when_the_filter_is_stale() {
    let mut access = DispatchAccess::default();
    access.accesses.push(Access {
        gpu: GpuRange::new(0x100, 16).unwrap(), title: GpuRange::new(0x100, 16).unwrap(), kind: Kind::Read,
        origin: Origin::Slot, indirect: false, backing: None, store_only: false,
    });
    // The filter has not seen the pushed access: the search must find it.
    access.push_from_in(HazardFast::On, Origin::Indirect, (0x100, 16), (0x100, 16), Kind::Read);
    assert_eq!(access.accesses.len(), 1);
    assert!(access.accesses[0].indirect);
    assert_eq!(access.dedup.len, 0);
}

#[test]
fn hazard_fast_shadow_twin_agrees_and_leaves_the_live_plan_alone() {
    let maps = maps();
    let mut rng = Rng(0x0dd_ba11_cafe_f00d);
    let (_, mismatch_before) = hazard_fast::shadow_counts();
    for round in 0..400 {
        let narrow = rng.chance(50);
        let mode = if round % 2 == 0 { HazardFast::Shadow } else { HazardFast::ShadowV2 };
        let mut live = HazardWave::default().narrowed(narrow).lazy_from(6).with_fast(mode);
        let mut plain = HazardWave::default().narrowed(narrow).lazy_from(6);
        assert!(live.fast_twin.as_deref().is_some_and(|t| t.hot.as_ref().is_some_and(|h| h.v2.is_some() == mode.v2())
            && t.lazy_twin && t.narrow_barriers == narrow && t.lazy_at == Some(6)));
        assert!(live.hot.is_none());
        for _ in 0..rng.below(40) {
            if rng.chance(5) {
                live.clear();
                plain.clear();
                continue;
            }
            let next = dispatch(&mut rng, &maps, 64);
            let a = live.decide_shader(&next, SHADERS[2], false, None);
            let b = plain.decide_shader(&next, SHADERS[2], false, None);
            assert_eq!(a, b);
            assert_eq!(live.barrier_buffers_only(), plain.barrier_buffers_only());
        }
    }
    let (checked, mismatch) = hazard_fast::shadow_counts();
    assert!(checked > 0);
    assert_eq!(mismatch, mismatch_before);
}

#[test]
fn hazard_fast_shadow_notices_a_twin_that_drifts() {
    let mut live = HazardWave::default().with_fast(HazardFast::Shadow);
    let mut next = DispatchAccess::default();
    next.write((0x4000, 64), (0x4000, 64));
    live.decide_shader(&next, SHADERS[2], false, None);
    // A row the list does not hold: the twin's state is no longer the wave's.
    let twin = live.fast_twin.as_deref_mut().expect("twin");
    let mut other = DispatchAccess::default();
    other.read((0x9000, 4), (0x9000, 4));
    *twin.hot.as_deref_mut().expect("rows") = HotRows::of_in(&other.accesses, false);
    assert!(!twin.hot_in_step());
}

#[test]
fn hazard_fast_rows_take_no_backing_as_meeting_none() {
    // A read whose backing is missing never meets a store by backing,
    // however the store's section bytes lie; one with backing does.
    let store = |backing: Option<(u64, u64)>| Access {
        gpu: GpuRange::new(0x10_0000, 64).unwrap(), title: GpuRange::new(0x20_0000, 64).unwrap(), kind: Kind::Write,
        origin: Origin::Slot, indirect: false, backing: backing.and_then(|(s, l)| GpuRange::new(s, l)), store_only: false,
    };
    let read = |backing: Option<(u64, u64)>| Access { kind: Kind::Read, gpu: GpuRange::new(0x30_0000, 4).unwrap(), title: GpuRange::new(0x40_0000, 4).unwrap(), ..store(backing) };
    for (wave, next, meets) in [
        (Some((0x1, 0x100)), None, false),
        (None, Some((0x1, 0x100)), false),
        (Some((0x80, 0x100)), Some((0x100, 4)), true),
        (Some((0x80, 0x100)), Some((0x180, 4)), false),
    ] {
        let wave = [store(wave)];
        let next = [read(next)];
        assert_eq!(next[0].overlaps(&wave[0]), meets);
        for v2 in [false, true] {
            let mut hot = HotRows::of_in(&wave, v2);
            assert_eq!(hot.first_buffer_conflict(&wave, &next).is_some(), meets, "v2={v2}");
            hot.done();
        }
    }
}

#[test]
fn hazard_wave_fast_parses_its_values() {
    for (value, mode) in [
        (None, HazardFast::V2), (Some("0"), HazardFast::Off), (Some("off"), HazardFast::Off), (Some(""), HazardFast::V2), (Some("  "), HazardFast::V2),
        (Some("1"), HazardFast::On), (Some(" ON "), HazardFast::On), (Some("true"), HazardFast::On),
        (Some("shadow"), HazardFast::Shadow), (Some("Shadow"), HazardFast::Shadow),
        (Some("2"), HazardFast::V2), (Some(" 2 "), HazardFast::V2), (Some("shadow2"), HazardFast::ShadowV2), (Some("3"), HazardFast::Off),
    ] {
        assert_eq!(HazardFast::parse(value), mode, "{value:?}");
    }
}

/// One frame of W12-176's micro-benchmark: 2,600 compute dispatches in
/// encoders of waves of 1 to 16 dispatches (half of 1 or 2, a fifth of 7
/// to 16; 4 to 24 accesses each, mostly
/// reads of distinct buffers, a shared atomic counter now and then), each
/// wave's first dispatch reading a store of the wave before (a barrier),
/// and now and then a particle wave of 64 to 200 accesses.
fn bench_frame(rng: &mut Rng, maps: &[MapRef; 3]) -> Vec<Vec<Raw>> {
    let mut encoders = Vec::new();
    let mut total = 0;
    while total < 2_600 {
        let base = 0x1_0000_0000 * (1 + rng.below(64));
        let mut encoder: Vec<Raw> = Vec::new();
        // Each wave's first dispatch reads what the last dispatch of the
        // wave before stored (its output buffer): a barrier.
        let out = |group: u64, d: u64| base + 0x8000_0000 + 0x1_0000 * (64 * group + d);
        for group in 0..1 + rng.below(6) {
            let particle = rng.chance(8);
            let dispatches = match rng.below(10) {
                _ if particle => 4 + rng.below(8),
                0..=4 => 1 + rng.below(2),
                5..=7 => 3 + rng.below(4),
                _ => 7 + rng.below(10),
            };
            for d in 0..dispatches {
                let n = if particle { 16 + rng.below(10) } else { 3 + rng.below(20) };
                let mut raw: Raw = (0..n).map(|k| {
                    let title = base + 0x1000 * (k + 16 * rng.below(65_536));
                    let bytes = 256 * (1 + rng.below(16));
                    let kind = match rng.below(8) {
                        0..=6 => Kind::Read,
                        _ => Kind::Atomic(maps[0]),
                    };
                    (Origin::Slot, (title + 0x4000_0000, bytes), (title, bytes), kind)
                }).collect();
                if rng.chance(10) {
                    raw.push((Origin::Counter, (base + 0x400, 4), (base + 0x400, 4), Kind::Atomic(maps[0])));
                }
                if d == 0 && group > 0 {
                    raw.push((Origin::Slot, (out(group - 1, 63) + 0x4000_0000, 256), (out(group - 1, 63), 256), Kind::Read));
                }
                let at = out(group, if d + 1 == dispatches { 63 } else { d });
                raw.push((Origin::Slot, (at + 0x4000_0000, 256), (at, 256), Kind::Write));
                encoder.push(raw);
            }
            total += dispatches as usize;
        }
        encoders.push(encoder);
    }
    encoders
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

/// `cargo test -p victory-gpu --release --lib hazard_wave_fast_bench -- --ignored --nocapture`
/// (devbox: under `bench-run`). The default and `VICTORY_METAL_HAZARD_WAVE_FAST=1`
/// interleaved (A B A B), with `ENCODE_LOOP_FAST=1` (lazy index) and
/// `NARROW_CS_BARRIER=1` waves as production plans them; medians.
#[test]
#[ignore = "micro-benchmark"]
fn hazard_wave_fast_bench() {
    use std::time::Instant;
    let maps = maps();
    let mut rng = Rng(0x5eed_0176_dead_beef);
    let frames: Vec<_> = (0..4).map(|_| bench_frame(&mut rng, &maps)).collect();
    let dispatches: usize = frames.iter().map(|f| f.iter().map(Vec::len).sum::<usize>()).sum();
    let accesses: usize = frames.iter().flatten().flatten().map(Vec::len).sum();
    let built: Vec<Vec<DispatchAccess>> = frames.iter().flatten().map(|e| e.iter().map(|r| build(r, HazardFast::Off, false)).collect()).collect();
    let wave = |mode: HazardFast| {
        HazardWave { narrow_barriers: true, ..HazardWave::default() }.lazy().with_fast(mode)
    };
    let mut counts = [0u64; 4];
    let mut max_wave = 0;
    for e in &built {
        let mut w = wave(HazardFast::Off);
        for d in e {
            let (decision, _) = w.decide_shader(d, SHADERS[2], false, None);
            counts[match decision { WaveDecision::First => 0, WaveDecision::Barrier if w.barrier_buffers_only() => 3, WaveDecision::Barrier => 1, _ => 2 }] += 1;
            max_wave = max_wave.max(w.accesses.accesses.len());
        }
    }
    println!("dispatches={dispatches} ({} frames of 2,600) accesses/dispatch={:.1} first={} barrier={} narrow={} concurrent={} max_wave_accesses={max_wave}",
        frames.len(), accesses as f64 / dispatches as f64, counts[0], counts[1], counts[3], counts[2]);
    // Each encoder's input is touched before it is timed, as the encode
    // loop decides a dispatch it has just collected: the frame set does not
    // fit the caches, and a cold read of it would time DRAM.
    let warm = |e: &[DispatchAccess]| e.iter().flat_map(|d| &d.accesses).fold(0u64, |a, x| a ^ x.gpu.start ^ x.title.end);
    let warm_raw = |e: &[Raw]| e.iter().flatten().fold(0u64, |a, x| a ^ x.1.0 ^ x.2.1);
    let reps = 9;
    let per = |ns: u128| ns as f64 / dispatches as f64;
    let mut push = [Vec::new(), Vec::new(), Vec::new()];
    let mut decide = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for rep in 0..reps + 1 {
        for (i, mode) in [HazardFast::Off, HazardFast::On, HazardFast::V2].into_iter().enumerate() {
            let mut ns = 0;
            for e in frames.iter().flatten() {
                std::hint::black_box(warm_raw(e));
                let start = Instant::now();
                for r in e {
                    let list = std::hint::black_box(build(r, mode, false));
                    // `2`: the encode loop recycles each list once decided
                    // (`DispatchAccess::recycle`).
                    if mode.v2() {
                        hazard_fast::keep_spare(list.accesses);
                    }
                }
                ns += start.elapsed().as_nanos();
            }
            if rep > 0 {
                push[i].push(per(ns));
            }
        }
        for (i, mode) in [HazardFast::Off, HazardFast::On, HazardFast::Shadow, HazardFast::V2, HazardFast::ShadowV2].into_iter().enumerate() {
            let mut ns = 0;
            for e in &built {
                std::hint::black_box(warm(e));
                let start = Instant::now();
                let mut w = wave(mode);
                for d in e {
                    std::hint::black_box(w.decide_shader(d, SHADERS[2], false, None));
                }
                drop(std::hint::black_box(w));
                ns += start.elapsed().as_nanos();
            }
            if rep > 0 {
                decide[i].push(per(ns));
            }
        }
    }
    let row = |label: &str, ns: f64| println!("{label:<34} {ns:>8.1} ns/dispatch {:>7.3} ms/2600", ns * 2_600.0 / 1e6);
    let [push_off, push_on, push_v2] = push.map(median);
    let [off, on, shadow, v2, shadow2] = decide.map(median);
    row("push_from (off)", push_off);
    row("push_from (HAZARD_WAVE_FAST=1)", push_on);
    row("push_from (HAZARD_WAVE_FAST=2)", push_v2);
    row("decide+join (off, lazy+narrow)", off);
    row("decide+join (HAZARD_WAVE_FAST=1)", on);
    row("decide+join (HAZARD_WAVE_FAST=2)", v2);
    row("decide+join (shadow)", shadow);
    row("decide+join (shadow2)", shadow2);
    row("push+decide+join (off)", push_off + off);
    row("push+decide+join (HAZARD_WAVE_FAST=1)", push_on + on);
    row("push+decide+join (HAZARD_WAVE_FAST=2)", push_v2 + v2);
    // Crossover: one barrier-free wave of `n` dispatches of 14 disjoint
    // accesses each, one in eight a store (the wave holds 14 n at its end),
    // scanned by the fast wave without an index and indexed from 256.
    for n in [4usize, 8, 16, 32, 64, 128] {
        let mut rng = Rng(0x7);
        let wave_of: Vec<DispatchAccess> = (0..n as u64).map(|d| {
            let mut a = DispatchAccess::default();
            for k in 0..14u64 {
                let at = 0x100_0000 * (d + 1) + 0x1000 * k + 0x10_0000_0000 * rng.below(64);
                if k % 8 == 7 { a.write((at + 0x4000_0000, 512), (at, 512)) } else { a.read((at + 0x4000_0000, 512), (at, 512)) }
            }
            a
        }).collect();
        let mut row = format!("wave of {n:>3} dispatches:");
        for (label, at) in [("lazy256", 256), ("lazy1024", 1024), ("scan", usize::MAX)] {
            let reps = 20_000 / n;
            let start = Instant::now();
            for _ in 0..reps {
                let mut w = HazardWave { hot: Some(Box::default()), lazy_at: Some(at), ..HazardWave::default() };
                if at == 256 {
                    // Index from 256 as the default lazy wave does.
                    w.lazy_at = Some(usize::MAX);
                }
                for d in &wave_of {
                    std::hint::black_box(w.decide_shader(d, SHADERS[2], false, None));
                    if at == 256 && w.index.is_none() && w.accesses.accesses.len() >= 256 {
                        w.index = Some(fast_wave::index_of(WaveIndex::default(), &w.accesses.accesses));
                    }
                }
            }
            let ns = start.elapsed().as_nanos() as f64 / (reps * n) as f64;
            row += &format!(" {label}={ns:>7.1}");
        }
        println!("{row} ns/dispatch");
    }
    println!("speedup push={:.2}x decide+join={:.2}x combined={:.2}x", push_off / push_on, off / on, (push_off + off) / (push_on + on));
    println!("speedup (2) push={:.2}x decide+join={:.2}x combined={:.2}x", push_off / push_v2, off / v2, (push_off + off) / (push_v2 + v2));
}

/// Two wave atomics of the same ranges and origin under different maps
/// give the same diagnostic: the first pair is told apart by its
/// positions (W12-176b), and the fast scan finds the default's.
#[test]
fn hazard_fast_first_pair_names_the_atomic_that_does_not_commute() {
    let [add, umax, _] = maps();
    let atomics = |maps: &[&MapRef]| {
        let mut a = DispatchAccess::default();
        for map in maps {
            a.push_from_in(HazardFast::Off, Origin::Slot, (0x8000, 64), (0x8000, 64), Kind::Atomic(**map));
        }
        a
    };
    let next = atomics(&[&add]);
    let (mut slow, mut fast) = (HazardWave::default(), HazardWave { hot: Some(Box::default()), ..HazardWave::default() });
    for wave in [&mut slow, &mut fast] {
        // Track first conflicts as a twin does.
        wave.lazy_twin = true;
        wave.split_shadow = true;
        assert_eq!(wave.decide_shader(&atomics(&[&add, &umax]), SHADERS[2], false, None).0, WaveDecision::First);
        assert_eq!(wave.accesses.accesses.len(), 2);
        assert_eq!(wave.decide_shader(&next, SHADERS[2], false, None).0, WaveDecision::Barrier);
        // The `UMax` atomic, second in the wave, meets the next `Add`.
        assert_eq!(wave.first_at, Some((1, 0)));
    }
    // The diagnostic of either wave atomic against the next is one.
    let wave = atomics(&[&add, &umax]).accesses;
    assert!(Conflict::buffer(&wave[0], &next.accesses[0]) == Conflict::buffer(&wave[1], &next.accesses[0]));
    assert!(matches!(fast.first, Some(Conflict::Buffer { .. })) && fast.first == slow.first);
    assert!(fast.same_state(&slow));
    fast.first_at = Some((0, 0));
    assert!(!fast.same_state(&slow));
}

/// `HotRows::same` compares every field the rows keep: a drift in the
/// stores' positions or rows, or in either page filter, is a mismatch.
#[test]
fn hazard_fast_rows_compare_stores_and_page_filters() {
    let mut list = DispatchAccess::default();
    list.read((0x1_0000, 64), (0x1_0000, 64));
    list.write((0x5_0000, 64), (0x5_0000, 64));
    list.read((0x9_0000, 64), (0x9_0000, 64));
    let wave = list.accesses;
    let hot = HotRows::of_in(&wave, false);
    assert!(hot.same(&wave));
    for (name, drift) in HotRows::drifts() {
        let mut drifted = hot.clone();
        drift(&mut drifted);
        assert!(!drifted.same(&wave), "{name}");
    }
}

/// One wave past the 1,024 accesses from which a fast wave indexes
/// (`hazard_fast::INDEX_AT`): disjoint reads, commuting atomics on a shared
/// counter and repeats (dedup joins), then stores that meet the early
/// reads and the barriers they end in. The default lazy wave (indexed
/// from 256), the fast one and a shadowed one decide alike before and
/// after the promotion; the fast wave keeps no rows once indexed.
#[test]
fn hazard_fast_promotes_past_1024_accesses_as_the_default_decides() {
    promotes_past_1024(false);
}

/// [`hazard_fast_promotes_past_1024_accesses_as_the_default_decides`]
/// under `2` and `shadow2` (W12-190).
#[test]
fn hazard_fast_v2_promotes_past_1024_accesses_as_the_default_decides() {
    promotes_past_1024(true);
}

fn promotes_past_1024(v2: bool) {
    let [add, ..] = maps();
    let mut rng = Rng(0x0176_b0b0_1024_cafe);
    let (_, mismatch_before) = hazard_fast::shadow_counts();
    let mut slow = HazardWave { split_shadow: true, lazy_twin: true, ..HazardWave::default() }.narrowed(true).lazy();
    let hot = HotRows::new(v2);
    let mut fast = HazardWave { split_shadow: true, lazy_twin: true, hot: Some(Box::new(hot)), ..HazardWave::default() }.narrowed(true).lazy();
    let mut live = HazardWave::default().narrowed(true).lazy().with_fast(if v2 { HazardFast::ShadowV2 } else { HazardFast::Shadow });
    let read_at = |k: u64| 0x10_0000 + 0x1_0000 * k;
    let mut pushed = 0u64;
    let (mut promoted, mut joins_after, mut barriers_after) = (false, 0u32, 0u32);
    for step in 0..260u64 {
        let mut next = DispatchAccess::default();
        if step < 200 {
            // Six new disjoint reads, a repeat of an earlier one and the
            // shared counter: 1,200 distinct reads by the end.
            for _ in 0..6 {
                next.read((read_at(pushed) + 0x4000_0000, 256), (read_at(pushed), 256));
                pushed += 1;
            }
            let again = read_at(rng.below(pushed));
            next.read((again + 0x4000_0000, 256), (again, 256));
            next.push_from_in(HazardFast::Off, Origin::Counter, (0x400, 4), (0x400, 4), Kind::Atomic(add));
        } else {
            // A store over an early read (a barrier), or a fresh read.
            let k = rng.below(pushed);
            if rng.chance(50) {
                next.write((read_at(k) + 0x4000_0000, 64), (read_at(k), 64));
            } else {
                next.read((0x8000_0000 + 0x1000 * step, 64), (0x8000_0000 + 0x1000 * step, 64));
            }
        }
        let indexed = fast.index.is_some();
        let a = slow.decide_shader(&next, SHADERS[2], false, None);
        let b = fast.decide_shader(&next, SHADERS[2], false, None);
        let c = live.decide_shader(&next, SHADERS[2], false, None);
        assert_eq!(a, b, "step {step}");
        assert_eq!(a, c, "step {step}");
        assert_eq!(slow.barrier_buffers_only(), fast.barrier_buffers_only(), "step {step}");
        assert!(fast.same_state(&slow), "step {step}");
        assert!(fast.hot_in_step(), "step {step}");
        // A wave only grows until its barrier: the fast one indexes at
        // 1,024 accesses, the default from 256.
        let len = fast.accesses.accesses.len();
        assert_eq!(fast.index.is_some(), len >= hazard_fast::INDEX_AT, "step {step} len {len}");
        assert_eq!(slow.index.is_some(), len >= fast_wave::LAZY_INDEX_AT, "step {step} len {len}");
        if fast.index.is_some() {
            promoted = true;
            assert!(fast.hot.as_ref().is_some_and(|hot| hot.is_empty()), "step {step}");
        }
        if indexed {
            joins_after += u32::from(a.0 == WaveDecision::Concurrent);
            barriers_after += u32::from(a.0 == WaveDecision::Barrier);
        }
    }
    assert!(promoted && pushed >= 1_100, "pushed {pushed}");
    assert!(joins_after > 20 && barriers_after > 0, "joins={joins_after} barriers={barriers_after} past the promotion");
    let (_, mismatch) = hazard_fast::shadow_counts();
    assert_eq!(mismatch, mismatch_before);
}

/// W12-190: a list's accesses are `Copy` (no reference counts to join or
/// drop), an atomic's map is one shared pointer (a uniform map's static);
/// `push_from`'s filter keeps its 128 bits, and a wave under `1` its
/// rows' size (`2`'s state is apart, [`HotRows::v2`]).
#[test]
fn hazard_fast_v2_layout() {
    fn copy<T: Copy>() {}
    copy::<Access>();
    copy::<Kind>();
    assert_eq!(std::mem::size_of_val(&Dedup::of(HazardFast::On).bloom), 16);
    // 368 bytes before W12-190, and the one pointer to `2`'s state.
    assert!(std::mem::size_of::<HotRows>() <= 368 + 8, "{}", std::mem::size_of::<HotRows>());
    for op in AtomicOp::ALL {
        assert_eq!(*MapRef::new(CommutativeMap::Uniform(op)), CommutativeMap::Uniform(op));
        assert!(std::ptr::eq(&*MapRef::new(CommutativeMap::Uniform(op)), &*MapRef::new(CommutativeMap::Uniform(op))));
    }
    assert_eq!(std::mem::size_of::<MapRef>(), std::mem::size_of::<usize>());
    let [add, umax, fields] = maps();
    assert_eq!(add, MapRef::new(CommutativeMap::Uniform(AtomicOp::Add)));
    assert!(std::ptr::eq(&*add, &*MapRef::new(CommutativeMap::Uniform(AtomicOp::Add))));
    assert_ne!(add, umax);
    assert_eq!(fields, MapRef::new(CommutativeMap::Fields { period: Some(32), fields: vec![(0, AtomicOp::SMin), (4, AtomicOp::SMax)] }));
    assert_ne!(fields, MapRef::new(CommutativeMap::Fields { period: Some(64), fields: vec![(0, AtomicOp::SMin), (4, AtomicOp::SMax)] }));
}

/// `2`: a recycled list gives the next its room, never its accesses or
/// its filter; a list larger than a wave's worth is not kept.
#[test]
fn hazard_fast_v2_recycles_room_not_accesses() {
    let _ = hazard_fast::take_spare();
    let mut first = DispatchAccess::default();
    for k in 0..20u64 {
        first.push_from_in(HazardFast::V2, Origin::Slot, (0x10_0000 + 0x100 * k, 64), (0x10_0000 + 0x100 * k, 64), Kind::Read);
    }
    let room = first.accesses.capacity();
    let at = first.accesses.as_ptr();
    hazard_fast::keep_spare(first.accesses);
    // The same keys again: a stale list or filter would merge them.
    let mut next = DispatchAccess::default();
    next.push_from_in(HazardFast::V2, Origin::Slot, (0x10_0000, 64), (0x10_0000, 64), Kind::Read);
    assert_eq!((next.accesses.as_ptr(), next.accesses.capacity()), (at, room));
    assert_eq!(next.accesses.len(), 1);
    assert_eq!(next.dedup.len, 1);
    // A spare is taken once.
    assert_eq!(hazard_fast::take_spare().capacity(), 0);
    let mut huge = Vec::with_capacity(hazard_fast::INDEX_AT + 1);
    huge.push(next.accesses[0]);
    hazard_fast::keep_spare(huge);
    assert_eq!(hazard_fast::take_spare().capacity(), 0);
}

/// `push_from`'s filter covers a list of any length (128 bits, as before
/// W12-190): repeats still merge as without the filter.
#[test]
fn hazard_fast_dedup_covers_long_lists() {
    for mode in [HazardFast::On, HazardFast::V2] {
        let mut raw: Raw = (0..300u64).map(|k| (Origin::Slot, (0x40_0000 + 0x40 * k, 64), (0x40_0000 + 0x40 * k, 64), Kind::Read)).collect();
        raw.extend((0..300u64).step_by(7).map(|k| (Origin::Indirect, (0x40_0000 + 0x40 * k, 64), (0x40_0000 + 0x40 * k, 64), Kind::Read)));
        let off = build(&raw, HazardFast::Off, false);
        let mut on = build(&raw, mode, false);
        assert_eq!(on.accesses.len(), 300);
        assert!(on.same_list(&off), "{mode:?}");
        assert_eq!(on.dedup.len, 300);
        let len = on.accesses.len();
        assert!(on.dedup.covers(len));
    }
}

/// W12-190 review: a list pushed through its filter, cleared, then joined
/// to (past the filter) back to the filter's count: the join forgot the
/// filter, so a push of the joined access merges, never appends it twice.
/// Through each join: the plain one, a fast wave's (`1`, `2`) and an
/// indexed one; and a wave's reset clears the filter.
#[test]
fn hazard_fast_dedup_forgets_on_a_join() {
    let read = |address: u64| {
        let mut list = DispatchAccess::default();
        list.push_from_in(HazardFast::Off, Origin::Slot, (address, 4), (address, 4), Kind::Read);
        list
    };
    let b = read(0x2000);
    for mode in [HazardFast::On, HazardFast::Shadow, HazardFast::V2, HazardFast::ShadowV2] {
        for join in 0..4 {
            let mut list = DispatchAccess { dedup: Dedup::of(mode), ..DispatchAccess::default() };
            list.push_from(Origin::Slot, (0x1000, 4), (0x1000, 4), Kind::Read);
            assert_eq!(list.dedup.len, 1);
            list.accesses.clear();
            match join {
                0 => list.join(&b),
                1 | 2 => HotRows::new(join == 2).join(&mut list, &b),
                _ => list.join_indexed(&b, &mut WaveIndex::default()),
            }
            assert_eq!(list.accesses.len(), 1);
            list.push_from(Origin::Slot, (0x2000, 4), (0x2000, 4), Kind::Read);
            assert_eq!(list.accesses.len(), 1, "{mode:?} join {join}: B appended twice");
            // Emptied again, the filter covers the list from the start.
            list.accesses.clear();
            list.push_from(Origin::Slot, (0x2000, 4), (0x2000, 4), Kind::Read);
            list.push_from(Origin::Slot, (0x2000, 4), (0x2000, 4), Kind::Read);
            assert_eq!((list.accesses.len(), list.dedup.len), (1, 1), "{mode:?} join {join}");
        }
        let mut wave = HazardWave::default().with_fast(mode);
        let kept = wave.accesses.dedup.mode;
        wave.decide_shader(&read(0x1000), SHADERS[2], false, None);
        assert_eq!(wave.accesses.dedup.len, u32::MAX, "{mode:?}: a joined wave list forgot its filter");
        wave.clear();
        assert_eq!((wave.accesses.dedup.len, wave.accesses.dedup.mode), (0, kept));
    }
}

/// A list cleared under its filter, then pushed back to the filter's count
/// with other keys: the filter started over, so a repeat of a new key
/// still merges (the bits are of the old accesses, not these).
#[test]
fn hazard_fast_dedup_starts_over_on_a_cleared_list() {
    for mode in [HazardFast::On, HazardFast::V2] {
        let push = |list: &mut DispatchAccess, k: u64| {
            list.push_from_in(mode, Origin::Slot, (0x70_0000 + 0x40 * k, 64), (0x70_0000 + 0x40 * k, 64), Kind::Read);
        };
        let mut list = DispatchAccess::default();
        for k in 0..3 {
            push(&mut list, k);
        }
        assert_eq!(list.dedup.len, 3);
        list.accesses.clear();
        // Three other keys: the first starts the filter over (empty list).
        for k in 10..13 {
            push(&mut list, k);
        }
        assert!(list.dedup.covers(3));
        push(&mut list, 11);
        assert_eq!(list.accesses.len(), 3, "{mode:?}: a repeat of a key pushed since the clear merges");
        // Cleared to one access, regrown to the count: never covered again.
        list.accesses.truncate(1);
        for k in 20..22 {
            push(&mut list, k);
        }
        push(&mut list, 21);
        assert_eq!(list.accesses.len(), 3, "{mode:?}");
    }
}

/// `2`: each decision prepares its own dispatch's probes. Two dispatches
/// of one recycled list (the same room and length, other accesses) decide
/// as the default does, and no probe outlives its decision.
#[test]
fn hazard_fast_v2_probes_are_each_decisions_own() {
    let _ = hazard_fast::take_spare();
    let mut slow = HazardWave { split_shadow: true, lazy_twin: true, ..HazardWave::default() };
    let mut fast = HazardWave { split_shadow: true, lazy_twin: true, hot: Some(Box::new(HotRows::v2())), ..HazardWave::default() };
    // A writes 0x1000, B reads 0x9000 (concurrent with A), C reads 0x1000
    // (a barrier), D writes it (a barrier: C's read is in the new wave),
    // each built in the room of the one before.
    let lists = [(0x1000, Kind::Write), (0x9000, Kind::Read), (0x1000, Kind::Read), (0x1000, Kind::Write)];
    let mut at = None;
    for (step, (address, kind)) in lists.into_iter().enumerate() {
        let mut next = DispatchAccess::default();
        next.push_from_in(HazardFast::V2, Origin::Slot, (address, 64), (address, 64), kind);
        assert!(at.is_none_or(|at| at == next.accesses.as_ptr()), "step {step}: the room is recycled");
        at = Some(next.accesses.as_ptr());
        let a = slow.decide_shader(&next, SHADERS[2], false, None);
        let b = fast.decide_shader(&next, SHADERS[2], false, None);
        assert_eq!(a, b, "step {step}");
        assert!(fast.same_state(&slow) && fast.hot_in_step(), "step {step}");
        assert!(!fast.hot.as_ref().unwrap().ready(), "step {step}");
        hazard_fast::keep_spare(next.accesses);
    }
    let decisions: Vec<_> = {
        let mut w = HazardWave::default();
        lists.iter().map(|&(address, kind)| {
            let mut next = DispatchAccess::default();
            next.push_from_in(HazardFast::Off, Origin::Slot, (address, 64), (address, 64), kind);
            w.decide_shader(&next, SHADERS[2], false, None).0
        }).collect()
    };
    assert_eq!(decisions, [WaveDecision::First, WaveDecision::Concurrent, WaveDecision::Barrier, WaveDecision::Barrier]);
}

/// `2`'s probes of a stale dispatch would decide wrongly: a probe set left
/// ready from the last decision is the one the next would read (what
/// [`HotRows::done`] prevents).
#[test]
fn hazard_fast_v2_stale_probes_would_miss_a_conflict() {
    let mut store = DispatchAccess::default();
    store.write((0x5000, 64), (0x5000, 64));
    let mut far = DispatchAccess::default();
    far.read((0x9_0000, 64), (0x9_0000, 64));
    let mut near = DispatchAccess::default();
    near.read((0x5000, 64), (0x5000, 64));
    let mut hot = HotRows::of_in(&store.accesses, true);
    assert!(hot.first_buffer_conflict(&store.accesses, &far.accesses).is_none());
    // Without `done`, `near` (one access, as `far`) is read as `far`.
    assert!(hot.first_buffer_conflict(&store.accesses, &near.accesses).is_none());
    hot.done();
    assert!(hot.first_buffer_conflict(&store.accesses, &near.accesses).is_some());
}
