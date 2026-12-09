use super::*;

/// A pipeline's twin as the PSO cache reports it over time: retryable
/// outcomes may turn into anything, a final one never changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cache {
    Pending,
    QueueFull,
    Service,
    Fits,
    Unfit,
    Refused,
}

impl Cache {
    fn is_final(self) -> bool {
        matches!(self, Self::Fits | Self::Unfit | Self::Refused)
    }

    fn outcome(self) -> TwinOutcome {
        match self {
            Self::Fits => TwinOutcome::Accepted,
            Self::Unfit => TwinOutcome::Rejected,
            Self::Refused => TwinOutcome::Refused,
            Self::Pending | Self::QueueFull | Self::Service => TwinOutcome::Retry,
        }
    }
}

const STATES: [Cache; 6] = [Cache::Pending, Cache::QueueFull, Cache::Service, Cache::Fits, Cache::Unfit, Cache::Refused];

/// A small deterministic generator (no extra dev-dependency).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// The cache state each draw would see: a random walk that never leaves a
/// final state (what `PipelineCache` guarantees).
fn script(seed: u64, draws: usize) -> Vec<Cache> {
    let mut rng = Lcg(seed);
    let mut state = Cache::Pending;
    (0..draws).map(|_| {
        if !state.is_final() && rng.next() % 3 == 0 {
            state = STATES[(rng.next() % 6) as usize];
        }
        state
    }).collect()
}

/// What the draws observe: the draw index at which the twin was set (and
/// recorded), and how many requests reached the cache.
#[derive(Debug, PartialEq, Eq)]
struct Effects {
    twin_set_at: Option<usize>,
}

/// `request_depthless` as the draw loop drives it, with `settles` as the
/// gate's rule (production: [`settles`]).
fn run(fast: bool, rule: fn(TwinOutcome) -> bool, cache: &[Cache]) -> (Effects, usize) {
    let settled = AtomicBool::new(false);
    let mut twin_set_at = None;
    let mut requests = 0;
    for (draw, &state) in cache.iter().enumerate() {
        // `wants_depthless`: no twin yet.
        if twin_set_at.is_some() {
            continue;
        }
        if fast && settled.load(Relaxed) {
            continue;
        }
        requests += 1;
        let outcome = state.outcome();
        if outcome == TwinOutcome::Accepted {
            twin_set_at = Some(draw);
        }
        if fast && rule(outcome) {
            settled.store(true, Relaxed);
        }
    }
    (Effects { twin_set_at }, requests)
}

/// The production gate over the same loop, for the equivalence check.
fn run_gate(fast: bool, cache: &[Cache]) -> (Effects, usize, bool) {
    let gate = DepthlessGate::default();
    let mut twin_set_at = None;
    let mut requests = 0;
    for (draw, &state) in cache.iter().enumerate() {
        if twin_set_at.is_some() || gate.skip(fast) {
            continue;
        }
        requests += 1;
        let outcome = state.outcome();
        if outcome == TwinOutcome::Accepted {
            twin_set_at = Some(draw);
        }
        gate.note(fast, outcome);
    }
    (Effects { twin_set_at }, requests, gate.is_settled())
}

#[test]
fn switch_is_opt_in() {
    for off in [None, Some(""), Some("0"), Some("on"), Some("true"), Some("2")] {
        assert!(!parse(off), "{off:?}");
    }
    for on in [Some("1"), Some(" 1 ")] {
        assert!(parse(on), "{on:?}");
    }
}

#[test]
fn only_final_outcomes_that_set_no_twin_settle() {
    assert!(!settles(TwinOutcome::Accepted));
    assert!(settles(TwinOutcome::Rejected));
    assert!(settles(TwinOutcome::Refused));
    assert!(!settles(TwinOutcome::Retry));
}

#[test]
fn off_the_gate_never_settles_or_skips() {
    let gate = DepthlessGate::default();
    for outcome in [TwinOutcome::Rejected, TwinOutcome::Refused, TwinOutcome::Retry, TwinOutcome::Accepted] {
        gate.note(false, outcome);
        assert!(!gate.skip(false));
    }
    assert!(!gate.is_settled());
}

#[test]
fn a_rejected_twin_stops_the_requests_and_a_pending_one_does_not() {
    let gate = DepthlessGate::default();
    gate.note(true, TwinOutcome::Retry);
    assert!(!gate.skip(true));
    gate.note(true, TwinOutcome::Rejected);
    assert!(gate.skip(true));
    // The switch read once per process; off never skips.
    assert!(!gate.skip(false));
}

#[test]
fn the_gate_changes_no_effect_on_random_cache_histories() {
    let mut saved = 0;
    for seed in 0..4000 {
        let cache = script(seed, 64);
        let (slow, slow_requests, _) = run_gate(false, &cache);
        let (fast, fast_requests, settled) = run_gate(true, &cache);
        assert_eq!(slow, fast, "seed {seed}: {cache:?}");
        assert!(fast_requests <= slow_requests);
        // Settled exactly when a final no-twin outcome was seen.
        let final_unset = cache.iter().take(slow_requests).any(|s| matches!(s, Cache::Unfit | Cache::Refused));
        assert_eq!(settled, final_unset, "seed {seed}");
        saved += slow_requests - fast_requests;
    }
    assert!(saved > 0, "some histories end rejected");
}

/// Deliberate mutants of the rule must each break an effect on some history.
#[test]
fn mutated_rules_are_caught() {
    let mutants: [(&str, fn(TwinOutcome) -> bool); 3] = [
        ("settle on retry", |o| matches!(o, TwinOutcome::Rejected | TwinOutcome::Refused | TwinOutcome::Retry)),
        ("settle on everything", |_| true),
        ("settle on retry only", |o| o == TwinOutcome::Retry),
    ];
    for (name, rule) in mutants {
        let caught = (0..4000).any(|seed| {
            let cache = script(seed, 64);
            run(false, settles, &cache).0 != run(true, rule, &cache).0
        });
        assert!(caught, "mutant `{name}` survived");
    }
    // The production rule is the identity on effects.
    for seed in 0..4000 {
        let cache = script(seed, 64);
        assert_eq!(run(false, settles, &cache).0, run(true, settles, &cache).0);
    }
}

#[test]
fn a_rejected_twin_on_the_first_draw_skips_every_later_draw() {
    let cache = vec![Cache::Unfit; 3350];
    assert_eq!(run_gate(false, &cache).1, 3350);
    assert_eq!(run_gate(true, &cache).1, 1);
}

/// `request_depthless` against the real `PipelineCache`, frame-sized:
/// 3,350 draws over 64 pipelines whose twins were all built and rejected.
/// `cargo test --release ... depthless_gate -- --ignored --nocapture`.
#[test]
#[ignore = "microbenchmark"]
fn bench_rejected_twin_requests_per_frame() {
    use super::super::metal_graphics_variant::GraphicsVariant;
    use super::super::metal_pso_worker::{Compiler, PipelineCache, Prepared};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    struct Pipeline {
        minimum_strides: [u32; 32],
        variants: PipelineCache<GraphicsVariant, u64>,
    }
    fn live_variant(p: &Pipeline, live: &[u32; 32], colors: &[u32; 8], depth: u32, stencil: u32) -> GraphicsVariant {
        GraphicsVariant {
            strides: std::array::from_fn(|slot| {
                let minimum = p.minimum_strides[slot];
                if minimum == 0 { 0 } else { live[slot].max(minimum) }
            }),
            colors: *colors, depth, stencil, rects: false,
        }
    }

    const PIPELINES: usize = 64;
    const DRAWS: usize = 3350;
    const FRAMES: usize = 200;
    let compiler = Compiler::for_tests(1);
    let entries: Mutex<HashMap<usize, Arc<Pipeline>>> = Mutex::new(HashMap::new());
    let colors = [80, 0, 0, 0, 0, 0, 0, 0];
    let strides = [32; 32];
    for key in 0..PIPELINES {
        let mut minimum_strides = [0; 32];
        minimum_strides[..3].fill(12);
        let p = Pipeline { minimum_strides, variants: PipelineCache::default() };
        // The twin: built, then rejected by the fit.
        let twin = live_variant(&p, &strides, &colors, 0, 0);
        let _ = p.variants.request_nowait(twin, &compiler, || Ok(Prepared::Hit(key as u64)));
        entries.lock().unwrap().insert(key, Arc::new(p));
    }
    // The gate lives on the draw's pipeline (`MetalGraphics`), which the
    // draw already holds: checked before any lock.
    let gates: Vec<DepthlessGate> = (0..PIPELINES).map(|_| DepthlessGate::default()).collect();
    let request = |key: usize, fast: bool| -> u64 {
        let gate = &gates[key];
        if gate.skip(fast) {
            return 0;
        }
        let pipeline = entries.lock().unwrap().get(&key).cloned();
        let Some(pipeline) = pipeline else { return 0 };
        let variant = live_variant(&pipeline, &strides, &colors, 0, 0);
        let outcome = pipeline.variants.request_nowait(variant, &compiler, || Ok(Prepared::Hit(0)));
        // `depthless_twin_fits` false: a different draw ABI.
        let fits = outcome.as_ref().is_ok_and(|twin| **twin == u64::MAX);
        gate.note(fast, if fits { TwinOutcome::Accepted } else { TwinOutcome::Rejected });
        outcome.map_or(0, |twin| *twin)
    };
    let time = |fast: bool| {
        let mut sink = 0u64;
        let start = Instant::now();
        for _ in 0..FRAMES {
            for draw in 0..DRAWS {
                sink = sink.wrapping_add(request(draw % PIPELINES, fast));
            }
        }
        std::hint::black_box(sink);
        start.elapsed().as_secs_f64() * 1e6 / FRAMES as f64
    };
    // Interleaved A B A B, medians.
    let (mut slow, mut fast) = (Vec::new(), Vec::new());
    for _ in 0..7 {
        slow.push(time(false));
        fast.push(time(true));
    }
    let median = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let (slow, fast) = (median(&mut slow), median(&mut fast));
    println!("depthless_gate bench: {DRAWS} draws/frame over {PIPELINES} rejected-twin pipelines: off {slow:.1} us/frame, on {fast:.1} us/frame ({:.1}x)", slow / fast);
}
