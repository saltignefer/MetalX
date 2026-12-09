//! #5906 V8a: A/B replay of a `.vmst` series in `metal_submit_bench`.
//!
//! `metal_submit_bench --trace <dir|file> --abba --arm-a K=V,.. --arm-b K=V,..`
//! runs the whole series once per iteration in a fresh child process with the
//! arm's variables on top of the inherited environment (every module reads its
//! lever once per process, so an in-process A/B would compare one arm with
//! itself). Arms alternate A B A B .. (`--order abba` flips every second
//! pair) for `--iters` iterations per arm.
//!
//! One iteration's time is the mean over the series' frames of each frame's
//! `submit_total` p50 (ms per frame). Per arm: median, robust sigma
//! (1.4826 x MAD), min and max over iterations. Every iteration also yields
//! the frames' work counters (bench checksum, barriers, record counts,
//! `lf_mismatches`); two iterations of one arm with different counters make
//! the run INVALID, since then the replay is not deterministic and its times
//! are not comparable.

use std::path::{Path, PathBuf};

use super::metal_submit_bench::{BenchConfig, run_bench};
use super::metal_submit_trace_series::Series;

/// What a replay cannot see (#5906 spec, "Что реплеер НЕ ловит"). Every bench
/// report starts with it, so no replay number is read without it.
pub const BLIND_SPOTS: &[&str] = &[
    "Wine PE<->unix transitions: unix_calls per frame, null-submit cost, metal-submit CPU share (the replay never calls the bridge)",
    "the real GPU: shader time, RT build/traversal, MetalFX, compute<->render overlap, failed_cbs, drain/recovery",
    "contention with the game's threads, QoS and launch context, memory and swap, cold PSOs and caches",
    "state that builds up outside the recorded frames: evictions, pool growth, age policies",
    "the bench's own driver loop: the modules are real, their call order and locking are hand-built",
];

/// The report header: the blind spots and what the replay may decide.
pub fn report_header() -> String {
    let mut out = String::from("replay does NOT catch:\n");
    for item in BLIND_SPOTS {
        out.push_str("  - ");
        out.push_str(item);
        out.push('\n');
    }
    out.push_str("  => a replay only screens CPU levers; warm ABBA T8 in gpuq is the only landing gate\n");
    out
}

/// Prints [`report_header`]; to stderr when stdout must stay machine-readable.
pub fn print_report_header(to_stderr: bool) {
    if to_stderr {
        eprint!("{}", report_header());
    } else {
        print!("{}", report_header());
    }
}

/// Benchy's acceptance bound for the replay's timing noise (ms per frame).
pub const DEFAULT_NOISE_MAX_MS: f64 = 0.2;
/// Prefix of the child's per-frame lines on stdout.
pub const FRAME_LINE: &str = "vmst-frame";

/// Work done for one frame: identical between runs of a deterministic replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Counters {
    pub checksum: u64,
    pub barriers: u64,
    pub ordinary: u64,
    pub pending: u64,
    pub evicted: u64,
    pub aliases: u64,
    pub dispatches: u64,
    pub draws: u64,
    pub lf_mismatches: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameRun {
    pub frame_3d: u64,
    pub submit_ms: f64,
    pub ordinary_ms: f64,
    pub heap_sync_ms: f64,
    pub encode_compute_ms: f64,
    pub op_plan_draw_ms: f64,
    pub counters: Counters,
}

impl FrameRun {
    pub fn to_line(&self) -> String {
        let c = &self.counters;
        format!(
            "{FRAME_LINE} 3d={} submit_ms={:.6} ordinary_ms={:.6} heap_sync_ms={:.6} encode_compute_ms={:.6} \
             op_plan_draw_ms={:.6} checksum={:016x} barriers={} ordinary={} pending={} evicted={} aliases={} \
             dispatches={} draws={} lf_mismatches={}",
            self.frame_3d,
            self.submit_ms,
            self.ordinary_ms,
            self.heap_sync_ms,
            self.encode_compute_ms,
            self.op_plan_draw_ms,
            c.checksum,
            c.barriers,
            c.ordinary,
            c.pending,
            c.evicted,
            c.aliases,
            c.dispatches,
            c.draws,
            c.lf_mismatches
        )
    }

    pub fn parse_line(line: &str) -> Option<Self> {
        let rest = line.strip_prefix(FRAME_LINE)?.strip_prefix(' ')?;
        let mut f = Self::default();
        let mut seen = 0u32;
        for (k, v) in rest.split_ascii_whitespace().filter_map(|kv| kv.split_once('=')) {
            let c = &mut f.counters;
            let ok = match k {
                "3d" => v.parse().map(|x| f.frame_3d = x).is_ok(),
                "submit_ms" => v.parse().map(|x| f.submit_ms = x).is_ok(),
                "ordinary_ms" => v.parse().map(|x| f.ordinary_ms = x).is_ok(),
                "heap_sync_ms" => v.parse().map(|x| f.heap_sync_ms = x).is_ok(),
                "encode_compute_ms" => v.parse().map(|x| f.encode_compute_ms = x).is_ok(),
                "op_plan_draw_ms" => v.parse().map(|x| f.op_plan_draw_ms = x).is_ok(),
                "checksum" => u64::from_str_radix(v, 16).map(|x| c.checksum = x).is_ok(),
                "barriers" => v.parse().map(|x| c.barriers = x).is_ok(),
                "ordinary" => v.parse().map(|x| c.ordinary = x).is_ok(),
                "pending" => v.parse().map(|x| c.pending = x).is_ok(),
                "evicted" => v.parse().map(|x| c.evicted = x).is_ok(),
                "aliases" => v.parse().map(|x| c.aliases = x).is_ok(),
                "dispatches" => v.parse().map(|x| c.dispatches = x).is_ok(),
                "draws" => v.parse().map(|x| c.draws = x).is_ok(),
                "lf_mismatches" => v.parse().map(|x| c.lf_mismatches = x).is_ok(),
                _ => true,
            };
            if !ok {
                return None;
            }
            seen += 1;
        }
        (seen >= 15).then_some(f)
    }
}

/// Replays every frame of `series` once with `cfg` (levers from this process's env).
pub fn run_series(series: &Series, cfg: &BenchConfig) -> Vec<FrameRun> {
    series
        .frames
        .iter()
        .map(|frame| {
            let cfg = BenchConfig { trace_path: Some(frame.path.clone()), ..cfg.clone() };
            let r = run_bench(&frame.trace, &cfg);
            FrameRun {
                frame_3d: frame.frame_3d,
                submit_ms: r.submit_total_p50_ms,
                ordinary_ms: r.deferred_ordinary_p50_ms,
                heap_sync_ms: r.heap_sync_p50_ms,
                encode_compute_ms: r.encode_compute_p50_ms,
                op_plan_draw_ms: r.op_plan_draw_p50_ms,
                counters: Counters {
                    checksum: r.checksum,
                    barriers: r.barriers_per_frame,
                    ordinary: r.ordinary_slots as u64,
                    pending: r.pending_slots as u64,
                    evicted: r.evicted_slots as u64,
                    aliases: r.alias_slots as u64,
                    dispatches: r.dispatches as u64,
                    draws: r.draw_ops as u64,
                    lf_mismatches: r.lf_mismatches,
                },
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    A,
    B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// A B A B ..
    Abab,
    /// A B B A A B B A ..
    Abba,
}

impl Order {
    /// The run sequence for `iters` iterations per arm.
    pub fn sequence(self, iters: usize) -> Vec<Arm> {
        (0..iters)
            .flat_map(|i| match self {
                Order::Abba if i % 2 == 1 => [Arm::B, Arm::A],
                _ => [Arm::A, Arm::B],
            })
            .collect()
    }
}

/// `K=V,K=V` (empty: no overrides).
pub fn parse_arm(spec: &str) -> Result<Vec<(String, String)>, String> {
    spec.split(',')
        .map(str::trim)
        .filter(|kv| !kv.is_empty())
        .map(|kv| {
            let (k, v) = kv.split_once('=').ok_or_else(|| format!("arm entry '{kv}' is not NAME=VALUE"))?;
            if k.is_empty() || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return Err(format!("bad variable name '{k}' in arm '{spec}'"));
            }
            Ok((k.to_owned(), v.to_owned()))
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct AbbaPlan {
    pub trace: PathBuf,
    pub arm_a: Vec<(String, String)>,
    pub arm_b: Vec<(String, String)>,
    pub iters: usize,
    pub order: Order,
    pub noise_max_ms: f64,
}

#[derive(Clone, Debug)]
pub struct Iteration {
    pub arm: Arm,
    pub frames: Vec<FrameRun>,
}

impl Iteration {
    pub fn ms_per_frame(&self) -> f64 {
        mean(self.frames.iter().map(|f| f.submit_ms))
    }

    pub fn counters(&self) -> Vec<(u64, Counters)> {
        self.frames.iter().map(|f| (f.frame_3d, f.counters)).collect()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spread {
    pub n: usize,
    pub median: f64,
    pub sigma: f64,
    pub min: f64,
    pub max: f64,
}

pub fn spread(vals: &[f64]) -> Spread {
    if vals.is_empty() {
        return Spread::default();
    }
    let median = median(vals);
    let dev: Vec<f64> = vals.iter().map(|v| (v - median).abs()).collect();
    Spread {
        n: vals.len(),
        median,
        sigma: 1.4826 * self::median(&dev),
        min: vals.iter().copied().fold(f64::INFINITY, f64::min),
        max: vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    }
}

fn median(vals: &[f64]) -> f64 {
    let mut v = vals.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn mean(vals: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = vals.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    if n == 0 { 0.0 } else { sum / n as f64 }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// Counters differ between iterations of one arm, or a run failed.
    Invalid(String),
    /// Deterministic, but an arm's sigma is at or above the noise bound.
    Noisy { noise_ms: f64 },
    /// Deterministic and quiet: `delta_ms` = median(B) - median(A).
    Ok { delta_ms: f64, noise_ms: f64, significant: bool },
}

#[derive(Clone, Debug)]
pub struct AbbaResult {
    pub iterations: Vec<Iteration>,
    pub a: Spread,
    pub b: Spread,
    /// Per stage `(name, median A, median B)` of the iterations' frame means.
    pub stages: Vec<(&'static str, f64, f64)>,
    pub counters_a_eq_b: bool,
    pub verdict: Verdict,
}

/// Runs the plan's sequence with `run` (one full series replay per call) and
/// judges determinism and noise.
pub fn run_abba(
    plan: &AbbaPlan,
    mut run: impl FnMut(Arm, &[(String, String)]) -> Result<Vec<FrameRun>, String>,
) -> AbbaResult {
    let mut iterations = Vec::new();
    let mut failure = None;
    for arm in plan.order.sequence(plan.iters) {
        let env = match arm {
            Arm::A => &plan.arm_a,
            Arm::B => &plan.arm_b,
        };
        match run(arm, env) {
            Ok(frames) if !frames.is_empty() => iterations.push(Iteration { arm, frames }),
            Ok(_) => {
                failure = Some(format!("arm {arm:?} run {} replayed no frames", iterations.len() + 1));
                break;
            }
            Err(e) => {
                failure = Some(format!("arm {arm:?} run {} failed: {e}", iterations.len() + 1));
                break;
            }
        }
    }
    judge(plan, iterations, failure)
}

fn judge(plan: &AbbaPlan, iterations: Vec<Iteration>, failure: Option<String>) -> AbbaResult {
    let of = |arm| iterations.iter().filter(move |it: &&Iteration| it.arm == arm);
    let times = |arm| of(arm).map(Iteration::ms_per_frame).collect::<Vec<_>>();
    let a = spread(&times(Arm::A));
    let b = spread(&times(Arm::B));
    let stage = |name, pick: fn(&FrameRun) -> f64| {
        let med = |arm| {
            let v: Vec<f64> = of(arm).map(|it| mean(it.frames.iter().map(pick))).collect();
            if v.is_empty() { 0.0 } else { median(&v) }
        };
        (name, med(Arm::A), med(Arm::B))
    };
    let stages = vec![
        stage("submit_total", |f| f.submit_ms),
        stage("deferred_ordinary", |f| f.ordinary_ms),
        stage("heap_sync", |f| f.heap_sync_ms),
        stage("encode_compute", |f| f.encode_compute_ms),
        stage("op_plan_draw", |f| f.op_plan_draw_ms),
    ];
    let first_counters = |arm| of(arm).next().map(Iteration::counters);
    let unstable = |arm| {
        let first = first_counters(arm)?;
        of(arm).position(|it| it.counters() != first).map(|i| (arm, i + 1))
    };
    let counters_a_eq_b = first_counters(Arm::A) == first_counters(Arm::B);
    let noise_ms = a.sigma.max(b.sigma);
    let verdict = if let Some(f) = failure {
        Verdict::Invalid(f)
    } else if let Some((arm, i)) = unstable(Arm::A).or_else(|| unstable(Arm::B)) {
        Verdict::Invalid(format!(
            "work counters of arm {arm:?} iteration {} differ from its iteration 1: the replay is not deterministic",
            i
        ))
    } else if a.n < 2 || b.n < 2 {
        Verdict::Invalid("fewer than 2 iterations per arm".to_owned())
    } else if noise_ms >= plan.noise_max_ms {
        Verdict::Noisy { noise_ms }
    } else {
        let delta_ms = b.median - a.median;
        Verdict::Ok { delta_ms, noise_ms, significant: delta_ms.abs() >= 3.0 * noise_ms }
    };
    AbbaResult { iterations, a, b, stages, counters_a_eq_b, verdict }
}

fn arm_text(env: &[(String, String)]) -> String {
    if env.is_empty() {
        "(inherited env)".to_owned()
    } else {
        env.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
    }
}

pub fn print_abba(plan: &AbbaPlan, series: &Series, r: &AbbaResult) {
    println!("=== metal_submit_bench A/B replay ===");
    println!(
        "trace: {} ({} frames: 3D {}..{})",
        plan.trace.display(),
        series.frames.len(),
        series.frames.first().map_or(0, |f| f.frame_3d),
        series.frames.last().map_or(0, |f| f.frame_3d)
    );
    if let Some(m) = &series.manifest {
        println!("recorded by: exe_blake3={} ({})", m.build.exe_blake3, m.build.exe_name);
    }
    println!("arm A: {}", arm_text(&plan.arm_a));
    println!("arm B: {}", arm_text(&plan.arm_b));
    println!(
        "order: {:?}, {} iterations per arm, one child process per iteration",
        plan.order, plan.iters
    );
    println!("---------------------------------------------------------------------");
    for (i, it) in r.iterations.iter().enumerate() {
        println!("run {:>2} arm {:?}: {:>9.3} ms/frame", i + 1, it.arm, it.ms_per_frame());
    }
    println!("---------------------------------------------------------------------");
    println!("{:<20} {:>12} {:>12} {:>12}", "stage (ms/frame)", "median A", "median B", "B - A");
    for (name, a, b) in &r.stages {
        println!("{name:<20} {a:>12.3} {b:>12.3} {:>+12.3}", b - a);
    }
    for (arm, s) in [("A", r.a), ("B", r.b)] {
        println!(
            "arm {arm}: n={} median={:.3} sigma={:.3} (1.4826 MAD) min={:.3} max={:.3} ms/frame",
            s.n, s.median, s.sigma, s.min, s.max
        );
    }
    println!(
        "work counters A vs B: {}",
        if r.counters_a_eq_b { "identical" } else { "differ (the lever changes the work done)" }
    );
    match &r.verdict {
        Verdict::Invalid(why) => println!("verdict: INVALID: {why}"),
        Verdict::Noisy { noise_ms } => println!(
            "verdict: NOISY: noise {noise_ms:.3} ms/frame >= bound {:.3}; times not usable",
            plan.noise_max_ms
        ),
        Verdict::Ok { delta_ms, noise_ms, significant } => println!(
            "verdict: OK: B - A = {delta_ms:+.3} ms/frame, noise {noise_ms:.3} (bound {:.3}), {}",
            plan.noise_max_ms,
            if *significant { "beyond 3 sigma" } else { "within 3 sigma: no measurable difference" }
        ),
    }
}

/// Spawns `exe` once: replays `trace` with `env` added and parses its frame lines.
pub fn run_child(exe: &Path, child_args: &[String], env: &[(String, String)]) -> Result<Vec<FrameRun>, String> {
    let out = std::process::Command::new(exe)
        .args(child_args)
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| format!("spawning {}: {e}", exe.display()))?;
    if !out.status.success() {
        return Err(format!("{} exited with {}", exe.display(), out.status));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let frames: Vec<FrameRun> = text.lines().filter_map(FrameRun::parse_line).collect();
    let expected = text.lines().filter(|l| l.starts_with(FRAME_LINE)).count();
    if frames.len() != expected {
        return Err(format!("{} of {expected} frame lines did not parse", expected - frames.len()));
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(d: u64, ms: f64, checksum: u64) -> FrameRun {
        FrameRun {
            frame_3d: d,
            submit_ms: ms,
            ordinary_ms: ms / 2.0,
            counters: Counters { checksum, barriers: 7, ..Counters::default() },
            ..FrameRun::default()
        }
    }

    fn plan(iters: usize) -> AbbaPlan {
        AbbaPlan {
            trace: PathBuf::from("/x"),
            arm_a: Vec::new(),
            arm_b: vec![("VICTORY_X".into(), "1".into())],
            iters,
            order: Order::Abab,
            noise_max_ms: DEFAULT_NOISE_MAX_MS,
        }
    }

    #[test]
    fn report_header_lists_every_blind_spot() {
        let h = report_header();
        for key in ["unix_calls", "real GPU", "QoS", "evictions", "driver loop", "landing gate"] {
            assert!(h.contains(key), "header lacks {key}: {h}");
        }
        assert_eq!(h.lines().filter(|l| l.starts_with("  - ")).count(), BLIND_SPOTS.len());
    }

    #[test]
    fn frame_line_roundtrips() {
        let f = FrameRun {
            frame_3d: 301,
            submit_ms: 57.25,
            ordinary_ms: 4.5,
            heap_sync_ms: 0.5,
            encode_compute_ms: 52.0,
            op_plan_draw_ms: 0.125,
            counters: Counters {
                checksum: 0x6261_1c49_93a5_ef0d,
                barriers: 793,
                ordinary: 19_000,
                pending: 2_100,
                evicted: 1_430,
                aliases: 378,
                dispatches: 2_587,
                draws: 2_697,
                lf_mismatches: 0,
            },
        };
        assert_eq!(FrameRun::parse_line(&f.to_line()), Some(f));
        assert_eq!(FrameRun::parse_line("vmst-frame 3d=1 submit_ms=x"), None);
        assert_eq!(FrameRun::parse_line("other 3d=1"), None);
    }

    #[test]
    fn order_alternates_arms() {
        use Arm::{A, B};
        assert_eq!(Order::Abab.sequence(3), vec![A, B, A, B, A, B]);
        assert_eq!(Order::Abba.sequence(3), vec![A, B, B, A, A, B]);
    }

    #[test]
    fn parse_arm_reads_pairs_and_rejects_junk() {
        assert_eq!(parse_arm("").unwrap(), Vec::new());
        assert_eq!(
            parse_arm("VICTORY_A=1, VICTORY_B=shadow").unwrap(),
            vec![("VICTORY_A".into(), "1".into()), ("VICTORY_B".into(), "shadow".into())]
        );
        assert!(parse_arm("VICTORY_A").is_err());
        assert!(parse_arm("BAD NAME=1").is_err());
    }

    #[test]
    fn spread_uses_median_and_mad() {
        let s = spread(&[1.0, 2.0, 3.0, 4.0, 100.0]);
        assert_eq!((s.n, s.median, s.min, s.max), (5, 3.0, 1.0, 100.0));
        assert!((s.sigma - 1.4826).abs() < 1e-9, "{s:?}");
    }

    #[test]
    fn quiet_deterministic_runs_give_ok_with_the_median_delta() {
        let mut n = 0;
        let r = run_abba(&plan(9), |arm, env| {
            n += 1;
            let jitter = f64::from(n % 3) * 0.01;
            let base = if arm == Arm::B { 49.0 } else { 50.0 };
            assert_eq!(env.is_empty(), arm == Arm::A);
            Ok(vec![frame(1, base + jitter, 11), frame(2, base + jitter, 12)])
        });
        assert_eq!(r.iterations.len(), 18);
        assert_eq!((r.a.n, r.b.n), (9, 9));
        let Verdict::Ok { delta_ms, noise_ms, significant } = r.verdict else { panic!("{:?}", r.verdict) };
        assert!((delta_ms + 1.0).abs() < 0.02 && noise_ms < 0.02 && significant);
        assert!(r.counters_a_eq_b);
    }

    #[test]
    fn counter_drift_within_an_arm_is_invalid() {
        let mut n = 0;
        let r = run_abba(&plan(4), |arm, _| {
            n += 1;
            // B's third iteration (run 6) does different work.
            let checksum = if arm == Arm::B && n == 6 { 99 } else { 11 };
            Ok(vec![frame(1, 50.0, checksum)])
        });
        let Verdict::Invalid(why) = &r.verdict else { panic!("{:?}", r.verdict) };
        assert!(why.contains("arm B iteration 3"), "{why}");
    }

    #[test]
    fn noisy_runs_and_failures_are_flagged() {
        let mut n = 0;
        let noisy = run_abba(&plan(5), |_, _| {
            n += 1;
            // Drift of 0.3 ms per run: each arm's MAD is 0.6 ms.
            Ok(vec![frame(1, 50.0 + 0.3 * f64::from(n), 11)])
        });
        assert!(matches!(noisy.verdict, Verdict::Noisy { noise_ms } if noise_ms >= 0.2), "{:?}", noisy.verdict);
        let failed = run_abba(&plan(3), |arm, _| if arm == Arm::B { Err("boom".into()) } else { Ok(vec![frame(1, 1.0, 1)]) });
        assert!(matches!(&failed.verdict, Verdict::Invalid(w) if w.contains("boom")));
    }

    /// The gate the A/B replay rests on: the same series replayed twice does
    /// the same work, frame by frame, with the bench's worker threads on.
    #[test]
    fn replaying_a_series_twice_gives_identical_counters() {
        use super::super::metal_submit_bench::generate_small_synthetic_trace;
        use super::super::metal_submit_trace_series::{BuildId, FrameEntry, Manifest, frame_file_name};
        let dir = tempfile::tempdir().unwrap();
        let mut m = Manifest::new(
            1,
            3,
            BuildId { exe_blake3: "unknown".into(), exe_name: "t".into(), crate_version: "0".into() },
            Vec::new(),
        );
        for f in 1..=3u64 {
            let mut t = generate_small_synthetic_trace(0x5eed_0000 + f);
            t.frame = f;
            let bytes = t.encode();
            std::fs::write(dir.path().join(frame_file_name(f)), &bytes).unwrap();
            m.upsert(FrameEntry::new(f, 10 + f, &bytes, true, false));
        }
        m.write(dir.path()).unwrap();
        let series = Series::load(dir.path()).unwrap();
        let cfg = BenchConfig { frames: 2, warmup: 1, ahead_threads: 1, title_threads: 2, ..BenchConfig::default() };
        let one = run_series(&series, &cfg);
        let two = run_series(&series, &cfg);
        assert_eq!(one.len(), 3);
        let counters = |v: &[FrameRun]| v.iter().map(|f| (f.frame_3d, f.counters)).collect::<Vec<_>>();
        assert_eq!(counters(&one), counters(&two));
        assert!(one.iter().all(|f| f.counters.ordinary > 0 && f.counters.lf_mismatches == 0));
        assert_ne!(one[0].counters.checksum, one[1].counters.checksum, "frames must differ");
    }
}
