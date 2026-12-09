//! W12-158 devbox micro-benchmark of the host-built per-dispatch work of the
//! compute encode loop: building a dispatch's access list
//! ([`DispatchAccess::push_from`]), the backing proof, and the hazard wave's
//! decision and join (scan and F1 index), over a Series S-sized frame
//! (2,300 dispatches in encoders of 1 to 96 dispatches, 4 to 24 accesses
//! each). Run: `cargo test -p victory-gpu --release --lib encode_loop_bench -- --ignored --nocapture`.

use std::time::Instant;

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
}

type Raw = Vec<(Origin, (u64, u64), (u64, u64), Kind)>;

/// One dispatch's raw accesses: mostly distinct buffers far apart (title
/// heaps of a real frame), a shared counter now and then, a repeat or two.
fn raw_dispatch(rng: &mut Rng, map: &MapRef, base: u64) -> Raw {
    let n = 4 + rng.below(21);
    (0..n).map(|k| {
        let title = if rng.below(10) == 0 { 0x10_0000 } else { base + 0x1_0000 * (k + rng.below(4096)) };
        let bytes = 256 * (1 + rng.below(64));
        let kind = match rng.below(6) {
            0..=3 => Kind::Read,
            4 => Kind::Write,
            _ => Kind::Atomic(*map),
        };
        (Origin::Slot, (title + 0x4000_0000, bytes), (title, bytes), kind)
    }).collect()
}

fn frame(rng: &mut Rng) -> Vec<Vec<Raw>> {
    let map = MapRef::new(CommutativeMap::Uniform(AtomicOp::Add));
    let mut encoders = Vec::new();
    let mut total = 0;
    while total < 2_300 {
        let len = match rng.below(10) {
            0 => 96,
            1 | 2 => 24,
            _ => 1 + rng.below(8),
        } as usize;
        let base = 0x1000_0000 * (1 + rng.below(64));
        encoders.push((0..len).map(|_| raw_dispatch(rng, &map, base)).collect());
        total += len;
    }
    encoders
}

fn build(raw: &Raw) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    for (origin, gpu, title, kind) in raw {
        access.push_from(*origin, *gpu, *title, *kind);
    }
    access
}

fn section(title: GpuRange) -> Backing {
    GpuRange::new(title.start + 0x8000_0000, title.end - title.start).map_or(Backing::Private, Backing::Section)
}

#[test]
#[ignore = "micro-benchmark"]
fn encode_loop_bench() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let frames: Vec<_> = (0..4).map(|_| frame(&mut rng)).collect();
    let dispatches: usize = frames.iter().map(|f| f.iter().map(Vec::len).sum::<usize>()).sum();
    let accesses: usize = frames.iter().flatten().flatten().map(Vec::len).sum();
    let reps = 20;
    let per = |ns: u128| ns as f64 / (dispatches * reps) as f64;
    let time = |label: &str, f: &mut dyn FnMut()| {
        f();
        let start = Instant::now();
        for _ in 0..reps {
            f();
        }
        let ns = start.elapsed().as_nanos();
        println!("{label:<28} {:>9.1} ns/dispatch {:>8.3} ms/frame(2300)", per(ns), per(ns) * 2_300.0 / 1e6);
    };
    println!("dispatches/frame-set={dispatches} accesses/dispatch={:.1}", accesses as f64 / dispatches as f64);
    let built: Vec<Vec<Vec<DispatchAccess>>> = frames.iter().map(|f| f.iter().map(|e| e.iter().map(build).collect()).collect()).collect();
    time("build (push_from dedup)", &mut || {
        for e in frames.iter().flatten() {
            for d in e {
                std::hint::black_box(build(d));
            }
        }
    });
    time("prove_backing", &mut || {
        for e in built.iter().flatten() {
            for d in e {
                let mut d = d.clone();
                d.prove_backing(section);
                std::hint::black_box(d);
            }
        }
    });
    time("clone (baseline for above)", &mut || {
        for e in built.iter().flatten() {
            for d in e {
                std::hint::black_box(d.clone());
            }
        }
    });
    for indexed in [false, true] {
        time(if indexed { "wave decide+join (F1 index)" } else { "wave decide+join (scan)" }, &mut || {
            for e in built.iter().flatten() {
                let mut wave = HazardWave::default();
                if indexed {
                    wave = wave.indexed();
                }
                for d in e {
                    std::hint::black_box(wave.decide_shader(d, "4e7bba07ffbe5625", false, None));
                }
            }
        });
    }
    time("wave decide+join (lazy, W12-158)", &mut || {
        for e in built.iter().flatten() {
            let mut wave = HazardWave::default().lazy();
            for d in e {
                std::hint::black_box(wave.decide_shader(d, "4e7bba07ffbe5625", false, None));
            }
        }
    });
    time("wave decide+join (lazy+W12-176 fast)", &mut || {
        for e in built.iter().flatten() {
            let mut wave = HazardWave::default().lazy().with_fast(HazardFast::On);
            for d in e {
                std::hint::black_box(wave.decide_shader(d, "4e7bba07ffbe5625", false, None));
            }
        }
    });
    time("build (push_from, W12-176 fast)", &mut || {
        for e in frames.iter().flatten() {
            for d in e {
                let mut access = DispatchAccess::default();
                for (origin, gpu, title, kind) in d {
                    access.push_from_in(HazardFast::On, *origin, *gpu, *title, *kind);
                }
                std::hint::black_box(access);
            }
        }
    });
    time("wave decide+join (shadow)", &mut || {
        for e in built.iter().flatten() {
            let mut wave = HazardWave::default().shadowed();
            for d in e {
                std::hint::black_box(wave.decide_shader(d, "4e7bba07ffbe5625", false, None));
            }
        }
    });
    // Crossover: one barrier-free wave of `n` dispatches of 14 disjoint
    // reads each (the wave holds 14 n accesses at its end).
    for n in [1usize, 2, 3, 4, 6, 8, 16, 32, 64] {
        let wave_of: Vec<DispatchAccess> = (0..n as u64).map(|d| {
            let mut a = DispatchAccess::default();
            for k in 0..14u64 {
                let at = 0x100_0000 * (d + 1) + 0x1000 * k;
                a.read((at + 0x4000_0000, 512), (at, 512));
            }
            a
        }).collect();
        let mut row = format!("wave of {n:>2} dispatches:");
        for mode in 0..3 {
            let reps = 20_000 / n;
            let start = Instant::now();
            for _ in 0..reps {
                let mut wave = match mode { 0 => HazardWave::default(), 1 => HazardWave::default().indexed(), _ => HazardWave::default().lazy() };
                for d in &wave_of {
                    std::hint::black_box(wave.decide_shader(d, "4e7bba07ffbe5625", false, None));
                }
            }
            let ns = start.elapsed().as_nanos() as f64 / (reps * n) as f64;
            row += &format!(" {}={ns:>7.1}", ["scan", "eager", "lazy"][mode]);
        }
        println!("{row} ns/dispatch");
    }
    let mut kept = HazardWave::default().indexed();
    time("wave (F1 index, kept alloc)", &mut || {
        for e in built.iter().flatten() {
            kept.clear();
            for d in e {
                std::hint::black_box(kept.decide_shader(d, "4e7bba07ffbe5625", false, None));
            }
        }
    });
    let mut decisions = [0u64; 3];
    for e in built.iter().flatten() {
        let mut wave = HazardWave::default();
        for d in e {
            match wave.decide_shader(d, "4e7bba07ffbe5625", false, None).0 {
                WaveDecision::First => decisions[0] += 1,
                WaveDecision::Barrier => decisions[1] += 1,
                _ => decisions[2] += 1,
            }
        }
    }
    println!("first={} barrier={} concurrent={}", decisions[0], decisions[1], decisions[2]);
}

/// W12-176: the default's per-dispatch cost with every input in cache (one
/// encoder's dispatches built and decided again and again), to compare
/// builds of the off path A B A B (`VICTORY_METAL_HAZARD_WAVE_FAST=0`; unset is `2`).
#[test]
#[ignore = "micro-benchmark"]
fn encode_loop_warm_bench() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let frames: Vec<_> = (0..2).map(|_| frame(&mut rng)).collect();
    let encoders: Vec<&Vec<Raw>> = frames.iter().flatten().collect();
    let dispatches: usize = encoders.iter().map(|e| e.len()).sum();
    let reps = 50;
    let mut push = Vec::new();
    let mut decide = Vec::new();
    for _ in 0..7 {
        let (mut p, mut d) = (0u128, 0u128);
        for e in &encoders {
            let built: Vec<DispatchAccess> = e.iter().map(build).collect();
            let start = Instant::now();
            for _ in 0..reps {
                for r in e.iter() {
                    std::hint::black_box(build(r));
                }
            }
            p += start.elapsed().as_nanos();
            let start = Instant::now();
            for _ in 0..reps {
                let mut wave = HazardWave::default().lazy();
                for a in &built {
                    std::hint::black_box(wave.decide_shader(a, "4e7bba07ffbe5625", false, None));
                }
            }
            d += start.elapsed().as_nanos();
        }
        push.push(p as f64 / (dispatches * reps) as f64);
        decide.push(d as f64 / (dispatches * reps) as f64);
    }
    push.sort_by(f64::total_cmp);
    decide.sort_by(f64::total_cmp);
    println!("warm push_from {:.1} ns/dispatch, warm decide+join (lazy) {:.1} ns/dispatch (medians of 7)", push[3], decide[3]);
}
