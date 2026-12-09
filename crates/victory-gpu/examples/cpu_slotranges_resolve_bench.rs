//! Standalone real-code benchmark, differential oracle, and multi-thread
//! linearizability stress harness for W12-298 (`VICTORY_METAL_SLOTRANGES_RESOLVE_FAST`).
//!
//! Exercises the real production `SlotRanges` (`metal_lean_slots.rs`) and
//! `FastRecentResolution` + `RegistryWriteGuard` (`backend/mod.rs`) without
//! launching GTA VI.
//!
//! Fair SlotRanges benchmark: rotates upload-ring addresses every frame (never
//! replaying identical addresses that self-cancel) and reports both average
//! frame time and worst-case `overlapping()` query latency (showing deferred
//! flush spikes in `Mode::All` vs eager `Mode::Resolve`/`Mode::Off`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use victory_gpu::metal_slotranges_resolve_fast::{
    BenchRecentResolution, BenchSlotRanges, BenchTitleMemory, BenchTitleRange as TitleRange, Mode,
    reset_telemetry, telemetry,
};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

struct SlotRun {
    avg_ms: f64,
    max_query_us: f64,
}

/// Fair rotating-address ring-churn benchmark for `SlotRanges`:
/// `per_frame` writes per frame; `ring` rotates slots across the heap, else
/// updates the same slots each frame; every write moves to the next address of
/// an upload ring (never replaying the same address). Runs `queries` overlap
/// queries every `every` frames and records both average ms/frame and worst
/// single-query latency (us).
fn bench_slotranges_fair(
    mode: Mode,
    slots: u32,
    per_frame: u32,
    ring: bool,
    every: u32,
    queries: u32,
    frames: u32,
) -> SlotRun {
    const BASE_VA: u64 = 0x2_0000_0000;
    let mut sr = BenchSlotRanges::new(mode);
    let mut sink = 0u64;
    let frame = |sr: &mut BenchSlotRanges, f: u32| {
        for i in 0..per_frame {
            let n = f * per_frame + i;
            let slot = if ring { n % slots } else { (i * 37) % slots };
            let va = BASE_VA + u64::from(n % (1 << 22)) * 256;
            sr.update(slot, Some(((va, va + 256), [slot, n])));
        }
    };
    let warmup_frames = slots / per_frame + 2;
    for f in 0..warmup_frames {
        frame(&mut sr, f);
    }
    sr.overlapping(BASE_VA, BASE_VA + 4096, |s| sink = sink.wrapping_add(u64::from(s)));

    let mut max_query_us = 0.0f64;
    let t0 = Instant::now();
    for f in warmup_frames..warmup_frames + frames {
        frame(&mut sr, f);
        if (f - warmup_frames + 1) % every == 0 {
            for q in 0..queries {
                let lo = BASE_VA + (u64::from(f) * 7919 + u64::from(q) * 104_729) % (1 << 30);
                let qt = Instant::now();
                sr.overlapping(lo, lo + (1 << 16), |s| sink = sink.wrapping_add(u64::from(s)));
                max_query_us = max_query_us.max(qt.elapsed().as_secs_f64() * 1e6);
            }
        }
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
    std::hint::black_box(sink);
    SlotRun { avg_ms, max_query_us }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn bench_resolve(mode: Mode, threads: usize, frames: usize, resolves_per_frame: usize) -> f64 {
    const PAGE: u64 = 1 << 16;
    const BASE_VA: u64 = 0x2_0000_0000;
    const ALIAS_BASE: u64 = 1u64 << 40;
    const HOT_SET: usize = 16;

    let mem = Arc::new(BenchTitleMemory::new());
    mem.insert_reservation(BASE_VA, 256 * PAGE, true);
    let mut working_set = Vec::with_capacity(HOT_SET);
    for i in 0..HOT_SET as u64 {
        let va = BASE_VA + i * 4 * PAGE;
        mem.insert_alias_view(va, PAGE, ALIAS_BASE, 256 * PAGE, i * PAGE);
        working_set.push((va + 256, 512u64));
    }
    // Add realistic background views so BTreeMap depth matches production (~2000 views).
    for i in 64..2064u64 {
        let va = BASE_VA + i * 2 * PAGE;
        mem.insert_alias_view(va, PAGE, ALIAS_BASE + (1 << 32), 4096 * PAGE, (i - 64) * PAGE);
    }
    let working_set = Arc::new(working_set);

    let per_thread_total = (resolves_per_frame * frames) / threads;
    let start_barrier = Arc::new(std::sync::Barrier::new(threads + 1));
    let done_barrier = Arc::new(std::sync::Barrier::new(threads + 1));

    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
        let mem_t = Arc::clone(&mem);
        let ws = Arc::clone(&working_set);
        let sb = Arc::clone(&start_barrier);
        let db = Arc::clone(&done_barrier);
        handles.push(std::thread::spawn(move || {
            let tls = BenchRecentResolution::new();
            // Warmup TLS
            for &(va, len) in ws.iter() {
                std::hint::black_box(mem_t.resolve(&tls, va, len, mode));
            }
            sb.wait();
            let mut acc = 0u64;
            let mut idx = tid;
            for _ in 0..per_thread_total {
                let (va, len) = ws[idx & (HOT_SET - 1)];
                idx = idx.wrapping_add(1);
                match mem_t.resolve(&tls, va, len, mode) {
                    TitleRange::Alias { address, .. } => acc = acc.wrapping_add(address),
                    TitleRange::Direct { start, .. } => acc = acc.wrapping_add(start),
                    TitleRange::Guest { start, .. } => acc = acc.wrapping_add(start),
                    TitleRange::Host => acc = acc.wrapping_add(1),
                    TitleRange::Remappable => acc = acc.wrapping_add(2),
                }
            }
            db.wait();
            std::hint::black_box(acc)
        }));
    }

    start_barrier.wait();
    let t0 = Instant::now();
    done_barrier.wait();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    for h in handles {
        let _ = h.join().unwrap();
    }
    elapsed_ms / (frames as f64)
}

fn differential_oracle_slotranges() {
    reset_telemetry();
    let mut base = BenchSlotRanges::new(Mode::Off);
    let mut resolve_only = BenchSlotRanges::new(Mode::Resolve);
    let mut lazy = BenchSlotRanges::new(Mode::All);
    let mut shadow = BenchSlotRanges::new(Mode::Shadow);
    let mut rng = XorShift64::new(0xdead_beef_cafe_babe);
    const BASE_VA: u64 = 0x2_0000_0000;
    let mut queries = 0u64;

    for step in 0..120_000u32 {
        let slot = (rng.next() % 4096) as u32;
        let roll = rng.next() % 20;
        if roll == 19 {
            if let Some(cur) = base.range(slot) {
                let key = [slot, step ^ 0x1234];
                assert!(base.replace_key_if_same_range(slot, cur, key));
                assert!(resolve_only.replace_key_if_same_range(slot, cur, key));
                assert!(lazy.replace_key_if_same_range(slot, cur, key));
                assert!(shadow.replace_key_if_same_range(slot, cur, key));
            }
        } else {
            let lo = BASE_VA + (rng.next() % (64 << 20)) / 64 * 64;
            let len = match roll {
                0 => 0,
                1..=3 => 1,
                4..=12 => 256,
                13..=16 => 1u64 << (rng.next() % 24),
                _ => 1u64 << (24 + (rng.next() % 8)),
            };
            let rec = (roll != 18).then_some(((lo, lo + len), [slot, step]));
            base.update(slot, rec);
            resolve_only.update(slot, rec);
            lazy.update(slot, rec);
            shadow.update(slot, rec);
        }
        assert_eq!((resolve_only.key(slot), resolve_only.range(slot)), (base.key(slot), base.range(slot)), "step {step}");
        assert_eq!((lazy.key(slot), lazy.range(slot)), (base.key(slot), base.range(slot)), "step {step}");
        assert_eq!((shadow.key(slot), shadow.range(slot)), (base.key(slot), base.range(slot)), "step {step}");

        if step % 251 == 0 {
            let at = BASE_VA + (rng.next() % (80 << 20));
            let qlen = match rng.next() % 4 {
                0 => 1,
                1 => 1 << 16,
                2 => 16 << 20,
                _ => 1 << 40,
            };
            let (mut b, mut r, mut f, mut s) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            base.overlapping(at, at + qlen, |x| b.push(x));
            resolve_only.overlapping(at, at + qlen, |x| r.push(x));
            lazy.overlapping(at, at + qlen, |x| f.push(x));
            shadow.overlapping(at, at + qlen, |x| s.push(x));
            b.sort_unstable();
            r.sort_unstable();
            f.sort_unstable();
            s.sort_unstable();
            assert_eq!(r, b, "SlotRanges resolve != base at step {step}");
            assert_eq!(f, b, "SlotRanges lazy != base at step {step}");
            assert_eq!(s, b, "SlotRanges shadow != base at step {step}");
            queries += 1;
        }
    }
    let snap = telemetry();
    assert_eq!(snap.slot_shadow_mismatches, 0);
    println!(
        "ORACLE SlotRanges: 120000 ops, {queries} overlapping sweeps, flushes={}, flushed_entries={}, shadow_mismatches=0 PASS",
        snap.slot_flushes, snap.slot_flushed_entries
    );
}

fn concurrency_stress_resolve() {
    const PAGE: u64 = 1 << 16;
    const BASE_VA: u64 = 0x2_0000_0000;
    const ALIAS_A: u64 = 1u64 << 40;
    const ALIAS_B: u64 = 2u64 << 40;

    let mem = Arc::new(BenchTitleMemory::new());
    mem.insert_reservation(BASE_VA, 64 * PAGE, true);
    for i in 0..16u64 {
        mem.insert_alias_view(BASE_VA + i * PAGE, PAGE, ALIAS_A, 64 * PAGE, i * PAGE);
    }

    let stop = Arc::new(AtomicBool::new(false));
    let start = Arc::new(std::sync::Barrier::new(9));
    let mut readers = Vec::new();
    for tid in 0..8u64 {
        let mem_r = Arc::clone(&mem);
        let stop_r = Arc::clone(&stop);
        let start_r = Arc::clone(&start);
        readers.push(std::thread::spawn(move || {
            let tls = BenchRecentResolution::new();
            start_r.wait();
            let mut reads = 0u64;
            while !stop_r.load(Ordering::Relaxed) {
                let slot = (reads + tid) & 15;
                let va = BASE_VA + slot * PAGE;
                let got = mem_r.resolve(&tls, va, PAGE, Mode::Resolve);
                let ok = got == TitleRange::Remappable
                    || got == TitleRange::Alias {
                        address: ALIAS_A + slot * PAGE,
                        start: ALIAS_A,
                        end: ALIAS_A + 64 * PAGE,
                    }
                    || got == TitleRange::Alias {
                        address: ALIAS_B + slot * PAGE,
                        start: ALIAS_B,
                        end: ALIAS_B + 64 * PAGE,
                    };
                assert!(ok, "torn or invalid TitleRange on tid={tid} slot={slot}: {got:?}");
                reads += 1;
            }
            reads
        }));
    }

    start.wait();
    for step in 0..10_000u64 {
        let slot = step & 15;
        let va = BASE_VA + slot * PAGE;
        match (step >> 4) % 3 {
            0 => mem.remove_alias_view(va),
            1 => mem.insert_alias_view(va, PAGE, ALIAS_B, 64 * PAGE, slot * PAGE),
            _ => mem.insert_alias_view(va, PAGE, ALIAS_A, 64 * PAGE, slot * PAGE),
        }
    }
    stop.store(true, Ordering::Relaxed);
    let mut total_reads = 0u64;
    for h in readers {
        total_reads += h.join().unwrap();
    }
    assert_eq!(mem.seq() & 1, 0, "TITLE_MEMORY_SEQ must end even");
    let snap = telemetry();
    assert_eq!(snap.resolve_shadow_mismatches, 0);
    println!(
        "STRESS RecentResolution (8R+1W): 10000 writes, {total_reads} concurrent reads, writer_inflight_fallbacks={}, seq={} (even) PASS",
        snap.resolve_writer_inflight,
        mem.seq()
    );
}

fn main() {
    println!("=== W12-298: title_memory::RecentResolution (1/on/resolve) + Fair SlotRanges (eager vs all/lazy) ===");
    differential_oracle_slotranges();
    concurrency_stress_resolve();

    println!();
    println!("FAIR BENCH SlotRanges (rotating upload-ring addresses every frame; eager=resolve/off vs lazy=all):");
    println!("slots    per_frame shape  every q  | eager ms/f  lazy ms/f  lazy/eager | worst query: eager us  lazy us");
    for &(slots, per_frame) in &[(65_536u32, 32_000u32), (1_245_184, 32_000)] {
        for &(ring, shape) in &[(true, "ring "), (false, "same ")] {
            for &(every, queries) in &[(1u32, 1u32), (1, 50), (30, 1), (120, 1)] {
                let frames = 120;
                let (mut e, mut l, mut eq, mut lq) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for _ in 0..3 {
                    let a = bench_slotranges_fair(Mode::Resolve, slots, per_frame, ring, every, queries, frames);
                    let b = bench_slotranges_fair(Mode::All, slots, per_frame, ring, every, queries, frames);
                    e.push(a.avg_ms);
                    l.push(b.avg_ms);
                    eq.push(a.max_query_us);
                    lq.push(b.max_query_us);
                }
                let (e_med, l_med) = (median(e), median(l));
                println!(
                    "{slots:<8} {per_frame:<9} {shape}  {every:<5} {queries:<2} | {e_med:10.3} {l_med:10.3} {:10.2}x | {:20.1} {:8.1}",
                    l_med / e_med.max(1e-9),
                    median(eq),
                    median(lq)
                );
            }
        }
    }

    println!();
    let r1_base = bench_resolve(Mode::Off, 1, 8, 250_000);
    let r1_fast = bench_resolve(Mode::Resolve, 1, 8, 250_000);
    println!(
        "BENCH RecentResolution 1T (250k resolves/frame, 16-entry WS): baseline={r1_base:.3} ms/f, fast={r1_fast:.3} ms/f, speedup={:.2}x",
        r1_base / r1_fast.max(1e-6)
    );

    let r8_base = bench_resolve(Mode::Off, 8, 8, 250_000);
    let r8_fast = bench_resolve(Mode::Resolve, 8, 8, 250_000);
    println!(
        "BENCH RecentResolution 8T (250k resolves/frame total, 16-entry WS): baseline={r8_base:.3} ms/f, fast={r8_fast:.3} ms/f, speedup={:.2}x",
        r8_base / r8_fast.max(1e-6)
    );
}
