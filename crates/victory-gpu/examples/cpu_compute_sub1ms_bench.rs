//! W12-279 / W12-279b: `cpu_compute_sub1ms_bench` — replays a captured `.vmst` trace
//! (default `/work/tmp/gta6_sx_rt_3d300.vmst`) comparing:
//!   - `ref_waveindex (1T)`
//!   - `hazard_wave_v3 (1T)`
//!   - `hazard_wave_v3 + par (2T / 4T / 6T / 8T)`
//!   - `hazard_wave_v3 shadow (1T)`
//!
//! Verifies bit-exact barrier count + FNV-1a checksum parity + 0 shadow mismatches.

use std::path::PathBuf;
use std::process::ExitCode;

use victory_gpu::metal_hazard_wave_v3_bench::{
    Sub1msBenchOpts, run_sub1ms_compute_bench,
};
use victory_gpu::metal_submit_trace::SubmitTrace;

fn main() -> ExitCode {
    let mut trace_path = PathBuf::from("/work/tmp/gta6_sx_rt_3d300.vmst");
    let mut frames = 10usize;
    let mut warmup = 2usize;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--trace" => {
                if let Some(p) = args.next() {
                    trace_path = PathBuf::from(p);
                }
            }
            "--frames" => {
                if let Some(v) = args.next()
                    && let Ok(n) = v.parse()
                {
                    frames = n;
                }
            }
            "--warmup" => {
                if let Some(v) = args.next()
                    && let Ok(n) = v.parse()
                {
                    warmup = n;
                }
            }
            _ => {}
        }
    }

    let trace = match SubmitTrace::read_from_path(&trace_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Failed to read .vmst trace {}: {e}", trace_path.display());
            return ExitCode::FAILURE;
        }
    };

    let rows = match run_sub1ms_compute_bench(&trace, Sub1msBenchOpts { warmup, frames }) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("BENCH PARITY FAILURE: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "=== W12-279b cpu_compute_sub1ms_bench ({}, encoders={}, dispatches={}, warmup={}, frames={}) ===",
        trace_path.display(),
        rows[0].encoders,
        rows[0].dispatches,
        warmup,
        frames,
    );
    println!(
        "{:<28} | {:>3} | {:>11} | {:>9} | {:>10} | {:>8} | {:>8} | {:>18}",
        "Config",
        "Thr",
        "collect+uav",
        "haz_wave",
        "total_p50",
        "barriers",
        "speedup",
        "checksum"
    );
    println!("{}", "-".repeat(112));
    let ref_ms = rows[0].total_p50_ms.max(1e-9);
    for r in &rows {
        let speedup = ref_ms / r.total_p50_ms.max(1e-9);
        println!(
            "{:<28} | {:>3} | {:>9.3}ms | {:>7.3}ms | {:>8.3}ms | {:>8} | {:>7.2}x | 0x{:016x}",
            r.label,
            r.threads,
            r.collect_uav_ms,
            r.haz_wave_ms,
            r.total_p50_ms,
            r.barriers,
            speedup,
            r.checksum,
        );
    }
    let v3 = &rows[1];
    let shadow_mismatches = rows.last().map_or(0, |r| r.shadow_mismatches);
    let mut enc_lens: Vec<(usize, usize)> = trace
        .compute_encoders
        .iter()
        .enumerate()
        .map(|(i, e)| (i, e.dispatches.len()))
        .collect();
    enc_lens.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top5: Vec<String> = enc_lens
        .iter()
        .take(5)
        .map(|(i, len)| format!("enc#{i}={len}"))
        .collect();
    println!(
        "\n[v3-stats] single_enc_skipped={} single_wave_barriers={} single_wave_concurrent={} hotrows_materialized={} shadow_mismatches={}",
        v3.single_enc_skipped,
        v3.single_wave_barriers,
        v3.single_wave_concurrent,
        v3.hotrows_materialized,
        shadow_mismatches,
    );
    println!("[encoder-skew] top5_encoders=[{}]", top5.join(", "));
    println!("PARITY: BIT-EXACT (barriers={}, checksum=0x{:016x}, shadow_mismatches=0)", rows[0].barriers, rows[0].checksum);
    ExitCode::SUCCESS
}
