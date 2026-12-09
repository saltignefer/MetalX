//! How long the Metal host takes to translate each ray-tracing program of a
//! title's shader archive with the lift on, under the host's translation
//! budget, and a hash of the DXIL it gives (to compare two builds bit for bit).
//!
//! `VICTORY_RT_TIMING=<shaders.rpf> VICTORY_RT_LIFT=1 cargo test --release -p victory --test rt_lift_timing -- --ignored --nocapture`
//!
//! `VICTORY_RT_TIMING_BUDGET_MS` sets the budget (default the host's 15000; 0: none),
//! `VICTORY_RT_TIMING_ONLY=<name part>` keeps only the programs whose name holds it.
use std::collections::HashSet;
use std::time::{Duration, Instant};

use victory_game::sgd5;
use victory_shader::{Container, emit, gfx10};

fn has_node_test(code: &[u8]) -> bool {
    gfx10::decode(code).is_ok_and(|insts| {
        insts
            .iter()
            .any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
    })
}

#[test]
#[ignore = "reads a title's shader archive (VICTORY_RT_TIMING)"]
fn rt_lift_timing() {
    let Some(path) = std::env::var_os("VICTORY_RT_TIMING") else {
        eprintln!("VICTORY_RT_TIMING unset");
        return;
    };
    // The native Metal target's emitter settings, as the renderer sets them
    // (`victory_gpu::pipeline::dxil_warm::set_metal_shader_target`).
    emit::set_host_max_wave(32);
    emit::set_host_f64(false);
    emit::set_host_native_f16(true);
    emit::set_host_sampler_bias(true);
    emit::set_host_const_window(true);
    emit::set_host_shared_size_queries(true);
    let budget_ms: u64 = std::env::var("VICTORY_RT_TIMING_BUDGET_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15_000);
    victory_shader::budget::set_translation_budget(
        (budget_ms > 0).then(|| Duration::from_millis(budget_ms)),
    );
    let only = std::env::var("VICTORY_RT_TIMING_ONLY").ok();
    let data = std::fs::read(&path).expect("read archive");
    assert!(sgd5::is_sgd5(&data), "not SGD5");
    let mut seen = HashSet::new();
    let (mut programs, mut total, mut max) = (0, Duration::ZERO, Duration::ZERO);
    for r in sgd5::records(&data) {
        let name = r.name.unwrap_or("?");
        if only.as_deref().is_some_and(|f| !name.contains(f)) {
            continue;
        }
        let Some(bytes) = r.unpack() else { continue };
        let Some(len) = bytes
            .get(0x18..0x1c)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
        else {
            continue;
        };
        let Some(bytes) = bytes.get(..len) else {
            continue;
        };
        let Ok(c) = Container::parse(bytes) else {
            continue;
        };
        let Ok(native) = emit::container_program(&c) else {
            continue;
        };
        if !has_node_test(&native.code) || !seen.insert(blake3::hash(bytes)) {
            continue;
        }
        programs += 1;
        let start = Instant::now();
        let host = std::panic::catch_unwind(|| emit::translate(bytes));
        let took = start.elapsed();
        total += took;
        max = max.max(took);
        let attempt = victory_shader::budget::last_attempt();
        let out = match &host {
            Ok(Ok(h)) => format!(
                "lifted={} dxil={} len={}",
                emit::last_rt_lift().lifted,
                &blake3::hash(&h.dxil).to_hex()[..16],
                h.dxil.len()
            ),
            Ok(Err(e)) => format!("refused: {e}"),
            Err(_) => "PANIC".to_owned(),
        };
        println!(
            "TIMING {} {name} {attempt:?} {:.3}s {out}",
            &blake3::hash(bytes).to_hex()[..16],
            took.as_secs_f64(),
        );
    }
    println!(
        "TIMING-SUMMARY programs={programs} total={:.3}s max={:.3}s",
        total.as_secs_f64(),
        max.as_secs_f64()
    );
}
