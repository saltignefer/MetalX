//! The pixel programs of a title's shader archive printed as direct MSL fragments in the
//! `VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN=1` form (W12-175): how many discard, how
//! many of their discarding arms keep an early `return`, and why the others run on (a later
//! lane takes derivatives of its quad, reads its quad, or joins a wave op).
//!
//! `VICTORY_PS_DISCARD_CENSUS=<shaders.rpf> cargo test -p victory --test ps_discard_census -- --ignored --nocapture`
use std::collections::HashSet;

use victory_game::sgd5;
use victory_shader::{Container, HwStage, emit, msl};

#[test]
#[ignore = "reads a title's shader archive (VICTORY_PS_DISCARD_CENSUS)"]
fn ps_discard_census() {
    let Some(path) = std::env::var_os("VICTORY_PS_DISCARD_CENSUS") else {
        eprintln!("VICTORY_PS_DISCARD_CENSUS unset");
        return;
    };
    emit::set_host_max_wave(32);
    emit::set_host_f64(false);
    victory_shader::budget::set_translation_budget(Some(std::time::Duration::from_millis(15_000)));
    let data = std::fs::read(&path).expect("read archive");
    assert!(sgd5::is_sgd5(&data), "not SGD5");
    let mut seen = HashSet::new();
    let (mut pixel, mut printed, mut discarding, mut demoting) = (0u64, 0u64, 0u64, 0u64);
    let (mut restored, mut all_returned, mut partly, mut none) = (0u64, 0u64, 0u64, 0u64);
    let mut total = msl::DiscardArms::default();
    for r in sgd5::records(&data) {
        let Some(bytes) = r.unpack() else { continue };
        let Some(len) = bytes.get(0x18..0x1c).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) else {
            continue;
        };
        let Some(bytes) = bytes.get(..len) else { continue };
        let Ok(c) = Container::parse(bytes) else { continue };
        let Ok(native) = emit::container_program(&c) else { continue };
        if native.stage != HwStage::Ps || !seen.insert(blake3::hash(bytes)) {
            continue;
        }
        pixel += 1;
        let Ok(Ok(host)) = std::panic::catch_unwind(|| emit::translate(bytes)) else { continue };
        msl::take_discard_arms();
        let fragment = std::panic::catch_unwind(|| {
            msl::with_discard_return(true, || {
                msl::fragment_for(&host.dxil, || {
                    let _ = emit::translate(bytes);
                })
            })
        });
        let arms = msl::take_discard_arms();
        let Ok(Ok(fragment)) = fragment else { continue };
        printed += 1;
        let layout: Vec<msl::Location> = fragment
            .roots()
            .iter()
            .map(|&root| msl::Location {
                binding: match root {
                    msl::Root::UserData => msl::Binding::UserData,
                    msl::Root::Cbv(n) => msl::Binding::RootCbv(n),
                    msl::Root::Srv(n) => msl::Binding::RootSrv(n),
                    msl::Root::Uav(n) => msl::Binding::RootUav(n),
                    msl::Root::StaticSamplers => msl::Binding::StaticSamplers,
                },
                offset: 0,
            })
            .collect();
        let Ok(source) = fragment.source(&layout, msl::MathMode::Safe) else { continue };
        if source.contains("discard_fragment()") {
            discarding += 1;
        }
        let refused = arms.derivative + arms.quad + arms.wave;
        if arms.returned + refused == 0 {
            continue;
        }
        demoting += 1;
        restored += u64::from(arms.returned > 0);
        match (arms.returned > 0, refused > 0) {
            (true, false) => all_returned += 1,
            (true, true) => partly += 1,
            _ => none += 1,
        }
        total.returned += arms.returned;
        total.derivative += arms.derivative;
        total.quad += arms.quad;
        total.wave += arms.wave;
        let blake = blake3::hash(bytes).to_hex();
        println!(
            "PROGRAM {} {} returned={} derivative={} quad={} wave={}",
            &blake[..16],
            r.name.unwrap_or("?"),
            arms.returned,
            arms.derivative,
            arms.quad,
            arms.wave
        );
    }
    println!(
        "SUMMARY pixel={pixel} printed={printed} discarding={discarding} demoting={demoting} \
         restored={restored} (all arms {all_returned}, some arms {partly}) refused={none}"
    );
    println!(
        "ARMS returned={} refused_derivative={} refused_quad={} refused_wave={}",
        total.returned, total.derivative, total.quad, total.wave
    );
}
