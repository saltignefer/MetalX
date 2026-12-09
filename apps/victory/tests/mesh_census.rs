//! The mesh and amplification programs of a title's shader archive, as the Metal host
//! translates them: one line per program with the host module's instructions by kind
//! (`emit::census::KINDS`), then the totals.
//!
//! `VICTORY_SHADER_CENSUS=1 VICTORY_MESH_CENSUS=<shaders.rpf> cargo test -p victory --test mesh_census -- --ignored --nocapture`
use std::collections::{BTreeMap, HashSet};

use victory_game::sgd5;
use victory_shader::{Container, DxilProgram, FourCC, HwStage, ShaderKind, emit};

#[test]
#[ignore = "reads a title's shader archive (VICTORY_MESH_CENSUS)"]
fn mesh_census() {
    let Some(path) = std::env::var_os("VICTORY_MESH_CENSUS") else {
        eprintln!("VICTORY_MESH_CENSUS unset");
        return;
    };
    emit::set_host_max_wave(32);
    emit::set_host_f64(false);
    victory_shader::budget::set_translation_budget(Some(std::time::Duration::from_millis(15_000)));
    let data = std::fs::read(&path).expect("read archive");
    assert!(sgd5::is_sgd5(&data), "not SGD5");
    let mut seen = HashSet::new();
    let mut stages: BTreeMap<String, usize> = BTreeMap::new();
    let mut totals = [0u64; emit::census::KINDS.len()];
    let (mut programs, mut translated, mut dxil_bytes) = (0usize, 0usize, 0usize);
    for r in sgd5::records(&data) {
        let Some(bytes) = r.unpack() else { continue };
        let Some(len) = bytes
            .get(0x18..0x1c)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
        else {
            continue;
        };
        let Some(bytes) = bytes.get(..len) else { continue };
        let Ok(c) = Container::parse(bytes) else { continue };
        if !seen.insert(blake3::hash(bytes)) {
            continue;
        }
        let kind = c
            .part(FourCC::DXIL)
            .and_then(|p| DxilProgram::parse(p.data).ok())
            .map(|d| d.kind);
        let Ok(native) = emit::container_program(&c) else {
            *stages.entry(format!("{kind:?} no program")).or_default() += 1;
            continue;
        };
        *stages.entry(format!("{kind:?} {:?}", native.stage)).or_default() += 1;
        let amplification = matches!(kind, Some(ShaderKind::Amplification));
        if native.stage != HwStage::Ms && !amplification {
            continue;
        }
        programs += 1;
        let name = r.name.unwrap_or("?");
        let blake = blake3::hash(bytes).to_hex();
        let host = std::panic::catch_unwind(|| emit::translate(bytes));
        let line = match &host {
            Ok(Ok(h)) => match emit::census::take(&h.dxil) {
                Some(census) => {
                    translated += 1;
                    dxil_bytes += h.dxil.len();
                    let mut s = format!("dxil={}", h.dxil.len());
                    for (i, (k, n)) in emit::census::KINDS.iter().zip(census.counts).enumerate() {
                        totals[i] += u64::from(n);
                        s.push_str(&format!(" {k}={n}"));
                    }
                    s
                }
                None => "no census (VICTORY_SHADER_CENSUS unset?)".to_owned(),
            },
            Ok(Err(e)) => format!("refused: {e}"),
            Err(_) => "PANIC".to_owned(),
        };
        println!(
            "PROGRAM {} {name} kind={kind:?} stage={:?} wave64={} {line}",
            &blake[..16],
            native.stage,
            native.wave64,
        );
    }
    for (k, n) in &stages {
        println!("STAGE {n:6} {k}");
    }
    let mut s = format!("SUMMARY programs={programs} translated={translated} dxil={dxil_bytes}");
    for (k, n) in emit::census::KINDS.iter().zip(totals) {
        s.push_str(&format!(" {k}={n}"));
    }
    println!("{s}");
}
