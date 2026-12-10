//! The ray-tracing programs of a title's shader archive, as the Metal host
//! translates them with the lift on: which node tests are lifted, the query
//! each traces with, why the others keep M1's, and whether the program
//! prints as direct MSL.
//!
//! `VICTORY_RT_CENSUS=<shaders.rpf> VICTORY_RT_LIFT=1 cargo test -p victory --test rt_census -- --ignored --nocapture`
use std::collections::{BTreeMap, HashSet};

use victory_game::sgd5;
use victory_shader::{Container, emit, gfx10};

fn has_node_test(code: &[u8]) -> bool {
    gfx10::decode(code).is_ok_and(|insts| {
        insts
            .iter()
            .any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
    })
}

/// The program as the translator sees it (the `irdump` example's form).
fn dump(native: &victory_shader::NativeProgram) {
    let Ok(p) = victory_shader::spill::build(native) else {
        println!("DUMP: no IR");
        return;
    };
    for (b, blk) in p.blocks.iter().enumerate() {
        println!(
            "DUMP == block {b} @{:#x} preds={:?} exit={:?}",
            blk.offset, blk.preds, blk.exit
        );
        for i in &blk.insts {
            println!(
                "DUMP   {:#06x} {}",
                i.machine.offset,
                i.machine.text(p.wave64)
            );
        }
    }
}

/// `VICTORY_RT_CENSUS_MSL=<dir>`: the program's safe-math source as `<hash>.metal`, every root
/// at its own 8-byte slot (root descriptors), and `<hash>.dxil.b3` (its DXIL's BLAKE3), so two
/// runs can be compared for a stable `.vmsl` key and the sources checked offline.
fn save_msl(dir: &std::path::Path, container: &[u8], dxil: &[u8], k: &victory_shader::msl::Kernel) {
    use victory_shader::msl::{Binding, Location, MathMode, Root};
    let layout: Vec<Location> = k
        .roots()
        .iter()
        .enumerate()
        .map(|(i, root)| Location {
            binding: match *root {
                Root::UserData => Binding::UserData,
                Root::Cbv(s) => Binding::RootCbv(s),
                Root::Srv(s) => Binding::RootSrv(s),
                Root::Uav(s) => Binding::RootUav(s),
                Root::StaticSamplers => Binding::StaticSamplers,
            },
            offset: 8 * i as u32,
        })
        .collect();
    let name = &blake3::hash(container).to_hex()[..16];
    match k.source(&layout, MathMode::Safe) {
        Ok(source) => std::fs::write(dir.join(format!("{name}.metal")), source).expect("write source"),
        Err(e) => println!("  no source: {}", e.0),
    }
    std::fs::write(dir.join(format!("{name}.dxil.b3")), blake3::hash(dxil).to_hex().as_str())
        .expect("write DXIL hash");
}

#[test]
#[ignore = "reads a title's shader archive (VICTORY_RT_CENSUS)"]
fn rt_census() {
    let Some(path) = std::env::var_os("VICTORY_RT_CENSUS") else {
        eprintln!("VICTORY_RT_CENSUS unset");
        return;
    };
    emit::set_host_max_wave(32);
    emit::set_host_f64(false);
    // The RT M2 levers, as `set_metal_shader_target` hands them over from the flag registry.
    // (This crate does not depend on the registry; the names are the registered levers.)
    const RT_M2: [&str; 2] = ["VICTORY_SHADER_RT_M2_PROVE_V2", "VICTORY_SHADER_RT_M2_FORCE"];
    let [prove_v2, force] = RT_M2.map(|name| std::env::var(name).ok());
    emit::set_rt_m2(prove_v2.as_deref(), force.as_deref());
    const RT_FIRST_HIT: [&str; 1] = ["VICTORY_SHADER_RT_FIRST_HIT"];
    let [first_hit] = RT_FIRST_HIT.map(|name| std::env::var(name).ok());
    emit::set_rt_first_hit(first_hit.as_deref());
    // The Metal host's budget (`victory-gpu` `TRANSLATION_BUDGET_MS`): a program past it
    // is translated again with the optional passes off, as a run does.
    victory_shader::budget::set_translation_budget(Some(std::time::Duration::from_millis(15_000)));
    let data = std::fs::read(&path).expect("read archive");
    assert!(sgd5::is_sgd5(&data), "not SGD5");
    let mut seen = HashSet::new();
    let (mut programs, mut sites, mut lifted) = (0, 0, 0);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut refused: BTreeMap<&str, usize> = BTreeMap::new();
    let mut why: BTreeMap<&str, usize> = BTreeMap::new();
    let mut first_hit_why: BTreeMap<&str, usize> = BTreeMap::new();
    let mut msl: BTreeMap<String, usize> = BTreeMap::new();
    for r in sgd5::records(&data) {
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
        let name = r.name.unwrap_or("?");
        if let Some(dir) = std::env::var_os("VICTORY_RT_CENSUS_SAVE") {
            let file = format!(
                "{}.{}.cdxil",
                name.replace([':', '/'], "_"),
                &blake3::hash(bytes).to_hex()[..16]
            );
            std::fs::write(std::path::Path::new(&dir).join(file), bytes).expect("save container");
        }
        // `VICTORY_RT_CENSUS_DUMP=<name part>`: only those programs, with their IR.
        match std::env::var("VICTORY_RT_CENSUS_DUMP") {
            Ok(f) if name.contains(&f) => dump(&native),
            Ok(_) => continue,
            Err(_) => {}
        }
        let host = std::panic::catch_unwind(|| emit::translate(bytes));
        let attempt = victory_shader::budget::last_attempt();
        // The lift report is set late in a translation: one that failed or panicked left
        // the previous program's, which must not count again.
        let report = match &host {
            Ok(Ok(_)) => emit::last_rt_lift(),
            _ => emit::RtLift::default(),
        };
        let line = match &host {
            // A reprint of a program past its budget runs again with no deadline
            // (`msl::kernel_for_program`): not asked here.
            Ok(Ok(h)) if attempt != victory_shader::budget::Attempt::Full => {
                format!(
                    "DXIL {} B, kernel not asked (past the budget)",
                    h.dxil.len()
                )
            }
            Ok(Ok(h)) => {
                // `VICTORY_SHADER_RT_OPT=1`: ray queries printed ([`msl::Options::rays`]).
                let options = victory_shader::msl::Options {
                    rays: std::env::var("VICTORY_SHADER_RT_OPT").is_ok_and(|v| v == "1"),
                    ..Default::default()
                };
                let kernel = match victory_shader::msl::with_options(options, || {
                    victory_shader::msl::kernel_for(bytes, &h.dxil)
                }) {
                    Ok(k) => {
                        if let Some(dir) = std::env::var_os("VICTORY_RT_CENSUS_MSL") {
                            save_msl(std::path::Path::new(&dir), bytes, &h.dxil, &k);
                        }
                        "direct MSL".to_owned()
                    }
                    Err(e) => format!("MSC ({})", e.0),
                };
                *msl.entry(kernel.clone()).or_default() += 1;
                format!("DXIL {} B, {kernel}", h.dxil.len())
            }
            Ok(Err(e)) => format!("refused: {e}"),
            Err(_) => "PANIC".to_owned(),
        };
        let blake = blake3::hash(bytes).to_hex();
        println!(
            "PROGRAM {} {name} stage={:?} wave64={} {attempt:?} lifted={} refused={} {line}",
            &blake[..16],
            native.stage,
            native.wave64,
            report.lifted,
            report.refused.len()
        );
        sites += report.lifted as usize + report.refused.len();
        lifted += report.lifted as usize;
        for (off, w) in &report.refused {
            println!("  refused @{off:#x}: {w}");
            *refused.entry(w).or_default() += 1;
        }
        for t in &report.traces {
            let kind = if t.dynamic {
                format!(
                    "dynamic mask={:#x}{} opaque_path={}",
                    t.mask,
                    if t.mask_dynamic { " (run-time)" } else { "" },
                    t.shows
                )
            } else if t.why.is_empty() || t.shows {
                format!(
                    "static flags={:#x} mask={:#x}{} opaque_path={}",
                    t.ray_flags,
                    t.mask,
                    if t.mask_dynamic { " (run-time)" } else { "" },
                    t.shows
                )
            } else {
                "M1 (FORCE_NON_OPAQUE, mask 0xff)".to_owned()
            };
            println!(
                "  site @{:#x} {} {kind} why={:?}",
                t.offset,
                if t.shared { "shared" } else { "mixed" },
                t.why
            );
            // `VICTORY_SHADER_RT_FIRST_HIT`: why a trace with proven flags has no first hit.
            if let Some(w) = t.first_hit_why {
                println!("    first_hit_why: {w}");
                *first_hit_why.entry(w).or_default() += 1;
            }
            *kinds
                .entry(format!(
                    "{} {kind}",
                    if t.shared { "shared" } else { "mixed" }
                ))
                .or_default() += 1;
            for w in &t.why {
                *why.entry(w).or_default() += 1;
            }
        }
    }
    println!("SUMMARY programs={programs} node_tests={sites} lifted={lifted}");
    for (k, n) in &kinds {
        println!("  trace {n:4} {k}");
    }
    for (k, n) in &refused {
        println!("  refused {n:4} {k}");
    }
    for (k, n) in &why {
        println!("  why {n:4} {k}");
    }
    for (k, n) in &first_hit_why {
        println!("  first_hit_why {n:4} {k}");
    }
    for (k, n) in &msl {
        println!("  kernel {n:4} {k}");
    }
}
