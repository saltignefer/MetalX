//! Offline census of the depth image analysis (`image_bindings`) over a
//! directory of shader containers: which shaders the runtime would treat
//! as writing an unknown image slot, and why.
//!
//! `victory shader-info <shaders.rpf>` with `VICTORY_SHADER_SAVE=<dir>` writes
//! every container as `<blake3[..16]>.bin`, the hash runtime logs print.
//! Then `VICTORY_IMAGE_BINDINGS_CENSUS=<dir> cargo test -p victory-gpu --lib
//! image_bindings_census -- --ignored --nocapture` prints one TSV row per
//! container with image instructions.

use super::metal_depth_sync::{DepthImageSlots, image_bindings};
use victory_shader::gfx10::{Encoding, Fields, decode};
use victory_shader::native::RootType;
use victory_shader::resource::{Role, Source};
use victory_shader::{Container, FourCC, HwStage, NativeProgram, ir, resource, structure};

/// Why a program's writes have no CPU-known slot, as `image_bindings` decides.
fn unknown_writes(program: &NativeProgram) -> &'static str {
    let code = program.patched_code();
    let Ok(decoded) = decode(&code) else { return "decode" };
    let stores = |name: Option<&str>| name.is_none_or(|n| n.starts_with("image_store") || n.starts_with("image_atomic"));
    let sites: Vec<_> = decoded
        .iter()
        .filter(|inst| inst.encoding == Encoding::Mimg && stores(inst.name()))
        .collect();
    if sites.is_empty() {
        return "none";
    }
    if sites.iter().any(|inst| inst.name().is_none()) {
        return "unnamed_mimg";
    }
    let Ok(ir) = ir::build(&code, program.wave64, program.vgprs) else { return "ir" };
    let Ok(lanes) = structure::structure(&ir) else { return "structure" };
    let Ok(resources) = resource::track(&ir, &program.layout, program.stage, Some(&lanes)) else { return "track" };
    let mut found = Vec::new();
    for descriptor in resources.descriptors.iter().filter(|d| d.role == Role::Resource) {
        let (block, inst) = descriptor.site;
        let instruction = &ir.blocks[block].insts[inst];
        if !matches!(instruction.fields, Fields::Image { .. }) || !stores(instruction.machine.name()) {
            continue;
        }
        found.push(instruction.machine.offset);
        let leaves = descriptor.source.leaves();
        if leaves.is_empty() {
            return "no_leaves";
        }
        for source in leaves {
            let (Source::Loaded { load, .. } | Source::Fetched { load, .. }) = source else { return "not_loaded" };
            let Some((_, address)) = resources.scalar.iter().find(|(site, _)| site == load) else { return "no_address" };
            if address.dynamic.is_some() {
                return "dynamic_index";
            }
            match program.layout.get(address.param).map(|root| root.root) {
                Some(RootType::Table | RootType::ResourceHeap) => {}
                Some(_) => return "root_not_table",
                None => return "no_root",
            }
        }
    }
    if sites.iter().any(|inst| !found.contains(&inst.offset)) {
        return "unmatched_site";
    }
    "exact"
}

#[test]
#[ignore = "reads a container directory named by VICTORY_IMAGE_BINDINGS_CENSUS"]
fn image_bindings_census() {
    let Some(dir) = std::env::var_os("VICTORY_IMAGE_BINDINGS_CENSUS") else { return };
    let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| Some(e.ok()?.path())).collect();
    paths.sort();
    println!("hash\tstage\treads\twrites\twrite_kinds\twhy");
    for path in paths {
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Some(program) = Container::parse(&bytes)
            .ok()
            .and_then(|c| victory_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
            .and_then(|programs| {
                programs
                    .into_iter()
                    .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
            })
        else {
            continue;
        };
        let mut slots = DepthImageSlots::empty();
        slots.add(&image_bindings(std::slice::from_ref(&program)), |_, _| 0);
        let count = |slots: &Option<Vec<u32>>| slots.as_ref().map_or("unknown".to_owned(), |s| s.len().to_string());
        let (reads, writes) = (count(&slots.reads), count(&slots.writes));
        if reads == "0" && writes == "0" {
            continue;
        }
        let hash = path.file_stem().unwrap().to_string_lossy();
        println!("{hash}\t{:?}\t{reads}\t{writes}\t{:?}\t{}", program.stage, slots.write_kinds, unknown_writes(&program));
    }
}
