//! Offline census of the compute hazard facts (`metal_ccs_summary`) over a
//! directory of shader containers: what makes a program's dispatches
//! unknown to the hazard planner, and which unknown accesses only read.
//!
//! `VICTORY_CCS_CENSUS=<dir>` names a directory of `<hash>.container` or
//! `<hash>.bin` files (`VICTORY_SHADER_SAVE`); `cargo test -p victory-gpu
//! --lib ccs_census -- --ignored --nocapture` prints one block per compute
//! container. Cargo's `--config 'env.VICTORY_CCS_CENSUS="<dir>"'` passes the
//! directory where the command line cannot set the environment.

use super::metal_ccs_summary::{AccessSummary, summarize, write_binding_slots};
use super::metal_submit_plan::HeapAccess;
use victory_shader::gfx10::Encoding;
use victory_shader::resource::{self, BvhNodes, CODE, MEMORY, Role, Source};
use victory_shader::{Container, HwStage, RootType, structure};

/// The sites that set [`AccessSummary::unnamed_buffer`], by the summary's
/// own conditions (`summarize`): `(encoding, name, why)` with a count each.
fn unnamed_buffer_sites(p: &victory_shader::ir::Program, layout: &[victory_shader::RootParam], resources: &resource::Resources) -> Vec<String> {
    let mut found = std::collections::BTreeMap::<String, usize>::new();
    let root_of = |param: usize| layout.get(param).map(|rp| rp.root);
    for (block, code) in p.blocks.iter().enumerate() {
        for (index, inst) in code.insts.iter().enumerate() {
            let encoding = inst.machine.encoding;
            let name = inst.machine.name().unwrap_or("?").to_owned();
            let image_read = encoding == Encoding::Mimg
                && inst.machine.name().is_some_and(|n| !n.starts_with("image_bvh") && !n.contains("store") && !n.contains("atomic"));
            let mut note = |why: String| *found.entry(format!("{encoding:?}:{name}:{why}")).or_default() += 1;
            let mut at_address = false;
            for (_, address) in resources.scalar.iter().filter(|(site, _)| *site == (block, index)) {
                at_address = true;
                if address.param != CODE && layout.get(address.param).is_none() {
                    note(if address.param == MEMORY { "address_memory".into() } else { "address_unlisted".into() });
                }
            }
            let mut described = false;
            for descriptor in resources.descriptors.iter().filter(|d| d.site == (block, index) && d.role == Role::Resource) {
                described = true;
                for leaf in descriptor.source.leaves() {
                    if image_read {
                        continue;
                    }
                    let why = match leaf {
                        Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
                            let address = resources.scalar.iter().find(|(site, _)| site == load).map(|(_, a)| *a);
                            match address.map(|a| (root_of(a.param), a.dynamic.is_some())) {
                                Some((Some(RootType::Table), false)) => continue,
                                Some((Some(RootType::Table), true)) => "heap_table_dynamic".to_owned(),
                                Some((Some(root), _)) => format!("descriptor_from_{root:?}"),
                                Some((None, _)) => "descriptor_from_memory".to_owned(),
                                None => "descriptor_untraced".to_owned(),
                            }
                        }
                        Source::Built { address, .. } => match root_of(address.param) {
                            Some(RootType::Descriptor) if address.dynamic.is_none() => continue,
                            Some(root) => format!("built_from_{root:?}"),
                            None => "built_from_memory".to_owned(),
                        },
                        Source::Constant(_) => "constant".to_owned(),
                        _ => "other".to_owned(),
                    };
                    note(why);
                }
            }
            let touches = matches!(encoding, Encoding::Mubuf | Encoding::Mtbuf | Encoding::Smem | Encoding::Flat | Encoding::Global)
                && !matches!(name.as_str(), "buffer_gl0_inv" | "buffer_gl1_inv")
                && (encoding != Encoding::Smem || name.contains("load") || name.contains("store") || name.contains("atomic") || name == "?");
            if !described && !at_address && (touches || (encoding == Encoding::Mimg && !image_read)) {
                note("no_descriptor".into());
            }
        }
    }
    for (_, nodes) in &resources.bvh {
        if let BvhNodes::Memory { word1, word3 } = nodes {
            *found.entry(format!("bvh_memory:{word1:#x}:{word3:#x}")).or_default() += 1;
        }
    }
    found.into_iter().map(|(k, n)| format!("{k}x{n}")).collect()
}

/// Each resource descriptor leaf and scalar address that reads a table or
/// the resource heap, with how its computed term is made (`heap_unresolved`
/// anatomy).
fn heap_sources(p: &victory_shader::ir::Program, layout: &[victory_shader::RootParam], resources: &resource::Resources) -> Vec<String> {
    use victory_shader::ir::Value;
    let mut defs = std::collections::HashMap::<Value, (usize, usize)>::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, (b, i));
            }
        }
    }
    let params: std::collections::HashMap<Value, (usize, u32)> = resources.params.iter().map(|&(v, i, d)| (v, (i, d))).collect();
    let describe = |a: &resource::Address| match layout.get(a.param) {
        Some(rp) => format!("{:?}#{}+{:#x}", rp.root, rp.slot, a.offset),
        None if a.param == MEMORY => format!("memory+{:#x}", a.offset),
        None if a.param == resource::CODE => format!("code+{:#x}", a.offset),
        None => format!("param{}+{:#x}", a.param, a.offset),
    };
    struct Trace<'a> {
        p: &'a victory_shader::ir::Program,
        defs: std::collections::HashMap<Value, (usize, usize)>,
        params: std::collections::HashMap<Value, (usize, u32)>,
        layout: &'a [victory_shader::RootParam],
        resources: &'a resource::Resources,
    }
    impl Trace<'_> {
        /// How `v` is made, `depth` definitions deep.
        fn chain(&self, v: Value, depth: u32, describe: &dyn Fn(&resource::Address) -> String) -> String {
            if let Some(&(i, d)) = self.params.get(&v) {
                return self.layout.get(i).map_or(format!("param{i}.{d}"), |rp| format!("{:?}#{}.{d}", rp.root, rp.slot));
            }
            let Some(&(b, i)) = self.defs.get(&v) else { return format!("v{}", v.0) };
            let inst = &self.p.blocks[b].insts[i];
            let name = inst.name();
            if let Some((_, a)) = self.resources.scalar.iter().find(|(site, _)| *site == (b, i)) {
                let dynamic = a.dynamic.map(|d| if depth == 0 { "..".into() } else { self.chain(d, depth - 1, describe) });
                return format!("{name}[{}{}]", describe(a), dynamic.map_or(String::new(), |d| format!(" + {d}")));
            }
            if depth == 0 {
                return format!("{name}(..)");
            }
            use victory_shader::ir::{EXEC, Reg};
            let args: Vec<String> = inst.reads.iter()
                .filter(|(r, _)| !matches!(r, Reg::Scc) && *r != Reg::S(EXEC) && *r != Reg::S(EXEC + 1))
                .map(|&(_, a)| self.chain(a, depth - 1, describe)).collect();
            format!("{name}({})", args.join(", "))
        }
    }
    let trace = Trace { p, defs, params, layout, resources };
    let mut out = Vec::new();
    let heap_root = |a: &resource::Address| layout.get(a.param).is_some_and(|rp| matches!(rp.root, RootType::Table | RootType::ResourceHeap));
    for d in resources.descriptors.iter().filter(|d| d.role == Role::Resource) {
        for leaf in d.source.leaves() {
            let (kind, address) = match leaf {
                Source::Loaded { load, .. } => ("loaded", resources.scalar.iter().find(|(s, _)| s == load).map(|(_, a)| *a)),
                Source::Fetched { load, .. } => ("fetched", resources.scalar.iter().find(|(s, _)| s == load).map(|(_, a)| *a)),
                Source::Built { address, .. } => ("built", Some(*address)),
                _ => continue,
            };
            let Some(a) = address else {
                out.push(format!("{kind} untraced at {:?}", d.site));
                continue;
            };
            if !heap_root(&a) {
                continue;
            }
            let shape = if matches!(d.source, Source::Loaded { .. } | Source::Fetched { .. } | Source::Built { .. }) { "direct" } else { "choice" };
            let dynamic = a.dynamic.map(|v| trace.chain(v, 7, &describe));
            out.push(format!("{kind}/{shape} {} {}{}", p.blocks[d.site.0].insts[d.site.1].name(), describe(&a), dynamic.map_or(String::new(), |d| format!(" idx={d}"))));
        }
    }
    for (site, a) in &resources.scalar {
        if heap_root(a) && !resources.descriptors.iter().any(|d| d.source.leaves().iter().any(|l| matches!(l, Source::Loaded { load, .. } | Source::Fetched { load, .. } if load == site))) {
            let dynamic = a.dynamic.map(|v| trace.chain(v, 7, &describe));
            out.push(format!("data {} {}{}", p.blocks[site.0].insts[site.1].name(), describe(a), dynamic.map_or(String::new(), |d| format!(" idx={d}"))));
        }
    }
    out.push(format!("root_indexed_views={:?}", resources.root_indexed_views));
    out.sort();
    out.dedup();
    out
}

fn flags(s: &AccessSummary) -> String {
    let mut on = Vec::new();
    for (set, name) in [
        (s.writes_texture, "writes_texture"),
        (s.unlisted_write, "unlisted_write"),
        (s.raw_write, "raw_write"),
        (s.unnamed_write, "unnamed_write"),
        (s.unnamed_image_write, "unnamed_image_write"),
        (s.unnamed_image_read, "unnamed_image_read"),
        (s.unnamed_buffer, "unnamed_buffer"),
    ] {
        if set {
            on.push(name);
        }
    }
    on.join(",")
}

/// W12-193's taxonomy of a program with no exact slot list: what it reads
/// that no binding names, and what it writes.
/// - `unnamed_write`: some store or atomic is unnamed (V1 refuses it);
/// - `ro_buf_zero_writes`, `ro_buf_buffer_writes`, `ro_buf_texture_writes`,
///   `ro_buf_buffer_texture_writes`: unnamed buffer reads alone, and named
///   writes of that kind (or none);
/// - `image_only_*`: W12-180's shape, heap image reads alone.
fn v2_class(s: &AccessSummary) -> String {
    use super::metal_ccs_summary::BindingAccess;
    if s.unnamed_write || s.raw_write {
        return "unnamed_write".into();
    }
    let buffer = s.bindings.iter().map(|(_, a)| a).chain(s.roots.iter().map(|(_, a)| a)).any(|a| !matches!(a, BindingAccess::Read));
    let texture = s.writes_texture || s.unnamed_image_write;
    let writes = match (buffer, texture) {
        (false, false) => "zero_writes",
        (true, false) => "buffer_writes",
        (false, true) => "texture_writes",
        (true, true) => "buffer_texture_writes",
    };
    format!("{}_{writes}", if s.unnamed_buffer { "ro_buf" } else { "image_only" })
}

#[test]
#[ignore = "reads a container directory named by VICTORY_CCS_CENSUS"]
fn ccs_census() {
    let Some(dir) = std::env::var_os("VICTORY_CCS_CENSUS") else { return };
    let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| Some(e.ok()?.path())).collect();
    paths.sort();
    for path in paths {
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let hash = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Ok(mut native) = victory_shader::emit::container_program(&c) else { continue };
        if native.stage != HwStage::Cs {
            continue;
        }
        victory_shader::emit::host_form(&c, &mut native);
        let Ok(ir) = victory_shader::spill::build(&native) else { println!("{hash}\tir_failed"); continue };
        let Ok(lanes) = structure::structure(&ir) else { println!("{hash}\tstructure_failed"); continue };
        let resources = match resource::track(&ir, &native.layout, native.stage, Some(&lanes)) {
            Ok(resources) => resources,
            Err(_) if victory_shader::pieces::place_heap(&mut native, &ir) => {
                match resource::track(&ir, &native.layout, native.stage, Some(&lanes)) {
                    Ok(resources) => resources,
                    Err(e) => { println!("{hash}\ttrack_failed {e}"); continue }
                }
            }
            Err(e) => { println!("{hash}\ttrack_failed {e}"); continue }
        };
        let summary = summarize(&ir, &native.layout, &native.used, &resources, true);
        let resolved = HeapAccess::resolve(&native.layout, &resources);
        let heap = resolved.as_ref().ok();
        let layout: Vec<String> = native.layout.iter().map(|rp| format!("{}:{:?}", rp.slot, rp.root)).collect();
        let writes_named = write_binding_slots(&summary, &[], |_| Some(0)).is_some();
        let bindings: Vec<String> = summary.bindings.iter().map(|(b, a)| format!("{}+{}:{a:?}", b.slot, b.offset)).collect();
        let roots: Vec<String> = summary.roots.iter().map(|(s, a)| format!("{s}:{a:?}")).collect();
        let why = resolved.as_ref().err().map_or("", |why| why.key());
        println!("{hash}\theap_resolved={}\theap_why={why}\tflags={}\twrites_named={writes_named}", heap.is_some(), flags(&summary));
        if heap.is_none() {
            // `VICTORY_METAL_CCS_CONST_WINDOW`: what the rule can list of it
            // offline (the runtime still needs every binding slot in the
            // view heap and each window's bound entry the live one).
            let rule = if super::metal_ccs_hazards::reads_listed(true, false, Some(&summary)) { "bindings" } else { "unknown" };
            println!("  const_window_rule={rule}");
            // `VICTORY_METAL_CCS_HEAP_RESOLVE`: H1 (the residue) and H2.
            let residue = super::metal_heap_access::heap_residue(&ir, &native.layout, &resources);
            let admitted = super::metal_ccs_hazards::heap_resolve_admits(&AccessSummary { heap_residue: residue, ..summary.clone() });
            println!("  heap_residue={}\theap_resolve_rule={}", residue.map_or("none".into(), |n| n.to_string()), if admitted { "admitted" } else { "refused" });
            // `VICTORY_METAL_CCS_HEAP_RESOLVE_V2` (W12-193): V1 offline, and the
            // write shape of the program.
            let ray_resolve = super::metal_rt::ray_pass(|name| bytes.windows(name.len()).any(|w| w == name)) == super::metal_rt::RayPass::Resolve;
            let v2 = super::metal_ccs_hazards::heap_resolve_v2_admits(&summary, ray_resolve);
            println!("  heap_resolve_v2_rule={}\tv2_class={}", if v2 { "admitted" } else { "refused" }, v2_class(&summary));
            for line in heap_sources(&ir, &native.layout, &resources) {
                println!("  heap_source {line}");
            }
        }
        println!("  layout={}", layout.join(" "));
        println!("  bindings={}", bindings.join(" "));
        println!("  roots={}", roots.join(" "));
        println!("  unnamed_buffer_sites={}", unnamed_buffer_sites(&ir, &native.layout, &resources).join(" "));
    }
}

/// W12-180: `660814153af43185` (CS_UpdateParticles) from the census
/// directory. Its heap access fails on one resource-heap load alone, which
/// only an image sample takes; the residue walk lists everything else, and
/// the summary names every buffer access and store.
#[test]
#[ignore = "reads 660814153af43185.container from the directory VICTORY_CCS_CENSUS names"]
fn update_particles_heap_residue() {
    let Some(dir) = std::env::var_os("VICTORY_CCS_CENSUS") else { return };
    let bytes = std::fs::read(std::path::Path::new(&dir).join("660814153af43185.container")).expect("the container");
    let c = Container::parse(&bytes).unwrap();
    let mut native = victory_shader::emit::container_program(&c).unwrap();
    assert_eq!(native.stage, HwStage::Cs);
    victory_shader::emit::host_form(&c, &mut native);
    let ir = victory_shader::spill::build(&native).unwrap();
    let lanes = structure::structure(&ir).unwrap();
    let resources = match resource::track(&ir, &native.layout, native.stage, Some(&lanes)) {
        Ok(resources) => resources,
        Err(_) => {
            assert!(victory_shader::pieces::place_heap(&mut native, &ir));
            resource::track(&ir, &native.layout, native.stage, Some(&lanes)).unwrap()
        }
    };
    use super::metal_heap_access::{Unresolved, heap_residue, image_read};
    assert_eq!(HeapAccess::resolve(&native.layout, &resources), Err(Unresolved::ResourceHeapLoad));
    // The one heap descriptor: an `image_sample_l` at a dynamic index.
    let heap: Vec<_> = resources.descriptors.iter().filter(|d| d.role == Role::Resource).filter(|d| {
        d.source.leaves().iter().any(|leaf| matches!(leaf, Source::Loaded { load, .. } | Source::Fetched { load, .. }
            if resources.scalar.iter().any(|(site, a)| site == load && native.layout.get(a.param).is_some_and(|p| p.root == RootType::ResourceHeap))))
    }).collect();
    assert_eq!(heap.len(), 1);
    assert_eq!(ir.blocks[heap[0].site.0].insts[heap[0].site.1].name(), "image_sample_l");
    assert!(image_read(&ir, heap[0].site));
    assert_eq!(heap_residue(&ir, &native.layout, &resources), Some(1));
    let summary = summarize(&ir, &native.layout, &native.used, &resources, true);
    assert!(!summary.unnamed_buffer && !summary.unnamed_write && !summary.raw_write && !summary.writes_texture);
    assert!(summary.unnamed_image_read);
    assert!(super::metal_ccs_hazards::heap_resolve_admits(&AccessSummary { heap_residue: Some(1), ..summary }));
}
