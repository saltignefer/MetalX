use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::legacy_shader_cache::{PER_CONTAINER_SWITCHES, TRANSLATION_SWITCHES, hash_switches};

// These legacy switches stay hashed to preserve existing cache fingerprints.
const KNOWN_DEAD_HASHED_SWITCHES: &[&str] = &["VICTORY_MESH_OUTPUT_STRICT", "VICTORY_DEBUG_PS"];

const ACCESSOR_HASHED_SWITCHES: &[&str] = &[
    "VICTORY_SHADER_LOOP_LIMIT",
    "VICTORY_EARLY_DEPTH",
    "VICTORY_GROUP_SYNC",
    "VICTORY_SHADER_OPT",
    // Folded into `shader_opt()` (its pass bit), which the cache hashes.
    "VICTORY_SHADER_EXEC_SSA",
    // Folded into `shader_opt()` too (SINK_SAMPLES); the Metal PSO identity hashes it when on.
    "VICTORY_SHADER_SINK_SAMPLES",
    // Folded into `shader_opt()` (SPILL_DIET_V2); `shader_cache::build` and the Metal PSO
    // identity (`FailedPsos::open`) hash its name when on.
    "VICTORY_SHADER_SPILL_DIET_V2",
    // Folded into `shader_opt()` (RT_DIET, W12-195); `shader_cache::build` and the Metal PSO
    // identity (`FailedPsos::open`) hash its name when on.
    "VICTORY_SHADER_RT_DIET",
    // W12-155: hashed as `emit::wave32_proven_key()` only when on, by `shader_cache::build` and
    // the Metal PSO identity, so the keys with it off are as before the switch.
    "VICTORY_SHADER_WAVE32_PROVEN",
    // W12-199: hashed by `shader_cache::build` and the Metal PSO identity only when on.
    "VICTORY_SHADER_MESH_ALIKE",
    // Folded into `shader_opt()` (POISON_EXACT, W12-170); `shader_cache::build` and the Metal
    // PSO identity (`FailedPsos::open`) hash its name when on.
    "VICTORY_SHADER_POISON_EXACT",
    // W12-183: hashed as `emit::wave32_proven_v2_key()` only when on, as W12-155's.
    "VICTORY_SHADER_WAVE32_PROVEN_V2",
    // W12-220: hashed as `emit::wave32_lds_v2_key()` only when on, as W12-155's.
    "VICTORY_SHADER_WAVE32_LDS_V2",
    // W12-219: hashed as `emit::wave32_proven_v3_key()` only when on, as W12-183's.
    "VICTORY_SHADER_WAVE32_PROVEN_V3",
    // W12-241: hashed as `emit::remat_v2_key()` only when on (`shader_cache::hash_remat_v2`), by
    // `shader_cache::build`, the rectangle pixel cache and the Metal PSO identity.
    "VICTORY_SHADER_REMAT_V2",
    // W12-264: hashed as `emit::wave64_barrier_diet_key()` only when on
    // (`shader_cache::hash_wave64_barrier_diet`), by `shader_cache::build`, the rectangle pixel
    // cache, the Metal PSO identity and `-bd` AIR shards.
    "VICTORY_SHADER_WAVE64_BARRIER_DIET",
    // W12-265: hashed as `emit::remat_v3_ir_key()` in DXIL/rectangle caches (`hash_remat_v3`)
    // and via `metal_direct_msl_remat_v3` in Direct MSL `.vmsl` keys, `-rv3` AIR shards, and
    // the Metal PSO failure fingerprint.
    "VICTORY_SHADER_REMAT_V3",
    // W12-266: folded into `shader_opt()` (TYPED_BUF_CSE) and Direct MSL options; hashed by
    // `shader_cache::build`, the rectangle pixel cache, Direct MSL `.vmsl`/archive keys and
    // the Metal PSO failure fingerprint only when on (`1`/`on`, default off).
    "VICTORY_SHADER_TYPED_BUF_CSE",
    // W12-318: lossless typed-buffer v2 loop/LCA CSE (`1`/`on`, default off); folded into
    // `shader_opt()` (TYPED_BUF_CSE) and Direct MSL options, and hashed by `shader_cache::build`,
    // the rectangle pixel cache, Direct MSL `.vmsl`/archive keys, and the Metal PSO failure
    // fingerprint only when on.
    "VICTORY_SHADER_TYPED_BUF_V2",
    // W12-317: lossless pixel shader optimizations (loop-bound elision, intra-block pressure
    // sink, Direct MSL conservative depth/coverage outputs); hashed by `shader_cache::build`,
    // `rectangle_pixel`, Direct MSL fragment `.vmsl`/archive keys (`-psopt`), and the Metal PSO
    // failure fingerprint only when on (`1`/`on`, default off).
    "VICTORY_SHADER_PS_OPT_V1",
    // W12-284: hashed as `emit::agx_spill_uniform_dxil_key()` into DXIL caches when `spill` is
    // active, and into Direct MSL `.vmsl`/`.vmsf`/archive/PSO failure keys whenever active.
    "VICTORY_SHADER_AGX_SPILL_UNIFORM",
    // W12-283: hashed as `agx_exchange_slim::mode().key()` only when on
    // (`shader_cache::hash_agx_exchange_slim`), by `shader_cache::build`, rectangle pixel cache,
    // Direct MSL printer version, and Metal PSO identity.
    "VICTORY_SHADER_AGX_EXCHANGE_SLIM",
    // W12-293: hashed as `emit::agx_fp16_sat_opt_key()` only when on (`shader_cache::hash_agx_fp16_sat`),
    // by `shader_cache::build`, the rectangle pixel cache and the Metal PSO identity.
    "VICTORY_SHADER_AGX_FP16_SAT_OPT",
];

const DIAGNOSTIC_ONLY_SWITCHES: &[&str] = &[
    "VICTORY_WAVE_WHY",
    "VICTORY_DESC_WHY",
    "VICTORY_SHADER_CENSUS",
    "VICTORY_PIPELINE_DUMP",
    "VICTORY_DXIL",
    "VICTORY_WARP",
    "VICTORY_D3D12_DEBUG",
];

// Direct MSL (compute and pixel) prints the module the translator already made: the
// switches pick the pipeline's Metal function, never a translation or its DXIL, so the
// GPU backend reads them and the shader cache does not hash them.
const DIRECT_MSL_BACKEND_SWITCHES: &[&str] = &[
    "VICTORY_SHADER_DIRECT_MSL",
    "VICTORY_SHADER_DIRECT_MSL_FAST_MATH",
    "VICTORY_SHADER_DIRECT_MSL_PS",
    "VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP",
    // W12-175: scopes the fragment printer (`msl::with_discard_return`); the backend keys fragment `.vmsl` entries,
    // archive keys and the PSO failure fingerprint apart when on.
    "VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN",
    "VICTORY_SHADER_DIRECT_MSL_CS",
    "VICTORY_SHADER_DIRECT_MSL_CS_HASHES",
    "VICTORY_SHADER_DIRECT_MSL_PS_WF",
    "VICTORY_SHADER_DIRECT_MSL_PS_COMPACT",
    // W12-227: lean direct MSL (`msl::Options::lean`, `msl::with_fragment_lean`); the backend keys compute and
    // fragment `.vmsl` entries, archive keys and files and the PSO failure fingerprint apart when on.
    "VICTORY_SHADER_DIRECT_MSL_LEAN",
    // W12-242: fast-bounds constant buffer rows (`msl::Options::fast_bounds`, `msl::with_fragment_fast_bounds`); the
    // backend keys compute and fragment `.vmsl` entries, archive keys and files and the PSO failure fingerprint apart
    // when on.
    "VICTORY_SHADER_DMSL_FAST_BOUNDS",
    // W12-250: lossless raw/root bounds collapse, single-rem vectors, coalescing and fragment descriptor caching
    // (`msl::Options::bounds_v2`, `msl::with_fragment_bounds_v2`); the backend keys compute and fragment `.vmsl`
    // entries, archive keys and files (`-fb2`) and the PSO failure fingerprint apart when on.
    "VICTORY_SHADER_DMSL_BOUNDS_V2",
    // W12-316: lossless tail-free/aligned vector bounds, loop-invariant range hoisting, and contract(on)
    // (`msl::Options::bounds_v3`, `msl::with_fragment_bounds_v3`); keys compute and fragment `.vmsl`
    // entries, archive keys and files (`-fb3`) and the PSO failure fingerprint apart when on.
    "VICTORY_SHADER_DMSL_BOUNDS_V3",
    // W12-255: lossless SRV texture.read optimizations (`msl::Options::tex_read`, `msl::with_fragment_tex_read`);
    // keys compute and fragment `.vmsl` entries, archive keys and files and the PSO failure fingerprint apart.
    "VICTORY_SHADER_DMSL_TEX_READ_OPT",
    // W12-294: AGX vector-load (`vm_ld3`/`vm_st3`), 32-bit `simd_ballot` + `simd_prefix_exclusive_sum`, and compute
    // uniform-address `vm_atomic_add` (`msl::Options::agx_vec_ballot`, `msl::with_fragment_agx_vec_ballot`); the
    // backend keys compute and fragment `.vmsl` entries, archive keys and files (`-agxvb`), and the PSO failure
    // fingerprint apart when on (zero DXIL changes).
    "VICTORY_SHADER_AGX_VEC_BALLOT_OPT",
];

// Hashed translation switches the host reads (`dxil_warm::set_metal_shader_target`) and hands
// to the translator, which does not depend on the flag registry.
const HOST_SET_SWITCHES: &[&str] = &[
    "VICTORY_SHADER_CVT_LEAN",
    "VICTORY_SHADER_POISON_BOUNDS",
    "VICTORY_SHADER_ZERO_SIGN",
    "VICTORY_SHADER_OWN_INDEX_WATERFALL",
    "VICTORY_SHADER_RT_M2_PROVE_V2",
    "VICTORY_SHADER_RT_M2_FORCE",
    "VICTORY_SHADER_RT_FIRST_HIT",
];

#[test]
fn every_host_set_switch_is_hashed_and_read_where_the_target_is_set() {
    let warm = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/pipeline/dxil_warm.rs")).unwrap();
    for key in HOST_SET_SWITCHES {
        assert!(TRANSLATION_SWITCHES.contains(key), "{key} is not hashed");
        assert!(warm.contains(&format!("flag_var!(\"{key}\")")), "{key} is not read in dxil_warm.rs");
    }
}

/// Every `VICTORY_*` variable production code under `dir` reads, with every file that reads it.
fn shader_env_reads(dir: &Path, reads: &mut BTreeMap<String, BTreeSet<PathBuf>>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            shader_env_reads(&path, reads);
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        if !name.ends_with(".rs") || name.ends_with("_tests.rs") {
            continue;
        }
        let source = std::fs::read_to_string(&path).unwrap();
        let mut lines = source.lines();
        let mut production = String::new();
        while let Some(line) = lines.next() {
            if line == "#[cfg(test)]" {
                // Skip the annotated item, then resume scanning production code.
                for item_line in lines.by_ref() {
                    if item_line == "}"
                        || item_line == "};"
                        || (!item_line.starts_with(char::is_whitespace) && item_line.ends_with(';'))
                    {
                        break;
                    }
                }
            } else if !line.trim_start().starts_with("//") {
                production.push_str(line);
                production.push('\n');
            }
        }
        // `env::var(_os)(` and the registry's `flag_var(_os)!(` (victory_flags).
        let sites: Vec<_> = ["env::var", "flag_var"]
            .into_iter()
            .flat_map(|marker| production.match_indices(marker).map(move |(offset, _)| (offset, marker)))
            .collect();
        for (offset, marker) in sites {
            if production[..offset].ends_with(|c: char| c.is_alphanumeric() || c == '_') {
                continue;
            }
            let args = &production[offset + marker.len()..];
            let args = args.strip_prefix("_os").unwrap_or(args);
            let args = match marker {
                "flag_var" => match args.strip_prefix('!') {
                    Some(args) => args,
                    None => continue,
                },
                _ => args,
            };
            if let Some((key, _)) = args
                .trim_start()
                .strip_prefix('(')
                .and_then(|args| args.trim_start().strip_prefix('"'))
                .and_then(|args| args.split_once('"'))
                && key.starts_with("VICTORY_")
            {
                reads.entry(key.to_owned()).or_default().insert(path.clone());
            }
        }
    }
}

#[test]
fn every_shader_env_var_is_hashed_or_explicitly_diagnostic() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../victory-shader/src");
    let mut reads = BTreeMap::new();
    shader_env_reads(&source, &mut reads);
    assert!(
        !reads.is_empty(),
        "no VICTORY_* environment reads in {}",
        source.display()
    );
    let unclassified: Vec<_> = reads
        .iter()
        .filter(|(key, _)| {
            !TRANSLATION_SWITCHES.contains(&key.as_str())
                && !PER_CONTAINER_SWITCHES.contains(&key.as_str())
                && !ACCESSOR_HASHED_SWITCHES.contains(&key.as_str())
                && !DIAGNOSTIC_ONLY_SWITCHES.contains(&key.as_str())
        })
        .collect();
    assert!(
        unclassified.is_empty(),
        "unclassified shader environment reads: {unclassified:?}"
    );
}

#[test]
fn every_hashed_switch_is_read_or_explicitly_legacy() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../victory-shader/src");
    let mut reads = BTreeMap::new();
    shader_env_reads(&source, &mut reads);
    let unread: Vec<_> = TRANSLATION_SWITCHES
        .iter()
        .chain(PER_CONTAINER_SWITCHES)
        .copied()
        .filter(|key| {
            !reads.contains_key(*key) && !KNOWN_DEAD_HASHED_SWITCHES.contains(key) && !HOST_SET_SWITCHES.contains(key)
        })
        .collect();
    assert!(
        unread.is_empty(),
        "unread hashed shader switches: {unread:?}"
    );
    for key in KNOWN_DEAD_HASHED_SWITCHES {
        assert!(
            TRANSLATION_SWITCHES.contains(key),
            "{key} is no longer hashed"
        );
        assert!(!reads.contains_key(*key), "{key} is now read in production");
    }
}

#[test]
fn first_half_override_changes_the_fingerprint() {
    let fingerprint = |first_half| {
        let mut hash = blake3::Hasher::new();
        hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
            if name == "VICTORY_FIRST_HALF" {
                first_half
            } else {
                None
            }
            .map(std::ffi::OsString::from)
        });
        hash.finalize()
    };
    assert_ne!(fingerprint(None), fingerprint(Some("0")));
}

/// `VICTORY_SHADER_DIRECT_MSL` picks how the Metal backend builds a compute pipeline (direct
/// MSL, own `.vmsl` entries and `compute-pso-dmsl-v2` archive shards), not what the translator
/// emits: the DXIL cache fingerprint must not hash it, or `warm --metal` with the switch on
/// would warm DXIL entries a switch-off run never reads (and the other way round).
#[test]
fn direct_msl_switch_is_backend_only() {
    const SWITCH: &str = "VICTORY_SHADER_DIRECT_MSL";
    let shader = Path::new(env!("CARGO_MANIFEST_DIR")).join("../victory-shader/src");
    let mut reads = BTreeMap::new();
    shader_env_reads(&shader, &mut reads);
    assert!(!reads.contains_key(SWITCH), "the translator reads {SWITCH}");
    assert!(!TRANSLATION_SWITCHES.contains(&SWITCH) && !PER_CONTAINER_SWITCHES.contains(&SWITCH));

    let gpu = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut reads = BTreeMap::new();
    shader_env_reads(&gpu, &mut reads);
    let readers: Vec<_> = reads
        .get(SWITCH)
        .expect("the Metal backend reads the direct MSL switch")
        .iter()
        .map(|path| path.strip_prefix(&gpu).unwrap_or(path).to_owned())
        .collect();
    assert_eq!(
        readers,
        [Path::new("backend").join("metal_direct_msl.rs")],
        "one reader, one meaning"
    );
}

#[test]
fn direct_msl_switches_are_read_by_the_backend_not_the_translator() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut translator = BTreeMap::new();
    shader_env_reads(&root.join("../victory-shader/src"), &mut translator);
    let mut backend = BTreeMap::new();
    shader_env_reads(&root.join("src/backend"), &mut backend);
    for key in DIRECT_MSL_BACKEND_SWITCHES {
        assert!(!translator.contains_key(*key), "{key} is read by the translator: hash it or move it");
        assert!(
            !TRANSLATION_SWITCHES.contains(key) && !PER_CONTAINER_SWITCHES.contains(key),
            "{key} changes no DXIL and must not re-key the shader cache"
        );
        let readers = backend.get(*key);
        assert!(
            readers.is_some_and(|paths| paths.iter().all(|p| p.ends_with("metal_direct_msl.rs"))),
            "{key} is not read where the backend picks the direct pipeline: {readers:?}"
        );
    }
}

/// `VICTORY_WAVE64_PAIRED_COST=3` pairs high-VGPR programs the default `2` schedules, so its
/// translations never meet the default's (unset, empty or `2`) or the opt-outs' entries.
#[test]
fn paired_cost_3_keys_apart_from_the_default() {
    let fingerprint = |set: Option<&str>| {
        let mut hash = blake3::Hasher::new();
        hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
            set.filter(|_| name == "VICTORY_WAVE64_PAIRED_COST").map(std::ffi::OsString::from)
        });
        hash.finalize()
    };
    assert!(TRANSLATION_SWITCHES.contains(&"VICTORY_WAVE64_PAIRED_COST"));
    let v3 = fingerprint(Some("3"));
    for other in [None, Some(""), Some("2"), Some("1"), Some("0")] {
        assert_ne!(v3, fingerprint(other), "{other:?}");
    }
}

/// W12-307 runtime-only PSO scheduling switches (`VICTORY_METAL_PSO_MANIFEST`,
/// `VICTORY_METAL_PSO_THROTTLE`, `VICTORY_METAL_PSO_LOOKAHEAD`) never change
/// DXIL or shader cache keys and are registered in `launcher/macos`'s
/// `CALLER_LEVERS` and `RUNTIME_ONLY_LEVERS`.
#[test]
fn predictive_pso_switches_are_runtime_only_levers() {
    assert_runtime_only_levers(&[
        "VICTORY_METAL_PSO_MANIFEST",
        "VICTORY_METAL_PSO_THROTTLE",
        "VICTORY_METAL_PSO_LOOKAHEAD",
    ]);
}

/// #5981 `VICTORY_METAL_HEAP_FIT_PRUNE` picks which texture heaps are probed,
/// never a shader: read by the backend, passed by the launcher, no cache key.
#[test]
fn heap_fit_prune_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_HEAP_FIT_PRUNE"]);
}

/// L8-1 `VICTORY_METAL_INDIRECT_BATCH_RESCUED` picks which rescued compute write
/// lists the encode-time batcher takes, and W12-165 `VICTORY_METAL_CCS_CONST_WINDOW`
/// which writes the hazard rules list: never a shader, pipeline or cache key.
#[test]
fn indirect_batch_rescued_and_const_window_are_runtime_only_levers() {
    assert_runtime_only_levers(&[
        "VICTORY_METAL_INDIRECT_BATCH_RESCUED",
        "VICTORY_METAL_CCS_CONST_WINDOW",
    ]);
}

/// #5981 L9 C2-2 `VICTORY_METAL_ASYNC_AS_ENCODE` changes when sel 167's
/// answer is read (and a refit's scratch size under `1`), never a shader,
/// pipeline or cache key.
#[test]
fn async_as_encode_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_ASYNC_AS_ENCODE"]);
}

/// L1c `VICTORY_METAL_ORDINARY_VIEW_SAME` decides whether a deferred ordinary
/// slot keeps its entry, never a shader: read by the backend, passed by the
/// launcher, no cache key.
#[test]
fn ordinary_view_same_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_ORDINARY_VIEW_SAME"]);
}

/// `VICTORY_METAL_RT_WRITES_MEMO` decides which ray-resolve write set collects
/// a batch plan reuses, never what they list or a shader: read by the backend,
/// passed by the launcher, no cache key.
#[test]
fn rt_writes_memo_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_RT_WRITES_MEMO"]);
}

/// G2 `VICTORY_METAL_HAZARD_XLATE_BATCH` decides where a hazard-ordered
/// encoder runs its indirect translations (the same translator kernels),
/// never a shader: read by the backend, passed by the launcher, no cache key.
#[test]
fn hazard_xlate_batch_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_HAZARD_XLATE_BATCH"]);
}

/// `VICTORY_MEM_CENSUS` only logs what the process's memory is made of
/// (a thread of its own, every 5 s), never a shader: read by the backend,
/// passed by the launcher, no cache key.
#[test]
fn mem_census_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_MEM_CENSUS"]);
}

/// `VICTORY_METAL_CCS_SLOT_ACCESS_FAST` changes how the compute hazard
/// probes look a slot's access up (a sorted index), never the answer or a
/// shader: read by the backend, passed by the launcher, no cache key.
#[test]
fn ccs_slot_access_fast_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_CCS_SLOT_ACCESS_FAST"]);
}

/// `VICTORY_METAL_PART_CACHE_DELTA` changes how the whole-heap depth parts
/// are brought to a heap's views (a journal of changed slots), never the
/// parts or a shader: read by the backend, passed by the launcher, no cache key.
#[test]
fn part_cache_delta_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_PART_CACHE_DELTA"]);
}

/// G4 `VICTORY_METAL_AMBIENT_GATHER_V2` picks the ambient helper's gather kernel and
/// its groups. The helper builds its libraries from its own source at start
/// (`newLibraryWithSource`: the base one always, the tiled kernels' only under `1`)
/// and keeps no cache of them, so no shader, pipeline or cache key changes.
#[test]
fn ambient_gather_v2_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_AMBIENT_GATHER_V2"]);
}

/// M1b `VICTORY_METAL_HOST_PRESSURE_RELIEF` decides when the reuse cache of
/// retired textures and the textures `REMAP_KEEP` keeps are let go, never a
/// shader, pipeline or cache key: read by the backend, passed by the launcher.
#[test]
fn host_pressure_relief_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_HOST_PRESSURE_RELIEF"]);
}

/// #5969 L7-A `VICTORY_METAL_TBDR_TRIM_COLOR` draws with trimmed pipeline twins: a
/// pipeline variant of the bound formats like any other, never a DXIL or MSL key. The
/// launcher passes it and keeps it in the warm stamp (CALLER_LEVERS, not
/// RUNTIME_ONLY_LEVERS), so the warm run builds the twins.
#[test]
fn tbdr_trim_color_keys_pipelines_not_shaders() {
    const KEY: &str = "VICTORY_METAL_TBDR_TRIM_COLOR";
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut translator = BTreeMap::new();
    shader_env_reads(&root.join("../victory-shader/src"), &mut translator);
    let mut backend = BTreeMap::new();
    shader_env_reads(&root.join("src/backend"), &mut backend);
    assert!(!translator.contains_key(KEY), "{KEY} must not be read by victory-shader");
    assert!(!TRANSLATION_SWITCHES.contains(&KEY) && !PER_CONTAINER_SWITCHES.contains(&KEY), "{KEY} must not re-key shader caches");
    assert!(backend.contains_key(KEY), "{KEY} should be read in victory-gpu/src/backend");
    let launcher = std::fs::read_to_string(root.join("../../launcher/macos/src/runtime.rs")).expect("launcher/macos/src/runtime.rs");
    let block = |name: &str| {
        let start = launcher.find(name).unwrap_or_else(|| panic!("{name}"));
        &launcher[start..start + launcher[start..].find("];").expect("end of the list")]
    };
    let quoted = format!("\"{KEY}\"");
    assert!(block("const CALLER_LEVERS:").contains(&quoted), "{KEY} missing from CALLER_LEVERS");
    assert!(!block("const RUNTIME_ONLY_LEVERS:").contains(&quoted), "{KEY} must stay out of RUNTIME_ONLY_LEVERS");
}

/// R1 `VICTORY_METAL_RT_RESOLVE_SCOPE` picks which compute encoders the
/// RT-resolve hazard planner orders, never a shader, pipeline or cache key.
#[test]
fn rt_resolve_scope_is_a_runtime_only_lever() {
    assert_runtime_only_levers(&["VICTORY_METAL_RT_RESOLVE_SCOPE"]);
}

fn assert_runtime_only_levers(switches: &[&str]) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut translator = BTreeMap::new();
    shader_env_reads(&root.join("../victory-shader/src"), &mut translator);
    let mut backend = BTreeMap::new();
    shader_env_reads(&root.join("src/backend"), &mut backend);

    let launcher_runtime =
        std::fs::read_to_string(root.join("../../launcher/macos/src/runtime.rs"))
            .expect("launcher/macos/src/runtime.rs");
    let runtime_only_start = launcher_runtime
        .find("const RUNTIME_ONLY_LEVERS:")
        .expect("RUNTIME_ONLY_LEVERS");
    let runtime_only_end = runtime_only_start
        + launcher_runtime[runtime_only_start..]
            .find("];")
            .expect("RUNTIME_ONLY_LEVERS end");
    let runtime_only_block = &launcher_runtime[runtime_only_start..runtime_only_end];

    let caller_start = launcher_runtime
        .find("const CALLER_LEVERS:")
        .expect("CALLER_LEVERS");
    let caller_end = caller_start
        + launcher_runtime[caller_start..]
            .find("];")
            .expect("CALLER_LEVERS end");
    let caller_block = &launcher_runtime[caller_start..caller_end];

    for &key in switches {
        assert!(!translator.contains_key(key), "{key} must not be read by victory-shader");
        assert!(
            !TRANSLATION_SWITCHES.contains(&key) && !PER_CONTAINER_SWITCHES.contains(&key),
            "{key} must not re-key DXIL shader caches"
        );
        assert!(
            backend.contains_key(key),
            "{key} should be read in victory-gpu/src/backend"
        );
        let quoted = format!("\"{key}\"");
        assert!(
            caller_block.contains(&quoted),
            "{key} missing from launcher CALLER_LEVERS"
        );
        assert!(
            runtime_only_block.contains(&quoted),
            "{key} missing from launcher RUNTIME_ONLY_LEVERS"
        );
    }
}

/// The three places that know whether an on-by-default lever's off branch
/// is selected agree: the registry's census (`victory_flags::OffBranch`), the
/// launcher's `CALLER_LEVERS` (a lever it passes through is set by runs) and
/// the shader cache's hashed lists (deleting a hashed name re-keys caches).
#[test]
fn flag_census_matches_launcher_and_shader_cache() {
    use victory_flags::OffBranch;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let runtime = std::fs::read_to_string(root.join("../../launcher/macos/src/runtime.rs"))
        .expect("launcher/macos/src/runtime.rs");
    let start = runtime.find("const CALLER_LEVERS:").expect("CALLER_LEVERS");
    let caller = &runtime[start..start + runtime[start..].find("];").expect("end of CALLER_LEVERS")];
    let hashed = |name: &str| {
        TRANSLATION_SWITCHES.contains(&name)
            || PER_CONTAINER_SWITCHES.contains(&name)
            || crate::paired_shader_cache::PRESENCE_SWITCHES.contains(&name)
    };
    let wrong: Vec<_> = victory_flags::FLAGS
        .iter()
        .filter(|flag| flag.off_branch != OffBranch::Unknown)
        .filter_map(|flag| {
            let expected = if caller.contains(&format!("\"{}\"", flag.name)) {
                OffBranch::Live
            } else if hashed(flag.name) {
                OffBranch::DeadHashed
            } else {
                OffBranch::Dead
            };
            (flag.off_branch != expected).then(|| (flag.name, flag.off_branch, expected))
        })
        .collect();
    assert!(wrong.is_empty(), "census (name, registry, expected): {wrong:#?}");
}

