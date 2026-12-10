//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod agx_exchange_slim;
pub mod budget;
pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod fxhash;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod msl;
pub mod native;
pub mod phases;
pub mod rays;
pub mod resource;
pub mod spill;
pub mod structure;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
    pieces,
};

/// Fingerprint of the translator manifest and its direct and transitive locked dependencies.
pub const DEPENDENCY_HASH: &str = env!("VICTORY_SHADER_DEPENDENCY_HASH");

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod lock_tests;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("shader translator panicked: {0}")]
    TranslationPanic(String),
    /// Past the host's translation budget, also with the optional passes off
    /// ([`budget`]), or stopped by [`budget::cancel_translations`].
    #[error("shader translation ran past its budget")]
    Budget,
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

/// A translator source file: its path under `src/` and its text.
pub type Source = (&'static str, &'static str);

macro_rules! sources {
    ($($path:literal,)*) => { &[$(($path, include_str!($path))),*] };
}

/// The sources of the DXIL translation: every non-test file outside `msl/`. The DXIL cache
/// key hashes these only, so an edit of the direct MSL printer keeps every DXIL entry
/// (W12-196). Nothing here reaches `msl/`: the printer runs only when it installs itself
/// ([`emit::printer_hook`]), inside reprints whose DXIL no cache keeps.
/// `scripts/formal/dxil_msl_hash_split/check.py` proves these lists from the module tree.
pub const DXIL_SOURCES: &[Source] = sources![
    "agx_exchange_slim.rs",
    "budget.rs",
    "bvh.rs",
    "dxbc.rs",
    "dxil.rs",
    "emit/agx_fp16_sat.rs",
    "emit/bitcode.rs",
    "emit/bitcode/census.rs",
    "emit/bitcode/opt.rs",
    "emit/bitcode/opt/int_opt.rs",
    "emit/bitcode/opt/local_remat.rs",
    "emit/bitcode/opt/poison_exact.rs",
    "emit/bitcode/opt/remat.rs",
    "emit/bitcode/opt/rt_diet.rs",
    "emit/bitcode/opt/poison_bounds.rs",
    "emit/bitcode/opt/sink.rs",
    "emit/bitcode/opt/spill_shrink.rs",
    "emit/bitcode/opt/typed_buf_cse.rs",
    "emit/bitcode/opt/zero_sign.rs",
    "emit/bitcode/paired.rs",
    "emit/bitcode/region_sync.rs",
    "emit/bitcode/view.rs",
    "emit/bitcode/wave_schedule.rs",
    "emit/bitcode/wave_spills.rs",
    "emit/bitcode/wave_xcl.rs",
    "emit/bitcode/xcl_banks.rs",
    "emit/bitcode/xcl_banks/compact.rs",
    "emit/const_window.rs",
    "emit/container.rs",
    "emit/exact_loop.rs",
    "emit/exact_loop_v3.rs",
    "emit/first_lane.rs",
    "emit/halves.rs",
    "emit/host.rs",
    "emit/intersect.rs",
    "emit/lds.rs",
    "emit/lower.rs",
    "emit/lower/alu.rs",
    "emit/lower/control.rs",
    "emit/lower/cross_lane.rs",
    "emit/lower/descriptors.rs",
    "emit/lower/interp_sample.rs",
    "emit/lower/memory.rs",
    "emit/lower/program.rs",
    "emit/lower/alike.rs",
    "emit/lower/class_mask.rs",
    "emit/lower/compare.rs",
    "emit/lower/cvt_lean.rs",
    "emit/lower/barrier_diet.rs",
    "emit/lower/done_exports.rs",
    "emit/lower/exchange.rs",
    "emit/lower/f16_packed.rs",
    "emit/lower/float_lean.rs",
    "emit/lower/float_range.rs",
    "emit/lower/image.rs",
    "emit/lower/lane_facts.rs",
    "emit/lower/lds_past.rs",
    "emit/lower/loop_bound.rs",
    "emit/lower/mesh.rs",
    "emit/lower/mesh_alike.rs",
    "emit/lower/phi.rs",
    "emit/lower/pixel_mask.rs",
    "emit/lower/round16.rs",
    "emit/lower/sample.rs",
    "emit/lower/scalar_buffer.rs",
    "emit/lower/sched_lean.rs",
    "emit/lower/typed_buffer.rs",
    "emit/lower/vec_raw_load.rs",
    "emit/mesh_size.rs",
    "emit/mod.rs",
    "emit/multi_wave.rs",
    "emit/overrides.rs",
    "emit/own_bits.rs",
    "emit/own_index_waterfall.rs",
    "emit/packed.rs",
    "emit/packed_mask.rs",
    "emit/paired_vgprs.rs",
    "emit/printer_hook.rs",
    "emit/rayquery.rs",
    "emit/rect.rs",
    "emit/sampler.rs",
    "emit/shader.rs",
    "emit/threading.rs",
    "emit/triangle_attributes.rs",
    "emit/validator.rs",
    "emit/water_tile_slots.rs",
    "emit/wave.rs",
    "emit/wave32_lds_v2.rs",
    "emit/wave64_barrier_diet.rs",
    "fxhash.rs",
    "gfx10/fields.rs",
    "gfx10/mod.rs",
    "gfx10/opcodes.rs",
    "gfx10/sp3.rs",
    "io.rs",
    "ir.rs",
    "lib.rs",
    "native.rs",
    "native/pieces.rs",
    "phases.rs",
    "rays/abi.rs",
    "rays/census.rs",
    "rays/flags.rs",
    "rays/flags/first_hit.rs",
    "rays/flags/prove_v2.rs",
    "rays/mod.rs",
    "rays/taint.rs",
    "resource.rs",
    "spill.rs",
    "structure.rs",
];

/// The direct MSL printer's own sources (non-test files under `msl/`).
pub const MSL_SOURCES: &[Source] = sources![
    "msl/abi.rs",
    "msl/agx_uniform.rs",
    "msl/agx_vec_ballot.rs",
    "msl/bool_fold.rs",
    "msl/bounds_v2.rs",
    "msl/bounds_v3.rs",
    "msl/cfg.rs",
    "msl/fast_bounds.rs",
    "msl/fragment.rs",
    "msl/lean.rs",
    "msl/mod.rs",
    "msl/narrow.rs",
    "msl/ops.rs",
    "msl/rays.rs",
    "msl/tex_read.rs",
];

/// The files compiled only under `cfg(test)`: in no key, as no build that translates has them.
pub const TEST_SOURCES: &[&str] = &[
    "emit/agx_exchange_slim_tests.rs",
    "emit/agx_fp16_sat_tests.rs",
    "emit/bitcode/const_eval_tests.rs",
    "emit/bitcode/opt/rt_diet_tests.rs",
    "emit/bitcode/thread_ticket_tests.rs",
    "emit/cube_lod_tests.rs",
    "emit/diff_tests.rs",
    "emit/exact_loop_tests.rs",
    "emit/halves_tests.rs",
    "emit/intersect_tests.rs",
    "emit/lower/float_lean_tests.rs",
    "emit/lower/lane_memo_tests.rs",
    "emit/lower/vec_raw_load_tests.rs",
    "emit/lower_tests.rs",
    "emit/paired_tests.rs",
    "emit/paired_vgprs_tests.rs",
    "emit/quad_edge_tests.rs",
    "emit/rayquery_tests.rs",
    "emit/shader_gaps_tests.rs",
    "emit/valu_tests.rs",
    "emit/waterfall_tests.rs",
    "emit/wave32_lds_v2_tests.rs",
    "emit/wave64_barrier_diet_tests.rs",
    "emit/own_index_waterfall_tests.rs",
    "emit/wave32_v2_tests.rs",
    "emit/wave64_tests.rs",
    "emit/wave_schedule_tests.rs",
    "emit/wave_xcl_tests.rs",
    "emit/xcl_banks_tests.rs",
    "golden_tests.rs",
    "ir_random_tests.rs",
    "lock_tests.rs",
    "msl/fragment_tests.rs",
    "msl/golden_tests.rs",
    "msl/lean_tests.rs",
    "msl/rdna_tests.rs",
    "msl/tests.rs",
    "rays/flags/first_hit_tests.rs",
    "rays/flags/prove_v2_tests.rs",
    "rays/rays_tests.rs",
    "structure_cache_tests.rs",
];

/// The DXIL translator's sources ([`DXIL_SOURCES`]), by which DXIL translations kept on disk
/// tell whether this translator made them.
pub fn dxil_sources() -> impl Iterator<Item = &'static str> + Clone {
    DXIL_SOURCES.iter().map(|&(_, text)| text)
}

/// The direct MSL printer's 64-bit narrowing (`msl/narrow.rs`, [`msl::Options::narrow64`],
/// its text [`msl::NARROW64_SOURCE`]). Listed in [`MSL_SOURCES`] but left out of [`sources`]:
/// the printer reaches it only with `narrow64` on, so only that form's keys hash it
/// (`victory-gpu`'s `metal_direct_msl::narrow_apart`), and an edit of it keeps every DXIL,
/// `.vmsl` and pipeline key of a run with the switch off (W12-201b).
pub const NARROW64_PATH: &str = "msl/narrow.rs";

/// The direct MSL printer's lean form (`msl/lean.rs`, [`msl::Options::lean`], its text
/// [`msl::LEAN_SOURCE`]). Like [`NARROW64_PATH`], listed in [`MSL_SOURCES`] but left out of
/// [`sources`]: only a source printed lean reads it, so only the lean form's keys hash it
/// (`victory-gpu`'s `metal_direct_msl_lean`), and an edit of it keeps every key of a run with
/// `VICTORY_SHADER_DIRECT_MSL_LEAN` off (W12-227).
pub const LEAN_PATH: &str = "msl/lean.rs";

/// The direct MSL printer's fast-bounds rows (`msl/fast_bounds.rs`, [`msl::Options::fast_bounds`],
/// its text [`msl::FAST_BOUNDS_SOURCE`]). Like [`LEAN_PATH`], listed in [`MSL_SOURCES`] but left
/// out of [`sources`]: only the fast-bounds form's keys hash it (`victory-gpu`'s
/// `metal_direct_msl_fast_bounds`), so an edit of it keeps every key of a run with
/// `VICTORY_SHADER_DMSL_FAST_BOUNDS` off (W12-242).
pub const FAST_BOUNDS_PATH: &str = "msl/fast_bounds.rs";

/// The direct MSL printer's bounds-v2 pass (`msl/bounds_v2.rs`, [`msl::Options::bounds_v2`],
/// its text [`msl::BOUNDS_V2_SOURCE`]). Listed in [`MSL_SOURCES`] but left out of [`sources`]:
/// only the bounds-v2 form's keys hash it (`victory-gpu`'s `metal_direct_msl_bounds_v2`), so an
/// edit of it keeps every key of a run with `VICTORY_SHADER_DMSL_BOUNDS_V2` off (W12-250).
pub const BOUNDS_V2_PATH: &str = "msl/bounds_v2.rs";

/// The direct MSL printer's bounds-v3 pass (`msl/bounds_v3.rs`, [`msl::Options::bounds_v3`],
/// its text [`msl::BOUNDS_V3_SOURCE`]). Listed in [`MSL_SOURCES`] but left out of [`sources`]:
/// only the bounds-v3 form's keys hash it (`victory-gpu`'s `metal_direct_msl_bounds_v3`), so an
/// edit of it keeps every key of a run with `VICTORY_SHADER_DMSL_BOUNDS_V3` off (W12-316).
pub const BOUNDS_V3_PATH: &str = "msl/bounds_v3.rs";

/// The direct MSL printer's SRV `texture.read` optimization (`msl/tex_read.rs`,
/// [`msl::Options::tex_read`], its text [`msl::TEX_READ_SOURCE`]). Listed in [`MSL_SOURCES`]
/// but left out of [`sources`]: only runs with `VICTORY_SHADER_DMSL_TEX_READ_OPT` enabled
/// hash it (`victory-gpu`'s `metal_direct_msl_tex_read`), so an edit of it keeps every key
/// of a run with the lever off (W12-255).
pub const TEX_READ_PATH: &str = "msl/tex_read.rs";

/// The direct MSL printer's dead-bool / copy folding (`msl/bool_fold.rs`,
/// [`msl::Options::bool_fold`], its text [`msl::BOOL_FOLD_SOURCE`]). Like [`FAST_BOUNDS_PATH`],
/// listed in [`MSL_SOURCES`] but left out of [`sources`]: only the `bool_fold` form's keys hash
/// it (`victory-gpu`'s `metal_direct_msl_remat_v3`), so an edit of it keeps every key of a run
/// with `VICTORY_SHADER_REMAT_V3` off (W12-265).
pub const BOOL_FOLD_PATH: &str = "msl/bool_fold.rs";

/// The direct MSL printer's AGX uniform-base helpers (`msl/agx_uniform.rs`,
/// [`msl::Options::agx_uniform`], its text [`msl::AGX_UNIFORM_SOURCE`]). Listed in
/// [`MSL_SOURCES`] but left out of [`sources`]: only the `agx_uniform` form's keys hash it,
/// so an edit of it keeps every key of a run with `VICTORY_SHADER_AGX_SPILL_UNIFORM` off
/// (W12-284).
pub const AGX_UNIFORM_PATH: &str = "msl/agx_uniform.rs";

/// The direct MSL printer's AGX vector/ballot/atomic optimizations (`msl/agx_vec_ballot.rs`,
/// [`msl::Options::agx_vec_ballot`], its text [`msl::AGX_VEC_BALLOT_SOURCE`]). Listed in
/// [`MSL_SOURCES`] but left out of [`sources`]: only sources printed with
/// `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` on hash it (W12-294).
pub const AGX_VEC_BALLOT_PATH: &str = "msl/agx_vec_ballot.rs";

/// Every non-test source but [`NARROW64_PATH`], [`LEAN_PATH`], [`FAST_BOUNDS_PATH`],
/// [`BOUNDS_V2_PATH`], [`TEX_READ_PATH`], [`BOOL_FOLD_PATH`], [`AGX_UNIFORM_PATH`] and
/// [`AGX_VEC_BALLOT_PATH`]: the DXIL translator's and the direct MSL printer's, by which printed
/// MSL kept on disk tells whether this printer made it.
pub fn sources() -> impl Iterator<Item = &'static str> + Clone {
    DXIL_SOURCES
        .iter()
        .chain(MSL_SOURCES)
        .filter(|s| {
            s.0 != NARROW64_PATH
                && s.0 != LEAN_PATH
                && s.0 != FAST_BOUNDS_PATH
                && s.0 != BOUNDS_V2_PATH
                && s.0 != BOUNDS_V3_PATH
                && s.0 != TEX_READ_PATH
                && s.0 != BOOL_FOLD_PATH
                && s.0 != AGX_UNIFORM_PATH
                && s.0 != AGX_VEC_BALLOT_PATH
        })
        .map(|&(_, text)| text)
}

#[cfg(test)]
mod source_tests {
    use super::{DXIL_SOURCES, MSL_SOURCES, TEST_SOURCES};

    /// Every source file is in exactly one list, and the printer's are those under `msl/`.
    #[test]
    fn every_source_is_listed_once() {
        fn walk(dir: &std::path::Path, root: &std::path::Path, out: &mut Vec<String>) {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    walk(&p, root, out);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    out.push(p.strip_prefix(root).unwrap().to_str().unwrap().replace('\\', "/"));
                }
            }
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut on_disk = Vec::new();
        walk(&dir, &dir, &mut on_disk);
        on_disk.sort();
        let mut listed: Vec<String> = DXIL_SOURCES.iter().chain(MSL_SOURCES).map(|s| s.0)
            .chain(TEST_SOURCES.iter().copied()).map(str::to_owned).collect();
        listed.sort();
        assert_eq!(listed, on_disk);
        assert!(MSL_SOURCES.iter().all(|s| s.0.starts_with("msl/")));
        assert!(DXIL_SOURCES.iter().all(|s| !s.0.starts_with("msl/")));
        assert!(TEST_SOURCES.iter().all(|s| s.ends_with("tests.rs")), "a test file is named so");
        // `msl/narrow.rs` is the printer's, keyed apart (W12-201b).
        let narrow = MSL_SOURCES.iter().find(|s| s.0 == super::NARROW64_PATH).expect("listed").1;
        assert!(!super::sources().any(|s| s == narrow));
        // `msl/lean.rs` too (W12-227).
        let lean = MSL_SOURCES.iter().find(|s| s.0 == super::LEAN_PATH).expect("listed").1;
        assert!(!super::sources().any(|s| s == lean));
        // `msl/fast_bounds.rs` too (W12-242).
        let rows = MSL_SOURCES.iter().find(|s| s.0 == super::FAST_BOUNDS_PATH).expect("listed").1;
        assert!(!super::sources().any(|s| s == rows));
        // `msl/bounds_v2.rs` too (W12-250).
        let bv2 = MSL_SOURCES.iter().find(|s| s.0 == super::BOUNDS_V2_PATH).expect("listed").1;
        assert!(!super::sources().any(|s| s == bv2));
        // `msl/bounds_v3.rs` too (W12-316).
        let bv3 = MSL_SOURCES.iter().find(|s| s.0 == super::BOUNDS_V3_PATH).expect("listed").1;
        assert!(!super::sources().any(|s| s == bv3));
        // `msl/tex_read.rs` too (W12-255).
        let tex_read = MSL_SOURCES.iter().find(|s| s.0 == super::TEX_READ_PATH).expect("listed").1;
        assert!(!super::sources().any(|s| s == tex_read));
        // `msl/bool_fold.rs` too (W12-265).
        let bfold = MSL_SOURCES.iter().find(|s| s.0 == super::BOOL_FOLD_PATH).expect("listed").1;
        assert!(!super::sources().any(|s| s == bfold));
        // `msl/agx_uniform.rs` too (W12-284).
        let agx_uniform = MSL_SOURCES.iter().find(|s| s.0 == super::AGX_UNIFORM_PATH).expect("listed").1;
        assert!(!super::sources().any(|s| s == agx_uniform));
        // `msl/agx_vec_ballot.rs` too (W12-294).
        let agxvb = MSL_SOURCES.iter().find(|s| s.0 == super::AGX_VEC_BALLOT_PATH).expect("listed").1;
        assert!(!super::sources().any(|s| s == agxvb));
        assert_eq!(super::sources().count() + 9, DXIL_SOURCES.len() + MSL_SOURCES.len());
    }

    /// The listed text is the file's.
    #[test]
    fn listed_text_is_the_files() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for &(path, text) in DXIL_SOURCES.iter().chain(MSL_SOURCES) {
            assert_eq!(std::fs::read_to_string(dir.join(path)).unwrap(), text, "{path}");
        }
    }
}
