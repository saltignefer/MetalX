//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the VIctory build
//! that translated it (the BLAKE3 of the DXIL translator's sources and dependency fingerprint, not
//! the direct MSL printer's), so a changed
//! translator never serves an old translation and one that did not change
//! keeps its own through a rebuild. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_pipeline::{Cache, CacheKey, Converter};
use victory_shader::emit::{ConstantWindow, HostShader, StaticSampler, UserData, WindowTerm};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// [`HITS`] made on this thread.
    static THREAD_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Shaders this thread has found in the cache: a translation that moved it
/// was read, not made.
#[cfg(windows)]
pub(crate) fn thread_hits() -> u64 {
    THREAD_HITS.get()
}

/// A translation on this thread was read from a disk cache (this one or the
/// rectangle pixel variant's), for [`thread_hits`].
pub(crate) fn count_thread_hit() {
    THREAD_HITS.set(THREAD_HITS.get() + 1);
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
#[cfg(windows)]
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// The switches that pick the form of a translated program. Every
/// fingerprint of translated code hashes them ([`hash_switches`]): without
/// them a run with `VICTORY_WAVE_WIDE=0` was served the translations an
/// earlier run had cached with the switch unset.
pub(crate) const TRANSLATION_SWITCHES: &[&str] = &[
    "VICTORY_WAVE_WIDE",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_SKIP_LOOPS",
    "VICTORY_WAVE_LOOP_SKIPS",
    "VICTORY_LDS_START",
    "VICTORY_MEMORY_NEAR",
    "VICTORY_WAVE_PACKED",
    "VICTORY_WAVE_PACKED_MAX_BYTES",
    "VICTORY_LOOPS_WAVE",
    "VICTORY_LDS_FIRST_INIT",
    "VICTORY_LDS_LOOP_ATOMICS",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_F16_NEAREST",
    "VICTORY_SHADER_NATIVE_F16",
    "VICTORY_FIRST_HALF",
    "VICTORY_STRICT_JOINS",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_THREAD_TICKET",
    "VICTORY_BUILT_BOUNDS",
    "VICTORY_WAVE64_PAIRED",
    "VICTORY_PAIRED_EXCLUDE",
    // Parts of the leaner scheduled wave64 form.
    "VICTORY_WAVE64_SCHEDULED_LEAN",
    "VICTORY_SHADER_XCL_WAVE_OPT",
    "VICTORY_WATER_TILE_SLOTS",
    // NaN and infinity guards on colour exports and typed stores; the HDR clamp on colours.
    "VICTORY_NAN_GUARD",
    "VICTORY_NAN_GUARD_INF",
    "VICTORY_HDR_CLAMP",
    // A null texture view's descriptor size fields read as one texel and one level.
    "VICTORY_NULL_VIEW_SIZE",
    // Opt-in Wave32 LDS hazard analysis and its write-only shortcut.
    "VICTORY_LDS_ANALYZE",
    "VICTORY_LDS_WRITE_ONLY_OK",
    // Heap-indexed views as a root parameter, which also decides which
    // pieces containers translate at all.
    "VICTORY_HEAP_VIEW",
    "VICTORY_DEBUG_PS",
    // Per-lane ray traversals lifted to a DXIL ray query (Native Metal RT, M0 contract C6).
    "VICTORY_RT_LIFT",
    // UAV fences around the console structure builder's buffer atomics.
    "VICTORY_BVH_FENCES",
    // Computed view heap indices clamped to the host's clamp slot.
    "VICTORY_METAL_HEAP_INDEX_CLAMP",
    // Title-memory fault stores only for missing pages.
    "VICTORY_SHADER_FAULT_STORE_MISS",
    // Programs whose first-lane reads take three more shapes as alike (each host half alone).
    "VICTORY_SHADER_LIGHTATLAS_W32",
    // Float min/max zero fixups and legacy multiply zero tests left out (emit/lower/float_lean.rs).
    "VICTORY_FLOAT_LEAN",
    // Wave64 loop exits proven exact per host wave of 32 (direct wave32 before paired forms);
    // the value (`1`, `sky`, a hash list) is hashed, so the modes never share entries.
    "VICTORY_SHADER_WAVE32_EXACT_LOOP",
    // Split-wave exchanges in two alternating scratch banks, completions a later publication
    // covers left out (emit/bitcode/xcl_banks.rs).
    "VICTORY_SHADER_EXCHANGE_BANKS",
    // The scheduled wave64 dispatcher's slot diet (DESIGN-M1C S1; emit/bitcode/wave_schedule.rs),
    // hashed as its parts (`effective_value`).
    "VICTORY_WAVE64_SLOT_DIET",
    // Hoisted values made again near their readers (bitcode/opt/remat.rs); also in shader_opt().
    "VICTORY_SHADER_REMAT",
    // Lane reads moved down to their readers under high pressure (bitcode/opt/sink.rs, W7-3);
    // also in shader_opt().
    "VICTORY_SHADER_SINK_D_LOADS",
    // Split wave64 forms by DESIGN-M1C §S2's cost rule (emit::paired_cost).
    "VICTORY_WAVE64_PAIRED_COST",
    // Keep scheduled V3 forms when a loop would spill paired registers (off by default).
    "VICTORY_WAVE64_PAIRED_NO_LOOP_SPILL",
    // Wave 7 W7-FP: zero-or-subnormal tests as ordered float compares (emit/lower/float_lean.rs).
    "VICTORY_SHADER_FP_ZERO_TEST",
    // Wave 7 W7-REMAT: REMAT's copy budget per program (bitcode/opt/remat.rs; default 256),
    // hashed as the budget (`effective_value`).
    "VICTORY_SHADER_REMAT_CAP",
    // Wave 7 W7-EXEC: EXEC-SSA with shift and division readers refused per operand
    // (bitcode/opt.rs); also in shader_opt(), hashed by name too so the Metal PSO identity has it.
    "VICTORY_SHADER_EXEC_SSA_V2",
    // Constant buffer loads through root CBVs the host fills from heap slots
    // (emit/const_window.rs; `1` and `shadow` translate differently).
    "VICTORY_SHADER_CONST_WINDOW",
    // Constant windows of table CBVs without the heap fallback, bounded by the
    // host's rows word (emit/const_window.rs; only with the windows `1`);
    // hashed as its effective value ([`CONST_WINDOW_BOUNDED`]).
    "VICTORY_SHADER_CONST_WINDOW_BOUNDED",
    // Scalar raw reads, four dwords a load inside the view (emit/lower/vec_raw_load.rs).
    "VICTORY_SHADER_VEC_RAW_LOAD",
    // Paired wave64 preferences under a host register cap from the live VGPRs
    // (emit/paired_vgprs.rs; unset or `0`: the rules as before).
    "VICTORY_WAVE64_PAIRED_VGPR_CAP",
    // Wave 9-5: pure operations moved down to their readers under high pressure
    // (bitcode/opt/spill_shrink.rs; `1` only, off by default); also in shader_opt(), hashed
    // as its effective value (`effective_value`), so unset, empty and `0` share entries.
    "VICTORY_SHADER_SPILL_SHRINK",
    // Wave 9-6: NaN tests of float sources proven never NaN left out, and integer known-bits
    // and shift-pair folds (emit/lower/float_lean.rs, bitcode/opt/int_opt.rs); also in
    // shader_opt().
    "VICTORY_SHADER_INT_OPT",
    // Wave 10 W10-B1: view-word reads of SLOT_STRIDES one value across stores and, at low
    // pressure, blocks (bitcode/opt.rs PURE_SLOT_STRIDES; `1` only, off by default); also in
    // shader_opt(), hashed as its effective value (`effective_value`), so unset, empty and `0`
    // share entries.
    "VICTORY_SHADER_PURE_SLOT_STRIDES",
    // Split long live ranges between readers in hot basic blocks (default off).
    "VICTORY_SHADER_LOCAL_REMAT",
    // Wave 11 W11-7: frequency-ordered i1 AND chains (also in shader_opt()).
    "VICTORY_SHADER_CHAINS_FREQ",
    // Wave 12 W12-17: EXEC-SSA reads overwritten guarded writes through on a select's false
    // arm and ignores dead readers (bitcode/opt.rs EXEC_SSA_V3; `1` only, off by default);
    // also in shader_opt(), hashed as its effective value (`effective_value`), so unset, empty
    // and `0` share entries, and by name here so the Metal PSO identity has it.
    "VICTORY_SHADER_EXEC_SSA_V3",
    // Wave 9 Veha 3: the console's f16 and packed f16 arithmetic on DXIL `half`
    // (emit/lower/f16_packed.rs; only with native 16-bit operations on and 16-bit
    // rounding known to be to nearest; v_pk_fma_f16 under VICTORY_FLOAT_LEAN=all only).
    // On, a container made from pieces also records its PGM_RSRC1 FLOAT_MODE (as under
    // VICTORY_SHADER_F16_NEAREST_NATIVE; pipeline/pieces.rs `records_entry_mode`), so its key
    // holds the mode; both off, no container changes.
    "VICTORY_SHADER_F16_PACKED",
    // Wave 11 W11-10: a legacy multiply's two zero tests as one compare of the least magnitude
    // (emit/lower/float_lean.rs `min_zero_test`; `1` only, off by default), hashed as its
    // effective value (`effective_value`), so unset, empty and `0` share entries.
    "VICTORY_SHADER_LEGACY_MUL_OPT",
    // Wave 12 W12-16: IEEE float compares with NaN-preserving host math (`1` only, and only
    // with `0x200` in `VICTORY_MSC_COMPAT_FLAGS`), hashed as its effective value (`effective_value`).
    "VICTORY_SHADER_NATIVE_FCMP",
    // Wave 12 W12-18: the never-NaN lattice (emit/lower/float_lean.rs `nan_lattice`; `1` only,
    // off by default): NaN tests of values proven never NaN left out, the HDR clamp's too, and
    // a float compare of a value with itself told by one NaN test. Hashed as its effective
    // value (`effective_value`), so unset, empty and `0` share entries.
    "VICTORY_SHADER_NAN_LATTICE",
    // Wave 12 W12-40: the round-to-nearest f32 to f16 conversion as one `fptrunc float to half`
    // where native 16-bit operations are on and 16-bit rounding is provably to nearest even
    // (emit/lower/round16.rs `f16_nearest_native`; `1` only, off by default), hashed as its
    // effective value (`effective_value`), so unset, empty and `0` share entries.
    "VICTORY_SHADER_F16_NEAREST_NATIVE",
    // Wave 12 W12-47: lifted ray traversals trace with the ray's run-time flags where the
    // title keeps them in a register, and cache image stubs and instance flags in the query's
    // state (emit/rayquery.rs, rays/flags.rs; `1` only, off by default), hashed as its
    // effective value (`effective_value`), so unset, empty and `0` share entries.
    "VICTORY_SHADER_RT_DYNAMIC_FLAGS",
    // d3e5 cluster: `v_cvt_u32_f32` in six instructions (emit/lower/cvt_lean.rs; `1`/`on`, off by
    // default; read by `dxil_warm::set_metal_shader_target`, which hands it to the translator),
    // hashed as its effective value (`effective_value`), so unset, empty and `0` share entries.
    "VICTORY_SHADER_CVT_LEAN",
    // 0a5ecfee: lane bounds for EXEC-SSA's poison analysis (bitcode/opt/poison_bounds.rs; `1`
    // only, off by default; read by `dxil_warm::set_metal_shader_target`, which hands it to the
    // translator), hashed as its effective value (`effective_value`), so unset, empty and `0`
    // share entries. `shader_opt()` carries its pass bit too.
    "VICTORY_SHADER_POISON_BOUNDS",
    // 0a4e-9523: proven float minimum and maximum zero fixups left out
    // (bitcode/opt/zero_sign.rs; `1`/`on`, off by default; read by
    // `dxil_warm::set_metal_shader_target`, which hands it to the translator), hashed as its
    // effective value (`effective_value`), so unset, empty and `0` share entries.
    // `shader_opt()` carries its pass bit too.
    "VICTORY_SHADER_ZERO_SIGN",
    // 11eeb27c: a register-index waterfall runs once, each lane with its own index
    // (emit/own_index_waterfall.rs; `1`/`on`, off by default; read by
    // `dxil_warm::set_metal_shader_target`, which hands it to the translator), hashed as its
    // effective value (`effective_value`), so unset, empty and `0` share entries. `build`
    // hashes `own_index_waterfall::key()` too.
    "VICTORY_SHADER_OWN_INDEX_WATERFALL",
    // RT M2 (t3/rt-flags-m2): the ray flag analysis proves the instance's flags dword by the
    // title's node kind test, follows the 32-bit traversal's scalar loads and takes run-time or
    // compared instance masks (rays/flags/prove_v2.rs; `1` only, off by default), hashed as its
    // effective value (`effective_value`), so unset, empty and `0` share entries.
    "VICTORY_SHADER_RT_M2_PROVE_V2",
    // RT M2 ceiling diagnostic: lifted traces whose flags are not proven take the opaque path
    // anyway (rays/flags.rs `forced`; `opaque` only, off by default; not a correct
    // translation), hashed as its effective value (`effective_value`).
    "VICTORY_SHADER_RT_M2_FORCE",
    // RT first hit: a lifted trace whose title has no end state test ends its search at the
    // first accepted hit where the lane walk proves it (rays/flags/first_hit.rs; `1` only, off
    // by default), hashed as its effective value (`effective_value`).
    "VICTORY_SHADER_RT_FIRST_HIT",
    // Wave 12 W12-35: a screen-texel 64-bit max that returns nothing as the host's native texture
    // atomic, not raster-ordered (emit/lower/image.rs `native_umax64`; `1` only, off by
    // default, and only with `VICTORY_MSC_GPU_FAMILY` apple9/apple10 and
    // `VICTORY_MSC_DEPLOY_TARGET` 15 or later), hashed as its effective value
    // ([`APPLE9_ATOMIC64_NO_ROV`]).
    "VICTORY_SHADER_APPLE9_ATOMIC64_NO_ROV",
    // Wave 12 W12-160b: implicit and gradient samples take the view's minimum LOD as their
    // clamp operand (emit/lower/sample.rs `view_clamp`; `1` only, off by default), hashed as
    // its effective value (`effective_value`), so unset, empty and `0` share entries.
    "VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD",
    // Wave 12 W12-315: Front 1 lossless Wave64 emulator optimizations (active-lane disjoint /
    // single-lane / commuting-atomic LDS proofs, widened own_bits & exact_loop_v3 whole-wave
    // proofs, private-alloca exchange batching, and up to 6 compact exchange banks with
    // DSATUR colouring; `1`/`on`, off by default), hashed as its effective value (`0`/`1`).
    "VICTORY_SHADER_WAVE64_OPT_V2",
];

/// Settings hashed per container by [`build_for`]. The Metal PSO failure cache has only
/// the original shader hash, so it hashes these settings as part of its global build identity.
pub(crate) const PER_CONTAINER_SWITCHES: &[&str] = &[
    "VICTORY_WAVE64_PAIRED_DIGESTS",
    "VICTORY_WAVE64_PAIRED_WIDE",
    "VICTORY_WAVE64_PAIRED_WIDE_DIGESTS",
];

/// Hashed switches that are on by default, with the value unset or empty means. They
/// hash as that value, so a run with the switch unset meets the entries of a run that
/// set it to its default spelling (and seeds made either way serve both).
pub(crate) const SWITCH_DEFAULTS: &[(&str, &str)] = &[
    ("VICTORY_FLOAT_LEAN", "3"),
    ("VICTORY_SHADER_WAVE32_EXACT_LOOP", victory_shader::emit::WAVE32_EXACT_LOOP_DEFAULT),
    ("VICTORY_MSC_ARCHIVE_FLAGS", "1"),
    // Wave 8: the ABBA-proven Wave 7 shader switches, on unless set otherwise (`0` turns
    // each off; `VICTORY_SHADER_EXEC_SSA` is hashed through `shader_opt()`).
    ("VICTORY_SHADER_EXEC_SSA_V2", "1"),
    ("VICTORY_SHADER_REMAT", "1"),
    // (its budget, which unset and empty mean; `64` is the one before Wave 8)
    ("VICTORY_SHADER_REMAT_CAP", "256"),
    ("VICTORY_SHADER_FP_ZERO_TEST", "1"),
    ("VICTORY_SHADER_CONST_WINDOW", "1"),
    ("VICTORY_SHADER_VEC_RAW_LOAD", "1"),
    ("VICTORY_SHADER_SINK_D_LOADS", "1"),
    ("VICTORY_WAVE64_SLOT_DIET", "all"),
    ("VICTORY_WAVE64_PAIRED_COST", "2"),
];

/// The switch whose unset value follows the host ([`victory_shader::emit::native_f16_for`]):
/// it hashes as the effective `1` or `0`.
const NATIVE_F16: &str = "VICTORY_SHADER_NATIVE_F16";

/// The switches hashed as what the translator makes of them, not as spelled: REMAT's copy
/// budget (`0`, `off` and `false` alike; unset, empty and `256` alike) and the slot diet's
/// parts (unset, empty, `1` and `all` alike; `load,exit` as `exit, load`).
const REMAT_CAP: &str = "VICTORY_SHADER_REMAT_CAP";
const REMAT_PASS: &str = "VICTORY_SHADER_REMAT";
const REMAT_V2: &str = "VICTORY_SHADER_REMAT_V2";
const REMAT_V3: &str = "VICTORY_SHADER_REMAT_V3";
const SLOT_DIET: &str = "VICTORY_WAVE64_SLOT_DIET";
/// Hashed as whether the pass runs ([`victory_shader::emit::spill_shrink_for`]).
const SPILL_SHRINK: &str = "VICTORY_SHADER_SPILL_SHRINK";
/// Hashed as whether the pass runs ([`victory_shader::emit::pure_slot_strides_for`]).
const PURE_SLOT_STRIDES: &str = "VICTORY_SHADER_PURE_SLOT_STRIDES";
const LOCAL_REMAT: &str = "VICTORY_SHADER_LOCAL_REMAT";
/// Hashed as whether frequency ordering is requested ([`victory_shader::emit::chains_freq_for`]).
const CHAINS_FREQ: &str = "VICTORY_SHADER_CHAINS_FREQ";
/// Hashed as whether the pass runs ([`victory_shader::emit::exec_ssa_v3_for`]).
const EXEC_SSA_V3: &str = "VICTORY_SHADER_EXEC_SSA_V3";
/// Hashed as whether the V3 loop spill guard runs ([`victory_shader::emit::paired_no_loop_spill_for`]).
const PAIRED_NO_LOOP_SPILL: &str = "VICTORY_WAVE64_PAIRED_NO_LOOP_SPILL";
/// Hashed as whether the one-compare test is on ([`victory_shader::emit::legacy_mul_opt_for`]).
const LEGACY_MUL_OPT: &str = "VICTORY_SHADER_LEGACY_MUL_OPT";
/// Hashed as whether the never-NaN lattice is on ([`victory_shader::emit::nan_lattice_for`]).
const NAN_LATTICE: &str = "VICTORY_SHADER_NAN_LATTICE";
/// Hashed as whether samples take the view's minimum LOD ([`victory_shader::emit::sample_view_min_lod_for`]).
const SAMPLE_VIEW_MIN_LOD: &str = "VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD";
/// Hashed as whether Front 1 Wave64 optimizations are on ([`victory_shader::emit::wave64_opt_v2_for`]).
const WAVE64_OPT_V2: &str = "VICTORY_SHADER_WAVE64_OPT_V2";

/// Hashed as whether IEEE float comparison is in effect
/// ([`victory_shader::emit::native_fcmp_effective`]): asked for and with [`MSC_COMPAT_FLAGS`]
/// keeping NaN comparisons (`0x200`).
const NATIVE_FCMP: &str = "VICTORY_SHADER_NATIVE_FCMP";
const MSC_COMPAT_FLAGS: &str = "VICTORY_MSC_COMPAT_FLAGS";
/// Hashed as whether the native conversion is on ([`victory_shader::emit::f16_nearest_native_for`]).
const F16_NEAREST_NATIVE: &str = "VICTORY_SHADER_F16_NEAREST_NATIVE";
/// Hashed as whether run-time ray flags are on ([`victory_shader::emit::rt_dynamic_flags_for`]).
const RT_DYNAMIC_FLAGS: &str = "VICTORY_SHADER_RT_DYNAMIC_FLAGS";
/// The lean conversion switch (a `victory_flags` lever the host hands to the translator).
const CVT_LEAN_SWITCH: [&str; 1] = ["VICTORY_SHADER_CVT_LEAN"];
/// Hashed as whether the lean conversion is on ([`victory_shader::emit::cvt_lean_for`]).
const CVT_LEAN: &str = CVT_LEAN_SWITCH[0];
/// The lane bounds switch (a `victory_flags` lever the host hands to the translator).
const POISON_BOUNDS_SWITCH: [&str; 1] = ["VICTORY_SHADER_POISON_BOUNDS"];
/// Hashed as whether lane bounds are on ([`victory_shader::emit::poison_bounds_for`]).
const POISON_BOUNDS: &str = POISON_BOUNDS_SWITCH[0];
/// The zero fixup switch (a `victory_flags` lever the host hands to the translator).
const ZERO_SIGN_SWITCH: [&str; 1] = ["VICTORY_SHADER_ZERO_SIGN"];
/// Hashed as whether the fixups are left out ([`victory_shader::emit::zero_sign_for`]).
const ZERO_SIGN: &str = ZERO_SIGN_SWITCH[0];
/// The own-index waterfall switch (a `victory_flags` lever the host hands to the translator).
const OWN_INDEX_WATERFALL_SWITCH: [&str; 1] = ["VICTORY_SHADER_OWN_INDEX_WATERFALL"];
/// Hashed as whether it is on ([`victory_shader::emit::own_index_waterfall::on_for`]).
const OWN_INDEX_WATERFALL: &str = OWN_INDEX_WATERFALL_SWITCH[0];
/// The RT M2 switches (`victory_flags` levers): the V2 ray flag proofs, the forced opaque path.
const RT_M2_SWITCHES: [&str; 2] = ["VICTORY_SHADER_RT_M2_PROVE_V2", "VICTORY_SHADER_RT_M2_FORCE"];
/// Hashed as whether the V2 ray flag proofs are on ([`victory_shader::emit::rt_m2_prove_v2_for`]).
const RT_M2_PROVE_V2: &str = RT_M2_SWITCHES[0];
/// Hashed as whether the opaque path is forced ([`victory_shader::emit::rt_m2_force_for`]).
const RT_M2_FORCE: &str = RT_M2_SWITCHES[1];
/// Hashed as whether the first hit proof is on ([`victory_shader::emit::rt_first_hit_for`]).
const RT_FIRST_HIT: &str = RT_FIRST_HIT_SWITCH[0];
/// The RT first-hit switch (a `victory_flags` lever).
const RT_FIRST_HIT_SWITCH: [&str; 1] = ["VICTORY_SHADER_RT_FIRST_HIT"];
/// Hashed as whether native 64-bit texture maxima are in effect
/// ([`victory_shader::emit::apple9_atomic64_effective`]): asked for, with an Apple9 or later
/// [`MSC_GPU_FAMILY`] and a macOS 15 or later [`MSC_DEPLOY_TARGET`].
const APPLE9_ATOMIC64_NO_ROV: &str = "VICTORY_SHADER_APPLE9_ATOMIC64_NO_ROV";
/// Read by the translator only for [`APPLE9_ATOMIC64_NO_ROV`]'s effective value, hashed
/// through it alone (the Metal pipeline caches hash the converter options themselves).
const MSC_GPU_FAMILY: &str = "VICTORY_MSC_GPU_FAMILY";
const MSC_DEPLOY_TARGET: &str = "VICTORY_MSC_DEPLOY_TARGET";

/// The switch that acts only with [`CONST_WINDOW`] on
/// ([`victory_shader::emit::const_window::bounded_for`]): it hashes as the effective
/// `1` or `0`, so unset, `0` and `1` with the windows off or in shadow share entries.
const CONST_WINDOW_BOUNDED: &str = "VICTORY_SHADER_CONST_WINDOW_BOUNDED";
const CONST_WINDOW: &str = "VICTORY_SHADER_CONST_WINDOW";

/// What a normalized switch ([`REMAT_CAP`], [`SLOT_DIET`], [`SPILL_SHRINK`],
/// [`PURE_SLOT_STRIDES`], [`LOCAL_REMAT`], [`CHAINS_FREQ`], [`EXEC_SSA_V3`], [`PAIRED_NO_LOOP_SPILL`],
/// [`LEGACY_MUL_OPT`], [`NATIVE_FCMP`], [`NAN_LATTICE`], [`F16_NEAREST_NATIVE`], [`RT_DYNAMIC_FLAGS`],
/// [`CVT_LEAN`], [`POISON_BOUNDS`], [`ZERO_SIGN`], [`OWN_INDEX_WATERFALL`], [`RT_M2_PROVE_V2`],
/// [`RT_M2_FORCE`], [`RT_FIRST_HIT`]) hashes as:
/// its effective value, or
/// `None` for any other switch. A value that is not UTF-8 reads as unset, as `std::env::var`
/// gives it to the emitter; `msc_compat` is the [`MSC_COMPAT_FLAGS`] value [`NATIVE_FCMP`]
/// depends on.
fn effective_value(name: &str, value: Option<&std::ffi::OsStr>, msc_compat: Option<&std::ffi::OsStr>) -> Option<String> {
    let value = value.and_then(|v| v.to_str());
    match name {
        SLOT_DIET => {
            let diet = victory_shader::emit::slot_diet_for(value);
            let parts = [diet.load, diet.colour, diet.exit, diet.remat];
            let mask = parts.iter().enumerate().fold(0u8, |mask, (i, &on)| mask | u8::from(on) << i);
            Some(format!("parts:{mask}"))
        }
        SPILL_SHRINK => {
            let on = victory_shader::emit::spill_shrink_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        PURE_SLOT_STRIDES => {
            let on = victory_shader::emit::pure_slot_strides_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        LOCAL_REMAT => {
            let on = victory_shader::emit::local_remat_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        CHAINS_FREQ => {
            let on = victory_shader::emit::chains_freq_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        EXEC_SSA_V3 => {
            let on = victory_shader::emit::exec_ssa_v3_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        PAIRED_NO_LOOP_SPILL => {
            let on = victory_shader::emit::paired_no_loop_spill_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        LEGACY_MUL_OPT => {
            let on = victory_shader::emit::legacy_mul_opt_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        SAMPLE_VIEW_MIN_LOD => {
            let on = victory_shader::emit::sample_view_min_lod_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        WAVE64_OPT_V2 => {
            let on = victory_shader::emit::wave64_opt_v2_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        NATIVE_FCMP => {
            let on = victory_shader::emit::native_fcmp_effective(value, msc_compat.and_then(|v| v.to_str()));
            Some(if on { "1" } else { "0" }.to_owned())
        }
        NAN_LATTICE => {
            let on = victory_shader::emit::nan_lattice_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        F16_NEAREST_NATIVE => {
            let on = victory_shader::emit::f16_nearest_native_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        RT_DYNAMIC_FLAGS => {
            let on = victory_shader::emit::rt_dynamic_flags_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        CVT_LEAN => {
            let on = victory_shader::emit::cvt_lean_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        POISON_BOUNDS => {
            let on = victory_shader::emit::poison_bounds_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        ZERO_SIGN => {
            let on = victory_shader::emit::zero_sign_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        OWN_INDEX_WATERFALL => {
            let on = victory_shader::emit::own_index_waterfall::on_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        RT_M2_PROVE_V2 => {
            let on = victory_shader::emit::rt_m2_prove_v2_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        RT_M2_FORCE => {
            let on = victory_shader::emit::rt_m2_force_for(value);
            Some(if on { "opaque" } else { "0" }.to_owned())
        }
        RT_FIRST_HIT => {
            let on = victory_shader::emit::rt_first_hit_for(value);
            Some(if on { "1" } else { "0" }.to_owned())
        }
        _ => None,
    }
}

/// The switch hashed as the cap it gives ([`victory_shader::emit::paired_vgpr_cap_of`]):
/// unset, `0` and invalid alike as unset; `1`, `on` and `128` alike as `128`.
const PAIRED_VGPR_CAP: &str = "VICTORY_WAVE64_PAIRED_VGPR_CAP";

/// Hashes each switch's name and its value as `value` reads it ([`SWITCH_DEFAULTS`] for
/// a default-on switch left unset or empty; [`NATIVE_F16`], [`CONST_WINDOW_BOUNDED`] and
/// [`APPLE9_ATOMIC64_NO_ROV`] as the effective boolean; [`REMAT_CAP`], [`SLOT_DIET`] and [`PAIRED_VGPR_CAP`] as their
/// effective values).
pub(crate) fn hash_switches(
    hash: &mut blake3::Hasher,
    names: &[&str],
    value: impl Fn(&str) -> Option<std::ffi::OsString>,
) {
    hash_switches_with(hash, names, value, victory_shader::emit::native_f16_for);
}

fn hash_switches_with(
    hash: &mut blake3::Hasher,
    names: &[&str],
    value: impl Fn(&str) -> Option<std::ffi::OsString>,
    native_f16: impl Fn(Option<&str>) -> bool,
) {
    for name in names {
        hash.update(name.as_bytes());
        hash.update(b"=");
        if *name == NATIVE_F16 {
            // a value that is not UTF-8 reads as unset, as `std::env::var` gives it to the emitter
            let set = value(name);
            hash.update(if native_f16(set.as_deref().and_then(|v| v.to_str())) { b"1" } else { b"0" });
            hash.update(&[0]);
            continue;
        }
        if *name == REMAT_CAP {
            // Hash the effective mode-dependent REMAT copy budget (e.g. 4096 when REMAT_CAP
            // is unset/empty under REMAT_V2=wide|cbuf or REMAT_V3=1|on|remat, vs 256 when
            // REMAT_CAP=256 or when the parent REMAT pass is disabled), so distinct effective
            // caps never collide and REMAT=0 never splits entries by REMAT_V2/REMAT_V3.
            let text = |n: &str| value(n).and_then(|v| v.into_string().ok());
            let mode = victory_shader::emit::remat_v2_key_effective(
                text(REMAT_PASS).as_deref(),
                text(REMAT_V2).as_deref(),
            );
            let mode_v3 = victory_shader::emit::remat_v3_ir_key_effective(
                text(REMAT_PASS).as_deref(),
                text(REMAT_V3).as_deref(),
            );
            let cap = victory_shader::emit::remat_cap_v2_v3_for(
                text(REMAT_CAP).as_deref(),
                mode,
                mode_v3,
            );
            hash.update(cap.to_string().as_bytes());
            hash.update(&[0]);
            continue;
        }
        if let Some(effective) = effective_value(name, value(name).as_deref(), value(MSC_COMPAT_FLAGS).as_deref()) {
            hash.update(effective.as_bytes());
            hash.update(&[0]);
            continue;
        }
        if *name == APPLE9_ATOMIC64_NO_ROV {
            // read as the emitter reads all three (`std::env::var`: not UTF-8 is unset)
            let text = |name: &str| value(name).and_then(|v| v.into_string().ok());
            let on = victory_shader::emit::apple9_atomic64_effective(
                text(APPLE9_ATOMIC64_NO_ROV).as_deref(),
                text(MSC_GPU_FAMILY).as_deref(),
                text(MSC_DEPLOY_TARGET).as_deref(),
            );
            hash.update(if on { b"1" } else { b"0" });
            hash.update(&[0]);
            continue;
        }
        if *name == CONST_WINDOW_BOUNDED {
            // read as the emitter reads both (`std::env::var`: not UTF-8 is unset)
            use victory_shader::emit::const_window::{bounded_for, parse_mode};
            let text = |name: &str| value(name).and_then(|v| v.into_string().ok());
            let mode = parse_mode(text(CONST_WINDOW).as_deref());
            hash.update(if bounded_for(mode, text(CONST_WINDOW_BOUNDED).as_deref()) { b"1" } else { b"0" });
            hash.update(&[0]);
            continue;
        }
        if *name == PAIRED_VGPR_CAP {
            // (unset hashes as before the switch had a value; non-UTF-8 reads as unset)
            let set = value(name);
            if let Some(cap) = victory_shader::emit::paired_vgpr_cap_of(set.as_deref().and_then(|v| v.to_str())) {
                hash.update(cap.to_string().as_bytes());
            }
            hash.update(&[0]);
            continue;
        }
        let default = SWITCH_DEFAULTS.iter().find(|(n, _)| n == name).map(|(_, v)| *v);
        let value = match (value(name), default) {
            (Some(value), Some(default)) if value.is_empty() => Some(default.into()),
            (None, Some(default)) => Some(default.into()),
            (value, _) => value,
        };
        if let Some(value) = value {
            hash.update(value.as_encoded_bytes());
        }
        hash.update(&[0]);
    }
}

/// The start of the DXIL key ([`build`]): the DXIL translator's `sources`
/// ([`victory_shader::dxil_sources`]; the direct MSL printer's are not, as no DXIL depends on
/// them), this file and the translator's dependencies.
pub(crate) fn translator_sources<'a>(sources: impl Iterator<Item = &'a str>) -> blake3::Hasher {
    let mut hash = blake3::Hasher::new();
    for source in sources.chain([include_str!("shader_cache.rs")]) {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
    hash.update(victory_shader::DEPENDENCY_HASH.as_bytes());
    hash
}

/// What identifies this translator: the BLAKE3 of its DXIL sources and dependencies, of this
/// file (the entries' encoding) and of the translation settings it runs
/// with (the loop limit, which a diagnostics build can change at run time,
/// and what the host's device said; offline warming sets the Metal host's).
///
/// A translation under `victory_shader::emit::overrides` (a `VICTORY_AB` shader side) keys by
/// the overridden values ([`override_build`]).
fn build() -> &'static [u8; 32] {
    if victory_shader::emit::overrides::active() {
        return override_build();
    }
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let fcmp_asked = std::env::var("VICTORY_SHADER_NATIVE_FCMP").ok();
        if victory_shader::emit::native_fcmp_for(fcmp_asked.as_deref()) && !victory_shader::emit::native_fcmp() {
            let compat = std::env::var(MSC_COMPAT_FLAGS).unwrap_or_else(|_| "unset (0xd)".to_owned());
            tracing::warn!(
                compat_flags = compat.as_str(),
                "VICTORY_SHADER_NATIVE_FCMP=1 ignored: VICTORY_MSC_COMPAT_FLAGS lacks 0x200 \
                 (DisableNanInfOptimization), so MSC could fold NaN guards; set 0x20d. Integer NaN tests kept"
            );
        }
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        build_now()
    })
}

/// [`build`] under the overrides in force on this thread, made once per set of them.
fn override_build() -> &'static [u8; 32] {
    type Builds = std::sync::Mutex<Vec<(Vec<(victory_shader::emit::overrides::Switch, Option<String>)>, &'static [u8; 32])>>;
    static BUILDS: Builds = std::sync::Mutex::new(Vec::new());
    let set = victory_shader::emit::overrides::current();
    let mut builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, build)) = builds.iter().find(|(s, _)| *s == set) {
        return build;
    }
    // (one or two sets a run: `VICTORY_AB`'s sides)
    let build: &'static [u8; 32] = Box::leak(Box::new(build_now()));
    builds.push((set, build));
    build
}

/// A switch's value as the translation on this thread reads it: its override
/// (`victory_shader::emit::overrides`), else the environment's.
fn switch_value(name: &str) -> Option<std::ffi::OsString> {
    match victory_shader::emit::overrides::get_by_name(name) {
        Some(value) => value.map(Into::into),
        None => std::env::var_os(name),
    }
}

/// What [`build`] hashes, read now.
fn build_now() -> [u8; 32] {
    {
        let limit = victory_shader::emit::loop_limit();
        #[cfg(windows)]
        crate::descriptor::host::probe_view_limit();
        let mut hash = translator_sources(victory_shader::dxil_sources());
        hash.update(env!("CARGO_PKG_VERSION").as_bytes());
        for n in [
            limit,
            victory_shader::emit::view_heap_limit(),
            victory_shader::emit::host_max_wave(),
            u32::from(victory_shader::emit::host_sampler_bias()),
            // Whether the host binds constant windows (the Metal backend).
            u32::from(victory_shader::emit::host_const_window()),
            // Which group barriers wait is part of the translation too.
            u32::from(victory_shader::emit::group_sync()),
            // And which clean-up passes ran over the translated code.
            victory_shader::emit::shader_opt(),
            u32::from(victory_shader::emit::early_depth()),
        ] {
            hash.update(&n.to_le_bytes());
        }
        hash_switches(&mut hash, TRANSLATION_SWITCHES, switch_value);
        // Wave 12 spill diet v2 (bitcode/opt.rs SPILL_DIET_V2; `1` only, off by default): its
        // pass bit is in `shader_opt()` above; its name is hashed only when on, so with it off
        // nothing here differs from before the switch. Its size-query reuse is the Metal host's
        // only (`host_shared_size_queries`), so with it on the host's answer is hashed too.
        if victory_shader::emit::spill_diet_v2() {
            hash.update(b"VICTORY_SHADER_SPILL_DIET_V2=1\0");
            hash.update(&[u8::from(victory_shader::emit::host_shared_size_queries())]);
        }
        // W12-195 RT diet (bitcode/opt/rt_diet.rs RT_DIET; `1` only, off by default): its pass
        // bit is in `shader_opt()` above; its name is hashed only when on, so with it off
        // nothing here differs from before the switch.
        if victory_shader::emit::rt_diet() {
            hash.update(b"VICTORY_SHADER_RT_DIET=1\0");
        }
        // Wave 12 W12-155: the exact wave32 form with register-index waterfalls admitted
        // (emit/exact_loop.rs `proven`; off by default). Hashed only when on, as `all` or its
        // sorted hash list, so with it off no key differs from before the switch.
        if let Some(proven) = victory_shader::emit::wave32_proven_key() {
            hash.update(b"VICTORY_SHADER_WAVE32_PROVEN=");
            hash.update(proven.as_bytes());
            hash.update(&[0]);
        }
        // W12-199: a wave64 mesh program's first-lane reads of values both host halves hold
        // alike skip the exchange (`VICTORY_SHADER_MESH_ALIKE=1`, off by default). Hashed only
        // when on, so with it off no key differs from before the switch.
        if victory_shader::emit::mesh_alike() {
            hash.update(b"VICTORY_SHADER_MESH_ALIKE=1\0");
        }
        // W12-170 exact poison facts for EXEC-SSA (bitcode/opt/poison_exact.rs POISON_EXACT; `1`
        // only, off by default, the Metal host only): hashed like the spill diet, by name and
        // host only when on.
        if victory_shader::emit::poison_exact() {
            hash.update(b"VICTORY_SHADER_POISON_EXACT=1\0");
            hash.update(&[u8::from(victory_shader::emit::host_shared_size_queries())]);
        }
        // The six-instruction `v_cvt_u32_f32` (emit/lower/cvt_lean.rs; `1`/`on`, off by
        // default, set by `dxil_warm::set_metal_shader_target`): hashed only when on.
        if victory_shader::emit::cvt_lean() {
            hash.update(b"VICTORY_SHADER_CVT_LEAN=1\0");
        }
        // Wave 12 W12-183: its v2 (descriptor waterfalls, groups of several console waves);
        // hashed only when on, as W12-155's above.
        if let Some(v2) = victory_shader::emit::wave32_proven_v2_key() {
            hash.update(b"VICTORY_SHADER_WAVE32_PROVEN_V2=");
            hash.update(v2.as_bytes());
            hash.update(&[0]);
        }
        // Wave 12 W12-220: the scheduled waves' exchange banks in two dwords per exchange
        // (`VICTORY_SHADER_WAVE32_LDS_V2`, `1`/`all`, off by default); hashed only when on.
        if let Some(lds_v2) = victory_shader::emit::wave32_lds_v2_key() {
            hash.update(b"VICTORY_SHADER_WAVE32_LDS_V2=");
            hash.update(lds_v2.as_bytes());
            hash.update(&[0]);
        }
        // W12-219: its v3 (more exact-loop patterns); hashed only when on, as above.
        if let Some(v3) = victory_shader::emit::wave32_proven_v3_key() {
            hash.update(b"VICTORY_SHADER_WAVE32_PROVEN_V3=");
            hash.update(v3.as_bytes());
            hash.update(&[0]);
        }
        hash_remat_v2(&mut hash, victory_shader::emit::remat_v2_key());
        hash_wave64_barrier_diet(&mut hash, victory_shader::emit::wave64_barrier_diet_key());
        hash_remat_v3(&mut hash, victory_shader::emit::remat_v3_ir_key());
        // W12-266 typed-buffer class-dispatch grouping & bounds CSE (`1`/`on`, default off):
        // its pass bit is in `shader_opt()` above; its name is hashed only when on, so off
        // keeps every key unchanged.
        if victory_shader::emit::typed_buf_cse() {
            hash.update(b"VICTORY_SHADER_TYPED_BUF_CSE=1\0");
        }
        // W12-318 lossless typed-buffer v2 loop/LCA CSE (`1`/`on`, default off):
        // hashed only when on, so off keeps every key unchanged.
        if victory_shader::emit::typed_buf_v2() {
            hash.update(b"VICTORY_SHADER_TYPED_BUF_V2=1\0");
        }
        // W12-317 lossless pixel shader optimizations (`1`/`on`, default off): hashed only when
        // on, so off keeps every DXIL cache key byte-identical.
        if victory_shader::emit::ps_opt_v1() {
            hash.update(b"VICTORY_SHADER_PS_OPT_V1=1\0");
        }
        // Register-index waterfalls as each lane's own index (`1`/`on`, default off): hashed only
        // when on, so off keeps every DXIL cache key byte-identical.
        if let Some(own) = victory_shader::emit::own_index_waterfall::key() {
            hash.update(own.as_bytes());
        }
        hash_agx_spill_uniform(&mut hash, victory_shader::emit::agx_spill_uniform_dxil_key());
        hash_agx_exchange_slim(&mut hash, victory_shader::agx_exchange_slim::mode().key());
        hash_agx_fp16_sat(&mut hash, victory_shader::emit::agx_fp16_sat_opt_key());
        *hash.finalize().as_bytes()
    }
}

/// W12-241 REMAT v2 (bitcode/opt/remat.rs; `wide` or `cbuf`, off by default): hashed as its
/// mode only when both `VICTORY_SHADER_REMAT` and `VICTORY_SHADER_REMAT_V2` are on
/// ([`victory_shader::emit::remat_v2_key`]), so within a build off spellings and `REMAT=0`
/// add nothing to the key and the two active modes never share entries. The effective
/// mode-dependent `VICTORY_SHADER_REMAT_CAP` budget (4096 unset vs explicit 256) is hashed
/// separately in [`hash_switches_with`].
pub(crate) fn hash_remat_v2(hash: &mut blake3::Hasher, key: Option<&str>) {
    if let Some(mode) = key {
        hash.update(b"VICTORY_SHADER_REMAT_V2=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
}

/// W12-264 `VICTORY_SHADER_WAVE64_BARRIER_DIET` (default off): hashed as its canonical mode
/// (`1`, `sync`, or `atomic`) only when on, so off spellings add nothing to the cache key.
pub(crate) fn hash_wave64_barrier_diet(hash: &mut blake3::Hasher, key: Option<&str>) {
    if let Some(mode) = key {
        hash.update(b"VICTORY_SHADER_WAVE64_BARRIER_DIET=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
}

/// W12-265 REMAT v3 (bitcode/opt/remat.rs; `on` or `remat`, off by default): hashed as its
/// canonical mode only when both `VICTORY_SHADER_REMAT` and `VICTORY_SHADER_REMAT_V3` IR remat
/// are on ([`victory_shader::emit::remat_v3_ir_key`]), so off spellings, `fold`-only and
/// `REMAT=0` add nothing to the DXIL key.
pub(crate) fn hash_remat_v3(hash: &mut blake3::Hasher, key: Option<&str>) {
    if let Some(mode) = key {
        hash.update(b"VICTORY_SHADER_REMAT_V3=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
}

/// W12-284 AGX spill/uniform (`VICTORY_SHADER_AGX_SPILL_UNIFORM`, default off): hashed into DXIL
/// caches only when Rank #1 (`spill` or `1`/`on`/`all`) is active (`agx_spill_uniform_dxil_key`),
/// so off and `uniform`-only share the exact default DXIL key.
pub(crate) fn hash_agx_spill_uniform(hash: &mut blake3::Hasher, key: Option<&str>) {
    if let Some(mode) = key {
        hash.update(b"VICTORY_SHADER_AGX_SPILL_UNIFORM=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
}

/// W12-283 AGX exchange slim (`VICTORY_SHADER_AGX_EXCHANGE_SLIM`, off by default):
/// hashed only when on (`1`/`tg`/`bcast`/`bit`), so off spellings add nothing to the key.
pub(crate) fn hash_agx_exchange_slim(hash: &mut blake3::Hasher, key: Option<&str>) {
    if let Some(mode) = key {
        hash.update(b"VICTORY_SHADER_AGX_EXCHANGE_SLIM=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
}

/// W12-293 `VICTORY_SHADER_AGX_FP16_SAT_OPT` (`fp16`, `sat`, `all`, off by default): hashed
/// only when on, so off spellings share the unset key and active modes stay apart.
pub(crate) fn hash_agx_fp16_sat(hash: &mut blake3::Hasher, key: Option<&str>) {
    if let Some(mode) = key {
        hash.update(b"VICTORY_SHADER_AGX_FP16_SAT_OPT=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
}

fn build_for(
    build: &[u8; 32],
    container: &[u8],
    choice: impl FnOnce(&[u8; 16]) -> Option<victory_shader::emit::PairedChoice>,
) -> [u8; 32] {
    use victory_shader::emit::PairedChoice;
    // Match the DXBC header digest that the emitter reads from Container::parse.
    let selected = container.get(..32).filter(|header| header.starts_with(b"DXBC"))
        .and_then(|header| choice(header[4..20].try_into().expect("16 bytes")));
    match selected {
        Some(PairedChoice::Wide) => *blake3::keyed_hash(build, b"selected paired wave64 v1").as_bytes(),
        Some(PairedChoice::Explicit) => *blake3::keyed_hash(build, b"selected paired wave64 explicit v2").as_bytes(),
        None => *build,
    }
}

/// What names a container that did not translate, for the list of them that
/// pipelines from pieces keep between runs (`pipeline::pieces`): the
/// container's BLAKE3 under the translator's identity ([`build`], whose
/// sources include `victory_shader::dxil_sources()`, so the pieces parser too),
/// so that a changed translator or setting never meets an entry of an older
/// one. Hashes only: nothing of the title's bytes goes into the list.
pub(crate) fn untranslated_key(container: &[u8]) -> [u8; 32] {
    #[cfg(windows)]
    let translator = *build();
    // (tests off Windows: the sources alone, as no host settings exist)
    #[cfg(not(windows))]
    let translator = *translator_sources(victory_shader::dxil_sources()).finalize().as_bytes();
    let translator = build_for(&translator, container, victory_shader::emit::paired_choice);
    untranslated_key_for(&translator, container)
}

fn untranslated_key_for(translator: &[u8; 32], container: &[u8]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"untranslated pieces");
    hash.update(translator);
    hash.update(blake3::hash(container).as_bytes());
    *hash.finalize().as_bytes()
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct PixelVariant {
    pub(crate) integer_targets: u8,
    pub(crate) rectangle: bool,
    /// The form a draw under the title's sample mask takes (`emit::with_pixel_mask`).
    pub(crate) quad_mask: bool,
}

/// The translation of a console shader container, from disk when available.
/// `native` is its program ([`emit::container_program`]), which a miss
/// emits from without parsing the native code again.
///
/// [`emit::container_program`]: victory_shader::emit::container_program
#[cfg(windows)]
pub(crate) fn host_shader(
    container: &[u8],
    native: &victory_shader::NativeProgram,
    variant: PixelVariant,
) -> Result<HostShader, String> {
    use victory_shader::emit;

    let translate = |c: &[u8]| emit::with_pixel_mask(variant.quad_mask, || -> Result<HostShader, String> {
        let mask = variant.integer_targets;
        if mask == 0 {
            return emit::translate_program(c, native, 0).map_err(|e| e.to_string());
        }
        // CPU-expanded rectangles have no geometry stage to supply the flat primitive ID.
        if variant.rectangle
            && let Ok(rectangle) = emit::translate_rectangle_pixel_program(c, native, mask)
            && !emit::rectangle_pixel_needs_geometry(&rectangle)
        {
            return Ok(rectangle);
        }
        emit::translate_program(c, native, mask).map_err(|e| e.to_string())
    });
    match CACHE.get() {
        Some(cache) => cached(
            cache, &build_for(build(), container, emit::paired_choice), container, variant, translate,
        ),
        None => translate(container),
    }
}

/// Like [`host_shader`], parsing the native program only on a cache miss (used
/// by offline warming `pipeline::dxil_warm`, which runs off Windows too).
pub(crate) fn host_shader_container(container: &[u8], variant: PixelVariant) -> Result<HostShader, String> {
    use victory_shader::emit;

    let translate = |c: &[u8]| emit::with_pixel_mask(variant.quad_mask, || -> Result<HostShader, String> {
        let mask = variant.integer_targets;
        if mask == 0 {
            return emit::translate(c).map_err(|e| e.to_string());
        }
        if variant.rectangle
            && let Ok(rectangle) = emit::translate_rectangle_pixel_with_integer_targets(c, mask)
            && !emit::rectangle_pixel_needs_geometry(&rectangle)
        {
            return Ok(rectangle);
        }
        emit::translate_pixel_with_integer_targets(c, mask).map_err(|e| e.to_string())
    });
    match CACHE.get() {
        Some(cache) => cached(
            cache, &build_for(build(), container, emit::paired_choice), container, variant, translate,
        ),
        None => translate(container),
    }
}

/// A translation, and whether it is the program's full-quality one
/// (`victory_shader::budget::Observed::full`): not one the budget degraded.
type Made = (Result<HostShader, String>, bool);

/// Where [`host_shader`] keeps `variant` of `container` (`None`: no cache open):
/// offline warming (`pipeline::dxil_warm`) checks that each entry reached the disk.
pub(crate) fn entry_path(container: &[u8], variant: PixelVariant) -> Option<PathBuf> {
    let cache = CACHE.get()?;
    let translator = build_for(build(), container, victory_shader::emit::paired_choice);
    let keys_only = Translate {
        translate: |_: &[u8]| -> Made { (Err("keys only".into()), true) },
        made: OnceLock::new(),
    };
    let key = victory_pipeline::CacheKey::new(&keys_only, &cache_input(&translator, variant, container));
    Some(cache.path_for(&key))
}

/// Whether [`host_shader`] would serve `variant` of `container` from disk: its entry
/// is there and decodes. Offline warming (`pipeline::dxil_warm`) tells hits and
/// written entries by it.
pub(crate) fn has_valid_disk_entry(container: &[u8], variant: PixelVariant) -> bool {
    entry_path(container, variant)
        .and_then(|path| crate::read_file(&path).ok())
        .is_some_and(|bytes| decode(&bytes).is_some())
}
/// The cache entry's converter retains the translation for its caller,
/// including when publishing the encoded entry fails (or is refused: a
/// degraded translation is never the full-quality entry).
struct Translate<F> {
    translate: F,
    made: OnceLock<Made>,
}

const CACHE_HEADER_BYTES: usize = 32 + 2;
const CONVERTER_ID: &str = "shader.dxil";
// The build fingerprint in the input does the versioning.
const CONVERTER_VERSION: u32 = 1;

impl<F: Fn(&[u8]) -> Made + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        CONVERTER_ID
    }
    fn version(&self) -> u32 {
        CONVERTER_VERSION
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        match self.made.get_or_init(|| (self.translate)(&input[CACHE_HEADER_BYTES..])) {
            (Ok(shader), true) => Ok(encode(shader)),
            (Ok(_), false) => Err(anyhow::Error::msg("degraded translation: not the full-quality entry")),
            (Err(error), _) => Err(anyhow::Error::msg(error.clone())),
        }
    }
}

/// Stores an encoded degraded translation under its own key ([`degraded_build`]).
struct Keep(Vec<u8>);

impl Converter for Keep {
    fn id(&self) -> &'static str {
        CONVERTER_ID
    }
    fn version(&self) -> u32 {
        CONVERTER_VERSION
    }
    fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
        Ok(self.0.clone())
    }
}

/// The build a degraded translation is kept under: never the full-quality
/// entry's key, so no reader without a budget meets it.
fn degraded_build(build: &[u8; 32]) -> [u8; 32] {
    *blake3::keyed_hash(build, b"degraded translation under a budget v1").as_bytes()
}

fn cache_input(build: &[u8; 32], variant: PixelVariant, container: &[u8]) -> Vec<u8> {
    let options = [variant.integer_targets, u8::from(variant.rectangle)];
    // The masked form under a build of its own; the other entries keep their keys (the
    // converter finds the container after the fixed header).
    let masked;
    let build = if variant.quad_mask {
        masked = *blake3::keyed_hash(build, b"pixel quad mask v1").as_bytes();
        &masked
    } else {
        build
    };
    [&build[..], &options, container].concat()
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    variant: PixelVariant,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let budgeted = victory_shader::budget::translation_budget().is_some();
    cached_kept(cache, build, container, variant, budgeted, move |c| {
        let (made, observed) = victory_shader::budget::observe(|| translate(c));
        (made, observed.full())
    })
}

/// [`cached`], whose translations say whether they are full-quality. The
/// policy for a degraded one (`victory_shader::budget`):
/// - it is never stored under the full-quality key (`build`);
/// - it is stored under [`degraded_build`], with or without a budget, and
///   read from there only under a budget (`budgeted`) while no full-quality
///   entry exists: a boot under the budget does not run into the budget again,
///   nor into a cap (`MAX_INSTS`, `MAX_ALLOC_BYTES`) the offline warm hit;
/// - without a budget (`VICTORY_SHADER_BUDGET_MS=0`, the offline warm) that
///   entry is never read: the program translates in full, its degraded result
///   replaces the kept one, and a full-quality entry wins under a budget from
///   then on.
fn cached_kept(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    variant: PixelVariant,
    budgeted: bool,
    translate: impl Fn(&[u8]) -> Made + Send + Sync,
) -> Result<HostShader, String> {
    let input = cache_input(build, variant, container);
    let mut converter = Translate {
        translate,
        made: OnceLock::new(),
    };
    let degraded_input = cache_input(&degraded_build(build), variant, container);
    let mut replace_full = false;
    let full_path = cache.path_for(&CacheKey::new(&converter, &input));
    if let Ok(bytes) = crate::read_file(&full_path) {
        if let Some(shader) = decode(&bytes) {
            HITS.fetch_add(1, Ordering::Relaxed);
            count_thread_hit();
            tracing::debug!(path = %full_path.display(), "shader from the cache");
            return Ok(shader);
        }
        // Full-quality entry is unreadable: fall through to degraded (when
        // budgeted) or replace atomically once a valid translation is ready.
        tracing::debug!(path = %full_path.display(), "unreadable shader cache entry; checking fallback / translating again");
        replace_full = true;
    }
    let mut replace_degraded = false;
    if budgeted {
        let path = cache.path_for(&CacheKey::new(&converter, &degraded_input));
        if let Ok(bytes) = crate::read_file(&path) {
            if let Some(shader) = decode(&bytes) {
                HITS.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(path = %path.display(), "degraded shader from the cache (no valid full-quality entry)");
                return Ok(shader);
            }
            // Do not delete before translating: a sibling worker may have
            // already published a valid repair. Replace atomically once a valid
            // degraded translation is ready.
            tracing::debug!(path = %path.display(), "unreadable degraded shader cache entry; translating again");
            replace_degraded = true;
        }
    }
    for _ in 0..2 {
        let path = match if replace_full {
            cache.replace(&converter, &input)
        } else {
            cache.get_or_convert(&converter, &input)
        } {
            Ok(path) => path,
            Err(error) => {
                tracing::debug!(%error, "shader cache entry unavailable");
                break;
            }
        };
        if let Some((shader, _)) = converter.made.take() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader translated and cached");
            return shader;
        }
        if let Some(shader) = crate::read_file(&path).ok().and_then(|b| decode(&b)) {
            HITS.fetch_add(1, Ordering::Relaxed);
            count_thread_hit();
            tracing::debug!(path = %path.display(), "shader from the cache");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        replace_full = true;
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let (shader, full) = converter
        .made
        .into_inner()
        .unwrap_or_else(|| (converter.translate)(container));
    if let (Ok(made), false) = (&shader, full) {
        // Without a budget the kept entry was not read (nor checked): the fresh
        // translation replaces it.
        let stored = if replace_degraded || !budgeted {
            cache.replace(&Keep(encode(made)), &degraded_input)
        } else {
            cache.get_or_convert(&Keep(encode(made)), &degraded_input)
        };
        match stored {
            Ok(path) => tracing::debug!(path = %path.display(), "degraded shader cached apart from the full-quality entry"),
            Err(error) => tracing::debug!(%error, "degraded shader cache entry unavailable"),
        }
    }
    shader
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.constant_windows.len() as u32);
    for w in &s.constant_windows {
        word(&mut out, u32::from(w.slot));
        word(&mut out, w.terms.len() as u32);
        for t in &w.terms {
            word(&mut out, t.user);
            word(&mut out, u32::from(t.shl));
        }
        for v in [w.add, u32::from(w.shift), w.bytes] {
            word(&mut out, v);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut constant_windows = Vec::with_capacity(n.min(16));
    for _ in 0..n {
        let slot = u8::try_from(r.word()?).ok()?;
        let terms = r.word()? as usize;
        let mut window = ConstantWindow {
            slot,
            terms: Vec::with_capacity(terms.min(4)),
            add: 0,
            shift: 0,
            bytes: 0,
        };
        for _ in 0..terms {
            let user = r.word()?;
            let shl = u8::try_from(r.word()?).ok().filter(|&s| s < 32)?;
            window.terms.push(WindowTerm { user, shl });
        }
        window.add = r.word()?;
        window.shift = u8::try_from(r.word()?).ok().filter(|&s| s < 32)?;
        window.bytes = r.word()?;
        constant_windows.push(window);
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        constant_windows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_AB` translates a side under `emit::overrides`: its DXIL key follows the
    /// overridden value, so two sides share a key exactly when their values read alike.
    #[test]
    fn override_build_keys_by_the_effective_value() {
        use victory_shader::emit::overrides::{Switch, with_overrides};
        if Switch::ALL.iter().any(|s| std::env::var_os(s.name()).is_some()) || std::env::var_os(REMAT_PASS).is_some() {
            return; // (the comparison with the run's own key assumes them unset)
        }
        let under = |switch: Switch, value: Option<&str>| with_overrides(&[(switch, value)], || *build());
        let own = *build();
        const V3: Switch = Switch::RematV3;
        const PS: Switch = Switch::PsOptV1;
        assert_eq!(under(V3, None), own, "a side with the run's value keys as the run");
        assert_eq!(under(V3, Some("0")), own, "an off spelling keys as unset");
        assert_ne!(under(V3, Some("remat")), own);
        assert_eq!(under(V3, Some("remat")), under(V3, Some("remat")));
        assert_ne!(under(V3, Some("remat")), under(V3, Some("on")));
        assert_eq!(under(V3, Some("fold")), own, "fold only changes no DXIL");
        assert_eq!(under(PS, Some("0")), own);
        assert_ne!(under(PS, Some("1")), own);
        assert_eq!(under(PS, Some("1")), under(PS, Some("on")), "spellings of one value share a key");
        assert_eq!(*build(), own, "the run's own key is untouched");
    }

    #[test]
    fn the_entry_float_mode_keys_pieces_only_with_f16_packed() {
        use victory_shader::pieces;
        // a compute program from pieces: 8x8x1 threads, FLOAT_MODE `mode` in COMPUTE_PGM_RSRC1
        let container = |mode: u8, f16_packed: bool| {
            let mut packet = [0u8; pieces::COMPUTE_PACKET];
            packet[0x0c..0x12].copy_from_slice(&[8, 0, 8, 0, 1, 0]);
            packet[0x14..0x18].copy_from_slice(&(1 | u32::from(mode) << 12).to_le_bytes());
            let draft = pieces::compute(&packet, 4, 0x18 + 32).unwrap();
            crate::pipeline::pieces::with_entry_mode(draft, f16_packed).bytes
        };
        let key = |c: &[u8]| cache_input(&[7; 32], PixelVariant::default(), c);
        // VICTORY_SHADER_F16_PACKED off: one key whatever the mode, as before
        let off = key(&container(0, false));
        for mode in [0xC0, 0xCC, 0x0F] {
            assert_eq!(key(&container(mode, false)), off, "{mode:#x}");
        }
        // on: a key per mode, none of them the key without one
        let on: Vec<_> = [0xC0, 0xCC, 0].map(|mode| key(&container(mode, true))).into();
        assert!(on.iter().all(|k| *k != off));
        assert!(on[0] != on[1] && on[0] != on[2] && on[1] != on[2]);
        assert_eq!(key(&container(0xC0, true)), on[0]);
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            half_views: vec![(0, 8), (4, 0)],
            constant_windows: vec![ConstantWindow {
                slot: victory_shader::emit::SLOT_CONST_WINDOWS + 1,
                terms: vec![WindowTerm { user: 8, shl: 0 }, WindowTerm { user: 9, shl: 5 }],
                add: 3232,
                shift: 5,
                bytes: 784,
            }],
        }
    }

    #[test]
    fn every_translation_switch_changes_the_fingerprint() {
        for host in [false, true] {
            let fingerprint = |set: Option<(&str, &str)>| {
                let mut hash = blake3::Hasher::new();
                hash_switches_with(
                    &mut hash,
                    TRANSLATION_SWITCHES,
                    // NATIVE_FCMP acts only with NaN-preserving MSC flags (`0x200`);
                    // APPLE9_ATOMIC64_NO_ROV only on an Apple9, macOS 15 converter target.
                    |name| match set {
                        Some((n, v)) if n == name => Some(v.into()),
                        Some((NATIVE_FCMP, _)) if name == MSC_COMPAT_FLAGS => Some("0x20d".into()),
                        Some((APPLE9_ATOMIC64_NO_ROV, _)) if name == MSC_GPU_FAMILY => Some("apple9".into()),
                        Some((APPLE9_ATOMIC64_NO_ROV, _)) if name == MSC_DEPLOY_TARGET => Some("15.0".into()),
                        _ => None,
                    },
                    |v| victory_shader::emit::native_f16_choice(v, host),
                );
                hash.finalize()
            };
            let unset = fingerprint(None);
            assert!(TRANSLATION_SWITCHES.contains(&"VICTORY_HEAP_VIEW"));
            for name in TRANSLATION_SWITCHES {
                // a default-on switch set to `1` may be its default (the slot diet's `1` is
                // its `all`, REMAT_CAP's `1` a budget of 1): `0` turns each one off
                let default = SWITCH_DEFAULTS.iter().find(|(n, _)| n == name).map(|(_, v)| *v);
                let on = matches!(default, Some("1" | "all")) || (*name == NATIVE_F16 && host);
                // RT_M2_FORCE has one mode, `opaque`.
                let value = if on { "0" } else if *name == RT_M2_FORCE { "opaque" } else { "1" };
                assert_ne!(fingerprint(Some((name, value))), unset, "{name}={value} host={host}");
            }
        }
    }

    /// W12-241: within a build (`translator_sources` intentionally hashes `dxil_sources()` and
    /// `shader_cache.rs` across source edits), `VICTORY_SHADER_REMAT_V2` off spellings hash
    /// identically to unset, `wide` and `cbuf` key apart from off and each other, distinct
    /// effective copy budgets (e.g. unset 4096 vs explicit 256 under `wide`/`cbuf`) produce
    /// distinct keys, and `VICTORY_SHADER_REMAT=0` ignores `VICTORY_SHADER_REMAT_V2` cleanly.
    #[test]
    fn remat_v2_hashes_only_when_on_and_its_modes_apart() {
        use victory_shader::emit::{remat_cap_v2_for, remat_v2_key_effective};
        let key_with = |remat: Option<&str>, v2: Option<&str>, cap: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash.update(b"base");
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| match name {
                REMAT_PASS => remat.map(Into::into),
                REMAT_V2 => v2.map(Into::into),
                REMAT_CAP => cap.map(Into::into),
                _ => None,
            });
            hash_remat_v2(&mut hash, remat_v2_key_effective(remat, v2));
            hash.finalize()
        };
        let unset = key_with(None, None, None);
        for off in [None, Some(""), Some("0"), Some("off"), Some(" 0 "), Some("2"), Some("cbuf2")] {
            assert_eq!(key_with(None, off, None), unset, "{off:?}");
        }
        let wide = key_with(None, Some("wide"), None);
        for spelling in ["1", "on", " WIDE "] {
            assert_eq!(key_with(None, Some(spelling), None), wide, "{spelling:?}");
        }
        let cbuf = key_with(None, Some("cbuf"), None);
        assert_eq!(key_with(None, Some(" CBUF "), None), cbuf);
        assert!(wide != unset && cbuf != unset && wide != cbuf);

        // P2 #1: distinct effective copy caps under wide/cbuf never collide.
        assert_eq!(remat_cap_v2_for(None, None), 256);
        assert_eq!(remat_cap_v2_for(None, Some("cbuf")), 4096);
        assert_eq!(remat_cap_v2_for(Some("64"), Some("wide")), 64);
        assert_ne!(key_with(None, Some("wide"), None), key_with(None, Some("wide"), Some("256")));
        assert_eq!(key_with(None, Some("wide"), None), key_with(None, Some("wide"), Some("4096")));
        assert_ne!(key_with(None, Some("cbuf"), None), key_with(None, Some("cbuf"), Some("256")));
        assert_eq!(key_with(None, Some("cbuf"), None), key_with(None, Some("cbuf"), Some("4096")));

        // P3 #1: REMAT=0 disables REMAT, so REMAT_V2=cbuf|wide shares the exact key of REMAT_V2=off.
        let disabled_off = key_with(Some("0"), Some("off"), None);
        assert_eq!(key_with(Some("0"), Some("cbuf"), None), disabled_off);
        assert_eq!(key_with(Some("0"), Some("wide"), None), disabled_off);
        assert_eq!(key_with(Some("0"), None, None), disabled_off);
    }

    /// W12-265: `VICTORY_SHADER_REMAT_V3` off spellings, `fold`-only, and `REMAT=0` leave the
    /// DXIL shader cache key unchanged; `1`/`on` and `remat` key apart from off and each other
    /// and raise unset `REMAT_CAP` to 4096.
    #[test]
    fn remat_v3_hashes_ir_modes_apart_and_off_unchanged() {
        use victory_shader::emit::remat_v3_ir_key_effective;
        let key_with = |remat: Option<&str>, v3: Option<&str>, cap: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash.update(b"base");
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| match name {
                REMAT_PASS => remat.map(Into::into),
                REMAT_V3 => v3.map(Into::into),
                REMAT_CAP => cap.map(Into::into),
                _ => None,
            });
            hash_remat_v3(&mut hash, remat_v3_ir_key_effective(remat, v3));
            hash.finalize()
        };
        let unset = key_with(None, None, None);
        for off in [None, Some(""), Some("0"), Some("off"), Some("fold"), Some("2")] {
            assert_eq!(key_with(None, off, None), unset, "{off:?}");
        }
        let on = key_with(None, Some("1"), None);
        assert_eq!(key_with(None, Some("on"), None), on);
        assert_eq!(key_with(None, Some(" ON "), None), on);
        let remat = key_with(None, Some("remat"), None);
        assert!(on != unset && remat != unset && on != remat);
        assert_ne!(on, key_with(None, Some("1"), Some("256")));
        assert_eq!(on, key_with(None, Some("1"), Some("4096")));
        let disabled = key_with(Some("0"), None, None);
        assert_eq!(key_with(Some("0"), Some("1"), None), disabled);
        assert_eq!(key_with(Some("0"), Some("remat"), None), disabled);
    }

    /// W12-294: `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` is a Direct MSL backend-only switch (0 DXIL
    /// changes), so toggling it across `off`/`1`/`all`/`vec`/`ballot`/`atomic` leaves the DXIL
    /// cache switch fingerprint unchanged.
    #[test]
    fn agx_vec_ballot_does_not_change_dxil_cache_key() {
        let fingerprint = |raw: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
                if name == "VICTORY_SHADER_AGX_VEC_BALLOT_OPT" {
                    raw.map(std::ffi::OsString::from)
                } else {
                    None
                }
            });
            hash.finalize()
        };
        let base = fingerprint(None);
        for raw in [Some("0"), Some("off"), Some("1"), Some("all"), Some("vec"), Some("ballot"), Some("atomic")] {
            assert_eq!(fingerprint(raw), base, "{raw:?}");
        }
        assert!(!TRANSLATION_SWITCHES.contains(&"VICTORY_SHADER_AGX_VEC_BALLOT_OPT"));
    }

    #[test]
    fn wave7_switches_hash_their_values_apart() {
        let fingerprint = |name: &str, set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| set.filter(|_| n == name).map(Into::into));
            hash.finalize()
        };
        for name in ["VICTORY_SHADER_FP_ZERO_TEST", "VICTORY_SHADER_EXEC_SSA_V2"] {
            assert!(TRANSLATION_SWITCHES.contains(&name), "{name}");
            // on by default: unset is `1`, and `0` keys apart
            assert_eq!(fingerprint(name, Some("1")), fingerprint(name, None), "{name}=1");
            assert_ne!(fingerprint(name, Some("0")), fingerprint(name, None), "{name}=0");
        }
        let cap = |set| fingerprint("VICTORY_SHADER_REMAT_CAP", set);
        // unset, empty and 256 are the default budget and share entries; others do not
        assert_eq!(cap(None), cap(Some("256")));
        assert_eq!(cap(None), cap(Some("")));
        assert_ne!(cap(Some("64")), cap(None));
        assert_ne!(cap(Some("256")), cap(Some("1024")));
        assert_ne!(cap(Some("0")), cap(None));
    }

    /// SPILL_SHRINK (Wave 9-5) is hashed, off unless `1`: unset, empty, `0` and other values
    /// share the entries of a translator without the pass; `1` keys apart.
    #[test]
    fn spill_shrink_is_hashed_and_off_unless_1() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| {
                set.filter(|_| n == "VICTORY_SHADER_SPILL_SHRINK").map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&"VICTORY_SHADER_SPILL_SHRINK"));
        let listed = SWITCH_DEFAULTS.iter().any(|(n, _)| *n == "VICTORY_SHADER_SPILL_SHRINK");
        assert!(!listed, "off by default");
        let off = fingerprint(None);
        for same in ["", "0", " 0 ", "off", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
        assert_eq!(fingerprint(Some(" 1 ")), fingerprint(Some("1")));
    }

    #[test]
    fn local_remat_is_hashed_and_off_unless_1() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
                set.filter(|_| name == LOCAL_REMAT).map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&LOCAL_REMAT));
        let off = fingerprint(None);
        for same in ["", "0", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
        assert_eq!(fingerprint(Some(" 1 ")), fingerprint(Some("1")));
    }

    /// PURE_SLOT_STRIDES (Wave 10 W10-B1) is hashed, off unless `1`: unset, empty, `0` and
    /// other values share the entries of a translator without the pass; `1` keys apart.
    #[test]
    fn pure_slot_strides_is_hashed_and_off_unless_1() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| {
                set.filter(|_| n == PURE_SLOT_STRIDES).map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&PURE_SLOT_STRIDES));
        let listed = SWITCH_DEFAULTS.iter().any(|(n, _)| *n == PURE_SLOT_STRIDES);
        assert!(!listed, "off by default");
        let off = fingerprint(None);
        for same in ["", "0", " 0 ", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
        assert_eq!(fingerprint(Some(" 1 ")), fingerprint(Some("1")));
    }

    #[test]
    fn chains_freq_is_hashed_and_off_unless_1() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| {
                set.filter(|_| n == CHAINS_FREQ).map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&CHAINS_FREQ));
        assert!(!SWITCH_DEFAULTS.iter().any(|(n, _)| *n == CHAINS_FREQ));
        let off = fingerprint(None);
        for same in ["", "0", " 0 ", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
        assert_eq!(fingerprint(Some(" 1 ")), fingerprint(Some("1")));
    }

    /// EXEC_SSA_V3 (Wave 12 W12-17) is hashed, off unless `1`: every off spelling keeps the
    /// fingerprint (and so the shader cache and Metal PSO failure cache entries) of unset.
    #[test]
    fn exec_ssa_v3_is_hashed_and_off_unless_1() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| {
                set.filter(|_| n == EXEC_SSA_V3).map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&EXEC_SSA_V3));
        assert!(!SWITCH_DEFAULTS.iter().any(|(n, _)| *n == EXEC_SSA_V3));
        let off = fingerprint(None);
        for same in ["", "0", " 0 ", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
        assert_eq!(fingerprint(Some(" 1 ")), fingerprint(Some("1")));
    }

    #[test]
    fn paired_no_loop_spill_is_hashed_and_off_unless_1() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
                set.filter(|_| name == PAIRED_NO_LOOP_SPILL).map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&PAIRED_NO_LOOP_SPILL));
        let off = fingerprint(None);
        for value in ["", "0", "off", "2", "true"] {
            assert_eq!(fingerprint(Some(value)), off, "{value:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
        assert_eq!(fingerprint(Some(" 1 ")), fingerprint(Some("1")));
    }

    /// SAMPLE_VIEW_MIN_LOD (W12-160b) is hashed, off unless `1`: unset, empty, `0` and other
    /// values share the entries of a translator that leaves sample clamps as they were.
    #[test]
    fn sample_view_min_lod_is_hashed_and_off_unless_1() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| {
                set.filter(|_| n == SAMPLE_VIEW_MIN_LOD).map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&SAMPLE_VIEW_MIN_LOD));
        assert!(!SWITCH_DEFAULTS.iter().any(|(n, _)| *n == SAMPLE_VIEW_MIN_LOD), "off by default");
        let off = fingerprint(None);
        for same in ["", "0", " 0 ", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
        assert_eq!(fingerprint(Some(" 1 ")), fingerprint(Some("1")));
    }

    /// WAVE64_OPT_V2 (W12-315) is hashed, off unless `1` or `on`: unset, empty, `0` and other
    /// values share the baseline entries; `1` and `on` key together and apart from off.
    #[test]
    fn wave64_opt_v2_is_hashed_and_off_unless_on() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| {
                set.filter(|_| n == WAVE64_OPT_V2).map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&WAVE64_OPT_V2));
        assert!(!SWITCH_DEFAULTS.iter().any(|(n, _)| *n == WAVE64_OPT_V2), "off by default");
        let off = fingerprint(None);
        for same in ["", "0", " 0 ", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        let on = fingerprint(Some("1"));
        assert_ne!(on, off);
        assert_eq!(fingerprint(Some(" 1 ")), on);
        assert_eq!(fingerprint(Some("on")), on);
        assert_eq!(fingerprint(Some(" on ")), on);
    }

    /// LEGACY_MUL_OPT (Wave 11 W11-10) is hashed, off unless `1`: unset, empty, `0` and other
    /// values share the entries of a translator with two zero tests; `1` keys apart.
    #[test]
    fn legacy_mul_opt_is_hashed_and_off_unless_1() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| {
                set.filter(|_| n == LEGACY_MUL_OPT).map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&LEGACY_MUL_OPT));
        assert!(!SWITCH_DEFAULTS.iter().any(|(n, _)| *n == LEGACY_MUL_OPT), "off by default");
        let off = fingerprint(None);
        for same in ["", "0", " 0 ", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
        assert_eq!(fingerprint(Some(" 1 ")), fingerprint(Some("1")));
    }

    /// NATIVE_FCMP hashes as its effective value: `1` with `0x200` in the MSC compatibility
    /// flags; `1` without it (unset flags are `0xd`) is off, as the translator makes it.
    #[test]
    fn native_fcmp_is_hashed_and_off_unless_1_with_nan_preserving_msc() {
        let fingerprint = |set: Option<&str>, compat: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| match n {
                NATIVE_FCMP => set.map(Into::into),
                MSC_COMPAT_FLAGS => compat.map(Into::into),
                _ => None,
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&NATIVE_FCMP));
        assert!(!TRANSLATION_SWITCHES.contains(&MSC_COMPAT_FLAGS), "hashed only through NATIVE_FCMP");
        assert!(!SWITCH_DEFAULTS.iter().any(|(n, _)| *n == NATIVE_FCMP));
        let nan_safe = Some("0x20d");
        let off = fingerprint(None, None);
        for same in ["", "0", " 0 ", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same), nan_safe), off, "{same:?}");
        }
        // asked for without DisableNanInfOptimization: off, the same entries as unset
        for compat in [None, Some(""), Some("default"), Some("0xd"), Some("0x0d"), Some("bounds"), Some("none"),
                       Some("0x1ff"), Some("0x20d "), Some("525"), Some("0x800")] {
            assert_eq!(fingerprint(Some("1"), compat), off, "{compat:?}");
            assert_eq!(effective_value(NATIVE_FCMP, Some(std::ffi::OsStr::new("1")), compat.map(std::ffi::OsStr::new)).as_deref(), Some("0"), "{compat:?}");
        }
        assert_eq!(effective_value(NATIVE_FCMP, Some(std::ffi::OsStr::new("1")), Some(std::ffi::OsStr::new("0x20d"))).as_deref(), Some("1"));
        let on = fingerprint(Some("1"), nan_safe);
        assert_ne!(on, off);
        assert_eq!(fingerprint(Some(" 1 "), nan_safe), on);
        for compat in ["0x20D", "0x200", "0x7ff", "0X20d"] {
            assert_eq!(fingerprint(Some("1"), Some(compat)), on, "{compat}");
        }
    }

    /// NAN_LATTICE (Wave 12 W12-18) is hashed, off unless `1`: unset, empty, `0` and other values
    /// share the entries of a translator without the lattice (its DXIL is the same bytes); `1`
    /// keys apart, in the shader cache and the Metal PSO failure cache's build identity alike
    /// (both hash `TRANSLATION_SWITCHES`).
    #[test]
    fn nan_lattice_is_hashed_and_off_unless_1() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| set.filter(|_| n == NAN_LATTICE).map(Into::into));
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&NAN_LATTICE));
        assert!(!PER_CONTAINER_SWITCHES.contains(&NAN_LATTICE));
        assert!(!SWITCH_DEFAULTS.iter().any(|(n, _)| *n == NAN_LATTICE), "off by default");
        let off = fingerprint(None);
        for same in ["", "0", " 0 ", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
        assert_eq!(fingerprint(Some(" 1 ")), fingerprint(Some("1")));
    }

    /// APPLE9_ATOMIC64_NO_ROV (Wave 12 W12-35) is hashed as its effective value: off unless `1`
    /// on an Apple9 (or later), macOS 15 (or later) converter target. Unset, empty, `0` and other
    /// values, and `1` with Apple7 (the default), no deployment target or an earlier one, share
    /// the raster-ordered translation's entries; `1` on an Apple9 target keys apart. The MSC
    /// options are hashed only through it.
    #[test]
    fn apple9_atomic64_no_rov_is_hashed_and_off_unless_1_on_apple9_macos15() {
        let fingerprint = |set: Option<&str>, family: Option<&str>, target: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| match n {
                APPLE9_ATOMIC64_NO_ROV => set.map(Into::into),
                MSC_GPU_FAMILY => family.map(Into::into),
                MSC_DEPLOY_TARGET => target.map(Into::into),
                _ => None,
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&APPLE9_ATOMIC64_NO_ROV));
        assert!(!TRANSLATION_SWITCHES.contains(&MSC_GPU_FAMILY), "hashed only through APPLE9_ATOMIC64_NO_ROV");
        assert!(!TRANSLATION_SWITCHES.contains(&MSC_DEPLOY_TARGET), "hashed only through APPLE9_ATOMIC64_NO_ROV");
        assert!(!SWITCH_DEFAULTS.iter().any(|(n, _)| *n == APPLE9_ATOMIC64_NO_ROV), "off by default");
        let apple9 = (Some("apple9"), Some("15.0"));
        let off = fingerprint(None, None, None);
        assert_eq!(fingerprint(None, apple9.0, apple9.1), off, "the MSC options alone");
        for same in ["", "0", " 0 ", "off", "true", "2"] {
            assert_eq!(fingerprint(Some(same), apple9.0, apple9.1), off, "{same:?}");
        }
        let on = fingerprint(Some("1"), apple9.0, apple9.1);
        assert_ne!(on, off);
        assert_eq!(fingerprint(Some(" 1 "), apple9.0, apple9.1), on);
        assert_eq!(fingerprint(Some("1"), Some("apple10"), Some("26.0")), on);
        for (family, target) in [
            (None, None),
            (None, Some("15.0")),
            (Some("apple7"), Some("15.0")),
            (Some("apple8"), Some("15.0")),
            (Some("apple9"), None),
            (Some("apple9"), Some("none")),
            (Some("apple9"), Some("14.6")),
            (Some("apple9"), Some("15.")),
        ] {
            assert_eq!(fingerprint(Some("1"), family, target), off, "{family:?} {target:?}");
        }
    }

    /// REMAT_CAP and the slot diet hash as what the translator makes of them: spellings of one
    /// budget or one set of parts share entries; different ones key apart.
    #[test]
    fn remat_cap_and_slot_diet_hash_their_effective_values() {
        let fingerprint = |name: &str, set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| set.filter(|_| n == name).map(Into::into));
            hash.finalize()
        };
        let alike = |name: &str, spellings: &[Option<&str>]| {
            let first = fingerprint(name, spellings[0]);
            for set in &spellings[1..] {
                assert_eq!(fingerprint(name, *set), first, "{name}={set:?} vs {:?}", spellings[0]);
            }
            first
        };
        assert!(TRANSLATION_SWITCHES.contains(&REMAT_CAP));
        let cap_default = alike(REMAT_CAP, &[None, Some(""), Some("256"), Some(" 256 "), Some("lots")]);
        let cap_none = alike(REMAT_CAP, &[Some("0"), Some("off"), Some("false"), Some(" OFF ")]);
        let cap_limit = alike(REMAT_CAP, &[Some("4096"), Some("100000")]);
        let cap_64 = fingerprint(REMAT_CAP, Some("64"));
        for (a, b) in [(cap_default, cap_none), (cap_default, cap_limit), (cap_default, cap_64), (cap_none, cap_64)] {
            assert_ne!(a, b);
        }

        assert!(TRANSLATION_SWITCHES.contains(&SLOT_DIET));
        let every = alike(SLOT_DIET, &[
            None, Some(""), Some(" "), Some("1"), Some("all"), Some(" all "),
            Some("load,colour,exit,remat"), Some("remat, exit, colour, load"),
        ]);
        let none = alike(SLOT_DIET, &[Some("0"), Some("off"), Some("false")]);
        let some = alike(SLOT_DIET, &[Some("load,exit"), Some("exit, load"), Some(" exit,load ")]);
        let load = fingerprint(SLOT_DIET, Some("load"));
        for (a, b) in [(every, none), (every, some), (none, some), (some, load), (load, none)] {
            assert_ne!(a, b);
        }
    }

    #[test]
    fn vec_raw_load_keys_off_apart_from_unset() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
                set.filter(|_| name == "VICTORY_SHADER_VEC_RAW_LOAD").map(Into::into)
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&"VICTORY_SHADER_VEC_RAW_LOAD"));
        let (unset, on, off) = (fingerprint(None), fingerprint(Some("1")), fingerprint(Some("0")));
        assert_eq!(unset, on, "on by default: warm seeds made with `1` serve unset runs");
        assert_ne!(off, on, "warm seeds made with the switch off never meet default runs");
    }

    #[test]
    fn paired_cost_versions_hash_apart() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
                set.filter(|_| name == "VICTORY_WAVE64_PAIRED_COST").map(Into::into)
            });
            hash.finalize()
        };
        let (off, v1) = (fingerprint(Some("0")), fingerprint(Some("1")));
        let v2 = fingerprint(Some("2"));
        assert_ne!(off, v1);
        assert_ne!(off, v2);
        assert_ne!(v1, v2);
        // `2` by default; the opt-in `3` (spill-traded ceiling) keys apart from every other
        let v3 = fingerprint(Some("3"));
        for other in [off, v1, v2] {
            assert_ne!(v3, other);
        }
        assert_eq!(fingerprint(None), v2);
    }

    #[test]
    fn paired_vgpr_caps_hash_by_the_effective_cap() {
        let fingerprint = |set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
                set.filter(|_| name == "VICTORY_WAVE64_PAIRED_VGPR_CAP").map(Into::into)
            });
            hash.finalize()
        };
        // one lowering, one entry
        let default = fingerprint(Some("1"));
        for same in ["on", " on ", "128"] {
            assert_eq!(fingerprint(Some(same)), default, "{same:?}");
        }
        let off = fingerprint(None);
        for same in ["", "0", "off", "x", "15", "257"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        // distinct caps apart
        let cap96 = fingerprint(Some("96"));
        assert_ne!(off, default);
        assert_ne!(off, cap96);
        assert_ne!(default, cap96);
    }

    #[test]
    fn sink_d_loads_keys_apart_from_off_and_from_remat() {
        let fingerprint = |set: &[(&str, &str)]| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
                set.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).into())
            });
            hash.finalize()
        };
        const SINK: &str = "VICTORY_SHADER_SINK_D_LOADS";
        const REMAT: &str = "VICTORY_SHADER_REMAT";
        let off = fingerprint(&[(SINK, "0"), (REMAT, "0")]);
        let on = fingerprint(&[(SINK, "1"), (REMAT, "0")]);
        let remat = fingerprint(&[(SINK, "0"), (REMAT, "1")]);
        let both = fingerprint(&[(SINK, "1"), (REMAT, "1")]);
        // (warm seeds made with the pass off and on never serve each other)
        assert_ne!(on, off);
        assert_ne!(on, remat);
        assert_ne!(both, remat);
        assert_ne!(both, on);
        // both on by default
        assert_eq!(fingerprint(&[]), both);
    }

    #[test]
    fn native_f16_hashes_its_effective_value() {
        let fingerprint = |set: Option<&str>, host: bool| {
            let mut hash = blake3::Hasher::new();
            hash_switches_with(&mut hash, &[NATIVE_F16], |_| set.map(Into::into), |v| {
                victory_shader::emit::native_f16_choice(v, host)
            });
            hash.finalize()
        };
        for host in [false, true] {
            let (on, off) = (fingerprint(Some("1"), host), fingerprint(Some("0"), host));
            assert_ne!(on, off);
            // unset and empty hash as what the host makes them
            let effective = if host { on } else { off };
            assert_eq!(fingerprint(None, host), effective, "host={host}");
            assert_eq!(fingerprint(Some(""), host), effective, "host={host}");
            // spellings of one effective value share entries
            assert_eq!(fingerprint(Some("on"), host), on);
            assert_eq!(fingerprint(Some(" 1 "), host), on);
            assert_eq!(fingerprint(Some("off"), host), off);
            assert_eq!(fingerprint(Some("junk"), host), off);
        }
        // a Metal (native 16-bit) host unset meets explicit `1`, as unset did before
        assert_eq!(fingerprint(None, true), fingerprint(Some("1"), false));
    }

    #[test]
    fn const_window_bounded_hashes_its_effective_value() {
        let fingerprint = |windows: Option<&str>, set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, &[CONST_WINDOW_BOUNDED], |name| match name {
                CONST_WINDOW => windows.map(Into::into),
                CONST_WINDOW_BOUNDED => set.map(Into::into),
                _ => None,
            });
            hash.finalize()
        };
        assert!(TRANSLATION_SWITCHES.contains(&CONST_WINDOW_BOUNDED));
        assert!(TRANSLATION_SWITCHES.contains(&CONST_WINDOW));
        let off = fingerprint(Some("1"), None);
        let on = fingerprint(Some("1"), Some("1"));
        assert_ne!(on, off);
        // spellings of off share entries, with the windows on
        assert_eq!(fingerprint(Some("1"), Some("0")), off);
        assert_eq!(fingerprint(Some("1"), Some("")), off);
        assert_eq!(fingerprint(Some("1"), Some("on")), off);
        // and spellings of on (windows on by default when unset or `1`)
        assert_eq!(fingerprint(Some(" 1 "), Some(" 1 ")), on);
        assert_eq!(fingerprint(None, Some("1")), on);
        assert_eq!(fingerprint(None, None), off);
        // with the windows off (`0`) or shadow the variable does nothing
        for windows in [Some("0"), Some("shadow")] {
            for set in [None, Some("0"), Some("1"), Some(" 1 ")] {
                assert_eq!(fingerprint(windows, set), off, "{windows:?} {set:?}");
            }
        }
    }

    #[test]
    fn a_default_on_switch_hashes_unset_empty_and_its_default_alike() {
        let fingerprint = |name: &str, set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, &[name], |_| set.map(Into::into));
            hash.finalize()
        };
        for (name, default) in SWITCH_DEFAULTS {
            let unset = fingerprint(name, None);
            assert_eq!(fingerprint(name, Some("")), unset, "{name} empty");
            assert_eq!(fingerprint(name, Some(default)), unset, "{name}={default}");
            assert_ne!(fingerprint(name, Some("0")), unset, "{name}=0");
        }
    }

    /// Wave 8: the ABBA-proven Wave 7 shader switches are on by default. Unset hashes as the
    /// new default spelling (seeds made either way serve both), and each explicit opt-out
    /// (`0`, or the value before Wave 8) keys apart from it.
    #[test]
    fn wave8_shader_defaults_hash_as_their_values_and_opt_outs_key_apart() {
        let fingerprint = |name: &str, set: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| {
                set.filter(|_| n == name).map(Into::into)
            });
            hash.finalize()
        };
        for (name, default, opt_outs) in [
            ("VICTORY_FLOAT_LEAN", "3", &["0", "1", "2"][..]),
            ("VICTORY_SHADER_EXEC_SSA_V2", "1", &["0", "off"][..]),
            ("VICTORY_SHADER_REMAT", "1", &["0", "false"][..]),
            ("VICTORY_SHADER_REMAT_CAP", "256", &["64", "0"][..]),
            ("VICTORY_SHADER_FP_ZERO_TEST", "1", &["0"][..]),
            ("VICTORY_SHADER_CONST_WINDOW", "1", &["0", "shadow"][..]),
            ("VICTORY_SHADER_VEC_RAW_LOAD", "1", &["0"][..]),
            ("VICTORY_SHADER_SINK_D_LOADS", "1", &["0"][..]),
            ("VICTORY_WAVE64_SLOT_DIET", "all", &["0", "load"][..]),
            ("VICTORY_WAVE64_PAIRED_COST", "2", &["0", "1"][..]),
        ] {
            assert!(TRANSLATION_SWITCHES.contains(&name), "{name} is hashed");
            let listed = SWITCH_DEFAULTS.iter().find(|(n, _)| *n == name).map(|(_, v)| *v);
            assert_eq!(listed, Some(default), "{name}");
            let unset = fingerprint(name, None);
            assert_eq!(fingerprint(name, Some(default)), unset, "{name}={default}");
            assert_eq!(fingerprint(name, Some("")), unset, "{name} empty");
            for off in opt_outs {
                assert_ne!(fingerprint(name, Some(*off)), unset, "{name}={off}");
            }
        }
    }

    /// RT_DYNAMIC_FLAGS (Wave 12 W12-47) is hashed, off unless exactly `1`: unset, empty, `0`
    /// and other values share the entries of a translator without run-time ray flags.
    #[test]
    fn rt_dynamic_flags_key_their_own_translations() {
        assert!(TRANSLATION_SWITCHES.contains(&RT_DYNAMIC_FLAGS));
        assert!(SWITCH_DEFAULTS.iter().all(|(n, _)| *n != RT_DYNAMIC_FLAGS), "off by default");
        let fingerprint = |value: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
                if name == RT_DYNAMIC_FLAGS { value.map(Into::into) } else { None }
            });
            hash.finalize()
        };
        let off = fingerprint(None);
        for same in ["", "0", " 1 ", "on", "true", "2"] {
            assert_eq!(fingerprint(Some(same)), off, "{same:?}");
        }
        assert_ne!(fingerprint(Some("1")), off);
    }

    /// The RT M2 switches are hashed, each off but for its one value (`1`, `opaque`): unset,
    /// empty and every other value share the entries of a translator without them, and the two
    /// key apart.
    #[test]
    fn rt_m2_switches_key_their_own_translations() {
        let fingerprint = |name: &str, value: Option<&str>| {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |n| if n == name { value.map(Into::into) } else { None });
            hash.finalize()
        };
        let off = fingerprint(RT_M2_PROVE_V2, None);
        for (name, on, same) in [
            (RT_M2_PROVE_V2, "1", &["", "0", " 1 ", "on", "true", "opaque"][..]),
            (RT_M2_FORCE, "opaque", &["", "0", "1", "Opaque", " opaque"][..]),
            (RT_FIRST_HIT, "1", &["", "0", " 1 ", "on", "true", "opaque"][..]),
        ] {
            assert!(TRANSLATION_SWITCHES.contains(&name), "{name}");
            assert!(SWITCH_DEFAULTS.iter().all(|(n, _)| *n != name), "{name} off by default");
            assert_eq!(fingerprint(name, None), off, "{name}");
            for v in same {
                assert_eq!(fingerprint(name, Some(v)), off, "{name}={v:?}");
            }
            assert_ne!(fingerprint(name, Some(on)), off, "{name}={on}");
        }
        assert_ne!(fingerprint(RT_M2_PROVE_V2, Some("1")), fingerprint(RT_M2_FORCE, Some("opaque")));
        assert_ne!(fingerprint(RT_M2_PROVE_V2, Some("1")), fingerprint(RT_FIRST_HIT, Some("1")));
    }

    #[test]
    fn rt_root_and_lift_mode_survive_cold_and_warm_cache_reads() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        for mode in [None, Some("1"), Some("slim")] {
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| {
                if name == "VICTORY_RT_LIFT" { mode.map(Into::into) } else { None }
            });
            let key = hash.finalize();
            let mut expected = shader();
            if mode.is_some() {
                expected.user_data[0].root = RootType::Other(victory_shader::emit::USER_RT_BASE);
            }
            let read = |translate| cached(&cache, key.as_bytes(), b"RT shader", PixelVariant::default(), translate);
            let translated = AtomicU64::new(0);
            let translate = |_: &[u8]| {
                translated.fetch_add(1, Ordering::Relaxed);
                Ok(expected.clone())
            };
            assert_eq!(read(translate), Ok(expected.clone()));
            assert_eq!(read(translate), Ok(expected));
            assert_eq!(translated.load(Ordering::Relaxed), 1, "{mode:?}");
        }
    }

    #[test]
    fn selected_shader_keeps_its_own_translations_and_untranslated_keys() {
        use victory_shader::emit::PairedChoice;

        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let base = [7; 32];
        let mut selected = [0; 32];
        selected[..4].copy_from_slice(b"DXBC");
        selected[4..20].copy_from_slice(&[1; 16]);
        selected[20..24].copy_from_slice(&1u32.to_le_bytes());
        selected[24..28].copy_from_slice(&32u32.to_le_bytes());
        let mut other = selected;
        other[4] = 2;
        let prefer_wide = |digest: &[u8; 16]| (*digest == [1; 16]).then_some(PairedChoice::Wide);
        let prefer_explicit = |digest: &[u8; 16]| (*digest == [1; 16]).then_some(PairedChoice::Explicit);
        let wide_build = build_for(&base, &selected, prefer_wide);
        let explicit_build = build_for(&base, &selected, prefer_explicit);
        assert_ne!(wide_build, base);
        assert_ne!(explicit_build, base);
        assert_ne!(explicit_build, wide_build);
        assert_eq!(build_for(&base, &other, prefer_wide), base);
        assert_eq!(build_for(&base, &other, prefer_explicit), base);
        assert_eq!(build_for(&base, &selected, |_| None), base);
        assert_eq!(build_for(&base, &selected[..20], prefer_explicit), base);
        let mut malformed = selected;
        malformed[0] = b'X';
        assert_eq!(build_for(&base, &malformed, prefer_explicit), base);
        assert_ne!(build_for(&[8; 32], &selected, prefer_wide), wide_build);
        assert_ne!(build_for(&[8; 32], &selected, prefer_explicit), explicit_build);
        assert_ne!(untranslated_key_for(&base, &selected), untranslated_key_for(&wide_build, &selected));
        assert_ne!(untranslated_key_for(&base, &selected), untranslated_key_for(&explicit_build, &selected));
        assert_ne!(untranslated_key_for(&wide_build, &selected), untranslated_key_for(&explicit_build, &selected));
        assert_eq!(untranslated_key_for(&base, &other), untranslated_key_for(&build_for(&base, &other, prefer_explicit), &other));

        // Warming a wide-only entry then adding its digest to PAIRED_DIGESTS
        // (Explicit) must miss the wide entry and translate again.
        let normal = shader();
        let mut wide_shader = normal.clone();
        wide_shader.dxil.push(1);
        let mut explicit_shader = normal.clone();
        explicit_shader.dxil.push(2);
        let variant = PixelVariant::default();
        let runs = AtomicU64::new(0);
        assert_eq!(cached(&cache, &base, &selected, variant, |_| Ok(normal.clone())), Ok(normal.clone()));
        assert_eq!(
            cached(&cache, &wide_build, &selected, variant, |_| {
                runs.fetch_add(1, Ordering::Relaxed);
                Ok(wide_shader.clone())
            }),
            Ok(wide_shader.clone()),
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert_eq!(
            cached(&cache, &explicit_build, &selected, variant, |_| {
                runs.fetch_add(1, Ordering::Relaxed);
                Ok(explicit_shader.clone())
            }),
            Ok(explicit_shader.clone()),
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2, "wide -> explicit must retranslate");
        assert_eq!(cached(&cache, &base, &selected, variant, |_| panic!("normal cache miss")), Ok(normal));
        assert_eq!(cached(&cache, &wide_build, &selected, variant, |_| panic!("wide cache miss")), Ok(wide_shader));
        assert_eq!(cached(&cache, &explicit_build, &selected, variant, |_| panic!("explicit cache miss")), Ok(explicit_shader));
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        let variant = PixelVariant::default();
        assert_eq!(cached(&cache, &build, container, variant, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, variant, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, variant, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, variant, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, variant, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", variant, fail).is_err());
    }

    #[test]
    fn cache_keeps_float_uint_and_rectangle_variants_separate() {
        use victory_pipeline::CacheKey;

        let container = b"one pixel shader container";
        let variants = [
            PixelVariant::default(),
            PixelVariant { integer_targets: 1, rectangle: false, quad_mask: false },
            PixelVariant { integer_targets: 2, rectangle: false, quad_mask: false },
            PixelVariant { integer_targets: 1, rectangle: true, quad_mask: false },
            PixelVariant { integer_targets: 1, rectangle: false, quad_mask: true },
        ];
        let keys: std::collections::HashSet<_> = variants
            .into_iter()
            .map(|variant| {
                let converter = Translate {
                    translate: |bytes: &[u8]| {
                        assert_eq!(bytes, container);
                        (Ok(shader()), true)
                    },
                    made: OnceLock::new(),
                };
                let input = cache_input(&[7; 32], variant, container);
                assert_eq!(converter.convert(&input).unwrap(), encode(&shader()));
                CacheKey::new(&converter, &input)
            })
            .collect();
        assert_eq!(keys.len(), variants.len());
    }

    /// A translation the budget degraded (b538852f58c99307 under a load
    /// spike) never becomes the full-quality entry: under a budget it is kept
    /// apart and read back while no full-quality entry exists; without one it
    /// is never read, the full translation is made and stored, and wins under
    /// a budget from then on.
    #[test]
    fn a_degraded_translation_never_poisons_the_full_quality_entry() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a runaway container".as_slice();
        let variant = PixelVariant::default();
        let full = shader();
        let mut degraded = shader();
        degraded.dxil.extend_from_slice(b" unoptimised");
        let runs = AtomicU64::new(0);
        let degrade = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            (Ok(degraded.clone()), false)
        };
        let translate_in_full = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            (Ok(full.clone()), true)
        };
        let full_entry = cache.path_for(&CacheKey::new(&Keep(Vec::new()), &cache_input(&build, variant, container)));

        // Under a budget: degraded, kept apart, then read back without translating.
        assert_eq!(cached_kept(&cache, &build, container, variant, true, degrade), Ok(degraded.clone()));
        assert!(!full_entry.exists(), "a degraded translation is not the full-quality entry");
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert_eq!(cached_kept(&cache, &build, container, variant, true, |_| panic!("cached")), Ok(degraded.clone()));

        // Without a budget it is never read: the program translates in full and is stored.
        assert_eq!(cached_kept(&cache, &build, container, variant, false, translate_in_full), Ok(full.clone()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        assert!(full_entry.exists());

        // From then on the full-quality entry wins, under a budget too.
        assert_eq!(cached_kept(&cache, &build, container, variant, true, |_| panic!("cached")), Ok(full.clone()));
        assert_eq!(cached_kept(&cache, &build, container, variant, false, |_| panic!("cached")), Ok(full));
    }

    /// The offline warm (no budget) that hits a cap (`MAX_INSTS`,
    /// `MAX_ALLOC_BYTES`) keeps the degraded translation under the degraded
    /// key: a budgeted run reads it instead of translating again, while a
    /// later warm still tries the full translation.
    #[test]
    fn an_unbudgeted_degraded_translation_is_kept_for_budgeted_runs() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a capped container".as_slice();
        let variant = PixelVariant::default();
        let mut degraded = shader();
        degraded.dxil.extend_from_slice(b" capped");
        let runs = AtomicU64::new(0);
        let degrade = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            (Ok(degraded.clone()), false)
        };
        let key = |build: &[u8; 32]| cache.path_for(&CacheKey::new(&Keep(Vec::new()), &cache_input(build, variant, container)));
        let (full_entry, degraded_entry) = (key(&build), key(&degraded_build(&build)));

        // Offline warm: degraded, stored under the degraded key only.
        assert_eq!(cached_kept(&cache, &build, container, variant, false, degrade), Ok(degraded.clone()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert!(!full_entry.exists(), "a degraded translation is not the full-quality entry");
        assert_eq!(crate::read_file(&degraded_entry).ok().and_then(|b| decode(&b)), Some(degraded.clone()));

        // A budgeted run reads it without translating.
        assert_eq!(cached_kept(&cache, &build, container, variant, true, |_| panic!("cached")), Ok(degraded.clone()));

        // A later warm does not stop at it: it tries the full translation again.
        assert_eq!(cached_kept(&cache, &build, container, variant, false, degrade), Ok(degraded));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn an_unwritable_cache_keeps_the_translation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cache");
        let cache = Cache::open(&path).unwrap();
        std::fs::remove_dir(&path).unwrap();
        std::fs::write(&path, b"file in place of cache directory").unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached(&cache, &[7; 32], b"a container", PixelVariant::default(), translate),
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }
}
