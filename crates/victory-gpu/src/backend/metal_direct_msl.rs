//! Direct MSL compute pipelines (M4 D1/D2, `VICTORY_SHADER_DIRECT_MSL=1`, off by default):
//! a title compute program's translated module printed as MSL ([`victory_shader::msl`])
//! and compiled by Metal from source, instead of its DXIL through Metal Shader Converter.
//!
//! The MSC conversion still runs first and stays the fallback. It gives the
//! top-level layout and the threadgroup the kernel must match, and its `Converted`
//! is what the dispatch binds by. A program the printer refuses, a source Metal does
//! not compile, or a threadgroup that differs keeps MSC's pipeline. With the switch off
//! nothing here runs: no translation, no source, no cache key changes.
//!
//! A program's printer answer (source or refusal) is kept on disk as a `.vmsl` entry
//! ([`super::metal_direct_msl_cache`]), so a warm boot neither translates the container
//! again nor prints it; its pipeline is collected in the direct MSL compute binary archive
//! (`compute-pso-dmsl-v2[-flags]-N.metallib`, apart from MSC's `compute-pso` shards), so a warm
//! boot takes the machine code from there. An optional sibling `.dmsl.metallib` supplies
//! the library for archive lookup without invoking `newLibraryWithSource` again.
//! `victory.exe warm --metal` with the switch on writes the same entries and archive shards
//! offline. `VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY=1` runs pure CPU DXIL + MSC + direct MSL
//! `.vmsl` emission (including compute shaders and graphics/manifest variants) without opening
//! a Metal device, loading binary archives, or compiling Metal PSOs, so the emitted `.vmsl`
//! sources can be compiled to `.dmsl.metallib` offline first.
//!
//! **AIR and source pipelines.** A library Metal compiles from source and the `.dmsl.metallib`
//! of the same source are different AIR, so an archive entry made from one is never a hit for
//! the other. A direct compute pipeline built from a `.dmsl.metallib` goes to archive files of
//! its own (`-air` stems, `metal.rs` `ArchiveKind::direct_compute`), so the two never share a
//! file. Direct fragments share the render and mesh archives with the MSC pipelines of their
//! process, all of them in `-dps` files ([`fragment_archive_suffix`]) whenever
//! `VICTORY_SHADER_DIRECT_MSL_PS=1`, so a run without the switch never reads them; a pipeline
//! whose fragment came from its `.dmsl.metallib` goes to `-dps…-air` files of its own
//! (`metal.rs` `ArchiveKind::RenderAir`/`MeshAir`), under a key apart ([`air_apart`]) too, so a
//! source-built `-dps` shard never takes its generation slots. When `.dmsl.metallib` libraries
//! load but the `-air` archives give none of their pipelines ([`air_archive_gap`], counted
//! apart from source pipelines' hits), a run warns once: the archive predates the libraries and
//! needs the warm pass after `scripts/macos/compile_dmsl_air.py`.
//!
//! Math mode: the source asks for safe math by `#pragma METAL fp math_mode(safe)`, an MSL 3.2
//! pragma. `newLibraryWithSource` in `victorymetal` compiles with MSL 3.2 on macOS 15 and
//! later (3.1 before, which ignores the pragma and compiles fast), and the offline
//! `.dmsl.metallib` with `-std=metal3.2`. A safe source is an `#error` before MSL 3.2
//! ([`msl::SAFE_NEEDS_MSL_3_2`]), so on an older OS it never compiles and the program keeps
//! MSC's pipeline. The direct archive keys ([`cache::pso_key`]) are `v2`: no pipeline
//! compiled from a 3.1 library is taken from an archive.
//! `VICTORY_SHADER_NATIVE_FCMP=1` disables direct compute and fragment MSL (use MSC with
//! `VICTORY_MSC_COMPAT_FLAGS=0x20d`) unless `VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP=1` (off by
//! default) keeps it, and then only in [`MathMode::Safe`] ([`direct_msl_allowed`]): a safe
//! source compiles only under MSL 3.2, where `<`, `<=`, `==` and the printer's negations are
//! IEEE compares and its NaN tests read bits, so each native `v_cmp` keeps its NaN answer
//! (`scripts/formal/direct_msl_native_fcmp.py`). Fast math assumes no NaN, so the
//! switch never keeps direct MSL with `VICTORY_SHADER_DIRECT_MSL_FAST_MATH=1`. When it keeps
//! direct MSL ([`native_fcmp_keyed`]), the `.vmsl` keys and both direct archive keys are
//! taken apart ([`native_fcmp_apart`]), so no entry is shared with a run without native
//! compares, even for a program whose DXIL is the same in both. Off, every key is unchanged.
//!
//! `VICTORY_SHADER_DIRECT_MSL_FAST_MATH=1` (off by default, read only with the switch above
//! on) prints the sources with `math_mode(fast)` and `contract(on)` instead
//! ([`msl::MathMode::Fast`], not exact). The mode is hashed into the `.vmsl` key and the
//! direct archive key ([`cache::pso_key`]), so safe and fast entries never share one.
//!
//! `VICTORY_SHADER_DIRECT_MSL_U32_ADDR=1` (off by default) prints buffer offsets as `uint`
//! with overflow-checked bounds instead of `ulong` ([`msl::Addr::U32`]). It is folded into the
//! printer version of the `.vmsl` key ([`source_version`]), so the two forms never share an
//! entry (nor its `.dmsl.metallib`).
//!
//! `VICTORY_SHADER_RT_OPT=1` (off by default, read only with the switch above on) prints a
//! lifted ray traversal's DXIL ray query (`VICTORY_RT_LIFT`) as a Metal `intersection_query`
//! with the `intersection_params` of its constant ray flags ([`msl::rays`]); off, every such
//! program is refused at `allocateRayQuery` and keeps MSC's pipeline. It is folded into the
//! `.vmsl` key like the addressing ([`source_version`]).
//!
//! `VICTORY_SHADER_DIRECT_MSL_CS=1` (off by default, read only with the switch above on), with
//! an optional allow-list `VICTORY_SHADER_DIRECT_MSL_CS_HASHES`, prints a kernel's 64-bit
//! integers built from 32-bit halves by those halves ([`cs_narrow`]). Its own `.vmsl` keys,
//! `-n64` direct archive shards and PSO failure fingerprint keep warm caches apart.
//!
//! `VICTORY_SHADER_DIRECT_MSL_LEAN=1` (or `on`; off by default, read only with direct compute or
//! direct fragments on) prints both in the printer's lean form ([`lean_stages`],
//! [`lean`]): values declared in the scope they are live in, constant buffer reads without
//! branches, one bounds branch per device vector read. Its `.vmsl` keys, archive keys, `-lean`
//! archive files and PSO failure fingerprint are apart.
//!
//! `VICTORY_SHADER_DMSL_FAST_BOUNDS=1` (or `on`; off by default, read only with direct compute or
//! direct fragments on) reads constant buffer rows in both with one whole-row test and one load
//! ([`fast_bounds_stages`], [`fast_bounds`]). Its `.vmsl` keys, archive keys, `-fb` archive files
//! and PSO failure fingerprint are apart.
//!
//! `VICTORY_SHADER_DIRECT_MSL=rt_only` ([`Mode::RtOnly`]) with `VICTORY_SHADER_RT_OPT=1` takes
//! only the compute programs with a lifted ray query ([`wants`]); every other one keeps MSC's
//! pipeline without a `.vmsl` lookup, print or compile. A program taken is keyed, printed and
//! archived exactly as under `1` (the same `.vmsl` key and `-rtopt2` direct stem). Its PSO
//! failures are recorded apart ([`hash_rt_only`]): a program `rt_only` leaves on MSC must never
//! stop `1` from trying direct MSL. Without `VICTORY_SHADER_RT_OPT=1`, `rt_only` is off.
//!
//! **Source size.** Kernels are printed up to [`msl::MAX_OFFLINE_SOURCE_BYTES`] and kept so,
//! but a run compiles one past [`msl::LIVE_SOURCE_BYTES`] only from its precompiled
//! `.dmsl.metallib`; without one (or when it does not load) it keeps MSC's pipeline: Metal
//! never compiles such a source itself ([`live_compile`]). Offline warming with
//! `VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY=1` takes every source, for the offline compile.
//!
//! Each program refused (by the printer, the size gate, or a reprint that never finished as
//! its DXIL) is logged once at `INFO` with its hash, DXIL size, `.vmsl` key and reason.
//!
//! **Pixel programs** (`VICTORY_SHADER_DIRECT_MSL_PS=1`, off by default, independent of the
//! compute switch): a vertex/pixel or mesh/pixel pipeline takes the pixel program as a
//! direct MSL `fragment` function ([`victory_shader::msl::Fragment`]) beside MSC's vertex or
//! mesh function, where the program prints and its varyings link with the producer's
//! outputs by Metal's `user(...)` names at the same types ([`fragment_source`]). MSC's
//! fragment is still converted first (the top-level layout and the binding reflection come
//! from it) and stays the fallback: a refusal, a producer whose outputs do not match, a
//! source Metal does not compile or a pipeline Metal refuses keeps the MSC pair. Not taken:
//! dual-source blending, rectangle and masked variants, per-vertex attribute linkage, and
//! compacted mesh/pixel pairs (their fragment DXIL is not the standalone translation, so
//! the reprint finds no module of that DXIL) unless `VICTORY_SHADER_DIRECT_MSL_PS_COMPACT=1`
//! reprints the pair ([`ps_forms`]). A pixel program's printed fragment (source and
//! the varyings it reads, before linkage) or its refusal is kept on disk as a `.vmsl` entry
//! of its own ([`super::metal_direct_msl_fragment_cache`]), per variant, layout and math
//! mode; `victory.exe warm --metal` with the pixel switch on writes the default variant's
//! ([`warm_fragment`]), so a run neither translates the container again nor prints it. Only
//! the printer's own refusal of a reprint that ended as the pipeline's DXIL is kept: one that
//! ended as another DXIL (a degraded retry under a budget, a compacted pair), failed or was
//! cancelled is not, so a later run prints again. Fragments take the same
//! [`math_mode`] as compute, so `VICTORY_SHADER_DIRECT_MSL_FAST_MATH=1` makes them fast too;
//! the fragment `.vmsl` key and their pipelines' key in the render and mesh archives
//! ([`super::metal_direct_msl_cache::fragment_pso_key`]) both hash the mode.
//!
//! Console wave64 pixel programs are asked for only under `VICTORY_SHADER_DIRECT_MSL_PS_WAVE64=1`
//! (off by default, read only with the pixel switch on, [`fragment_wave64`]); the printer then
//! prints one that has no op whose result depends on the wave's width and refuses the rest
//! (`msl::Fragment`). With `VICTORY_SHADER_DIRECT_MSL_PS_WF=1` too, a first-lane read of a value
//! the same in every lane does not count as such an op; that form and
//! `VICTORY_SHADER_DIRECT_MSL_PS_COMPACT=1` (compacted mesh/pixel pairs) are in
//! [`ps_forms`], with the keys they take apart. The console wave size is in the fragment key, so a wave64 program and a
//! wave32 one of the same DXIL never share an entry; the switch itself changes no answer
//! (only whether a wave64 program is asked), so it is not. Like a compute entry, a fragment
//! entry may have an offline-compiled sibling `.dmsl.metallib` under its key
//! (`scripts/macos/compile_dmsl_air.py`): the pipeline then takes its library from that
//! ([`fragment_library`]) and Metal compiles no source.
//!
//! `[vm-direct-msl-ps]` counts, besides entries and pipelines: `pipelines_total` (graphics
//! pipelines with a pixel program), `skipped_variant` (of those, a dual-source, masked,
//! rectangle, compacted mesh/pixel (without `VICTORY_SHADER_DIRECT_MSL_PS_COMPACT=1`) or
//! triangle-attribute pipeline, never asked),
//! `skipped_wave64` (a wave64 program not asked, the wave64 switch off) and `air_hits`
//! (fragment libraries taken from a `.dmsl.metallib`).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use victory_metal::ComputePipeline;
use victory_metal::msc::Converted;
use victory_metal::render::RenderPipeline;
use victory_shader::emit::{self, HostShader};
use victory_shader::msl::{self, Binding, Location, MathMode};

use super::metal::{RootSlot, root_layout};
use super::metal_direct_msl_cache::{self as cache, Entry, Event, Stats};
use super::metal_direct_msl_entry::{self as entry, source_version};
pub(super) use super::metal_direct_msl_mode::hash_rt_only;
use super::metal_direct_msl_mode::{Mode, asks, compute_on, has_ray_query, mode_for};
use super::metal_direct_msl_fragment_cache as fragment_cache;
pub(super) use super::metal_direct_msl_ps_forms as ps_forms;
pub(super) use super::metal_direct_msl_lean as lean;
pub(super) use super::metal_direct_msl_agx_fp16_sat as agx_fp16_sat;
pub(super) use super::metal_direct_msl_fast_bounds as fast_bounds;
pub(super) use super::metal_direct_msl_bounds_v2 as bounds_v2;
pub(super) use super::metal_direct_msl_bounds_v3 as bounds_v3;
pub(super) use super::metal_direct_msl_tex_read as tex_read;
pub(super) use super::metal_direct_msl_remat_v3 as remat_v3;
pub(super) use super::metal_direct_msl_typed_buf_cse as typed_buf_cse;
pub(super) use super::metal_direct_msl_agx_uniform as agx_uniform;
pub(super) use super::metal_direct_msl_agx_vec_ballot as agx_vec_ballot;
pub(super) use super::metal_direct_msl_ps_opt as ps_opt;
use crate::pipeline::Shader;
use crate::shader_cache::PixelVariant;

static STATS: Stats = Stats::new();

/// Whether the printer printed (`true`) or refused each program this process already
/// answered for, by `.vmsl` key. A program is converted more than once (prewarm, then its
/// pipeline job): it is counted once, a refusal is not read again, and a source is read
/// again from its entry (sources are not kept in memory).
static KNOWN: LazyLock<Mutex<HashMap<[u8; 32], bool>>> = LazyLock::new(Default::default);

/// Whether direct MSL `stage` runs when `requested`: always without native compares; with
/// them only when `keep_native_fcmp` (`VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP=1`) asks and the
/// sources are printed in `math`'s [`MathMode::Safe`] (IEEE compares, MSL 3.2).
fn direct_msl_allowed(requested: bool, native_fcmp: bool, keep_native_fcmp: bool, math: MathMode, stage: &str) -> bool {
    if requested && native_fcmp {
        if keep_native_fcmp && math == MathMode::Safe {
            tracing::warn!("VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP=1: direct MSL {stage} keeps native compares in safe math");
            return true;
        }
        tracing::warn!("VICTORY_SHADER_NATIVE_FCMP=1 disables direct MSL {stage}; use MSC with VICTORY_MSC_COMPAT_FLAGS=0x20d");
        return false;
    }
    requested
}

/// [`direct_msl_allowed`] for `stage` under this process's environment. The math mode is read
/// from its variable here, not by [`math_mode`], whose warning asks [`enabled`].
fn direct_msl_allowed_here(requested: bool, stage: &str) -> bool {
    let keep = std::env::var("VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP").is_ok_and(|v| v == "1");
    let math = math_mode_for(std::env::var("VICTORY_SHADER_DIRECT_MSL_FAST_MATH").ok().as_deref());
    direct_msl_allowed(requested, emit::native_fcmp(), keep, math, stage)
}

/// Whether direct MSL may run under native compares in this process
/// (`VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP=1` with `VICTORY_SHADER_NATIVE_FCMP=1`): its keys
/// are then taken apart by [`native_fcmp_apart`], as are its archive files and the PSO
/// failure fingerprint.
pub(super) fn native_fcmp_keyed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP").is_ok_and(|v| v == "1") && emit::native_fcmp()
    })
}

/// `key` unchanged when `native_fcmp` is off; otherwise a key derived from it under a tag of
/// its own, with the same shard (first byte). Applied to the printer versions of the `.vmsl`
/// keys and to the direct archive keys.
fn native_fcmp_apart(key: [u8; 32], native_fcmp: bool) -> [u8; 32] {
    if !native_fcmp {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL native fcmp v1");
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// `VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN=1` (off by default) with [`fragment_enabled`]:
/// the fragment printer runs in [`msl::with_discard_return`], so a discarding arm of a direct fragment keeps its early `return`
/// where no later lane reads its quad or SIMD group. The printed fragment differs, so its
/// `.vmsl` key, its archive key and the PSO failure fingerprint are taken apart
/// ([`discard_return_apart`]); off, every key is as before the switch.
pub(super) fn discard_return_keyed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN").ok();
        let on = fragment_enabled() && discard_return_for(value.as_deref());
        if on {
            tracing::warn!(
                "VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN=1: direct fragments return at a discard no later quad or wave read needs"
            );
        }
        on
    })
}

/// [`discard_return_keyed`] for the variable's `value`: on for `1` only.
fn discard_return_for(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `key` unchanged when `on` is off; otherwise a key derived from it under a tag of its own,
/// with the same shard (first byte), as [`native_fcmp_apart`]. Applied to the fragment printer
/// version of the `.vmsl` keys and to the direct fragment archive keys. The shard index alone
/// would not separate on from off, so the render and mesh archive stems carry `-dret`
/// (`metal.rs` `archive_kind_prefix`).
pub(super) fn discard_return_apart(key: [u8; 32], on: bool) -> [u8; 32] {
    if !on {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL fragment discard return v1");
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// Mixes [`discard_return_keyed`] into the PSO failure cache's fingerprint (`FailedPsos::open`):
/// a direct fragment failure is recorded under MSC's pair key, and the fragment differs with
/// the switch. Off, the fingerprint is as before the switch.
pub(super) fn hash_discard_return(build: &mut blake3::Hasher, on: bool) {
    if on {
        build.update(b"VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN=1");
    }
}

/// `key` unchanged for a direct fragment whose library Metal compiled from source; for one whose
/// library is an offline-compiled `.dmsl.metallib` (`from_air`), a key derived from it under a
/// tag of its own (see the module notes). It keeps the first byte, as [`native_fcmp_apart`]
/// does: that byte picks the render or mesh shard, and the pipeline job was admitted for the
/// scheduler slot of that shard (`metal.rs` `render_archive_slot`), which the archive lock
/// must match: an AIR pipeline's `-air` shard (`metal.rs` `ArchiveKind::RenderAir`) takes the
/// scheduler slot of its source shard.
pub(super) fn air_apart(key: [u8; 32], from_air: bool) -> [u8; 32] {
    if !from_air {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL AIR library pipeline v1");
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// The direct compute archive key of the program whose MSC compute key is `msc`, in `math`
/// and under native compares when `native_fcmp`.
fn pso_key_for(msc: [u8; 32], math: MathMode, native_fcmp: bool) -> [u8; 32] {
    native_fcmp_apart(cache::pso_key(msc, math), native_fcmp)
}

/// The direct fragment archive key of the MSC pair key `msc` (see [`pso_key_for`]).
fn fragment_pso_key_for(msc: [u8; 32], math: MathMode, native_fcmp: bool) -> [u8; 32] {
    native_fcmp_apart(cache::fragment_pso_key(msc, math), native_fcmp)
}

/// This process's direct compute archive key for the MSC compute key `msc`, apart when
/// kernels print lean ([`lean_stages`]), read rows with fast bounds ([`fast_bounds_stages`]),
/// or use AGX uniform-base bounds ([`agx_uniform_stages`]).
/// A pipeline from a `.dmsl.metallib` takes the same key in an archive of its own (`-air`).
/// Keys `.vmsl`/`.vmsf` and archive entries apart per active `VICTORY_SHADER_AGX_EXCHANGE_SLIM`
/// mode (W12-283), leaving `key` unchanged when off and preserving shard byte 0 (`key[0]`).
fn agx_exchange_slim_apart(key: [u8; 32], mode: Option<&str>) -> [u8; 32] {
    let Some(mode) = mode else {
        return key;
    };
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL agx_exchange_slim v1");
    hash.update(&key);
    hash.update(mode.as_bytes());
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

fn pso_key_with_eslim(msc: [u8; 32], eslim: Option<&str>) -> [u8; 32] {
    let key = lean::apart(pso_key_for(msc, math_mode(), native_fcmp_keyed()), lean_stages().compute);
    let key = fast_bounds::apart(key, fast_bounds_stages().compute);
    let key = bounds_v2::apart(key, bounds_v2_stages().compute);
    let key = bounds_v3::apart(key, bounds_v3_stages().compute);
    let key = tex_read::apart(key, tex_read_stages().compute);
    let key = remat_v3::apart(key, remat_v3_stages().compute_mode);
    let key = typed_buf_cse::apart(key, typed_buf_cse_stages().compute);
    let key = agx_uniform::apart(key, agx_uniform_stages().compute);
    let key = agx_exchange_slim_apart(key, eslim);
    let key = agx_fp16_sat::apart(key, agx_fp16_sat_stages().compute);
    agx_vec_ballot::apart(key, agx_vec_ballot_stages().compute)
}

pub(super) fn pso_key(msc: [u8; 32]) -> [u8; 32] {
    pso_key_with_eslim(msc, victory_shader::agx_exchange_slim::mode().key())
}

/// `VICTORY_SHADER_DMSL_BOUNDS_V2` (`1` or `on`, [`bounds_v2::on_for`]; off by default),
/// read only with [`enabled`] or [`fragment_enabled`] on: the stages whose direct MSL enables
/// lossless raw/root bounds collapse, single-`rem` vectors, coalescing and fragment caching.
pub(super) fn bounds_v2_stages() -> bounds_v2::BoundsV2 {
    static BOUNDS_V2: OnceLock<bounds_v2::BoundsV2> = OnceLock::new();
    *BOUNDS_V2.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DMSL_BOUNDS_V2").ok();
        let stages = bounds_v2::BoundsV2::from_values(enabled(), fragment_enabled(), value.as_deref());
        if stages != bounds_v2::BoundsV2::default() {
            tracing::warn!(
                compute = stages.compute,
                fragment = stages.fragment,
                "VICTORY_SHADER_DMSL_BOUNDS_V2=1: direct MSL enables lossless raw/root bounds collapse and fragment descriptor caching"
            );
        }
        stages
    })
}

/// `VICTORY_SHADER_DMSL_BOUNDS_V3` (`1` or `on`, [`bounds_v3::on_for`]; off by default, W12-316),
/// read only with [`enabled`] or [`fragment_enabled`] on: the stages whose direct MSL enables
/// tail-free/aligned vector helpers, generalized VRL collapse, loop-invariant range hoisting,
/// and IEEE-safe `contract(on)`.
pub(super) fn bounds_v3_stages() -> bounds_v3::BoundsV3 {
    static BOUNDS_V3: OnceLock<bounds_v3::BoundsV3> = OnceLock::new();
    *BOUNDS_V3.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DMSL_BOUNDS_V3").ok();
        let stages = bounds_v3::BoundsV3::from_values(enabled(), fragment_enabled(), value.as_deref());
        if stages != bounds_v3::BoundsV3::default() {
            tracing::warn!(
                compute = stages.compute,
                fragment = stages.fragment,
                "VICTORY_SHADER_DMSL_BOUNDS_V3=1: direct MSL enables tail-free aligned bounds, loop hoisting, and contract(on)"
            );
        }
        stages
    })
}

/// `VICTORY_SHADER_DMSL_TEX_READ_OPT` (`0`/`off` default; `hoist` = Tiers 1+2; `1`/`hw`/`on` =
/// Tiers 1+2+3, W12-255), read only with [`enabled`] or [`fragment_enabled`] on.
pub(super) fn tex_read_stages() -> tex_read::TexRead {
    static TEX_READ: OnceLock<tex_read::TexRead> = OnceLock::new();
    *TEX_READ.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DMSL_TEX_READ_OPT").ok();
        let stages = tex_read::TexRead::from_values(enabled(), fragment_enabled(), value.as_deref());
        if stages.any() {
            tracing::warn!(
                compute = ?stages.compute,
                fragment = ?stages.fragment,
                "VICTORY_SHADER_DMSL_TEX_READ_OPT active: lossless SRV texture.read optimization"
            );
        }
        stages
    })
}

/// Whether `VICTORY_SHADER_DMSL_TEX_READ_OPT` is in `Hw` mode on any active direct MSL stage.
/// Used by `metal_texture` to gate writing `VEntry.meta_hi` OOB-safety bits so `Off`/`Hoist`
/// remain a bit-for-bit no-op on GPU descriptors.
pub(crate) fn tex_read_opt_is_hw() -> bool {
    tex_read_stages().any_hw()
}

/// `VICTORY_SHADER_REMAT_V3` (`1`/`on`/`remat`/`fold`; off by default, W12-265): the direct
/// MSL stages with `REMAT_V3` active. Its `.vmsl` keys, archive keys, `-rv3` archive files and
/// PSO failure fingerprint are apart; off, every one is as before.
pub(super) fn remat_v3_stages() -> remat_v3::RematV3 {
    static REMAT_V3: OnceLock<remat_v3::RematV3> = OnceLock::new();
    *REMAT_V3.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_REMAT_V3").ok();
        let stages = remat_v3::RematV3::from_values(enabled(), fragment_enabled(), value.as_deref());
        if stages.any() {
            tracing::warn!(
                compute = ?stages.compute_mode,
                fragment = ?stages.fragment_mode,
                compute_fold = stages.compute_fold,
                fragment_fold = stages.fragment_fold,
                "VICTORY_SHADER_REMAT_V3 active for direct MSL"
            );
        }
        stages
    })
}

/// `VICTORY_SHADER_TYPED_BUF_CSE` / `VICTORY_SHADER_TYPED_BUF_V2` (`1` or `on`,
/// [`typed_buf_cse::on_for`] / `victory_shader::emit::typed_buf_v2_for`; off by default,
/// W12-266 / W12-318), read for direct compute and direct fragments: its `.vmsl` keys,
/// archive keys and `-tbc` archive files and the PSO failure fingerprint are apart; off,
/// every one is as before.
pub(super) fn typed_buf_cse_stages() -> typed_buf_cse::TypedBufCse {
    static TBC: OnceLock<typed_buf_cse::TypedBufCse> = OnceLock::new();
    *TBC.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_TYPED_BUF_CSE").ok();
        let v2 = std::env::var("VICTORY_SHADER_TYPED_BUF_V2").ok();
        let stages = typed_buf_cse::TypedBufCse::from_values(
            enabled(),
            fragment_enabled(),
            value.as_deref(),
            v2.as_deref(),
        );
        if stages != typed_buf_cse::TypedBufCse::default() {
            tracing::warn!(
                compute = stages.compute,
                fragment = stages.fragment,
                v2 = victory_shader::emit::typed_buf_v2_for(v2.as_deref()),
                "typed-buffer class-dispatch grouping and bounds CSE enabled for direct MSL"
            );
        }
        stages
    })
}

/// `VICTORY_SHADER_AGX_SPILL_UNIFORM` (`1`/`on`/`all`/`uniform`; off by default, W12-284),
/// gated on [`enabled`] / [`fragment_enabled`]: the Direct MSL stages that print with AGX
/// uniform-base bounds ([`agx_uniform`]). `spill`-only changes DXIL and leaves Direct MSL
/// keys and archive stems untouched.
pub(super) fn agx_uniform_stages() -> agx_uniform::AgxUniform {
    static STAGES: OnceLock<agx_uniform::AgxUniform> = OnceLock::new();
    *STAGES.get_or_init(|| {
        let mode = victory_shader::emit::agx_spill_uniform();
        agx_uniform::AgxUniform::from_values(enabled(), fragment_enabled(), mode)
    })
}

/// `VICTORY_SHADER_AGX_FP16_SAT_OPT` (`1`/`on`/`all`, `fp16`, `sat`; off by default),
/// read for direct compute and direct fragments ([`agx_fp16_sat`]).
pub(super) fn agx_fp16_sat_stages() -> agx_fp16_sat::AgxFp16Sat {
    static STAGES: OnceLock<agx_fp16_sat::AgxFp16Sat> = OnceLock::new();
    *STAGES.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_AGX_FP16_SAT_OPT").ok();
        let stages = agx_fp16_sat::AgxFp16Sat::from_values(enabled(), fragment_enabled(), value.as_deref());
        if stages != agx_fp16_sat::AgxFp16Sat::default() {
            tracing::warn!(
                compute = ?stages.compute,
                fragment = ?stages.fragment,
                "VICTORY_SHADER_AGX_FP16_SAT_OPT active for direct MSL"
            );
        }
        stages
    })
}

/// `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` (`1`/`on`/`all`, `vec`, `ballot`, `atomic`; off by
/// default, W12-294), read only with [`enabled`] or [`fragment_enabled`] on.
pub(super) fn agx_vec_ballot_stages() -> agx_vec_ballot::AgxVecBallotStages {
    static AGX_VEC_BALLOT: OnceLock<agx_vec_ballot::AgxVecBallotStages> = OnceLock::new();
    *AGX_VEC_BALLOT.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_AGX_VEC_BALLOT_OPT").ok();
        let stages = agx_vec_ballot::AgxVecBallotStages::from_values(
            enabled(),
            fragment_enabled(),
            value.as_deref(),
        );
        if stages.any() {
            tracing::warn!(
                compute = stages.compute.key().unwrap_or("off"),
                fragment = stages.fragment.key().unwrap_or("off"),
                "VICTORY_SHADER_AGX_VEC_BALLOT_OPT active for direct MSL"
            );
        }
        stages
    })
}

/// `VICTORY_SHADER_DMSL_FAST_BOUNDS` (`1` or `on`, [`fast_bounds::on_for`]; off by default),
/// read only with [`enabled`] or [`fragment_enabled`] on: the stages whose direct MSL reads
/// constant buffer rows with fast bounds ([`fast_bounds`]). Its `.vmsl` keys, archive keys and
/// files and the PSO failure fingerprint are apart; off, every one is as before.
pub(super) fn fast_bounds_stages() -> fast_bounds::FastBounds {
    static FAST_BOUNDS: OnceLock<fast_bounds::FastBounds> = OnceLock::new();
    *FAST_BOUNDS.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DMSL_FAST_BOUNDS").ok();
        let stages = fast_bounds::FastBounds::from_values(enabled(), fragment_enabled(), value.as_deref());
        if stages != fast_bounds::FastBounds::default() {
            fast_bounds::set_active(true);
            tracing::warn!(
                compute = stages.compute,
                fragment = stages.fragment,
                "VICTORY_SHADER_DMSL_FAST_BOUNDS=1: direct MSL reads constant buffer rows whole or 0, with no per-dword tail"
            );
        }
        stages
    })
}

/// `VICTORY_SHADER_DIRECT_MSL_LEAN` (`1` or `on`, [`lean::on_for`]; off by default), read only
/// with [`enabled`] or [`fragment_enabled`] on: the stages whose direct MSL prints lean
/// ([`lean`]). Its `.vmsl` keys, archive keys and files and the PSO failure fingerprint are
/// apart; off, every one is as before.
pub(super) fn lean_stages() -> lean::Lean {
    static LEAN: OnceLock<lean::Lean> = OnceLock::new();
    *LEAN.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DIRECT_MSL_LEAN").ok();
        let lean = lean::Lean::from_values(enabled(), fragment_enabled(), value.as_deref());
        if lean != lean::Lean::default() {
            tracing::warn!(
                compute = lean.compute,
                fragment = lean.fragment,
                "VICTORY_SHADER_DIRECT_MSL_LEAN=1: direct MSL declares values in scope, reads constant buffers without branches"
            );
        }
        lean
    })
}

/// This process's direct fragment archive key for the MSC pair key `msc`, apart under a
/// pixel form ([`fragment_forms`]), when fragments print lean ([`lean_stages`]), when fragments
/// read rows with fast bounds ([`fast_bounds_stages`]), and when the fragment's library came from
/// a `.dmsl.metallib` (`from_air`, [`air_apart`]).
/// Whether `VICTORY_SHADER_PS_OPT_V1` is active on Direct MSL fragments (W12-317).
pub(super) fn ps_opt_fragment() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = fragment_enabled() && victory_shader::emit::ps_opt_v1();
        if on {
            tracing::warn!(
                "VICTORY_SHADER_PS_OPT_V1=1: lossless pixel shader optimization (loop bounds, intra-block sink, Direct MSL PS outputs)"
            );
        }
        on
    })
}

fn fragment_pso_key_with_eslim(msc: [u8; 32], from_air: bool, eslim: Option<&str>) -> [u8; 32] {
    let key = lean::apart(
        ps_forms::apart(
            discard_return_apart(fragment_pso_key_for(msc, math_mode(), native_fcmp_keyed()), discard_return_keyed()),
            fragment_forms(),
        ),
        lean_stages().fragment,
    );
    let key = fast_bounds::apart(key, fast_bounds_stages().fragment);
    let key = bounds_v2::apart(key, bounds_v2_stages().fragment);
    let key = bounds_v3::apart(key, bounds_v3_stages().fragment);
    let key = tex_read::apart(key, tex_read_stages().fragment);
    let key = remat_v3::apart(key, remat_v3_stages().fragment_mode);
    let key = typed_buf_cse::apart(key, typed_buf_cse_stages().fragment);
    let key = agx_uniform::apart(key, agx_uniform_stages().fragment);
    let key = agx_exchange_slim_apart(key, eslim);
    let key = agx_fp16_sat::apart(key, agx_fp16_sat_stages().fragment);
    let key = agx_vec_ballot::apart(key, agx_vec_ballot_stages().fragment);
    let key = ps_opt::apart(key, ps_opt_fragment());
    air_apart(key, from_air)
}

pub(super) fn fragment_pso_key(msc: [u8; 32], from_air: bool) -> [u8; 32] {
    fragment_pso_key_with_eslim(msc, from_air, victory_shader::agx_exchange_slim::mode().key())
}

/// Programs whose refusal was logged ([`refused_once`]), by hash.
static REFUSALS_LOGGED: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);

/// This process's [`Mode`] (the variable as given, before [`enabled`] gates it).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DIRECT_MSL").ok();
        let mode = mode_for(value.as_deref());
        if mode == Mode::Off && value.as_deref().is_some_and(|v| !v.is_empty() && v != "0") {
            tracing::warn!(value, "VICTORY_SHADER_DIRECT_MSL: not 1 or rt_only; direct MSL compute stays off");
        }
        mode
    })
}

/// Whether direct compute runs as `rt_only` ([`enabled`] in [`Mode::RtOnly`]), for the PSO
/// failure fingerprint ([`hash_rt_only`]).
pub(super) fn rt_only() -> bool {
    enabled() && mode() == Mode::RtOnly
}

/// Compute programs `rt_only` left on MSC without looking for their direct MSL.
static SKIPPED_NOT_RT: AtomicU64 = AtomicU64::new(0);

/// Whether direct MSL is asked for `host`'s compute program: [`enabled`], and under
/// `rt_only` a program with a ray query. Asked before anything else of direct MSL runs, so a
/// program skipped here costs one container header read. Under `rt_only` a program asked takes
/// the same `.vmsl` key, source and archive keys as under `1` with `VICTORY_SHADER_RT_OPT=1`
/// ([`source`] does not read the mode), so the two share entries and `-rtopt2` shards.
pub(super) fn wants(host: &HostShader) -> bool {
    if !enabled() {
        return false;
    }
    let asked = asks(mode(), || has_ray_query(&host.dxil));
    if !asked {
        SKIPPED_NOT_RT.fetch_add(1, Ordering::Relaxed);
    }
    asked
}

/// `VICTORY_SHADER_DIRECT_MSL=1`, or `rt_only` with `VICTORY_SHADER_RT_OPT=1` ([`Mode`]).
/// Read here, not in the translator: it changes no translation, so it is not part of the
/// shader cache's fingerprint (nor is `VICTORY_SHADER_DIRECT_MSL_PS`, [`fragment_enabled`]).
/// `rt_only` keys every file as `1` does: the switch, [`rays`] and the archive stem read
/// this, not the mode. Only the PSO failure fingerprint tells them apart ([`rt_only`]).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = mode();
        // RT_OPT's variable, not [`rays`], whose log asks this.
        let rays = rays_for(std::env::var("VICTORY_SHADER_RT_OPT").ok().as_deref());
        if mode == Mode::RtOnly && !rays {
            tracing::warn!("VICTORY_SHADER_DIRECT_MSL=rt_only without VICTORY_SHADER_RT_OPT=1 refuses every ray query: direct MSL compute stays off");
        }
        let on = direct_msl_allowed_here(compute_on(mode, rays), "compute");
        if on {
            match mode {
                Mode::RtOnly => tracing::warn!("VICTORY_SHADER_DIRECT_MSL=rt_only: only compute programs with a ray query compile from direct MSL"),
                _ => tracing::warn!("VICTORY_SHADER_DIRECT_MSL=1: compute programs compile from direct MSL where they print"),
            }
        }
        on
    })
}

/// `VICTORY_SHADER_DIRECT_MSL_FAST_MATH=1`: [`MathMode::Fast`], else [`MathMode::Safe`], for
/// direct compute ([`enabled`]) and direct pixel programs ([`fragment_enabled`]) alike. Like
/// [`enabled`] it changes no translation, only the printed source, so the backend hashes it
/// (`.vmsl`, compute and fragment archive keys), not the shader cache's fingerprint.
pub(super) fn math_mode() -> MathMode {
    static MODE: OnceLock<MathMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DIRECT_MSL_FAST_MATH").ok();
        let mode = math_mode_for(value.as_deref());
        if mode == MathMode::Fast && (enabled() || fragment_enabled()) {
            tracing::warn!(
                "VICTORY_SHADER_DIRECT_MSL_FAST_MATH=1: direct MSL compiles with math_mode(fast) and contract(on) (not exact)"
            );
        }
        mode
    })
}

/// [`math_mode`] for the variable's `value`: fast for `1` only.
fn math_mode_for(value: Option<&str>) -> MathMode {
    if value == Some("1") { MathMode::Fast } else { MathMode::Safe }
}

/// `VICTORY_SHADER_DIRECT_MSL_U32_ADDR=1`: [`msl::Addr::U32`], else [`msl::Addr::Wide`]. Like
/// [`math_mode`] it changes only the printed source: it is in the `.vmsl` key
/// ([`source_version`]), not the shader cache's fingerprint.
pub(super) fn addressing() -> msl::Addr {
    static ADDR: OnceLock<msl::Addr> = OnceLock::new();
    *ADDR.get_or_init(|| {
        let addr = addressing_for(std::env::var("VICTORY_SHADER_DIRECT_MSL_U32_ADDR").ok().as_deref());
        if addr == msl::Addr::U32 && enabled() {
            tracing::warn!("VICTORY_SHADER_DIRECT_MSL_U32_ADDR=1: direct MSL compute addresses buffers with 32-bit offsets");
        }
        addr
    })
}

/// [`addressing`] for the variable's `value`: 32-bit for `1` only.
fn addressing_for(value: Option<&str>) -> msl::Addr {
    if value == Some("1") { msl::Addr::U32 } else { msl::Addr::Wide }
}

/// `VICTORY_SHADER_RT_OPT=1` (off by default; anything else is off): a lifted ray traversal's
/// DXIL ray query prints as a Metal `intersection_query` ([`msl::rays`]) instead of refusing
/// the program, which then kept MSC's pipeline. Like [`addressing`] it changes only the printed
/// source: it is in the `.vmsl` key ([`source_version`]).
pub(super) fn rays() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = rays_for(std::env::var("VICTORY_SHADER_RT_OPT").ok().as_deref());
        if on && enabled() {
            tracing::info!("VICTORY_SHADER_RT_OPT=1: direct MSL compute prints ray queries");
        }
        on
    })
}

/// [`rays`] for the variable's `value`: on for `1` only.
fn rays_for(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `VICTORY_SHADER_DIRECT_MSL_CS=1` (or `on`; off by default; read only with direct compute on): kernels
/// print their 64-bit integers built from 32-bit halves by those halves and their ballots as one
/// 32-lane word ([`msl::Options::narrow64`]; `scripts/formal/direct_msl_cs/check.py`). With
/// `VICTORY_SHADER_DIRECT_MSL_CS_HASHES=<hash>[,<hash>...]` (the 16-digit program hashes the
/// logs and `cs_census` print, or their prefixes) only those programs do. The switch and the list
/// are folded into the `.vmsl` key ([`narrow_apart`]), the direct archive stem
/// ([`narrow_prefix`]) and the PSO failure fingerprint ([`hash_cs_narrow`]): no entry, shard or
/// recorded failure is shared with a run without them. Off, every key is unchanged.
pub(super) fn cs_narrow() -> Option<&'static CsNarrow> {
    static ON: OnceLock<Option<CsNarrow>> = OnceLock::new();
    ON.get_or_init(|| {
        let on = cs_narrow_for(
            std::env::var("VICTORY_SHADER_DIRECT_MSL_CS").ok().as_deref(),
            std::env::var("VICTORY_SHADER_DIRECT_MSL_CS_HASHES").ok().as_deref(),
        );
        if on.is_some() && enabled() {
            tracing::warn!("VICTORY_SHADER_DIRECT_MSL_CS=1: direct MSL compute prints 64-bit integers by their 32-bit halves");
        }
        on
    })
    .as_ref()
    .filter(|_| enabled())
}

/// [`cs_narrow`]'s switch and allow-list (empty: every program).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CsNarrow {
    hashes: Vec<String>,
}

impl CsNarrow {
    /// Whether program `hash` prints narrowed: listed, or no list.
    pub(super) fn takes(&self, hash: &str) -> bool {
        self.hashes.is_empty() || self.hashes.iter().any(|h| hash.starts_with(h.as_str()))
    }

    /// What keys tell this form apart: the list as given (sorted, lower case) and the
    /// narrowing's own source ([`cache::narrow64_version`]), which no key off hashes.
    fn tag(&self) -> String {
        let version = blake3::Hash::from(*cache::narrow64_version());
        format!("direct MSL narrow64 v1 {} [{}]", version.to_hex(), self.hashes.join(","))
    }

    /// `self` if it narrows program `hash` ([`CsNarrow::takes`]).
    pub(super) fn for_program<'a>(this: Option<&'a Self>, hash: &str) -> Option<&'a Self> {
        this.filter(|n| n.takes(hash))
    }
}

/// [`cs_narrow`] for the variables' values: on for `1` or `on` (trimmed) only, as the
/// launcher's warm stamp reads it (`OFF_UNLESS_ON_LEVERS`); the list's entries trimmed, lower
/// case, sorted, empty ones dropped.
pub(super) fn cs_narrow_for(value: Option<&str>, hashes: Option<&str>) -> Option<CsNarrow> {
    if !matches!(value.map(str::trim), Some("1" | "on")) {
        return None;
    }
    let mut hashes: Vec<String> = hashes
        .unwrap_or("")
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect();
    hashes.sort();
    hashes.dedup();
    Some(CsNarrow { hashes })
}

/// `version` taken apart for [`cs_narrow`]'s form (`narrow`, its program taken); unchanged off.
fn narrow_apart(version: [u8; 32], narrow: Option<&CsNarrow>) -> [u8; 32] {
    match narrow {
        Some(n) => *blake3::keyed_hash(&version, n.tag().as_bytes()).as_bytes(),
        None => version,
    }
}

/// The direct compute archive `prefix` with `-n64` under [`cs_narrow`]; unchanged off.
pub(super) fn narrow_prefix(prefix: std::borrow::Cow<'static, str>, on: bool) -> std::borrow::Cow<'static, str> {
    if on { format!("{prefix}-n64").into() } else { prefix }
}

/// Mixes [`cs_narrow`] into the PSO failure cache's fingerprint: a failure of one form never
/// stands for the other. Off, the fingerprint is as before the switch.
pub(super) fn hash_cs_narrow(build: &mut blake3::Hasher, narrow: Option<&CsNarrow>) {
    if let Some(n) = narrow {
        build.update(n.tag().as_bytes());
    }
}

/// Mixes [`rays`] (with direct MSL on) into the PSO failure cache's fingerprint
/// (`FailedPsos::open`): a direct pipeline is recorded under MSC's key, and its source
/// differs with ray queries, so a failure of one form never stands for the other. Off,
/// the fingerprint is as before the switch.
pub(super) fn hash_rays(build: &mut blake3::Hasher, rays: bool) {
    if rays {
        build.update(b"VICTORY_SHADER_RT_OPT=1");
    }
}

/// `VICTORY_SHADER_DIRECT_MSL_PS_U32_ADDR=1` (read only with [`fragment_enabled`] on):
/// [`msl::Addr::U32`] for direct fragments, else [`msl::Addr::Wide`]. Pixel programs then
/// address buffer views with the compute printer's 32-bit offsets (one `uint` bounds test
/// and a 32-bit offset per load instead of `ulong` arithmetic, which AGX does in pairs of
/// 32-bit ops). Every dword read or written is the one the `ulong` form reads or writes
/// (`scripts/formal/direct_msl_ps_u32_addr.py`) but a constant-buffer row at or past 2^28,
/// which reads zeros as D3D does instead of row `r mod 2^28`, and bytes at or past 4 GiB of a
/// root view. As [`addressing`] it changes only the printed source: it is in the fragment
/// `.vmsl` key ([`source_version`]), which stays as it was with the switch off.
pub(super) fn fragment_addressing() -> msl::Addr {
    static ADDR: OnceLock<msl::Addr> = OnceLock::new();
    *ADDR.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DIRECT_MSL_PS_U32_ADDR").ok();
        let addr = if fragment_enabled() { addressing_for(value.as_deref()) } else { msl::Addr::Wide };
        if addr == msl::Addr::U32 {
            tracing::warn!(
                "VICTORY_SHADER_DIRECT_MSL_PS_U32_ADDR=1: direct MSL fragments address buffers with 32-bit offsets"
            );
        }
        addr
    })
}

/// `VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY=1` (offline warming): sources are emitted for an
/// offline compile, so none is held to [`msl::LIVE_SOURCE_BYTES`].
fn emit_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cache::emit_only_for(std::env::var("VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY").ok().as_deref()))
}

/// Whether a run may build a pipeline from a printed source of `len` bytes: within
/// [`msl::LIVE_SOURCE_BYTES`], or with its precompiled library at `air` (an MTLB file), or
/// when warming only emits sources (`emit_only`).
fn live_source(len: usize, air: Option<&std::path::Path>, emit_only: bool) -> bool {
    len <= msl::LIVE_SOURCE_BYTES
        || emit_only
        || air.is_some_and(|path| crate::read_file(path).is_ok_and(|bytes| whole_air(&bytes)))
}

/// Whether Metal may compile a source of `len` bytes itself (`library_from_source`): only
/// within [`msl::LIVE_SOURCE_BYTES`], whatever admitted it ([`live_source`]: a library that
/// then did not load, or `EMIT_ONLY`). A longer one is an error, so the program keeps MSC's
/// pipeline ([`made`]).
pub(super) fn live_compile(len: usize) -> victory_metal::Result<()> {
    if len <= msl::LIVE_SOURCE_BYTES {
        return Ok(());
    }
    Err(victory_metal::Error(format!(
        "direct MSL: a source of {len} bytes, past the live limit of {} bytes, without its precompiled library",
        msl::LIVE_SOURCE_BYTES
    )))
}

/// Logs program `hash`'s refusal (`why`) once per process at `INFO`, with its DXIL size and
/// `.vmsl` key (the key alone does not name the program).
fn refused_once(hash: &str, dxil_bytes: usize, key: &blake3::Hash, why: &str) {
    let first = REFUSALS_LOGGED.lock().unwrap_or_else(|e| e.into_inner()).insert(hash.to_owned());
    if first {
        let key = key.to_hex();
        tracing::info!(hash, dxil_bytes, key = &key[..32], reason = why, "direct MSL refused; MSC pipeline kept");
    }
}

/// Counts `event`, with a `[vm-direct-msl]` line now and then, and the
/// [`air_archive_gap`] warning once at least [`AIR_GAP_HITS`] libraries loaded.
pub(super) fn note(event: Event) {
    if STATS.note(event) {
        tracing::info!("{}", STATS.line());
    }
    if event == Event::AirHit {
        warn_air_archive_gap();
    }
}

/// How many `.dmsl.metallib` libraries loaded without one archive hit make [`air_archive_gap`].
const AIR_GAP_HITS: u64 = 32;

/// Set by offline warming (`victory.exe warm --metal`), which fills the archive and so has no
/// hits in it to expect.
static WARMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Marks this process as offline warming ([`WARMING`]): `warm_metal`, before any pipeline.
pub(crate) fn mark_warming() {
    WARMING.store(true, Ordering::Relaxed);
}

/// Whether a run (not a warm pass) loaded at least [`AIR_GAP_HITS`] offline-compiled libraries
/// of one kind (compute, or fragments) while the archive gave none of that kind's pipelines:
/// the archive was filled from `newLibraryWithSource` (or before the libraries), so every one
/// of them compiles cold.
fn air_archive_gap(air_hits: u64, archive_hits: u64, warming: bool) -> bool {
    !warming && air_hits >= AIR_GAP_HITS && archive_hits == 0
}

/// Which kind's [`air_archive_gap`] holds for the compute counts and the fragment counts
/// (`[air_hits, air_archive_hits]` each), compute first; `None` when neither does.
fn air_archive_gap_kind(compute: [u64; 2], fragment: [u64; 2], warming: bool) -> Option<(&'static str, [u64; 2])> {
    [("compute", compute), ("fragment", fragment)]
        .into_iter()
        .find(|&(_, [air_hits, archive_hits])| air_archive_gap(air_hits, archive_hits, warming))
}

/// Direct compute pipelines from a `.dmsl.metallib` that the `-air` archive held: the only
/// archive hits that answer [`air_archive_gap`] for compute. A hit of a pipeline compiled from
/// source (its `-dmsl` shards) says nothing of the `-air` ones, so it never counts here.
static COMPUTE_AIR_ARCHIVE_HITS: AtomicU64 = AtomicU64::new(0);

/// [`COMPUTE_AIR_ARCHIVE_HITS`] for pipelines with a direct fragment (`-dps…-air` shards).
static FRAGMENT_AIR_ARCHIVE_HITS: AtomicU64 = AtomicU64::new(0);

/// Counts in `air_archive_hits` an archive hit (`archived`) of a pipeline whose library came
/// from its `.dmsl.metallib` (`from_air`); any other pipeline leaves it as it was.
fn note_air_archive_hit(air_archive_hits: &AtomicU64, archived: bool, from_air: bool) {
    if archived && from_air {
        air_archive_hits.fetch_add(1, Ordering::Relaxed);
    }
}

/// Set by the one [`warn_air_archive_gap`] that warns.
static AIR_GAP_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Warns once per process when [`air_archive_gap`] holds now for direct compute or for direct
/// fragments. Asked at every AIR hit, not at one count, so concurrent hits never skip it; the
/// swap lets one caller through.
fn warn_air_archive_gap() {
    if AIR_GAP_WARNED.load(Ordering::Relaxed) {
        return;
    }
    let compute = [STATS.get(Event::AirHit), COMPUTE_AIR_ARCHIVE_HITS.load(Ordering::Relaxed)];
    let fragment = [PS.air_hits.load(Ordering::Relaxed), FRAGMENT_AIR_ARCHIVE_HITS.load(Ordering::Relaxed)];
    let Some((kind, [air_hits, air_archive_hits])) = air_archive_gap_kind(compute, fragment, WARMING.load(Ordering::Relaxed)) else {
        return;
    };
    if !AIR_GAP_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            kind,
            air_hits,
            air_archive_hits,
            "direct MSL: .dmsl.metallib libraries load but the archive holds none of their pipelines; \
             its shards predate compile_dmsl_air.py. Run `victory.exe warm --metal` again (the launcher's Warm) \
             so the archive is filled from the libraries"
        );
    }
}

/// The `[vm-direct-msl]` totals (at shutdown), with the switch on; `[vm-direct-msl-ps]`
/// with the pixel switch on.
pub(super) fn report() {
    if enabled() || fragment_enabled() {
        warn_air_archive_gap();
    }
    if enabled() {
        tracing::info!("{}", STATS.line());
        tracing::info!("{} dir={}", entry::STORES.line(), super::metal::msc_cache_dir().map_or_else(|| "none".into(), |d| d.display().to_string()));
        if mode() == Mode::RtOnly {
            tracing::info!("[vm-direct-msl] rt_only skipped_not_rt={}", SKIPPED_NOT_RT.load(Ordering::Relaxed));
        }
    }
    if fragment_enabled() {
        tracing::info!("{}", PS.line());
    }
}

/// The top-level layout of `host`'s root signature at the offsets MSC gave it, and the
/// static samplers' table after the root parameters when the signature has one (the
/// entry `bind_static_samplers` points at the samplers' descriptor entries).
fn layout(host: &HostShader, converted: &Converted) -> Vec<Location> {
    let slots = root_layout(host);
    let params = slots.len();
    let static_table = (!host.static_samplers.is_empty())
        .then(|| super::metal_static_samplers::table_index(&converted.top_level, params))
        .flatten()
        .and_then(|index| converted.top_level.offset_of(index))
        .map(|offset| Location { binding: Binding::StaticSamplers, offset });
    slots
        .into_iter()
        .enumerate()
        .filter_map(|(index, slot)| {
            let binding = match slot {
                RootSlot::Constants(_) => Binding::UserData,
                RootSlot::Cbv(s) => Binding::RootCbv(s),
                RootSlot::Srv(s) => Binding::RootSrv(s),
                RootSlot::Uav(s) => Binding::RootUav(s),
                RootSlot::TableSrv(s) => Binding::TableSrv(s),
                RootSlot::TableUav(s) => Binding::TableUav(s),
            };
            converted
                .top_level
                .offset_of(index)
                .map(|offset| Location { binding, offset })
        })
        .chain(static_table)
        .collect()
}

/// What printing a compute program came to.
#[derive(Debug, PartialEq, Eq)]
enum Answer {
    /// The program's own answer (a source or the printer's refusal): kept as its entry.
    Kept(Entry),
    /// No reprint finished as the pipeline's DXIL ([`msl::NOT_WRITTEN`]): says nothing about
    /// the program, so no entry keeps it and a later run prints again.
    Transient(String),
}

/// The printer's answer for `container`'s compute program translated as `dxil`: the container
/// translated again (uncounted, [`msl::kernel_for_program`]) as
/// [`crate::shader_cache::host_shader`] translates a compute program (from `native`, the
/// frontend's program, when the caller has it; no integer targets, no pixel mask) under the
/// container's settings ([`crate::pipeline::in_container_context`]: the exact wave32 loop
/// exit, LDS past the header), printed with `options`.
fn print(
    container: &[u8],
    native: Option<&victory_shader::NativeProgram>,
    dxil: &[u8],
    layout: &[Location],
    threadgroup: [u32; 3],
    math: MathMode,
    options: msl::Options,
) -> Answer {
    let made = crate::pipeline::in_container_context(container, || {
        msl::with_options(options, || msl::kernel_for_program(container, native, dxil))
    })
    .and_then(|kernel| {
        if kernel.threads != threadgroup {
            return Err(msl::Unsupported(format!(
                "threadgroup {:?}, MSC reflects {threadgroup:?}",
                kernel.threads
            )));
        }
        kernel.source(layout, math)
    });
    answer(made)
}

/// The [`Answer`] for what [`print`] made.
fn answer(made: Result<String, msl::Unsupported>) -> Answer {
    match made {
        Ok(source) => Answer::Kept(Entry::Source(source)),
        Err(why) if why.0 == msl::NOT_WRITTEN => Answer::Transient(why.to_string()),
        Err(why) => Answer::Kept(Entry::Refused(why.to_string())),
    }
}

pub(super) struct DirectSource {
    /// Its `.vmsl` key: one key, one source and one library path.
    pub(super) key: blake3::Hash,
    pub(super) source: String,
    pub(super) air_path: Option<PathBuf>,
    /// Printed narrowed ([`cs_narrow`] took this program): its pipeline goes to the `-n64`
    /// direct compute shards, every other program's to the ordinary ones.
    pub(super) narrow64: bool,
}

/// The direct MSL of the compute program in `container` (`hash`, for logs; `native`, its
/// program, when the caller has it), when the switch asks for it ([`wants`]) and it prints for exactly the DXIL
/// that `converted` came from with the same threadgroup: from its `.vmsl` entry when there is
/// one, else printed and kept there. A source past [`msl::LIVE_SOURCE_BYTES`] is kept but
/// given only with its precompiled library ([`live_source`]). The runtime ([`super::metal`])
/// and offline warming (`victory.exe warm --metal`) both come here, so a warmed entry is the
/// one a run reads.
pub(super) fn source(
    container: &[u8],
    native: Option<&victory_shader::NativeProgram>,
    hash: &str,
    host: &HostShader,
    converted: &Converted,
) -> Option<DirectSource> {
    if !wants(host) {
        return None;
    }
    let layout = layout(host, converted);
    let math = math_mode();
    let narrow = CsNarrow::for_program(cs_narrow(), hash);
    let options = msl::Options {
        addr: addressing(),
        source_limit: msl::MAX_OFFLINE_SOURCE_BYTES,
        rays: rays(),
        narrow64: narrow.is_some(),
        lean: lean_stages().compute,
        fast_bounds: fast_bounds_stages().compute,
        bounds_v2: bounds_v2_stages().compute,
        bounds_v3: bounds_v3_stages().compute,
        tex_read: tex_read_stages().compute,
        bool_fold: remat_v3_stages().compute_fold,
        typed_buf_cse: typed_buf_cse_stages().compute,
        agx_uniform: agx_uniform_stages().compute,
        agx_fp16_sat: agx_fp16_sat_stages().compute,
        agx_vec_ballot: agx_vec_ballot_stages().compute,
    };
    let version = source_version(cache::printer_version(), options.addr, options.rays);
    let version = native_fcmp_apart(narrow_apart(version, narrow), native_fcmp_keyed());
    let version = lean::apart(version, options.lean);
    let version = fast_bounds::apart(version, options.fast_bounds);
    let version = bounds_v2::apart(version, options.bounds_v2);
    let version = bounds_v3::apart(version, options.bounds_v3);
    let version = tex_read::apart(version, options.tex_read);
    let version = remat_v3::apart(version, remat_v3_stages().compute_mode);
    let version = typed_buf_cse::apart(version, options.typed_buf_cse);
    let version = agx_uniform::apart(version, options.agx_uniform);
    let version = agx_exchange_slim_apart(version, victory_shader::agx_exchange_slim::mode().key());
    let version = agx_fp16_sat::apart(version, options.agx_fp16_sat);
    let version = agx_vec_ballot::apart(version, options.agx_vec_ballot);
    let key = cache::key(&version, &host.dxil, &layout, converted.threadgroup, math);
    let dir = super::metal::msc_cache_dir();
    let path = dir.map(|dir| cache::path(dir, &key));
    let air_path = dir.map(|dir| cache::air_path(dir, &key));
    let refused = |why: &str| refused_once(hash, host.dxil.len(), &key, why);
    let direct = |source: String| {
        if !live_source(source.len(), air_path.as_deref(), emit_only()) {
            refused(&format!(
                "a source of {} bytes, past the live limit of {} bytes, and no precompiled library",
                source.len(),
                msl::LIVE_SOURCE_BYTES
            ));
            return None;
        }
        Some(DirectSource { key, source, air_path: air_path.clone(), narrow64: options.narrow64 })
    };
    // Under RT_OPT the source's value names are canonical ([`entry::canonical_names`]): the
    // same DXIL prints the same text in every process.
    let print_now = || match print(container, native, &host.dxil, &layout, converted.threadgroup, math, options) {
        Answer::Kept(entry) => Ok(entry::kept(entry, options.rays)),
        Answer::Transient(why) => Err(why),
    };
    let known = KNOWN.lock().unwrap_or_else(|e| e.into_inner()).get(key.as_bytes()).copied();
    match known {
        Some(false) => return None,
        Some(true) => {
            // Its outcome was counted before. No folder, or the entry went (or its first write
            // failed): print again and write it, so a folder that is writable now holds it.
            return match entry::load_or_print(path.as_deref(), options.rays, print_now) {
                entry::Looked::Hit(Entry::Source(source)) | entry::Looked::Printed(Entry::Source(source)) => direct(source),
                entry::Looked::Hit(Entry::Refused(_)) | entry::Looked::Printed(Entry::Refused(_)) | entry::Looked::Transient(_) => None,
            };
        }
        None => {}
    }
    let entry = match entry::load_or_print(path.as_deref(), options.rays, print_now) {
        entry::Looked::Hit(entry) => {
            note(Event::HitDisk);
            entry
        }
        entry::Looked::Printed(entry) => entry,
        entry::Looked::Transient(why) => {
            // This process only: a later run prints again.
            note(Event::FallbackUnsupported);
            refused(&why);
            KNOWN.lock().unwrap_or_else(|e| e.into_inner()).insert(*key.as_bytes(), false);
            return None;
        }
    };
    let source = match entry {
        Entry::Source(source) => Some(source),
        Entry::Refused(why) => {
            note(Event::FallbackUnsupported);
            refused(&why);
            None
        }
    };
    KNOWN.lock().unwrap_or_else(|e| e.into_inner()).insert(*key.as_bytes(), source.is_some());
    source.and_then(direct)
}

/// Counts what became of a direct pipeline ([`super::metal::PipelineCompiler`] made it from
/// the binary archive or compiled it, or Metal refused it) and gives it, if any.
pub(super) fn made(
    made: victory_metal::Result<(ComputePipeline, bool, bool)>,
    hash: &str,
) -> Option<ComputePipeline> {
    match made {
        Ok((pso, archived, from_air)) => {
            note_air_archive_hit(&COMPUTE_AIR_ARCHIVE_HITS, archived, from_air);
            note(if archived { Event::ArchiveHit } else { Event::Compiled });
            tracing::debug!(hash, archived, "direct MSL compute pipeline");
            Some(pso)
        }
        Err(error) => {
            note(Event::FallbackMetalErr);
            tracing::warn!(hash, %error, "direct MSL did not compile; MSC pipeline kept");
            None
        }
    }
}

/// `VICTORY_SHADER_DIRECT_MSL_PS=1`: pixel programs as direct MSL fragments (see the module
/// notes). Like the compute switch it changes no translation and no DXIL: it is read here,
/// not in the translator, and is not part of the shader cache's fingerprint.
pub(super) fn fragment_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_SHADER_DIRECT_MSL_PS").is_ok_and(|v| v == "1");
        let on = direct_msl_allowed_here(on, "fragments");
        if on {
            tracing::warn!(
                "VICTORY_SHADER_DIRECT_MSL_PS=1: pixel programs compile from direct MSL where they print and link"
            );
        }
        on
    })
}

/// `VICTORY_SHADER_DIRECT_MSL_PS_WAVE64=1` (off by default, read only with [`fragment_enabled`]
/// on): console wave64 pixel programs are asked for a direct fragment too, which the printer
/// gives only to one without a wave-size-dependent op. Like the pixel switch it changes no
/// translation and no printed answer.
pub(super) fn fragment_wave64() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("VICTORY_SHADER_DIRECT_MSL_PS_WAVE64").ok();
        let on = fragment_enabled() && wave64_for(value.as_deref());
        if on {
            tracing::warn!(
                "VICTORY_SHADER_DIRECT_MSL_PS_WAVE64=1: console wave64 pixel programs without wave ops compile from direct MSL"
            );
        }
        on
    })
}

/// `VICTORY_SHADER_DIRECT_MSL_PS_WF` and `VICTORY_SHADER_DIRECT_MSL_PS_COMPACT` (`1` or `on`,
/// [`ps_forms::on_for`]), read only with [`fragment_enabled`] on (the first also needs
/// [`fragment_wave64`]): see [`ps_forms`]. Off by default.
pub(super) fn fragment_forms() -> ps_forms::Forms {
    static FORMS: OnceLock<ps_forms::Forms> = OnceLock::new();
    *FORMS.get_or_init(|| {
        let forms = ps_forms::Forms::from_values(
            fragment_enabled(),
            fragment_wave64(),
            std::env::var("VICTORY_SHADER_DIRECT_MSL_PS_WF").ok().as_deref(),
            std::env::var("VICTORY_SHADER_DIRECT_MSL_PS_COMPACT").ok().as_deref(),
        );
        if forms.wave_first {
            tracing::warn!(
                "VICTORY_SHADER_DIRECT_MSL_PS_WF=1: console wave64 pixel programs whose first-lane reads read uniform values compile from direct MSL"
            );
        }
        if forms.compact {
            tracing::warn!(
                "VICTORY_SHADER_DIRECT_MSL_PS_COMPACT=1: compacted mesh/pixel pairs take direct MSL fragments"
            );
        }
        forms
    })
}

/// What the render and mesh archive stems end in for this process: `-dps` with direct
/// fragments on ([`fragment_enabled`]), then their pixel forms' tags ([`fragment_forms`]). Every
/// pipeline of a process with the switch goes there, MSC pairs too, so a direct fragment never
/// lands in a shard a run without the switch reads, and `compile_dmsl_air.py` finds the shards
/// that hold direct fragments by name. Off, nothing: every stem is as before.
pub(super) fn fragment_archive_suffix() -> String {
    fragment_archive_suffix_for(fragment_enabled(), fragment_forms())
}

/// [`fragment_archive_suffix`] with the switch `on` and pixel `forms` given.
pub(super) fn fragment_archive_suffix_for(on: bool, forms: ps_forms::Forms) -> String {
    if on { format!("-dps{}", ps_forms::archive_suffix(forms)) } else { String::new() }
}

/// [`fragment_wave64`] for the variable's `value`: on for `1` only.
fn wave64_for(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Whether a pixel program is asked for a direct fragment at all: a wave32 one always, a
/// `guest_wave64` one only with `wave64` ([`fragment_wave64`]) on.
fn asks_printer(guest_wave64: bool, wave64: bool) -> bool {
    !guest_wave64 || wave64
}

/// The `[vm-direct-msl-ps]` counters: graphics pipelines with a pixel program, those of a
/// variant never asked and wave64 programs not asked (the wave64 switch off), fragment `.vmsl`
/// entries read, programs printed or refused, pairs that did not link, libraries taken from a
/// `.dmsl.metallib`, pipelines built and pipelines (or libraries) Metal refused.
#[derive(Default)]
struct PsStats {
    pipelines: AtomicU64,
    skipped_variant: AtomicU64,
    skipped_wave64: AtomicU64,
    hits_disk: AtomicU64,
    printed: AtomicU64,
    refused: AtomicU64,
    unlinked: AtomicU64,
    air_hits: AtomicU64,
    /// Direct fragment pipelines the render or mesh archive held.
    archive_hits: AtomicU64,
    built: AtomicU64,
    metal_err: AtomicU64,
}

impl PsStats {
    const fn new() -> Self {
        Self {
            pipelines: AtomicU64::new(0),
            skipped_variant: AtomicU64::new(0),
            skipped_wave64: AtomicU64::new(0),
            hits_disk: AtomicU64::new(0),
            printed: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            unlinked: AtomicU64::new(0),
            air_hits: AtomicU64::new(0),
            archive_hits: AtomicU64::new(0),
            built: AtomicU64::new(0),
            metal_err: AtomicU64::new(0),
        }
    }

    fn all(&self) -> [&AtomicU64; 11] {
        [
            &self.pipelines,
            &self.skipped_variant,
            &self.skipped_wave64,
            &self.hits_disk,
            &self.printed,
            &self.refused,
            &self.unlinked,
            &self.air_hits,
            &self.archive_hits,
            &self.built,
            &self.metal_err,
        ]
    }

    /// Counts one, with a line for each counter's first four and every 64th event in all.
    fn bump(&self, n: &AtomicU64) {
        if self.count(n) {
            tracing::info!("{}", self.line());
        }
    }

    /// Counts one; whether a line is due.
    fn count(&self, n: &AtomicU64) -> bool {
        let before = n.fetch_add(1, Ordering::Relaxed);
        let total = self.all().iter().map(|n| n.load(Ordering::Relaxed)).sum::<u64>();
        before < 4 || total.is_multiple_of(64)
    }

    fn line(&self) -> String {
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        format!(
            "[vm-direct-msl-ps] pipelines_total={} skipped_variant={} skipped_wave64={} hits_disk={} printed={} refused={} unlinked={} air_hits={} archive_hits={} built={} fallback_metal_err={}",
            n(&self.pipelines),
            n(&self.skipped_variant),
            n(&self.skipped_wave64),
            n(&self.hits_disk),
            n(&self.printed),
            n(&self.refused),
            n(&self.unlinked),
            n(&self.air_hits),
            n(&self.archive_hits),
            n(&self.built),
            n(&self.metal_err),
        )
    }
}

static PS: PsStats = PsStats::new();

/// Counts a graphics pipeline with a pixel program (the pixel switch on) and, when it is not
/// `eligible` (dual-source blending, a masked or rectangle variant, a compacted mesh/pixel
/// pair, triangle-attribute geometry), that it takes no direct fragment. Gives `eligible`.
pub(super) fn fragment_candidate(eligible: bool) -> bool {
    PS.bump(&PS.pipelines);
    if !eligible {
        PS.bump(&PS.skipped_variant);
    }
    eligible
}

/// The printer's answers this process already has, by what they were printed from.
type Printed<T> = Mutex<HashMap<[u8; 32], Option<Arc<T>>>>;

/// The printer's answer per fragment `.vmsl` key (one pixel program, variant, top-level
/// layout, console wave size and math mode, [`fragment_cache::key`]) this process already
/// asked for. The wave size is not in the DXIL (a wave64 program and a wave32 one can
/// translate to the same DXIL), but it is in the key, so neither takes the other's answer.
static FRAGMENTS: LazyLock<Printed<Known>> = LazyLock::new(Default::default);

/// The answer printed from `from`, from `cache` or else from `print` (its answer kept).
fn printed<T>(cache: &Printed<T>, from: &[u8], print: impl FnOnce() -> Option<T>) -> Option<Arc<T>> {
    let key = *blake3::hash(from).as_bytes();
    let known = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
    if let Some(known) = known {
        return known;
    }
    let made = print().map(Arc::new);
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, made.clone());
    made
}

/// Why a pixel program has no direct fragment.
#[derive(Debug)]
enum NoFragment {
    /// The printer refused the program (or its layout): the same answer every time, so it is
    /// kept as a `.vmsl` entry.
    Refused(msl::Unsupported),
    /// The reprint did not end as the pipeline's DXIL (the translation ran past its budget,
    /// was cancelled, or failed): this time only, never kept on disk, so a later run (a warm
    /// with no deadline) prints again.
    Transient(String),
}

/// `pixel`'s program in `variant` translated again with the fragment printer on, as
/// [`crate::shader_cache::host_shader`] translates it on a cache miss (under the container's
/// settings, [`crate::pipeline::in_container_context`]).
fn print_fragment(
    container: &[u8],
    dxil: &[u8],
    variant: PixelVariant,
    addr: msl::Addr,
    pair: Option<&[u8]>,
) -> Result<msl::Fragment, NoFragment> {
    if variant.rectangle || variant.quad_mask {
        return Err(NoFragment::Refused(msl::Unsupported("a rectangle or masked pixel variant".into())));
    }
    let wave_first = fragment_forms().wave_first;
    let mut translated = None;
    let print = |translated: &mut Option<_>, reprint: &mut dyn FnMut() -> Result<Vec<u8>, victory_shader::ShaderError>| {
        msl::with_fragment_addr(addr, || msl::with_discard_return(discard_return_keyed(), || {
            msl::with_fragment_lean(lean_stages().fragment, || {
                msl::with_fragment_fast_bounds(fast_bounds_stages().fragment, || {
                    msl::with_fragment_bounds_v2(bounds_v2_stages().fragment, || {
                        msl::with_fragment_bounds_v3(bounds_v3_stages().fragment, || {
                            msl::with_fragment_tex_read(tex_read_stages().fragment, || {
                                msl::with_fragment_bool_fold(remat_v3_stages().fragment_fold, || {
                                    msl::with_fragment_typed_buf_cse(typed_buf_cse_stages().fragment, || {
                                        msl::with_fragment_agx_uniform(agx_uniform_stages().fragment, || {
                                            msl::with_fragment_agx_fp16_sat(agx_fp16_sat_stages().fragment, || {
                                                msl::with_fragment_agx_vec_ballot(agx_vec_ballot_stages().fragment, || {
                                                    msl::with_fragment_ps_opt_v1(ps_opt_fragment(), || {
                                                        msl::with_fragment_wave_first(wave_first, || msl::fragment_for(dxil, || {
                                                            *translated = Some(reprint().map(|made| made == dxil));
                                                        }))
                                                    })
                                                })
                                            })
                                        })
                                    })
                                })
                            })
                        })
                    })
                })
            })
        }))
    };
    let mask = variant.integer_targets;
    let printed = match pair {
        // A compacted pair's pixel DXIL is the pair's: translate the pair again, as
        // `shader_cache::mesh_pair` did (outside any container context).
        Some(mesh) => print(&mut translated, &mut || {
            emit::translate_mesh_pair_with_integer_targets(mesh, container, mask).map(|(_, fragment)| fragment.dxil)
        }),
        None => crate::pipeline::in_container_context(container, || {
            print(&mut translated, &mut || {
                let reprint = if mask == 0 {
                    emit::translate(container)
                } else {
                    emit::translate_pixel_with_integer_targets(container, mask)
                };
                reprint.map(|host| host.dxil)
            })
        }),
    };
    printed.map_err(|why| refusal_or_transient(why, translated))
}

/// A printer `why` is the program's own only when the reprint `translated` it to the very DXIL
/// the pipeline has (`Ok(true)`): then the printer saw that module, and sees it again next
/// time. A reprint that ended as another DXIL (`Ok(false)`: a retry under a budget took a
/// degraded form, so no module of the pipeline's DXIL was offered), failed or did not run
/// says nothing about the program.
fn refusal_or_transient(
    why: msl::Unsupported,
    translated: Option<Result<bool, victory_shader::ShaderError>>,
) -> NoFragment {
    match translated {
        Some(Ok(true)) => NoFragment::Refused(why),
        Some(Ok(false)) => NoFragment::Transient(format!("{why}: the reprint ended as another DXIL")),
        Some(Err(error)) => NoFragment::Transient(format!("{why}: the reprint failed ({error})")),
        None => NoFragment::Transient(format!("{why}: the reprint did not run")),
    }
}

/// A fragment printed before linkage, the name of its `.vmsl` entry, whether that entry holds
/// it (read from there, or written there by this process), and where its offline-compiled
/// library would be.
struct Known {
    key: blake3::Hash,
    printed: fragment_cache::Printed,
    entry: String,
    on_disk: bool,
    air_path: Option<PathBuf>,
}

/// A direct MSL fragment's source and the name of the `.vmsl` entry it came from, named in
/// the warning when Metal refuses the fragment so the source can be inspected.
pub(super) struct DirectFragment {
    pub(super) direct: DirectSource,
    pub(super) entry: String,
}

/// The direct MSL fragment, before linkage, of the pixel program in `container` (`hash`, for
/// logs) translated as `host` in `variant` and converted by MSC as `converted`, printed in
/// [`math_mode`]: from this process, else from its `.vmsl` entry, else printed and kept there
/// (a [`NoFragment::Transient`] answer is not kept). A `guest_wave64` program gets `None`
/// before any of those is read or written unless [`fragment_wave64`] is on. The runtime
/// ([`fragment_source`]) and offline warming ([`warm_fragment`]) both come here, so a warmed
/// entry is the one a run reads.
fn fragment(
    container: &[u8],
    hash: &str,
    host: &HostShader,
    converted: &Converted,
    variant: PixelVariant,
    guest_wave64: bool,
    pair: Option<&[u8]>,
) -> Option<Arc<Known>> {
    if !asks_printer(guest_wave64, fragment_wave64()) {
        return None;
    }
    let layout = layout(host, converted);
    let math = math_mode();
    let addr = fragment_addressing();
    // Pixel programs print no ray queries ([`rays`] is compute only).
    let version = discard_return_apart(
        native_fcmp_apart(source_version(fragment_cache::version(), addr, false), native_fcmp_keyed()),
        discard_return_keyed(),
    );
    let version = ps_forms::fragment_version(version, fragment_forms());
    let version = lean::apart(version, lean_stages().fragment);
    let version = fast_bounds::apart(version, fast_bounds_stages().fragment);
    let version = bounds_v2::apart(version, bounds_v2_stages().fragment);
    let version = bounds_v3::apart(version, bounds_v3_stages().fragment);
    let version = tex_read::apart(version, tex_read_stages().fragment);
    let version = remat_v3::apart(version, remat_v3_stages().fragment_mode);
    let version = typed_buf_cse::apart(version, typed_buf_cse_stages().fragment);
    let version = agx_uniform::apart(version, agx_uniform_stages().fragment);
    let version = agx_exchange_slim_apart(version, victory_shader::agx_exchange_slim::mode().key());
    let version = agx_fp16_sat::apart(version, agx_fp16_sat_stages().fragment);
    let version = agx_vec_ballot::apart(version, agx_vec_ballot_stages().fragment);
    let version = ps_opt::apart(version, ps_opt_fragment());
    let key = fragment_cache::key(&version, &host.dxil, &layout, variant, guest_wave64, math);
    printed(&FRAGMENTS, key.as_bytes(), || {
        let name = cache::name(&key);
        let dir = super::metal::msc_cache_dir();
        let path = dir.map(|dir| cache::path(dir, &key));
        let air_path = dir.map(|dir| cache::air_path(dir, &key));
        if let Some(entry) = path.as_deref().and_then(fragment_cache::load) {
            PS.bump(&PS.hits_disk);
            return known(key, entry, name, true, air_path, hash);
        }
        let made = print_fragment(container, &host.dxil, variant, addr, pair).and_then(|fragment| {
            Ok(fragment_cache::Printed {
                source: fragment.source(&layout, math).map_err(NoFragment::Refused)?,
                varyings: fragment.varyings().to_vec(),
            })
        });
        let entry = match entry_for(made) {
            Ok(entry) => entry,
            Err(why) => {
                PS.bump(&PS.refused);
                tracing::debug!(hash, "{why}; MSC fragment kept, no entry written");
                return None;
            }
        };
        if matches!(entry, fragment_cache::Entry::Source(_)) {
            PS.bump(&PS.printed);
        }
        let on_disk = match &path {
            Some(path) => match fragment_cache::store(path, &entry) {
                Ok(()) => true,
                Err(error) => {
                    tracing::debug!(hash, %error, "direct MSL fragment entry not written");
                    false
                }
            },
            None => false,
        };
        known(key, entry, name, on_disk, air_path, hash)
    })
}

/// The `.vmsl` entry that keeps a print's answer: a source or the printer's refusal. `Err`
/// (why) for a [`NoFragment::Transient`] answer, which no entry keeps.
fn entry_for(made: Result<fragment_cache::Printed, NoFragment>) -> Result<fragment_cache::Entry, String> {
    match made {
        Ok(printed) => Ok(fragment_cache::Entry::Source(printed)),
        Err(NoFragment::Refused(why)) => Ok(fragment_cache::Entry::Refused(why.to_string())),
        Err(NoFragment::Transient(why)) => Err(why),
    }
}

fn known(
    key: blake3::Hash,
    entry: fragment_cache::Entry,
    name: String,
    on_disk: bool,
    air_path: Option<PathBuf>,
    hash: &str,
) -> Option<Known> {
    match entry {
        fragment_cache::Entry::Source(printed) => Some(Known { key, printed, entry: name, on_disk, air_path }),
        fragment_cache::Entry::Refused(why) => {
            PS.bump(&PS.refused);
            tracing::debug!(hash, "{why}; MSC fragment kept");
            None
        }
    }
}

/// The direct MSL of `pixel`'s program (translated as `host` in `variant`, converted by MSC
/// as `converted`) for a pipeline whose vertex or mesh program translated as `producer`, with
/// its `.vmsl` entry's name and where its offline-compiled library would be: `None` when the
/// switch is off, a wave64 program is not asked ([`fragment_wave64`] off), the printer refuses
/// the program, or a varying it reads is not one `producer` writes at the same type. `pair` is
/// the mesh program's container when `host` is the pixel side of a compacted pair (only with
/// `VICTORY_SHADER_DIRECT_MSL_PS_COMPACT=1`, [`fragment_forms`]); `producer` is then the
/// compacted mesh program.
pub(super) fn fragment_source(
    pixel: &Shader,
    variant: PixelVariant,
    host: &HostShader,
    converted: &Converted,
    producer: &HostShader,
    pair: Option<&[u8]>,
) -> Option<DirectFragment> {
    if !fragment_enabled() {
        return None;
    }
    // A container that does not parse counts as wave64: its program stays on MSC unless the
    // wave64 switch is on (and then the printer still refuses one with a wave op).
    let guest_wave64 = pixel
        .frontend()
        .as_ref()
        .ok()
        .and_then(|f| f.program(pixel.container()).ok())
        .is_none_or(|program| program.wave64);
    if !asks_printer(guest_wave64, fragment_wave64()) {
        PS.bump(&PS.skipped_wave64);
        return None;
    }
    let fragment = fragment(pixel.container(), &pixel.hash, host, converted, variant, guest_wave64, pair)?;
    let linked = msl::producer_varyings(&producer.dxil)
        .map_err(|why| why.to_string())
        .and_then(|outputs| fragment.printed.links_with(&outputs));
    if let Err(why) = linked {
        PS.bump(&PS.unlinked);
        tracing::debug!(hash = %pixel.hash, "{why}; MSC fragment kept");
        return None;
    }
    Some(DirectFragment {
        direct: DirectSource {
            key: fragment.key,
            source: fragment.printed.source.clone(),
            air_path: fragment.air_path.clone(),
            narrow64: false,
        },
        entry: fragment.entry.clone(),
    })
}

/// Offline warming (`victory.exe warm --metal`) with the pixel switch on: the `.vmsl` entry of
/// the pixel program in `container` (`hash`, for logs) in the default variant and
/// [`math_mode`], translated as `host` and converted by MSC as `converted`, the entry a
/// pipeline of that variant reads. Whether a source is ready in that entry: read from it or
/// written to it (printed but not written, the run would print again: not ready). Never an
/// error: a refusal is kept as an entry too, and the MSC fragment is warmed either way. No
/// Metal library is compiled here (Metal keeps no source library between runs); a warmed
/// graphics pipeline takes its fragment from this entry.
pub(super) fn warm_fragment(
    container: &[u8],
    hash: &str,
    host: &HostShader,
    converted: &Converted,
    guest_wave64: bool,
) -> bool {
    fragment_enabled()
        && fragment(container, hash, host, converted, PixelVariant::default(), guest_wave64, None)
            .is_some_and(|known| known.on_disk)
}

/// Counts what became of a pipeline with a direct fragment (`hash`, from the `.vmsl` entry
/// `entry`; `archived`: the render or mesh archive held it; `from_air`: its fragment library
/// was the `.dmsl.metallib`) and gives it, if Metal made it (else the caller builds the MSC
/// pair).
pub(super) fn fragment_pso(
    made: victory_metal::Result<RenderPipeline>,
    archived: bool,
    from_air: bool,
    hash: &str,
    entry: &str,
) -> Option<RenderPipeline> {
    match made {
        Ok(pso) => {
            note_air_archive_hit(&FRAGMENT_AIR_ARCHIVE_HITS, archived, from_air);
            if archived {
                PS.bump(&PS.archive_hits);
            }
            PS.bump(&PS.built);
            Some(pso)
        }
        Err(error) => {
            PS.bump(&PS.metal_err);
            tracing::warn!(hash, vmsl = entry, %error, "direct MSL fragment did not compile or link; MSC fragment kept");
            None
        }
    }
}

/// The Metal library of a direct fragment: its offline-compiled `.dmsl.metallib` (`air_path`)
/// through `from_air` (`newLibraryWithData`) when it is a whole library and loads, counted as an
/// AIR hit; else its MSL through `from_source` (`newLibraryWithSource`). The error, counted and
/// naming the `.vmsl` entry `entry`, when Metal compiles neither (the MSC pair is built instead). The library file is never
/// removed: one that does not load is passed over, as for compute. The runtime builds it once
/// per `.vmsl` key in the process ([`super::metal::PipelineCompiler::direct_fragment_library`]),
/// so the counts are per fragment, not per pipeline. Which of the two it was is kept by `.vmsl`
/// key ([`fragment_from_air`]) for the pipeline's archive key. Under `EMIT_ONLY` no source is
/// compiled: the pipeline keeps the MSC pair until the library is compiled offline.
pub(super) fn fragment_library<T>(
    source: &DirectSource,
    hash: &str,
    entry: &str,
    from_air: impl FnOnce(&[u8]) -> victory_metal::Result<T>,
    from_source: impl FnOnce(&str) -> victory_metal::Result<T>,
) -> victory_metal::Result<T> {
    fragment_library_in(source, hash, entry, emit_only(), from_air, from_source)
}

/// [`fragment_library`] with `EMIT_ONLY` given as `emit_only`.
fn fragment_library_in<T>(
    source: &DirectSource,
    hash: &str,
    entry: &str,
    emit_only: bool,
    from_air: impl FnOnce(&[u8]) -> victory_metal::Result<T>,
    from_source: impl FnOnce(&str) -> victory_metal::Result<T>,
) -> victory_metal::Result<T> {
    let air_fragments = || AIR_FRAGMENTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bytes) = source.air_path.as_deref().and_then(air_library) {
        match from_air(&bytes) {
            Ok(library) => {
                PS.bump(&PS.air_hits);
                air_fragments().insert(*source.key.as_bytes());
                warn_air_archive_gap();
                return Ok(library);
            }
            Err(error) => tracing::debug!(hash, %error, "direct MSL fragment AIR library failed to load"),
        }
    }
    air_fragments().remove(source.key.as_bytes());
    if emit_only {
        tracing::debug!(hash, vmsl = entry, "VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY=1: no direct fragment from source; MSC fragment kept");
        return Err(victory_metal::Error("direct MSL fragment: EMIT_ONLY compiles no source".into()));
    }
    from_source(&source.source).inspect_err(|error| {
        PS.bump(&PS.metal_err);
        tracing::warn!(hash, vmsl = entry, %error, "direct MSL fragment source did not compile; MSC fragment kept");
    })
}

/// The `.vmsl` keys of the direct fragments whose library [`fragment_library`] last took from a
/// `.dmsl.metallib`.
static AIR_FRAGMENTS: LazyLock<Mutex<HashSet<[u8; 32]>>> = LazyLock::new(Default::default);

/// Whether the library of the direct fragment of `.vmsl` key `key` came from its
/// `.dmsl.metallib` ([`fragment_library`]), for [`fragment_pso_key`].
pub(super) fn fragment_from_air(key: &blake3::Hash) -> bool {
    AIR_FRAGMENTS.lock().unwrap_or_else(|e| e.into_inner()).contains(key.as_bytes())
}

/// Whether `bytes` are a whole offline-compiled library: an `MTLB` header that gives their size
/// ([`cache::has_air_header`]) and something after its 88 bytes. A header alone holds no
/// function, so it is damage, as `compile_dmsl_air.py` and the launcher read it too.
pub(super) fn whole_air(bytes: &[u8]) -> bool {
    bytes.len() > 88 && cache::has_air_header(bytes)
}

/// The bytes of the offline-compiled library at `path`, when it is there and whole (its
/// `MTLB` header gives its size).
fn air_library(path: &Path) -> Option<Vec<u8>> {
    match crate::read_file(path) {
        Ok(bytes) if whole_air(&bytes) => Some(bytes),
        Ok(_) => {
            tracing::debug!(path = %path.display(), "invalid direct MSL fragment AIR library header");
            None
        }
        Err(error) => {
            tracing::debug!(path = %path.display(), %error, "direct MSL fragment AIR library unavailable");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Answer, CsNarrow, DirectSource, Entry, MathMode, NoFragment, cs_narrow_for, hash_cs_narrow, narrow_apart,
        narrow_prefix, PixelVariant, Printed, PsStats, addressing_for, air_apart, air_archive_gap, air_archive_gap_kind,
        air_library, fragment_archive_suffix_for, fragment_from_air, fragment_library_in, ps_forms, whole_air,
        answer, asks_printer, cache, entry_for, fragment_cache, fragment_library, live_compile, live_source, made,
        discard_return_apart, discard_return_for, fragment_pso_key_for, hash_discard_return, hash_rays, math_mode_for, native_fcmp_apart, printed, pso_key_for, rays_for,
        note_air_archive_hit, refusal_or_transient, source_version, wave64_for,
    };
    use super::super::metal_direct_msl_mode::{Mode, compute_on, hash_rt_only, mode_for};
    use std::cell::Cell;
    use victory_shader::ShaderError;
    use victory_shader::msl::{self, Addr, Binding, Location, Unsupported};

    #[test]
    fn u32_addressing_is_opt_in() {
        assert_eq!(addressing_for(None), Addr::Wide);
        for off in ["", "0", "on", "true", "2", " 1", "1\n"] {
            assert_eq!(addressing_for(Some(off)), Addr::Wide, "{off:?}");
        }
        assert_eq!(addressing_for(Some("1")), Addr::U32);
    }

    /// W12-161: the fragment switch is read as the compute one (`1` only), and with it off the
    /// fragment `.vmsl` version (and so every key and `.dmsl.metallib` name) is as before.
    #[test]
    fn fragment_u32_addressing_is_opt_in_and_keyed_apart() {
        let version = *fragment_cache::version();
        assert_eq!(source_version(&version, addressing_for(None), false), version);
        assert_eq!(source_version(&version, addressing_for(Some("0")), false), version);
        let narrow = source_version(&version, addressing_for(Some("1")), false);
        assert_ne!(narrow, version);
        let layout = [Location { binding: Binding::RootSrv(255), offset: 8 }];
        let key = |v: &[u8; 32]| fragment_cache::key(v, b"dxil", &layout, PixelVariant::default(), false, MathMode::Safe);
        assert_ne!(key(&version), key(&narrow));
        assert_eq!(key(&narrow), key(&source_version(&version, Addr::U32, false)), "stable across runs");
    }

    /// The addressing is in the `.vmsl` key (and so in its `.dmsl.metallib`'s name): the two
    /// forms of one program never share an entry. The default form keeps its keys.
    #[test]
    fn u32_addressing_is_in_the_source_key() {
        let printer = [7u8; 32];
        assert_eq!(source_version(&printer, Addr::Wide, false), printer);
        let narrow = source_version(&printer, Addr::U32, false);
        assert_ne!(narrow, printer);
        assert_eq!(narrow, source_version(&printer, Addr::U32, false), "stable across runs");
        assert_ne!(source_version(&[8; 32], Addr::U32, false), narrow, "follows the printer");
        let layout = [Location { binding: Binding::UserData, offset: 0 }];
        let key = |version: &[u8; 32], math| cache::key(version, b"DXBC program", &layout, [64, 1, 1], math);
        for math in [MathMode::Safe, MathMode::Fast] {
            let (wide, narrow) = (key(&printer, math), key(&source_version(&printer, Addr::U32, false), math));
            assert_ne!(wide, narrow, "{math:?}");
            let dir = std::path::Path::new("metal");
            assert_ne!(cache::path(dir, &wide), cache::path(dir, &narrow));
            assert_ne!(cache::air_path(dir, &wide), cache::air_path(dir, &narrow));
        }
        assert_ne!(key(&narrow, MathMode::Safe), key(&narrow, MathMode::Fast));
    }

    #[test]
    fn rays_are_opt_in_and_in_the_source_key() {
        assert!(!rays_for(None));
        for off in ["", "0", "on", "true", "2", " 1", "1\n", "shadow"] {
            assert!(!rays_for(Some(off)), "{off:?}");
        }
        assert!(rays_for(Some("1")));
        let printer = [7u8; 32];
        for addr in [Addr::Wide, Addr::U32] {
            let (off, on) = (source_version(&printer, addr, false), source_version(&printer, addr, true));
            assert_ne!(off, on, "{addr:?}");
            assert_eq!(on, source_version(&printer, addr, true), "stable across runs");
        }
        assert_ne!(source_version(&printer, Addr::Wide, true), source_version(&printer, Addr::U32, true));
    }

    /// `VICTORY_SHADER_RT_OPT` unset is `0`: the same `.vmsl` key, direct compute archive
    /// (and so staging) name and PSO failure fingerprint, for any program, RT or not; `1`
    /// moves all three, even for a program whose DXIL has no ray query.
    #[test]
    fn rt_opt_unset_is_zero_and_one_moves_every_key() {
        use super::super::metal_archive_files::{archive_file_name, compute_archive_prefix};
        let printer = [7u8; 32];
        let layout = [Location { binding: Binding::UserData, offset: 0 }];
        let keys = |value: Option<&str>| {
            let rays = rays_for(value);
            let vmsl: Vec<_> = [Addr::Wide, Addr::U32]
                .into_iter()
                .flat_map(|addr| {
                    [&b"DXBC no ray query"[..], b"DXBC allocateRayQuery"].into_iter().map(move |dxil| {
                        let version = source_version(&printer, addr, rays);
                        cache::key(&version, dxil, &layout, [64, 1, 1], MathMode::Safe)
                    })
                })
                .collect();
            let archives: Vec<_> = [false, true]
                .into_iter()
                .map(|flags| archive_file_name(compute_archive_prefix(true, flags, rays), 3, true))
                .collect();
            let failures = {
                let mut build = blake3::Hasher::new();
                build.update(b"the rest of the fingerprint");
                hash_rays(&mut build, rays);
                build.finalize()
            };
            (vmsl, archives, failures)
        };
        let (unset, zero, one) = (keys(None), keys(Some("0")), keys(Some("1")));
        assert_eq!(unset, zero);
        let unhashed = {
            let mut build = blake3::Hasher::new();
            build.update(b"the rest of the fingerprint");
            build.finalize()
        };
        assert_eq!(unset.2, unhashed, "off, the failure fingerprint is as before the switch");
        assert_eq!(unset.1, ["compute-pso-dmsl-v2-3.metallib", "compute-pso-dmsl-v2-flags-3.metallib"]);
        for (off, on) in zero.0.iter().zip(&one.0) {
            assert_ne!(off, on);
            let dir = std::path::Path::new("metal");
            assert_ne!(cache::path(dir, off), cache::path(dir, on));
            assert_ne!(cache::air_path(dir, off), cache::air_path(dir, on));
        }
        for (off, on) in zero.1.iter().zip(&one.1) {
            assert_ne!(off, on);
        }
        assert_ne!(zero.2, one.2);
        // MSC's own archives never move.
        for flags in [false, true] {
            assert_eq!(compute_archive_prefix(false, flags, true), compute_archive_prefix(false, flags, false));
        }
    }

    /// A ray query program under `rt_only` + `RT_OPT=1` takes the same `.vmsl` key and direct
    /// compute archive name as under `1` + `RT_OPT=1`: neither reads the mode, only whether the
    /// switch is on and `rays`. Only the PSO failure fingerprint differs ([`hash_rt_only`]).
    /// Off and `1` keep the keys they had before `rt_only`.
    #[test]
    fn rt_only_shares_its_source_keys_with_one_under_rt_opt() {
        use super::super::metal_archive_files::{archive_file_name, compute_archive_prefix};
        let printer = [7u8; 32];
        let layout = [Location { binding: Binding::UserData, offset: 0 }];
        // As `source`, `archive_kind_prefix` and the failure fingerprint (`enabled() && rays()`) read them.
        let keys = |mode: Option<&str>, rt_opt: Option<&str>| {
            let rays = rays_for(rt_opt);
            let mode = mode_for(mode);
            let on = compute_on(mode, rays);
            let vmsl = on.then(|| {
                let version = source_version(&printer, Addr::Wide, rays);
                cache::key(&version, b"DXBC allocateRayQuery", &layout, [64, 1, 1], MathMode::Safe)
            });
            let archive = archive_file_name(compute_archive_prefix(true, false, rays), 0, true);
            let mut build = blake3::Hasher::new();
            hash_rays(&mut build, on && rays);
            hash_rt_only(&mut build, on && mode == Mode::RtOnly);
            (on, vmsl, archive, build.finalize())
        };
        let one = keys(Some("1"), Some("1"));
        let rt_only = keys(Some("rt_only"), Some("1"));
        assert!(rt_only.0);
        assert_eq!((rt_only.0, &rt_only.1, &rt_only.2), (one.0, &one.1, &one.2), "rt_only shares the `-rtopt2` entries of 1");
        assert_ne!(rt_only.3, one.3, "rt_only records PSO failures apart from 1");
        assert_eq!(one.2, "compute-pso-dmsl-v2-rtopt2-0.metallib");
        // Off and `1` without RT_OPT keep the keys they had (`source_version` unchanged).
        let plain = keys(Some("1"), None);
        assert_eq!(
            plain.1,
            Some(cache::key(&printer, b"DXBC allocateRayQuery", &layout, [64, 1, 1], MathMode::Safe))
        );
        assert_eq!(plain.2, "compute-pso-dmsl-v2-0.metallib");
        assert_eq!(plain.3, blake3::Hasher::new().finalize());
        let off = keys(None, None);
        assert_eq!((off.0, off.1), (false, None));
        assert_eq!(off.3, blake3::Hasher::new().finalize());
        // `rt_only` without RT_OPT is off: nothing keyed, no fingerprint change.
        let idle = keys(Some("rt_only"), None);
        assert_eq!((idle.0, idle.1, idle.3), (false, None, off.3));
    }

    /// Only a reprint that never finished as the DXIL is transient; a source and the
    /// printer's own refusal are kept.
    #[test]
    fn a_reprint_of_another_dxil_is_never_kept() {
        assert_eq!(answer(Ok("kernel void vm_main() {}".into())), Answer::Kept(Entry::Source("kernel void vm_main() {}".into())));
        let refused = Unsupported("cfg nesting depth".into());
        assert_eq!(answer(Err(refused.clone())), Answer::Kept(Entry::Refused(refused.to_string())));
        match answer(Err(Unsupported(msl::NOT_WRITTEN.into()))) {
            Answer::Transient(why) => assert!(why.contains(msl::NOT_WRITTEN), "{why}"),
            kept => panic!("kept: {kept:?}"),
        }
    }

    /// A run compiles a source past the live limit only from its precompiled library; offline
    /// emission takes every source.
    #[test]
    fn long_sources_need_their_library_in_a_run() {
        let dir = tempfile::tempdir().unwrap();
        let (live, long) = (msl::LIVE_SOURCE_BYTES, msl::LIVE_SOURCE_BYTES + 1);
        assert!(live_source(live, None, false));
        assert!(!live_source(long, None, false));
        assert!(live_source(long, None, true), "emit only");
        assert!(live_source(msl::MAX_OFFLINE_SOURCE_BYTES, None, true));
        let air = dir.path().join("k.dmsl.metallib");
        assert!(!live_source(long, Some(air.as_path()), false), "no file");
        let mut library = vec![0u8; 96];
        library[..4].copy_from_slice(b"MTLB");
        library[0x10..0x18].copy_from_slice(&96u64.to_le_bytes());
        std::fs::write(&air, &library[..95]).unwrap();
        assert!(!live_source(long, Some(air.as_path()), false), "a cut library");
        std::fs::write(&air, &library).unwrap();
        assert!(live_source(long, Some(air.as_path()), false));
    }

    /// A long source admitted for its library (or by `EMIT_ONLY`) is still never compiled
    /// live: when the library does not load, the compile is refused and MSC's pipeline kept.
    #[test]
    fn long_sources_never_compile_live() {
        let (live, long) = (msl::LIVE_SOURCE_BYTES, msl::LIVE_SOURCE_BYTES + 1);
        assert!(live_compile(live).is_ok());
        assert!(live_source(long, None, true), "emit only admits it");
        for len in [long, msl::MAX_OFFLINE_SOURCE_BYTES] {
            let refused = live_compile(len).unwrap_err();
            assert!(refused.0.contains(&format!("{len} bytes")), "{refused}");
            assert!(made(Err(refused), "0123456789abcdef").is_none(), "MSC's pipeline kept");
        }
    }

    #[test]
    fn native_fcmp_requires_msc_unless_kept_in_safe_math() {
        use super::direct_msl_allowed as allowed;
        for stage in ["compute", "fragments"] {
            for keep in [false, true] {
                for math in [MathMode::Safe, MathMode::Fast] {
                    assert!(allowed(true, false, keep, math, stage), "no native compares: as asked");
                    assert!(!allowed(false, false, keep, math, stage));
                    assert!(!allowed(false, true, keep, math, stage), "never turned on");
                    let kept = keep && math == MathMode::Safe;
                    assert_eq!(allowed(true, true, keep, math, stage), kept, "{keep} {math:?}");
                }
            }
        }
    }

    /// Off, native compares change no key; on, they take every direct key apart (`.vmsl`
    /// compute and fragment, compute and fragment archive), even for the same DXIL.
    #[test]
    fn native_fcmp_keys_apart_only_when_kept() {
        let dxil: &[u8] = b"integer-only DXIL, the same with and without native compares";
        let layout = [Location { binding: Binding::RootCbv(0), offset: 0 }];
        let compute = |native| {
            let version = native_fcmp_apart(source_version(cache::printer_version(), Addr::Wide, false), native);
            cache::key(&version, dxil, &layout, [64, 1, 1], MathMode::Safe)
        };
        let fragment = |native| {
            let version = native_fcmp_apart(*fragment_cache::version(), native);
            fragment_cache::key(&version, dxil, &layout, PixelVariant::default(), false, MathMode::Safe)
        };
        let base_version = source_version(cache::printer_version(), Addr::Wide, false);
        let base = cache::key(&base_version, dxil, &layout, [64, 1, 1], MathMode::Safe);
        assert_eq!(compute(false), base, "off: unchanged");
        let base_fragment =
            fragment_cache::key(fragment_cache::version(), dxil, &layout, PixelVariant::default(), false, MathMode::Safe);
        assert_eq!(fragment(false), base_fragment, "off: unchanged");
        assert_ne!(compute(true), compute(false));
        assert_ne!(fragment(true), fragment(false));
        for msc in [[0; 32], [0x5a; 32], core::array::from_fn(|i| i as u8)] {
            for math in [MathMode::Safe, MathMode::Fast] {
                let (pso, frag) = (cache::pso_key(msc, math), cache::fragment_pso_key(msc, math));
                assert_eq!(native_fcmp_apart(msc, false), msc);
                assert_eq!(pso_key_for(msc, math, false), pso, "off: unchanged");
                assert_eq!(fragment_pso_key_for(msc, math, false), frag, "off: unchanged");
                let (pso_on, frag_on) = (pso_key_for(msc, math, true), fragment_pso_key_for(msc, math, true));
                assert_ne!(pso_on, pso);
                assert_ne!(frag_on, frag);
                assert_ne!(pso_on, frag_on);
                assert_eq!((pso_on[0], frag_on[0]), (pso[0], frag[0]), "same shard");
                assert_eq!(pso_on, pso_key_for(msc, math, true), "stable");
            }
        }
    }

    /// W12-175: `VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN=1` takes the fragment `.vmsl`
    /// key, the fragment archive key and the PSO failure fingerprint apart, keeping the
    /// shard; off (or unset) each is as before. Only `1` turns it on. This checks off == unset
    /// and on != off within one build: `printer_version` hashes the `msl/` sources, so a
    /// change to the printer re-keys every fragment across builds by design. The archive
    /// file names, which the shard index alone does not separate, are checked in `metal.rs`
    /// (`discard_return_render_and_mesh_archives_are_files_of_their_own`).
    #[test]
    fn discard_return_keys_apart_only_when_on() {
        let dxil: &[u8] = b"a discarding pixel program";
        let layout = [Location { binding: Binding::RootCbv(0), offset: 0 }];
        let fragment = |on| {
            let version = discard_return_apart(*fragment_cache::version(), on);
            fragment_cache::key(&version, dxil, &layout, PixelVariant::default(), false, MathMode::Safe)
        };
        let base =
            fragment_cache::key(fragment_cache::version(), dxil, &layout, PixelVariant::default(), false, MathMode::Safe);
        assert_eq!(fragment(false), base, "off: unchanged");
        assert_ne!(fragment(true), base);
        assert_eq!(fragment(true), fragment(true), "stable");
        for msc in [[0; 32], [0x5a; 32], core::array::from_fn(|i| i as u8)] {
            for native in [false, true] {
                let frag = fragment_pso_key_for(msc, MathMode::Safe, native);
                assert_eq!(discard_return_apart(frag, false), frag, "off: unchanged");
                let on = discard_return_apart(frag, true);
                assert_ne!(on, frag);
                assert_eq!(on[0], frag[0], "same shard");
                assert_ne!(on, native_fcmp_apart(frag, true), "a tag of its own");
            }
        }
        let fingerprint = |on| {
            let mut build = blake3::Hasher::new();
            build.update(b"base");
            hash_discard_return(&mut build, on);
            build.finalize()
        };
        assert_eq!(fingerprint(false), blake3::hash(b"base"), "off: unchanged");
        assert_ne!(fingerprint(true), fingerprint(false));
        assert!(discard_return_for(Some("1")));
        for off in [None, Some(""), Some("0"), Some("on"), Some("true"), Some(" 1")] {
            assert!(!discard_return_for(off), "{off:?}");
        }
    }

    #[test]
    fn fast_math_is_opt_in() {
        assert_eq!(math_mode_for(None), MathMode::Safe);
        for off in ["", "0", "on", "true", "2", "fast"] {
            assert_eq!(math_mode_for(Some(off)), MathMode::Safe, "{off:?}");
        }
        assert_eq!(math_mode_for(Some("1")), MathMode::Fast);
        assert_eq!(math_mode_for(Some(" 1\n")), MathMode::Safe);
    }

    /// One DXIL printed for a wave32 program, then asked for by a wave64 one (the wave64
    /// switch on), and the other way round: their keys differ, so neither takes the other's
    /// answer, and each is printed once.
    #[test]
    fn wave64_and_wave32_with_one_dxil_do_not_share_an_answer() {
        let dxil = b"the same DXIL for both programs";
        let key = |wave64| {
            fragment_cache::key(&[7; 32], dxil, &[], PixelVariant::default(), wave64, MathMode::Safe)
        };
        let (wave32, wave64) = (key(false), key(true));
        assert_ne!(wave32, wave64);
        for first in [false, true] {
            let cache = Printed::<u32>::default();
            let order = if first { [wave64, wave32] } else { [wave32, wave64] };
            for key in order {
                let n = if key == wave64 { 64 } else { 32 };
                assert_eq!(printed(&cache, key.as_bytes(), || Some(n)).as_deref(), Some(&n));
            }
            assert_eq!(printed(&cache, wave32.as_bytes(), || panic!("printed twice")).as_deref(), Some(&32));
            assert_eq!(printed(&cache, wave64.as_bytes(), || panic!("printed twice")).as_deref(), Some(&64));
        }
    }

    /// A wave32 program is always asked; a wave64 one only with the wave64 switch, which is on
    /// for `1` alone.
    #[test]
    fn wave64_programs_are_asked_only_under_their_opt_in() {
        assert!(asks_printer(false, false));
        assert!(asks_printer(false, true));
        assert!(!asks_printer(true, false));
        assert!(asks_printer(true, true));
        assert!(!wave64_for(None));
        for off in ["", "0", "true", "on", " 1", "1\n"] {
            assert!(!wave64_for(Some(off)), "{off:?}");
        }
        assert!(wave64_for(Some("1")));
    }

    /// A pixel program's offline-compiled library sits beside its fragment `.vmsl` entry under
    /// the same key (where `compile_dmsl_air.py` writes it), apart from every compute one's.
    #[test]
    fn fragment_air_path_shares_the_fragment_entry_key() {
        let dir = std::path::Path::new("cache");
        let dxil = b"DXBC pixel program";
        let key = fragment_cache::key(&[7; 32], dxil, &[], PixelVariant::default(), false, MathMode::Safe);
        let air = super::cache::air_path(dir, &key);
        assert_eq!(air, super::cache::path(dir, &key).with_extension("dmsl.metallib"));
        assert_eq!(air.file_name().unwrap().to_str().unwrap(), format!("{}.dmsl.metallib", &key.to_hex()[..32]));
        let compute = super::cache::key(&[7; 32], dxil, &[], [0, 0, 0], MathMode::Safe);
        assert_ne!(air, super::cache::air_path(dir, &compute));
    }

    /// The fragment library comes from a whole `.dmsl.metallib` when one loads (an AIR hit, no
    /// source compiled); a missing, damaged or refused one falls back to the source.
    #[test]
    fn fragment_libraries_load_from_air_before_source() {
        let dir = tempfile::tempdir().unwrap();
        let whole = dir.path().join("whole.dmsl.metallib");
        let mut library = vec![0u8; 96];
        library[..4].copy_from_slice(b"MTLB");
        library[0x10..0x18].copy_from_slice(&96u64.to_le_bytes());
        std::fs::write(&whole, &library).unwrap();
        let damaged = dir.path().join("damaged.dmsl.metallib");
        std::fs::write(&damaged, &library[..90]).unwrap();
        assert_eq!(air_library(&whole), Some(library.clone()));
        assert_eq!(air_library(&damaged), None);
        assert_eq!(air_library(&dir.path().join("missing.dmsl.metallib")), None);

        let direct = |air_path| DirectSource {
            key: blake3::hash(b"fragment"),
            source: "fragment void vm_main() {}".into(),
            air_path,
            narrow64: false,
        };
        let compiled = Cell::new(0);
        let from_source = |msl: &str| {
            compiled.set(compiled.get() + 1);
            Ok(format!("source {}", msl.len()))
        };
        let from_air = |air: &[u8]| Ok(format!("air {}", air.len()));
        let made = fragment_library(&direct(Some(whole.clone())), "h", "e", from_air, from_source);
        assert_eq!(made.as_deref().ok(), Some("air 96"));
        assert_eq!(compiled.get(), 0, "no source compiled");
        for air_path in [None, Some(damaged), Some(dir.path().join("missing.dmsl.metallib"))] {
            let made = fragment_library(&direct(air_path), "h", "e", |_: &[u8]| panic!("loaded"), from_source);
            assert_eq!(made.as_deref().ok(), Some("source 26"));
        }
        let refused = |_: &[u8]| Err(victory_metal::Error("not a library".into()));
        let made = fragment_library(&direct(Some(whole)), "h", "e", refused, from_source);
        assert_eq!(made.as_deref().ok(), Some("source 26"));
        assert_eq!(compiled.get(), 4);
    }

    /// W12-222: which library a fragment took is kept by `.vmsl` key for its archive key, and
    /// under `EMIT_ONLY` no source is compiled (the MSC pair is built), while a library still loads.
    #[test]
    fn fragment_libraries_record_their_origin_and_emit_only_compiles_no_source() {
        let dir = tempfile::tempdir().unwrap();
        let whole = dir.path().join("whole.dmsl.metallib");
        let mut library = vec![0u8; 96];
        library[..4].copy_from_slice(b"MTLB");
        library[0x10..0x18].copy_from_slice(&96u64.to_le_bytes());
        std::fs::write(&whole, &library).unwrap();
        let key = blake3::hash(b"W12-222 fragment origin");
        let direct = |air_path| DirectSource { key, source: "fragment void vm_main() {}".into(), air_path, narrow64: false };
        let from_air = |air: &[u8]| Ok(air.len());
        let from_source = |msl: &str| Ok(msl.len());
        assert!(!fragment_from_air(&key));
        assert_eq!(fragment_library_in(&direct(Some(whole.clone())), "h", "e", false, from_air, from_source).ok(), Some(96));
        assert!(fragment_from_air(&key));
        assert_eq!(fragment_library_in(&direct(None), "h", "e", false, from_air, from_source).ok(), Some(26));
        assert!(!fragment_from_air(&key), "rebuilt from source: no longer an AIR library");
        // EMIT_ONLY: a library still loads; a source never compiles
        assert_eq!(fragment_library_in(&direct(Some(whole)), "h", "e", true, from_air, from_source).ok(), Some(96));
        assert!(fragment_from_air(&key));
        let made = fragment_library_in(&direct(None), "h", "e", true, from_air, |_: &str| -> victory_metal::Result<usize> {
            panic!("EMIT_ONLY compiled a source")
        });
        assert!(made.is_err());
        assert!(!fragment_from_air(&key));
    }

    /// W12-222: a pipeline from a `.dmsl.metallib` and one from `newLibraryWithSource` never
    /// share a direct archive key, in either archive, and keep the shard; source keys are as before.
    #[test]
    fn air_library_pipelines_take_keys_apart_from_source_ones() {
        for msc in [[0u8; 32], [0x5a; 32], *blake3::hash(b"msc").as_bytes()] {
            for math in [MathMode::Safe, MathMode::Fast] {
                for native in [false, true] {
                    for source_key in [pso_key_for(msc, math, native), fragment_pso_key_for(msc, math, native)] {
                        assert_eq!(air_apart(source_key, false), source_key, "source: unchanged");
                        let air = air_apart(source_key, true);
                        assert_ne!(air, source_key);
                        assert_ne!(air, msc);
                        assert_eq!(air[0], source_key[0], "same shard");
                        assert_eq!(air, air_apart(source_key, true), "stable");
                    }
                    assert_ne!(
                        air_apart(pso_key_for(msc, math, native), true),
                        air_apart(fragment_pso_key_for(msc, math, native), true),
                        "compute and fragment stay apart"
                    );
                }
            }
        }
    }

    /// W12-222: the operator is warned when 32 or more AIR libraries loaded with no archive
    /// hit, outside offline warming (which fills the archive).
    #[test]
    fn air_hits_without_archive_hits_warn_outside_warming() {
        assert!(air_archive_gap(32, 0, false));
        assert!(air_archive_gap(895, 0, false));
        assert!(!air_archive_gap(31, 0, false), "too few to tell");
        assert!(!air_archive_gap(895, 3, false), "the archive holds some: not this gap");
        assert!(!air_archive_gap(895, 0, true), "a warm pass fills the archive");
        // compute and fragment counts each on their own: a fragment-only Play warns too
        assert_eq!(air_archive_gap_kind([0, 0], [32, 0], false), Some(("fragment", [32, 0])));
        assert_eq!(air_archive_gap_kind([40, 0], [32, 0], false), Some(("compute", [40, 0])));
        assert_eq!(air_archive_gap_kind([40, 5], [900, 0], false), Some(("fragment", [900, 0])));
        assert_eq!(air_archive_gap_kind([40, 5], [900, 1], false), None);
        assert_eq!(air_archive_gap_kind([40, 0], [900, 0], true), None, "warming");
        assert_eq!(air_archive_gap_kind([31, 0], [31, 0], false), None);
    }

    /// W12-222c: only an archive hit of a pipeline from a `.dmsl.metallib` answers the gap. Hits
    /// of pipelines compiled from source (their `-dmsl`/`-dps` shards) leave the AIR count at 0,
    /// so the warning still fires for that kind.
    #[test]
    fn source_archive_hits_never_answer_the_air_archive_gap() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let (compute, fragment) = (AtomicU64::new(0), AtomicU64::new(0));
        for _ in 0..500 {
            note_air_archive_hit(&compute, true, false);
            note_air_archive_hit(&fragment, true, false);
            note_air_archive_hit(&compute, false, true);
            note_air_archive_hit(&fragment, false, true);
        }
        let counts = |air_hits, counter: &AtomicU64| [air_hits, counter.load(Ordering::Relaxed)];
        assert_eq!(counts(40, &compute), [40, 0]);
        assert_eq!(air_archive_gap_kind(counts(40, &compute), counts(0, &fragment), false), Some(("compute", [40, 0])));
        assert_eq!(air_archive_gap_kind(counts(0, &compute), counts(64, &fragment), false), Some(("fragment", [64, 0])));
        note_air_archive_hit(&compute, true, true);
        assert_eq!(air_archive_gap_kind(counts(40, &compute), counts(64, &fragment), false), Some(("fragment", [64, 0])));
        note_air_archive_hit(&fragment, true, true);
        assert_eq!(air_archive_gap_kind(counts(40, &compute), counts(64, &fragment), false), None);
    }

    /// W12-222b: an 88-byte `MTLB` header with nothing after it is no library, whatever its size
    /// field says; one byte of payload more is.
    #[test]
    fn a_header_only_library_is_not_whole() {
        let library = |size: usize| {
            let mut bytes = vec![0u8; size];
            bytes[..4].copy_from_slice(b"MTLB");
            bytes[0x10..0x18].copy_from_slice(&(size as u64).to_le_bytes());
            bytes
        };
        assert!(!whole_air(&library(88)));
        assert!(whole_air(&library(89)));
        assert!(whole_air(&library(120)));
        assert!(!whole_air(&library(120)[..100]), "truncated");
        let mut other = library(120);
        other[..4].copy_from_slice(b"MTLX");
        assert!(!whole_air(&other));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.dmsl.metallib");
        std::fs::write(&path, library(88)).unwrap();
        assert!(air_library(&path).is_none());
        std::fs::write(&path, library(89)).unwrap();
        assert!(air_library(&path).is_some());
    }

    /// W12-222b: every render and mesh archive of a process with direct fragments ends in
    /// `-dps`, before its pixel form tags; without the switch the stems are as before.
    #[test]
    fn direct_fragment_processes_take_dps_archives() {
        let forms = |wave_first, compact| ps_forms::Forms { wave_first, compact };
        assert_eq!(fragment_archive_suffix_for(false, forms(false, false)), "");
        assert_eq!(fragment_archive_suffix_for(true, forms(false, false)), "-dps");
        assert_eq!(fragment_archive_suffix_for(true, forms(true, false)), "-dps-pswf");
        assert_eq!(fragment_archive_suffix_for(true, forms(false, true)), "-dps-pscmp");
        assert_eq!(fragment_archive_suffix_for(true, forms(true, true)), "-dps-pswf-pscmp");
    }

    /// The line names every counter, each skip reason apart.
    #[test]
    fn ps_counters_name_their_skip_reasons() {
        let stats = PsStats::default();
        for n in [&stats.pipelines, &stats.pipelines, &stats.pipelines, &stats.skipped_variant, &stats.skipped_wave64] {
            assert!(stats.count(n), "the first four of each are logged");
        }
        stats.count(&stats.air_hits);
        assert_eq!(
            stats.line(),
            "[vm-direct-msl-ps] pipelines_total=3 skipped_variant=1 skipped_wave64=1 hits_disk=0 printed=0 refused=0 unlinked=0 air_hits=1 archive_hits=0 built=0 fallback_metal_err=0"
        );
    }

    /// Only the printer's refusal of a reprint that ended as the pipeline's DXIL is the
    /// program's own: a reprint that ended as another DXIL (a degraded retry), past its
    /// budget, cancelled, failed or not run is not.
    #[test]
    fn a_refusal_is_the_programs_own_only_when_the_reprint_ended_as_its_dxil() {
        let why = || Unsupported("the pixel module reads a resource the printer does not".into());
        assert!(matches!(refusal_or_transient(why(), Some(Ok(true))), NoFragment::Refused(w) if w == why()));
        let missing = Unsupported("no pixel module was written as this DXIL".into());
        match refusal_or_transient(missing, Some(Ok(false))) {
            NoFragment::Transient(w) => assert!(w.contains("another DXIL"), "{w}"),
            NoFragment::Refused(w) => panic!("a mismatched reprint kept as a refusal: {w}"),
        }
        for error in [ShaderError::Budget, ShaderError::TranslationPanic("boom".into()), ShaderError::NotDxbc] {
            let shown = error.to_string();
            match refusal_or_transient(why(), Some(Err(error))) {
                NoFragment::Transient(w) => assert!(w.contains(&shown), "{w}"),
                NoFragment::Refused(w) => panic!("kept as a refusal: {w}"),
            }
        }
        assert!(matches!(refusal_or_transient(why(), None), NoFragment::Transient(_)));
    }

    /// A refusal and a source are kept as `.vmsl` entries; a transient answer never is.
    #[test]
    fn transient_answers_are_never_kept_as_refusals() {
        let printed = fragment_cache::Printed { source: "fragment VmOut vm_main() {}\n".into(), varyings: Vec::new() };
        assert_eq!(entry_for(Ok(printed.clone())), Ok(fragment_cache::Entry::Source(printed)));
        assert_eq!(
            entry_for(Err(NoFragment::Refused(Unsupported("a rectangle or masked pixel variant".into())))),
            Ok(fragment_cache::Entry::Refused("direct MSL: a rectangle or masked pixel variant".into())),
        );
        let transient = entry_for(Err(NoFragment::Transient("shader translation ran past its budget".into())));
        assert_eq!(transient, Err("shader translation ran past its budget".into()));
    }

    #[test]
    fn cs_narrow_reads_one_and_its_list() {
        assert_eq!(cs_narrow_for(None, Some("abcd")), None);
        for off in ["", " ", "0", "2", "off", "yes"] {
            assert_eq!(cs_narrow_for(Some(off), None), None, "{off:?}");
        }
        let all = cs_narrow_for(Some("1"), None).unwrap();
        for on in [" 1 ", "on", " on"] {
            assert_eq!(cs_narrow_for(Some(on), None).as_ref(), Some(&all), "{on:?}");
        }
        assert!(all.takes("ffd9788ba9fec033") && all.takes("0000000000000000"));
        assert_eq!(cs_narrow_for(Some("1"), Some(" , ")).unwrap(), all, "an empty list is every program");
        let some = cs_narrow_for(Some("1"), Some("FFD9788B, 1250dc0656b3c091,ffd9788b")).unwrap();
        assert!(some.takes("ffd9788ba9fec033"));
        assert!(some.takes("1250dc0656b3c091"));
        assert!(!some.takes("7ec122fc9eedf367"));
        assert_eq!(some, cs_narrow_for(Some("1"), Some("1250dc0656b3c091,ffd9788b")).unwrap(), "order and case");
    }

    /// Off keeps every key; on, the `.vmsl` version, the archive stem and the failure
    /// fingerprint all move, and two lists never share a version.
    #[test]
    fn cs_narrow_keys_apart_and_off_keeps_every_key() {
        use victory_shader::msl::Addr;
        // The real printer version: off, `narrow.rs` is in none of it and the `.vmsl` version
        // is the one `source_version` gives without the switch.
        let printer = *cache::printer_version();
        assert!(!victory_shader::sources().any(|s| s == victory_shader::msl::NARROW64_SOURCE));
        assert_eq!(narrow_apart(printer, None), printer);
        for (addr, rays) in [(Addr::Wide, false), (Addr::U32, false), (Addr::U32, true)] {
            let off = source_version(&printer, addr, rays);
            assert_eq!(native_fcmp_apart(narrow_apart(off, None), false), off, "{addr:?} {rays}");
        }
        // On, the narrowing's own source is in the key: an edit of it moves only that form.
        let all = cs_narrow_for(Some("1"), None).unwrap();
        assert!(all.tag().contains(&blake3::Hash::from(*cache::narrow64_version()).to_hex().to_string()));
        assert_ne!(cache::narrow64_version(), &printer);
        let some = cs_narrow_for(Some("1"), Some("ffd9788b")).unwrap();
        let (a, b) = (narrow_apart(printer, Some(&all)), narrow_apart(printer, Some(&some)));
        assert_ne!(a, printer);
        assert_ne!(b, printer);
        assert_ne!(a, b);
        assert_eq!(a, narrow_apart(printer, Some(&all)), "stable across runs");
        assert_eq!(narrow_prefix("compute-pso-dmsl-v2".into(), false), "compute-pso-dmsl-v2");
        // Only a listed program narrows; one the list leaves out keeps the ordinary form.
        assert!(CsNarrow::for_program(Some(&some), "ffd9788ba9fec033").is_some());
        assert!(CsNarrow::for_program(Some(&some), "7ec122fc9eedf367").is_none());
        assert!(CsNarrow::for_program(None, "ffd9788ba9fec033").is_none());
        assert_eq!(narrow_prefix("compute-pso-dmsl-v2-rtopt".into(), true), "compute-pso-dmsl-v2-rtopt-n64");
        let fingerprint = |n: Option<&CsNarrow>| {
            let mut build = blake3::Hasher::new();
            hash_cs_narrow(&mut build, n);
            build.finalize()
        };
        assert_eq!(fingerprint(None), blake3::Hasher::new().finalize(), "off as before");
        assert_ne!(fingerprint(Some(&all)), fingerprint(None));
        assert_ne!(fingerprint(Some(&all)), fingerprint(Some(&some)));
    }

    /// W12-283b (P2-1): compute and fragment PSO keys preserve shard byte 0 (`key[0]`) across
    /// all `VICTORY_SHADER_AGX_EXCHANGE_SLIM` modes, separate distinct active modes, and leave
    /// `Off` identical to unset.
    #[test]
    fn agx_exchange_slim_pso_keys_preserve_shard_and_separate_modes() {
        use std::collections::HashSet;
        use victory_shader::agx_exchange_slim::Mode;

        let modes = [Mode::Off, Mode::All, Mode::Tg, Mode::Bcast, Mode::Bit];
        for seed in [0u8, 1, 7, 0x5A, 0xFF] {
            let msc = [seed; 32];
            // Compute PSO keys
            let base_cs = super::pso_key_with_eslim(msc, None);
            assert_eq!(super::pso_key_with_eslim(msc, Mode::Off.key()), base_cs, "compute Off == unset");
            let mut seen_cs = HashSet::new();
            for m in modes {
                let k = super::pso_key_with_eslim(msc, m.key());
                assert_eq!(k[0], base_cs[0], "compute shard byte 0 must be preserved for {m:?}");
                assert!(seen_cs.insert(k), "compute key collision for {m:?}");
            }
            // Fragment PSO keys (both source and AIR)
            for from_air in [false, true] {
                let base_ps = super::fragment_pso_key_with_eslim(msc, from_air, None);
                assert_eq!(
                    super::fragment_pso_key_with_eslim(msc, from_air, Mode::Off.key()),
                    base_ps,
                    "fragment Off == unset (from_air={from_air})"
                );
                let mut seen_ps = HashSet::new();
                for m in modes {
                    let k = super::fragment_pso_key_with_eslim(msc, from_air, m.key());
                    assert_eq!(
                        k[0], base_ps[0],
                        "fragment shard byte 0 must be preserved for {m:?} (from_air={from_air})"
                    );
                    assert!(seen_ps.insert(k), "fragment key collision for {m:?} (from_air={from_air})");
                }
            }
        }
    }
}
