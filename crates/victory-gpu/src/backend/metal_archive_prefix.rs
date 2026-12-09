//! Archive kind classification and canonical shard prefix/stem construction for Metal
//! pipeline binary archives (`metal.rs` `PipelineArchive`).
//!
//! Canonical suffix ordering strictly before `-air`:
//! - Compute AIR: `compute-pso-dmsl-v2[-flags][-rtopt2][-nfcmp][-n64][-lean][-fb][-fb2][-fb3][-trh|-tr][-bd][-rv3][-tbc][-agxun][-eslim][-agxfp][-agxvb]-air-<0..7>.metallib`
//! - Graphics AIR: `(render-pso[-hints]|mesh-pso[-hints][-mtcap])[-nfcmp][-dret]-dps[-pswf][-pscmp][-lean][-fb][-fb2][-fb3][-trh|-tr][-bd][-rv3][-tbc][-agxun][-eslim][-agxfp][-agxvb][-psopt]-air[-(1..7)][.g<gen>].metallib`
//!
//! Must match `launcher/macos/src/air_shards.rs` and `scripts/macos/compile_dmsl_air.py`.

use std::borrow::Cow;

use super::metal_archive_files;
use super::metal_direct_msl;

#[derive(Clone, Copy)]
pub(super) enum ArchiveKind {
    /// MSC compute pipelines.
    Compute,
    /// Direct MSL compute pipelines (`VICTORY_SHADER_DIRECT_MSL=1`), in shards of their own.
    DirectCompute,
    /// Direct MSL compute pipelines of programs printed narrowed
    /// (`VICTORY_SHADER_DIRECT_MSL_CS`, [`super::metal_direct_msl::DirectSource::narrow64`]), in
    /// `-n64` shards; a program the allow-list leaves out keeps [`Self::DirectCompute`]'s.
    DirectComputeNarrow,
    /// [`Self::DirectCompute`] pipelines whose library is the offline-compiled `.dmsl.metallib`,
    /// in `-air` shards: their AIR differs from the library Metal compiles from the source, so
    /// an archive filled from one never serves the other, and the two never share a file.
    DirectComputeAir,
    /// [`Self::DirectComputeNarrow`] pipelines from a `.dmsl.metallib`, in `-n64-air` shards.
    DirectComputeNarrowAir,
    Render,
    Mesh,
    /// [`Self::Render`] pipelines whose direct fragment library is the offline-compiled
    /// `.dmsl.metallib`, in `-dps…-air` shards of their own, as [`Self::DirectComputeAir`] is
    /// for compute: a shard filled from source never takes a generation slot an AIR pipeline
    /// needs, and the reverse.
    RenderAir,
    /// [`Self::Mesh`] pipelines with an AIR direct fragment, in `-dps…-air` shards.
    MeshAir,
}

impl ArchiveKind {
    pub(super) fn compute(self) -> bool {
        matches!(self, Self::Compute) || self.direct()
    }

    /// The direct MSL compute kinds.
    pub(super) fn direct(self) -> bool {
        matches!(
            self,
            Self::DirectCompute
                | Self::DirectComputeNarrow
                | Self::DirectComputeAir
                | Self::DirectComputeNarrowAir
        )
    }

    /// The direct compute kind of a pipeline printed narrowed (`narrow64`) or not, whose library
    /// is its `.dmsl.metallib` (`air`) or Metal's build of the source.
    pub(super) fn direct_compute(narrow64: bool, air: bool) -> Self {
        match (narrow64, air) {
            (false, false) => Self::DirectCompute,
            (true, false) => Self::DirectComputeNarrow,
            (false, true) => Self::DirectComputeAir,
            (true, true) => Self::DirectComputeNarrowAir,
        }
    }

    /// The render (or `mesh`) kind of a pipeline whose direct fragment library is its
    /// `.dmsl.metallib` (`air`), or of any other graphics pipeline.
    pub(super) fn graphics(mesh: bool, air: bool) -> Self {
        match (mesh, air) {
            (false, false) => Self::Render,
            (true, false) => Self::Mesh,
            (false, true) => Self::RenderAir,
            (true, true) => Self::MeshAir,
        }
    }

    pub(super) fn mesh(self) -> bool {
        matches!(self, Self::Mesh | Self::MeshAir)
    }

    /// The graphics kinds with AIR direct fragments.
    pub(super) fn graphics_air(self) -> bool {
        matches!(self, Self::RenderAir | Self::MeshAir)
    }
}

fn append_before_air(kind: ArchiveKind, prefix: Cow<'static, str>, suffix: &str) -> Cow<'static, str> {
    let air =
        matches!(kind, ArchiveKind::DirectComputeAir | ArchiveKind::DirectComputeNarrowAir) || kind.graphics_air();
    match prefix.strip_suffix("-air") {
        Some(source) if air => format!("{source}{suffix}-air").into(),
        _ => format!("{prefix}{suffix}").into(),
    }
}

/// The file stem of `kind`'s archives (test helper without `mesh_tg_cap`).
#[cfg(test)]
pub(super) fn archive_kind_prefix(
    kind: ArchiveKind,
    flags: bool,
    hints: bool,
    native_fcmp: bool,
    rays: bool,
    discard_return: bool,
) -> Cow<'static, str> {
    archive_stem(kind, flags, hints, native_fcmp, rays, false, discard_return)
}

/// File stem of `kind`'s archives with the mesh threadgroup cap lever (`mesh_tg_cap`,
/// `VICTORY_METAL_MESH_TG_CAP`): on, mesh stems carry `-mtcap` after `-hints` and
/// before `-nfcmp`; every other stem ignores it.
pub(super) fn archive_stem(
    kind: ArchiveKind,
    flags: bool,
    hints: bool,
    native_fcmp: bool,
    rays: bool,
    mesh_tg_cap: bool,
    discard_return: bool,
) -> Cow<'static, str> {
    let direct = |prefix| metal_archive_files::native_fcmp_prefix(prefix, native_fcmp);
    let fragment = |prefix| discard_return_prefix(direct(prefix), discard_return);
    match kind {
        ArchiveKind::Compute => metal_archive_files::tg_cap_prefix(
            metal_archive_files::compute_archive_prefix(false, flags, false),
            hints,
        ),
        ArchiveKind::DirectCompute => direct(metal_archive_files::compute_archive_prefix(true, flags, rays).into()),
        ArchiveKind::DirectComputeNarrow => metal_direct_msl::narrow_prefix(
            archive_stem(ArchiveKind::DirectCompute, flags, hints, native_fcmp, rays, mesh_tg_cap, discard_return),
            true,
        ),
        ArchiveKind::DirectComputeAir | ArchiveKind::DirectComputeNarrowAir => {
            let narrow = matches!(kind, ArchiveKind::DirectComputeNarrowAir);
            let source = ArchiveKind::direct_compute(narrow, false);
            format!("{}-air", archive_stem(source, flags, hints, native_fcmp, rays, mesh_tg_cap, discard_return)).into()
        }
        ArchiveKind::Render | ArchiveKind::RenderAir => {
            fragment(metal_archive_files::archive_prefix("render-pso", hints))
        }
        ArchiveKind::Mesh | ArchiveKind::MeshAir => fragment(metal_archive_files::mesh_tg_cap_prefix(
            metal_archive_files::archive_prefix("mesh-pso", hints),
            mesh_tg_cap,
        )),
    }
}

/// The render or mesh archive stem `prefix` with the process's direct fragment suffix
/// (`fragment_suffix`) and `-air` for AIR direct-fragment archives.
pub(super) fn graphics_archive_prefix(prefix: &str, fragment_suffix: &str, air: bool) -> String {
    format!("{prefix}{fragment_suffix}{}", if air { "-air" } else { "" })
}

/// `prefix` with `-lean` when that kind's direct MSL prints lean (`VICTORY_SHADER_DIRECT_MSL_LEAN`).
pub(super) fn lean_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    lean: metal_direct_msl::lean::Lean,
) -> Cow<'static, str> {
    let on = match kind {
        ArchiveKind::Compute => false,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => lean.compute,
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => lean.fragment,
    };
    if !on {
        return prefix;
    }
    append_before_air(kind, prefix, metal_direct_msl::lean::archive_suffix(true))
}

/// `prefix` with `-fb` when that kind's direct MSL reads constant buffer rows with fast bounds
/// (`VICTORY_SHADER_DMSL_FAST_BOUNDS`).
pub(super) fn fast_bounds_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    fast_bounds: metal_direct_msl::fast_bounds::FastBounds,
) -> Cow<'static, str> {
    let on = match kind {
        ArchiveKind::Compute => false,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => fast_bounds.compute,
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => fast_bounds.fragment,
    };
    if !on {
        return prefix;
    }
    append_before_air(kind, prefix, metal_direct_msl::fast_bounds::archive_suffix(true))
}

/// `prefix` with `-fb2` when that kind's direct MSL prints with bounds v2 (`VICTORY_SHADER_DMSL_BOUNDS_V2`).
pub(super) fn bounds_v2_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    bounds_v2: metal_direct_msl::bounds_v2::BoundsV2,
) -> Cow<'static, str> {
    let on = match kind {
        ArchiveKind::Compute => false,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => bounds_v2.compute,
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => bounds_v2.fragment,
    };
    if !on {
        return prefix;
    }
    append_before_air(kind, prefix, metal_direct_msl::bounds_v2::archive_suffix(true))
}

/// `prefix` with `-fb3` when that kind's direct MSL prints with bounds v3 (`VICTORY_SHADER_DMSL_BOUNDS_V3`, W12-316).
pub(super) fn bounds_v3_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    bounds_v3: metal_direct_msl::bounds_v3::BoundsV3,
) -> Cow<'static, str> {
    let on = match kind {
        ArchiveKind::Compute => false,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => bounds_v3.compute,
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => bounds_v3.fragment,
    };
    if !on {
        return prefix;
    }
    append_before_air(kind, prefix, metal_direct_msl::bounds_v3::archive_suffix(true))
}

/// `prefix` with `-trh` (`Hoist`) or `-tr` (`Hw`) when that kind's direct MSL optimizes SRV
/// `texture.read` (`VICTORY_SHADER_DMSL_TEX_READ_OPT`, W12-255).
pub(super) fn tex_read_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    tex_read: metal_direct_msl::tex_read::TexRead,
) -> Cow<'static, str> {
    let mode = match kind {
        ArchiveKind::Compute => metal_direct_msl::tex_read::TexReadOpt::Off,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => tex_read.compute,
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => tex_read.fragment,
    };
    let suffix = metal_direct_msl::tex_read::archive_suffix(mode);
    if suffix.is_empty() {
        return prefix;
    }
    append_before_air(kind, prefix, suffix)
}

/// `prefix` with `-bd` when `VICTORY_SHADER_WAVE64_BARRIER_DIET` is on (W12-264).
pub(super) fn barrier_diet_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    on: bool,
) -> Cow<'static, str> {
    if !on || matches!(kind, ArchiveKind::Compute) {
        return prefix;
    }
    append_before_air(kind, prefix, "-bd")
}

/// `prefix` with `-rv3` when that kind's direct MSL has `VICTORY_SHADER_REMAT_V3` active (W12-265).
pub(super) fn remat_v3_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    remat_v3: metal_direct_msl::remat_v3::RematV3,
) -> Cow<'static, str> {
    let on = match kind {
        ArchiveKind::Compute => false,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => remat_v3.compute_mode.is_some(),
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => {
            remat_v3.fragment_mode.is_some()
        }
    };
    if !on {
        return prefix;
    }
    append_before_air(kind, prefix, metal_direct_msl::remat_v3::archive_suffix(true))
}

/// `prefix` with `-tbc` when that kind's direct MSL runs typed-buffer CSE
/// (`VICTORY_SHADER_TYPED_BUF_CSE` / `VICTORY_SHADER_TYPED_BUF_V2`, W12-266 / W12-318).
pub(super) fn typed_buf_cse_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    tbc: metal_direct_msl::typed_buf_cse::TypedBufCse,
) -> Cow<'static, str> {
    let on = match kind {
        ArchiveKind::Compute => false,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => tbc.compute,
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => tbc.fragment,
    };
    if !on {
        return prefix;
    }
    append_before_air(kind, prefix, metal_direct_msl::typed_buf_cse::archive_suffix(true))
}

/// `prefix` with `-agxun` when that kind's direct MSL uses AGX uniform-base bounds
/// (`VICTORY_SHADER_AGX_SPILL_UNIFORM=1|uniform`, W12-284).
pub(super) fn agx_uniform_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    agx_uniform: metal_direct_msl::agx_uniform::AgxUniform,
) -> Cow<'static, str> {
    let on = match kind {
        ArchiveKind::Compute => false,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => agx_uniform.compute,
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => agx_uniform.fragment,
    };
    if !on {
        return prefix;
    }
    append_before_air(kind, prefix, metal_direct_msl::agx_uniform::archive_suffix(true))
}

/// `prefix` with `-eslim` when `VICTORY_SHADER_AGX_EXCHANGE_SLIM` is active (W12-283).
pub(super) fn agx_exchange_slim_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    on: bool,
) -> Cow<'static, str> {
    if !on || matches!(kind, ArchiveKind::Compute) {
        return prefix;
    }
    append_before_air(kind, prefix, "-eslim")
}

/// `prefix` with `-agxfp` when that kind's direct MSL runs under `VICTORY_SHADER_AGX_FP16_SAT_OPT` (W12-293).
pub(super) fn agx_fp16_sat_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    agx: metal_direct_msl::agx_fp16_sat::AgxFp16Sat,
) -> Cow<'static, str> {
    let mode = match kind {
        ArchiveKind::Compute => victory_shader::emit::AgxFp16SatOpt::Off,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => agx.compute,
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => agx.fragment,
    };
    let suffix = metal_direct_msl::agx_fp16_sat::archive_suffix(mode);
    if suffix.is_empty() {
        return prefix;
    }
    append_before_air(kind, prefix, suffix)
}

/// `prefix` with `-agxvb` when that kind's direct MSL enables `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` (W12-294).
pub(super) fn agx_vec_ballot_archive_prefix(
    kind: ArchiveKind,
    prefix: Cow<'static, str>,
    stages: metal_direct_msl::agx_vec_ballot::AgxVecBallotStages,
) -> Cow<'static, str> {
    let mode = match kind {
        ArchiveKind::Compute => victory_shader::msl::AgxVecBallotOpt::Off,
        ArchiveKind::DirectCompute
        | ArchiveKind::DirectComputeNarrow
        | ArchiveKind::DirectComputeAir
        | ArchiveKind::DirectComputeNarrowAir => stages.compute,
        ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => stages.fragment,
    };
    if !mode.is_on() {
        return prefix;
    }
    append_before_air(kind, prefix, metal_direct_msl::agx_vec_ballot::archive_suffix(mode))
}

/// `prefix` with `-dret` when direct fragments return at a discard; `prefix` unchanged off.
pub(super) fn discard_return_prefix(prefix: Cow<'static, str>, discard_return: bool) -> Cow<'static, str> {
    if discard_return { format!("{prefix}-dret").into() } else { prefix }
}

/// The prefix of the temporary directory a render or mesh archive save stages in; it carries
/// `-nfcmp` and `-dret` like the archives themselves.
pub(super) fn render_staging_prefix(native_fcmp: bool, discard_return: bool) -> String {
    let prefix = metal_archive_files::native_fcmp_prefix("render-pso".into(), native_fcmp);
    format!("{}-", discard_return_prefix(prefix, discard_return))
}

/// Direct MSL under native compares (`VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP=1` with
/// `VICTORY_SHADER_NATIVE_FCMP=1`) may build a pipeline whose MSC build failed, so a failure
/// recorded without it must not skip the build with it; hashed only when on.
pub(super) fn hash_direct_native_fcmp(build: &mut blake3::Hasher, native_fcmp: bool) {
    if native_fcmp {
        build.update(b"VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP=1");
    }
}

/// Applies all Direct MSL lever archive suffixes in canonical order strictly before `-air`.
pub(super) fn apply_direct_archive_prefixes(kind: ArchiveKind, prefix: Cow<'static, str>) -> Cow<'static, str> {
    let prefix = lean_archive_prefix(kind, prefix, metal_direct_msl::lean_stages());
    let prefix = fast_bounds_archive_prefix(kind, prefix, metal_direct_msl::fast_bounds_stages());
    let prefix = bounds_v2_archive_prefix(kind, prefix, metal_direct_msl::bounds_v2_stages());
    let prefix = bounds_v3_archive_prefix(kind, prefix, metal_direct_msl::bounds_v3_stages());
    let prefix = tex_read_archive_prefix(kind, prefix, metal_direct_msl::tex_read_stages());
    let prefix = barrier_diet_archive_prefix(kind, prefix, victory_shader::emit::wave64_barrier_diet_key().is_some());
    let prefix = remat_v3_archive_prefix(kind, prefix, metal_direct_msl::remat_v3_stages());
    let prefix = typed_buf_cse_archive_prefix(kind, prefix, metal_direct_msl::typed_buf_cse_stages());
    let prefix = agx_uniform_archive_prefix(kind, prefix, metal_direct_msl::agx_uniform_stages());
    let prefix = agx_exchange_slim_archive_prefix(kind, prefix, victory_shader::agx_exchange_slim::mode().is_on());
    let prefix = agx_fp16_sat_archive_prefix(kind, prefix, metal_direct_msl::agx_fp16_sat_stages());
    let prefix = agx_vec_ballot_archive_prefix(kind, prefix, metal_direct_msl::agx_vec_ballot_stages());
    metal_direct_msl::ps_opt::prefix(!kind.compute(), kind.graphics_air(), prefix)
}

/// Builds the render archive staging directory prefix (`<prefix>-`) with all active Direct MSL
/// lever suffixes in canonical order.
pub(super) fn apply_render_staging_prefix(kind: ArchiveKind) -> String {
    let base: Cow<'static, str> = graphics_archive_prefix(
        render_staging_prefix(
            metal_direct_msl::native_fcmp_keyed(),
            metal_direct_msl::discard_return_keyed(),
        )
        .trim_end_matches('-'),
        &metal_direct_msl::fragment_archive_suffix(),
        kind.graphics_air(),
    )
    .into();
    format!("{}-", apply_direct_archive_prefixes(kind, base))
}
