use super::*;

#[test]
fn pso_build_sources_cover_every_metal_render_submodule() {
    fn production_sources(dir: &std::path::Path, out: &mut Vec<(std::path::PathBuf, String)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                production_sources(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs")
                && !path.file_stem().unwrap().to_str().unwrap().ends_with("_tests")
            {
                out.push((path.clone(), std::fs::read_to_string(&path).unwrap()));
            }
        }
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backend/metal_render");
    let mut sources = Vec::new();
    production_sources(&dir, &mut sources);
    assert!(sources.len() >= 18, "{} production sources under metal_render/", sources.len());
    for (path, source) in &sources {
        let listed = PSO_BUILD_SOURCES.iter().filter(|&&s| s == source.as_str()).count();
        assert_eq!(listed, 1, "{} is listed {listed} times in the PSO failure fingerprint", path.display());
    }
    let list = include_str!("../metal.rs").split_once("const PSO_BUILD_SOURCES").unwrap().1.split_once("];").unwrap().0;
    let mut listed: Vec<&str> = list.split("include_str!(\"metal_render/").skip(1)
        .map(|rest| rest.split_once('"').unwrap().0).collect();
    listed.sort_unstable();
    let mut files: Vec<String> = sources.iter()
        .map(|(path, _)| path.strip_prefix(&dir).unwrap().to_str().unwrap().replace('\\', "/")).collect();
    files.sort_unstable();
    assert_eq!(listed, files, "PSO_BUILD_SOURCES must list each production metal_render/ source exactly once");

    let pipelines = include_str!("../metal_render/pipelines.rs");
    assert!(!pipelines.is_empty() && PSO_BUILD_SOURCES.contains(&pipelines));
    let fingerprint = |sources: &[&str]| {
        let mut build = blake3::Hasher::new();
        hash_pso_sources(&mut build, sources.iter().copied());
        build.finalize()
    };
    let changed = format!("{pipelines}// fixed\n");
    let edited: Vec<&str> = PSO_BUILD_SOURCES.iter().map(|&s| if s == pipelines { changed.as_str() } else { s }).collect();
    assert_ne!(fingerprint(PSO_BUILD_SOURCES), fingerprint(&edited), "a pipelines.rs fix builds stored failures again");
}
#[test]
fn compiler_failure_is_persistent_and_build_scoped() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("pso-failed.txt");
    let build = blake3::hash(b"build");
    let key = *blake3::hash(b"shader variant").as_bytes();
    let other = *blake3::hash(b"other shader variant").as_bytes();
    let cache = FailedPsos::load(Some(path.clone()), build);
    let failed = cache.compile::<()>(key, || Err("newComputePipelineState: Error Domain=MTLLibraryErrorDomain Invalid function".into()));
    assert!(failed.is_err());
    assert!(cache.compile::<()>(other, || Err("no vertex or mesh shader".into())).is_err());

    let reloaded = FailedPsos::load(Some(path.clone()), build);
    assert!(reloaded.compile::<()>(key, || panic!("known failure retried")).is_err());
    assert!(reloaded.compile(other, || Ok(())).is_ok());
    assert!(FailedPsos::load(Some(path), blake3::hash(b"other build")).compile(key, || Ok(())).is_ok());
    assert!(FailedPsos::load(None, build).compile(key, || Ok(())).is_ok());
}

/// A capped mesh descriptor Metal rejects for its caps (`MTLRenderPipeline.h`: a
/// nonzero `maxTotalThreadsPerMeshThreadgroup` must equal the mesh function's own
/// `max_total_threads_per_threadgroup`) is built once without them inside the same
/// `make` (`victory_metal`'s `archive::capped_attempt`): that success records nothing.
/// A failure of both attempts, the shader's own, is recorded with
/// `VICTORY_METAL_MESH_TG_CAP` and never skips the build without it, and a run whose
/// bridge cannot carry the caps (an older split daemon: the lever reads off) builds
/// through selector 35 instead of honoring it.
#[test]
fn a_capped_mesh_failure_is_built_again_without_the_caps() {
    use crate::pipeline::mesh_tg_cap::lever;
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("pso-failed.txt");
    let build = |on: bool| {
        let mut build = blake3::Hasher::new();
        build.update(b"build");
        hash_mesh_tg_cap(&mut build, on);
        build.finalize()
    };
    assert_eq!(build(false), blake3::hash(b"build"), "the lever off keeps its fingerprint");
    assert_ne!(build(true), build(false));
    let mut both = blake3::Hasher::new();
    both.update(b"build");
    hash_tg_cap(&mut both, true);
    let compute_only = both.finalize();
    hash_mesh_tg_cap(&mut both, true);
    assert_ne!(both.finalize(), compute_only, "the two levers stay apart");
    let key = *blake3::hash(b"mesh pipeline").as_bytes();
    let rejected = "newMeshRenderPipelineState: Error Domain=AGXMetalG15X Code=3 \"maxTotalThreadsPerMeshThreadgroup \
                    (128) does not match the mesh function's max_total_threads_per_threadgroup (64)\"";
    let error = "newMeshRenderPipelineState: Error Domain=AGXMetalG15X Code=3 \"Compiler encountered an error\"";
    // the uncapped retry's own bound (`new_checked_mesh_pipeline`) is recorded like Metal's errors
    let short = "newMeshRenderPipelineState: Error Domain=victorymetal.mesh_tg_cap Code=1 \"Metal made the mesh \
                 pipeline for 64 mesh / 0 object threads per threadgroup, its draws dispatch 128 / 0\"";
    // no pipeline and no error from the retry: the bridge's limits (0, 0), recorded all the same
    let zero = "newMeshRenderPipelineState: Error Domain=victorymetal.mesh_tg_cap Code=1 \"Metal made the mesh \
                pipeline for 0 mesh / 0 object threads per threadgroup, its draws dispatch 64 / 0\"";
    for recorded in [rejected, error, short, zero] {
        assert!(!compiler_service_error(recorded), "{recorded}");
    }
    let on = |bridge| lever(Some("1"), || bridge).on();
    // capped, then once uncapped: the `make` a capped mesh build hands `compile`
    let make = |uncapped: Result<(), &'static str>| {
        move || Err::<(), _>(rejected.to_owned()).or_else(|_capped| uncapped.map_err(str::to_owned))
    };
    let mut built = false;
    assert_eq!(FailedPsos::load(Some(path.clone()), build(on(true))).compile(key, make(Ok(()))), Ok(()));
    assert_eq!(
        FailedPsos::load(Some(path.clone()), build(on(true))).compile(key, || {
            built = true;
            Ok::<_, String>(())
        }),
        Ok(()),
    );
    assert!(built, "a descriptor rejection the uncapped build recovers is never recorded");
    for both_fail in [error, short, zero] {
        assert_eq!(
            FailedPsos::load(Some(path.clone()), build(on(true))).compile(key, make(Err(both_fail))),
            Err(both_fail.to_owned()),
            "the uncapped attempt's error stands"
        );
        assert_eq!(
            FailedPsos::load(Some(path.clone()), build(on(true))).compile::<()>(key, || panic!("retried")),
            Err(CACHED_PSO_FAILURE.to_owned()),
            "with every part new the recorded failure stands"
        );
        for this_run in [build(false), build(on(false))] {
            let mut built = false;
            assert_eq!(FailedPsos::load(Some(path.clone()), this_run).compile(key, || {
                built = true;
                Ok::<_, String>(())
            }), Ok(()));
            assert!(built, "selector 35 builds the pipeline");
        }
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn a_failure_with_the_threadgroup_cap_is_built_again_without_it() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("pso-failed.txt");
    let build = |on| {
        let mut build = blake3::Hasher::new();
        build.update(b"build");
        hash_tg_cap(&mut build, on);
        build.finalize()
    };
    assert_eq!(build(false), blake3::hash(b"build"), "the lever off keeps its fingerprint");
    assert_ne!(build(true), build(false));
    let key = *blake3::hash(b"compute pipeline").as_bytes();
    // a shader error the cache keeps (not a compiler service one, which is retried)
    let error = "newComputePipelineState: Error Domain=AGXMetalG15X Code=3 \"maxTotalThreadsPerThreadgroup exceeds the function's limit\"";
    assert!(!compiler_service_error(error), "{error}");
    let capped = FailedPsos::load(Some(path.clone()), build(true));
    assert_eq!(capped.compile::<()>(key, || Err(error.into())), Err(error.to_owned()));
    let recorded = std::fs::read_to_string(&path).unwrap();
    assert_eq!(recorded, format!("{} {}\n", build(true), blake3::Hash::from_bytes(key)), "the failure is recorded");
    assert_eq!(
        FailedPsos::load(Some(path.clone()), build(true)).compile::<()>(key, || panic!("known failure retried")),
        Err(CACHED_PSO_FAILURE.to_owned()),
        "the capped build is skipped"
    );
    let mut built = false;
    assert!(FailedPsos::load(Some(path), build(false)).compile(key, || {
        built = true;
        Ok::<_, String>(())
    }).is_ok());
    assert!(built, "the uncapped build runs");
}

/// Astra Max's W12-200 case: a new proxy with an older split daemon. An earlier
/// run (every part new) recorded a capped failure; this run's probe answers 0
/// (`VM_ComputePipelineTgCapSupported`), so the lever is off, the fingerprint is
/// the uncapped one and selector 29 builds the pipeline, never
/// `CACHED_PSO_FAILURE`. `scripts/formal/pso_tg_cap/check.py` part H.
#[test]
fn a_capped_failure_is_not_honored_when_the_daemon_cannot_carry_the_cap() {
    use crate::pipeline::pso_tg_cap::lever;
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("pso-failed.txt");
    let build = |on| {
        let mut build = blake3::Hasher::new();
        build.update(b"build");
        hash_tg_cap(&mut build, on);
        build.finalize()
    };
    let key = *blake3::hash(b"compute pipeline").as_bytes();
    let error = "newComputePipelineState: Error Domain=AGXMetalG15X Code=3 \"maxTotalThreadsPerThreadgroup exceeds the function's limit\"";
    let earlier = FailedPsos::load(Some(path.clone()), build(lever(Some("1"), || true)));
    assert!(earlier.compile::<()>(key, || Err(error.into())).is_err());
    assert_eq!(
        FailedPsos::load(Some(path.clone()), build(lever(Some("1"), || true))).compile::<()>(key, || panic!("retried")),
        Err(CACHED_PSO_FAILURE.to_owned()),
        "with every part new the recorded failure stands"
    );
    let mut built = false;
    let older_daemon = FailedPsos::load(Some(path), build(lever(Some("1"), || false)));
    assert_eq!(older_daemon.compile(key, || {
        built = true;
        Ok::<_, String>(())
    }), Ok(()));
    assert!(built, "selector 29 builds the pipeline");
}

#[test]
fn a_failure_with_mesh_compaction_off_is_built_again_with_it_on() {
    use crate::pipeline::mesh_compact::Mode;
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("pso-failed.txt");
    let build = |mode| {
        let mut build = blake3::Hasher::new();
        build.update(b"build");
        hash_mesh_compact(&mut build, mode);
        build.finalize()
    };
    assert_eq!(build(Mode::Off), blake3::hash(b"build"), "the lever off keeps its fingerprint");
    assert_ne!(build(Mode::Depth), build(Mode::All));
    let key = *blake3::hash(b"mesh pipeline").as_bytes();
    let off = FailedPsos::load(Some(path.clone()), build(Mode::Off));
    let failed = off.compile::<()>(key, || {
        Err("newMeshRenderPipelineState: Error Domain=AGXMetalG15X Code=3 Total mesh size exceeds".into())
    });
    assert!(failed.is_err());
    assert!(FailedPsos::load(Some(path.clone()), build(Mode::Off)).compile::<()>(key, || panic!("known failure retried")).is_err());

    let mut built = false;
    let depth = FailedPsos::load(Some(path), build(Mode::Depth));
    assert!(depth.compile(key, || {
        built = true;
        Ok::<_, String>(())
    }).is_ok());
    assert!(built, "the compacted build runs");
}

#[test]
fn direct_msl_under_native_compares_keeps_archives_and_failures_apart() {
    use super::ArchiveKind::{Compute, DirectCompute, Mesh, Render};
    // Off, every stem is the one before the switch.
    for (kind, flags, hints, stem) in [
        (Compute, false, false, "compute-pso"),
        (Compute, true, false, "compute-pso-flags"),
        (DirectCompute, false, false, "compute-pso-dmsl-v2"),
        (DirectCompute, true, false, "compute-pso-dmsl-v2-flags"),
        (Render, false, false, "render-pso"),
        (Render, false, true, "render-pso-hints"),
        (Mesh, false, false, "mesh-pso"),
        (Mesh, false, true, "mesh-pso-hints"),
    ] {
        assert_eq!(archive_kind_prefix(kind, flags, hints, false, false, false), stem);
    }
    let names = |native_fcmp: bool, kinds: &[ArchiveKind]| {
        let mut names = HashSet::new();
        for &kind in kinds {
            for flags in [false, true] {
                for hints in [false, true] {
                    let prefix = archive_kind_prefix(kind, flags, hints, native_fcmp, false, false);
                    for shard in 0..ARCHIVE_SHARDS {
                        names.insert(metal_archive_files::archive_file_name(&prefix, shard, kind.compute()));
                    }
                }
            }
        }
        names
    };
    // On, no direct compute, render or mesh archive is one of a run without it.
    let off = names(false, &[Compute, DirectCompute, Render, Mesh]);
    let on = names(true, &[DirectCompute, Render, Mesh]);
    assert!(on.is_disjoint(&off), "{:?}", on.intersection(&off).collect::<Vec<_>>());
    assert_eq!(names(true, &[Compute]), names(false, &[Compute]), "MSC compute archives hold no direct pipelines");
    // Native compares and ray queries together: no direct compute stem is one of
    // either alone or of neither.
    let direct = |native_fcmp, rays| {
        [false, true].map(|flags| archive_kind_prefix(DirectCompute, flags, false, native_fcmp, rays, false).into_owned())
    };
    let mut stems = HashSet::new();
    for native_fcmp in [false, true] {
        for rays in [false, true] {
            stems.extend(direct(native_fcmp, rays));
        }
    }
    assert_eq!(stems.len(), 8, "{stems:?}");
    assert_eq!(direct(true, true), ["compute-pso-dmsl-v2-rtopt2-nfcmp", "compute-pso-dmsl-v2-flags-rtopt2-nfcmp"]);
    assert_eq!(archive_kind_prefix(Compute, true, false, true, true, false), "compute-pso-flags", "MSC keeps its stem");
    // The threadgroup cap gives MSC's compute stems their own files, and only them.
    assert_eq!(archive_kind_prefix(Compute, false, true, false, false, false), "compute-pso-tgcap");
    assert_eq!(archive_kind_prefix(Compute, true, true, true, true, false), "compute-pso-flags-tgcap");
    for flags in [false, true] {
        assert_eq!(
            archive_kind_prefix(DirectCompute, flags, true, false, false, false),
            archive_kind_prefix(DirectCompute, flags, false, false, false, false),
            "direct compute ignores the cap"
        );
    }
    // The mesh threadgroup cap gives mesh stems their own files, and only them.
    for (flags, hints, native_fcmp, rays) in
        (0..16).map(|bits| (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0))
    {
        for kind in [Compute, DirectCompute, Render, Mesh] {
            let off = archive_kind_prefix(kind, flags, hints, native_fcmp, rays, false);
            assert_eq!(archive_stem(kind, flags, hints, native_fcmp, rays, false, false), off, "off keeps every stem");
            let on = archive_stem(kind, flags, hints, native_fcmp, rays, true, false);
            if matches!(kind, Mesh) {
                assert_ne!(on, off);
                assert!(on.contains("-mtcap"), "{on}");
                for other_hints in [false, true] {
                    for other_fcmp in [false, true] {
                        assert_ne!(on, archive_kind_prefix(Mesh, flags, other_hints, other_fcmp, rays, false), "{on}");
                    }
                }
            } else {
                assert_eq!(on, off, "every other kind ignores the mesh cap");
            }
        }
    }
    assert_eq!(archive_stem(Mesh, false, false, false, false, true, false), "mesh-pso-mtcap");
    assert_eq!(archive_stem(Mesh, false, true, true, false, true, false), "mesh-pso-hints-mtcap-nfcmp");
    assert_eq!(render_staging_prefix(false, false), "render-pso-", "off keeps its staging directory");
    assert_eq!(render_staging_prefix(true, false), "render-pso-nfcmp-");
    // VICTORY_SHADER_DIRECT_MSL_CS with an allow-list: a listed program's pipeline goes to
    // the `-n64` shards, one left out to the ordinary direct shards a run without it warmed.
    let list = super::super::metal_direct_msl::cs_narrow_for(Some("1"), Some("ffd9788b"));
    let stem = |hash: &str| {
        let narrow = super::super::metal_direct_msl::CsNarrow::for_program(list.as_ref(), hash).is_some();
        archive_kind_prefix(ArchiveKind::direct_compute(narrow, false), false, false, false, true, false).into_owned()
    };
    assert_eq!(stem("ffd9788ba9fec033"), "compute-pso-dmsl-v2-rtopt2-n64");
    assert_eq!(stem("7ec122fc9eedf367"), "compute-pso-dmsl-v2-rtopt2");
    assert_eq!(stem("7ec122fc9eedf367"), archive_kind_prefix(DirectCompute, false, false, false, true, false));

    let build = |native_fcmp| {
        let mut build = blake3::Hasher::new();
        build.update(b"build");
        hash_direct_native_fcmp(&mut build, native_fcmp);
        build.finalize()
    };
    assert_eq!(build(false), blake3::hash(b"build"), "off keeps its fingerprint");
    assert_ne!(build(true), build(false));
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("pso-failed.txt");
    let key = *blake3::hash(b"compute pipeline").as_bytes();
    let off = FailedPsos::load(Some(path.clone()), build(false));
    assert!(off.compile::<()>(key, || Err("newComputePipelineState: Error Domain=MTLLibraryErrorDomain Invalid".into())).is_err());
    assert!(FailedPsos::load(Some(path.clone()), build(false)).compile::<()>(key, || panic!("known failure retried")).is_err());
    let mut built = false;
    assert!(FailedPsos::load(Some(path), build(true)).compile(key, || {
        built = true;
        Ok::<_, String>(())
    }).is_ok());
    assert!(built, "direct MSL under native compares builds again");
}

/// W12-175: the discard-return archive key keeps the off key's first byte, and that byte
/// alone picks the render or mesh shard, so on and off must land in different files.
#[test]
fn discard_return_render_and_mesh_archives_are_files_of_their_own() {
    use super::ArchiveKind::{Compute, DirectCompute, Mesh, Render};
    use super::super::metal_direct_msl::discard_return_apart;
    let file = |kind: ArchiveKind, hints, native_fcmp, discard_return, key: PsoKey| {
        let prefix = archive_kind_prefix(kind, false, hints, native_fcmp, false, discard_return);
        metal_archive_files::archive_file_name(&prefix, archive_shard(key), kind.compute())
    };
    let mut on_files = HashSet::new();
    let mut off_files = HashSet::new();
    for seed in 0..=u8::MAX {
        let off = *blake3::hash(&[seed]).as_bytes();
        let on = discard_return_apart(off, true);
        assert_eq!(discard_return_apart(off, false), off, "off (unset) keeps the key");
        assert_eq!(archive_shard(on), archive_shard(off), "the shard index is the key's first byte");
        for kind in [Render, Mesh] {
            for hints in [false, true] {
                for native_fcmp in [false, true] {
                    let off_file = file(kind, hints, native_fcmp, false, off);
                    let on_file = file(kind, hints, native_fcmp, true, on);
                    assert_ne!(on_file, off_file);
                    assert!(on_file.contains("-dret"), "{on_file}");
                    off_files.insert(off_file);
                    on_files.insert(on_file);
                }
            }
        }
    }
    assert!(on_files.is_disjoint(&off_files), "{:?}", on_files.intersection(&off_files).collect::<Vec<_>>());
    assert_eq!(archive_kind_prefix(Render, false, false, false, false, false), "render-pso", "off keeps its stem");
    assert_eq!(archive_kind_prefix(Mesh, false, true, true, false, false), "mesh-pso-hints-nfcmp");
    assert_eq!(archive_kind_prefix(Render, false, true, true, false, true), "render-pso-hints-nfcmp-dret");
    assert_eq!(archive_kind_prefix(Mesh, false, false, false, false, true), "mesh-pso-dret");
    for flags in [false, true] {
        for kind in [Compute, DirectCompute] {
            assert_eq!(
                archive_kind_prefix(kind, flags, false, false, true, true),
                archive_kind_prefix(kind, flags, false, false, true, false),
                "compute archives hold no fragments",
            );
        }
    }
    assert_eq!(render_staging_prefix(false, true), "render-pso-dret-");
    assert_eq!(render_staging_prefix(true, true), "render-pso-nfcmp-dret-");
}

/// W12-222e: the launcher reads a cache as warmed only from the AIR shards a run opens
/// (`launcher/macos/src/air_shards.rs`, as `scripts/macos/compile_dmsl_air.py`
/// `usable_air_archive`). Its grammar takes every name [`archive_stem`] gives an AIR
/// shard, for every lever and pixel form, every shard and generation, and none of a shard
/// filled from source, nor a lever tag misspelled, repeated or out of the runtime's order.
#[test]
fn the_launcher_reads_every_air_shard_name_a_run_opens() {
    use super::ArchiveKind::*;
    use super::super::metal_direct_msl::fragment_archive_suffix_for;
    use super::super::metal_direct_msl::agx_fp16_sat::AgxFp16Sat;
    use super::super::metal_direct_msl::agx_uniform::AgxUniform;
    use super::super::metal_direct_msl::agx_vec_ballot::AgxVecBallotStages;
    use super::super::metal_direct_msl::bounds_v2::BoundsV2;
    use super::super::metal_direct_msl::bounds_v3::BoundsV3;
    use super::super::metal_direct_msl::fast_bounds::FastBounds;
    use super::super::metal_direct_msl::lean::Lean;
    use super::super::metal_direct_msl::remat_v3::RematV3;
    use super::super::metal_direct_msl::tex_read::{TexRead, TexReadOpt};
    use super::super::metal_direct_msl::typed_buf_cse::TypedBufCse;
    use super::super::metal_direct_msl_ps_forms::Forms;
    mod launcher {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../launcher/macos/src/air_shards.rs"));
    }
    let apply_suffixes = |kind: ArchiveKind,
                          stem: std::borrow::Cow<'static, str>,
                          bits: u16,
                          tr_mode: TexReadOpt|
     -> std::borrow::Cow<'static, str> {
        let b = |i: u16| (bits & (1 << i)) != 0;
        let lean = Lean { compute: b(0), fragment: b(0) };
        let fast_bounds = FastBounds { compute: b(1), fragment: b(1) };
        let bounds_v2 = BoundsV2 { compute: b(2), fragment: b(2) };
        let bounds_v3 = BoundsV3 { compute: b(10), fragment: b(10) };
        let tex_read = TexRead { compute: tr_mode, fragment: tr_mode };
        let bd = b(3);
        let remat_v3 = RematV3 {
            compute_mode: b(4).then_some("on"),
            fragment_mode: b(4).then_some("on"),
            compute_fold: b(4),
            fragment_fold: b(4),
        };
        let tbc = TypedBufCse { compute: b(5), fragment: b(5) };
        let agx_uniform = AgxUniform { compute: b(6), fragment: b(6) };
        let eslim = b(7);
        let agx_mode = if b(8) {
            victory_shader::emit::AgxFp16SatOpt::All
        } else {
            victory_shader::emit::AgxFp16SatOpt::Off
        };
        let agxfp = AgxFp16Sat { compute: agx_mode, fragment: agx_mode };
        let agxvb_mode = if b(9) {
            victory_shader::msl::AgxVecBallotOpt::All
        } else {
            victory_shader::msl::AgxVecBallotOpt::Off
        };
        let agxvb = AgxVecBallotStages { compute: agxvb_mode, fragment: agxvb_mode };
        let p = lean_archive_prefix(kind, stem, lean);
        let p = fast_bounds_archive_prefix(kind, p, fast_bounds);
        let p = bounds_v2_archive_prefix(kind, p, bounds_v2);
        let p = bounds_v3_archive_prefix(kind, p, bounds_v3);
        let p = tex_read_archive_prefix(kind, p, tex_read);
        let p = barrier_diet_archive_prefix(kind, p, bd);
        let p = remat_v3_archive_prefix(kind, p, remat_v3);
        let p = typed_buf_cse_archive_prefix(kind, p, tbc);
        let p = agx_uniform_archive_prefix(kind, p, agx_uniform);
        let p = agx_exchange_slim_archive_prefix(kind, p, eslim);
        let p = agx_fp16_sat_archive_prefix(kind, p, agxfp);
        agx_vec_ballot_archive_prefix(kind, p, agxvb)
    };
    let tr_modes = [TexReadOpt::Off, TexReadOpt::Hoist, TexReadOpt::Hw];
    let mut compute_accepted = 0usize;
    let mut graphics_accepted = 0usize;
    let mut refused = 0usize;
    // Exhaustive over all 2^11 x 3 = 6144 suffix combinations in canonical order:
    // -lean -fb -fb2 -fb3 (-trh|-tr) -bd -rv3 -tbc -agxun -eslim -agxfp -agxvb strictly before -air.
    for kind in [Compute, DirectCompute, DirectComputeNarrow, DirectComputeAir, DirectComputeNarrowAir] {
        let air = matches!(kind, DirectComputeAir | DirectComputeNarrowAir);
        for base in 0..8u8 {
            let (flags, native_fcmp, rays) = (base & 1 != 0, base & 2 != 0, base & 4 != 0);
            let stem = archive_stem(kind, flags, false, native_fcmp, rays, false, false);
            for bits in 0..2048u16 {
                for &tr_mode in &tr_modes {
                    let prefix = apply_suffixes(kind, stem.clone(), bits, tr_mode);
                    let shards: &[usize] = if bits == 0 || bits == 2047 { &[0, 1, 2, 3, 4, 5, 6, 7] } else { &[0] };
                    for &shard in shards {
                        let name = metal_archive_files::archive_file_name(&prefix, shard, true);
                        let read = launcher::compute_air_shard(&name) || launcher::graphics_air_shard(&name);
                        assert_eq!(read, air, "{name}");
                        assert!(!launcher::graphics_air_shard(&name.to_ascii_uppercase()), "{name}");
                        if air { compute_accepted += 1; } else { refused += 1; }
                    }
                }
            }
        }
    }
    let forms_all = [
        Forms { wave_first: false, compact: false },
        Forms { wave_first: true, compact: false },
        Forms { wave_first: false, compact: true },
        Forms { wave_first: true, compact: true },
    ];
    for kind in [Render, Mesh, RenderAir, MeshAir] {
        let mtcap_vals: &[bool] = if matches!(kind, Mesh | MeshAir) { &[false, true] } else { &[false] };
        for base in 0..8u8 {
            let (hints, native_fcmp, discard_return) = (base & 1 != 0, base & 2 != 0, base & 4 != 0);
            for &mesh_tg_cap in mtcap_vals {
                let stem = archive_stem(kind, false, hints, native_fcmp, false, mesh_tg_cap, discard_return);
                for fragment in [false, true] {
                    let air = kind.graphics_air() && fragment;
                    let form_list: &[Forms] = if fragment { &forms_all } else { &forms_all[..1] };
                    for &forms in form_list {
                        let suffix = fragment_archive_suffix_for(fragment, forms);
                        let base_prefix: std::borrow::Cow<'static, str> =
                            graphics_archive_prefix(&stem, &suffix, kind.graphics_air()).into();
                        for bits in 0..2048u16 {
                            for &tr_mode in &tr_modes {
                                let prefix = apply_suffixes(kind, base_prefix.clone(), bits, tr_mode);
                                let shards: &[usize] = if bits == 0 || bits == 2047 { &[0, 7] } else { &[0] };
                                for &shard in shards {
                                    let base_name = metal_archive_files::archive_file_name(&prefix, shard, false);
                                    let read = launcher::compute_air_shard(&base_name)
                                        || launcher::graphics_air_shard(&base_name);
                                    assert_eq!(read, air, "{base_name}");
                                    assert_eq!(launcher::graphics_air_shard(&base_name.to_ascii_uppercase()), air, "{base_name}");
                                    if air { graphics_accepted += 1; } else { refused += 1; }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // 2 direct-compute AIR kinds x 8 base stems x (2 x 8 + 2046 x 1) x 3 tr modes
    assert_eq!(compute_accepted, 2 * 8 * (2 * 8 + 2046) * 3);
    // (8 render + 16 mesh) base stems x 4 pixel forms x (2 x 2 + 2046 x 1) x 3 tr modes
    assert_eq!(graphics_accepted, (8 + 16) * 4 * (2 * 2 + 2046) * 3);
    assert!(refused > 0);
    for name in [
        "compute-pso-dmsl-v2-rtopt-air-0.metallib",
        "render-pso-dps-hints-air.g1.metallib",
        "compute-pso-dmsl-v2-n64-flags-air-0.metallib",
        "compute-pso-dmsl-v2-flags-flags-air-0.metallib",
        "mesh-pso-mtcap-hints-dps-air.metallib",
        "render-pso-mtcap-dps-air.metallib",
        "render-pso-dps-pscmp-pswf-air.metallib",
        "render-pso-dps-air-0.metallib",
        "compute-pso-dmsl-v2-lean-n64-air-0.metallib",
        "render-pso-dps-air-lean.metallib",
        "render-pso-dps-lean-pswf-air.metallib",
        "compute-pso-dmsl-v2-fb-lean-air-0.metallib",
        "compute-pso-dmsl-v2-air-fb-0.metallib",
        "render-pso-dps-air-fb.metallib",
        "render-pso-dps-fb-lean-air.metallib",
        "render-pso-dps-fb-pswf-air.metallib",
        "compute-pso-dmsl-v2-trh-tr-air-0.metallib",
        "compute-pso-dmsl-v2-eslim-agxun-air-0.metallib",
        "compute-pso-dmsl-v2-air-eslim-0.metallib",
        "render-pso-dps-agxun-tbc-air.metallib",
        "render-pso-dps-air-fb2.metallib",
        "compute-pso-dmsl-v2-psopt-air-0.metallib",
        "render-pso-dps-air-psopt.metallib",
        "render-pso-dps-psopt-agxvb-air.metallib",
    ] {
        assert!(!launcher::compute_air_shard(name) && !launcher::graphics_air_shard(name), "{name}");
    }
    for name in [
        "render-pso-dps-psopt-air.metallib",
        "render-pso-dps-agxvb-psopt-air-3.g2.metallib",
        "mesh-pso-hints-mtcap-dps-pswf-agxvb-psopt-air.metallib",
        "render-pso-dps-lean-fb-fb2-fb3-tr-bd-rv3-tbc-agxun-eslim-agxfp-agxvb-psopt-air.metallib",
        "mesh-pso-hints-mtcap-nfcmp-dret-dps-pswf-pscmp-lean-fb-fb2-fb3-trh-bd-rv3-tbc-agxun-eslim-agxfp-agxvb-psopt-air-7.g3.metallib",
    ] {
        assert!(launcher::graphics_air_shard(name), "{name}");
        assert!(!launcher::compute_air_shard(name), "{name}");
    }
    assert!(launcher::compute_air_shard(
        "compute-pso-dmsl-v2-flags-rtopt2-nfcmp-n64-lean-fb-fb2-fb3-tr-bd-rv3-tbc-agxun-eslim-agxfp-agxvb-air-0.metallib"
    ));
}

/// W12-222b: a direct compute pipeline from a `.dmsl.metallib` goes to `-air` shards, one
/// file apart from the shards of pipelines Metal built from the source, for every lever;
/// the source shards keep their names.
#[test]
fn air_direct_compute_archives_are_files_of_their_own() {
    use super::ArchiveKind::{DirectCompute, DirectComputeAir, DirectComputeNarrow, DirectComputeNarrowAir};
    assert_eq!(ArchiveKind::direct_compute(false, false) as u8, DirectCompute as u8);
    assert_eq!(ArchiveKind::direct_compute(true, false) as u8, DirectComputeNarrow as u8);
    assert_eq!(ArchiveKind::direct_compute(false, true) as u8, DirectComputeAir as u8);
    assert_eq!(ArchiveKind::direct_compute(true, true) as u8, DirectComputeNarrowAir as u8);
    for kind in [DirectCompute, DirectComputeNarrow, DirectComputeAir, DirectComputeNarrowAir] {
        assert!(kind.compute() && kind.direct());
    }
    assert!(!ArchiveKind::Compute.direct() && !ArchiveKind::Render.direct() && !ArchiveKind::Mesh.direct());
    let mut source_files = HashSet::new();
    let mut air_files = HashSet::new();
    for flags in [false, true] {
        for native_fcmp in [false, true] {
            for rays in [false, true] {
                for narrow in [false, true] {
                    let stem = |air| archive_kind_prefix(ArchiveKind::direct_compute(narrow, air), flags, false, native_fcmp, rays, false).into_owned();
                    let (source, air) = (stem(false), stem(true));
                    assert_eq!(air, format!("{source}-air"));
                    assert!(source.starts_with("compute-pso-dmsl-v2") && !source.contains("-air"), "{source}");
                    for shard in [0, 3] {
                        source_files.insert(metal_archive_files::archive_file_name(&source, shard, true));
                        air_files.insert(metal_archive_files::archive_file_name(&air, shard, true));
                    }
                }
            }
        }
    }
    assert!(source_files.is_disjoint(&air_files));
    assert_eq!(archive_kind_prefix(DirectComputeAir, false, false, false, false, false), "compute-pso-dmsl-v2-air");
    assert_eq!(archive_kind_prefix(DirectComputeNarrowAir, true, false, true, true, false), "compute-pso-dmsl-v2-flags-rtopt2-nfcmp-n64-air");
}

/// W12-222c: a render or mesh pipeline whose direct fragment came from its `.dmsl.metallib`
/// goes to `-dps…-air` shards, never to the `-dps` shard (nor its generations) of the same
/// levers that pipelines with a fragment built from source fill; those keep their names.
#[test]
fn air_direct_fragment_archives_are_files_of_their_own() {
    use super::ArchiveKind::{Mesh, MeshAir, Render, RenderAir};
    for (mesh, air, kind) in [(false, false, Render), (true, false, Mesh), (false, true, RenderAir), (true, true, MeshAir)] {
        let made = ArchiveKind::graphics(mesh, air);
        assert_eq!(made as u8, kind as u8);
        assert_eq!((made.mesh(), made.graphics_air()), (mesh, air));
        assert!(!made.compute() && !made.direct());
    }
    let mut source_files = HashSet::new();
    let mut air_files = HashSet::new();
    for hints in [false, true] {
        for native_fcmp in [false, true] {
            for mesh_tg_cap in [false, true] {
                for discard_return in [false, true] {
                    for suffix in ["-dps", "-dps-pswf", "-dps-pscmp", "-dps-pswf-pscmp"] {
                        for mesh in [false, true] {
                            let stem = |air| {
                                let kind = ArchiveKind::graphics(mesh, air);
                                let prefix = archive_stem(kind, false, hints, native_fcmp, false, mesh_tg_cap && mesh, discard_return);
                                super::graphics_archive_prefix(&prefix, suffix, air)
                            };
                            let (source, air) = (stem(false), stem(true));
                            assert_eq!(air, format!("{source}-air"));
                            assert!(!source.contains("-air") && source.ends_with(suffix), "{source}");
                            for shard in [0, 3] {
                                let (source, air) = (
                                    metal_archive_files::archive_file_name(&source, shard, false),
                                    metal_archive_files::archive_file_name(&air, shard, false),
                                );
                                // A source shard's generations (`<stem>.gN`) never name an AIR file.
                                assert!(!air.starts_with(&format!("{}.g", source.trim_end_matches(".metallib"))));
                                source_files.insert(source);
                                air_files.insert(air);
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(source_files.is_disjoint(&air_files));
    assert_eq!(super::graphics_archive_prefix("render-pso-hints-nfcmp", "-dps", true), "render-pso-hints-nfcmp-dps-air");
    assert_eq!(super::graphics_archive_prefix("mesh-pso", "-dps-pswf", true), "mesh-pso-dps-pswf-air");
    assert_eq!(super::graphics_archive_prefix("render-pso", "-dps", false), "render-pso-dps");
}

/// `VICTORY_SHADER_DIRECT_MSL_LEAN` (W12-227): a lean stage's archives are files of their own,
/// MSC's compute archives never move, and off every stem is as before.
#[test]
fn lean_direct_archives_are_files_of_their_own() {
    use super::super::metal_direct_msl::lean::Lean;
    use super::ArchiveKind::*;
    let all = [
        Lean::default(),
        Lean { compute: true, fragment: false },
        Lean { compute: false, fragment: true },
        Lean { compute: true, fragment: true },
    ];
    for kind in [
        Compute, DirectCompute, DirectComputeNarrow, DirectComputeAir, DirectComputeNarrowAir,
        Render, Mesh, RenderAir, MeshAir,
    ] {
        for flags in [false, true] {
            let stem = archive_stem(kind, flags, false, false, false, false, false);
            assert_eq!(lean_archive_prefix(kind, stem.clone(), Lean::default()), stem, "off keeps every stem");
            for lean in all {
                let got = lean_archive_prefix(kind, stem.clone(), lean);
                let on = match kind {
                    Compute => false,
                    DirectCompute | DirectComputeNarrow | DirectComputeAir | DirectComputeNarrowAir => lean.compute,
                    Render | Mesh | RenderAir | MeshAir => lean.fragment,
                };
                if on {
                    // W12-222j's AIR stems keep `-air` last: `-lean` goes before it.
                    let want = match stem.strip_suffix("-air") {
                        Some(source) => format!("{source}-lean-air"),
                        None => format!("{stem}-lean"),
                    };
                    assert_eq!(got, want);
                } else {
                    assert_eq!(got, stem, "{lean:?}");
                }
            }
        }
    }
    let lean = Lean { compute: true, fragment: true };
    assert_eq!(lean_archive_prefix(DirectCompute, "compute-pso-dmsl-v2".into(), lean), "compute-pso-dmsl-v2-lean");
    assert_eq!(lean_archive_prefix(Render, "render-pso-dret".into(), lean), "render-pso-dret-lean");
    assert_eq!(
        lean_archive_prefix(DirectComputeNarrowAir, "compute-pso-dmsl-v2-n64-air".into(), lean),
        "compute-pso-dmsl-v2-n64-lean-air"
    );
    assert_eq!(lean_archive_prefix(RenderAir, "render-pso-dps-pswf-air".into(), lean), "render-pso-dps-pswf-lean-air");
}

/// `VICTORY_SHADER_DMSL_FAST_BOUNDS` (W12-242): a fast-bounds stage's archives are files of
/// their own, apart from the lean ones too; MSC's compute archives never move, and off every
/// stem is as before.
#[test]
fn fast_bounds_direct_archives_are_files_of_their_own() {
    use super::super::metal_direct_msl::fast_bounds::FastBounds;
    use super::super::metal_direct_msl::lean::Lean;
    use super::ArchiveKind::*;
    let all = [
        FastBounds::default(),
        FastBounds { compute: true, fragment: false },
        FastBounds { compute: false, fragment: true },
        FastBounds { compute: true, fragment: true },
    ];
    for kind in [
        Compute, DirectCompute, DirectComputeNarrow, DirectComputeAir, DirectComputeNarrowAir,
        Render, Mesh, RenderAir, MeshAir,
    ] {
        for flags in [false, true] {
            let stem = archive_stem(kind, flags, false, false, false, false, false);
            assert_eq!(fast_bounds_archive_prefix(kind, stem.clone(), FastBounds::default()), stem, "off keeps every stem");
            for fb in all {
                let got = fast_bounds_archive_prefix(kind, stem.clone(), fb);
                let on = match kind {
                    Compute => false,
                    DirectCompute | DirectComputeNarrow | DirectComputeAir | DirectComputeNarrowAir => fb.compute,
                    Render | Mesh | RenderAir | MeshAir => fb.fragment,
                };
                if on {
                    // AIR stems keep `-air` last: `-fb` goes before it.
                    let want = match stem.strip_suffix("-air") {
                        Some(source) => format!("{source}-fb-air"),
                        None => format!("{stem}-fb"),
                    };
                    assert_eq!(got, want, "{fb:?}");
                } else {
                    assert_eq!(got, stem, "{fb:?}");
                }
            }
        }
    }
    let both = FastBounds { compute: true, fragment: true };
    let lean = Lean { compute: true, fragment: true };
    let stem = archive_stem(DirectCompute, false, false, false, false, false, false);
    let names = [
        stem.to_string(),
        lean_archive_prefix(DirectCompute, stem.clone(), lean).to_string(),
        fast_bounds_archive_prefix(DirectCompute, stem.clone(), both).to_string(),
        fast_bounds_archive_prefix(DirectCompute, lean_archive_prefix(DirectCompute, stem.clone(), lean), both).to_string(),
    ];
    for (i, a) in names.iter().enumerate() {
        for b in &names[i + 1..] {
            assert_ne!(a, b);
        }
    }
    assert_eq!(fast_bounds_archive_prefix(Render, "render-pso-dret-lean".into(), both), "render-pso-dret-lean-fb");
    assert_eq!(
        fast_bounds_archive_prefix(DirectComputeNarrowAir, "compute-pso-dmsl-v2-n64-lean-air".into(), both),
        "compute-pso-dmsl-v2-n64-lean-fb-air"
    );
    assert_eq!(
        fast_bounds_archive_prefix(RenderAir, "render-pso-dps-pswf-lean-air".into(), both),
        "render-pso-dps-pswf-lean-fb-air"
    );
}

/// `VICTORY_SHADER_DMSL_BOUNDS_V2` (W12-250): a bounds-v2 stage's archives carry `-fb2`,
/// apart from `-fb` and `-lean`; MSC's compute archives never move, and off keeps every stem.
#[test]
fn bounds_v2_direct_archives_are_files_of_their_own() {
    use super::super::metal_direct_msl::bounds_v2::BoundsV2;
    use super::ArchiveKind::*;
    let all = [
        BoundsV2::default(),
        BoundsV2 { compute: true, fragment: false },
        BoundsV2 { compute: false, fragment: true },
        BoundsV2 { compute: true, fragment: true },
    ];
    for kind in [
        Compute, DirectCompute, DirectComputeNarrow, DirectComputeAir, DirectComputeNarrowAir,
        Render, Mesh, RenderAir, MeshAir,
    ] {
        let stem = archive_stem(kind, false, false, false, false, false, false);
        assert_eq!(bounds_v2_archive_prefix(kind, stem.clone(), BoundsV2::default()), stem);
        for bv2 in all {
            let got = bounds_v2_archive_prefix(kind, stem.clone(), bv2);
            let on = match kind {
                Compute => false,
                DirectCompute | DirectComputeNarrow | DirectComputeAir | DirectComputeNarrowAir => bv2.compute,
                Render | Mesh | RenderAir | MeshAir => bv2.fragment,
            };
            let want = if on {
                match stem.strip_suffix("-air") {
                    Some(source) => format!("{source}-fb2-air"),
                    None => format!("{stem}-fb2"),
                }
            } else {
                stem.to_string()
            };
            assert_eq!(got, want, "{bv2:?}");
        }
    }
    let both = BoundsV2 { compute: true, fragment: true };
    assert_eq!(
        bounds_v2_archive_prefix(Render, "render-pso-dret-lean-fb".into(), both),
        "render-pso-dret-lean-fb-fb2"
    );
    assert_eq!(
        bounds_v2_archive_prefix(DirectComputeNarrowAir, "compute-pso-dmsl-v2-n64-lean-fb-air".into(), both),
        "compute-pso-dmsl-v2-n64-lean-fb-fb2-air"
    );
    assert_eq!(
        bounds_v2_archive_prefix(RenderAir, "render-pso-dps-pswf-lean-fb-air".into(), both),
        "render-pso-dps-pswf-lean-fb-fb2-air"
    );
}

/// `VICTORY_SHADER_DMSL_BOUNDS_V3` (W12-316): a bounds-v3 stage's archives carry `-fb3`,
/// apart from `-fb2`, `-fb`, and `-lean`; MSC's compute archives never move, and off keeps every stem.
#[test]
fn bounds_v3_direct_archives_are_files_of_their_own() {
    use super::super::metal_direct_msl::bounds_v3::BoundsV3;
    use super::ArchiveKind::*;
    let all = [
        BoundsV3::default(),
        BoundsV3 { compute: true, fragment: false },
        BoundsV3 { compute: false, fragment: true },
        BoundsV3 { compute: true, fragment: true },
    ];
    for kind in [
        Compute, DirectCompute, DirectComputeNarrow, DirectComputeAir, DirectComputeNarrowAir,
        Render, Mesh, RenderAir, MeshAir,
    ] {
        let stem = archive_stem(kind, false, false, false, false, false, false);
        assert_eq!(bounds_v3_archive_prefix(kind, stem.clone(), BoundsV3::default()), stem);
        for bv3 in all {
            let got = bounds_v3_archive_prefix(kind, stem.clone(), bv3);
            let on = match kind {
                Compute => false,
                DirectCompute | DirectComputeNarrow | DirectComputeAir | DirectComputeNarrowAir => bv3.compute,
                Render | Mesh | RenderAir | MeshAir => bv3.fragment,
            };
            let want = if on {
                match stem.strip_suffix("-air") {
                    Some(source) => format!("{source}-fb3-air"),
                    None => format!("{stem}-fb3"),
                }
            } else {
                stem.to_string()
            };
            assert_eq!(got, want, "{bv3:?}");
        }
    }
    let both = BoundsV3 { compute: true, fragment: true };
    assert_eq!(
        bounds_v3_archive_prefix(Render, "render-pso-dret-lean-fb-fb2".into(), both),
        "render-pso-dret-lean-fb-fb2-fb3"
    );
    assert_eq!(
        bounds_v3_archive_prefix(DirectComputeNarrowAir, "compute-pso-dmsl-v2-n64-lean-fb-fb2-air".into(), both),
        "compute-pso-dmsl-v2-n64-lean-fb-fb2-fb3-air"
    );
    assert_eq!(
        bounds_v3_archive_prefix(RenderAir, "render-pso-dps-pswf-lean-fb-fb2-air".into(), both),
        "render-pso-dps-pswf-lean-fb-fb2-fb3-air"
    );
}

#[test]
fn agx_uniform_archives_are_stage_gated_and_place_tag_before_air() {
    use super::super::metal_direct_msl::agx_uniform::AgxUniform;
    use victory_shader::emit::AgxSpillUniform;
    use ArchiveKind::{Compute, DirectComputeNarrowAir, Render, RenderAir};
    mod launcher {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../launcher/macos/src/air_shards.rs"));
    }
    let both = AgxUniform { compute: true, fragment: true };
    let compute_only = AgxUniform { compute: true, fragment: false };
    let spill_only = AgxUniform::from_values(true, true, AgxSpillUniform::Spill);
    assert_eq!(spill_only, AgxUniform::default(), "spill-only does not tag Direct MSL archives");
    assert_eq!(
        agx_uniform_archive_prefix(Compute, "compute-pso".into(), both),
        "compute-pso"
    );
    assert_eq!(
        agx_uniform_archive_prefix(Render, "render-pso-dret-lean-fb".into(), compute_only),
        "render-pso-dret-lean-fb"
    );
    assert_eq!(
        agx_uniform_archive_prefix(DirectComputeNarrowAir, "compute-pso-dmsl-v2-n64-lean-fb-air".into(), spill_only),
        "compute-pso-dmsl-v2-n64-lean-fb-air"
    );
    let comp = agx_uniform_archive_prefix(
        DirectComputeNarrowAir,
        "compute-pso-dmsl-v2-n64-lean-fb-air".into(),
        both,
    );
    assert_eq!(comp, "compute-pso-dmsl-v2-n64-lean-fb-agxun-air");
    assert!(launcher::compute_air_shard(&format!("{comp}-0.metallib")), "{comp}");
    let rend = agx_uniform_archive_prefix(
        RenderAir,
        "render-pso-dps-pswf-lean-fb-air".into(),
        both,
    );
    assert_eq!(rend, "render-pso-dps-pswf-lean-fb-agxun-air");
    assert!(launcher::graphics_air_shard(&format!("{rend}.metallib")), "{rend}");
}
