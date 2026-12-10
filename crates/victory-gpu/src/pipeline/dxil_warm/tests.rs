use super::*;
use crate::pipeline::tests::pixel_container;
use victory_shader::FourCC;

fn args(list: &[&str]) -> Vec<OsString> {
    list.iter().map(OsString::from).collect()
}

fn options(jobs: usize, timeout: Duration) -> Options {
    Options {
        corpus: vec!["corpus".into()],
        out: "out".into(),
        jobs: NonZeroUsize::new(jobs).unwrap(),
        timeout,
        used_graphics: None,
        quad_mask_twins: false,
    }
}

#[test]
fn parses_both_flag_spellings_and_defaults() {
    let parsed = parse_args(args(&[
        "--corpus", "a", "--corpus=b", "--out", "cache", "--jobs=3", "--timeout-secs", "7",
        "--used-graphics=recipes", "--quad-mask-twins",
    ]));
    assert_eq!(
        parsed,
        Ok(Command::Warm(Options {
            corpus: vec!["a".into(), "b".into()],
            out: "cache".into(),
            jobs: NonZeroUsize::new(3).unwrap(),
            timeout: Duration::from_secs(7),
            used_graphics: Some("recipes".into()),
            quad_mask_twins: true,
        }))
    );

    let Ok(Command::Warm(defaults)) = parse_args(args(&["--corpus", "a", "--out", "c"])) else {
        panic!("expected a warm command");
    };
    let cores = std::thread::available_parallelism().unwrap_or(NonZeroUsize::new(4).unwrap());
    assert_eq!(defaults.jobs, cores);
    assert_eq!(defaults.timeout, DEFAULT_TIMEOUT);
    assert_eq!((defaults.used_graphics, defaults.quad_mask_twins), (None, false));

    assert_eq!(parse_args(args(&["--help"])), Ok(Command::Help));
    assert_eq!(parse_args(args(&["--corpus", "a", "-h"])), Ok(Command::Help));
}

#[test]
fn rejects_missing_and_malformed_arguments() {
    let bad: [&[&str]; 11] = [
        &[],
        &["--out", "c"],
        &["--corpus", "a"],
        &["--corpus"],
        &["--corpus", "a", "--out", "c", "--jobs", "0"],
        &["--corpus", "a", "--out", "c", "--jobs", "many"],
        &["--corpus", "a", "--out", "c", "--timeout-secs", "0"],
        &["--corpus", "a", "--out", "c", "--frobnicate"],
        &["--corpus", "a", "--out", "c", "positional"],
        &["--corpus", "a", "--out", "c", "--used-graphics"],
        &["--corpus", "a", "--out", "c", "--quad-mask-twins=1"],
    ];
    for list in bad {
        assert!(parse_args(args(list)).is_err(), "{list:?}");
    }
}

#[test]
fn collect_finds_unique_containers_cut_to_size_and_skips_as_warm_does() {
    let dir = tempfile::tempdir().unwrap();
    let container = pixel_container(false);
    let size = u32::from_le_bytes(container[0x18..0x1c].try_into().unwrap()) as usize;
    let mut archive = b"junk DXBC that is no container".to_vec();
    archive.extend(&container);
    archive.extend(b"tail");
    archive.extend(&container);
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    std::fs::write(dir.path().join("sub").join("shaders.rpf"), &archive).unwrap();
    std::fs::write(dir.path().join("copy.bin"), &container).unwrap();
    std::fs::write(dir.path().join("skipped.DDS"), &container).unwrap();

    let (shaders, scan) = collect(&[dir.path().to_owned()]).unwrap();
    assert_eq!(shaders.len(), 1);
    assert_eq!(&shaders[0].bytes[..], &container[..size]);
    assert_eq!(shaders[0].stage, HwStage::Ps);
    assert_eq!(shaders[0].hash, blake3::hash(&container[..size]));
    assert!(shaders[0].variant == PixelVariant::default());
    assert_eq!(scan, Scan { files: 2, skipped: 1, duplicates: 2, other_stages: 0, errors: 0 });

    assert!(collect(&[dir.path().join("missing")]).is_err());
}

/// Every container at its declared size, as `victory warm` cuts it; a shader dump's
/// zero padding may be part of what the title passed, so that file is warmed whole too.
#[test]
fn collect_cuts_to_the_declared_size_and_keeps_a_zero_padded_dump_whole_too() {
    let dir = tempfile::tempdir().unwrap();
    let mut padded = pixel_container(false);
    let size = u32::from_le_bytes(padded[0x18..0x1c].try_into().unwrap()) as usize;
    padded.extend([0; 13]);
    let file = dir.path().join("0123456789abcdef.pixel.cdxil");
    std::fs::write(&file, &padded).unwrap();

    let (shaders, scan) = collect(&[file]).unwrap();
    assert_eq!(shaders.len(), 2);
    assert_eq!(&shaders[0].bytes[..], &padded[..size]);
    assert_eq!(shaders[0].hash, blake3::hash(&padded[..size]));
    assert_eq!(&shaders[1].bytes[..], &padded[..]);
    assert_eq!(shaders[1].hash, blake3::hash(&padded));
    assert!(shaders.iter().all(|shader| shader.stage == HwStage::Ps));
    assert_eq!(scan.files, 1);

    // Other bytes after the container are not the shader's: only the declared size.
    let mut trailer = pixel_container(false);
    trailer.extend(b"\0\0trailer");
    assert_eq!(containers_in(&trailer), [&trailer[..size]]);

    // Two containers in one file: each cut to its own size.
    let mut two = padded.clone();
    two.extend(pixel_container(true));
    assert!(containers_in(&two).iter().all(|bytes| bytes.len() < two.len()));
    assert_eq!(containers_in(&two)[0], &padded[..size]);
}

/// A program made from loose pieces keeps it in a `VPCS` part, not `DXIL`.
#[test]
fn collect_takes_containers_of_pieces() {
    let dir = tempfile::tempdir().unwrap();
    let mut pieces = pixel_container(false);
    let at = Container::parse(&pieces).unwrap().part(FourCC::DXIL).unwrap().offset;
    pieces[at..at + 4].copy_from_slice(&FourCC::PIECES.0);
    assert!(Container::parse(&pieces).unwrap().part(FourCC::DXIL).is_none());
    std::fs::write(dir.path().join("pieces.cdxil"), &pieces).unwrap();

    let (shaders, scan) = collect(&[dir.path().to_owned()]).unwrap();
    assert_eq!(scan.other_stages, 0);
    assert_eq!(shaders.len(), 1);
    assert_eq!(shaders[0].stage, HwStage::Ps);
    assert_eq!(shaders[0].hash, blake3::hash(&pieces));
}

fn fake_shaders(n: u8) -> Arc<Vec<Shader>> {
    Arc::new(
        (0..n)
            .map(|i| {
                let bytes = vec![i];
                Shader { hash: blake3::hash(&bytes), stage: HwStage::Cs, bytes: bytes.into(), variant: PixelVariant::default() }
            })
            .collect(),
    )
}

#[test]
fn runner_tallies_outcomes_and_keeps_going_past_a_panic() {
    fn warm(bytes: &[u8], _: PixelVariant) -> Result<Warmed, String> {
        match bytes[0] {
            0 => Ok(Warmed::Hit),
            1 => Err("refused".into()),
            2 => panic!("boom"),
            3 => Ok(Warmed::NotWritten("lost".into())),
            _ => Ok(Warmed::Translated),
        }
    }
    let shaders = fake_shaders(7);
    let done = run_jobs(&shaders, 3, DEFAULT_TIMEOUT, warm, &mut |_| {});
    let summary =
        Summary::new(&shaders, &done, Scan::default(), Variants::default(), &options(3, DEFAULT_TIMEOUT), Duration::ZERO);
    assert_eq!(
        (summary.total, summary.hits, summary.translated, summary.failed, summary.write_failed),
        (7, 1, 3, 2, 1)
    );
    assert_eq!((summary.timed_out, summary.not_run, summary.slow), (0, 0, 0));
    assert!(summary.failures.iter().any(|(_, error)| error.contains("boom")));
    assert!(summary.failures.iter().any(|(hash, error)| error == "refused" && *hash == shaders[1].name()));
    assert!(summary.failures.iter().any(|(hash, error)| error.contains("no cache entry at lost") && *hash == shaders[3].name()));
    assert_eq!(summary.exit_code(), 1, "an entry that did not reach the disk fails the run");
    assert_eq!(summary.slowest.len(), 7);
    assert!(summary.slowest.windows(2).all(|pair| pair[0].ms >= pair[1].ms));
}

#[test]
fn refusals_alone_leave_the_exit_code_clean() {
    fn warm(bytes: &[u8], _: PixelVariant) -> Result<Warmed, String> {
        if bytes[0] == 0 { Err("refused".into()) } else { Ok(Warmed::Translated) }
    }
    let shaders = fake_shaders(3);
    let done = run_jobs(&shaders, 2, DEFAULT_TIMEOUT, warm, &mut |_| {});
    let summary =
        Summary::new(&shaders, &done, Scan::default(), Variants::default(), &options(2, DEFAULT_TIMEOUT), Duration::ZERO);
    assert_eq!((summary.failed, summary.translated, summary.exit_code()), (1, 2, 0));
}

#[test]
fn runner_logs_slow_shaders_and_gives_up_once_every_worker_is_stuck() {
    // Worker A: shader 0 (slow, finishes), then 5. Worker B: 1, 2, 3, then 4, which hangs.
    fn warm(bytes: &[u8], _: PixelVariant) -> Result<Warmed, String> {
        match bytes[0] {
            0 => std::thread::sleep(Duration::from_millis(600)),
            1..=3 => std::thread::sleep(Duration::from_millis(150)),
            4 => std::thread::sleep(Duration::from_secs(30)),
            _ => {}
        }
        Ok(Warmed::Translated)
    }
    let timeout = Duration::from_millis(500);
    let shaders = fake_shaders(6);
    let mut lines = Vec::new();
    let started = Instant::now();
    let done = run_jobs(&shaders, 2, timeout, warm, &mut |line| lines.push(line));
    assert!(started.elapsed() < Duration::from_secs(10), "the hung shader was waited for");
    assert_eq!(done[4].outcome, Outcome::TimedOut);
    assert_eq!(done[0].outcome, Outcome::Warmed(Warmed::Translated));
    let logged = |words: &[&str]| lines.iter().any(|line| words.iter().all(|w| line.contains(w)));
    assert!(logged(&["slow", &shaders[0].name(), "finished", "ms="]), "{lines:#?}");
    assert!(logged(&["giving up", &shaders[4].name()]), "{lines:#?}");

    let summary = Summary::new(&shaders, &done, Scan::default(), Variants::default(), &options(2, timeout), started.elapsed());
    assert_eq!((summary.translated, summary.timed_out, summary.not_run, summary.failed, summary.slow), (5, 1, 0, 0, 1));
    assert!(summary.slowest.iter().any(|s| s.outcome == "timed_out" && s.hash == shaders[4].name()));
    assert_eq!(summary.exit_code(), 1);
}

/// One worker hung on the first shader while the second is still queued: the
/// warmer gives up promptly instead of waiting for the queue to drain.
#[test]
fn runner_gives_up_a_hung_worker_with_shaders_still_queued() {
    fn warm(bytes: &[u8], _: PixelVariant) -> Result<Warmed, String> {
        if bytes[0] == 0 {
            std::thread::sleep(Duration::from_secs(30));
        }
        Ok(Warmed::Translated)
    }
    let timeout = Duration::from_millis(100);
    let shaders = fake_shaders(2);
    let mut lines = Vec::new();
    let started = Instant::now();
    let done = run_jobs(&shaders, 1, timeout, warm, &mut |line| lines.push(line));
    assert!(started.elapsed() < Duration::from_secs(5), "waited for the hung shader: {lines:#?}");
    assert_eq!(done[0].outcome, Outcome::TimedOut);
    assert_eq!(done[1].outcome, Outcome::NotRun);
    let logged = |words: &[&str]| lines.iter().any(|line| words.iter().all(|w| line.contains(w)));
    assert!(logged(&["giving up", &shaders[0].name()]), "{lines:#?}");
    assert!(logged(&["1 queued shaders not run"]), "{lines:#?}");

    let summary = Summary::new(&shaders, &done, Scan::default(), Variants::default(), &options(1, timeout), started.elapsed());
    assert_eq!((summary.timed_out, summary.not_run, summary.translated), (1, 1, 0));
    assert_eq!(summary.exit_code(), 1);
    assert!(summary.slowest.iter().all(|s| s.outcome != "not_run"));
}

#[test]
fn summary_is_one_line_of_escaped_json() {
    let summary = Summary {
        total: 3,
        hits: 1,
        translated: 1,
        failed: 1,
        write_failed: 0,
        timed_out: 0,
        not_run: 0,
        slow: 0,
        elapsed_secs: 1.5,
        jobs: 24,
        scan: Scan { files: 2, ..Scan::default() },
        variants: Variants { recorded: 4, extra: 2, quad_mask: 1, rectangle_skipped: 1, missing_pixel: 3 },
        slowest: vec![Slow { hash: "0123456789abcdef".into(), stage: "pixel", ms: 12.34, outcome: "translated" }],
        failures: vec![("fedcba9876543210".into(), "bad \"op\"\nhere\\".into())],
    };
    let json = summary.to_json();
    assert!(!json.contains('\n'));
    assert_eq!(
        json,
        concat!(
            r#"{"total":3,"hits":1,"translated":1,"failed":1,"write_failed":0,"timed_out":0,"#,
            r#""not_run":0,"slow":0,"elapsed_secs":1.500,"jobs":24,"#,
            r#""scan":{"files":2,"skipped":0,"duplicates":0,"other_stages":0,"errors":0},"#,
            r#""variants":{"recorded":4,"extra":2,"quad_mask":1,"rectangle_skipped":1,"missing_pixel":3},"#,
            r#""slowest":[{"hash":"0123456789abcdef","stage":"pixel","ms":12.3,"outcome":"translated"}],"#,
            r#""failures":[{"hash":"fedcba9876543210","error":"bad \"op\"\nhere\\"}]}"#
        )
    );
    assert_eq!(summary.exit_code(), 0);
}

/// The body of `fn <name>` in `source`, up to its closing brace.
fn body<'a>(source: &'a str, signature: &str) -> &'a str {
    let rest = source.split_once(signature).unwrap_or_else(|| panic!("no {signature}")).1;
    &rest[..rest.find("\n}\n").expect("a closing brace")]
}

/// The settings warming translates under are the native Metal backend's, set
/// before the cache opens, with no D3D12 device asked (read from the sources:
/// setting them here would change translations of tests running beside).
#[test]
fn metal_target_matches_the_native_metal_backend_and_is_set_first() {
    let backend = include_str!("../../backend/metal_render.rs");
    let configure = body(backend, "pub(crate) fn configure_shader_target() {");
    assert!(configure.contains("crate::pipeline::dxil_warm::set_metal_shader_target();"));

    let warm = include_str!("../dxil_warm.rs");
    let setter = body(warm, "pub(crate) fn set_metal_shader_target() {");
    for setting in [
        "set_host_max_wave(32)",
        "set_host_f64(false)",
        "set_host_native_f16(true)",
        "set_host_sampler_bias(true)",
        "set_host_const_window(true)",
        "set_host_shared_size_queries(true)",
        "set_cvt_lean(",
        "set_poison_bounds(",
        "set_zero_sign(",
        "own_index_waterfall::set_on(",
        "set_rt_m2(",
        "set_rt_first_hit(",
    ] {
        assert!(setter.contains(setting), "{setting}");
    }
    let target = body(warm, "pub(crate) fn metal_target() -> Result<MetalTarget, String> {");
    for text in [configure, setter, target] {
        assert!(!text.contains("probe_view_limit") && !text.contains("set_view_heap_limit"));
    }
    assert!(target.contains("set_metal_shader_target();") && target.contains("mode().renders()"));

    let run = body(warm, "pub fn run(");
    assert!(run.find("metal_target()").unwrap() < run.find("open_cache(").unwrap());
    let main = body(warm, "pub fn main(");
    let forced = main.find(r#"set_var("VICTORY_METAL", "render")"#).expect("the Metal backend forced on Windows");
    assert!(forced < main.find("run(&options").unwrap());
}

/// Each shader's own and the recorded forms of its draws, once each.
#[test]
fn recorded_forms_add_integer_and_masked_pixel_forms_once() {
    let shader = |byte: u8, stage| Shader {
        hash: blake3::hash(&[byte]),
        stage,
        bytes: vec![byte].into(),
        variant: PixelVariant::default(),
    };
    let base = || vec![shader(0, HwStage::Vs), shader(1, HwStage::Ps), shader(2, HwStage::Ms), shader(3, HwStage::Cs)];
    let shaders = base();
    let (vs, ps, ms) = (shaders[0].recipe_hash(), shaders[1].recipe_hash(), shaders[2].recipe_hash());
    // BGRA8Unorm (80) and RGBA32Uint (123) in slot 2.
    let integer = [80, 0, 123, 0, 0, 0, 0, 0];
    let plain = [80, 0, 0, 0, 0, 0, 0, 0];
    let records = [
        RecordedPixel { primary: vs, pixel: ps, colors: integer, rects: false },
        RecordedPixel { primary: vs, pixel: ps, colors: integer, rects: false },
        RecordedPixel { primary: ms, pixel: ps, colors: plain, rects: false },
        RecordedPixel { primary: vs, pixel: ps, colors: integer, rects: true },
        RecordedPixel { primary: vs, pixel: 0xdead, colors: integer, rects: false },
        RecordedPixel { primary: vs, pixel: vs, colors: integer, rects: false },
    ];
    let integer_form = PixelVariant { integer_targets: 0b100, ..PixelVariant::default() };

    let mut warmed = base();
    let counts = add_pixel_variants(&mut warmed, &records, false);
    assert_eq!(counts, Variants { recorded: 3, extra: 1, quad_mask: 0, rectangle_skipped: 1, missing_pixel: 2 });
    assert_eq!(warmed.len(), 5);
    assert!(warmed[4].variant == integer_form && warmed[4].hash == warmed[1].hash);
    assert_eq!(warmed[4].name(), format!("{}+int04", &warmed[1].hash.to_hex()[..16]));

    // The masked twin of the vertex pipeline's form; the mesh pipeline has none.
    let mut warmed = base();
    let counts = add_pixel_variants(&mut warmed, &records, true);
    assert_eq!(counts, Variants { recorded: 3, extra: 2, quad_mask: 1, rectangle_skipped: 1, missing_pixel: 2 });
    let forms: Vec<PixelVariant> = warmed[4..].iter().map(|s| s.variant).collect();
    assert!(forms == [integer_form, PixelVariant { quad_mask: true, ..integer_form }]);
    assert!(warmed[5].name().ends_with("+int04+mask"));
}

/// A mesh draw recorded before a vertex draw of the same pixel form: the form once,
/// and the vertex draw's masked twin all the same.
#[test]
fn masked_twin_does_not_depend_on_recipe_order() {
    let shader = |byte: u8, stage| Shader {
        hash: blake3::hash(&[byte]),
        stage,
        bytes: vec![byte].into(),
        variant: PixelVariant::default(),
    };
    let mut warmed = vec![shader(0, HwStage::Vs), shader(1, HwStage::Ps), shader(2, HwStage::Ms)];
    let (vs, ps, ms) = (warmed[0].recipe_hash(), warmed[1].recipe_hash(), warmed[2].recipe_hash());
    let integer = [80, 0, 123, 0, 0, 0, 0, 0];
    let records = [
        RecordedPixel { primary: ms, pixel: ps, colors: integer, rects: false },
        RecordedPixel { primary: vs, pixel: ps, colors: integer, rects: false },
    ];
    let counts = add_pixel_variants(&mut warmed, &records, true);
    assert_eq!(counts, Variants { recorded: 1, extra: 2, quad_mask: 1, rectangle_skipped: 0, missing_pixel: 0 });
    let integer_form = PixelVariant { integer_targets: 0b100, ..PixelVariant::default() };
    let forms: Vec<PixelVariant> = warmed[3..].iter().map(|s| s.variant).collect();
    assert!(forms == [integer_form, PixelVariant { quad_mask: true, ..integer_form }]);
    assert!(warmed[3..].iter().all(|s| s.hash == warmed[1].hash));
}

/// Where a run's `shader_cache::host_shader` keeps `container` in the form of
/// `options` (integer targets, rectangle) and `quad_mask`, worked out again from the
/// recipe (`build`, `build_for`, `cache_input`, converter `shader.dxil` v1,
/// `Cache::path_for`): a changed recipe fails here instead of leaving warmed caches unread.
fn runtime_entry_path(root: &Path, container: &[u8], options: [u8; 2], quad_mask: bool) -> PathBuf {
    use victory_shader::emit;

    struct Runtime;
    impl victory_pipeline::Converter for Runtime {
        fn id(&self) -> &'static str {
            "shader.dxil"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
            unreachable!("only keys")
        }
    }

    let mut hash = blake3::Hasher::new();
    for source in victory_shader::dxil_sources().chain([include_str!("../../shader_cache.rs")]) {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
    hash.update(victory_shader::DEPENDENCY_HASH.as_bytes());
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    for n in [
        emit::loop_limit(),
        emit::view_heap_limit(),
        emit::host_max_wave(),
        u32::from(emit::host_sampler_bias()),
        u32::from(emit::host_const_window()),
        u32::from(emit::group_sync()),
        emit::shader_opt(),
        u32::from(emit::early_depth()),
    ] {
        hash.update(&n.to_le_bytes());
    }
    shader_cache::hash_switches(&mut hash, shader_cache::TRANSLATION_SWITCHES, |name| std::env::var_os(name));
    if emit::spill_diet_v2() {
        hash.update(b"VICTORY_SHADER_SPILL_DIET_V2=1\0");
        hash.update(&[u8::from(emit::host_shared_size_queries())]);
    }
    if emit::rt_diet() {
        hash.update(b"VICTORY_SHADER_RT_DIET=1\0");
    }
    if let Some(proven) = emit::wave32_proven_key() {
        hash.update(b"VICTORY_SHADER_WAVE32_PROVEN=");
        hash.update(proven.as_bytes());
        hash.update(&[0]);
    }
    if emit::mesh_alike() {
        hash.update(b"VICTORY_SHADER_MESH_ALIKE=1\0");
    }
    if emit::poison_exact() {
        hash.update(b"VICTORY_SHADER_POISON_EXACT=1\0");
        hash.update(&[u8::from(emit::host_shared_size_queries())]);
    }
    if let Some(v2) = emit::wave32_proven_v2_key() {
        hash.update(b"VICTORY_SHADER_WAVE32_PROVEN_V2=");
        hash.update(v2.as_bytes());
        hash.update(&[0]);
    }
    if let Some(lds_v2) = emit::wave32_lds_v2_key() {
        hash.update(b"VICTORY_SHADER_WAVE32_LDS_V2=");
        hash.update(lds_v2.as_bytes());
        hash.update(&[0]);
    }
    if let Some(v3) = emit::wave32_proven_v3_key() {
        hash.update(b"VICTORY_SHADER_WAVE32_PROVEN_V3=");
        hash.update(v3.as_bytes());
        hash.update(&[0]);
    }
    if let Some(mode) = emit::remat_v2_key() {
        hash.update(b"VICTORY_SHADER_REMAT_V2=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
    if let Some(mode) = emit::wave64_barrier_diet_key() {
        hash.update(b"VICTORY_SHADER_WAVE64_BARRIER_DIET=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
    if let Some(mode) = emit::remat_v3_ir_key() {
        hash.update(b"VICTORY_SHADER_REMAT_V3=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
    if emit::typed_buf_cse() {
        hash.update(b"VICTORY_SHADER_TYPED_BUF_CSE=1\0");
    }
    if emit::typed_buf_v2() {
        hash.update(b"VICTORY_SHADER_TYPED_BUF_V2=1\0");
    }
    if emit::ps_opt_v1() {
        hash.update(b"VICTORY_SHADER_PS_OPT_V1=1\0");
    }
    if let Some(mode) = emit::agx_spill_uniform_dxil_key() {
        hash.update(b"VICTORY_SHADER_AGX_SPILL_UNIFORM=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
    if let Some(mode) = victory_shader::agx_exchange_slim::mode().key() {
        hash.update(b"VICTORY_SHADER_AGX_EXCHANGE_SLIM=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
    if let Some(mode) = emit::agx_fp16_sat_opt_key() {
        hash.update(b"VICTORY_SHADER_AGX_FP16_SAT_OPT=");
        hash.update(mode.as_bytes());
        hash.update(&[0]);
    }
    let mut build = *hash.finalize().as_bytes();
    let choice = container
        .get(..32)
        .filter(|header| header.starts_with(b"DXBC"))
        .and_then(|header| emit::paired_choice(header[4..20].try_into().unwrap()));
    if let Some(choice) = choice {
        let label: &[u8] = match choice {
            emit::PairedChoice::Wide => b"selected paired wave64 v1",
            emit::PairedChoice::Explicit => b"selected paired wave64 explicit v2",
        };
        build = *blake3::keyed_hash(&build, label).as_bytes();
    }
    if quad_mask {
        build = *blake3::keyed_hash(&build, b"pixel quad mask v1").as_bytes();
    }
    let input = [&build[..], &options, container].concat();
    let hex = victory_pipeline::CacheKey::new(&Runtime, &input).to_hex();
    root.join(&hex[..2]).join(&hex[2..])
}

fn entries(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        if entry.path().is_dir() {
            files.extend(entries(&entry.path()));
        } else {
            files.push(entry.path());
        }
    }
    files.sort();
    files
}

/// A `used-graphics-recipes.v1` of pixel forms (`metal_graphics_recipes` checks
/// `recorded_pixels` against its own writer).
fn write_recipes(path: &Path, records: &[(u64, u64, [u32; 8], bool)]) {
    let mut contents = RECIPES_HEADER.to_vec();
    for &(primary, pixel, colors, rects) in records {
        let start = contents.len();
        contents.push(RECIPE_PIXEL | if rects { RECIPE_RECTS } else { 0 });
        contents.extend(primary.to_le_bytes());
        contents.extend(pixel.to_le_bytes());
        contents.extend([0; 32]);
        for word in [0, 0].into_iter().chain(colors).chain([0; 32]) {
            contents.extend(u32::to_le_bytes(word));
        }
        let checksum = blake3::hash(&contents[start..]);
        contents.extend(&checksum.as_bytes()[..4]);
    }
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, contents).unwrap();
}

/// Sets `mode` on `root` and every folder under it.
#[cfg(unix)]
fn set_dir_modes(root: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    for entry in std::fs::read_dir(root).unwrap().flatten() {
        if entry.path().is_dir() {
            set_dir_modes(&entry.path(), mode);
        }
    }
    std::fs::set_permissions(root, std::fs::Permissions::from_mode(mode)).unwrap();
}

// One test: the runtime's cache is process-wide (`use_shader_cache` takes the first
// folder). Off Windows only: there the runtime's pipeline tests translate through it.
#[cfg(unix)]
#[test]
fn warms_recorded_pixel_forms_into_the_runtime_layout_and_fails_entries_not_written() {
    let corpus = tempfile::tempdir().unwrap();
    let out = tempfile::tempdir().unwrap();
    let container = pixel_container(false);
    std::fs::write(corpus.path().join("shader.cdxil"), &container).unwrap();
    // A Metal run drew the pixel shader with an integer second target (RGBA8Uint, 73),
    // as a rectangle with it, and with plain targets.
    let pixel = u64::from_str_radix(&blake3::hash(&container).to_hex()[..16], 16).unwrap();
    let integer = [80, 73, 0, 0, 0, 0, 0, 0];
    write_recipes(
        &default_recipes(out.path()),
        &[(1, pixel, integer, false), (1, pixel, integer, true), (1, pixel, [80, 0, 0, 0, 0, 0, 0, 0], false)],
    );
    let options = Options {
        corpus: vec![corpus.path().to_owned()],
        out: out.path().to_owned(),
        jobs: NonZeroUsize::new(2).unwrap(),
        timeout: DEFAULT_TIMEOUT,
        used_graphics: None,
        quad_mask_twins: false,
    };
    // (the settings left as this process has them: see `metal_target_matches_the_native_metal_backend_and_is_set_first`)
    open_cache(&options.out, &MetalTarget(())).unwrap();

    let mut lines = Vec::new();
    let first = warm_corpus(&options, warm_shader, &mut |line| lines.push(line)).unwrap();
    assert_eq!(
        (first.total, first.translated, first.hits, first.failed, first.write_failed, first.exit_code()),
        (2, 2, 0, 0, 0, 0),
        "{}",
        first.to_json()
    );
    assert_eq!(first.variants, Variants { recorded: 3, extra: 1, quad_mask: 0, rectangle_skipped: 1, missing_pixel: 0 });
    assert!(lines.iter().any(|line| line.contains("1 extra pixel forms")), "{lines:#?}");
    let root = out.path().join("shaders");
    let default = runtime_entry_path(&root, &container, [0, 0], false);
    let integer_entry = runtime_entry_path(&root, &container, [0b10, 0], false);
    assert_ne!(default, integer_entry);
    let integer_form = PixelVariant { integer_targets: 0b10, ..PixelVariant::default() };
    assert_eq!(shader_cache::entry_path(&container, integer_form), Some(integer_entry.clone()), "the runtime's lookup");
    assert_eq!(shader_cache::entry_path(&container, PixelVariant::default()), Some(default.clone()));
    let mut expected = vec![default.clone(), integer_entry.clone()];
    expected.sort();
    assert_eq!(entries(&root), expected, "one entry per form, under the runtime's keys");
    let (plain, integer_bytes) = (std::fs::read(&default).unwrap(), std::fs::read(&integer_entry).unwrap());
    assert!(plain.starts_with(b"VSH1") && integer_bytes.starts_with(b"VSH1"));
    assert_ne!(plain, integer_bytes, "the integer-target form is its own translation");

    let second = warm_corpus(&options, warm_shader, &mut |_| {}).unwrap();
    assert_eq!((second.total, second.translated, second.hits, second.failed), (2, 0, 2, 0), "{}", second.to_json());
    assert_eq!(entries(&root), expected);
    assert_eq!(std::fs::read(&default).unwrap(), plain);

    // A cache that refuses the write: translated, but not warmed. The dump's declared
    // size is the shader above, whose default entry is damaged there: no hit (the runtime
    // translates it again and cannot replace the entry); its integer form is a hit; the
    // padded whole is a new shader that cannot be written.
    let other = tempfile::tempdir().unwrap();
    let mut padded = pixel_container(false);
    padded.extend([0; 8]);
    std::fs::write(other.path().join("other.cdxil"), padded).unwrap();
    let options = Options { corpus: vec![other.path().to_owned()], ..options };
    std::fs::write(&default, b"VSH1 broken").unwrap();
    set_dir_modes(&root, 0o555);
    let probe = root.join("probe");
    let refused = std::fs::write(&probe, b"").is_err();
    let _ = std::fs::remove_file(&probe);
    let unwritten = refused.then(|| warm_corpus(&options, warm_shader, &mut |_| {}).unwrap());
    set_dir_modes(&root, 0o755);
    let Some(unwritten) = unwritten else {
        eprintln!("the cache folder took a write while read-only (run as root?): write failures not checked");
        return;
    };
    assert_eq!(
        (unwritten.total, unwritten.translated, unwritten.hits, unwritten.write_failed),
        (3, 0, 1, 2),
        "{}",
        unwritten.to_json()
    );
    assert_eq!(unwritten.exit_code(), 1);
    let damaged = format!("no cache entry at {}", default.display());
    assert!(unwritten.failures.iter().any(|(_, error)| error.contains(&damaged)), "{:?}", unwritten.failures);
    assert_eq!(entries(&root), expected);
    assert_eq!(std::fs::read(&default).unwrap(), b"VSH1 broken");
}
