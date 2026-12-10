use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

use victory_game::pso_state::GraphicsDesc;
use victory_metal::msc::{Converted, Stage};
use victory_shader::HwStage;

use super::{
    CACHED_PSO_FAILURE, Device, MODE, Mode, ON_WORKER, PipelineCompiler, PsoKey,
    STATS, UsedShaders, compute_pso_key, configure_cache, convert_with_cache, msc_cache_dir,
};
use crate::backend::metal_archive_files::{WARM_CHECKPOINT_INTERVAL, should_checkpoint};
use crate::backend::metal_compile_stats::compile_progress;
use crate::backend::metal_direct_msl::DirectSource;
use crate::backend::metal_direct_msl_cache::emit_only_for;
use crate::backend::metal_render::{GraphicsWarmJob, configure_shader_target};
use crate::backend::metal_warm_report::{BuildError, LIMIT_MARKER, RECORD_LIMIT, Refusal, Replay};
use crate::pipeline::{Shader, precompiled};
use crate::shader_cache::{self, PixelVariant};

enum PsoJob {
    Compute {
        hash: blake3::Hash,
        key: PsoKey,
        shader: Converted,
        /// The program's direct MSL (`VICTORY_SHADER_DIRECT_MSL=1`, it printed).
        direct: Option<DirectSource>,
    },
    Graphics {
        source: u64,
        job: Box<GraphicsWarmJob>,
    },
}

impl PsoJob {
    fn compile(&self, compiler: &PipelineCompiler) -> Result<(), (PsoKey, BuildError)> {
        match self {
            Self::Compute { key, shader, direct, hash } => {
                // The direct pipeline goes to its own archive shards (`compute-pso-dmsl-v2`);
                // one Metal refuses is counted and logged, and the run keeps MSC's, which
                // is warmed below either way.
                if let Some(source) = direct {
                    let made = compiler.direct_compute_pso(*key, source, shader, true);
                    crate::backend::metal_direct_msl::made(made, &hash.to_hex()[..16]);
                }
                compiler
                    .failures
                    .compile_with(
                        *key,
                        || {
                            compiler
                                .compute_pso(*key, shader, true)
                                .map_err(|error| BuildError::new("pipeline", "compute_pso", error))
                        },
                        || BuildError::new("pipeline", "failure_cache", CACHED_PSO_FAILURE),
                    )
                    .map(drop)
                    .map_err(|error| (*key, error))
            }
            Self::Graphics { job, .. } => job.compile(compiler),
        }
    }

    fn emit_only(&self) -> Result<bool, (PsoKey, BuildError)> {
        match self {
            Self::Compute { .. } => Ok(false),
            Self::Graphics { job, .. } => job.emit_only(),
        }
    }

    fn refusal<'a>(&'a self, attempt: PsoKey, error: &'a BuildError) -> Refusal<'a> {
        let attempt = blake3::Hash::from_bytes(attempt);
        match self {
            Self::Compute { hash, .. } => Refusal {
                kind: "compute",
                key: *hash,
                attempt,
                source: None,
                shaders: None,
                error,
            },
            Self::Graphics { source, job } => Refusal {
                kind: "graphics",
                key: blake3::Hash::from_bytes(job.key),
                attempt,
                source: Some(*source),
                shaders: Some(job.shader_hashes()),
                error,
            },
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Progress {
    total: usize,
    done: usize,
    translated: usize,
    vmsc: usize,
    triangle_attribute_libraries: usize,
    /// Pixel programs whose direct MSL fragment `.vmsl` entry holds a source, read from disk
    /// or written there (`VICTORY_SHADER_DIRECT_MSL_PS=1`).
    direct_fragments: usize,
    /// Graphics PSO variants whose direct MSL fragment `.vmsl` was emitted in
    /// `VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY=1` mode.
    direct_graphics_variants: usize,
    pso: usize,
    refused: usize,
    scan_complete: bool,
}

impl Progress {
    fn refuse(&mut self, refusal: Refusal<'_>) {
        self.refused += 1;
        if self.refused <= RECORD_LIMIT {
            println!("{refusal}");
        } else if self.refused == RECORD_LIMIT + 1 {
            println!("{LIMIT_MARKER}\t{RECORD_LIMIT}");
        }
    }

    fn print(self, hits: u64) {
        let Self {
            total,
            done,
            translated,
            vmsc,
            triangle_attribute_libraries: _,
            direct_fragments: _,
            direct_graphics_variants: _,
            pso,
            refused,
            scan_complete,
        } = self;
        let percent = (100 * done).checked_div(total).unwrap_or(usize::from(scan_complete) * 100);
        let scanning = if scan_complete { "" } else { "  scanning" };
        println!(
            "[{done:>6}/{total}] {percent:>3}%  translated={translated}  vmsc={vmsc}  pso={pso}  hits={hits}  refused={refused}{scanning}"
        );
    }
}

/// Receives title shader containers from the offline scanner.
pub struct MetalWarmer<'a> {
    manifest: Option<UsedShaders>,
    replay: Option<&'a Replay>,
    seen: Mutex<HashSet<blake3::Hash>>,
    progress: &'a Mutex<Progress>,
    jobs: Option<SyncSender<PsoJob>>,
    plan: super::super::metal_pso_manifest::WarmExecutionPlan,
    graphics_seen: Mutex<HashSet<PsoKey>>,
    recipes: super::super::metal_graphics_recipes::UsedGraphics,
    pso_manifest: super::super::metal_pso_manifest::PsoManifest,
}

impl MetalWarmer<'_> {
    /// Populates the DXIL and Metal shader caches for a shader found in a title;
    /// a container without a vertex, pixel, compute or mesh program is skipped.
    /// Call from CPU workers. Compute jobs wait here if the PSO queue fills up.
    ///
    /// The container's native program is parsed once, here: its stage, and on
    /// a DXIL cache miss the emitter (and the triangle attribute linkage),
    /// read that parse. The code is decoded only for a shader this admits;
    /// its DXIL time includes the parse.
    pub fn shader(&self, container: &[u8]) {
        let start = Instant::now();
        let Ok(parsed) = crate::pipeline::frontend::Program::parse(container) else {
            return;
        };
        let parse_time = start.elapsed();
        let (name, stage) = match parsed.program.stage {
            HwStage::Cs => ("compute", Stage::Compute),
            HwStage::Vs => ("vertex", Stage::Vertex),
            HwStage::Ps => ("pixel", Stage::Fragment),
            HwStage::Ms => ("mesh", Stage::Mesh),
            _ => return,
        };
        let hash = parsed.hash;
        let hex = hash.to_hex();
        let short = &hex[..16];
        if let Some(manifest) = &self.manifest {
            let wanted = match stage {
                Stage::Compute => manifest.prewarm_compute(short),
                _ => manifest.is_manifest_shader(name, short),
            };
            if !wanted {
                return;
            }
        }
        if !self.replay.is_none_or(|replay| replay.take(hash))
            || !self.seen.lock().unwrap().insert(hash)
        {
            return;
        }
        self.progress.lock().unwrap().total += 1;

        let result: Result<bool, BuildError> = (|| {
            let (frontend, translation) =
                crate::pipeline::translate_parsed(container, parsed, parse_time, PixelVariant::default());
            let translation = translation.map_err(|error| BuildError::new("translation", "shader_dxil", error))?;
            self.progress.lock().unwrap().translated += 1;
            let triangle_attributes = translation.triangle_attributes;
            let host = crate::pipeline::warm_host(container, &frontend, translation)
                .map_err(|(step, error)| BuildError::new("translation", step, error))?;
            // (a program `VICTORY_MSC_BOUNDS_SHADERS` lists converts as at run time)
            let compat = crate::msc_bounds::compat(crate::msc_bounds::listed(short));
            let shader = convert_with_cache(&host, stage, true, compat)
                .map_err(|error| BuildError::new("msc", "shader_conversion", error))?;
            // With `VICTORY_SHADER_DIRECT_MSL=1`, the `.vmsl` entry the runtime reads (the
            // same call, the same key); `None` with the switch off.
            let direct = (stage == Stage::Compute)
                .then(|| {
                    crate::backend::metal_direct_msl::source(container, frontend.program(container).ok(), short, &host, &shader)
                })
                .flatten();
            // With `VICTORY_SHADER_DIRECT_MSL_PS=1`, the pixel program's fragment `.vmsl` entry
            // (default variant) the runtime reads; a refusal is an entry too and never fails
            // the MSC warm, nor does an entry that was not written (counted only when the
            // entry holds a source). A pixel program linked through triangle attributes takes
            // no direct fragment at run time.
            let direct_fragment = stage == Stage::Fragment
                && !triangle_attributes
                && crate::backend::metal_direct_msl::warm_fragment(
                    container,
                    short,
                    &host,
                    &shader,
                    frontend.program(container).map_or(true, |program| program.wave64),
                );
            {
                let mut progress = self.progress.lock().unwrap();
                progress.vmsc += 1;
                progress.triangle_attribute_libraries += usize::from(triangle_attributes);
                progress.direct_fragments += usize::from(direct_fragment);
            }
            if stage == Stage::Compute
                && self.plan.enqueues_compute_pso()
                && let Some(jobs) = &self.jobs
            {
                jobs.send(PsoJob::Compute {
                    hash,
                    key: compute_pso_key(short),
                    shader,
                    direct,
                })
                .map_err(|_| {
                    BuildError::new("admission", "workers_stopped", "Metal PSO workers stopped")
                })?;
                return Ok(true);
            }
            Ok(false)
        })();

        match result {
            Ok(true) => {} // The PSO worker tallies completion.
            Ok(false) => self.progress.lock().unwrap().done += 1,
            Err(error) => {
                let mut progress = self.progress.lock().unwrap();
                progress.refuse(Refusal {
                    kind: name,
                    key: hash,
                    attempt: hash,
                    source: None,
                    shaders: None,
                    error: &error,
                });
                progress.done += 1;
            }
        }
    }

    /// Skip unrelated archive records before decoding or unpacking for replay.
    pub fn wants_graphics_record(&self, source: u64) -> bool {
        self.replay
            .is_none_or(|replay| replay.wants_graphics_record(source))
    }

    /// Queue a decoded graphics PSO with its saved or declared variants.
    ///
    /// A record without a pixel program is a mesh pipeline warmed only with
    /// VICTORY_METAL_MESH_COMPACT_ALWAYS on: its compacted mesh program's DXIL and
    /// MSC cache entries. Its pipeline has no fragment, so it stays out of the
    /// binary archives (`render_archive_slot`).
    pub fn graphics(
        &self,
        source: u64,
        state: &GraphicsDesc,
        primary: Vec<u8>,
        pixel: Option<Vec<u8>>,
    ) -> Result<(), String> {
        let Some(jobs) = &self.jobs else {
            return Ok(());
        };
        use crate::pipeline::mesh_compact;
        if pixel.is_none() && !mesh_compact::warms_fragmentless(mesh_compact::mode(), state.mesh) {
            return Ok(());
        }
        let stage = if state.mesh { "mesh" } else { "vertex" };
        let mut shaders = vec![Shader::for_warmup(stage, primary)];
        shaders.extend(pixel.map(|pixel| Shader::for_warmup("pixel", pixel)));
        if let Some(manifest) = &self.manifest
            && !shaders
                .iter()
                .any(|s| manifest.is_manifest_shader(s.stage, &s.hash))
        {
            return Ok(());
        }
        let color_outputs = shaders.get(1).and_then(|ps| ps.translated()).and_then(|t| t.host.color_targets());
        let input = precompiled::state_of(state).metal_input();
        for job in GraphicsWarmJob::jobs(shaders, input, &self.recipes, color_outputs) {
            if self
                .replay
                .is_none_or(|replay| replay.take(blake3::Hash::from_bytes(job.key)))
                && self.graphics_seen.lock().unwrap().insert(job.key)
            {
                self.progress.lock().unwrap().total += 1;
                let attempt = job.key;
                if let Err(mpsc::SendError(job)) = jobs.send(PsoJob::Graphics {
                    source,
                    job: Box::new(job),
                }) {
                    let error = BuildError::new(
                        "admission",
                        "workers_stopped",
                        "Metal PSO workers stopped",
                    );
                    let mut progress = self.progress.lock().unwrap();
                    progress.refuse(job.refusal(attempt, &error));
                    progress.done += 1;
                    return Err(error.detail);
                }
            }
        }
        Ok(())
    }

    /// Full `[u8; 32]` BLAKE3 shader container hashes referenced by
    /// `<cache_dir>/metal/pso-manifest.v2` (empty when absent, empty, or
    /// `VICTORY_METAL_PSO_MANIFEST` is off).
    pub fn manifest_wanted_hashes(&self) -> HashSet<[u8; 32]> {
        self.pso_manifest
            .wanted_hashes(crate::backend::metal_render::omit_unused_ds())
    }

    /// Replays every entry of `<cache_dir>/metal/pso-manifest.v2` directly
    /// through [`GraphicsWarmJob`] using its exact recorded `PipelineStateInput`,
    /// `GraphicsVariant`, `masked`, and `depthless` flags (respecting
    /// `OMIT_UNUSED_DS`) — in both `VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY=1` and
    /// full `warm --metal`.
    pub fn replay_pso_manifest(
        &self,
        lookup: &dyn Fn(&[u8; 32]) -> Option<Vec<u8>>,
    ) -> Result<usize, String> {
        use super::super::metal_pso_manifest::replay_manifest_entries;
        if self.jobs.is_none() && !self.plan.emit_only {
            return Ok(0);
        }
        let allow_depthless = crate::backend::metal_render::omit_unused_ds();
        replay_manifest_entries(&self.pso_manifest, allow_depthless, lookup, |entry, primary, pixel| {
            let mut shaders = vec![Shader::for_warmup(entry.primary_stage.as_str(), primary)];
            shaders.extend(pixel.map(|pixel| Shader::for_warmup("pixel", pixel)));
            if let Some(manifest) = &self.manifest
                && !shaders
                    .iter()
                    .any(|s| manifest.is_manifest_shader(s.stage, &s.hash))
            {
                return Ok(false);
            }
            let job = GraphicsWarmJob::from_manifest_entry(shaders, &entry);
            if !self
                .replay
                .is_none_or(|replay| replay.take(blake3::Hash::from_bytes(job.key)))
                || !self.graphics_seen.lock().unwrap().insert(job.key)
            {
                return Ok(false);
            }
            self.progress.lock().unwrap().total += 1;
            let attempt = job.key;
            if let Some(jobs) = &self.jobs {
                if let Err(mpsc::SendError(job)) = jobs.send(PsoJob::Graphics {
                    source: 0,
                    job: Box::new(job),
                }) {
                    let error = BuildError::new(
                        "admission",
                        "workers_stopped",
                        "Metal PSO workers stopped",
                    );
                    let mut progress = self.progress.lock().unwrap();
                    progress.refuse(job.refusal(attempt, &error));
                    progress.done += 1;
                    return Err(error.detail);
                }
            } else {
                let result = job.emit_only();
                let mut progress = self.progress.lock().unwrap();
                match result {
                    Ok(direct_fragment) => {
                        progress.direct_graphics_variants += usize::from(direct_fragment);
                    }
                    Err((attempt, error)) => {
                        let pso_job = PsoJob::Graphics {
                            source: 0,
                            job: Box::new(job),
                        };
                        progress.refuse(pso_job.refusal(attempt, &error));
                    }
                }
                progress.done += 1;
            }
            Ok(true)
        })
    }
}

/// Warms the Metal caches on Wine, using the same target and cache keys as
/// native Metal rendering. The scanner owns its CPU workers and may call
/// [`MetalWarmer::shader`] concurrently while it walks the title's files.
pub fn warm_metal(
    shader_cache_dir: PathBuf,
    manifest: Option<&Path>,
    pso_workers: Option<usize>,
    scan: impl FnOnce(&MetalWarmer<'_>) -> Result<(), String>,
) -> Result<(), String> {
    let replay = std::env::var_os("VICTORY_METAL_WARM_REPLAY")
        .map(|path| Replay::read(Path::new(&path), pso_workers.is_some()))
        .transpose()?;
    let manifest = manifest
        .map(|path| UsedShaders::read(path).map_err(|e| format!("reading {}: {e}", path.display())))
        .transpose()?;
    if victory_metal::sys::symbol(b"MSC_Compile\0").is_null() {
        return Err(
            "Metal Shader Converter is unavailable. Stage victorymetal.dll in Wine.".into(),
        );
    }
    if *MODE.get_or_init(|| Mode::Render) != Mode::Render {
        return Err("Metal warming must start before the runtime selects a GPU backend".into());
    }
    configure_shader_target();
    configure_cache(shader_cache_dir.with_file_name("metal"));
    if msc_cache_dir().is_none() {
        return Err("Metal shader cache directory unavailable".into());
    }
    shader_cache::use_shader_cache(shader_cache_dir);
    STATS.start();
    // Offline warming fills the archives: no AIR library here expects a hit in them.
    crate::backend::metal_direct_msl::mark_warming();

    let emit_only = emit_only_for(std::env::var("VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY").ok().as_deref());
    let plan = super::super::metal_pso_manifest::WarmExecutionPlan::new(emit_only, pso_workers);
    if emit_only {
        tracing::info!("VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY=1: pure CPU DXIL + direct MSL emission (skipping Metal device, archives, and PSO compilation)");
    }

    let compiler = if plan.opens_metal_device() {
        Some(Device::first().map(PipelineCompiler::new).map_err(|e| e.to_string())?)
    } else {
        None
    };
    if let Some(compiler) = &compiler
        && compiler.archive_directory.is_none()
    {
        return Err("Metal pipeline archive directory unavailable".into());
    }
    let progress = Mutex::new(Progress::default());
    let hits = || compile_progress().cache_hits + shader_cache::counts().0;

    thread::scope(|scope| -> Result<(), String> {
        let (stop, stopped) = mpsc::channel::<()>();
        let progress_sample = &progress;
        let checkpoint_compiler = compiler.as_ref();
        let progress_worker = scope.spawn(move || {
            let mut last = None;
            let mut last_checkpoint = Instant::now();
            while matches!(
                stopped.recv_timeout(Duration::from_secs(1)),
                Err(RecvTimeoutError::Timeout)
            ) {
                let current = (*progress_sample.lock().unwrap(), hits());
                if last != Some(current) {
                    current.0.print(current.1);
                    last = Some(current);
                }
                if let Some(compiler) = checkpoint_compiler
                    && should_checkpoint(last_checkpoint.elapsed(), WARM_CHECKPOINT_INTERVAL)
                {
                    last_checkpoint = Instant::now();
                    let _pool = victory_metal::Pool::new();
                    compiler.flush_archives(false, false);
                }
            }
        });

        let result = thread::scope(|scope| -> Result<(), String> {
            let jobs = if plan.spawns_graphics_workers() {
                let workers = plan
                    .worker_count
                    .unwrap()
                    .clamp(1, super::super::metal_shader_worker::MAX_WORKERS);
                if let Some(compiler) = compiler.as_ref()
                    && workers > 1
                {
                    super::super::metal_pso_worker::allow_concurrent_compilation(&compiler.device);
                }
                let (send, recv) = mpsc::sync_channel::<PsoJob>(workers * 2);
                let recv = std::sync::Arc::new(Mutex::new(recv));
                let compiler_ref = compiler.as_ref();
                for index in 0..workers {
                    let recv = recv.clone();
                    let progress = &progress;
                    thread::Builder::new()
                        .name(format!("metal-warm-pso-{index}"))
                        .spawn_scoped(scope, move || {
                            victory_metal::thread_qos::own_thread_start();
                            ON_WORKER.set(true);
                            loop {
                                let job = recv.lock().unwrap().recv();
                                let Ok(job) = job else { break };
                                if let Some(compiler) = compiler_ref {
                                    let _pool = victory_metal::Pool::new();
                                    let result = job.compile(compiler);
                                    let mut progress = progress.lock().unwrap();
                                    match result {
                                        Ok(_) => progress.pso += 1,
                                        Err((attempt, error)) => {
                                            progress.refuse(job.refusal(attempt, &error))
                                        }
                                    }
                                    progress.done += 1;
                                } else {
                                    let result = job.emit_only();
                                    let mut progress = progress.lock().unwrap();
                                    match result {
                                        Ok(direct_fragment) => {
                                            progress.direct_graphics_variants +=
                                                usize::from(direct_fragment);
                                        }
                                        Err((attempt, error)) => {
                                            progress.refuse(job.refusal(attempt, &error))
                                        }
                                    }
                                    progress.done += 1;
                                }
                            }
                        })
                        .map_err(|e| format!("starting Metal PSO worker: {e}"))?;
                }
                drop(recv);
                Some(send)
            } else {
                None
            };

            let result = scan(&MetalWarmer {
                manifest,
                replay: replay.as_ref(),
                seen: Mutex::default(),
                progress: &progress,
                jobs,
                plan,
                graphics_seen: Mutex::default(),
                recipes: super::super::metal_graphics_recipes::UsedGraphics::open(
                    super::metal_cache_dir().map(|dir| dir.join("used-graphics-recipes.v1")),
                ),
                pso_manifest: super::super::metal_pso_manifest::PsoManifest::open(
                    super::metal_cache_dir()
                        .filter(|_| super::super::metal_pso_manifest::enabled())
                        .map(|dir| dir.join("pso-manifest.v2")),
                ),
            });
            progress.lock().unwrap().scan_complete = true;
            result
        });
        drop(stop);
        progress_worker.join().unwrap();
        let saved = compiler
            .as_ref()
            .is_none_or(|compiler| compiler.flush_archives(true, false));
        result?;
        if !saved {
            return Err("saving Metal pipeline archives failed".into());
        }
        Ok(())
    })?;
    let progress = progress.into_inner().unwrap();
    progress.print(hits());
    if progress.triangle_attribute_libraries != 0 {
        println!("Triangle attribute fragment libraries ready for linkage: {}", progress.triangle_attribute_libraries);
    }
    if progress.direct_fragments != 0 {
        println!("Direct MSL fragment sources ready for linkage: {}", progress.direct_fragments);
    }
    if progress.direct_graphics_variants != 0 {
        println!("Direct MSL graphics fragment variants emitted: {}", progress.direct_graphics_variants);
    }
    if let Some(replay) = replay {
        println!(
            "warm-replay-v1\tpipeline_ready={}\tshader_only_ready={}\trefused={}",
            progress.pso, progress.done - progress.refused - progress.pso, progress.refused
        );
        replay.check()?;
        if progress.refused != 0 {
            return Err(format!(
                "{} replayed warm jobs were refused",
                progress.refused
            ));
        }
    }
    Ok(())
}
