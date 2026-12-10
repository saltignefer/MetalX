//! Pipelines: the PSO compiler and its binary archives, the PSO failure cache, Metal Shader Converter
//! conversion with its disk cache and census, static sampler tables, render pipeline descriptors.
use super::*;

pub(crate) fn begin_pso_frame(frame: u64) {
    if let Some(Some(backend)) = BACKEND.get() {
        backend.pso_compiler.begin_frame(frame);
    }
}

impl MetalBackend {
    /// Both native and D3D12-backed dispatches wait for the same PSO per shader.
    pub(crate) fn compute_pipeline_shader(&self, shader: &Arc<Shader>) -> Outcome<MetalCompute> {
        let _stage = super::metal_frame_profile::scope(super::metal_frame_profile::Stage::PsoLookup);
        let fast_mode = super::metal_plan_pso_depth_fast::mode();
        if fast_mode == super::metal_plan_pso_depth_fast::Mode::On
            && let Some(pso) = shader.metal_compute_pso.get()
        {
            super::metal_plan_pso_depth_fast::note_pso_l1_hit();
            return Ok(Arc::clone(pso));
        }
        let key = compute_pso_key(&shader.hash);
        let outcome = self.compiler.compute.request_blocking(key, &self.pso_compiler, || {
            let shader = shader.clone();
            Ok(self.compiler.prepare_compute(key, None, false, move || convert_compute(&shader)))
        });
        match fast_mode {
            super::metal_plan_pso_depth_fast::Mode::Off => {}
            super::metal_plan_pso_depth_fast::Mode::On => {
                super::metal_plan_pso_depth_fast::note_pso_l1_miss();
                if let Ok(ref pso) = outcome {
                    let _ = shader.metal_compute_pso.set(Arc::clone(pso));
                }
            }
            super::metal_plan_pso_depth_fast::Mode::Shadow => {
                if let Some(cached) = shader.metal_compute_pso.get() {
                    super::metal_plan_pso_depth_fast::note_pso_l1_hit();
                    if outcome.as_ref().is_ok_and(|pso| !Arc::ptr_eq(cached, pso)) {
                        super::metal_plan_pso_depth_fast::note_mismatch("compute_pso_l1");
                    }
                } else {
                    super::metal_plan_pso_depth_fast::note_pso_l1_miss();
                    if let Ok(ref pso) = outcome {
                        let _ = shader.metal_compute_pso.set(Arc::clone(pso));
                    }
                }
            }
        }
        outcome
    }

    /// The pipeline a dispatch of `p` recorded now runs (`VICTORY_AB`'s side, [`ab_shader`]).
    pub(crate) fn compute_pipeline(&self, p: &HostPipeline) -> Outcome<MetalCompute> {
        let stage = p.stages.first().filter(|_| p.compute).ok_or(Unavailable::Refused)?;
        self.compute_pipeline_side(&stage.shader, ab_shader::dispatch_side(&stage.shader))
    }

    pub(in crate::backend) fn request_archive_save(&self) {
        if let Err(error) = self.archive_saver.request(|| {
            let compiler = Arc::clone(&self.compiler);
            let used_shaders = Arc::clone(&self.used_shaders);
            let used_graphics = Arc::clone(&self.used_graphics);
            let pso_manifest = Arc::clone(&self.pso_manifest);
            move || {
                used_shaders.flush(false);
                used_graphics.flush(false);
                pso_manifest.flush(false);
                compiler.flush_archives(false, false);
            }
        }) {
            tracing::warn!(%error, "Metal archive saver could not start");
        }
    }

    /// Points `c`'s static samplers' table at a table of `samplers`, the
    /// static samplers it was converted with after `root_params` root
    /// parameters ([`super::metal_static_samplers`]). Shaders with the same
    /// samplers share one table.
    /// `shader` (its MSC cache key) names it in the misses' log.
    pub(crate) fn bind_static_samplers(&self, c: &mut Converted, root_params: usize, samplers: &[StaticSampler], shader: &str) {
        use super::metal_static_samplers::{MISSES, Miss};
        if samplers.is_empty() {
            return;
        }
        let Some(index) = super::metal_static_samplers::table_index(&c.top_level, root_params) else {
            MISSES.record(Miss::NoTableSlot, shader, samplers.len(), samplers.len());
            return;
        };
        match self.static_sampler_table(samplers) {
            Some((va, null)) if c.top_level.set_u64(index, va) => {
                if null > 0 {
                    MISSES.record(Miss::NullSampler, shader, samplers.len(), null);
                }
            }
            _ => {
                MISSES.record(Miss::TableFailed, shader, samplers.len(), samplers.len());
            }
        }
    }

    /// The table of `samplers` and how many of its entries are null (sampler
    /// states that could not be made). A table is made once per set of
    /// samplers, null entries included: Metal refuses the same description
    /// again, and the rest of the table still serves.
    fn static_sampler_table(&self, samplers: &[StaticSampler]) -> Option<(u64, usize)> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const SLAB_BYTES: usize = 64 << 10;
        let words: Vec<[u32; 13]> = samplers.iter().map(super::metal_static_samplers::words).collect();
        if words.is_empty() || words.len() * size_of::<DescriptorEntry>() > SLAB_BYTES {
            return None;
        }
        if let Some(&table) = STATIC_SAMPLER_TABLES.lock().unwrap_or_else(|e| e.into_inner()).by_words.get(&words) {
            return Some(table);
        }
        let entries: Vec<DescriptorEntry> =
            words.iter().map(|w| self.sampler_entry(w).unwrap_or(DescriptorEntry::NULL)).collect();
        let null = entries.iter().filter(|e| e.gpu_va == 0).count();
        let biased = words.iter().filter(|w| f32::from_bits(w[4]) != 0.0).count();
        let mut tables = STATIC_SAMPLER_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&table) = tables.by_words.get(&words) {
            return Some(table);
        }
        let need = entries.len() * size_of::<DescriptorEntry>();
        if tables.slabs.last().is_none_or(|s| s.used + need > SLAB_BYTES) {
            // SAFETY: a fresh zeroed allocation, never freed: the tables
            // live as long as the pipelines that point at them.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), SLAB_BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if mem.is_null() {
                return None;
            }
            // SAFETY: as above.
            let buffer = unsafe { self.device.wrap(mem, SLAB_BYTES as u64) }.ok()?;
            // Resident before any GPU use: committed with the next command buffer.
            self.chunks.lock().unwrap_or_else(|e| e.into_inner()).residency().add(&[buffer.residency_allocation()]);
            tables.slabs.push(StaticSamplerSlab { cpu: mem as usize, buffer, used: 0 });
        }
        let slab = tables.slabs.last_mut()?;
        let at = slab.used;
        // SAFETY: `at + need` is inside the slab; no GPU work reads these
        // bytes before the table is handed out below.
        unsafe {
            std::ptr::copy_nonoverlapping(entries.as_ptr(), (slab.cpu + at) as *mut DescriptorEntry, entries.len());
        }
        slab.used += need;
        let va = slab.buffer.gpu_address + at as u64;
        tables.by_words.insert(words, (va, null));
        tables.samplers += entries.len() as u64;
        tables.biased += biased as u64;
        tables.null += null as u64;
        let n = tables.by_words.len();
        if n.is_power_of_two() {
            tracing::info!(tables = n, samplers = tables.samplers, biased = tables.biased, null = tables.null,
                "Metal static sampler tables");
        }
        Some((va, null))
    }
}

pub(crate) fn record_used_shader(stage: &str, hash: &str) {
    if let Some(Some(metal)) = BACKEND.get() {
        metal.used_shaders.record_used_shader(stage, hash);
    }
}

pub(crate) fn prewarm_pipeline(key: usize, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    if super::metal_shutdown::requested() {
        return;
    }
    let Some(metal) = backend() else { return };
    // Rendering mode only: there translation workers already translate off
    // the caller (compute-only mode probes D3D12 view limits on the caller).
    if mode().renders() && super::metal_bind_warm::enabled() {
        super::metal_bind_warm::queue(&metal.used_shaders, shaders);
    }
    if let Some(graphics) = graphics {
        metal.prewarm_graphics(key, shaders, graphics);
    } else if let [shader] = shaders
        && shader.stage == "compute"
        && metal.pso_compiler.shaders.enabled()
    {
        // Compute-only mode still uses D3D12 view limits. Probe on the caller
        // so translation workers never have to create a host descriptor heap.
        if !mode().renders() {
            crate::descriptor::host::probe_view_limit();
        }
        let shader = Arc::clone(shader);
        let key = compute_pso_key(&shader.hash);
        let warm = move || {
            if convert_compute(&shader).is_err() {
                return false;
            }
            if !super::metal_shutdown::requested() {
                let warmed = Arc::clone(&shader);
                metal.compiler.compute.prewarm(key, &metal.pso_compiler, true, || {
                    Ok(metal.compiler.prepare_compute(key, None, false, move || convert_compute(&warmed)))
                });
                // `VICTORY_AB` shader lever: both sides' pipelines too
                metal.prewarm_sides(&shader);
            }
            true
        };
        metal.pso_compiler.shaders.enqueue(Some(key), Lane::Compute, Vec::new(), warm);
    }
}

pub(in crate::backend) fn render_archive_slot(key: PsoKey, color_outputs: Option<u8>, mesh: bool, geometry: bool) -> Option<usize> {
    if victory_metal::archive::render_archive_supported(color_outputs, geometry) {
        graphics_archive_slot(archive_shard(key), mesh)
    } else { None }
}

static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Use the Metal directory next to the title's DXIL and D3D12 caches.
pub fn configure_cache(dir: PathBuf) {
    let _ = CACHE_DIR.set(dir);
    super::metal_rt_bridge::configure_lift();
}

pub(super) fn metal_cache_dir() -> Option<PathBuf> {
    CACHE_DIR.get().cloned().or_else(|| {
        Some(
            PathBuf::from(std::env::var_os("VICTORY_CACHE_DIR").filter(|v| !v.is_empty())?)
                .join("metal"),
        )
    })
}

fn convert_compute(shader: &Shader) -> Result<ConvertedCompute, String> {
    describe_job(|| format!("compute={}", shader.hash));
    let t = shader.translated().ok_or("compute shader did not translate")?;
    set_phase(Phase::Msc);
    let compat = crate::msc_bounds::compat(t.msc_bounds);
    let converted = convert_cached_compat(&t.host, Stage::Compute, compat)?;
    let uav_offsets = super::metal_render::uav_root_offsets(&t.host, &converted.top_level);
    // The program only for direct MSL (`VICTORY_SHADER_DIRECT_MSL=1`, or `rt_only` and a ray
    // query): otherwise a frontend whose facts came from disk (`frontend::fast_shader_hit`)
    // parses nothing here.
    let direct_wanted = super::metal_direct_msl::wants(&t.host);
    let direct = direct_wanted
        .then(|| {
            let native = shader.frontend().as_ref().ok().and_then(|frontend| frontend.program(shader.container()).ok());
            super::metal_direct_msl::source(shader.container(), native, &shader.hash, &t.host, &converted)
        })
        .flatten()
        .map(|s| (shader.hash.clone(), s));
    Ok(ConvertedCompute {
        shader: converted,
        image_stores: t.image_stores,
        stores: t.stores,
        uav_offsets,
        direct,
        direct_wanted,
        compat,
    })
}

/// The hints the `kind` compute pipelines of `converted` are made with
/// ([`MetalCompiler::archived_compute_pso`]): MSC's carry the threadgroup cap when
/// [`crate::pipeline::pso_tg_cap::enabled`], direct MSL's never.
fn compute_hints(kind: ArchiveKind, converted: &Converted) -> victory_metal::msc::ComputePipelineHints {
    converted.compute_hints(
        victory_metal::msc::archive_flags_enabled(),
        matches!(kind, ArchiveKind::Compute) && crate::pipeline::pso_tg_cap::enabled(),
    )
}

/// The shader capture's MSC / Direct MSL pair of a compute program (#5906 V5): MSC's metallib,
/// and the direct candidate as the runtime loaded it (`candidate`: whether Metal made its
/// pipeline, its source, the `.dmsl.metallib` bytes it came from), or why there is none.
fn capture_pair(
    shader: &Converted,
    direct_wanted: bool,
    candidate: Option<(bool, super::metal_direct_msl::DirectSource, Option<Vec<u8>>)>,
    used_direct: bool,
) -> super::metal_shader_capture::CapturePair {
    use super::metal_shader_capture::{CapturePair, FpProfile, NoPair, PairArtifact, PairSide, PsoHints, SourceCompileOptions};
    let hints = |kind| {
        let h = compute_hints(kind, shader);
        PsoHints {
            max_total_threads: h.max_total_threads,
            tgsize_is_multiple_of_sgwidth: h.tgsize_is_multiple_of_sgwidth,
            immutable_buffers: h.immutable_buffers,
        }
    };
    let candidate = match candidate {
        None if direct_wanted => Err(NoPair::PrinterRefused),
        None => Err(NoPair::DirectOff),
        Some((false, ..)) => Err(NoPair::CandidateMetalFailed),
        Some((true, source, air)) => {
            let fp = FpProfile::of(&source.source);
            let kind = ArchiveKind::direct_compute(source.narrow64, air.is_some());
            let artifact = match air {
                Some(bytes) => PairArtifact::Air(bytes),
                None => PairArtifact::Source { source: source.source, options: SourceCompileOptions::runtime(host_os_major()) },
            };
            Ok((PairSide { artifact, entry: victory_shader::msl::ENTRY.to_owned(), hints: hints(kind) }, fp))
        }
    };
    CapturePair {
        baseline: PairSide {
            artifact: PairArtifact::Msc(shader.metallib.clone()),
            entry: shader.entry.clone(),
            hints: hints(ArchiveKind::Compute),
        },
        candidate,
        candidate_executed: used_direct,
    }
}

/// The host's macOS major version (`WMTGetOSVersion`), `None` with a victorymetal without it.
fn host_os_major() -> Option<u64> {
    static MAJOR: OnceLock<Option<u64>> = OnceLock::new();
    *MAJOR.get_or_init(|| {
        if victory_metal::sys::symbol(b"WMTGetOSVersion\0").is_null() {
            return None;
        }
        let (mut major, mut minor, mut patch) = (0, 0, 0);
        // SAFETY: each version component points to a writable integer.
        unsafe { victory_metal::sys::WMTGetOSVersion(&mut major, &mut minor, &mut patch) };
        Some(major)
    })
}

const LIBRARY_CACHE_BYTES: usize = 128 * 1024 * 1024;

impl PipelineCompiler {
    pub(super) fn new(device: Device) -> Self {
        let archive_directory = PipelineArchive::directory();
        let archive_group = |kind| {
            let slots: Arc<[ArchiveSlot; ARCHIVE_SHARDS]> = Arc::new(Default::default());
            let lookup = Arc::<RenderArchiveLookup>::default();
            if let Some((dir, host_dir)) = archive_directory.clone() {
                let device = device.clone();
                let slots = Arc::downgrade(&slots);
                let group = Arc::downgrade(&lookup);
                lookup.set_lazy_loader(move || {
                    let (Some(slots), Some(group)) = (slots.upgrade(), group.upgrade()) else { return };
                    for (shard, slot) in slots.iter().enumerate() {
                        Self::open_archive(slot, &device, &dir, &host_dir, kind, shard, Some(&group));
                    }
                });
            }
            (slots, lookup)
        };
        let (render_archives, render_lookup) = archive_group(ArchiveKind::Render);
        let (mesh_archives, mesh_lookup) = archive_group(ArchiveKind::Mesh);
        let (render_air_archives, render_air_lookup) = archive_group(ArchiveKind::RenderAir);
        let (mesh_air_archives, mesh_air_lookup) = archive_group(ArchiveKind::MeshAir);
        Self {
            failures: FailedPsos::open(&device),
            device,
            depth_stencils: Mutex::new(HashMap::new()),
            compute: PipelineCache::default(),
            libraries: BuildCache::new(LIBRARY_CACHE_BYTES),
            archive_directory,
            compute_archives: Default::default(),
            direct_compute_archives: Default::default(),
            narrow_compute_archives: Default::default(),
            air_compute_archives: Default::default(),
            air_narrow_compute_archives: Default::default(),
            render_archives,
            render_lookup,
            mesh_archives,
            mesh_lookup,
            render_air_archives,
            render_air_lookup,
            mesh_air_archives,
            mesh_air_lookup,
        }
    }

    /// The slots and lookup group of the render or mesh `kind`.
    fn graphics_archives(&self, kind: ArchiveKind) -> (&[ArchiveSlot; ARCHIVE_SHARDS], &Arc<RenderArchiveLookup>) {
        match kind {
            ArchiveKind::Mesh => (&self.mesh_archives, &self.mesh_lookup),
            ArchiveKind::RenderAir => (&self.render_air_archives, &self.render_air_lookup),
            ArchiveKind::MeshAir => (&self.mesh_air_archives, &self.mesh_air_lookup),
            _ => (&self.render_archives, &self.render_lookup),
        }
    }

    pub(super) fn preload_graphics_archives(self: &Arc<Self>, workers: &mut Compiler) {
        let Some((dir, host_dir)) = self.archive_directory.clone() else { return };
        // Shard zero owns the original single-file mesh archive. Other mesh
        // shards consult its sealed generations on a local miss.
        // With direct fragments, their AIR shards (`-air`) too.
        let air = super::metal_direct_msl::fragment_enabled();
        let kinds = |air| [ArchiveKind::graphics(true, air), ArchiveKind::graphics(false, air)];
        let archives = [false, true]
            .into_iter()
            .filter(move |&on| !on || air)
            .flat_map(move |air| {
                let [mesh, render] = kinds(air);
                std::iter::once((mesh, 0)).chain((0..ARCHIVE_SHARDS).map(move |shard| (render, shard)))
            });
        let compiler = self.clone();
        workers.preload_archives(archives, move |(kind, shard)| {
            if super::metal_shutdown::requested() { return; }
            let _pool = victory_metal::Pool::new();
            let (slots, group) = compiler.graphics_archives(kind);
            Self::open_archive(&slots[shard], &compiler.device, &dir, &host_dir, kind, shard, Some(group));
        });
    }

    /// `ab_side`: the `VICTORY_AB` side the pipeline serves ([`ab_shader`]), `None` for the
    /// ordinary one. `ab_differ`: true when the paired sides produce differing code.
    pub(super) fn prepare_compute(
        self: &Arc<Self>,
        key: PsoKey,
        ab_side: Option<u8>,
        ab_differ: bool,
        convert: impl FnOnce() -> Result<ConvertedCompute, String> + Send + 'static,
    ) -> Prepared<MetalCompute> {
        let compiler = self.clone();
        Prepared::Compile(
            Some(archive_shard(key)),
            Box::new(move || {
                // Translation and conversion hold no archive shard: only
                // `compute_pso`'s archive phase does ([`archive_phase`]).
                set_phase(Phase::Translate);
                compiler.failures.compile(key, || {
                    let ConvertedCompute { shader, image_stores, stores, uav_offsets: (uav_table_offsets, uav_root_offsets), direct, direct_wanted, compat } = convert()?;
                    let _pool = victory_metal::Pool::new();
                    let capture = super::metal_shader_capture::enabled();
                    let mut candidate = None;
                    let direct = direct.and_then(|(hash, source)| {
                        set_phase(Phase::Pso);
                        let (made, air) = match compiler.direct_compute_pso_air(key, &source, &shader, false) {
                            Ok((pso, archived, air)) => (Ok((pso, archived, air.is_some())), air),
                            Err(error) => (Err(error), None),
                        };
                        let pso = super::metal_direct_msl::made(made, &hash);
                        if capture {
                            candidate = Some((pso.is_some(), source, air));
                        }
                        pso
                    });
                    let (pso, used_direct) = match direct {
                        Some(pso) => (pso, true),
                        None => (compiler.compute_pso(key, &shader, false).map_err(|e| e.to_string())?, false),
                    };
                    let capture_pair = capture.then(|| capture_pair(&shader, direct_wanted, candidate, used_direct));
                    Ok(MetalCompute {
                        pso,
                        threadgroup: shader.threadgroup.map(u64::from),
                        image_stores,
                        stores,
                        uav_table_offsets,
                        uav_root_offsets,
                        top_level: shader.top_level.clone(),
                        capture_pair,
                        ab_side,
                        ab_differ,
                        msc_compat: compat.filter(|_| !used_direct),
                    })
                })
            }),
        )
    }

    /// The archive shard of `key`, locked for the archive phase of a PSO
    /// job: lookup, Metal compile and collection. A PSO worker marks the
    /// shard's scheduler slot busy only from here ([`archive_phase`]), never
    /// while its job translates or converts shaders.
    ///
    /// Opening the shard (another worker may be loading it) and waiting for
    /// its mutex count as [`Phase::ShardWait`] for every kind, mesh shards
    /// without a scheduler slot included; [`Phase::Pso`] and its compiler
    /// timeout start only once the wait is over, archive or not.
    fn locked_archive(
        &self,
        kind: ArchiveKind,
        key: PsoKey,
    ) -> Option<LockedArchive<'_>> {
        set_phase(Phase::ShardWait);
        let locked = self.lock_archive_shard(kind, key);
        set_phase(Phase::Pso);
        locked
    }

    fn lock_archive_shard(
        &self,
        kind: ArchiveKind,
        key: PsoKey,
    ) -> Option<LockedArchive<'_>> {
        let (dir, host_dir) = self.archive_directory.as_ref()?;
        let shard = archive_shard(key);
        let (slot, group, scheduler_slot) = match kind {
            ArchiveKind::Compute => (&self.compute_archives[shard], None, Some(shard)),
            // Same shard index as the MSC key (`pso_key` keeps its first byte): the
            // scheduler slot the PSO job was admitted for.
            ArchiveKind::DirectCompute => (&self.direct_compute_archives[shard], None, Some(shard)),
            ArchiveKind::DirectComputeNarrow => (&self.narrow_compute_archives[shard], None, Some(shard)),
            ArchiveKind::DirectComputeAir => (&self.air_compute_archives[shard], None, Some(shard)),
            ArchiveKind::DirectComputeNarrowAir => (&self.air_narrow_compute_archives[shard], None, Some(shard)),
            // An AIR shard takes its source shard's scheduler slot (`air_apart` keeps the first
            // byte): the slot the pipeline job was admitted for.
            ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => {
                let (slots, group) = self.graphics_archives(kind);
                (&slots[shard], Some(group), graphics_archive_slot(shard, kind.mesh()))
            }
        };
        let archive = Self::open_archive(slot, &self.device, dir, host_dir, kind, shard, group)?;
        let (guard, phase) = if ON_WORKER.get() {
            let phase = scheduler_slot.map(archive_phase);
            (archive.lock().unwrap_or_else(|e| e.into_inner()), phase)
        } else {
            (archive.try_lock().ok()?, None)
        };
        (!matches!(guard.binary, PipelineBinaryArchive::Compute(None)))
            .then_some(LockedArchive { guard, _phase: phase })
    }

    fn open_archive<'a>(
        slot: &'a ArchiveSlot, device: &Device, dir: &Path, host_dir: &str,
        kind: ArchiveKind, shard: usize, group: Option<&Arc<RenderArchiveLookup>>,
    ) -> Option<&'a Mutex<PipelineArchive>> {
        slot.get_or_init(|| {
            let mut archive = PipelineArchive::open(device, dir, host_dir, kind, shard)?;
            if let (Some(group), PipelineBinaryArchive::Render(binary)) = (group, &mut archive.binary) {
                binary.share_lookup(group.clone());
            }
            Some(Mutex::new(archive))
        }).as_ref()
    }

    pub(in crate::backend) fn library(&self, metallib: &[u8]) -> victory_metal::Result<Arc<Object>> {
        self.libraries.get_or_build(blake3::hash(metallib), || {
            self.device.library(metallib).map(|library| (library, metallib.len()))
        })
    }

    /// The library Metal compiles from direct MSL `source`, once per source in the process.
    /// Refused past [`victory_shader::msl::LIVE_SOURCE_BYTES`]
    /// ([`super::metal_direct_msl::live_compile`]).
    pub(in crate::backend) fn library_from_source(&self, source: &str) -> victory_metal::Result<Arc<Object>> {
        super::metal_direct_msl::live_compile(source.len())?;
        let library_key = {
            let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL library v1");
            hash.update(source.as_bytes());
            hash.finalize()
        };
        self.libraries.get_or_build(library_key, || {
            self.device.library_msl(source).map(|library| (library, source.len()))
        })
    }

    pub(super) fn compute_pso(
        &self,
        key: PsoKey,
        converted: &Converted,
        warming: bool,
    ) -> victory_metal::Result<ComputePipeline> {
        set_phase(Phase::Pso);
        let library = self.library(&converted.metallib)?;
        self.archived_compute_pso(ArchiveKind::Compute, key, &library, &converted.entry, converted, warming)
            .map(|(pso, _)| pso)
    }

    /// The library of direct fragment `source` (`hash` and its `.vmsl` `entry`, for logs), built once per `.vmsl` key
    /// in the process ([`super::metal_direct_msl::fragment_library`]): pipelines that share the
    /// fragment take the first one's library without reading or hashing its `.dmsl.metallib`
    /// again. `None` when Metal compiles neither its library nor its source. Also whether the
    /// library came from the `.dmsl.metallib` ([`super::metal_direct_msl::fragment_from_air`]).
    pub(in crate::backend) fn direct_fragment_library(
        &self,
        source: &super::metal_direct_msl::DirectSource,
        hash: &str,
        entry: &str,
    ) -> Option<(Arc<Object>, bool)> {
        let library_key = {
            let mut key = blake3::Hasher::new_derive_key("victory-gpu direct MSL fragment library v1");
            key.update(source.key.as_bytes());
            key.finalize()
        };
        self.libraries
            .get_or_build(library_key, || {
                super::metal_direct_msl::fragment_library(
                    source,
                    hash,
                    entry,
                    |air| self.device.library(air).map(|library| (library, air.len())),
                    |msl| self.device.library_msl(msl).map(|library| (library, msl.len())),
                )
            })
            .ok()
            .map(|library| (library, super::metal_direct_msl::fragment_from_air(&source.key)))
    }

    /// The library of direct compute `source`, and the `.dmsl.metallib` bytes it came from
    /// (`None`: Metal compiled the source).
    fn direct_compute_library(
        &self,
        source: &super::metal_direct_msl::DirectSource,
    ) -> victory_metal::Result<(Arc<Object>, Option<Vec<u8>>)> {
        let Some(path) = &source.air_path else {
            return self.library_from_source(&source.source).map(|library| (library, None));
        };
        match crate::read_file(path) {
            Ok(bytes) if super::metal_direct_msl::whole_air(&bytes) => {
                match self.library(&bytes) {
                    Ok(library) => {
                        super::metal_direct_msl::note(super::metal_direct_msl_cache::Event::AirHit);
                        return Ok((library, Some(bytes)));
                    }
                    Err(error) => tracing::debug!(path = %path.display(), %error, "direct MSL AIR library failed to load"),
                }
            }
            Ok(_) => {
                tracing::debug!(path = %path.display(), "invalid direct MSL AIR library header");
            }
            Err(error) => tracing::debug!(path = %path.display(), %error, "direct MSL AIR library unavailable"),
        }
        self.library_from_source(&source.source).map(|library| (library, None))
    }

    /// The direct MSL pipeline (`VICTORY_SHADER_DIRECT_MSL=1`) of the program whose MSC key
    /// is `key`, from `source`: the library once per source in the process, the pipeline from
    /// the direct MSL compute archive (`compute-pso-dmsl-v2`, never MSC's shards) under the
    /// direct key of the math mode in force ([`super::metal_direct_msl_cache::pso_key`]) or
    /// compiled and collected there. Also whether the archive held it. `warming`: offline
    /// (`victory.exe warm --metal`), the archive must be there and is saved at the end, not now.
    /// A pipeline from the `.dmsl.metallib` goes to the `-air` shards
    /// ([`ArchiveKind::DirectComputeAir`]), apart from one compiled from source; whether it was
    /// such a pipeline comes last.
    pub(super) fn direct_compute_pso(
        &self,
        key: PsoKey,
        source: &super::metal_direct_msl::DirectSource,
        converted: &Converted,
        warming: bool,
    ) -> victory_metal::Result<(ComputePipeline, bool, bool)> {
        self.direct_compute_pso_air(key, source, converted, warming)
            .map(|(pso, archived, air)| (pso, archived, air.is_some()))
    }

    /// [`Self::direct_compute_pso`] with the `.dmsl.metallib` bytes its library came from
    /// (`None`: Metal compiled the source), for the shader capture's pair.
    fn direct_compute_pso_air(
        &self,
        key: PsoKey,
        source: &super::metal_direct_msl::DirectSource,
        converted: &Converted,
        warming: bool,
    ) -> victory_metal::Result<(ComputePipeline, bool, Option<Vec<u8>>)> {
        set_phase(Phase::Pso);
        let (library, air) = self.direct_compute_library(source)?;
        let key = super::metal_direct_msl::pso_key(key);
        let kind = ArchiveKind::direct_compute(source.narrow64, air.is_some());
        self.archived_compute_pso(kind, key, &library, victory_shader::msl::ENTRY, converted, warming)
            .map(|(pso, archived)| (pso, archived, air))
    }

    /// The compute pipeline of `entry` in `library`, through `key`'s shard of the `kind`
    /// compute archive when there is one; whether the archive held it. Its hints come
    /// from `converted`'s reflected host threadgroup ([`Converted::compute_hints`]), the
    /// one [`MetalCompute::threadgroup`] dispatches it with; MSC's pipelines carry the
    /// threadgroup cap when [`crate::pipeline::pso_tg_cap::enabled`].
    fn archived_compute_pso(
        &self,
        kind: ArchiveKind,
        key: PsoKey,
        library: &Object,
        entry: &str,
        converted: &Converted,
        warming: bool,
    ) -> victory_metal::Result<(ComputePipeline, bool)> {
        let hints = compute_hints(kind, converted);
        let Some(mut archive) = self.locked_archive(kind, key) else {
            if warming && self.archive_directory.is_some() {
                return Err(victory_metal::Error(format!(
                    "Metal compute archive shard {} unavailable", archive_shard(key),
                )));
            }
            let start = Instant::now();
            let result = self
                .device
                .compute_pipeline_from_library_with_hints(library, entry, hints);
            CompileStats::time(&STATS.pso_us, start.elapsed());
            return result.map(|pso| (pso, false));
        };
        let PipelineBinaryArchive::Compute(Some(binary)) = &mut archive.binary else { unreachable!() };
        let start = Instant::now();
        let result = binary.compute_pipeline(&self.device, library, entry, hints);
        let (lookup, compile) = report_pso_times(start, binary.take_lookup_time());
        archive.lookup_time += lookup;
        archive.compile_time += compile;
        let (pso, hit) = result?;
        if hit {
            archive.hits += 1;
            STATS.cache_hit();
        } else {
            archive.compiles += 1;
            archive.collected();
        }
        if !warming {
            archive.maybe_save(&self.device, false);
        }
        Ok((pso, hit))
    }

    pub(in crate::backend) fn render_pso(
        &self,
        key: PsoKey,
        mesh: bool,
        color_outputs: Option<u8>,
        make: impl FnOnce(Option<(&mut RenderBinaryArchive, u8)>) -> victory_metal::Result<(RenderPipeline, RenderArchiveStatus)>,
    ) -> victory_metal::Result<RenderPipeline> {
        let archive_outputs = color_outputs.filter(|_| {
            victory_metal::archive::render_archive_supported(color_outputs, false)
        });
        self.render_pso_with_archive(key, mesh, archive_outputs, make)
    }

    /// [`Self::render_pso`] for a pipeline with a direct fragment: one whose fragment library
    /// is its `.dmsl.metallib` (`from_air`) goes to the `-air` shards ([`ArchiveKind::RenderAir`],
    /// [`ArchiveKind::MeshAir`]), apart from one compiled from source.
    pub(in crate::backend) fn direct_render_pso(
        &self,
        key: PsoKey,
        mesh: bool,
        from_air: bool,
        color_outputs: Option<u8>,
        make: impl FnOnce(Option<(&mut RenderBinaryArchive, u8)>) -> victory_metal::Result<(RenderPipeline, RenderArchiveStatus)>,
    ) -> victory_metal::Result<RenderPipeline> {
        let archive_outputs = color_outputs.filter(|_| {
            victory_metal::archive::render_archive_supported(color_outputs, false)
        });
        self.render_pso_in(ArchiveKind::graphics(mesh, from_air), key, archive_outputs, make)
    }

    pub(in crate::backend) fn render_pso_with_archive(
        &self,
        key: PsoKey,
        mesh: bool,
        archive_outputs: Option<u8>,
        make: impl FnOnce(Option<(&mut RenderBinaryArchive, u8)>) -> victory_metal::Result<(RenderPipeline, RenderArchiveStatus)>,
    ) -> victory_metal::Result<RenderPipeline> {
        self.render_pso_in(ArchiveKind::graphics(mesh, false), key, archive_outputs, make)
    }

    /// The render or mesh pipeline `make` builds, through `key`'s shard of the graphics archive
    /// `kind` when `archive_outputs` allow one.
    fn render_pso_in(
        &self,
        kind: ArchiveKind,
        key: PsoKey,
        archive_outputs: Option<u8>,
        make: impl FnOnce(Option<(&mut RenderBinaryArchive, u8)>) -> victory_metal::Result<(RenderPipeline, RenderArchiveStatus)>,
    ) -> victory_metal::Result<RenderPipeline> {
        set_phase(Phase::Pso);
        let Some((mut archive, outputs)) = archive_outputs.and_then(|outputs| {
            self.locked_archive(kind, key).map(|archive| (archive, outputs))
        }) else {
            let start = Instant::now();
            let result = make(None);
            CompileStats::time(&STATS.pso_us, start.elapsed());
            return result.map(|(pso, _)| pso);
        };
        let PipelineBinaryArchive::Render(binary) = &mut archive.binary else { unreachable!() };
        let start = Instant::now();
        let result = make(Some((binary, outputs)));
        let (lookup, compile) = report_pso_times(start, binary.take_lookup_time());
        archive.lookup_time += lookup;
        archive.compile_time += compile;
        let (pso, status) = result?;
        match status {
            RenderArchiveStatus::Hit => {
                archive.hits += 1;
                STATS.cache_hit();
            }
            RenderArchiveStatus::Collected => {
                archive.compiles += 1;
                archive.collected_since_save += 1;
            }
            RenderArchiveStatus::Uncached => archive.compiles += 1,
        }
        Ok(pso)
    }

    fn archives(&self) -> impl Iterator<Item = &Mutex<PipelineArchive>> {
        self.compute_archives
            .iter()
            .chain(self.direct_compute_archives.iter())
            .chain(self.narrow_compute_archives.iter())
            .chain(self.air_compute_archives.iter())
            .chain(self.air_narrow_compute_archives.iter())
            .chain(self.render_archives.iter())
            .chain(self.mesh_archives.iter())
            .chain(self.render_air_archives.iter())
            .chain(self.mesh_air_archives.iter())
            .filter_map(|slot| slot.get()?.as_ref())
    }

    /// Saves the archive shards that need it (`force`: all, at the end); whether every one
    /// that counts saved. A direct MSL compute shard's failure is logged as a warning but does
    /// not count: those pipelines are optional (MSC's pipeline is the fallback), so it must
    /// not fail `victory.exe warm --metal` when every MSC shard saved.
    pub(super) fn flush_archives(&self, force: bool, wait_for_busy: bool) -> bool {
        if force {
            super::metal_direct_msl::report();
        }
        if !force {
            let mut saved = true;
            for shard in self.archives() {
                if let Ok(mut archive) = shard.try_lock() {
                    saved &= archive.flush(&self.device, false) || archive.optional();
                }
            }
            return saved;
        }
        let saved = AtomicBool::new(true);
        std::thread::scope(|scope| {
            for shard in self.archives() {
                match shard.try_lock() {
                    Ok(mut archive) if !archive.can_save(force) => {
                        archive.log_stats();
                        continue;
                    }
                    Err(_) if !wait_for_busy => continue,
                    _ => {}
                }
                let flush = |wait_for_busy| {
                    let guard = if wait_for_busy {
                        Some(shard.lock().unwrap_or_else(|e| e.into_inner()))
                    } else {
                        shard.try_lock().ok()
                    };
                    if let Some(mut archive) = guard
                        && !archive.flush(&self.device, force)
                        && !archive.optional()
                    {
                        saved.store(false, Ordering::Relaxed);
                    }
                };
                if std::thread::Builder::new()
                    .spawn_scoped(scope, move || flush(wait_for_busy))
                    .is_err()
                {
                    flush(false);
                }
            }
        });
        saved.into_inner()
    }
}

fn report_pso_times(start: Instant, lookup: Duration) -> (Duration, Duration) {
    let compile = start.elapsed().saturating_sub(lookup);
    CompileStats::time(&STATS.archive_lookup_us, lookup);
    CompileStats::time(&STATS.pso_us, compile);
    (lookup, compile)
}

pub(in crate::backend) const CACHED_PSO_FAILURE: &str = "Metal PSO skipped by failure cache";

impl FailedPsos {
    fn open(device: &Device) -> Self {
        let path = {
            let mut dir = std::env::var_os("VICTORY_CACHE_DIR").filter(|v| !v.is_empty())
                .map_or_else(|| PathBuf::from("cache"), PathBuf::from).join("metal");
            if let Some(cache) = std::env::var_os("VICTORY_METAL_CACHE").filter(|v| !v.is_empty()) {
                dir = cache.into();
            }
            match crate::make_dir(&dir) {
                Ok(()) => Some(dir.join("pso-failed.txt")),
                Err(error) => {
                    tracing::warn!(%error, dir = %dir.display(), "Metal PSO failure cache directory unavailable");
                    None
                }
            }
        };
        // The host settings the switches hash (an unset VICTORY_SHADER_NATIVE_F16 follows
        // the host) come first, as for the DXIL cache: under VICTORY_METAL=compute the
        // first compute pipeline opens this before any prewarm probes D3D12.
        crate::descriptor::host::probe_view_limit();
        let mut build = blake3::Hasher::new();
        hash_pso_sources(&mut build, victory_shader::sources().chain(PSO_BUILD_SOURCES.iter().copied()));
        build.update(victory_metal::msc::converter_fingerprint().as_bytes());
        build.update(env!("CARGO_PKG_VERSION").as_bytes());
        build.update(device.name().as_bytes());
        if !victory_metal::sys::symbol(b"WMTGetOSVersion\0").is_null() {
            let (mut major, mut minor, mut patch) = (0, 0, 0);
            // SAFETY: each version component points to a writable integer.
            unsafe { victory_metal::sys::WMTGetOSVersion(&mut major, &mut minor, &mut patch) };
            for version in [major, minor, patch] {
                build.update(&version.to_le_bytes());
            }
        }
        use crate::legacy_shader_cache::{TRANSLATION_SWITCHES, hash_switches};
        hash_switches(&mut build, TRANSLATION_SWITCHES, |name| std::env::var_os(name));
        hash_switches(&mut build, crate::legacy_shader_cache::PER_CONTAINER_SWITCHES, |name| std::env::var_os(name));
        hash_switches(
            &mut build, &["VICTORY_SHADER_LOOP_LIMIT", "VICTORY_SHADER_OPT", "VICTORY_MSC_ARCHIVE_FLAGS"], |name| std::env::var_os(name),
        );
        // EXEC-SSA changes the translation through `shader_opt()`; hashed only when on (the
        // default since Wave 8, unless `VICTORY_SHADER_EXEC_SSA=0`).
        if victory_shader::emit::exec_ssa() {
            build.update(b"VICTORY_SHADER_EXEC_SSA=1");
        }
        // The same for the implicit-LOD sample sinking (Wave 8), also only in `shader_opt()`.
        if victory_shader::emit::sink_samples() {
            build.update(b"VICTORY_SHADER_SINK_SAMPLES=1");
        }
        // And for the Wave 12 spill diet v2 (`shader_opt()` SPILL_DIET_V2, default off): ON and
        // OFF never share a recorded failure; off, the fingerprint is as before the switch.
        if victory_shader::emit::spill_diet_v2() {
            build.update(b"VICTORY_SHADER_SPILL_DIET_V2=1");
            build.update(&[u8::from(victory_shader::emit::host_shared_size_queries())]);
        }
        // And for W12-195's RT diet (`shader_opt()` RT_DIET, default off): hashed only when on.
        if victory_shader::emit::rt_diet() {
            build.update(b"VICTORY_SHADER_RT_DIET=1");
        }
        // W12-266: typed-buffer CSE (`shader_opt()` TYPED_BUF_CSE, default off): hashed only when on.
        if victory_shader::emit::typed_buf_cse() {
            build.update(b"VICTORY_SHADER_TYPED_BUF_CSE=1");
        }
        // W12-318: typed-buffer v2 (`1`/`on`, default off): hashed only when on.
        if victory_shader::emit::typed_buf_v2() {
            build.update(b"VICTORY_SHADER_TYPED_BUF_V2=1");
        }
        // Register-index waterfalls as each lane's own index (default off): hashed only when on.
        if let Some(own) = victory_shader::emit::own_index_waterfall::key() {
            build.update(own.as_bytes());
        }
        // And for W12-155's exact wave32 form with waterfalls (default off): hashed only when on.
        if let Some(proven) = victory_shader::emit::wave32_proven_key() {
            build.update(b"VICTORY_SHADER_WAVE32_PROVEN=");
            build.update(proven.as_bytes());
        }
        // And for W12-199's mesh first-lane reads without the exchange (default off).
        if victory_shader::emit::mesh_alike() {
            build.update(b"VICTORY_SHADER_MESH_ALIKE=1");
        }
        // And for W12-170's exact poison facts (`shader_opt()` POISON_EXACT, default off).
        if victory_shader::emit::poison_exact() {
            build.update(b"VICTORY_SHADER_POISON_EXACT=1");
            build.update(&[u8::from(victory_shader::emit::host_shared_size_queries())]);
        }
        // And for the six-instruction `v_cvt_u32_f32` (`emit::cvt_lean`, default off).
        if victory_shader::emit::cvt_lean() {
            build.update(b"VICTORY_SHADER_CVT_LEAN=1");
        }
        // And for W12-183's v2 of W12-155's exact wave32 form (default off): hashed only when on.
        if let Some(v2) = victory_shader::emit::wave32_proven_v2_key() {
            build.update(b"VICTORY_SHADER_WAVE32_PROVEN_V2=");
            build.update(v2.as_bytes());
        }
        // And for W12-220's compact exchange banks (default off): hashed only when on.
        if let Some(lds_v2) = victory_shader::emit::wave32_lds_v2_key() {
            build.update(b"VICTORY_SHADER_WAVE32_LDS_V2=");
            build.update(lds_v2.as_bytes());
        }
        // And for W12-219's v3 (default off): hashed only when on.
        if let Some(v3) = victory_shader::emit::wave32_proven_v3_key() {
            build.update(b"VICTORY_SHADER_WAVE32_PROVEN_V3=");
            build.update(v3.as_bytes());
        }
        // And for W12-241's REMAT v2 (`wide` or `cbuf`, default off): hashed only when on.
        crate::legacy_shader_cache::hash_remat_v2(&mut build, victory_shader::emit::remat_v2_key());
        // And for W12-264's Wave64 Barrier-Diet (`1`/`sync`/`atomic`, default off): hashed only when on.
        crate::legacy_shader_cache::hash_wave64_barrier_diet(&mut build, victory_shader::emit::wave64_barrier_diet_key());
        // And for W12-265's REMAT v3 (`on` or `remat`, default off): hashed only when on.
        crate::legacy_shader_cache::hash_remat_v3(&mut build, victory_shader::emit::remat_v3_ir_key());
        // And for W12-283's AGX exchange slim (`1`/`tg`/`bcast`/`bit`, default off): hashed only when on.
        crate::legacy_shader_cache::hash_agx_exchange_slim(
            &mut build,
            victory_shader::agx_exchange_slim::mode().key(),
        );
        // And for W12-293's AGX FP16/SAT opt (`fp16`, `sat`, `all`, default off): hashed only when on.
        crate::legacy_shader_cache::hash_agx_fp16_sat(
            &mut build,
            victory_shader::emit::agx_fp16_sat_opt_key(),
        );
        build.update(&[u8::from(victory_shader::emit::early_depth())]);
        super::metal_direct_msl::hash_rays(
            &mut build, super::metal_direct_msl::enabled() && super::metal_direct_msl::rays(),
        );
        super::metal_direct_msl::hash_rt_only(&mut build, super::metal_direct_msl::rt_only());
        hash_mesh_compact(&mut build, crate::pipeline::mesh_compact::mode());
        hash_direct_native_fcmp(&mut build, super::metal_direct_msl::native_fcmp_keyed());
        hash_tg_cap(&mut build, crate::pipeline::pso_tg_cap::enabled());
        hash_mesh_tg_cap(&mut build, crate::pipeline::mesh_tg_cap::enabled());
        super::metal_direct_msl::hash_discard_return(&mut build, super::metal_direct_msl::discard_return_keyed());
        super::metal_direct_msl::hash_cs_narrow(&mut build, super::metal_direct_msl::cs_narrow());
        super::metal_direct_msl::ps_forms::hash_failed(&mut build, super::metal_direct_msl::fragment_forms());
        super::metal_direct_msl::lean::hash_failed(&mut build, super::metal_direct_msl::lean_stages());
        super::metal_direct_msl::fast_bounds::hash_failed(&mut build, super::metal_direct_msl::fast_bounds_stages());
        super::metal_direct_msl::bounds_v2::hash_failed(&mut build, super::metal_direct_msl::bounds_v2_stages());
        super::metal_direct_msl::bounds_v3::hash_failed(&mut build, super::metal_direct_msl::bounds_v3_stages());
        super::metal_direct_msl::tex_read::hash_failed(&mut build, super::metal_direct_msl::tex_read_stages());
        super::metal_direct_msl::remat_v3::hash_failed(&mut build, super::metal_direct_msl::remat_v3_stages());
        super::metal_direct_msl::typed_buf_cse::hash_failed(&mut build, super::metal_direct_msl::typed_buf_cse_stages());
        super::metal_direct_msl::agx_uniform::hash_failed(
            &mut build,
            super::metal_direct_msl::agx_uniform_stages(),
            victory_shader::emit::agx_spill_uniform(),
        );
        super::metal_direct_msl::agx_vec_ballot::hash_failed(
            &mut build,
            super::metal_direct_msl::agx_vec_ballot_stages(),
        );
        super::metal_direct_msl::ps_opt::hash_failed(&mut build);
        Self::load(path, build.finalize())
    }

    pub(in crate::backend) fn compile<T>(&self, key: PsoKey, make: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        self.compile_with(key, make, || CACHED_PSO_FAILURE.to_owned())
    }

    pub(in crate::backend) fn compile_with<T, E: AsRef<str>>(
        &self,
        key: PsoKey,
        make: impl FnOnce() -> Result<T, E>,
        cached_error: impl FnOnce() -> E,
    ) -> Result<T, E> {
        if self.failed.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
            return Err(cached_error());
        }
        make().inspect_err(|error| {
            let error = error.as_ref();
            if !compiler_service_error(error)
                && error.contains("Error Domain=")
                && ["newComputePipelineState", "newRenderPipelineState", "newMeshRenderPipelineState"]
                    .iter().any(|prefix| error.starts_with(prefix))
                && !error.to_ascii_lowercase().contains("out of memory")
            {
                self.record(key);
            }
        })
    }

    fn record(&self, key: PsoKey) {
        let Some(path) = &self.path else { return };
        let mut failed = self.failed.lock().unwrap_or_else(|e| e.into_inner());
        if failed.insert(key) {
            let line = format!("{} {}\n", self.build, blake3::Hash::from_bytes(key));
            if let Err(error) = std::fs::OpenOptions::new().create(true).append(true).open(path)
                .and_then(|mut file| file.write_all(line.as_bytes()))
            {
                tracing::warn!(%error, path = %path.display(), "Metal PSO failure cache could not be written");
            }
        }
    }
}

fn archive_format_error(error: &str) -> bool {
    if ["NSCocoaErrorDomain", "NSPOSIXErrorDomain"].iter().any(|domain| error.contains(domain)) {
        return false;
    }
    ["MTLBinaryArchiveDomain", "Code=3", "Failed to generate", "expecting '"]
        .iter()
        .any(|marker| error.contains(marker))
}

impl PipelineArchive {
    fn directory() -> Option<(PathBuf, String)> {
        let dir = metal_cache_dir()?.join(victory_metal::msc::converter_fingerprint().to_hex().as_str());
        if let Err(error) = crate::make_dir(&dir) {
            tracing::warn!(%error, dir = %dir.display(), "Metal pipeline archive directory unavailable");
            return None;
        }
        let Some(host_dir) = wine_unix_path(&dir) else {
            tracing::warn!(dir = %dir.display(), "Metal pipeline archive needs a Wine host path");
            return None;
        };
        Some((dir, host_dir))
    }

    fn open(
        device: &Device,
        dir: &Path,
        host_dir: &str,
        kind: ArchiveKind,
        shard: usize,
    ) -> Option<Self> {
        let flags = kind.compute() && victory_metal::msc::archive_flags_enabled();
        let hints = match kind {
            ArchiveKind::Compute => crate::pipeline::pso_tg_cap::enabled(),
            ArchiveKind::DirectCompute | ArchiveKind::DirectComputeNarrow
            | ArchiveKind::DirectComputeAir | ArchiveKind::DirectComputeNarrowAir => false,
            ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => {
                crate::pipeline::pso_hints::enabled()
            }
        };
        let prefix = archive_stem(
            kind, flags, hints, super::metal_direct_msl::native_fcmp_keyed(), super::metal_direct_msl::rays(),
            kind.mesh() && crate::pipeline::mesh_tg_cap::enabled(),
            super::metal_direct_msl::discard_return_keyed(),
        );
        // Direct MSL fragments (`-dps`) and their forms (`ps_forms`): render and mesh archives
        // of their own, and of those the AIR fragments' (`-air`) apart again.
        let prefix: std::borrow::Cow<'static, str> = match kind {
            ArchiveKind::Render | ArchiveKind::Mesh | ArchiveKind::RenderAir | ArchiveKind::MeshAir => {
                graphics_archive_prefix(&prefix, &super::metal_direct_msl::fragment_archive_suffix(), kind.graphics_air()).into()
            }
            _ => prefix,
        };
        let prefix = apply_direct_archive_prefixes(kind, prefix);
        let name = metal_archive_files::archive_file_name(&prefix, shard, kind.compute());
        let path = dir.join(&name);
        let host_dir = host_dir.trim_end_matches('/');
        let opened = match kind {
            _ if kind.compute() => {
                // The single-file legacy archive seeds MSC's shard 0 only.
                let legacy = matches!(kind, ArchiveKind::Compute) && !flags && !hints && shard == 0;
                let source = if legacy && !path.exists() && dir.join("compute-pso.metallib").is_file() {
                    "compute-pso.metallib"
                } else {
                    &name
                };
                BinaryArchive::open(device, &format!("{host_dir}/{source}")).map(|binary| {
                    tracing::info!(path = %path.display(), loaded = binary.loaded_from_disk(), "Metal pipeline archive opened");
                    PipelineBinaryArchive::Compute(Some(binary))
                })
            }
            _ => Self::open_render(device, &path, host_dir).map(PipelineBinaryArchive::Render),
        };
        let binary = match opened {
            Ok(binary) => binary,
            Err(error) => {
                tracing::warn!(%error, path = %path.display(), "Metal pipeline archive unavailable");
                return None;
            }
        };
        let staging_name = format!("{prefix}-{}-{shard}.tmp.metallib", std::process::id());
        let now = Instant::now();
        Some(Self {
            binary,
            kind,
            shard,
            path,
            staging: dir.join(&staging_name),
            staging_host: format!("{host_dir}/{staging_name}"),
            last_attempt: now,
            last_render_save: now,
            last_render_failure: None,
            dirty: false,
            collected_since_save: 0,
            warned_serialization: false,
            hits: 0,
            compiles: 0,
            saves: 0,
            reported: (0, 0),
            lookup_time: Duration::ZERO,
            compile_time: Duration::ZERO,
        })
    }

    fn open_render(device: &Device, path: &Path, host_dir: &str) -> victory_metal::Result<RenderBinaryArchive> {
        let start = Instant::now();
        let files = RenderArchiveFiles::scan(path).map_err(|error| victory_metal::Error(error.to_string()))?;
        let collecting = files.next_destination().is_some();
        let mut binary = RenderBinaryArchive::new(collecting)?;
        let mut loaded = 0;
        for name in files.names() {
            let host_path = format!("{host_dir}/{name}");
            match binary.load_sealed(device, &host_path) {
                Ok(()) => loaded += 1,
                Err(error) => tracing::warn!(%error, path = %host_path, "Metal render archive could not be loaded"),
            }
        }
        tracing::info!(path = %path.display(), loaded, open_ms = start.elapsed().as_millis() as u64, "Metal render pipeline archives opened");
        if !collecting {
            Self::log_render_archive_limit(path);
        }
        Ok(binary)
    }

    fn log_render_archive_limit(path: &Path) {
        tracing::info!(path = %path.display(), max_generations = MAX_RENDER_GENERATIONS,
            "Metal render archive generation slots exhausted, using existing archives for lookup");
    }

    fn collected(&mut self) {
        self.dirty = true;
        self.collected_since_save += 1;
    }

    fn can_save(&self, force: bool) -> bool {
        match &self.binary {
            PipelineBinaryArchive::Compute(_) => {
                self.dirty
                    && self.collected_since_save > 0
                    && (force || self.last_attempt.elapsed() >= Duration::from_secs(30))
            }
            PipelineBinaryArchive::Render(binary) => {
                binary.has_collected()
                    && metal_archive_files::render_save_due(
                        self.collected_since_save,
                        self.last_render_save.elapsed(),
                        self.last_render_failure.map(|failure| failure.elapsed()),
                        force,
                    )
            }
        }
    }

    /// Whether a failed save of this archive may be ignored: the direct MSL compute shards,
    /// whose pipelines MSC's stand in for.
    fn optional(&self) -> bool {
        self.kind.direct()
    }

    fn flush(&mut self, device: &Device, force: bool) -> bool {
        let saved = self.maybe_save(device, force);
        self.log_stats();
        saved
    }

    fn maybe_save(&mut self, device: &Device, force: bool) -> bool {
        if !self.can_save(force) {
            return true;
        }
        let PipelineBinaryArchive::Compute(binary) = &mut self.binary else {
            return self.save_render();
        };
        self.last_attempt = Instant::now();
        let archive = binary.as_mut().unwrap();
        if let Err(error) = archive.save_to(&self.staging_host) {
            let _ = std::fs::remove_file(&self.staging);
            let reset = archive_format_error(&error.to_string()).then(|| archive.reset_empty(device));
            if !self.warned_serialization {
                tracing::warn!(%error, ?reset, path = %self.path.display(), "Metal pipeline archive serialization failed");
                self.warned_serialization = true;
            }
            if let Some(reset) = reset {
                if reset.is_err() {
                    *binary = None;
                }
                self.dirty = false;
                self.collected_since_save = 0;
            }
            return false;
        }
        if let Err(error) = std::fs::rename(&self.staging, &self.path) {
            let _ = std::fs::remove_file(&self.staging);
            tracing::warn!(%error, path = %self.path.display(), "Metal pipeline archive replacement failed");
            return false;
        }
        self.saves += 1;
        self.dirty = false;
        self.collected_since_save = 0;
        self.log_stats();
        true
    }

    fn save_render(&mut self) -> bool {
        let PipelineBinaryArchive::Render(binary) = &mut self.binary else { unreachable!() };
        let result = (|| -> victory_metal::Result<bool> {
            let prefix = apply_render_staging_prefix(self.kind);
            let temp = tempfile::Builder::new().prefix(&prefix).tempdir_in(self.path.parent().unwrap())
                .map_err(|error| victory_metal::Error(error.to_string()))?;
            let host_dir = wine_unix_path(temp.path())
                .ok_or_else(|| victory_metal::Error("Metal render archive staging needs a Wine host path".into()))?;
            let staging = temp.path().join("archive.metallib");
            let host_staging = format!("{host_dir}/archive.metallib");
            let mut at_limit = false;
            let saved = binary.seal_and_save_to(&host_staging, || {
                let publication = metal_archive_files::publish(&staging, &self.path, |destination| {
                    let parent = wine_unix_path(destination.parent().unwrap())
                        .ok_or_else(|| std::io::Error::other("Metal render archive destination needs a Wine host path"))?;
                    let name = destination.file_name().unwrap().to_str().unwrap();
                    victory_metal::archive::publish_exclusive(&host_staging, &format!("{parent}/{name}"))
                })
                    .map_err(|error| victory_metal::Error(error.to_string()))?;
                at_limit = publication != Publication::Saved;
                Ok(publication != Publication::AtLimit)
            });
            if at_limit {
                binary.stop_collecting();
                Self::log_render_archive_limit(&self.path);
            }
            saved
        })();
        if !binary.has_collected() {
            self.collected_since_save = 0;
        }
        match result {
            Ok(saved) => {
                self.last_render_failure = None;
                if saved {
                    self.last_render_save = Instant::now();
                }
                self.saves += u64::from(saved);
                self.log_stats();
                true
            }
            Err(error) => {
                self.last_render_failure = Some(Instant::now());
                if !self.warned_serialization {
                    tracing::warn!(%error, path = %self.path.display(), "Metal render archive save failed");
                    self.warned_serialization = true;
                }
                false
            }
        }
    }

    fn log_stats(&mut self) {
        let counters = (self.hits + self.compiles, self.saves);
        if self.reported == counters {
            return;
        }
        self.reported = counters;
        let stage = match self.kind {
            ArchiveKind::Compute => "compute",
            ArchiveKind::DirectCompute => "direct-msl-compute",
            ArchiveKind::DirectComputeNarrow => "direct-msl-compute-n64",
            ArchiveKind::DirectComputeAir => "direct-msl-compute-air",
            ArchiveKind::DirectComputeNarrowAir => "direct-msl-compute-n64-air",
            ArchiveKind::Render => "graphics",
            ArchiveKind::Mesh => "mesh",
            ArchiveKind::RenderAir => "graphics-air",
            ArchiveKind::MeshAir => "mesh-air",
        };
        match self.kind {
            _ if self.kind.direct() => tracing::info!(
                shard = self.shard,
                stage,
                hits = self.hits,
                compiles = self.compiles,
                saves = self.saves,
                lookup_us = self.lookup_time.as_micros() as u64,
                compile_us = self.compile_time.as_micros() as u64,
                "Metal direct MSL compute pipeline archive stats"
            ),
            ArchiveKind::Compute => tracing::info!(
                shard = self.shard,
                hits = self.hits,
                compiles = self.compiles,
                saves = self.saves,
                lookup_us = self.lookup_time.as_micros() as u64,
                compile_us = self.compile_time.as_micros() as u64,
                "Metal compute pipeline archive stats"
            ),
            _ => tracing::info!(
                shard = self.shard,
                stage,
                hits = self.hits,
                compiles = self.compiles,
                saves = self.saves,
                lookup_us = self.lookup_time.as_micros() as u64,
                compile_us = self.compile_time.as_micros() as u64,
                "Metal render pipeline archive stats"
            ),
        }
    }
}

/// Translate an existing directory through Wine's drive mappings.
fn wine_unix_path(path: &Path) -> Option<String> {
    use std::ffi::{CStr, c_char};
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapFree};

    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return None;
    }
    wide.push(0);
    // SAFETY: module and export names are NUL-terminated. The Wine export accepts
    // a UTF-16 path and returns a NUL-terminated allocation from the process heap.
    unsafe {
        let module = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
        if module.is_null() {
            return None;
        }
        let export = GetProcAddress(module, c"wine_get_unix_file_name".as_ptr().cast())?;
        let translate: unsafe extern "system" fn(*const u16) -> *mut c_char = std::mem::transmute(export);
        let unix = translate(wide.as_ptr());
        if unix.is_null() {
            return None;
        }
        let result = CStr::from_ptr(unix).to_str().ok().map(str::to_owned);
        HeapFree(GetProcessHeap(), 0, unix.cast());
        result
    }
}

/// Where Metal Shader Converter's output is kept between runs.
pub(crate) fn msc_cache_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::var_os("VICTORY_METAL_CACHE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(metal_cache_dir)?;
        crate::make_dir(&dir).ok()?;
        tracing::info!(dir = %dir.display(), "Metal pipeline cache");
        Some(dir)
    }).as_deref()
}

/// The key hashes the DXIL, root signature and converter version, with the compatibility
/// flags `compat` of a `VICTORY_AB` side (`None`: the run's; a side with the run's flags
/// keys as the run, `victory_metal::msc::converter_fingerprint_for`).
pub(super) fn msc_cache_key(
    dxil: &[u8],
    params: &[RootParam],
    samplers: &[StaticSampler],
    compat: Option<u32>,
) -> blake3::Hash {
    let mut h = blake3::Hasher::new();
    h.update(victory_metal::msc::converter_fingerprint_for(compat).as_bytes());
    h.update(dxil);
    h.update(format!("{params:?}{samplers:?}").as_bytes());
    h.finalize()
}

/// The root signature of [`root_layout`] for Metal Shader Converter.
pub(crate) fn root_params(t: &HostShader) -> Vec<RootParam> {
    let space = ROOT_CBV_SPACE;
    root_layout(t)
        .into_iter()
        .map(|r| match r {
            RootSlot::Constants(num) => RootParam::Constants { register: 0, space: USER_DATA_SPACE, num },
            RootSlot::Cbv(s) => RootParam::Cbv { register: s.into(), space },
            RootSlot::Srv(s) => RootParam::Srv { register: s.into(), space },
            RootSlot::Uav(s) => RootParam::Uav { register: s.into(), space },
            RootSlot::TableSrv(s) => RootParam::TableSrv { register: s.into(), space },
            RootSlot::TableUav(s) => RootParam::TableUav { register: s.into(), space },
        })
        .collect()
}

/// The static samplers of a translated shader: `s<n>` in space 0.
pub(crate) fn static_samplers(t: &HostShader) -> Vec<StaticSampler> {
    t.static_samplers
        .iter()
        .enumerate()
        .map(|(i, s)| StaticSampler {
            filter: s.filter,
            address_u: s.address[0],
            address_v: s.address[1],
            address_w: s.address[2],
            mip_lod_bias: s.mip_lod_bias,
            max_anisotropy: s.max_anisotropy,
            comparison_func: s.comparison,
            border_color: s.border,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
            shader_register: i as u32,
            register_space: 0,
        })
        .collect()
}

/// P2 census: the title's graphics pipelines made on Metal too, on a thread
/// of their own, and only counted (nothing draws with them yet). Each stage
/// goes through Metal Shader Converter (with the disk cache) and the pair
/// becomes a render pipeline in the state F7's map gives.
/// Off unless `VICTORY_METAL_CENSUS=1` (not yet run in the game).
pub(crate) fn census_graphics(
    shaders: Vec<std::sync::Arc<crate::pipeline::Shader>>,
    input: super::metal_render_map::PipelineStateInput,
) {
    static ON: OnceLock<bool> = OnceLock::new();
    if mode() != Mode::Compute || !*ON.get_or_init(|| std::env::var("VICTORY_METAL_CENSUS").is_ok_and(|v| v == "1")) {
        return;
    }
    type Job = (Vec<std::sync::Arc<crate::pipeline::Shader>>, super::metal_render_map::PipelineStateInput);
    static TX: OnceLock<Option<std::sync::Mutex<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("metal census".into())
            .spawn(move || {
                let mut c = Census::default();
                for (shaders, input) in rx {
                    c.one(&shaders, &input);
                }
            })
            .ok()?;
        Some(std::sync::Mutex::new(tx))
    });
    if let Some(tx) = tx {
        let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send((shaders, input));
    }
}

#[derive(Default)]
struct Census {
    pipelines: u64,
    made: u64,
    stage_ok: u64,
    stage_failed: u64,
    pipeline_failed: u64,
    with_inputs: u64,
    reasons: HashMap<String, u64>,
}

impl Census {
    fn one(&mut self, shaders: &[std::sync::Arc<crate::pipeline::Shader>], input: &super::metal_render_map::PipelineStateInput) {
        let Some(m) = backend() else { return };
        let _pool = victory_metal::Pool::new();
        self.pipelines += 1;
        if !input.elements.is_empty() {
            self.with_inputs += 1;
        }
        let mut vertex = None;
        let mut fragment = None;
        let mut failed = false;
        for s in shaders {
            let stage = match s.stage {
                "vertex" => Stage::Vertex,
                "pixel" => Stage::Fragment,
                _ => continue,
            };
            let Some(t) = s.translated() else { continue };
            match convert_cached(t, stage).and_then(|c| {
                m.compiler.library(&c.metallib).map(|l| (l, c.entry.clone())).map_err(|e| e.to_string())
            }) {
                Ok(lib) => {
                    self.stage_ok += 1;
                    if stage == Stage::Vertex {
                        vertex = Some(lib);
                    } else {
                        fragment = Some(lib);
                    }
                }
                Err(e) => {
                    self.stage_failed += 1;
                    failed = true;
                    self.reason(format!("{} stage: {e}", s.stage));
                }
            }
        }
        if !failed && let Some((vlib, vname)) = &vertex {
            let desc = render_desc(&super::metal_render_map::map_pipeline_state(input));
            let pixel = fragment.as_ref().map(|(l, n)| (l.as_ref(), n.as_str()));
            match m.device.render_pipeline_desc((vlib, vname), pixel, &desc) {
                Ok(_) => self.made += 1,
                Err(e) => {
                    self.pipeline_failed += 1;
                    self.reason(format!("pipeline: {e}"));
                }
            }
        }
        if self.pipelines.is_power_of_two() || self.pipelines % 256 == 0 {
            tracing::info!(
                pipelines = self.pipelines,
                made = self.made,
                stages_converted = self.stage_ok,
                stages_failed = self.stage_failed,
                pipelines_refused = self.pipeline_failed,
                with_vertex_inputs = self.with_inputs,
                "Metal census of graphics pipelines"
            );
        }
    }

    fn reason(&mut self, text: String) {
        let key: String = text.chars().take(160).collect();
        let n = self.reasons.entry(key.clone()).or_insert(0);
        *n += 1;
        if *n == 1 && self.reasons.len() <= 48 {
            tracing::warn!(reason = %key, "Metal census: a graphics pipeline did not make it (first of its kind)");
        }
    }
}

const CONVERSION_CACHE_BYTES: usize = 64 * 1024 * 1024;
type ConversionCache = BuildCache<(blake3::Hash, u32), super::metal_static_samplers::Bound<Converted>, String>;
static CONVERSIONS: LazyLock<ConversionCache> =
    LazyLock::new(|| BuildCache::new(CONVERSION_CACHE_BYTES));

static STATIC_SAMPLER_TABLES: LazyLock<Mutex<StaticSamplerTables>> = LazyLock::new(Mutex::default);

fn backend_made() -> bool {
    matches!(BACKEND.get(), Some(Some(_)))
}

/// [`MetalBackend::bind_static_samplers`] once the backend is made (not
/// `backend()`: a conversion must not wait on, or start, its making).
/// Returns false if the binding has to wait for the backend; a top level
/// with no room for the table does not wait.
pub(crate) fn bind_static_samplers(c: &mut Converted, root_params: usize, samplers: &[StaticSampler], shader: &str) -> bool {
    use super::metal_static_samplers::{MISSES, Miss, table_index};
    if samplers.is_empty() {
        return true;
    }
    if table_index(&c.top_level, root_params).is_none() {
        MISSES.record(Miss::NoTableSlot, shader, samplers.len(), samplers.len());
        return true;
    }
    if let Some(Some(backend)) = BACKEND.get() {
        backend.bind_static_samplers(c, root_params, samplers, shader);
        return true;
    }
    MISSES.record(Miss::BackendNotReady, shader, samplers.len(), samplers.len());
    false
}

/// Share decoded and freshly converted stages across PSO variants. A program
/// `VICTORY_MSC_BOUNDS_SHADERS` lists converts with the bounds check ([`crate::msc_bounds`]).
pub(crate) fn convert_cached(t: &crate::pipeline::Translated, stage: Stage) -> Result<Arc<Converted>, String> {
    convert_cached_compat(&t.host, stage, crate::msc_bounds::compat(t.msc_bounds))
}

/// [`convert_cached`] with the compatibility flags `compat` (`None`: the run's).
pub(super) fn convert_cached_compat(host: &HostShader, stage: Stage, compat: Option<u32>) -> Result<Arc<Converted>, String> {
    let params = root_params(host);
    let samplers = static_samplers(host);
    let key = msc_cache_key(&host.dxil, &params, &samplers, compat);
    super::metal_static_samplers::get_bound(&CONVERSIONS, (key, stage as u32), backend_made, || {
        let mut converted = load_or_convert(&host.dxil, stage, &params, &samplers, key, false, compat)?;
        if compat.is_some() {
            crate::msc_bounds::note_converted(stage);
        }
        let shader = &key.to_hex()[..32];
        let waiting = !bind_static_samplers(&mut converted, params.len(), &samplers, shader);
        let bytes = size_of::<Converted>()
            + converted.metallib.capacity()
            + converted.entry.capacity()
            + converted.top_level.bytes.capacity()
            + converted.top_level.layout.capacity() * size_of::<victory_metal::ir::Location>()
            + converted.vertex_inputs.capacity() * size_of::<victory_metal::msc::VertexInputInfo>()
            + converted.vertex_inputs.iter().map(|input| input.name.capacity()).sum::<usize>();
        Ok((converted, bytes, waiting))
    })
}

/// `compat`: the compatibility flags ([`convert_cached_compat`]; `None`: the run's).
pub(super) fn convert_with_cache(
    host: &HostShader,
    stage: Stage,
    require_cache: bool,
    compat: Option<u32>,
) -> Result<Converted, String> {
    let params = root_params(host);
    let samplers = static_samplers(host);
    let key = msc_cache_key(&host.dxil, &params, &samplers, compat);
    load_or_convert(&host.dxil, stage, &params, &samplers, key, require_cache, compat)
}

fn load_or_convert(
    dxil: &[u8],
    stage: Stage,
    params: &[RootParam],
    samplers: &[StaticSampler],
    key: blake3::Hash,
    require_cache: bool,
    compat: Option<u32>,
) -> Result<Converted, String> {
    let path = msc_cache_dir().map(|dir| {
        let suffix = if stage == Stage::Compute { "vmsc".into() } else { format!("{stage:?}.vmsc") };
        dir.join(format!("{}.{suffix}", &key.to_hex()[..32]))
    });
    if require_cache && path.is_none() {
        return Err("Metal shader cache directory unavailable".into());
    }
    if let Some(path) = &path
        && let Ok(bytes) = crate::read_file(path)
        && let Some(c) = Converted::from_bytes(&bytes)
    {
        STATS.cache_hit();
        return Ok(c);
    }
    let start = Instant::now();
    let result = victory_metal::msc::convert_with_compat(dxil, stage, params, samplers, compat);
    CompileStats::time(&STATS.msc_us, start.elapsed());
    let c = result.map_err(|e| e.to_string())?;
    if let Some(path) = &path
        && let Err(error) = save_conversion(path, &c)
        && require_cache
    {
        return Err(error);
    }
    Ok(c)
}

/// F7's map as victory-metal's render pipeline description.
pub(crate) fn render_desc(map: &super::metal_render_map::RenderPipelineMap) -> victory_metal::render::RenderPipelineDesc {
    let mut d = victory_metal::render::RenderPipelineDesc::default();
    for (out, c) in d.colors.iter_mut().zip(&map.color) {
        let Some(c) = c else { continue };
        out.pixel_format = c.pixel_format.map_or(0, |f| f as u64 as u32);
        out.blending = c.blending_enabled;
        out.src_rgb = c.source_rgb_factor.map_or(1, |f| f as u64 as u8);
        out.dst_rgb = c.destination_rgb_factor.map_or(0, |f| f as u64 as u8);
        out.op_rgb = c.rgb_operation.map_or(0, |f| f as u64 as u8);
        out.src_alpha = c.source_alpha_factor.map_or(1, |f| f as u64 as u8);
        out.dst_alpha = c.destination_alpha_factor.map_or(0, |f| f as u64 as u8);
        out.op_alpha = c.alpha_operation.map_or(0, |f| f as u64 as u8);
        out.write_mask = c.write_mask.0 as u8;
    }
    d.depth_format = map.depth_format.map_or(0, |f| f as u64 as u32);
    d.stencil_format = map.stencil_format.map_or(0, |f| f as u64 as u32);
    d.sample_count = map.raster_sample_count.clamp(1, 8) as u8;
    d.alpha_to_coverage = map.alpha_to_coverage;
    d.topology_class = map.input_primitive_topology.map_or(0, |t| t as u64 as u32);
    d
}
