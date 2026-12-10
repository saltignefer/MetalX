//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex};
#[cfg(any(windows, test))]
use std::sync::OnceLock;

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;
#[cfg(any(windows, test))]
use crate::shader_cache::PixelVariant;

#[cfg(any(windows, test))]
pub(crate) mod pso_hints;
#[cfg(any(windows, test))]
pub(crate) mod pso_tg_cap;
#[cfg(any(windows, test))]
pub(crate) mod mesh_tg_cap;
#[cfg(any(windows, test))]
pub(crate) mod mesh_compact;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod frontend;
#[cfg(any(windows, test))]
pub(crate) mod rectangle_pixel;
pub mod dxil_warm;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Owned copy for late translation, including integer pixel targets
    /// after the title frees its copy.
    container: Vec<u8>,
    /// The container parsed once for every translation of it
    /// ([`frontend::Frontend`]).
    #[cfg(any(windows, test))]
    frontend: OnceLock<Result<frontend::Frontend, String>>,
    #[cfg(any(windows, test))]
    translated: OnceLock<Option<Arc<Translated>>>,
    #[cfg(any(windows, test))]
    pixel_variants: OnceLock<Box<Mutex<PixelVariants>>>,
    #[cfg(windows)]
    ambient_pass: OnceLock<Option<crate::backend::metal_ambient::Pass>>,
    #[cfg(windows)]
    ambient_sky: OnceLock<bool>,
    #[cfg(windows)]
    skin_material: OnceLock<bool>,
    #[cfg(windows)]
    raw_memory_stores: OnceLock<bool>,
    #[cfg(windows)]
    pub(crate) heap_access: OnceLock<Option<crate::backend::metal_submit_plan::HeapAccess>>,
    #[cfg(windows)]
    pub(crate) indirect_write_bindings: OnceLock<Option<Vec<crate::backend::metal_submit_plan::IndirectWriteBinding>>>,
    /// `VICTORY_METAL_PARTICLE_CONCURRENT`: the compute program's static
    /// access facts ([`crate::backend::metal_ccs_summary`]), made with the
    /// heap accesses; `None` when its resources do not trace.
    #[cfg(windows)]
    pub(crate) access_summary: OnceLock<Option<Arc<crate::backend::metal_ccs_summary::AccessSummary>>>,
    /// `VICTORY_METAL_PLAN_PSO_DEPTH_FAST`: inline immutable compiled compute PSO
    /// (zero `Mutex` / `HashMap` / `blake3` on steady-state dispatch).
    #[cfg(windows)]
    pub(crate) metal_compute_pso: OnceLock<Arc<crate::backend::metal::MetalCompute>>,
    /// `VICTORY_AB` shader lever: its pipelines per side, `None` when not paired
    /// (`backend::metal::ab_shader`), decided once.
    #[cfg(windows)]
    pub(crate) metal_ab_pair: OnceLock<Option<Arc<crate::backend::metal::AbPair>>>,
    /// Whether it is a pixel program of the title's decoration bake
    /// ([`Shader::is_bake_pixel`]), looked at once.
    #[cfg(any(windows, test))]
    bake_pixel: OnceLock<bool>,
    /// Whether it is a `CS_RaytracingResolve` program
    /// ([`Shader::is_ray_resolve`]), looked at once.
    #[cfg(any(windows, test))]
    ray_resolve: OnceLock<bool>,
    /// `VICTORY_METAL_DEPS_CENSUS=1`: cached static reason, class (`T`/`B`/`W`),
    /// and table bindings why `metal_heap_access` returned `None` for this shader,
    /// computed at most once per shader.
    #[cfg(any(windows, test))]
    pub(crate) heap_unexact_info: OnceLock<crate::backend::metal_deps_census::UnexactShaderInfo>,
    /// The title's own key of the program, only for a container made from
    /// loose pieces ([`pieces`]); `None` for every container the title
    /// passed itself, so with `VICTORY_PIPELINE_PIECES` unset it is `None`
    /// everywhere and [`Shader::is`] is plain hash equality.
    #[cfg(any(windows, test))]
    program: Option<victory_shader::pieces::ProgramHash>,
    /// The logged hashes of the title's own containers of the same program
    /// ([`known`]), resolved on first ask.
    #[cfg(any(windows, test))]
    stock: OnceLock<Vec<String>>,
}

#[cfg(any(windows, test))]
/// One cell per variant: the map is locked only to find a cell, and a
/// variant translates once, outside the lock, while other variants of the
/// shader translate or are read.
type PixelVariants = HashMap<PixelVariant, Arc<OnceLock<Result<Arc<Translated>, String>>>>;

/// A translation this slow is a warning: a launch hang was one prewarm-only
/// pixel shader (3e25bd90f7b8c2ab) translating for ~16 minutes.
#[cfg(any(windows, test))]
const SLOW_TRANSLATION_MS: u64 = 5000;

#[cfg(any(windows, test))]
fn variant_label(variant: PixelVariant) -> String {
    if variant == PixelVariant::default() {
        return "default".into();
    }
    format!(
        "int_targets={:#x} rect={} quad_mask={}",
        variant.integer_targets, variant.rectangle, variant.quad_mask
    )
}

/// The `shader translated` line, with what an outlier needs: its time,
/// variant and DXIL size; a slow translation is a warning, with its phases
/// ([`translate_recorded`]; all zero when it came from the disk cache).
#[cfg(any(windows, test))]
fn log_translation(
    stage: &str,
    hash: &str,
    variant: PixelVariant,
    elapsed: std::time::Duration,
    done: &Result<Translated, String>,
    phases: victory_shader::phases::Phases,
) {
    let elapsed_ms = elapsed.as_millis() as u64;
    let variant = variant_label(variant);
    let (spill_ms, structure_ms, nodes, resource_ms, io_ms, lower_ms, retries, opt_ms) = (
        phases.spill_us / 1000,
        phases.structure_us / 1000,
        phases.nodes,
        phases.resource_us / 1000,
        phases.io_us / 1000,
        phases.lower_us / 1000,
        phases.retries(),
        phases.opt_us / 1000,
    );
    match done {
        Ok(t) if elapsed_ms > SLOW_TRANSLATION_MS => tracing::warn!(
            stage, hash, %variant, elapsed_ms, dxil_bytes = t.host.dxil.len(),
            user_data = t.host.user_data.len(), samplers = t.host.samplers.len(),
            spill_ms, structure_ms, nodes, resource_ms, io_ms, lower_ms, retries, opt_ms,
            "shader translated slowly"
        ),
        Ok(t) => tracing::info!(
            stage, hash, %variant, elapsed_ms, dxil_bytes = t.host.dxil.len(),
            user_data = t.host.user_data.len(), samplers = t.host.samplers.len(),
            "shader translated"
        ),
        Err(error) if elapsed_ms > SLOW_TRANSLATION_MS => tracing::warn!(
            stage, hash, %variant, elapsed_ms, %error,
            spill_ms, structure_ms, nodes, resource_ms, io_ms, lower_ms, retries, opt_ms,
            "shader translation failed slowly"
        ),
        Err(_) => {}
    }
}

#[cfg(any(windows, test))]
impl Shader {
    pub(crate) fn container(&self) -> &[u8] {
        &self.container
    }

    /// The container parsed, its program found and its code read, once for
    /// the default translation, every variant and the heap accesses.
    pub(crate) fn frontend(&self) -> &Result<frontend::Frontend, String> {
        frontend::Frontend::once(&self.frontend, &self.container)
    }

    /// W12-254b: whether this shader contains raw-address memory stores/atomics
    /// (`Flat`/`Global` non-scratch, or non-buffer `Smem`) that can write
    /// arbitrary title memory through `SLOT_MEMORY`. Fail-closed (`true`) if
    /// parsing/decoding fails.
    #[cfg(windows)]
    pub(crate) fn has_raw_memory_stores(&self) -> bool {
        *self.raw_memory_stores.get_or_init(|| {
            self.frontend()
                .as_ref()
                .ok()
                .and_then(|fe| fe.program(&self.container).ok())
                .is_none_or(|p| crate::backend::metal_depth_uav_scope::shader_has_raw_memory_stores(&p.patched_code()))
        })
    }
}

/// What a pipeline of `shaders` does only for rays
/// ([`crate::backend::metal_rt::RayPass`]): a compute pipeline's program by
/// the names it carries.
#[cfg(any(windows, test))]
fn metal_ray_pass(shaders: &[Arc<Shader>]) -> crate::backend::metal_rt::RayPass {
    use crate::backend::metal_rt::{RayPass, ray_pass};
    match shaders {
        [shader] if shader.stage == "compute" => ray_pass(|name| shader.has_name(name)),
        _ => RayPass::No,
    }
}

/// The native counterpart to `make::too_dear`. Native Metal defaults to
/// leaving activation off. The explicit ray setting takes precedence over
/// the existing activation override.
#[cfg(windows)]
pub(crate) fn metal_rays_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var_os("VICTORY_RAYS").as_deref() {
        Some(v) if v == "0" => false,
        Some(v) if v == "1" => true,
        _ => std::env::var_os("VICTORY_ACTIVATE_RAYS").is_some_and(|v| v == "1"),
    })
}

/// The run's ray-tracing switches on native Metal
/// ([`crate::backend::metal_rt::Switches`]).
#[cfg(windows)]
fn metal_rt_switches() -> crate::backend::metal_rt::Switches {
    static SWITCHES: OnceLock<crate::backend::metal_rt::Switches> = OnceLock::new();
    *SWITCHES.get_or_init(|| {
        // After the backend (and native ray tracing) started: read once.
        let native = crate::backend::metal_rt_bridge::tracing_now();
        let switches = crate::backend::metal_rt::Switches::read(metal_rays_enabled(), native, |name| std::env::var(name).ok());
        if crate::backend::metal::mode().renders() {
            tracing::info!(
                ?switches,
                structures = switches.structures(),
                native,
                "Metal ray tracing: without the structures their builder and the passes that only serve rays are left out and every ray misses (VICTORY_RAYS=1 or VICTORY_BVH_BUILDER=1 builds them)"
            );
        }
        switches
    })
}

/// What a native Metal program that reads title memory by address sees of
/// it ([`crate::backend::metal_rt::Sight`]; `lifted`: it traces the native
/// structures).
#[cfg(windows)]
pub(crate) fn metal_sight(lifted: bool) -> crate::backend::metal_rt::Sight {
    use crate::backend::metal_rt::Sight;
    if !crate::backend::metal::mode().renders() {
        return Sight::Live;
    }
    let sight = metal_rt_switches().sight(lifted);
    static SEEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
    let n = SEEN[sight as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(?sight, dispatches = n, "Metal: title memory by address, as ray tracing allows");
    }
    sight
}

/// The builder's stages on native Metal: their shaders, and whether they
/// run ([`crate::backend::metal_rt::BuilderGate`]).
#[cfg(windows)]
struct MetalBuilder {
    shaders: Vec<Arc<Shader>>,
    gate: crate::backend::metal_rt::BuilderGate,
}

#[cfg(windows)]
static METAL_BUILDER: Mutex<MetalBuilder> =
    Mutex::new(MetalBuilder { shaders: Vec::new(), gate: crate::backend::metal_rt::BuilderGate::new() });

/// At a dispatch of a builder pipeline on native Metal: whether the builder
/// runs. Never without the structures; with them, only while every stage
/// the title has made has a Metal pipeline (a stage still being made rests
/// them all for this frame and the next).
#[cfg(windows)]
fn metal_builder_runs() -> bool {
    if !metal_rt_switches().structures() {
        return false;
    }
    let Some(metal) = crate::backend::metal::backend() else {
        return false;
    };
    let frame = crate::frame::current();
    let mut builder = METAL_BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    let MetalBuilder { shaders, gate } = &mut *builder;
    let mut asked = None;
    let runs = gate.runs(frame, || {
        let missing = shaders.iter().filter(|shader| metal.compute_pipeline_shader(shader).is_err()).count();
        asked = Some(missing);
        missing
    });
    match asked {
        Some(0) => tracing::info!(
            pipelines = shaders.len(),
            frame,
            "Metal: the ray-tracing structure builder runs: all of its programs have pipelines"
        ),
        Some(missing) => {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                tracing::warn!(
                    missing,
                    of = shaders.len(),
                    frame,
                    "Metal: the ray-tracing structure builder rests for this frame and the next: not all of its programs have a pipeline, and its stages run all or none"
                );
            }
        }
        None => {}
    }
    runs
}

/// A dispatch of the title's pipeline `this` was dropped on native Metal
/// after it was let through: if it is a stage of the structure builder, none
/// runs for the rest of this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn metal_builder_dropped(this: This) {
    if is_builder(this) {
        let frame = crate::frame::current();
        METAL_BUILDER.lock().unwrap_or_else(|e| e.into_inner()).gate.dropped(frame);
    }
}

/// Dispatches left out on native Metal because they only serve rays
/// ([`metal_leaves_out`]): one count per
/// [`crate::backend::metal_rt::RayPass::LEFT_OUT`], then the builder's.
#[cfg(windows)]
static METAL_LEFT_OUT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Whether a dispatch of the title's pipeline `this` is left out on native
/// Metal on purpose (not a drop): a pass that only serves rays while the
/// structures are off, or a stage of the structure builder while it is off
/// or rests (`backend::metal_rt`). Counted, and logged at powers of two.
#[cfg(windows)]
pub(crate) fn metal_leaves_out(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    use crate::backend::metal_rt::RayPass;
    if this.is_null() || !crate::backend::metal::mode().renders() {
        return false;
    }
    let p = pipeline(this);
    let kind = if p.metal_left_out {
        RayPass::LEFT_OUT.iter().position(|&pass| pass == p.metal_ray_pass).unwrap_or(0)
    } else if p.builder && !metal_builder_runs() {
        RayPass::LEFT_OUT.len()
    } else {
        return false;
    };
    METAL_LEFT_OUT[kind].fetch_add(1, Relaxed);
    static ALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = ALL.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let c: Vec<u64> = METAL_LEFT_OUT.iter().map(|c| c.load(Relaxed)).collect();
        tracing::info!(
            dispatches = n,
            activate = c[0],
            resolve = c[1],
            skin = c[2],
            trace = c[3],
            builder = c[4],
            "Metal: dispatches left out for ray tracing so far (passes that only serve rays, builder stages off or resting)"
        );
    }
    true
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

impl Shader {
    /// Warm without retaining the container in the runtime shader table.
    #[cfg(windows)]
    pub(crate) fn for_warmup(stage: &'static str, container: Vec<u8>) -> Arc<Self> {
        let full = blake3::hash(&container);
        Arc::new(Self {
            stage,
            hash: full.to_hex()[..16].to_owned(),
            container,
            frontend: OnceLock::new(),
            translated: OnceLock::new(),
            pixel_variants: OnceLock::new(),
            ambient_pass: OnceLock::new(),
            ambient_sky: OnceLock::new(),
            skin_material: OnceLock::new(),
            raw_memory_stores: OnceLock::new(),
            heap_access: OnceLock::new(),
            indirect_write_bindings: OnceLock::new(),
            access_summary: OnceLock::new(),
            metal_compute_pso: OnceLock::new(),
            metal_ab_pair: OnceLock::new(),
            bake_pixel: OnceLock::new(),
            ray_resolve: OnceLock::new(),
            heap_unexact_info: OnceLock::new(),
            program: None,
            stock: OnceLock::new(),
        })
    }

    /// `VICTORY_METAL_DEPS_CENSUS=1`: caches the static reason, class (`T`/`B`/`W`),
    /// and listed table bindings when `metal_heap_access` returned `None` for this
    /// shader so repeated unexact dispatches/draws are O(1).
    #[cfg(any(windows, test))]
    pub(crate) fn cached_heap_unexact_info(
        &self,
        analyze: impl FnOnce() -> crate::backend::metal_deps_census::UnexactShaderInfo,
    ) -> &crate::backend::metal_deps_census::UnexactShaderInfo {
        self.heap_unexact_info.get_or_init(analyze)
    }

    /// `VICTORY_METAL_DEPS_CENSUS=1`: caches the static reason why `metal_heap_access`
    /// returned `None` for this shader so repeated unexact dispatches are O(1).
    #[cfg(test)]
    pub(crate) fn cached_heap_unexact_reason(
        &self,
        analyze: impl FnOnce() -> crate::backend::metal_deps_census::UnexactReason,
    ) -> crate::backend::metal_deps_census::UnexactReason {
        self.cached_heap_unexact_info(|| crate::backend::metal_deps_census::UnexactShaderInfo {
            reason: analyze(),
            class: crate::backend::metal_deps_census::UnexactClass::W,
            bindings: Vec::new(),
        })
        .reason
    }
}

#[cfg(test)]
pub(crate) fn shader_for_test(stage: &'static str, container: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(container);
    Arc::new(Shader {
        stage,
        hash: full.to_hex()[..16].to_owned(),
        container: container.to_vec(),
        frontend: OnceLock::new(),
        translated: OnceLock::new(),
        pixel_variants: OnceLock::new(),
        #[cfg(windows)]
        ambient_pass: OnceLock::new(),
        #[cfg(windows)]
        ambient_sky: OnceLock::new(),
        #[cfg(windows)]
        skin_material: OnceLock::new(),
        #[cfg(windows)]
        raw_memory_stores: OnceLock::new(),
        #[cfg(windows)]
        heap_access: OnceLock::new(),
        #[cfg(windows)]
        indirect_write_bindings: OnceLock::new(),
        #[cfg(windows)]
        access_summary: OnceLock::new(),
        #[cfg(windows)]
        metal_compute_pso: OnceLock::new(),
        #[cfg(windows)]
        metal_ab_pair: OnceLock::new(),
        bake_pixel: OnceLock::new(),
        ray_resolve: OnceLock::new(),
        heap_unexact_info: OnceLock::new(),
        program: None,
        stock: OnceLock::new(),
    })
}

/// The archive key uses a fixed shader-stage order and the rasterizer state
/// that Metal actually supports. The D3D12 line-AA and forced-sampling fields
/// do not affect the Metal pipeline; its sample count is hashed separately
/// as part of the input.
#[cfg(any(windows, test))]
pub(crate) fn graphics_pso_key(
    shaders: &[Arc<Shader>],
    input: &crate::backend::metal_render_map::PipelineStateInput,
    variant: impl std::fmt::Debug,
) -> [u8; 32] {
    graphics_pso_key_tagged(shaders, input, variant, pso_hints::enabled(), mesh_tg_cap::enabled())
}

/// [`graphics_pso_key`] with the Apple9 hints lever given: on, the hinted
/// descriptor gets its own key; off, the key is the one from before the lever.
#[cfg(test)]
fn graphics_pso_key_with(
    shaders: &[Arc<Shader>],
    input: &crate::backend::metal_render_map::PipelineStateInput,
    variant: impl std::fmt::Debug,
    hints: bool,
) -> [u8; 32] {
    graphics_pso_key_tagged(shaders, input, variant, hints, false)
}

/// [`graphics_pso_key_with`] with the mesh threadgroup cap lever given too
/// (`VICTORY_METAL_MESH_TG_CAP`): on, a pipeline with a mesh stage gets its own key;
/// off, and for every other pipeline, the key is the one from before the lever.
#[cfg(any(windows, test))]
fn graphics_pso_key_tagged(
    shaders: &[Arc<Shader>],
    input: &crate::backend::metal_render_map::PipelineStateInput,
    variant: impl std::fmt::Debug,
    hints: bool,
    mesh_tg_cap: bool,
) -> [u8; 32] {
    let mesh = shaders.iter().any(|s| s.stage == "mesh");
    let (shaders, input) = normalized_graphics_state(shaders, input);
    // (`VICTORY_MSC_BOUNDS_SHADERS`: empty unless a program converts with the bounds check;
    // indices in the normalized stage order, so warm and live orders key alike)
    let bounds = crate::msc_bounds::key_tag(shaders.iter().map(|s| s.hash.as_str()));
    let tag = pso_hints::key_tag(hints);
    let cap = mesh_tg_cap::key_tag(mesh_tg_cap, mesh);
    *blake3::hash(format!("{shaders:?} {input:?} {variant:?}{tag}{cap}{bounds}").as_bytes()).as_bytes()
}

#[cfg(any(windows, test))]
pub(crate) fn normalized_graphics_state(
    shaders: &[Arc<Shader>], input: &crate::backend::metal_render_map::PipelineStateInput,
) -> (Vec<Arc<Shader>>, crate::backend::metal_render_map::PipelineStateInput) {
    let mut shaders = shaders.to_vec();
    shaders.sort_unstable_by_key(|s| {
        let stage = match s.stage {
            "vertex" | "mesh" => 0,
            "pixel" => 1,
            "domain" => 2,
            "hull" => 3,
            "geometry" => 4,
            "amplification" => 5,
            _ => 6,
        };
        (stage, s.stage)
    });
    let mut input = input.clone();
    input.rasterizer.multisample_enable = false;
    input.rasterizer.antialiased_line_enable = false;
    input.rasterizer.forced_sample_count = 0;
    (shaders, input)
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_of(stage, std::borrow::Cow::Borrowed(bytes))
}

/// The shared container for `bytes`, which are kept as they are when they
/// come owned and no pipeline had them yet (a container put together from
/// loose pieces, [`pieces`]: read from title memory once, into this).
fn shader_of(stage: &'static str, bytes: std::borrow::Cow<[u8]>) -> Arc<Shader> {
    #[cfg(any(windows, test))]
    let find_program = pieces::asked() || known::recording();
    #[cfg(not(any(windows, test)))]
    let find_program = false;
    shader_keyed(stage, bytes, find_program)
}

/// [`shader_of`], with whether to read the program key of the container:
/// only a run that makes pipelines from pieces (or fills their index) needs
/// it, so with the switches unset the title's containers are not parsed
/// again. The hash stays the container's own: the pipeline library, the
/// shader cache, the Metal manifest and its graphics recipes key on it, and
/// a pipeline from pieces must not share a key with a stock one.
#[cfg_attr(not(any(windows, test)), allow(unused_variables))]
fn shader_keyed(stage: &'static str, bytes: std::borrow::Cow<[u8]>, find_program: bool) -> Arc<Shader> {
    let full = blake3::hash(&bytes);
    let mut new = false;
    let shader = {
        let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        shaders
            .get_or_insert_with(HashMap::new)
            .entry(*full.as_bytes())
            .or_insert_with(|| {
                new = true;
                KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
                Arc::new(Shader {
                    stage,
                    hash: full.to_hex()[..16].to_owned(),
                    #[cfg(any(windows, test))]
                    program: find_program.then(|| victory_shader::pieces::program_of_pieces(&bytes)).flatten(),
                    #[cfg(any(windows, test))]
                    stock: OnceLock::new(),
                    container: bytes.into_owned(),
                    #[cfg(any(windows, test))]
                    frontend: OnceLock::new(),
                    #[cfg(any(windows, test))]
                    translated: OnceLock::new(),
                    #[cfg(any(windows, test))]
                    pixel_variants: OnceLock::new(),
                    #[cfg(windows)]
                    ambient_pass: OnceLock::new(),
                    #[cfg(windows)]
                    ambient_sky: OnceLock::new(),
                    #[cfg(windows)]
                    skin_material: OnceLock::new(),
                    #[cfg(windows)]
                    raw_memory_stores: OnceLock::new(),
                    #[cfg(windows)]
                    heap_access: OnceLock::new(),
                    #[cfg(windows)]
                    indirect_write_bindings: OnceLock::new(),
                    #[cfg(windows)]
                    access_summary: OnceLock::new(),
                    #[cfg(windows)]
                    metal_compute_pso: OnceLock::new(),
                    #[cfg(windows)]
                    metal_ab_pair: OnceLock::new(),
                    #[cfg(any(windows, test))]
                    bake_pixel: OnceLock::new(),
                    #[cfg(any(windows, test))]
                    ray_resolve: OnceLock::new(),
                    #[cfg(any(windows, test))]
                    heap_unexact_info: OnceLock::new(),
                })
            })
            .clone()
    };
    // A container of the title's own: which program it holds, for the
    // pipelines from pieces of it (outside the table's lock).
    #[cfg(any(windows, test))]
    if new && find_program && shader.program.is_none() {
        known::note_stock(&shader.container, &shader.hash);
    }
    shader
}

/// Puts the translation of a container of the title's into the cache on
/// disk, and with `compute` its host pipeline into the driver's, before any
/// run wants them. Whether it translated, and whether it has a pipeline
/// (`None`: not asked for, or left out).
#[cfg(windows)]
pub fn warm(stage: &'static str, container: &[u8], compute: bool) -> (bool, Option<bool>) {
    let shader = Shader::for_warmup(stage, container.to_vec());
    let translated = shader.translated().is_some();
    let made = (translated && compute).then(|| make::warm(vec![shader])).flatten();
    (translated, made)
}

/// A translated shader and the console resources its code reads.
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    pub(crate) triangle_attributes: bool,
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`buffer_and_image_writes`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    pub(crate) image_stores: bool,
    #[cfg(windows)]
    pub(crate) depth_images: crate::backend::metal_depth_sync::ImageBindings,
    #[cfg(windows)]
    pub(crate) cbv_image_writes: Option<std::sync::Arc<crate::backend::metal_depth_uav_scope::CbvImageWrites>>,
    #[cfg(windows)]
    pub(crate) exact_image_refs: Option<Result<std::sync::Arc<crate::backend::metal_tbdr_exact_slots::ExactImageRefs>, crate::backend::metal_tbdr_exact_slots::UnresolvedWhy>>,
    pub(crate) root_layout: std::sync::OnceLock<Box<[crate::backend::metal_compute_encode_v3::RootSlot]>>,
    /// Whether `VICTORY_MSC_BOUNDS_SHADERS` lists its program ([`crate::msc_bounds`]).
    pub(crate) msc_bounds: bool,
}

#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
impl Translated {
    /// Cached [`crate::backend::metal_compute_encode_v3::root_layout`] of [`Self::host`]
    /// (`VICTORY_METAL_COMPUTE_ENCODE_V3`: zero per-dispatch heap allocation).
    #[inline]
    pub(crate) fn cached_root_layout(&self) -> &[crate::backend::metal_compute_encode_v3::RootSlot] {
        self.root_layout.get_or_init(|| crate::backend::metal_compute_encode_v3::root_layout(&self.host).into_boxed_slice())
    }
}

#[cfg(any(windows, test))]
impl Shader {
    #[cfg(windows)]
    pub(crate) fn ambient_pass(&self) -> Option<crate::backend::metal_ambient::Pass> {
        *self.ambient_pass.get_or_init(|| {
            crate::backend::metal_ambient::Pass::for_container(&self.container, Some(0)).or_else(|| {
                // (a container from pieces holds no names: its program's do)
                self.program
                    .is_some_and(|p| known::program_named(&p, b"CS_ScreenProbes_TemporalResolve"))
                    .then_some(crate::backend::metal_ambient::Pass::Diffuse)
            })
        })
    }

    #[cfg(windows)]
    pub(crate) fn is_ambient_sky(&self) -> bool {
        *self.ambient_sky.get_or_init(|| self.has_name(b"ps_sky_paraboloid_reflection"))
    }

    /// The logged hashes of the title's own containers that hold this
    /// program, for a shader made from pieces (empty for any other, and when
    /// the index has none).
    fn stands_for(&self) -> &[String] {
        match self.program {
            None => &[],
            Some(p) => self.stock.get_or_init(|| known::stock_hashes(&p)),
        }
    }

    /// Whether this shader is the program that the title's container with
    /// logged hash `stock` holds: the same hash, or (for a pipeline made from
    /// pieces, whose containers are ours and so have other hashes) a title
    /// container of the same program. The layer's lists of stock hashes
    /// match through this. For a shader not from pieces it is one string
    /// comparison.
    pub(crate) fn is(&self, stock: &str) -> bool {
        self.hash == stock || self.stands_for().iter().any(|h| h == stock)
    }

    /// Whether the program carries `name` (one of `known::NAMES`): in its
    /// own container or, for a shader from pieces, which holds no names as
    /// text, in a title container of the same program.
    pub(crate) fn has_name(&self, name: &[u8]) -> bool {
        self.container.windows(name.len()).any(|w| w == name)
            || self.program.is_some_and(|p| known::program_named(&p, name))
    }

    /// Whether this is a pixel program of the title's decoration bake, by
    /// the name its container carries ([`known::BAKE_NAMES`]: 51 programs), looked
    /// at once. The bake draws into a corner of its 2048x2048 targets with
    /// sources it picks by index, which must be uploaded before it draws
    /// ([`crate::draw`]'s texture pass). A list of four hashes missed the
    /// one the cutscenes' faces are baked with (`PS_DecorationBlend_0011`,
    /// fcee612943c008e0): its sources were not there, the corner came out
    /// zero and the faces black (port of edsuuu/VI-BR-PORT 10ac68f).
    pub(crate) fn is_bake_pixel(&self) -> bool {
        *self.bake_pixel.get_or_init(|| self.stage == "pixel" && known::BAKE_NAMES.iter().any(|name| self.has_name(name)))
    }

    /// Whether this is a compute program of the ray-resolve kind
    /// (`CS_RaytracingResolve*`, [`crate::backend::metal_rt::RayPass::Resolve`]),
    /// looked at once: the submit planner asks it per encoder
    /// (`VICTORY_METAL_RT_XLATE_BATCH`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn is_ray_resolve(&self) -> bool {
        use crate::backend::metal_rt::{RayPass, ray_pass};
        *self.ray_resolve.get_or_init(|| self.stage == "compute" && ray_pass(|name| self.has_name(name)) == RayPass::Resolve)
    }

    /// Whether the container is a skin lighting material's
    /// ([`crate::backend::metal_ambient::is_skin_material`]), looked at once.
    #[cfg(windows)]
    pub(crate) fn is_skin_material(&self) -> bool {
        *self.skin_material.get_or_init(|| {
            crate::backend::metal_ambient::is_skin_material(self.container(), crate::backend::metal_ambient::skin_wide())
        })
    }

    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    #[cfg(windows)]
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translation().map(Arc::as_ref)
    }

    #[cfg(windows)]
    pub(crate) fn translated_arc(&self) -> Option<Arc<Translated>> {
        self.translation().cloned()
    }

    /// The default form translated as if the translator switches of `set` had those values
    /// (`victory_shader::emit::overrides`, this thread only; `VICTORY_AB`'s shader sides),
    /// through the shader cache under keys of those values. Not kept here.
    #[cfg(windows)]
    pub(crate) fn translated_under(
        &self,
        set: &[(victory_shader::emit::overrides::Switch, Option<&str>)],
    ) -> Result<Translated, String> {
        victory_shader::emit::overrides::with_overrides(set, || translate_from(&self.container, &self.frontend, PixelVariant::default()))
    }

    /// `[vm-rt-ray-flags]`: the lift's report of the default form, from a
    /// translation of the container made here (a disk-cache hit never
    /// translated it). Its result is dropped; only the report is kept.
    #[cfg(windows)]
    pub(crate) fn rt_lift_report(&self) -> Result<victory_shader::emit::RtLift, String> {
        let frontend = self.frontend().as_ref().map_err(Clone::clone)?;
        in_container_context_hash(&frontend.hash.to_hex(), || {
            let program = frontend.program(&self.container)?;
            victory_shader::emit::translate_program(&self.container, program, 0).map_err(|error| error.to_string())?;
            Ok(victory_shader::emit::last_rt_lift())
        })
    }

    #[cfg(windows)]
    pub(crate) fn compacted_translation(
        &self,
        host: victory_shader::emit::HostShader,
    ) -> Result<Arc<Translated>, String> {
        let frontend = self.frontend().as_ref().map_err(Clone::clone)?;
        translate_with_host(&self.container, frontend, |_| Ok(host)).map(keep_translation)
    }

    pub(crate) fn translated_pixel(&self, variant: PixelVariant) -> Result<Arc<Translated>, String> {
        if variant == PixelVariant::default() {
            return self
                .translation()
                .cloned()
                .ok_or_else(|| "pixel shader did not translate".into());
        }
        self.pixel_variant(variant, || {
            let start = std::time::Instant::now();
            let (done, phases) = translate_from_recorded(&self.container, &self.frontend, variant);
            log_translation(self.stage, &self.hash, variant, start.elapsed(), &done, phases);
            done
        })
    }

    /// The translation of `variant`, made once by `make`. The variant map
    /// is held only to find the variant's cell, never while translating.
    fn pixel_variant(
        &self,
        variant: PixelVariant,
        make: impl FnOnce() -> Result<Translated, String>,
    ) -> Result<Arc<Translated>, String> {
        let cell = Arc::clone(
            self.pixel_variants
                .get_or_init(Box::default)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(variant)
                .or_default(),
        );
        cell.get_or_init(|| make().map(keep_translation)).clone()
    }

    fn translation(&self) -> Option<&Arc<Translated>> {
        self.translated
            .get_or_init(|| {
                let start = std::time::Instant::now();
                let ((done, phases), observed) = victory_shader::budget::observe(|| {
                    translate_from_recorded(&self.container, &self.frontend, PixelVariant::default())
                });
                log_translation(self.stage, &self.hash, PixelVariant::default(), start.elapsed(), &done, phases);
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                match &done {
                    Ok(_) => {}
                    Err(e) if self.stage == "mesh" => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "standalone mesh shader does not translate; pipeline may compact its outputs"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                // a container from pieces that did not translate is refused
                // at creation from now on (`pieces::refuse_untranslated`);
                // not one stopped by the budget or a cancellation, which
                // failed for this run only
                if refused_for_good(&done, observed) {
                    pieces::note_untranslated(&self.container);
                }
                done.ok().map(keep_translation)
            })
            .as_ref()
    }
}

/// Whether a failed translation is kept as one for good (`pieces`' list of
/// containers that did not translate, read by later runs): not when the
/// budget stopped it or its degraded attempt failed (`victory_shader::budget`).
#[cfg(any(windows, test))]
fn refused_for_good<T, E>(done: &Result<T, E>, observed: victory_shader::budget::Observed) -> bool {
    done.is_err() && observed.full()
}

#[cfg(any(windows, test))]
fn keep_translation(translation: Translated) -> Arc<Translated> {
    use std::sync::atomic::Ordering::Relaxed;

    KEPT[2].fetch_add(1, Relaxed);
    KEPT[3].fetch_add(translation.host.dxil.len() as u64, Relaxed);
    Arc::new(translation)
}

#[cfg(any(windows, test))]
pub(crate) fn translate(container: &[u8], variant: PixelVariant) -> Result<Translated, String> {
    translate_from(container, &OnceLock::new(), variant)
}

/// [`translate_from`] with the phases of this translation only, recorded when the
/// slow-translation warning that shows them ([`log_translation`]) is on.
#[cfg(any(windows, test))]
fn translate_from_recorded(
    container: &[u8],
    frontend: &OnceLock<Result<frontend::Frontend, String>>,
    variant: PixelVariant,
) -> (Result<Translated, String>, victory_shader::phases::Phases) {
    let scope = victory_shader::phases::Scope::begin(tracing::enabled!(tracing::Level::WARN));
    let translated = translate_from(container, frontend, variant);
    (translated, scope.finish())
}

/// [`translate`] with the container parsed into `frontend` at most once (a
/// [`Shader`] keeps it). The DXIL time includes that parse when this call
/// makes it.
#[cfg(any(windows, test))]
pub(crate) fn translate_from(
    container: &[u8],
    frontend: &OnceLock<Result<frontend::Frontend, String>>,
    variant: PixelVariant,
) -> Result<Translated, String> {
    timed_dxil(container, std::time::Duration::ZERO, variant, || {
        let frontend = frontend::Frontend::once(frontend, container).as_ref().map_err(Clone::clone)?;
        translate_shader(container, frontend, variant)
    })
}

/// [`translate_from`] for offline warm-up, which parsed `program` from
/// `container` in `parse_time` to read its stage and hash: the store decode
/// runs here, only for a shader it admits, and the DXIL time counts the
/// parse, the decode and the translation. Returns the frontend with the
/// translation, so linkage the warm-up emits next reads the same program.
#[cfg(any(windows, test))]
pub(crate) fn translate_parsed(
    container: &[u8],
    program: frontend::Program,
    parse_time: std::time::Duration,
    variant: PixelVariant,
) -> (frontend::Frontend, Result<Translated, String>) {
    timed_dxil(container, parse_time, variant, || {
        let frontend = frontend::Frontend::decode_warm(container, program);
        let translated = translate_shader(container, &frontend, variant);
        (frontend, translated)
    })
}

/// Runs `translate`, recording `earlier` plus its time as DXIL time.
#[cfg(any(windows, test))]
fn timed_dxil<T>(
    container: &[u8],
    earlier: std::time::Duration,
    variant: PixelVariant,
    translate: impl FnOnce() -> T,
) -> T {
    #[cfg(windows)]
    let (start, hits) = (std::time::Instant::now(), crate::shader_cache::thread_hits());
    // (a cache hit translates nothing: only this translation's outcome is reported)
    let (translated, observed) = victory_shader::budget::observe(translate);
    if !observed.full() {
        let (exceeded, degraded) = victory_shader::budget::budget_counts();
        let soft_skips = observed.soft_skips;
        let total_soft_skips = victory_shader::budget::budget_soft_skips();
        let budget_ms = victory_shader::budget::translation_budget().map_or(0, |b| b.as_millis() as u64);
        let hash = blake3::hash(container).to_hex();
        tracing::warn!(
            hash = &hash.as_str()[..16],
            ?observed,
            budget_ms,
            exceeded,
            degraded,
            soft_skips,
            total_soft_skips,
            variant = %variant_label(variant),
            "shader translation ran past its budget"
        );
    } else if observed.soft_skips > 0 {
        let total_soft_skips = victory_shader::budget::budget_soft_skips();
        let hash = blake3::hash(container).to_hex();
        tracing::warn!(
            hash = &hash.as_str()[..16],
            soft_skips = observed.soft_skips,
            total_soft_skips,
            variant = %variant_label(variant),
            "shader translation soft-skipped optional analysis pass over allocation cap"
        );
    }
    #[cfg(windows)]
    if crate::backend::metal::mode().is_on() {
        let hit = crate::shader_cache::thread_hits() != hits;
        crate::backend::metal_compile_stats::record_dxil_time(earlier + start.elapsed(), hit);
    }
    #[cfg(not(windows))]
    let _ = earlier;
    translated
}

/// The budget of one shader translation (`victory_shader::budget`):
/// `VICTORY_SHADER_BUDGET_MS` milliseconds, `0` for none, [`TRANSLATION_BUDGET_MS`]
/// when unset or not a count. Past it a translation is stopped and made again
/// with the optional passes off, then given up: no runaway program holds a
/// compile worker (and a dispatch waiting for it) for minutes.
#[cfg(any(windows, test))]
pub(crate) fn parse_translation_budget(value: Option<&str>) -> Option<std::time::Duration> {
    let ms = value
        .map(str::trim)
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(TRANSLATION_BUDGET_MS);
    (ms != 0).then(|| std::time::Duration::from_millis(ms))
}

/// See [`parse_translation_budget`]: three times [`SLOW_TRANSLATION_MS`]; the
/// heaviest ordinary title programs translate in a few seconds.
#[cfg(any(windows, test))]
const TRANSLATION_BUDGET_MS: u64 = 3 * SLOW_TRANSLATION_MS;

/// The host shader offline warm-up converts for `translation` of
/// `container`: the translation's own, or for a pixel shader that reads
/// per-vertex attributes, the triangle attribute fragment library, emitted
/// from `frontend`'s program (the native code is not parsed again). The
/// error names the step that failed.
#[cfg(any(windows, test))]
pub(crate) fn warm_host(
    container: &[u8],
    frontend: &frontend::Frontend,
    translation: Translated,
) -> Result<victory_shader::emit::HostShader, (&'static str, String)> {
    if !translation.triangle_attributes {
        return Ok(translation.host);
    }
    let program = frontend.program(container).map_err(|error| ("triangle_attribute_fragment", error))?;
    let fragment = victory_shader::emit::translate_triangle_attribute_fragment_program(container, program, 0)
        .map_err(|error| ("triangle_attribute_fragment", error.to_string()))?;
    if !translation.host.same_bindings(&fragment) || translation.host.color_targets() != fragment.color_targets() {
        return Err(("triangle_attribute_linkage", "linked fragment changed its bindings or color targets".into()));
    }
    Ok(fragment)
}

#[cfg(any(windows, test))]
fn translate_shader(
    container: &[u8],
    frontend: &frontend::Frontend,
    variant: PixelVariant,
) -> Result<Translated, String> {
    // The emitter takes the frontend's program: one parse of the native code
    // per container, on a disk cache miss too. A frontend whose facts came
    // from disk (`frontend::fast_shader_hit`) has none parsed: a disk hit then
    // parses nothing, and a miss parses in the emitter.
    translate_with_host(container, frontend, |frontend| {
        if variant.rectangle {
            return rectangle_pixel::translate(container, || frontend.program(container), variant);
        }
        #[cfg(windows)]
        let host = match frontend.parsed_program() {
            Some(program) => crate::shader_cache::host_shader(container, program, variant),
            None => crate::shader_cache::host_shader_container(container, variant),
        };
        #[cfg(not(windows))]
        let host = victory_shader::emit::with_pixel_mask(variant.quad_mask, || {
            victory_shader::emit::translate_program(container, frontend.program(container)?, variant.integer_targets)
                .map_err(|error| error.to_string())
        });
        host
    })
}

/// Runs `translate` (of a container with blake3 hex `hash`) under the settings
/// that name containers, as every translation of it does.
pub(crate) fn in_container_context_hash<R>(hash: &str, translate: impl FnOnce() -> R) -> R {
    // The face programs address LDS past their header's size (`emit::LDS_PAST_HEADER`).
    let past_header = victory_shader::emit::lds_past_header_for(hash);
    // `VICTORY_SHADER_WAVE32_EXACT_LOOP` may name containers (`sky`, a hash list).
    let exact_loop = victory_shader::emit::wave32_exact_loop_for(hash);
    victory_shader::emit::with_wave32_exact_loop(exact_loop, || {
        victory_shader::emit::with_lds_past_header(past_header, translate)
    })
}

/// Runs `translate` (of `container`) under the settings that name containers, as
/// every translation of it does; offline warming too (`dxil_warm`).
pub(crate) fn in_container_context<R>(container: &[u8], translate: impl FnOnce() -> R) -> R {
    in_container_context_hash(&blake3::hash(container).to_hex(), translate)
}

#[cfg(any(windows, test))]
fn translate_with_host(
    container: &[u8],
    frontend: &frontend::Frontend,
    host: impl FnOnce(&frontend::Frontend) -> Result<victory_shader::emit::HostShader, String>,
) -> Result<Translated, String> {
    // The translation depends on it (a view index past a capped heap).
    #[cfg(windows)]
    crate::descriptor::host::probe_view_limit();
    let facts = &frontend.facts;
    let host = in_container_context_hash(&frontend.hash.to_hex(), || host(frontend))?;
    #[cfg(windows)]
    let (depth_images, cbv_image_writes, exact_image_refs) = if crate::backend::metal::mode().renders() {
        // Its own structurisation and resource tracking are not the translation's phases.
        let depth_images = victory_shader::phases::outside(|| frontend.depth_images(container));
        let cbv_image_writes = if crate::backend::metal_depth_uav_scope::mode().enabled()
            && depth_images.writes.is_none()
            && facts.image_stores
        {
            victory_shader::phases::outside(|| {
                frontend
                    .program(container)
                    .ok()
                    .and_then(crate::backend::metal_depth_uav_scope::extract_cbv_image_writes)
                    .map(std::sync::Arc::new)
            })
        } else {
            None
        };
        let exact_image_refs = if crate::backend::metal_tbdr_exact_slots::mode().enabled() && !facts.compute {
            Some(victory_shader::phases::outside(|| {
                frontend
                    .program(container)
                    .map_err(|_| crate::backend::metal_tbdr_exact_slots::UnresolvedWhy::Decode)
                    .and_then(crate::backend::metal_tbdr_exact_slots::extract_exact_image_refs)
                    .map(std::sync::Arc::new)
            }))
        } else {
            None
        };
        (depth_images, cbv_image_writes, exact_image_refs)
    } else {
        (Default::default(), None, None)
    };
    #[cfg(not(windows))]
    let _ = container;
    Ok(Translated {
        triangle_attributes: victory_shader::emit::pixel_needs_triangle_attributes(&host),
        host, threads: facts.threads, used: facts.used.clone(), stores: facts.stores, image_stores: facts.image_stores,
        #[cfg(windows)]
        depth_images,
        #[cfg(windows)]
        cbv_image_writes,
        #[cfg(windows)]
        exact_image_refs,
        root_layout: std::sync::OnceLock::new(),
        msc_bounds: crate::msc_bounds::listed(&frontend.hash.to_hex()[..16]),
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). One that cannot be made turns the
/// builder off for the rest of the run.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made.
    off: bool,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: false,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::Container;
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.native_part()
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs from here on.
#[cfg(windows)]
pub(crate) fn builder_off(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if !b.off {
        b.off = true;
        tracing::warn!(why, "the ray-tracing structure builder is turned off for the rest of the run: its stages run all or none");
    }
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    if !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")) {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing = b.pipelines.iter().filter(|p| !make::now(p)).count();
    if missing > 0 {
        b.off = true;
        tracing::warn!(
            missing,
            of = b.pipelines.len(),
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// What it does only for rays, and whether native Metal neither makes
    /// nor runs it for that ([`crate::backend::metal_rt`]).
    #[cfg(windows)]
    metal_ray_pass: crate::backend::metal_rt::RayPass,
    #[cfg(windows)]
    metal_left_out: bool,
    #[cfg(windows)]
    metal_spec: std::sync::OnceLock<Arc<MetalPipelineSpec>>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        #[cfg(windows)]
        crate::backend::metal::record_used_shader(shader.stage, &shader.hash);
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Immutable input shared by all records of the same Metal pipeline.
#[cfg(windows)]
pub(crate) struct MetalPipelineSpec {
    triangle_list_only: std::sync::OnceLock<bool>,
    pub(crate) shaders: Vec<Arc<Shader>>,
    pub(crate) input: Option<crate::backend::metal_render_map::PipelineStateInput>,
    /// The PSO enables the depth bounds test (`metal_depth_bounds`). Kept
    /// out of `input`, which keys the shader and recipe caches.
    pub(crate) depth_bounds: bool,
}

#[cfg(windows)]
impl MetalPipelineSpec {
    pub(crate) fn requires_triangle_list(&self) -> bool {
        *self.triangle_list_only.get_or_init(|| self.shaders.iter()
            .find(|shader| shader.stage == "pixel")
            .and_then(|shader| shader.translated())
            .is_some_and(|translation| translation.triangle_attributes))
    }
}

/// Returns the shared shaders and optional graphics state of a title pipeline.
#[cfg(windows)]
pub(crate) fn metal_spec(this: This) -> Option<Arc<MetalPipelineSpec>> {
    let p = (!this.is_null()).then(|| pipeline(this))?;
    if p.metal_left_out {
        return None;
    }
    // The structure builder's stages run all or none.
    if p.builder && crate::backend::metal::mode().renders() && !metal_builder_runs() {
        return None;
    }
    Some(p.metal_spec.get_or_init(|| Arc::new(MetalPipelineSpec {
        triangle_list_only: Default::default(),
        shaders: p.shaders.clone(),
        input: p.host.graphics.as_deref().map(|g| g.metal_input()),
        depth_bounds: p.host.graphics.as_deref().is_some_and(|g| g.depth_bounds_test()),
    })).clone())
}

#[cfg(windows)]
pub(crate) fn metal_shader_hash(this: This, stage: &str) -> Option<&'static str> {
    (!this.is_null()).then(|| pipeline(this))?
        .shaders.iter().find(|shader| shader.stage == stage).map(|shader| shader.hash.as_str())
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.iter().any(|h| shader.is(h)))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    if !crate::backend::metal::mode().renders() {
        make::early(&host);
    }
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    let metal_renders = crate::backend::metal::mode().renders();
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
        if metal_renders {
            let mut metal = METAL_BUILDER.lock().unwrap_or_else(|e| e.into_inner());
            metal.shaders.extend(shaders.iter().cloned());
            metal.gate.added();
        }
    }
    #[cfg(windows)]
    let metal_ray_pass = metal_ray_pass(&shaders);
    #[cfg(windows)]
    let metal_left_out = metal_renders && metal_rt_switches().leaves_out(metal_ray_pass);
    // Neither is a builder stage made while the structures are off: its
    // dispatches are left out ([`metal_builder_runs`]).
    #[cfg(windows)]
    let metal_unmade = metal_left_out || (builder && metal_renders && !metal_rt_switches().structures());
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        metal_ray_pass,
        #[cfg(windows)]
        metal_left_out,
        #[cfg(windows)]
        metal_spec: std::sync::OnceLock::new(),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    #[cfg(windows)]
    if (metal_renders || (crate::backend::metal::mode().is_on() && pipeline.host.graphics.is_none()))
        && !metal_unmade
        && !out.is_null()
        && object::is(iid, &PIPELINE_IIDS)
    {
        crate::backend::metal::prewarm_pipeline(
            std::ptr::from_ref(pipeline.as_ref()) as usize,
            &pipeline.shaders,
            pipeline.host.graphics.as_deref(),
        );
    }
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// Slot 0x1c8, DeserializeGraphicsPipelineStateX. A miss causes the title
/// to call CreatePipelineState (0x2b0) with the complete graphics stream.
/// With `VICTORY_PIPELINE_PIECES=1` the pipeline is made from the loose
/// pieces the description names ([`pieces`]) unless they are refused.
pub(crate) extern "system" fn deserialize_graphics_x(
    _: This,
    state: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(any(windows, test))]
    if let Some(answer) = pieces::made(pieces::Kind::Graphics, state, iid, out) {
        return answer;
    }
    let _ = iid;
    console_cache_miss("DeserializeGraphicsPipelineStateX", state, out)
}

/// Slot 0x218, DeserializeComputePipelineStateX. A miss causes the title
/// to call CreateComputePipelineStateX (0x1f0) with the shader container.
/// Pipelines from pieces of this kind are made only when
/// `VICTORY_PIPELINE_PIECES_ONLY` asks for them ([`pieces`]).
pub(crate) extern "system" fn deserialize_compute_x(
    _: This,
    state: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(any(windows, test))]
    if let Some(answer) = pieces::made(pieces::Kind::Compute, state, iid, out) {
        return answer;
    }
    let _ = iid;
    console_cache_miss("DeserializeComputePipelineStateX", state, out)
}

/// The cache state holds console GPU code and driver state. Let the title
/// supply the original descriptions and shader containers through its
/// cache-miss path so they can go through the normal pipeline translator.
fn console_cache_miss(method: &'static str, state: *const u8, out: *mut This) -> HRESULT {
    if out.is_null() {
        return object::E_POINTER;
    }
    // SAFETY: the caller passes writable storage for the result.
    unsafe { out.write(std::ptr::null()) };
    if state.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(method, "console pipeline cache miss");
    // Each miss should be followed by the title's create call for the same
    // pipeline; a title that skipped one would lose an effect silently.
    use crate::zero_census::ZeroCensus;
    static MISSES: ZeroCensus = ZeroCensus::new();
    if let Some(total) = MISSES.note() {
        tracing::info!(site = "pipeline.console_cache_miss", total, method, "zero census");
    }
    object::E_NOTIMPL
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while desc.size - at >= 8 {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if size > desc.size - at {
            break;
        }
        if let Some(stage) = stage {
            // SAFETY: the complete bytecode field starts at +8; the
            // stream itself may be unaligned.
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(any(windows, test))]
mod known;
#[cfg(windows)]
pub(crate) use host::precompiled;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(any(windows, test))]
pub(crate) mod pieces;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    // pipelines from pieces keep the stages that did not translate and the
    // index of the title's programs beside the library
    pieces::use_folder(&dir);
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
    pieces::save();
}

#[cfg(test)]
mod tests {
    /// A translation stopped by the budget (`ShaderError::Budget`) or rescued
    /// only in part never goes into `pieces`' list of containers refused in
    /// later runs; an ordinary failure does.
    #[test]
    fn a_budget_failure_is_not_refused_for_good() {
        use super::refused_for_good;
        use victory_shader::budget::Observed;
        let budget: Result<(), String> = Err(victory_shader::ShaderError::Budget.to_string());
        let stopped = Observed { degraded: false, stopped: true, soft_skips: 0 };
        let failed_degraded = Observed { degraded: true, stopped: true, soft_skips: 0 };
        assert!(!refused_for_good(&budget, stopped));
        assert!(!refused_for_good(&budget, failed_degraded));
        let unsupported: Result<(), String> = Err("unsupported".into());
        assert!(refused_for_good(&unsupported, Observed::default()));
        assert!(!refused_for_good(&Ok::<(), String>(()), Observed::default()));
    }

    #[test]
    fn the_translation_budget_parses_or_falls_back() {
        use super::{TRANSLATION_BUDGET_MS, parse_translation_budget};
        use std::time::Duration;
        let default = Some(Duration::from_millis(TRANSLATION_BUDGET_MS));
        assert_eq!(parse_translation_budget(None), default);
        assert_eq!(parse_translation_budget(Some("")), default);
        assert_eq!(parse_translation_budget(Some("soon")), default);
        assert_eq!(parse_translation_budget(Some(" 2500 ")), Some(Duration::from_millis(2500)));
        assert_eq!(parse_translation_budget(Some("0")), None);
    }

    #[test]
    fn metal_screen_probe_activation_requires_rays() {
        use crate::backend::metal_rt::{RayPass, Switches};
        let activate = shader("compute", b"\0CS_ScreenProbes_ActivateRays_12345678\0");
        let resolve = shader("compute", b"\0CS_ScreenProbes_TemporalResolve_12345678\0");
        let off = Switches::read(false, false, |_| None);
        let on = Switches::read(true, false, |_| None);
        assert_eq!(metal_ray_pass(std::slice::from_ref(&activate)), RayPass::Activate);
        assert!(off.leaves_out(metal_ray_pass(std::slice::from_ref(&activate))));
        assert!(!on.leaves_out(metal_ray_pass(&[activate])));
        assert!(!off.leaves_out(metal_ray_pass(&[resolve])));
    }

    /// Only a compute pipeline's own program is a ray pass: the same names
    /// in a graphics stage, or beside another stage, are not.
    #[test]
    fn metal_ray_passes_are_compute_pipelines() {
        use crate::backend::metal_rt::RayPass;
        for (name, pass) in [
            (&b"\0CS_RaytracingResolve_Opaque_12345678_Wrapped\0"[..], RayPass::Resolve),
            (&b"\0CSComputeSkinningRigidVelocity_1c34db0a_Wrapped\0"[..], RayPass::Skin),
            (&b"\0CS_RaytraceVBuffer_ShaderBinning_WithFar_11223344_Wrapped\0"[..], RayPass::Trace),
            (&b"\0CS_RaytraceVBuffer_Voxels_11223344_Wrapped\0"[..], RayPass::No),
            (&b"\0CS_TraceShadowRays_Checkerboard_559d9f01_Wrapped\0"[..], RayPass::No),
        ] {
            let compute = shader("compute", name);
            assert_eq!(metal_ray_pass(std::slice::from_ref(&compute)), pass);
            // (containers are shared by their bytes: another one for the pixel stage)
            let pixel = shader("pixel", &[b"a pixel stage".as_slice(), name].concat());
            assert_eq!(metal_ray_pass(std::slice::from_ref(&pixel)), RayPass::No);
            assert_eq!(metal_ray_pass(&[compute, pixel]), RayPass::No);
        }
        assert_eq!(metal_ray_pass(&[]), RayPass::No);
    }

    /// The per-encoder ray-resolve check (`VICTORY_METAL_RT_XLATE_BATCH`)
    /// agrees with the pipeline's ray pass: compute programs only.
    #[test]
    fn ray_resolve_shaders_are_resolve_compute_programs() {
        let name = &b"\0CS_RaytracingResolve_Masked_87654321_Wrapped\0"[..];
        assert!(shader("compute", name).is_ray_resolve());
        assert!(!shader("pixel", &[b"another pixel stage".as_slice(), name].concat()).is_ray_resolve());
        assert!(!shader("compute", b"\0CS_Alpha_GenerateShaderBins_2781ba7c\0").is_ray_resolve());
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn key_input() -> crate::backend::metal_render_map::PipelineStateInput {
        use crate::backend::metal_render_map::*;
        let target = RtBlend {
            blend_enable: false,
            logic_op_enable: false,
            src_blend: 2,
            dest_blend: 1,
            blend_op: 1,
            src_blend_alpha: 2,
            dest_blend_alpha: 1,
            blend_op_alpha: 1,
            logic_op: 4,
            render_target_write_mask: 0xf,
        };
        let stencil = StencilFaceDesc {
            fail_op: 1, depth_fail_op: 1, pass_op: 1, func: 8,
        };
        PipelineStateInput {
            blend: BlendDesc {
                alpha_to_coverage: false,
                independent_blend_enable: false,
                render_targets: [target; 8],
            },
            rasterizer: RasterizerDesc {
                fill_mode: 3,
                cull_mode: 3,
                front_counter_clockwise: true,
                depth_bias: 0,
                depth_bias_clamp: 0.0,
                slope_scaled_depth_bias: 0.0,
                depth_clip_enable: true,
                multisample_enable: false,
                antialiased_line_enable: false,
                forced_sample_count: 0,
                conservative_raster_enable: false,
            },
            depth_stencil: DepthStencilDesc {
                depth_enable: false,
                depth_write_mask: false,
                depth_func: 8,
                stencil_enable: false,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front: stencil,
                back: stencil,
            },
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            num_render_targets: 1,
            dsv_format: 0,
            sample_count: 4,
            primitive_topology_type: 3,
            strip_cut: 0,
            elements: Vec::new(),
        }
    }

    /// Every pixel program of the decoration bake is known by its name, not
    /// only the four listed hashes (VI-BR-PORT 10ac68f): the cutscenes'
    /// faces are baked with `PS_DecorationBlend_0011`.
    #[test]
    fn bake_programs_are_known_by_name() {
        let blend = shader("pixel", b"bake test ..\0PS_DecorationBlend_0011_ff00f5de_Wrapped\0..");
        let bake = shader("pixel", b"bake test PS_BakeDecorations_0100_583f45fe_Wrapped");
        let skin = shader("pixel", b"bake test PS_PedSkin_0001");
        let vertex = shader("vertex", b"bake test VS_PS_DecorationBlend_0011");
        assert!(blend.is_bake_pixel());
        assert!(bake.is_bake_pixel());
        assert!(!skin.is_bake_pixel());
        assert!(!vertex.is_bake_pixel(), "a bake's own pixel programs only");
    }

    #[test]
    fn triangle_attribute_pipeline_requires_original_triangle_class_and_disabled_strip_cut() {
        let input = key_input();
        assert!(input.triangle_attribute_compatible());
        let mut cut = input.clone();
        cut.strip_cut = 1;
        assert!(!cut.triangle_attribute_compatible());
        assert_ne!(graphics_pso_key(&[], &input, ()), graphics_pso_key(&[], &cut, ()));
        for topology in [0, 1, 2, 4, 19, 32] {
            let mut unsupported = input.clone();
            unsupported.primitive_topology_type = topology;
            assert!(!unsupported.triangle_attribute_compatible());
        }
        assert!(!format!("{input:?}").contains("strip_cut"));
    }

    #[test]
    fn the_mesh_tg_cap_gives_mesh_pipelines_their_own_key_and_leaves_every_other_key_alone() {
        let mesh = [shader("mesh", b"cap mesh"), shader("pixel", b"cap pixel")];
        let vertex = [shader("vertex", b"cap vertex"), shader("pixel", b"cap pixel")];
        let input = key_input();
        for hints in [false, true] {
            for shaders in [&mesh, &vertex] {
                assert_eq!(
                    graphics_pso_key_tagged(shaders, &input, [3, 5], hints, false),
                    graphics_pso_key_with(shaders, &input, [3, 5], hints),
                    "off keeps the key of before"
                );
            }
            assert_eq!(
                graphics_pso_key_tagged(&vertex, &input, [3, 5], hints, true),
                graphics_pso_key_with(&vertex, &input, [3, 5], hints),
                "a vertex pipeline keeps its key"
            );
            let capped = graphics_pso_key_tagged(&mesh, &input, [3, 5], hints, true);
            assert_ne!(capped, graphics_pso_key_with(&mesh, &input, [3, 5], hints));
            assert_ne!(capped, graphics_pso_key_tagged(&mesh, &input, [3, 5], !hints, true), "the levers stay apart");
        }
        if std::env::var_os("VICTORY_METAL_MESH_TG_CAP").is_none() && std::env::var_os("VICTORY_METAL_MESH_PSO_HINTS").is_none() {
            let legacy = *blake3::hash(format!("{mesh:?} {input:?} {:?}", [3, 5]).as_bytes()).as_bytes();
            assert_eq!(graphics_pso_key(&mesh, &input, [3, 5]), legacy, "unset keeps the key of before");
        }
    }

    #[test]
    fn apple9_hints_get_their_own_key_and_leave_the_unhinted_key_alone() {
        let shaders = [shader("mesh", b"hints mesh"), shader("pixel", b"hints pixel")];
        let input = key_input();
        let legacy = *blake3::hash(format!("{shaders:?} {input:?} {:?}", [3, 5]).as_bytes()).as_bytes();
        let off = graphics_pso_key_with(&shaders, &input, [3, 5], false);
        assert_eq!(off, legacy);
        assert_ne!(graphics_pso_key_with(&shaders, &input, [3, 5], true), off);
        if std::env::var_os("VICTORY_METAL_MESH_PSO_HINTS").is_none() {
            assert_eq!(graphics_pso_key(&shaders, &input, [3, 5]), legacy);
        }
    }

    #[test]
    fn graphics_pso_key_is_independent_of_stage_order() {
        let vs = shader("vertex", b"stage-order test vertex");
        let ps = shader("pixel", b"stage-order test pixel");
        let input = key_input();
        assert_eq!(
            graphics_pso_key(&[vs.clone(), ps.clone()], &input, ()),
            graphics_pso_key(&[ps, vs], &input, ()),
        );
    }

    #[test]
    fn warm_and_live_recipes_share_state_and_preserve_the_existing_archive_key() {
        let mesh = shader("mesh", b"recipe mesh");
        let pixel = shader("pixel", b"recipe pixel");
        let warm = [mesh.clone(), pixel.clone()];
        let input = key_input();
        let legacy_key = blake3::hash(format!("{warm:?} {input:?} {:?}", [3, 5]).as_bytes());
        let mut live = input.clone();
        live.rasterizer.forced_sample_count = 7;
        let shaders = [pixel, mesh];
        assert_eq!(graphics_pso_key_with(&shaders, &live, [3, 5], false), *legacy_key.as_bytes());
        for hints in [false, true] {
            assert_eq!(
                graphics_pso_key_with(&warm, &input, [3, 5], hints),
                graphics_pso_key_with(&shaders, &live, [3, 5], hints),
                "hints={hints}",
            );
        }
        assert_eq!(
            format!("{:?}", normalized_graphics_state(&warm, &input)),
            format!("{:?}", normalized_graphics_state(&shaders, &live)),
        );
    }

    #[test]
    fn graphics_pso_key_preserves_sample_count_but_ignores_unmapped_rasterizer_flags() {
        let shaders = [
            shader("vertex", b"MSAA test vertex"),
            shader("pixel", b"MSAA test pixel"),
        ];
        let warmed = key_input();
        let mut runtime = warmed.clone();
        runtime.rasterizer.multisample_enable = true;
        runtime.rasterizer.antialiased_line_enable = true;
        runtime.rasterizer.forced_sample_count = 4;
        assert_eq!(
            graphics_pso_key(&shaders, &warmed, ()),
            graphics_pso_key(&shaders, &runtime, ()),
        );
        runtime.sample_count = 1;
        assert_ne!(
            graphics_pso_key(&shaders, &warmed, ()),
            graphics_pso_key(&shaders, &runtime, ()),
        );
    }

    #[test]
    fn shader_stream_reads_unaligned_complete_subobjects() {
        let code = [0x71u8, 0x02, 0x83];
        let mut backing = [0u64; 4];
        let bytes = backing.as_mut_ptr().cast::<u8>();
        // SAFETY: the 24-byte subobject fits in the 32-byte backing.
        let stream = unsafe { std::slice::from_raw_parts_mut(bytes.add(1), 24) };
        stream[..4].copy_from_slice(&1u32.to_le_bytes());
        stream[8..16].copy_from_slice(&(code.as_ptr() as usize).to_le_bytes());
        stream[16..24].copy_from_slice(&code.len().to_le_bytes());
        for (size, expected) in [(24, Some(("vertex", code.to_vec()))), (23, None)] {
            let desc = StreamDesc {
                size,
                stream: stream.as_ptr(),
            };
            let mut p = std::ptr::null();
            assert_eq!(
                create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
                S_OK
            );
            assert_eq!(shaders(p), expected.into_iter().collect::<Vec<_>>());
            assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
        }
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    /// A variant translates once, with no lock held: a slow variant keeps
    /// neither another variant of the shader nor the default one waiting,
    /// and a second request of the slow variant waits for its translation.
    #[test]
    fn pixel_variants_translate_once_without_blocking_other_variants() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use std::sync::mpsc;
        use std::time::Duration;

        let bytes = pixel_container(false);
        let pixel = shader("pixel", &bytes);
        let slow = PixelVariant { integer_targets: 0b100, rectangle: false, quad_mask: false };
        let quick = PixelVariant { integer_targets: 0, rectangle: true, quad_mask: false };
        let made = AtomicUsize::new(0);
        let (started, starting) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let (pixel, made, bytes) = (&pixel, &made, &bytes);
        std::thread::scope(|scope| {
            let first = scope.spawn(move || {
                pixel.pixel_variant(slow, || {
                    made.fetch_add(1, SeqCst);
                    started.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(20)).unwrap();
                    translate(bytes, slow)
                })
            });
            starting.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(pixel.pixel_variant(quick, || translate(bytes, quick)).is_ok());
            assert!(pixel.translated_pixel(PixelVariant::default()).is_ok());
            let second = scope.spawn(move || {
                pixel.pixel_variant(slow, || {
                    made.fetch_add(1, SeqCst);
                    translate(bytes, slow)
                })
            });
            std::thread::sleep(Duration::from_millis(50));
            assert!(!second.is_finished(), "the same variant waits for its one translation");
            release.send(()).unwrap();
            let first = first.join().unwrap().unwrap();
            let second = second.join().unwrap().unwrap();
            assert!(Arc::ptr_eq(&first, &second));
            assert!(Arc::ptr_eq(&first, &pixel.translated_pixel(slow).unwrap()));
        });
        assert_eq!(made.load(SeqCst), 1);
    }

    #[test]
    fn pixel_shader_translates_for_integer_targets_after_title_frees_its_container() {
        let mut title_bytes = pixel_container(false);
        let pixel = shader("pixel", &title_bytes);
        let plain = pixel.translated_pixel(PixelVariant::default()).unwrap();
        title_bytes.fill(0);
        drop(title_bytes);

        let integer = pixel
            .translated_pixel(PixelVariant {
                integer_targets: 0b10,
                rectangle: false,
                quad_mask: false,
            })
            .unwrap();
        let rectangle = pixel
            .translated_pixel(PixelVariant { integer_targets: 0b10, rectangle: true, quad_mask: false })
            .unwrap();
        let float_rectangle = pixel
            .translated_pixel(PixelVariant { integer_targets: 0, rectangle: true, quad_mask: false })
            .unwrap();
        assert!(!Arc::ptr_eq(&plain, &float_rectangle));
        let component_types = |translated: &Translated| {
            let container = victory_shader::Container::parse(&translated.host.dxil).unwrap();
            let outputs = container.part(victory_shader::FourCC::OSG1).unwrap().data;
            [24, 56].map(|at| u32::from_le_bytes(outputs[at..at + 4].try_into().unwrap()))
        };
        assert_eq!(component_types(&plain), [3, 3]); // float, float
        assert_eq!(component_types(&integer), [3, 1]); // float, uint
        assert_eq!(component_types(&rectangle), [3, 1]);
        assert_eq!(component_types(&float_rectangle), [3, 3]);
    }

    pub(super) fn pixel_container(primitive_id: bool) -> Vec<u8> {
        let code = [
            0x7e00_02f2u32, // v_mov_b32 v0, 1.0
            0xf800_1001, 0, // exp mrt0.x v0
            0xf800_1811, 0, // exp mrt1.x v0 done
            0xbf81_0000, // s_endpgm
        ];
        const RECORD: usize = 0x68;
        const PATCHES: usize = RECORD + 0x54 + 0x14c;
        const PATCH_BYTES: usize = 404;
        const CODE: usize = PATCHES + 8 * PATCH_BYTES;
        let mut payload = vec![0; CODE];
        payload[..8].copy_from_slice(&6u64.to_le_bytes());
        for slot in [8, 16, 24, 32, 40, 72, 96] {
            payload[slot..slot + 8].copy_from_slice(&0xdead_beef_dead_beefu64.to_le_bytes());
        }
        payload[0x30..0x38].copy_from_slice(&(RECORD as u64).to_le_bytes());
        payload[RECORD..RECORD + 8].copy_from_slice(&(CODE as u64).to_le_bytes());
        payload[RECORD + 8..RECORD + 16].copy_from_slice(&(size_of_val(&code) as u64).to_le_bytes());
        payload[RECORD + 0x14..RECORD + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes());
        for at in (PATCHES..CODE).step_by(PATCH_BYTES) {
            payload[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        payload.extend(code.into_iter().flat_map(u32::to_le_bytes));

        let mut blob = b"FSSM".to_vec();
        blob.extend(0x101u32.to_le_bytes());
        blob.extend((payload.len() as u64).to_le_bytes());
        blob.extend(payload);
        let mut compressed = vec![0; zlib_rs::compress_bound(blob.len())];
        let (stream, status) = zlib_rs::compress_slice(&mut compressed, &blob, Default::default());
        assert_eq!(status, zlib_rs::ReturnCode::Ok);

        let mut dxil = vec![0; 0x18];
        dxil.extend(b"XDAT");
        dxil.extend(
            [1, 0x24, 0x0d, 0x30, 24 + stream.len() as u32]
                .into_iter()
                .flat_map(u32::to_le_bytes),
        );
        dxil.extend(b"XBCH");
        dxil.extend(3u32.to_le_bytes());
        dxil.extend((stream.len() as u64).to_le_bytes());
        dxil.extend((blob.len() as u64).to_le_bytes());
        dxil.extend_from_slice(stream);

        let mut outputs: Vec<_> = [2, 8].into_iter().flat_map(u32::to_le_bytes).collect();
        for target in 0..2 {
            outputs.extend(
                [0, 72, target, 64, 3, target, 1, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes),
            );
        }
        outputs.extend(b"SV_Target\0");

        let mut parts = vec![(b"DXIL", dxil), (b"OSG1", outputs)];
        if primitive_id {
            let mut inputs: Vec<_> = [1, 8, 0, 40, 0, 7, 1, u32::MAX, 1, 0]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            inputs.extend(b"SV_PrimitiveID\0");
            parts.push((b"ISG1", inputs));
        }

        let mut offset = 32 + parts.len() as u32 * 4;
        let offsets: Vec<_> = parts
            .iter()
            .map(|(_, part)| {
                let start = offset;
                offset += 8 + part.len() as u32;
                start
            })
            .collect();
        let mut container = b"DXBC".to_vec();
        container.extend([0; 16]); // The title container's checksum is not required.
        container.extend(
            [1, offset, parts.len() as u32]
                .into_iter()
                .flat_map(u32::to_le_bytes),
        );
        container.extend(offsets.into_iter().flat_map(u32::to_le_bytes));
        for (tag, part) in parts {
            container.extend(tag);
            container.extend((part.len() as u32).to_le_bytes());
            container.extend(part);
        }
        container
    }
}
