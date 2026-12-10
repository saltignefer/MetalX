//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::{RootMask, View};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_UINT};
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// `VICTORY_METAL_RECORD_FAST=1`: the title's recording threads keep the
/// bind cache's storage across `Close`/`Reset`, ask a list whether it
/// records Metal without the global list set, and lay out a dispatch's
/// root parameters once. Each path records the same commands as the
/// default one. Off by default.
pub(crate) fn record_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_RECORD_FAST").is_some_and(|v| v == "1"))
}

/// Whether recording keeps `shader`'s static access facts: every compute
/// program's for `VICTORY_METAL_PARTICLE_CONCURRENT`, a ray-resolve one's for
/// `VICTORY_METAL_RT_RESOLVE_EXACT`.
#[cfg(windows)]
fn keeps_access_summary(shader: &crate::pipeline::Shader) -> bool {
    use crate::backend::metal_submit_plan::{RtResolveExact, access_summaries_wanted, particle_concurrent_enabled};
    access_summaries_wanted(particle_concurrent_enabled(), RtResolveExact::get(), || shader.is_ray_resolve())
}

/// Shader heap accesses that can be evaluated from root state
/// ([`crate::backend::metal_heap_access`]). With
/// `VICTORY_METAL_FAST_SHADER_HIT=1` they come from their disk entry, unless
/// recording also wants this compute program's IR-derived facts (indirect
/// write bindings, the access summary), which only the analysis gives.
#[cfg(windows)]
fn metal_heap_access(shader: &crate::pipeline::Shader) -> Option<&crate::backend::metal_submit_plan::HeapAccess> {
    use crate::backend::metal_heap_access as heap;
    use crate::backend::metal_submit_plan::{HeapAccess, indirect_xlate_bindings_enabled};
    use victory_shader::HwStage;

    fn analyze(shader: &crate::pipeline::Shader) -> Option<HeapAccess> {
        let frontend = shader.frontend().as_ref().ok()?;
        let container = shader.container();
        let wants_ir = frontend.facts.compute && (indirect_xlate_bindings_enabled() || keeps_access_summary(shader));
        if crate::pipeline::frontend::fast_shader_hit() && !wants_ir {
            let dir = crate::backend::metal::msc_cache_dir();
            return heap::cached(dir, container, || heap::of_program(frontend.program(container).ok()?, container));
        }
        // The program the translation found ([`crate::pipeline::frontend`]),
        // not a second parse of the container's native programs.
        let analysis = heap::analyze(frontend.program(container).ok()?, container)?;
        let heap::Analysis { native, ir, resources } = &analysis;
        if native.stage == HwStage::Cs && indirect_xlate_bindings_enabled() {
            let writes = crate::backend::metal_submit_plan::indirect_write_bindings(&native.layout, ir, resources);
            let _ = shader.indirect_write_bindings.set(writes);
        }
        if native.stage == HwStage::Cs && keeps_access_summary(shader) {
            let mut summary = crate::backend::metal_ccs_summary::summarize(
                ir,
                &native.layout,
                &native.used,
                resources,
                crate::backend::metal_ccs_summary::root_kinds_enabled(),
            );
            // `VICTORY_METAL_CCS_HEAP_RESOLVE` (H1): heap image reads alone keep it unresolved.
            if crate::backend::metal_ccs_summary::heap_resolve_enabled() {
                summary.heap_residue = analysis.heap_residue();
            }
            let _ = shader.access_summary.set(Some(std::sync::Arc::new(summary)));
        }
        analysis.heap_access()
    }

    shader.heap_access.get_or_init(|| analyze(shader)).as_ref()
}

/// What the first draw or dispatch with `shader` makes on the title's
/// recording thread when no thread made it before: the default translation
/// and the heap accesses ([`metal_heap_access`]). Both are kept by the
/// shader, so a worker that makes them first changes only where they are
/// made (`VICTORY_METAL_WARM_BINDINGS`, `backend::metal_bind_warm`).
#[cfg(windows)]
pub(crate) fn warm_metal_bindings(shader: &crate::pipeline::Shader) {
    let _ = shader.translated();
    let _ = metal_heap_access(shader);
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it; every program of the bake is also known by its
/// name (`Shader::is_bake_pixel`, 51 of them), which these four predate.
/// They draw into a 256x256 corner of 2048x2048 targets and name no texture
/// in a table. The hashes are the title's own
/// containers'; a pipeline made from pieces is taken for its program
/// (`Shader::is`).
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours, until one of these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

#[derive(Default)]
struct StageBindings {
    dirty: RootMask,
    root_layout: Vec<crate::backend::metal::RootSlot>,
    resolved_roots: Vec<RootWindow>,
    // A byte image of the translated signature. Only the used dwords in
    // dirty title slots and runtime-generated words are patched per op.
    top: Vec<u8>,
    constants_at: usize,
    words: Vec<victory_shader::emit::UserData>,
    dynamic_words: Vec<victory_shader::emit::UserData>,
    word_roots: RootMask,
    descriptor_roots: RootMask,
    reachable_roots: RootMask,
    slot_uses: Vec<Option<crate::backend::metal_submit_plan::DeferredSlot>>,
    deferred: Vec<crate::backend::metal_submit_plan::DeferredSlot>,
    exact_slots: Vec<u32>,
    exact: bool,
    initialized: bool,
    views: Option<MetalViews>,
    needs_memory: bool,
}

impl StageBindings {
    fn initialize(&mut self, t: &crate::pipeline::Translated, shader: &std::sync::Arc<crate::pipeline::Shader>,
        template: &victory_metal::ir::TopLevel) -> Result<(), MetalPackDrop>
    {
        use victory_metal::ir::ResourceType;
        use victory_shader::emit::USER_DATA_SPACE;
        self.views = None;
        self.needs_memory = crate::backend::metal_memory::wants(
            &t.host.root_srvs, &t.host.root_uavs, t.host.user_data.iter().map(|u| u.root),
        );
        crate::backend::metal::root_layout_into(&t.host, &mut self.root_layout);
        // A PSO switch can keep the same root address. Each extent checks
        // its CBV cap and provenance, and each window hint checks its range.
        self.resolved_roots.resize_with(self.root_layout.len(), RootWindow::default);
        self.top.clone_from(&template.bytes);
        self.constants_at = 0;
        let count = t.host.user_data_dwords() as usize;
        if count != 0 {
            let location = template.layout.iter().find(|l|
                l.kind == ResourceType::Constant && l.space == USER_DATA_SPACE && l.slot == 0
            ).ok_or(MetalPackDrop::UserDataLayout)?;
            self.constants_at = location.offset as usize;
            let size = count * 4;
            if size as u64 > location.size || self.constants_at + size > self.top.len() {
                return Err(MetalPackDrop::UserDataLayout);
            }
            self.top[self.constants_at..self.constants_at + size].fill(0);
        }
        self.words.clear();
        self.dynamic_words.clear();
        self.word_roots = RootMask::default();
        self.descriptor_roots = RootMask::default();
        self.reachable_roots = RootMask::default();
        let mut uses = t.host.root_indexed_views.len();
        for &word in &t.host.user_data {
            if matches!(word.root, RootType::Other(_)) {
                self.dynamic_words.push(word);
            } else {
                self.word_roots.mark(word.slot);
                self.words.push(word);
            }
        }
        for u in &t.used {
            if u.root == RootType::Table {
                self.descriptor_roots.mark(u.slot);
                uses += 1;
            }
        }
        for index in &t.host.root_indexed_views {
            self.descriptor_roots.mark(index.table_slot);
            self.descriptor_roots.mark(index.constant_slot);
        }
        self.slot_uses.clear();
        self.slot_uses.resize(uses, None);
        if let Some(access) = metal_heap_access(shader) {
            for &(slot, _) in &access.tables { self.reachable_roots.mark(slot); }
            for index in &access.indexed {
                self.reachable_roots.mark(index.table_slot);
                self.reachable_roots.mark(index.constant_slot);
            }
        }
        self.dirty = RootMask::ALL;
        self.initialized = true;
        Ok(())
    }
}

#[derive(Default)]
struct RootWindow {
    hint: std::cell::Cell<Option<usize>>,
    extent: Option<RootExtent>,
}

struct RootExtent {
    address: u64,
    constant: bool,
    buffer_generation: u64,
    registry: u64,
    len: u64,
    // An unregistered VA was bounded by VirtualQuery. Cover its entire
    // potential length so a mapping growing past the old end invalidates it.
    queried: Option<(u64, smallvec::SmallVec<[u64; 8]>, u64)>,
}

impl RootWindow {
    fn extent(&mut self, address: u64, constant: bool) -> u64 {
        use crate::backend::{metal_memory, title_memory};
        if address == 0 { return 0; }
        let buffer_generation = crate::shadow::buffer_extents_generation();
        let registry = title_memory::title_memory_generation();
        let snapshot = |max: u64| crate::watch::mapping_snapshot(address as usize, max as usize);
        let epoch = |max: u64| crate::watch::overlap_epoch(address as usize, max as usize);
        if let Some(old) = &self.extent
            && old.address == address && old.constant == constant
            && old.buffer_generation == buffer_generation && old.registry == registry
            && old.queried.as_ref().is_none_or(|(max, seq, generation)|
                epoch(*max) == *generation && snapshot(*max).as_ref() == Some(seq))
        {
            return old.len;
        }
        let resource = crate::shadow::buffer_extent(address).map(|(_, end)| end - address);
        let mapped = title_memory::mapped_view_extent(address);
        let mut queried = None;
        let len = metal_memory::root_extent(resource, mapped, constant, |max| {
            let before = snapshot(max);
            let generation = epoch(max);
            let len = victory_metal::chunks::committed_extent(address, max);
            if let Some(seq) = before && epoch(max) == generation && snapshot(max).as_ref() == Some(&seq) {
                queried = Some((max, seq, generation));
            }
            len
        });
        self.extent = (buffer_generation == crate::shadow::buffer_extents_generation()
            && registry == title_memory::title_memory_generation()
            && (mapped.is_some() || resource.is_some() || queried.is_some()))
            .then_some(RootExtent { address, constant, buffer_generation, registry, len, queried });
        len
    }
}

/// Owned by a single recorded operation. Reset may lend us the allocations
/// from a previous operation, but the GPU can retain each snapshot separately.
#[derive(Default)]
struct StageArgs {
    top: Vec<u8>,
    tables: Vec<(u32, victory_metal::ir::DescriptorEntry)>,
    guest_roots: Vec<crate::backend::metal_guest::GuestRoot>,
    windows: crate::backend::metal_const_window::StageWindows,
}

#[derive(Default)]
struct HeapBindings {
    views: Option<std::sync::Arc<victory_metal::Buffer>>,
    samplers: Option<std::sync::Arc<victory_metal::Buffer>>,
    slots: Vec<u32>,
    /// The slots of `slots` the unsigned twins of the bound descriptors
    /// took (`USER_HALF_TWIN`), for [`State::metal_binding_slots`].
    twins: Vec<u32>,
    deferred: Vec<crate::backend::metal_submit_plan::DeferredSlot>,
    trace_uavs: Vec<crate::backend::metal_render_trace::WriteKey>,
}

#[derive(Clone, Copy)]
struct ComputeWords {
    has_guard: Option<bool>,
    layer: Option<(u8, u32)>,
}

impl ComputeWords {
    fn new(words: &[victory_shader::emit::UserData]) -> Self {
        let layer = words.iter().filter(|u| u.root == RootType::Constants).min_by_key(|u| u.index)
            .map(|u| (u.slot, u.dword));
        Self { has_guard: None, layer }
    }

    fn guard(&mut self, words: &[victory_shader::emit::UserData]) -> bool {
        *self.has_guard.get_or_insert_with(|| words.iter().any(|u| {
            u.root == RootType::Other(victory_shader::emit::USER_DISPATCH_THREADS_X)
        }))
    }
}

/// A recycled command contributes its capacity, never its previous contents.
fn reuse_vec<T>(previous: Option<&mut Vec<T>>) -> Vec<T> {
    let mut storage = previous.map(std::mem::take).unwrap_or_default();
    storage.clear();
    storage
}

fn store_command<T>(owner: Option<std::sync::Arc<T>>, cmd: T) -> std::sync::Arc<T> {
    if let Some(mut owner) = owner {
        *std::sync::Arc::get_mut(&mut owner).expect("unique recycled command") = cmd;
        owner
    } else {
        std::sync::Arc::new(cmd)
    }
}

/// OMSetRenderTargets consumes CPU descriptors immediately. The guest can
/// reuse their storage before its next draw. Texture residency, in contrast,
/// can change while recording and is checked each time the binding is used.
#[derive(Clone, Copy, PartialEq, Eq)]
struct TargetView {
    resource: usize,
    level: u16,
    slice: u16,
    /// The DXGI format a render target view names (0: none, or a depth view).
    named: u32,
    /// A depth view's read-only planes (none for a render target view).
    read_only: crate::backend::metal_submit_plan::DsvReadOnly,
}

impl TargetView {
    fn read(handle: u64, depth: bool) -> Option<Self> {
        use crate::backend::metal_submit_plan::DsvReadOnly;
        let record = if depth { crate::descriptor::dsv_record(handle)? } else { crate::descriptor::rtv_record(handle)? };
        let (level, slice) = if depth {
            crate::backend::metal_render::dsv_subresource(&record)
        } else {
            crate::backend::metal_render::rtv_subresource(&record)
        };
        let named = if depth { 0 } else { record.format() };
        let read_only = if depth { DsvReadOnly::from_flags(record.dsv_flags()) } else { DsvReadOnly::default() };
        Some(Self { resource: record.resource as usize, level, slice, named, read_only })
    }

    fn resolve(self, cache: &MetalBindCache, backend: &crate::backend::metal::MetalBackend) -> Option<crate::backend::metal_render::MetalTargetRef> {
        let texture = cache.texture(backend, self.resource as This, crate::backend::metal_texture_trim::RegrowReason::RtvDsvUav)?;
        let format_view = if self.named == 0 { None } else { backend.rtv_format_view(&texture, self.named) };
        Some(crate::backend::metal_render::MetalTargetRef { resource: self.resource, texture, level: self.level, slice: self.slice, format_view })
    }
}

/// Logs a render target view of `texture` that names DXGI format `named`
/// when that is the sRGB twin of the texture's format (`metal_rtv_format`);
/// `applied`: it is written in that format. `user` is asked only then.
#[cfg(windows)]
fn note_twin_target<'a>(
    texture: &crate::backend::metal_texture::MetalTexture,
    named: u32,
    user: impl FnOnce() -> crate::backend::metal_rtv_format::User<'a>,
    applied: bool,
) {
    use crate::backend::metal_rtv_format as rtv;
    let Some(view) = rtv::twin_format(texture.pixel.0, named) else { return };
    rtv::note(texture.desc.format, texture.pixel.0, named, view, user(), applied, crate::backend::metal_render::three_d_frame_count());
}

/// Recycle uniquely owned command storage on list reset. An in-flight
/// submission owns its snapshot and can outlive both reset and list release.
#[derive(Default)]
struct CommandPool {
    draws: Vec<std::sync::Arc<crate::backend::metal_render::MetalDrawCmd>>,
    computes: Vec<std::sync::Arc<crate::backend::metal::MetalCmd>>,
    indices: Vec<Vec<u32>>,
}

impl CommandPool {
    fn recycle<T>(pool: &mut Vec<std::sync::Arc<T>>, mut owner: std::sync::Arc<T>, clear: impl FnOnce(&mut T)) {
        if let Some(cmd) = std::sync::Arc::get_mut(&mut owner) {
            clear(cmd);
            pool.push(owner);
        }
    }

    fn reset(&mut self, ops: &mut Vec<crate::backend::metal_render::MetalOp>) {
        use crate::backend::metal::ComputeGrid;
        use crate::backend::metal_render::{ExpandedIndirect, MetalDrawCall, MetalOp};
        self.draws.clear();
        self.computes.clear();
        self.indices.clear();
        for op in ops.drain(..).rev() {
            match op {
                MetalOp::Draw(owner) => Self::recycle(&mut self.draws, owner, |cmd| {
                    cmd.heap = None;
                    cmd.sampler_heap = None;
                    cmd.targets.clear();
                    cmd.depth = None;
                    cmd.vertex_buffers.clear();
                    for (_, bytes) in &mut cmd.staged_vbs { bytes.clear(); }
                    cmd.primary_guest_roots.clear();
                    cmd.pixel_guest_roots.clear();
                    cmd.depth_write_scope = None;
                    cmd.cbv_write_queries = None;
                    if let MetalDrawCall::DrawGenerated { indices, .. }
                        | MetalDrawCall::DrawExpandedIndirect { expanded: ExpandedIndirect { indices, .. }, .. } = &mut cmd.call
                    {
                        indices.clear();
                        self.indices.push(std::mem::take(indices));
                    }
                    cmd.call = MetalDrawCall::DrawMesh { grid: [0; 3] };
                }),
                MetalOp::Compute(owner) => Self::recycle(&mut self.computes, owner, |cmd| {
                    cmd.heap = None;
                    cmd.sampler_heap = None;
                    cmd.grid = ComputeGrid::Direct([0; 3]);
                    cmd.ambient = None;
                    cmd.guest_roots.clear();
                    cmd.barrier_access = None;
                }),
                _ => {}
            }
        }
    }
}

#[cfg(windows)]
#[derive(Default)]
struct MetalBindCache {
    stages: [std::cell::RefCell<StageBindings>; 3],
    depth_slots: [std::cell::RefCell<DepthBindings>; 2],
    last_graphics: Option<usize>,
    vertex_windows: [std::cell::Cell<Option<usize>>; 32],
    index_window: std::cell::Cell<Option<usize>>,
    graphics_owner: std::sync::Weak<crate::backend::metal_render::MetalGraphics>,
    compute_owner: std::sync::Weak<crate::backend::metal::MetalCompute>,
    memory_inputs: [std::cell::RefCell<MemoryInputs>; 2],
    windows: std::cell::RefCell<Vec<CachedWindow>>,
    next_window: std::cell::Cell<usize>,
    holes: std::cell::RefCell<crate::backend::metal_submit_plan::GuestHoles>,
    textures: std::cell::RefCell<smallvec::SmallVec<[CachedTexture; 8]>>,
    graphics: smallvec::SmallVec<[(GraphicsKey, u64, std::sync::Arc<crate::backend::metal_render::MetalGraphics>); 4]>,
    compute: smallvec::SmallVec<[(std::sync::Arc<crate::pipeline::Shader>, std::sync::Arc<crate::backend::metal::MetalCompute>, ComputeWords); 4]>,
}

#[derive(Default)]
struct DepthBindings {
    valid: bool,
    roots: RootMask,
    slots: crate::backend::metal_depth_sync::DepthImageSlots,
}

fn bind_pso<T>(
    owner: &mut std::sync::Weak<T>,
    pso: &std::sync::Arc<T>,
    compute: bool,
    stages: &mut [std::cell::RefCell<StageBindings>; 3],
    depth_slots: &mut [std::cell::RefCell<DepthBindings>; 2],
) {
    if owner.as_ptr() != std::sync::Arc::as_ptr(pso) {
        *owner = std::sync::Arc::downgrade(pso);
        for stage in if compute { &mut stages[2..] } else { &mut stages[..2] } {
            stage.get_mut().initialized = false;
        }
        depth_slots[usize::from(compute)].get_mut().valid = false;
    }
}

#[cfg(windows)]
#[derive(Default)]
struct MemoryInputs {
    valid: bool,
    addresses: Vec<u64>,
    constants: Vec<u32>,
}

#[cfg(windows)]
struct CachedWindow {
    lo: u64,
    hi: u64,
    buffer: victory_metal::Buffer,
    offset: u64,
    scope: (u64, u64),
    memory: crate::descriptor::SlotMemory,
    mapping: smallvec::SmallVec<[u64; 8]>,
}

#[cfg(windows)]
struct CachedTexture {
    resource: usize,
    epoch: u64,
    texture: std::sync::Weak<crate::backend::metal_texture::MetalTexture>,
}

#[cfg(windows)]
#[derive(PartialEq, Eq)]
struct GraphicsKey {
    pipeline: usize,
    strides: [u32; 32],
    colors: [u32; 8],
    depth: u32,
    stencil: u32,
    rects: bool,
    /// The pipeline's masked twin (`State::pixel_mask`).
    masked: bool,
}

#[cfg(windows)]
impl MetalBindCache {
    fn clear_recording(&mut self) {
        if record_fast() { self.clear_in_place() } else { self.clear_replacing() }
    }

    /// [`Self::clear_replacing`] without giving up storage: the PSO and
    /// texture lists keep their spilled capacity and the depth slot lists
    /// theirs (refilled on next use, as `valid` is false).
    fn clear_in_place(&mut self) {
        let Self {
            stages, depth_slots, last_graphics, vertex_windows, index_window, graphics_owner, compute_owner,
            memory_inputs, windows, next_window, holes, textures, graphics, compute,
        } = self;
        for stage in stages {
            let stage = stage.get_mut();
            stage.initialized = false;
            stage.views = None;
            stage.dirty = RootMask::ALL;
        }
        for depth in depth_slots {
            let depth = depth.get_mut();
            depth.valid = false;
            depth.roots = RootMask::default();
            for list in [&mut depth.slots.reads, &mut depth.slots.writes].into_iter().flatten() { list.clear(); }
            depth.slots.write_kinds = Default::default();
        }
        *last_graphics = None;
        for window in vertex_windows.iter().chain(std::iter::once(&*index_window)) { window.set(None); }
        *graphics_owner = std::sync::Weak::new();
        *compute_owner = std::sync::Weak::new();
        for inputs in memory_inputs { inputs.get_mut().valid = false; }
        windows.get_mut().clear();
        next_window.set(0);
        *holes.get_mut() = Default::default();
        textures.get_mut().clear();
        graphics.clear();
        compute.clear();
    }

    fn clear_replacing(&mut self) {
        let mut stages = std::mem::take(&mut self.stages);
        for stage in &mut stages {
            let stage = stage.get_mut();
            stage.initialized = false;
            stage.views = None;
            stage.dirty = RootMask::ALL;
        }
        let mut memory_inputs = std::mem::take(&mut self.memory_inputs);
        for inputs in &mut memory_inputs { inputs.get_mut().valid = false; }
        let mut windows = std::mem::take(&mut self.windows);
        windows.get_mut().clear();
        *self = Self { stages, memory_inputs, windows, ..Self::default() };
    }

    fn window(&self, backend: &crate::backend::metal::MetalBackend, address: u64, len: u64) -> Option<(victory_metal::Buffer, u64)> {
        self.window_hint(backend, address, len, None)
    }

    fn window_hint(&self, backend: &crate::backend::metal::MetalBackend, address: u64, len: u64, hint: Option<&std::cell::Cell<Option<usize>>>) -> Option<(victory_metal::Buffer, u64)> {
        if len == 0 { return None; }
        let end = address.checked_add(len)?;
        let mut cache = self.windows.borrow_mut();
        let preferred = hint.and_then(std::cell::Cell::get).filter(|&i| i < cache.len());
        for i in preferred.into_iter().chain((0..cache.len()).filter(|&i| preferred != Some(i))) {
            let entry = &cache[i];
            if address < entry.lo || end > entry.hi { continue; }
            let (at, bytes) = entry.scope;
            let snapshot = || crate::watch::mapping_snapshot(at as usize, bytes as usize);
            let mapping = snapshot();
            let memory = crate::descriptor::SlotMemory::for_range(at, bytes);
            if entry.buffer.span_live() && memory == entry.memory && mapping.as_ref() == Some(&entry.mapping)
                && snapshot() == mapping && crate::descriptor::SlotMemory::for_range(at, bytes) == memory
            {
                if let Some(hint) = hint { hint.set(Some(i)); }
                let offset = entry.offset + address - entry.lo;
                let mut buffer = entry.buffer.clone();
                buffer.guest_window = Some((address, len, offset));
                crate::backend::metal_dual_name::note_resolved(address, len, buffer.gpu_address + offset);
                return Some((buffer, offset));
            }
        }
        let generation = crate::backend::title_memory::title_memory_generation();
        if self.holes.borrow().contains(address, len, generation) { return None; }
        let before = crate::descriptor::SlotMemory::for_range(address, len);
        let provenance = crate::backend::title_memory::title_memory_resolve(address, len);
        let scope = victory_metal::chunks::Chunks::window_lock_range(address, len, provenance).map(|(at, end)| (at, end - at));
        let stamp = scope.and_then(|(at, bytes)| {
            let mapping = crate::watch::mapping_snapshot(at as usize, bytes as usize)?;
            Some(((at, bytes), mapping, crate::descriptor::SlotMemory::for_range(at, bytes)))
        });
        let Some(result) = backend.title_window(address, len) else {
            if provenance == victory_metal::chunks::TitleRange::Remappable {
                self.holes.borrow_mut().record(address, len, generation, crate::backend::title_memory::title_memory_generation());
                crate::backend::metal_picture::count_hole(address, len, false);
            }
            return None;
        };
        if let Some(((at, bytes), mapping, memory)) = stamp
            && crate::watch::mapping_snapshot(at as usize, bytes as usize).as_ref() == Some(&mapping)
            && crate::descriptor::SlotMemory::for_range(at, bytes) == memory
            && crate::descriptor::SlotMemory::for_range(address, len) == before
        {
            use victory_metal::chunks::TitleRange;
            let (lo, hi, offset) = match provenance {
                TitleRange::Direct { .. } | TitleRange::Guest { .. } => result.0.cpu_address
                    .filter(|&start| start >= at && start.saturating_add(result.0.len) <= at + bytes && start.checked_add(result.1) == Some(address))
                    .map_or((address, end, result.1), |start| (start, start + result.0.len, 0)),
                _ => (address, end, result.1),
            };
            let replacement = CachedWindow { lo, hi, buffer: result.0.clone(), offset, scope: (at, bytes), memory, mapping };
            // Keep the other hint indices stable when replacing a stale or old window.
            let index = if let Some(i) = cache.iter().position(|entry| entry.lo == lo && entry.hi == hi) {
                cache[i] = replacement;
                i
            } else if cache.len() < 32 {
                cache.push(replacement);
                cache.len() - 1
            } else {
                let i = self.next_window.get();
                self.next_window.set((i + 1) % cache.len());
                cache[i] = replacement;
                i
            };
            if let Some(hint) = hint { hint.set(Some(index)); }
        }
        Some(result)
    }

    /// Lock-free lookup of a texture's Metal pixel format from this command
    /// list's local texture cache (zero global `textures` lock).
    fn peek_cached_pixel(&self, key: usize) -> Option<victory_metal::sys::WMTPixelFormat> {
        use crate::backend::metal_retire::{texture_bucket, texture_epoch};
        let bucket = texture_bucket(key);
        let epoch = texture_epoch(bucket);
        let cache = self.textures.borrow();
        cache
            .iter()
            .find(|entry| entry.resource == key && entry.epoch == epoch)
            .and_then(|entry| entry.texture.upgrade())
            .filter(|_| texture_epoch(bucket) == epoch)
            .map(|texture| texture.pixel)
    }

    fn texture(
        &self,
        backend: &crate::backend::metal::MetalBackend,
        resource: This,
        reason: crate::backend::metal_texture_trim::RegrowReason,
    ) -> Option<std::sync::Arc<crate::backend::metal_texture::MetalTexture>> {
        use crate::backend::metal_retire::{texture_bucket, texture_epoch};
        let key = resource as usize;
        let bucket = texture_bucket(key);
        let epoch = texture_epoch(bucket);
        let mut cache = self.textures.borrow_mut();
        if let Some(texture) = cache.iter().find(|entry| entry.resource == key && entry.epoch == epoch)
            .and_then(|entry| entry.texture.upgrade())
            && texture.cached_binding() && texture_epoch(bucket) == epoch
        {
            return Some(texture);
        }
        let texture = backend.texture_for_reason(resource, reason)?;
        // A miss can insert the texture and change the bucket. Cache on
        // the next lookup once the identity is stable across the call.
        if texture_epoch(bucket) == epoch {
            cache.retain(|entry| entry.resource != key);
            if cache.len() >= 16 { cache.remove(0); }
            cache.push(CachedTexture { resource: key, epoch, texture: std::sync::Arc::downgrade(&texture) });
        }
        Some(texture)
    }
}

/// A recording owns its Vec until Close (or the first submission). Closed
/// lists and outstanding submissions share the same immutable allocation.
#[cfg(windows)]
pub(crate) enum RecordedCommands {
    Recording(Vec<crate::backend::metal_render::MetalOp>),
    Shared(std::sync::Arc<Vec<crate::backend::metal_render::MetalOp>>),
}

#[cfg(windows)]
impl Default for RecordedCommands {
    fn default() -> Self { Self::Recording(Vec::new()) }
}

#[cfg(windows)]
impl RecordedCommands {
    pub(crate) fn freeze(&mut self) {
        if let Self::Recording(ops) = self {
            *self = Self::Shared(std::sync::Arc::new(std::mem::take(ops)));
        }
    }

    pub(crate) fn snapshot(&mut self) -> std::sync::Arc<Vec<crate::backend::metal_render::MetalOp>> {
        self.freeze();
        let Self::Shared(ops) = self else { unreachable!() };
        std::sync::Arc::clone(ops)
    }

    fn reusable(self) -> Vec<crate::backend::metal_render::MetalOp> {
        match self {
            Self::Recording(ops) => ops,
            // Still shared by a submission: a fresh Vec sized for a similar recording.
            Self::Shared(ops) => std::sync::Arc::try_unwrap(ops).unwrap_or_else(|shared| Vec::with_capacity(shared.len())),
        }
    }
}

#[cfg(windows)]
impl std::ops::Deref for RecordedCommands {
    type Target = Vec<crate::backend::metal_render::MetalOp>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Recording(ops) => ops,
            Self::Shared(ops) => ops,
        }
    }
}

#[cfg(windows)]
impl std::ops::DerefMut for RecordedCommands {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Recording(ops) => ops,
            // Preserve snapshots even if a caller records without Reset.
            Self::Shared(ops) => std::sync::Arc::make_mut(ops),
        }
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    /// Commands recorded for the native Metal backend (`VICTORY_METAL`),
    /// run in order when the list is submitted.
    #[cfg(windows)]
    pub(crate) metal: RecordedCommands,
    /// Whether recording dropped work (`list::recording`); each submission notes it again.
    #[cfg(windows)]
    pub(crate) metal_drops: crate::backend::metal_direct_indirect::ListDrops,
    #[cfg(windows)]
    pub(crate) depth_write_scope: crate::backend::metal_depth_access::DepthWriteScope<crate::backend::metal_texture::MetalTexture>,
    /// `VICTORY_METAL_STATE_CONTRACT`: this recording's transitions and exact texture accesses.
    #[cfg(windows)]
    pub(crate) state_contract: crate::backend::metal_state_contract::ListEvents,
    /// `VICTORY_METAL_STATE_CONTRACT`: frozen snapshot and bound view heap from `Close()`,
    /// replayed in execution order at `ExecuteCommandLists`.
    #[cfg(windows)]
    pub(crate) state_contract_frozen: Option<(std::sync::Arc<crate::backend::metal_state_contract::ListEvents>, usize)>,
    /// `VICTORY_METAL_DEPS_CENSUS`: this recording's barrier events and unexact-compute reasons.
    #[cfg(windows)]
    pub(crate) deps_census: crate::backend::metal_deps_census::ListBarriers,
    /// `VICTORY_METAL_DEPS_CENSUS`: frozen snapshot from `Close()`, replayed at `ExecuteCommandLists`.
    #[cfg(windows)]
    pub(crate) deps_census_frozen: Option<std::sync::Arc<crate::backend::metal_deps_census::ListBarriers>>,
    /// `VICTORY_METAL_BARRIER_ACCESS_CENSUS`: this recording's enhanced barrier log.
    #[cfg(windows)]
    pub(crate) barrier_access: crate::backend::metal_barrier_access::ListRecorder,
    #[cfg(windows)]
    metal_bind: MetalBindCache,
    command_pool: CommandPool,
    bound_colors: smallvec::SmallVec<[Option<TargetView>; 8]>,
    bound_depth: Option<TargetView>,
    /// Cached Metal attachment pixel formats for `bound_colors`/`bound_depth`,
    /// populated lock-free in `metal_set_targets` and refreshed in `metal_draw`
    /// so bind-time lookahead never locks the global texture map.
    #[cfg(windows)]
    bound_target_formats: Option<crate::backend::metal_graphics_variant::BoundTargetFormats>,
    strides: [u32; 32],
    pipeline: usize,
    /// The pixels of each 2x2 quad the title's sample mask keeps (`OMSetSampleMaskX`,
    /// [`State::metal_set_sample_mask`]), when it leaves some out: draws then take their
    /// pipeline's masked twin. `None`: every pixel (also after a list's reset).
    #[cfg(windows)]
    pixel_mask: Option<u32>,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), u32>,
    /// The dynamic slots the list holds: title heap, host heap id, first,
    /// count; given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, id, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, id, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
        self.fresh_tables.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// Calls whose state draws take only in part: OMSetBlendFactor(NULL),
/// and RSSetViewports / RSSetScissorRects with more than one (draws use the
/// first).
#[cfg(windows)]
static STATE_DEFAULTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Every 100 frames on the Metal path, totals of recorded work that ran as
/// nothing or as something else: draws and dispatches dropped at record
/// (`DROPPED`, which only the host presenter logged), indirect executions
/// dropped (`list::take_indirect`), [`STATE_DEFAULTS`], and indirect draws
/// by topology with the quad draws expanded or left as triangles
/// (`primitive::indirect_topologies`).
#[cfg(windows)]
pub(crate) fn metal_zero_line(frame: u64) {
    static TOTALS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    TOTALS[0].fetch_add(take_dropped(), Ordering::Relaxed);
    TOTALS[1].fetch_add(crate::list::take_indirect(), Ordering::Relaxed);
    if !frame.is_multiple_of(100) {
        return;
    }
    let [dropped, indirect] = [0, 1].map(|i| TOTALS[i].load(Ordering::Relaxed));
    let [list, strip, rects, quads, quad_strip, fan, line_loop, other, expanded, left] = crate::primitive::indirect_topologies();
    let [blend_null, viewports, scissors] = [0, 1, 2].map(|i| STATE_DEFAULTS[i].load(Ordering::Relaxed));
    tracing::info!(
        frame, draws_dropped = dropped, indirect_dropped = indirect,
        blend_factor_null = blend_null, multi_viewport_sets = viewports, multi_scissor_sets = scissors,
        indirect_triangle_list = list, indirect_triangle_strip = strip, indirect_rects = rects,
        indirect_quads = quads, indirect_quad_strip = quad_strip, indirect_fan = fan, indirect_line_loop = line_loop,
        indirect_other = other, quads_expanded = expanded, quads_left_triangles = left,
        "Metal command zeros (totals)"
    );
}

/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

type HeapBufferRange = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);
type HeapBufferSpans = crate::fx::Map<usize, HeapBufferRange>;

#[derive(Default)]
struct HeapBufferBucket {
    slots: crate::fx::Map<u32, HeapBufferRange>,
    spans: HeapBufferSpans,
}

#[derive(Default)]
pub(crate) struct HeapBufferCache {
    passes: usize,
    buckets: [HeapBufferBucket; crate::descriptor::host::BUFFER_BUCKETS],
}

fn cover_buffer_span(spans: &mut HeapBufferSpans, range: &HeapBufferRange) {
    let key = std::sync::Arc::as_ptr(&range.0) as usize;
    spans.entry(key).and_modify(|old| {
        old.1 = old.1.min(range.1);
        old.2 = old.2.max(range.2);
    }).or_insert_with(|| range.clone());
}

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Looks at uploaded textures picked by index that found the memory as it
/// was, that found it changed (uploaded again), since the start; and the
/// slots that wait for such a look now.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}

/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

#[cfg(windows)]
fn metal_root_extent(address: u64, constant_buffer: bool) -> u64 {
    // A D3D12 constant buffer can contain at most 4096 16-byte constants.
    // Wrapping the rest of the allocation for every moving CBV pins the
    // same upload memory in many overlapping Metal buffers.
    let resource = crate::shadow::buffer_extent(address).map(|(_, end)| end - address);
    let mapped = crate::backend::title_memory::mapped_view_extent(address);
    crate::backend::metal_memory::root_extent(resource, mapped, constant_buffer,
        |max| victory_metal::chunks::committed_extent(address, max))

}

/// Counts a root view the title set (`va`) that was bound as a null
/// address (`gpu`): no extent was found for it, or no window covers it.
#[cfg(windows)]
fn count_root_null(va: u64, extent: u64, gpu: u64) {
    use crate::backend::metal_picture::{Count, count};
    if va != 0 && gpu == 0 {
        count(if extent == 0 { Count::RootNullExtent } else { Count::RootNullWindow }, 1);
    }
}

/// Dword `index` of the user data packed from byte `at` of a top-level
/// buffer (0 past its end): what the stage's `b0` holds there.
#[cfg(windows)]
fn top_word(top: &[u8], at: usize, index: u32) -> u32 {
    let at = at + index as usize * 4;
    top.get(at..at + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or_default()))
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        return Some(gpu);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize);
    Some(gpu)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// What a Metal stage binds of its view heap ([`State::metal_views`]).
#[cfg(windows)]
#[derive(Clone, Copy, Default)]
struct MetalViews {
    /// The title's view count (user-data `USER_VIEW_COUNT`).
    count: Option<u32>,
    tables: Option<crate::backend::metal_memory::TableRoots>,
    /// GPU address of the bound sampler heap, for a shader that reads its
    /// samplers' biases there (root SRV `SLOT_SAMPLER_HEAP`).
    samplers: Option<u64>,
}

#[cfg(windows)]
impl MetalViews {
    /// The table bound at root slot `r`, when it is one of them.
    fn root(&self, r: crate::backend::metal::RootSlot) -> Option<u64> {
        match r {
            crate::backend::metal::RootSlot::Srv(victory_shader::emit::SLOT_SAMPLER_HEAP) => self.samplers,
            crate::backend::metal::RootSlot::Srv(s) => self.tables?.root(s),
            _ => None,
        }
    }
}

/// Why a stage's root arguments could not be packed for Metal.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalPackDrop {
    /// Title memory by address (`backend::metal_memory`).
    Memory(crate::backend::metal_memory::MemoryDrop),
    /// A host-computed user-data word this backend does not build.
    HostWord,
    /// The user data does not fit the top-level layout.
    UserDataLayout,
}

#[cfg(windows)]
impl MetalPackDrop {
    fn reason(self) -> &'static str {
        match self {
            Self::Memory(why) => why.reason(),
            Self::HostWord => "unsupported host word",
            Self::UserDataLayout => "unsupported user-data layout",
        }
    }

    /// Counted as a compute outcome (`backend::metal::count`).
    fn count(self) {
        use crate::backend::metal::{Drop, count, count_memory};
        match self {
            Self::Memory(why) => count_memory(why),
            Self::HostWord => count(Drop::HostWord),
            Self::UserDataLayout => count(Drop::UserDataLayout),
        }
    }
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    /// `VICTORY_METAL_STATE_CONTRACT`: the exact texture accesses of one
    /// recorded op (module docs of [`crate::backend::metal_state_contract`]):
    /// color and depth attachments (`depth`: with its depth plane read-only),
    /// and the texture views of exact view-heap slots and explicit image slots.
    #[cfg(windows)]
    fn note_state_contract(
        &mut self,
        shader: &str,
        targets: &[Option<crate::backend::metal_render::MetalTargetRef>],
        depth: Option<(&crate::backend::metal_render::MetalTargetRef, bool)>,
        heap_slots: Option<&[u32]>,
        images: &crate::backend::metal_depth_sync::DepthImageSlots,
    ) {
        use crate::backend::metal_state_contract::{
            Access, Event, SubresourceRange, slot_texture, target_subresource_range, texture_identity,
        };
        let shader = shader.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        let events = &mut self.state_contract;
        let mut push = |resource: usize, texture: u64, access: Access, range: SubresourceRange| {
            if texture != 0 {
                events.push(Event::Access { texture, resource, access, shader, range });
            }
        };
        for target in targets.iter().flatten() {
            push(
                target.resource,
                texture_identity(target.resource),
                Access::Color,
                target_subresource_range(target.level, target.slice),
            );
        }
        if let Some((target, read_only)) = depth {
            push(
                target.resource,
                texture_identity(target.resource),
                if read_only { Access::DepthReadOnly } else { Access::Depth },
                target_subresource_range(target.level, target.slice),
            );
        }
        let mut slots: Vec<u32> = heap_slots.into_iter().flatten()
            .chain(images.reads.iter().flatten())
            .chain(images.writes.iter().flatten())
            .copied()
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut misses = 0;
        for slot in slots {
            match slot_texture(self.heaps[0], slot) {
                Ok(Some((resource, texture, uav, range))) => {
                    push(resource, texture, if uav { Access::Uav } else { Access::Srv }, range);
                }
                Ok(None) => {}
                Err(()) => misses += 1,
            }
        }
        for _ in 0..misses {
            self.state_contract.slot_miss();
        }
    }

    /// `VICTORY_METAL_DEPS_CENSUS=1`: resolves the draw's view-heap and explicit image slots
    /// into `(texture_identity, is_uav)` pairs plus an [`UnexactClass`] (`Exact`/`T`/`B`/`W`,
    /// never called when off).
    #[cfg(windows)]
    #[allow(clippy::too_many_arguments)]
    fn collect_census_draw_textures(
        &self,
        heap_slots: Option<&[u32]>,
        primary_exact: bool,
        pixel_exact: bool,
        primary_shader: &std::sync::Arc<crate::pipeline::Shader>,
        primary_tr: &crate::pipeline::Translated,
        pixel_shader: Option<&std::sync::Arc<crate::pipeline::Shader>>,
        pixel_tr: Option<&crate::pipeline::Translated>,
        images: &crate::backend::metal_depth_sync::DepthImageSlots,
    ) -> crate::backend::metal_deps_census::DrawCensusTextures {
        use crate::backend::metal_deps_census::{DrawCensusTextures, UnexactClass};
        use crate::backend::metal_state_contract::slot_texture;
        let mut class = UnexactClass::Exact;
        let mut slots: Vec<u32> = Vec::new();
        if let Some(hs) = heap_slots {
            slots.extend_from_slice(hs);
        } else {
            if primary_exact {
                slots.extend_from_slice(&self.metal_bind.stages[0].borrow().exact_slots);
            } else {
                let (_, c, bindings) = self.metal_stage_unexact_info(false, primary_shader, primary_tr);
                class = class.max(c);
                if c == UnexactClass::T {
                    for (binding, _) in bindings {
                        if let Some(slot) = self.metal_binding_slot_for(false, self.heaps[0], binding) {
                            slots.push(slot);
                        } else {
                            class = class.max(UnexactClass::W);
                            break;
                        }
                    }
                }
            }
            if let (Some(ps), Some(tr)) = (pixel_shader, pixel_tr) {
                if pixel_exact {
                    slots.extend_from_slice(&self.metal_bind.stages[1].borrow().exact_slots);
                } else {
                    let (_, c, bindings) = self.metal_stage_unexact_info(false, ps, tr);
                    class = class.max(c);
                    if c == UnexactClass::T {
                        for (binding, _) in bindings {
                            if let Some(slot) = self.metal_binding_slot_for(false, self.heaps[0], binding) {
                                slots.push(slot);
                            } else {
                                class = class.max(UnexactClass::W);
                                break;
                            }
                        }
                    }
                }
            }
        }
        if images.reads.is_none() || images.writes.is_none() {
            class = class.max(UnexactClass::W);
        }
        slots.extend(images.reads.iter().flatten().copied());
        slots.extend(images.writes.iter().flatten().copied());
        slots.sort_unstable();
        slots.dedup();
        let mut textures = Vec::new();
        for slot in slots {
            match slot_texture(self.heaps[0], slot) {
                Ok(Some((_resource, texture, uav, _range))) if texture != 0 => {
                    textures.push((texture, uav));
                }
                Ok(_) => {}
                Err(()) => class = class.max(UnexactClass::W),
            }
        }
        textures.sort_unstable();
        textures.dedup();
        DrawCensusTextures { textures, class }
    }

    /// `VICTORY_METAL_STATE_CONTRACT`: freezes this recording's events at the list's
    /// close so they can be applied in execution order at `ExecuteCommandLists`
    /// (including repeated executions before `Reset`).
    #[cfg(windows)]
    pub(crate) fn freeze_state_contract(&mut self) {
        let events = std::mem::take(&mut self.state_contract);
        self.state_contract_frozen = (!events.is_empty()).then(|| (std::sync::Arc::new(events), self.heaps[0]));
    }

    /// `VICTORY_METAL_DEPS_CENSUS`: freezes this recording's barrier & unexact-compute log at `Close()`.
    #[cfg(windows)]
    pub(crate) fn freeze_deps_census(&mut self) {
        let events = std::mem::take(&mut self.deps_census);
        self.deps_census_frozen = (!events.is_empty()).then(|| std::sync::Arc::new(events));
    }

    #[cfg(windows)]
    pub(crate) fn finish_metal_recording(&mut self) {
        self.metal_bind.clear_recording();
        self.command_pool.draws.clear();
        self.command_pool.computes.clear();
        self.command_pool.indices.clear();
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        let mut metal = std::mem::take(&mut self.metal).reusable();
        let mut pool = std::mem::take(&mut self.command_pool);
        pool.reset(&mut metal);
        let mut bind = std::mem::take(&mut self.metal_bind);
        bind.clear_recording();
        let mut fresh = State::default();
        fresh.metal_bind = bind;
        fresh.metal = RecordedCommands::Recording(metal);
        fresh.command_pool = pool;
        fresh.pipeline = pipeline as usize;
        fresh.graphics = reuse_vec(Some(&mut self.graphics));
        fresh.compute = reuse_vec(Some(&mut self.compute));
        fresh.targets = reuse_vec(Some(&mut self.targets));
        fresh.target_handles = reuse_vec(Some(&mut self.target_handles));
        fresh.viewports = reuse_vec(Some(&mut self.viewports));
        fresh.scissors = reuse_vec(Some(&mut self.scissors));
        *self = fresh;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            t => crate::primitive::ListExpansion::from_topology(t).map_or(t, crate::primitive::ListExpansion::host_topology),
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        if self.pipeline != pipeline as usize {
            self.pipeline = pipeline as usize;
            self.metal_bind.last_graphics = None;
            #[cfg(windows)]
            if self.pipeline != 0 && self.targets_set {
                self.maybe_prefetch_graphics_pso();
            }
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut bound = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                bound[usize::from(samplers)] = h as usize;
            }
        }
        if self.heaps != bound {
            self.heaps = bound;
            for depth in &mut self.metal_bind.depth_slots { depth.get_mut().valid = false; }
            for stage in &mut self.metal_bind.stages {
                let stage = stage.get_mut();
                stage.dirty = RootMask::ALL;
                stage.views = None;
            }
        }
    }

    fn root_changed(&mut self, compute: bool, slot: u32, memory_changed: bool) {
        if memory_changed {
            self.metal_bind.memory_inputs[usize::from(compute)].get_mut().valid = false;
        }
        if let Ok(slot) = u8::try_from(slot) {
            let depth = self.metal_bind.depth_slots[usize::from(compute)].get_mut();
            if depth.roots.contains(slot) { depth.valid = false; }
            let stages = &mut self.metal_bind.stages;
            for stage in if compute { &mut stages[2..] } else { &mut stages[..2] } {
                stage.get_mut().dirty.mark(slot);
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let root = Root::Table(handle);
        let old = self.roots_ref(compute).get(slot as usize);
        if old != Some(&root) {
            let memory_changed = matches!(old, Some(Root::View(_) | Root::Constants(_)));
            set(self.roots(compute), slot, root);
            self.root_changed(compute, slot, memory_changed);
        }
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let root = Root::View(address);
        if self.roots_ref(compute).get(slot as usize) != Some(&root) {
            set(self.roots(compute), slot, root);
            self.root_changed(compute, slot, true);
        }
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        let end = offset as usize + values.len();
        if let Some(Root::Constants(c)) = roots.get(s)
            && c.get(offset as usize..end) == Some(values) { return; }
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
        self.root_changed(compute, slot, true);
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) && *slot != *v {
                let index = start as usize + i;
                self.metal_bind.vertex_windows[index].set(None);
                if slot.stride != v.stride {
                    self.metal_bind.last_graphics = None;
                    self.strides[index] = v.stride;
                }
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for (i, slot) in self.vertex.iter_mut().enumerate().skip(start as usize).take(count as usize) {
            self.metal_bind.vertex_windows[i].set(None);
            if slot.stride != 0 { self.metal_bind.last_graphics = None; }
            *slot = VertexView::default();
            self.strides[i] = 0;
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let view = view.copied().unwrap_or_default();
        if self.index != view {
            self.index = view;
            self.metal_bind.index_window.set(None);
        }
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut rtvs = Vec::new();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    rtvs.push(host.rtv(None, Some(&desc)));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            rtvs.push(host.rtv(Some(texture), record.desc().as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, record.depth_desc().as_ref()))
        });
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    #[cfg(any(windows, test))]
                    crate::backend::metal_picture::count(crate::backend::metal_picture::Count::RootUserDataZero, 1);
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => match c.get(dword as usize) {
                Some(&value) => value,
                None => {
                    #[cfg(any(windows, test))]
                    crate::backend::metal_picture::count(crate::backend::metal_picture::Count::RootConstantPastSet, 1);
                    0
                }
            },
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                #[cfg(any(windows, test))]
                crate::backend::metal_picture::count(crate::backend::metal_picture::Count::RootUserDataZero, 1);
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_GROUP_BASE, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE || kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == victory_shader::emit::USER_VIEW_COUNT {
            // The host heap's null slot, which view indices are clamped
            // to already (`set_view_heap_limit`; none: no clamp).
            return match victory_shader::emit::view_heap_limit() {
                0 => u32::MAX,
                null => null,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind == victory_shader::emit::USER_HALF_TWIN {
            // The twin is in the table's own place: `tables` makes a table
            // holding one afresh.
            return 0;
        }
        if kind == victory_shader::emit::USER_CONST_WINDOW_HEAP {
            // No windows bound here: every one reads through the heap.
            return u32::MAX;
        }
        if kind == victory_shader::emit::USER_CONST_WINDOW_ROWS {
            // No windows bound here: a bounded window holds no rows.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        // The title address of the buffer view at that dword of the table
        // (`VICTORY_RT_AS_VIEW_ADDR`: also of a ray-tracing structure view).
        let as_view = crate::rt_as_view_addr::mode();
        let address = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) if as_view != crate::rt_as_view_addr::Mode::Off => {
                let view = crate::descriptor::view(table + u64::from(dword) * 4);
                let buffer = |view: &crate::descriptor::View| crate::descriptor::host::buffer_range(view).map(|r| r.0);
                let address = crate::rt_as_view_addr::view_address(view.as_ref(), as_view, buffer);
                if view.as_ref().and_then(buffer).unwrap_or(0) == 0 {
                    let shader = if compute {
                        crate::pipeline::metal_shader_hash(self.pipeline as This, "compute").unwrap_or("?").to_owned()
                    } else {
                        let hash = |stage| crate::pipeline::metal_shader_hash(self.pipeline as This, stage).unwrap_or("?");
                        format!("{}/{}", hash("vertex"), hash("pixel"))
                    };
                    crate::rt_as_view_addr::note_zero(&shader, slot, dword, view.as_ref(), address);
                }
                address
            }
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::buffer_range(&view))
                .map_or(0, |range| range.0),
            _ => 0,
        };
        if address == 0 {
            once!(slot, dword, "a shader takes the address of a buffer view that is not there: it reads 0");
            #[cfg(any(windows, test))]
            crate::backend::metal_picture::count(crate::backend::metal_picture::Count::ViewAddressZero, 1);
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(&self, list: &HostList, compute: bool, writes: bool) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        crate::memory::ready(list, heap, &addresses, &constants, writes)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            crate::list::ensure_state(list, self.depth as This, state);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let heaps: Vec<Option<ID3D12DescriptorHeap>> = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
                .map(|h| Some(h.heap.clone()))
                .collect();
            heaps.iter().flatten().for_each(|h| list.keep(h));
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            list.used_pipeline(&p.name);
            // The title may release the pipeline before it submits the list.
            list.keep(&p.pso);
            list.keep(&p.root);
        }
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            let made = self.tables(list, &t.used, &t.host.root_indexed_views, &t.host.half_views, compute);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            if t.host.root_srvs.contains(&victory_shader::emit::SLOT_VIEW_ADDRESSES) {
                once!("a shader that takes addresses of views it picks by number (Metal only): the draw is dropped");
                return false;
            }
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let word_count = dwords as usize;
                let mut stack = [0u32; 64];
                let mut overflow = Vec::new();
                let values = if word_count <= stack.len() {
                    &mut stack[..word_count]
                } else {
                    overflow.resize(word_count, 0);
                    &mut overflow[..]
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, host.id(), index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, host.id(), index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        // Check changed slots immediately and revalidate one bucket each
        // pass so stale views go away within 16 passes without a full scan.
        use crate::descriptor::host::{BUFFER_BUCKETS, buffer_bucket};
        let mut kept = host.buffer_cache.lock().unwrap_or_else(|e| e.into_inner());
        let cache = kept.get_or_insert_with(Default::default);
        let rolling = cache.passes.checked_sub(1).map(|pass| pass % BUFFER_BUCKETS);
        let mut slots = host.buffer_changes();
        slots.extend(host.buffer_slots(rolling));
        slots.sort_unstable();
        slots.dedup();
        cache.passes += 1;
        let mut dirty = [false; BUFFER_BUCKETS];
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        for (n, &index) in slots.iter().enumerate() {
            let bucket = buffer_bucket(index);
            let ranges = &mut cache.buckets[bucket].slots;
            let view = heap.handle(index).and_then(|handle| host.mirror(index, handle, true));
            // Every 64 views while the device lives (a cheap query).
            if alive
                && n % 64 == 63
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                alive = false;
                GONE.store(true, Ordering::Relaxed);
                let last: Vec<String> = slots[n - 63..=n]
                    .iter()
                    .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                    .map(|s| s.chars().take(200).collect())
                    .collect();
                tracing::error!(why, slot = index, "the host device went while buffer views of the heap were made; one of: {last:#?}");
                crate::host::log_removal_context();
            }
            // The copy the slot shows (`buffer_copy`), not the one the
            // view's range alone would find.
            let Some((shadow, address, len)) = view.as_ref().and_then(crate::descriptor::host::buffer_copy) else {
                dirty[bucket] |= ranges.remove(&index).is_some();
                continue;
            };
            #[cfg(feature = "diagnostics")]
            if host.shows(index, &shadow.buffer) == Some(false) {
                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            }
            let end = address + len;
            if ranges.get(&index).is_none_or(|old| {
                !std::sync::Arc::ptr_eq(&old.0, &shadow) || old.1 != address || old.2 != end
            }) {
                ranges.insert(index, (shadow, address, end));
                dirty[bucket] = true;
            }
        }
        let mut views = 0;
        let mut spans = HeapBufferSpans::default();
        for (bucket, dirty) in cache.buckets.iter_mut().zip(dirty) {
            views += bucket.slots.len() as u32;
            if dirty {
                bucket.spans.clear();
                for range in bucket.slots.values() {
                    cover_buffer_span(&mut bucket.spans, range);
                }
            }
            for range in bucket.spans.values() {
                cover_buffer_span(&mut spans, range);
            }
        }
        drop(kept);
        let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
        // Memory that is not write-watched is copied whole by every refresh.
        // It was once refreshed only every 120 frames (unmapped pages read
        // one by one cost 14 GB a frame in run 11, before they were
        // remembered): streamed geometry then drew from stale buffers, and
        // the garbage ended runs (the card stopped answering 14-90 frames
        // into the opening cutscene; with every frame it ran on). The pass
        // costs some 30 ms a frame this way.
        static WHOLE: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> = std::sync::Mutex::new(None);
        let mut whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
        let whole = whole.get_or_insert_with(Default::default);
        for (shadow, from, to) in spans.values() {
            if shadow.unwatched() {
                // By the copy's number: a copy made where one let go was
                // (`shadow::let_go_idle`) has never been refreshed.
                let key = shadow.id() as usize;
                // `VICTORY_UNWATCHED_FRAMES` sets the interval (1: every frame).
                static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let every = *EVERY.get_or_init(|| {
                    std::env::var("VICTORY_UNWATCHED_FRAMES")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(1)
                });
                match whole.get(&key) {
                    Some(&last) if frame < last + every => continue,
                    _ => {
                        whole.insert(key, frame);
                    }
                }
            }
            shadow.refresh(list, *from, to - from);
        }
        self.heap_textures(list, heap, host);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::info!(
                slots = slots.len(),
                views,
                copies = spans.len(),
                mb = bytes >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views of the heap made ready for shaders that pick them by index"
            );
        }
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0
            && p.stages.iter().any(|s| s.shader.is_bake_pixel() || BAKE_PIXEL_SHADERS.iter().any(|h| s.shader.is(h)));
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some(budget));
        self.heap_textures(list, heap, host);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        /// Bytes of texture memory staged per frame.
        // `VICTORY_TEXTURE_STAGE_MB` raises it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let per_frame: u64 = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(192)
        }) << 20;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room();
        let mut since_room_check = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        static REUPLOAD_FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let reupload_full =
            *REUPLOAD_FULL.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"));
        let mut refused = 0;
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        host.texture_sweep(heap, frame);
        if heap_recheck() {
            let [same, changed, waiting] = host.texture_slots_rechecked(frame);
            HEAP_TEXTURES_RECHECKED[0].fetch_add(same, Ordering::Relaxed);
            HEAP_TEXTURES_RECHECKED[1].fetch_add(changed, Ordering::Relaxed);
            HEAP_TEXTURES_RECHECKED[2].store(waiting, Ordering::Relaxed);
        }
        let (due, census) = host.texture_slots_due(frame, 4096);
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && due.len() >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        let began = std::time::Instant::now();
        for (index, write) in due {
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                break;
            }
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            let mut partly = None;
            if let Some(View::Placed(false, resource, desc)) = heap.handle(index).and_then(crate::descriptor::view) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                // Of the mips the view shows: what lies behind them is
                // another texture's.
                let len = crate::resource::placed_bytes_from(&resource, crate::resource::first_mip(&desc)).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                if mapped < len {
                    if mapped <= host.texture_slot_mapped(index) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            let handle = heap.handle(index);
            let view = if room {
                handle.and_then(|h| host.mirror(index, h, true))
            } else {
                // Leave new textures due, but allow a refresh of an
                // already mirrored view without mirroring a second time.
                if let Some(view) = handle.filter(|_| reupload_full).and_then(|h| host.existing_texture_view(index, h)) {
                    Some(view)
                } else {
                    refused += 1;
                    if refused > 256 {
                        break;
                    }
                    continue;
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let title_fills = crate::resource::host_resource(resource).is_some_and(crate::texture::title_written);
            if !title_fills {
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            if tabled {
                crate::texture::upload_again(resource);
            }
            if let Some(view) = &view {
                readable(list, sampled.kind, view);
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = crate::texture::staged(resource).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_room_check += bytes;
            if room && since_room_check >= 32 << 20 {
                since_room_check = 0;
                room = crate::resource::room();
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            host.texture_slot_done(index, write, again);
            // Whole and uploaded: looked at again (`texture_slots_rechecked`).
            if let Some((at, len)) = memory {
                host.texture_slot_recheck(index, frame, (at, len), crate::texture::fingerprint(at, len));
            }
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        let stage = p.stages[0].translated();
        let kind = victory_shader::emit::USER_DISPATCH_THREADS_X;
        let tail_word = compute_word(p, kind);
        let has_guard = stage.host.user_data.iter().any(|u| u.root == RootType::Other(kind));
        let metal = crate::backend::metal::mode() == crate::backend::metal::Mode::Compute;
        let Some(([x, y, z], limit)) = crate::dispatch_dims::plan(
            [x, y, z], stage.threads, flags, if metal { has_guard } else { tail_word.is_some() },
        ) else {
            once!(pipeline = %p.name, "unsupported DispatchX thread dimensions");
            DROPPED.fetch_add(1, Ordering::Relaxed);
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("a DispatchX thread tail could not be represented");
            }
            return;
        };
        if [x, y, z].contains(&0) {
            return;
        }
        if metal {
            match self.metal_dispatch(p, [x, y, z], limit) {
                Ok(()) => { DISPATCHED.fetch_add(1, Ordering::Relaxed); }
                Err(reason) => {
                    DROPPED.fetch_add(1, Ordering::Relaxed);
                    crate::backend::metal_telemetry::record(
                        crate::backend::metal_telemetry::DropKind::Compute,
                        crate::pipeline::metal_shader_hash(self.pipeline as This, "compute"),
                        reason,
                        1,
                    );
                }
            }
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        if limit != 0 {
            let (param, word) = tail_word.expect("supported guarded dispatch");
            // SAFETY: bind set this pipeline's root signature on the open list.
            unsafe { list.list.SetComputeRoot32BitConstant(param, limit, word) };
        }
        match group_base(p) {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More than the host runs in one dimension: in parts.
                // SAFETY: an open list with everything set; the parameter
                // and dword are the pipeline's.
                unsafe {
                    let mut base = 0;
                    while base < x {
                        list.list.SetComputeRoot32BitConstant(param, base, dword);
                        list.list.Dispatch((x - base).min(crate::indirect::PART), y, z);
                        base += crate::indirect::PART;
                    }
                    list.list.SetComputeRoot32BitConstant(param, 0, dword);
                }
            }
            // SAFETY: an open list with everything set.
            _ => unsafe { list.list.Dispatch(x, y, z) },
        }
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    /// A compute dispatch on Metal (`VICTORY_METAL=compute`): the title's
    /// pipeline as a Metal pipeline, its user data and root views in the
    /// top-level argument buffer, the slots its shader reads refreshed in
    /// the Metal view heap, title memory reached in place. Recorded into
    /// the list ([`State::metal`]) and run at its submission.
    #[cfg(windows)]
    fn metal_dispatch(&mut self, p: &crate::pipeline::host::HostPipeline, groups: [u32; 3], limit: u32) -> Result<(), &'static str> {
        let _recording = crate::backend::metal::recording_scope();
        use crate::backend::metal::backend;
        use victory_shader::emit::{USER_DATA_SPACE, USER_GROUP_BASE};
        use crate::backend::metal::{Drop, count};
        use crate::backend::metal_heap::Missing;
        static SKIPPED_HOST_WORDS: AtomicU64 = AtomicU64::new(0);
        let Some(m) = backend() else {
            count(Drop::NoBackend);
            return Err("Metal backend unavailable");
        };
        let mp = m.compute_pipeline(p).map_err(|error| {
            count(Drop::NoPipeline);
            error.drop_reason()
        })?;
        let _pool = victory_metal::Pool::new();
        let stage = &p.stages[0];
        let t = stage.translated();
        let host = &t.host;
        let mut heap_slots = Vec::new();
        let mut deferred_slots = Vec::new();

        // Title memory by address: views of what the root arguments name;
        // the view heap's tables and count.
        let memory = self.metal_memory(m, true, host).map_err(|why| {
            crate::backend::metal::count_memory(why);
            why.reason()
        })?;
        let views = self.metal_views(m, host).map_err(|why| {
            crate::backend::metal::count_memory(why);
            why.reason()
        })?;

        // User data.
        let word_count = host.user_data_dwords() as usize;
        let mut window_word = None;
        let mut window_rows = Vec::new();
        let mut stack = [0u32; 64];
        let mut overflow = Vec::new();
        let words = if word_count <= stack.len() {
            &mut stack[..word_count]
        } else {
            overflow.resize(word_count, 0);
            &mut overflow[..]
        };
        for u in &host.user_data {
            let v = match u.root {
                RootType::Other(kind) if kind == victory_shader::emit::USER_MEMORY_BASE && memory.is_some() => {
                    memory.as_ref().map_or(0, |(_, r)| r.base)
                }
                RootType::Other(kind) if kind == victory_shader::emit::USER_VIEW_COUNT && views.count.is_some() => {
                    views.count.unwrap_or(0)
                }
                RootType::Other(kind) if kind == USER_GROUP_BASE => 0, // Metal needs no split dispatches
                RootType::Other(kind) if kind == victory_shader::emit::USER_DISPATCH_THREADS_X => limit,
                // Each submission binds the windows (`metal_const_window::patch`).
                RootType::Other(kind) if kind == victory_shader::emit::USER_CONST_WINDOW_HEAP => {
                    window_word = Some(u.index);
                    crate::backend::metal_const_window::HEAP_WORD_RECORDED
                }
                // A bounded window's rows: none (its zero buffer) until a submission binds it.
                RootType::Other(kind) if kind == victory_shader::emit::USER_CONST_WINDOW_ROWS => {
                    window_rows.push((u.slot, u.index));
                    0
                }
                // Metal's one-view tables begin at the title's address itself.
                RootType::Other(kind) if kind == victory_shader::emit::USER_VIEW_BIAS => 0,
                RootType::Other(kind) if kind == victory_shader::emit::USER_HALF_TWIN => {
                    self.metal_half_twin(m, true, u.slot, u.dword, &mut heap_slots, Some(&mut deferred_slots))
                }
                RootType::Other(kind)
                    if kind == victory_shader::emit::USER_VIEW_ADDRESS || kind == victory_shader::emit::USER_VIEW_ADDRESS + 1 =>
                {
                    self.host_word(true, kind, u.slot, u.dword, None)
                }
                RootType::Other(crate::rt::USER_RT_BASE) => match self.metal_rt_base() {
                    Some(base) => base,
                    None => {
                        count(Drop::HostWord);
                        return Err("ray-tracing slots without a view heap");
                    }
                },
                RootType::Other(kind) => {
                    // A host word this backend does not build.
                    if SKIPPED_HOST_WORDS.fetch_add(1, Ordering::Relaxed).is_power_of_two() {
                        tracing::info!(pipeline = %p.name, kind, "Metal: a dispatch needs a host word this backend does not build: skipped");
                    }
                    count(Drop::HostWord);
                    return Err("unsupported host word");
                }
                _ => self.user_value(true, u.slot, u.root, u.dword),
            };
            if let Some(w) = words.get_mut(u.index as usize) {
                *w = v;
            }
        }
        // The user data above pushed only the unsigned twins' slots.
        let twins = heap_slots.clone();
        let mut top = mp.top_level.clone();
        if !words.is_empty() && !top.set_constants(USER_DATA_SPACE, 0, words) {
            once!(pipeline = %p.name, "Metal: user data does not fit the top-level layout");
            count(Drop::UserDataLayout);
            return Err("unsupported user-data layout");
        }

        // Root views by the Metal root layout: victory's own as root
        // descriptors, the title's as one-view tables bounded by the title
        // buffer that holds them (zero copy: a stray write is corruption).
        let mut tables = Vec::new();
        let mut guest_roots = Vec::new();
        let mut const_windows = crate::backend::metal_const_window::StageWindows::default();
        {
            use crate::backend::metal::{RootSlot, root_layout};
            let windows = !host.constant_windows.is_empty();
            let window_zero = if windows {
                let Some(zero) = m.const_window_zero() else {
                    count(Drop::HostWord);
                    return Err("no zero buffer for constant windows");
                };
                let word_at = |index: u32| {
                    let constants = top.layout.iter().find(|l| {
                        l.kind == victory_metal::ir::ResourceType::Constant && l.space == USER_DATA_SPACE && l.slot == 0
                    })?;
                    constants.offset.checked_add(index.checked_mul(4)?)
                };
                const_windows.word_at = window_word.and_then(word_at);
                const_windows.rows_at.extend(window_rows.iter().filter_map(|&(k, index)| Some((k, word_at(index)?))));
                zero
            } else {
                0
            };
            for (i, r) in root_layout(host).into_iter().enumerate() {
                let window = if windows {
                    self.metal_const_window(m, host, r, window_zero, |u| words.get(u as usize).copied().unwrap_or(0),
                        top.offset_of(i), &mut const_windows, &mut heap_slots, &mut deferred_slots)
                } else {
                    None
                };
                let memory_root = Self::metal_memory_root(memory.as_ref(), r);
                if let Some(gpu) = window.or(memory_root).or_else(|| views.root(r)) {
                    if memory_root.is_some()
                        && t.stores
                        && matches!(r, RootSlot::Srv(victory_shader::emit::SLOT_MEMORY))
                        && crate::backend::metal_depth_uav_scope::tracking_enabled()
                        && stage.shader.has_raw_memory_stores()
                    {
                        crate::backend::metal_depth_uav_scope::note_gpu_write_unbounded();
                    }
                    top.set_u64(i, gpu);
                    continue;
                }
                let slot = match r {
                    RootSlot::Constants(_) => continue,
                    RootSlot::Cbv(s) | RootSlot::Srv(s) | RootSlot::Uav(s) | RootSlot::TableSrv(s) | RootSlot::TableUav(s) => s,
                };
                let va = match self.roots_ref(true).get(usize::from(slot)) {
                    Some(Root::View(va)) => *va,
                    _ => 0,
                };
                let extent = if va == 0 {
                    0
                } else {
                    metal_root_extent(va, matches!(r, RootSlot::Cbv(_)))
                };
                let is_uav_root = matches!(r, RootSlot::Uav(_) | RootSlot::TableUav(_));
                let gpu = if extent == 0 { 0 } else {
                    crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Root, is_uav_root,
                        || self.metal_bind.window(m, va, extent))
                        .map_or(0, |(buffer, offset)| {
                            let gpu = buffer.gpu_address + offset;
                            if buffer.guest_window.is_some() && let Some(at) = top.offset_of(i) {
                                let table = matches!(r, RootSlot::TableSrv(_) | RootSlot::TableUav(_));
                                guest_roots.push(crate::backend::metal_guest::GuestRoot::new(&buffer, va, extent, at, table, is_uav_root));
                            }
                            gpu
                        })
                };
                // When extent == 0, `gpu` above is bound as NULL (0 bytes writable), so
                // `Some(0)` is a no-op and does NOT mark unbounded.
                if is_uav_root && va != 0 {
                    crate::backend::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(va, Some(extent), gpu);
                }
                count_root_null(va, extent, gpu);
                match r {
                    RootSlot::TableSrv(_) | RootSlot::TableUav(_) => {
                        let entry = if gpu == 0 { victory_metal::ir::DescriptorEntry::NULL } else { victory_metal::ir::DescriptorEntry::buffer(gpu, extent) };
                        if let Some(at) = top.offset_of(i) {
                            tables.push((at, entry));
                        }
                    }
                    _ => {
                        top.set_u64(i, gpu);
                    }
                }
            }
        }

        // The heaps: the slots the shader reads, refreshed (view heap at
        // bind point 0, sampler heap at 1); the view heap holds the
        // title-memory views.
        let mut heap_buffer = memory.as_ref().map(|(b, _)| b.clone());
        let mut sampler_buffer = None;
        let mut worst: Option<Missing> = None;
        let requests = self.metal_slot_requests(true, t);
        for ((heap, _, _), result) in requests.iter().zip(m.classify_slots(&requests, &mut deferred_slots)) {
            if let Some((buffer, missing)) = result {
                worst = worst.or(missing);
                if heap.samplers() {
                    sampler_buffer = Some(buffer);
                } else {
                    heap_buffer = Some(buffer);
                }
            }
        }
        // Shaders that read no table still get the bound heaps.
        for (h, out) in [(self.heaps[0], &mut heap_buffer), (self.heaps[1], &mut sampler_buffer)] {
            if h != 0
                && let Some(buf) = m.record_heap(h)
            {
                *out = Some(buf);
            }
        }

        count(match worst {
            None => Drop::Ran,
            Some(Missing::Typed { .. }) => Drop::SlotTyped,
            Some(Missing::Unmapped) => Drop::SlotUnmapped,
            Some(_) => Drop::SlotMissing,
        });
        let heap_slots = self.metal_heap_slots(true, &stage.shader, t, &mut heap_slots).map(|()| heap_slots);
        let binding_slots = if heap_slots.is_some() { None } else { self.metal_binding_slots(&stage.shader, &twins) };
        let resolve_slots = self.metal_resolve_slots(&stage.shader, &twins);
        let slot_access = self.metal_slot_access(&stage.shader);
        crate::backend::metal_plan_pso_depth_fast::pre_dedup_deferred_slots_gated(&mut deferred_slots);
        let rt_probe = crate::rt_gpu_probe::take(heap_buffer.as_ref());
        let rt_uses = crate::rt_use_heaps::at_push(&stage.shader, &t.host);
        let barrier_access = crate::backend::metal_barrier_access::tracking_enabled()
            .then(|| self.barrier_access.tag_op(self.metal.len() as u32));
        self.metal.push(crate::backend::metal_render::MetalOp::Compute(std::sync::Arc::new(
            crate::backend::metal::MetalCmd {
                pso: mp,
                heap: heap_buffer,
                sampler_heap: sampler_buffer,
                deferred_slots,
                heap_slots,
                top: top.bytes,
                grid: crate::backend::metal::ComputeGrid::Direct(groups),
                tables,
                shader: stage.shader.clone(),
                ambient: None,
                depth_images: crate::backend::metal_depth_sync::DepthImageSlots::default(),
                trace_uavs: Vec::new(),
                guest_roots,
                const_windows,
                indirect_writes: None,
                slot_access,
                binding_slots,
                resolve_slots,
                rt_probe,
                rt_uses,
                barrier_access,
                census_info: None,
            },
        )));
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Full native Metal mode (VICTORY_METAL=render|all): state, draws, clears,
    // copies, mesh shaders, and indirect execution with zero D3D12 host.
    // -----------------------------------------------------------------------

    #[cfg(windows)]
    pub(crate) fn metal_set_topology(&mut self, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
    }

    #[cfg(windows)]
    pub(crate) fn metal_set_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        // Draws use the first; SV_ViewportArrayIndex picks no other.
        if viewports.len() > 1 {
            STATE_DEFAULTS[1].fetch_add(1, Ordering::Relaxed);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
    }

    #[cfg(windows)]
    pub(crate) fn metal_set_scissors(&mut self, rects: &[RECT]) {
        if rects.len() > 1 {
            STATE_DEFAULTS[2].fetch_add(1, Ordering::Relaxed);
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
    }

    #[cfg(windows)]
    pub(crate) fn metal_set_blend_factor(&mut self, factor: Option<&[f32; 4]>) {
        // OMSetBlendFactor(NULL) sets {1, 1, 1, 1}. Kept as None, a draw got
        // the blend color of an earlier draw in its encoder, or Metal's zeros.
        if factor.is_none() {
            STATE_DEFAULTS[0].fetch_add(1, Ordering::Relaxed);
        }
        self.blend = Some(factor.copied().unwrap_or([1.0; 4]));
    }

    #[cfg(windows)]
    pub(crate) fn metal_set_stencil_ref(&mut self, reference: u32) {
        self.stencil = Some(reference);
    }

    #[cfg(windows)]
    pub(crate) fn metal_set_depth_bounds(&mut self, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
    }

    /// `OMSetSampleMaskX(mask)`: the mask the later draws are made under, as the pixels of each
    /// quad it keeps (`victory_shader::emit::quad_pixels`).
    #[cfg(windows)]
    pub(crate) fn metal_set_sample_mask(&mut self, mask: u64) {
        self.pixel_mask = victory_shader::emit::quad_pixels(mask);
    }

    #[cfg(windows)]
    pub(crate) fn metal_set_targets(&mut self, handles: &[u64], depth: u64) {
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        self.bound_colors.clear();
        for &h in handles {
            let view = TargetView::read(h, false);
            if let Some(view) = view { self.targets.push(view.resource); }
            self.bound_colors.push(view);
        }
        self.bound_depth = TargetView::read(depth, true);
        self.depth = self.bound_depth.map_or(0, |view| view.resource);
        if crate::backend::metal_pso_worker::lookahead_enabled() {
            self.bound_target_formats = self.resolve_bound_target_formats_lock_free();
            if self.pipeline != 0 {
                self.maybe_prefetch_graphics_pso();
            }
        } else {
            self.bound_target_formats = None;
        }
    }

    /// Resolves bound color/depth attachment pixel formats lock-free from this
    /// command list's local texture cache and immutable resource descriptors
    /// (zero global `textures` mutex locks).
    #[cfg(windows)]
    fn resolve_bound_target_formats_lock_free(
        &self,
    ) -> Option<crate::backend::metal_graphics_variant::BoundTargetFormats> {
        let resolve_pixel = |resource: usize| {
            self.metal_bind.peek_cached_pixel(resource).or_else(|| {
                let (format, flags) = crate::resource::desc_format_and_flags(resource as This)?;
                crate::backend::metal_texture::pixel_format_for_resource(format, flags)
            })
        };
        let mut colors = [0u32; 8];
        for (idx, view) in self.bound_colors.iter().take(8).enumerate() {
            let Some(v) = *view else {
                continue;
            };
            let pixel = resolve_pixel(v.resource)?;
            colors[idx] = if v.named != 0 {
                crate::backend::metal_rtv_format::twin_format(pixel.0, v.named).unwrap_or(pixel.0)
            } else {
                pixel.0
            };
        }
        let (depth, stencil) = match self.bound_depth {
            Some(v) => {
                let pixel = resolve_pixel(v.resource)?;
                let stencil = if crate::backend::metal_render::has_stencil_fmt(pixel) {
                    pixel.0
                } else {
                    0
                };
                (pixel.0, stencil)
            }
            None => (0, 0),
        };
        Some(crate::backend::metal_graphics_variant::BoundTargetFormats {
            colors,
            depth,
            stencil,
        })
    }

    /// Zero-wait bind-time lookahead (`VICTORY_METAL_PSO_LOOKAHEAD=1`): when both
    /// a vertex-input-free/mesh graphics pipeline and targets are bound, enqueue
    /// the candidate variant at `Priority::Lookahead` from command-list-cached
    /// target formats without locking global `textures` or blocking.
    #[cfg(windows)]
    fn maybe_prefetch_graphics_pso(&self) {
        if !crate::backend::metal_pso_worker::lookahead_enabled() {
            return;
        }
        let Some(formats) = self.bound_target_formats else {
            return;
        };
        let Some(m) = crate::backend::metal::backend() else {
            return;
        };
        let Some(spec) = crate::pipeline::metal_spec(self.pipeline as This) else {
            return;
        };
        let Some(input) = spec.input.as_ref() else {
            return;
        };
        let is_mesh = spec.shaders.iter().any(|s| s.stage == "mesh");
        let rects = !is_mesh && self.topology == RECTANGLES;
        let masked = self.pixel_mask.is_some()
            && !is_mesh
            && !rects
            && spec.shaders.iter().any(|s| s.stage == "pixel");
        let epoch = crate::backend::metal_render::graphics_epoch();
        let candidate = GraphicsKey {
            pipeline: self.pipeline,
            strides: self.strides,
            colors: formats.colors,
            depth: formats.depth,
            stencil: formats.stencil,
            rects,
            masked,
        };
        if self
            .metal_bind
            .graphics
            .iter()
            .any(|(old, generation, _)| *generation == epoch && *old == candidate)
        {
            return;
        }
        m.prefetch_graphics_variant(
            self.pipeline,
            &spec.shaders,
            input,
            formats,
            rects,
            masked,
        );
    }

    #[cfg(windows)]
    pub(crate) fn metal_clear_rtv(&mut self, handle: u64, color: [f32; 4], rects: &[victory_metal::clear_resolve::ClearRect]) {
        use crate::backend::metal::backend;
        use crate::backend::metal_render::{MetalOp, MetalTargetRef, rtv_subresource};
        let (Some(m), Some(rec)) = (backend(), crate::descriptor::rtv_record(handle)) else {
            return;
        };
        use crate::backend::metal_rtv_format as rtv;
        let Some(tex) = self.metal_bind.texture(m, rec.resource, crate::backend::metal_texture_trim::RegrowReason::Clear) else { return };
        let (level, slice) = rtv_subresource(&rec);
        let named = rec.format();
        // A whole clear binds the twin view, which converts the value as the
        // title's view would. An sRGB rectangle clear draws into the texture,
        // so its value is converted here instead; an R32 one (a float into
        // R32Uint storage) draws into the view too.
        let twin = rtv::twin_format(tex.pixel.0, named);
        let converted = twin.filter(|&view| !rects.is_empty() && rtv::clear_converts(view));
        let (format_view, color) = match (twin, converted) {
            (_, Some(view)) => (None, rtv::clear_color(tex.pixel.0, view, color)),
            (Some(_), None) => (m.rtv_format_view(&tex, named), color),
            (None, None) => (None, color),
        };
        let applied = format_view.is_some() || converted.is_some();
        if named != 0 {
            note_twin_target(&tex, named, || rtv::User::Clear, applied);
        }
        if applied {
            rtv::count(rtv::User::Clear);
        }
        let target = MetalTargetRef { resource: rec.resource as usize, texture: tex, level, slice, format_view };
        if rects.is_empty() {
            self.metal.push(MetalOp::ClearRtv { target, color: color.map(f64::from) });
        } else {
            self.metal.extend(target.rect_clear(rects, victory_metal::clear_resolve::ClearValue::Color(color)));
        }
    }

    #[cfg(windows)]
    pub(crate) fn metal_clear_dsv(&mut self, handle: u64, flags: u32, depth: f32, stencil: u8, rects: &[victory_metal::clear_resolve::ClearRect]) {
        use crate::backend::metal::backend;
        use crate::backend::metal_render::{MetalOp, MetalTargetRef, dsv_subresource};
        let (Some(m), Some(rec)) = (backend(), crate::descriptor::dsv_record(handle)) else {
            return;
        };
        let Some(tex) = self.metal_bind.texture(m, rec.resource, crate::backend::metal_texture_trim::RegrowReason::Clear) else { return };
        let (level, slice) = dsv_subresource(&rec);
        let depth = (flags & 1 != 0).then_some(depth);
        let stencil = (flags & 2 != 0 && crate::backend::metal_render::has_stencil_fmt(tex.pixel)).then_some(stencil);
        if depth.is_none() && stencil.is_none() {
            return;
        }
        let target = MetalTargetRef { resource: rec.resource as usize, texture: tex, level, slice, format_view: None };
        if rects.is_empty() {
            self.metal.push(MetalOp::ClearDsv { target, clear_depth: depth, clear_stencil: stencil });
        } else {
            self.metal.extend(target.rect_clear(rects, victory_metal::clear_resolve::ClearValue::DepthStencil { depth, stencil }));
        }
    }

    #[cfg(windows)]
    pub(crate) fn metal_resolve(&mut self, dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32) {
        use crate::backend::metal::backend;
        use crate::backend::metal_render::MetalOp;
        use crate::backend::metal_texture::{MetalTexture, pixel_format};
        use victory_metal::clear_resolve::{ResolvePlan, ResolveTexture};

        let Some(m) = backend() else { return };
        let reason = crate::backend::metal_texture_trim::RegrowReason::Resolve;
        let (Some(src), Some(dst_texture)) = (self.metal_bind.texture(m, src, reason), self.metal_bind.texture(m, dst, reason)) else { return };
        if src.desc.dimension != 3 || dst_texture.desc.dimension != 3 {
            return;
        }
        let format = if format == 0 { Some(dst_texture.pixel) } else { pixel_format(format) };
        // The resolve views either texture in `format` when it is not theirs:
        // one Metal refuses is not encoded (both kinds learn format views).
        if let Some(format) = format {
            let src_ok = src.view_allowed(format, "resolve source");
            let dst_ok = dst_texture.view_allowed(format, "resolve destination");
            if !(src_ok && dst_ok) {
                return;
            }
        }
        let info = |tex: &MetalTexture| ResolveTexture {
            size: [tex.desc.width as u32, tex.desc.height.max(1)],
            mips: tex.mips,
            slices: tex.slices,
            samples: tex.desc.sample_count.max(1),
            format: tex.pixel.0,
            renderable: tex.desc.flags & 3 != 0,
        };
        if let Some(plan) = format.and_then(|format| ResolvePlan::new(info(&src), src_sub, info(&dst_texture), dst_sub, format.0)) {
            self.metal.push(MetalOp::Resolve { src, dst: dst_texture, dst_resource: dst as usize, plan });
        } else {
            static SEEN: std::sync::Once = std::sync::Once::new();
            SEEN.call_once(|| tracing::warn!(?format, src_sub, dst_sub, "Metal: unsupported ResolveSubresource"));
        }
    }

    #[cfg(windows)]
    pub(crate) fn metal_copy_memory(&mut self, dst: usize, src: usize, len: usize) {
        self.metal.push(crate::backend::metal_render::MetalOp::CopyMemory { dst, src, len });
    }

    #[cfg(windows)]
    pub(crate) fn metal_copy_resource(&mut self, dst: This, src: This) {
        use crate::backend::metal::backend;
        use crate::backend::metal_render::MetalOp;
        if let (Some((to, a)), Some((from, b))) = (crate::resource::buffer_bytes(dst), crate::resource::buffer_bytes(src)) {
            self.metal.push(MetalOp::CopyMemory { dst: to as usize, src: from as usize, len: a.min(b) as usize });
            return;
        }
        let Some(m) = backend() else { return };
        let reason = crate::backend::metal_texture_trim::RegrowReason::Copy;
        let (Some(dt), Some(st)) = (self.metal_bind.texture(m, dst, reason), self.metal_bind.texture(m, src, reason)) else { return };
        if crate::backend::metal_picture::packed_copy_refused(Some(dt.packed_stand_in), Some(st.packed_stand_in)) {
            return;
        }
        for slice in 0..dt.slices.min(st.slices) {
            for mip in 0..dt.mips.min(st.mips) {
                let dst_size = metal_mip_size(&dt.desc, mip);
                let src_size = metal_mip_size(&st.desc, mip);
                let size = std::array::from_fn(|axis| dst_size[axis].min(src_size[axis]));
                // R32 storages of another format copy through a format view or a buffer.
                let Some(cast) = m.copy_cast(&st, &dt, size) else { continue };
                self.metal.push(MetalOp::CopyTexture {
                    dst: dt.clone(),
                    dst_mip: mip,
                    dst_slice: slice,
                    dst_origin: [0; 3],
                    src: st.clone(),
                    src_mip: mip,
                    src_slice: slice,
                    src_origin: [0; 3],
                    size,
                    cast,
                });
            }
        }
    }

    #[cfg(windows)]
    pub(crate) fn metal_copy_texture_region(
        &mut self,
        dst_res: This,
        dst_kind: u32,
        dst_sub_or_offset: (u32, u64, u32, u32, u32, u32), // (subresource, offset, row_pitch, w, h, d)
        dst_xyz: [u64; 3],
        src_res: This,
        src_kind: u32,
        src_sub_or_offset: (u32, u64, u32, u32, u32, u32),
        src_box: Option<[u32; 6]>,
    ) {
        use crate::backend::metal::backend;
        use crate::backend::metal_picture::packed_copy_refused;
        use crate::backend::metal_render::MetalOp;
        let Some(m) = backend() else { return };
        let subresource = |texture: &crate::backend::metal_texture::MetalTexture, sub: u32| {
            let (mip, slice) = (sub % texture.mips, sub / texture.mips);
            (slice < texture.slices).then_some((mip, slice))
        };
        let reason = crate::backend::metal_texture_trim::RegrowReason::Copy;
        if dst_kind == 0 && src_kind == 0 {
            let (Some(dt), Some(st)) = (self.metal_bind.texture(m, dst_res, reason), self.metal_bind.texture(m, src_res, reason)) else { return };
            if packed_copy_refused(Some(dt.packed_stand_in), Some(st.packed_stand_in)) { return }
            let Some((dmip, dslice)) = subresource(&dt, dst_sub_or_offset.0) else { return };
            let Some((smip, sslice)) = subresource(&st, src_sub_or_offset.0) else { return };
            let Some((so, size)) = metal_copy_region(metal_mip_size(&st.desc, smip), src_box, metal_mip_size(&dt.desc, dmip), dst_xyz) else { return };
            let Some(cast) = m.copy_cast(&st, &dt, size) else { return };
            self.metal.push(MetalOp::CopyTexture {
                dst: dt,
                dst_mip: dmip,
                dst_slice: dslice,
                dst_origin: dst_xyz,
                src: st,
                src_mip: smip,
                src_slice: sslice,
                src_origin: so,
                size,
                cast,
            });
        } else if dst_kind == 0 && src_kind == 1 {
            let (Some(dt), Some((src_ptr, buffer_len))) = (self.metal_bind.texture(m, dst_res, reason), crate::resource::buffer_bytes(src_res)) else { return };
            if packed_copy_refused(Some(dt.packed_stand_in), None) { return }
            let Some((dmip, dslice)) = subresource(&dt, dst_sub_or_offset.0) else { return };
            let (_, offset, row, w, h, d) = src_sub_or_offset;
            let footprint = [w, h, d].map(u64::from);
            let Some((origin, size)) = metal_copy_region(footprint, src_box, metal_mip_size(&dt.desc, dmip), dst_xyz) else { return };
            let Some((at, image, span)) = metal_copy_footprint(dt.desc.format, offset, row, footprint, origin, size, buffer_len) else { return };
            let Some((buf, off)) = crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::CopySrc, false,
                || self.metal_bind.window(m, src_ptr as u64 + at, span)) else { return };
            self.metal.push(MetalOp::CopyBufferToTexture {
                src: buf,
                src_offset: off,
                bytes_per_row: row,
                bytes_per_image: image,
                size,
                dst: dt,
                dst_slice: dslice,
                dst_mip: dmip,
                dst_origin: dst_xyz,
            });
        } else if dst_kind == 1 && src_kind == 0 {
            let (Some(st), Some((dst_ptr, buffer_len))) = (self.metal_bind.texture(m, src_res, reason), crate::resource::buffer_bytes(dst_res)) else { return };
            if packed_copy_refused(None, Some(st.packed_stand_in)) { return }
            let Some((smip, sslice)) = subresource(&st, src_sub_or_offset.0) else { return };
            let (_, offset, row, w, h, d) = dst_sub_or_offset;
            let footprint = [w, h, d].map(u64::from);
            let Some((origin, size)) = metal_copy_region(metal_mip_size(&st.desc, smip), src_box, footprint, dst_xyz) else { return };
            let Some((at, image, span)) = metal_copy_footprint(st.desc.format, offset, row, footprint, dst_xyz, size, buffer_len) else { return };
            crate::backend::metal_depth_uav_scope::note_gpu_write_range(dst_ptr as u64 + at, Some(span));
            let Some((buf, off)) = crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::CopyDst, true,
                || self.metal_bind.window(m, dst_ptr as u64 + at, span)) else { return };
            self.metal.push(MetalOp::CopyTextureToBuffer {
                src: st,
                src_slice: sslice,
                src_mip: smip,
                src_origin: origin,
                size,
                dst: buf,
                dst_offset: off,
                bytes_per_row: row,
                bytes_per_image: image,
            });
        }
    }

    /// Resolve all statically reachable view slots in the bound heap. The
    /// slot list survives recording so submission can use the latest heap
    /// descriptors, just like the actual shader binding.
    #[cfg(windows)]
    fn metal_heap_slots(&self, compute: bool, shader: &std::sync::Arc<crate::pipeline::Shader>, t: &crate::pipeline::Translated, slots: &mut Vec<u32>) -> Option<()> {
        let access = metal_heap_access(shader)?;
        if access.indexed != t.host.root_indexed_views {
            return None;
        }
        let mut add = |root, offset| {
            let Root::Table(table) = self.roots_ref(compute).get(usize::from(root))? else { return None };
            let heap = self.heap_of(*table)?;
            if !heap.samplers() {
                // Same 32-bit byte-address arithmetic as the shader's heap
                // index, including wrapping before conversion to a slot.
                let slot = ((*table - heap.start) as u32).wrapping_add(offset) / 32;
                let limit = victory_shader::emit::view_heap_limit();
                slots.push(if limit == 0 { slot } else { slot.min(limit) });
            }
            Some(())
        };
        for &(root, offset) in &access.tables {
            add(root, offset)?;
        }
        for index in &access.indexed {
            let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
            add(index.table_slot, index.byte_offset.wrapping_add(constant << index.shift))?;
        }
        Some(())
    }

    /// Classifies why [`Self::metal_heap_slots`] returned `None` for a shader stage
    /// (`VICTORY_METAL_DEPS_CENSUS=1` only; never called when off or when `exact == true`).
    /// Returns `(reason, class, bindings)` where `bindings` are populated when `class == T`.
    #[cfg(windows)]
    fn metal_stage_unexact_info(
        &self,
        compute: bool,
        shader: &std::sync::Arc<crate::pipeline::Shader>,
        t: &crate::pipeline::Translated,
    ) -> (
        crate::backend::metal_deps_census::UnexactReason,
        crate::backend::metal_deps_census::UnexactClass,
        Vec<(crate::backend::metal_ccs_summary::TableBinding, bool)>,
    ) {
        use crate::backend::metal_deps_census::{
            UnexactClass, UnexactReason, UnexactShaderInfo, classify_unexact_analysis,
        };
        let Some(access) = metal_heap_access(shader) else {
            let info = shader.cached_heap_unexact_info(|| {
                let Ok(frontend) = shader.frontend().as_ref() else {
                    return UnexactShaderInfo { reason: UnexactReason::NoFrontend, class: UnexactClass::W, bindings: Vec::new() };
                };
                let container = shader.container();
                let Ok(program) = frontend.program(container) else {
                    return UnexactShaderInfo { reason: UnexactReason::NoProgram, class: UnexactClass::W, bindings: Vec::new() };
                };
                let Some(analysis) = crate::backend::metal_heap_access::analyze(program, container) else {
                    return UnexactShaderInfo { reason: UnexactReason::NoAnalysis, class: UnexactClass::W, bindings: Vec::new() };
                };
                let reason = if analysis.heap_access().is_none() {
                    UnexactReason::HeapUnresolved
                } else {
                    UnexactReason::Other
                };
                let (class, bindings) = classify_unexact_analysis(&analysis);
                UnexactShaderInfo { reason, class, bindings }
            });
            return (info.reason, info.class, info.bindings.clone());
        };
        if access.indexed != t.host.root_indexed_views {
            return (UnexactReason::IndexedMismatch, UnexactClass::W, Vec::new());
        }
        let check = |root: u8| -> Result<(), UnexactReason> {
            let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(root)) else {
                return Err(UnexactReason::RootNotTable);
            };
            if self.heap_of(*table).is_none() {
                return Err(UnexactReason::HeapMiss);
            }
            Ok(())
        };
        for &(root, _) in &access.tables {
            if let Err(reason) = check(root) {
                return (reason, UnexactClass::W, Vec::new());
            }
        }
        for index in &access.indexed {
            if let Err(reason) = check(index.table_slot) {
                return (reason, UnexactClass::W, Vec::new());
            }
        }
        (UnexactReason::Other, UnexactClass::W, Vec::new())
    }

    fn metal_indirect_writes(
        &self,
        shader: &crate::pipeline::Shader,
        translated: &crate::pipeline::Translated,
        top: &victory_metal::ir::TopLevel,
    ) -> Option<Vec<crate::backend::metal_submit_plan::ComputeWriteBinding>> {
        use crate::backend::metal::{RootSlot, root_layout};
        use crate::backend::metal_submit_plan::{ComputeWriteBinding, IndirectWriteBinding};

        if !crate::backend::metal_submit_plan::indirect_xlate_bindings_enabled() {
            return None;
        }
        if !translated.stores {
            return Some(Vec::new());
        }
        let _ = metal_heap_access(shader);
        let bindings = shader.indirect_write_bindings.get()?.as_ref()?;
        // `VICTORY_METAL_RECORD_FAST`: the layout once per dispatch, not once per root binding.
        let shared = record_fast().then(std::cell::OnceCell::new);
        bindings.iter().map(|binding| match *binding {
            IndirectWriteBinding::Root(slot) => {
                let fresh;
                let layout = match &shared {
                    Some(cell) => cell.get_or_init(|| root_layout(&translated.host)),
                    None => { fresh = root_layout(&translated.host); &fresh }
                };
                let index = layout.iter().position(|r| matches!(r, RootSlot::TableUav(s) if *s == slot))?;
                Some(ComputeWriteBinding::RootTable(top.offset_of(index)?))
            }
            IndirectWriteBinding::Table { slot, offset } => {
                let Root::Table(base) = self.roots_ref(true).get(usize::from(slot))? else { return None; };
                let heap = self.heap_of(*base)?;
                if heap.samplers() || self.heaps[0] != std::ptr::from_ref(heap) as usize {
                    return None;
                }
                let index = ((*base - heap.start) as u32).wrapping_add(offset) / 32;
                let limit = victory_shader::emit::view_heap_limit();
                Some(ComputeWriteBinding::Heap(if limit == 0 { index } else { index.min(limit) }))
            }
        }).collect()
    }

    /// `VICTORY_METAL_PARTICLE_CONCURRENT`: what `shader` does through each
    /// view-heap slot of its table bindings
    /// ([`crate::backend::metal_ccs_summary::SlotAccess`]), each slot as the
    /// shader computes it (the same arithmetic as [`Self::metal_heap_slots`]).
    /// A binding whose slot cannot be named is left out: a slot only such a
    /// binding reaches takes the program's unlisted access. `None` with the
    /// switch off or no summary, which leaves the dispatch unknown.
    #[cfg(windows)]
    fn metal_slot_access(
        &self,
        shader: &crate::pipeline::Shader,
    ) -> Option<std::sync::Arc<crate::backend::metal_ccs_summary::SlotAccess>> {
        if !keeps_access_summary(shader) {
            return None;
        }
        let _ = metal_heap_access(shader);
        let summary = shader.access_summary.get()?.as_ref()?;
        let view_heap = self.heaps[0];
        let slots: Vec<_> = summary.bindings.iter().filter_map(|(binding, access)| {
            Some((self.metal_binding_slot(view_heap, *binding)?, access.clone()))
        }).collect();
        // `VICTORY_METAL_CCS_SLOT_ACCESS_FAST`: the slots' index, here off `metal-submit` (none off).
        let index = crate::backend::metal_ccs_slot_access_fast::SlotIndex::build(&slots, crate::backend::metal_ccs_slot_access_fast::Mode::get());
        Some(std::sync::Arc::new(crate::backend::metal_ccs_summary::SlotAccess {
            heap: view_heap,
            slots,
            unlisted: summary.unlisted(),
            raw_write: summary.raw_write,
            index,
        }))
    }

    /// The view-heap slot of a compute table binding as the shader computes
    /// it (the same arithmetic as [`Self::metal_heap_slots`]); `None` for a
    /// table not bound into the view heap `view_heap`.
    #[cfg(windows)]
    fn metal_binding_slot_for(&self, compute: bool, view_heap: usize, binding: crate::backend::metal_ccs_summary::TableBinding) -> Option<u32> {
        let Root::Table(base) = self.roots_ref(compute).get(usize::from(binding.slot))? else { return None };
        let heap = self.heap_of(*base)?;
        if heap.samplers() || view_heap != std::ptr::from_ref(heap) as usize {
            return None;
        }
        let index = ((*base - heap.start) as u32).wrapping_add(binding.offset) / 32;
        let limit = victory_shader::emit::view_heap_limit();
        Some(if limit == 0 { index } else { index.min(limit) })
    }

    #[cfg(windows)]
    fn metal_binding_slot(&self, view_heap: usize, binding: crate::backend::metal_ccs_summary::TableBinding) -> Option<u32> {
        self.metal_binding_slot_for(true, view_heap, binding)
    }

    /// `VICTORY_METAL_RT_RESOLVE_EXACT`: the slots a ray-resolve dispatch with
    /// no exact slot list may store through
    /// ([`crate::backend::metal_ccs_summary::write_binding_slots`]), for the
    /// collector's write set (`metal_ccs_hazards::collect_writes`). Only for
    /// a program whose heap reads do not resolve from root state (the
    /// `heap_unresolved` reason); `twins`: the slots its unsigned twins took.
    /// `VICTORY_METAL_CCS_EXTENDED` (E2): any other compute program's slots
    /// of every binding ([`crate::backend::metal_ccs_summary::binding_slots`]).
    /// `VICTORY_METAL_4E7B_SPLIT_READS`: those, or every store's slots beside
    /// an unnamed buffer access
    /// ([`crate::backend::metal_ccs_summary::split_binding_slots`]).
    /// `VICTORY_METAL_CCS_CONST_WINDOW` and `VICTORY_METAL_CCS_HEAP_RESOLVE`: as E2.
    /// `VICTORY_METAL_CCS_HEAP_RESOLVE_V2`: as the split.
    #[cfg(windows)]
    fn metal_binding_slots(&self, shader: &crate::pipeline::Shader, twins: &[u32]) -> Option<Vec<u32>> {
        use crate::backend::metal_ccs_summary::{ccs_extended_enabled, const_window_enabled, heap_resolve_enabled};
        use crate::backend::metal_submit_plan::RtResolveExact;
        let ray_resolve = RtResolveExact::get() != RtResolveExact::Off && shader.is_ray_resolve();
        let extended = (ccs_extended_enabled() || const_window_enabled() || heap_resolve_enabled()) && !shader.is_ray_resolve();
        // `VICTORY_METAL_4E7B_SPLIT_READS` and `VICTORY_METAL_CCS_HEAP_RESOLVE_V2`: every store's slots at least.
        let split = (crate::backend::metal_ccs_summary::split_reads_enabled() || crate::backend::metal_ccs_summary::heap_resolve_v2_enabled())
            && !shader.is_ray_resolve();
        if !(ray_resolve || extended || split) || metal_heap_access(shader).is_some() {
            return None;
        }
        let summary = shader.access_summary.get()?.as_ref()?;
        let view_heap = self.heaps[0];
        let slot_of = |binding| self.metal_binding_slot(view_heap, binding);
        if ray_resolve {
            crate::backend::metal_ccs_summary::write_binding_slots(summary, twins, slot_of)
        } else if split {
            crate::backend::metal_ccs_summary::split_binding_slots(summary, twins, slot_of)
        } else {
            crate::backend::metal_ccs_summary::binding_slots(summary, twins, slot_of)
        }
    }

    /// `VICTORY_METAL_RT_RESOLVE_BATCH`: a ray-resolve program's slots of
    /// every binding and its store-only slots
    /// ([`crate::backend::metal_ccs_summary::resolve_slots`]), for the
    /// `11eeb27c` hazard planner: its full access list when its heap reads
    /// do not resolve from root state, and with an exact slot list
    /// (`MetalCmd::heap_slots`, the same slot arithmetic) which of those
    /// slots take plain stores (W12-104c). `twins` as for
    /// [`Self::metal_binding_slots`].
    #[cfg(windows)]
    fn metal_resolve_slots(&self, shader: &crate::pipeline::Shader, twins: &[u32]) -> Option<crate::backend::metal_ccs_summary::ResolveSlots> {
        if !crate::backend::metal_ccs_summary::rt_resolve_batch_enabled() || !shader.is_ray_resolve() {
            return None;
        }
        let summary = shader.access_summary.get()?.as_ref()?;
        let view_heap = self.heaps[0];
        crate::backend::metal_ccs_summary::resolve_slots(summary, twins, |binding| self.metal_binding_slot(view_heap, binding))
    }

    /// The [`victory_shader::emit::USER_HALF_TWIN`] word of the descriptor at
    /// dword `dword` of the table in root parameter `slot`: the distance to
    /// the Metal heap slot of its unsigned twin
    /// ([`crate::backend::metal::MetalBackend::half_twin`]), 0 where the
    /// title's own view serves.
    #[cfg(windows)]
    fn metal_half_twin(&self, m: &crate::backend::metal::MetalBackend, compute: bool, slot: u8, dword: u32, heap_slots: &mut Vec<u32>, deferred: Option<&mut Vec<crate::backend::metal_submit_plan::DeferredSlot>>) -> u32 {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return 0;
        };
        let handle = table + u64::from(dword) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return 0;
        };
        let Some(index) = heap.index(handle) else {
            return 0;
        };
        let ptr = std::ptr::from_ref(heap) as usize;
        let bias = if let Some(deferred) = deferred {
            m.classify_half_twin(ptr, heap.count(), index, handle, deferred)
        } else { m.half_twin(ptr, heap.count(), index, handle) };
        if !heap.samplers() {
            let slot = index.wrapping_add(bias);
            let limit = victory_shader::emit::view_heap_limit();
            heap_slots.push(if limit == 0 { slot } else { slot.min(limit) });
        }
        bias
    }

    /// Helper: packs user data + root views + refreshes heap slots for one shader stage.
    #[cfg(windows)]
    fn metal_pack_stage(
        &self,
        m: &crate::backend::metal::MetalBackend,
        stage_index: usize,
        shader: &std::sync::Arc<crate::pipeline::Shader>,
        t: &crate::pipeline::Translated,
        top_template: &victory_metal::ir::TopLevel,
        dispatch_limit: u32,
        heaps: &mut HeapBindings,
        output: &mut StageArgs,
    ) -> Result<bool, MetalPackDrop> {
        use crate::backend::metal::RootSlot;
        use victory_shader::emit::USER_GROUP_BASE;

        let compute = stage_index == 2;
        let mut stage = self.metal_bind.stages[stage_index].borrow_mut();
        let stage = &mut *stage;
        if !stage.initialized { stage.initialize(t, shader, top_template)?; }
        let dirty = stage.dirty;
        let host = &t.host;
        let trace_writes = t.image_stores && crate::backend::metal_render::pass_trace_enabled();
        // Title memory by address: views of what the root arguments name,
        // made before the chunks lock is taken below.
        let memory = if stage.needs_memory {
            self.metal_memory(m, compute, host).map_err(MetalPackDrop::Memory)?
        } else { None };
        let views = if let Some(views) = stage.views {
            views
        } else {
            let views = self.metal_views(m, host).map_err(MetalPackDrop::Memory)?;
            stage.views = Some(views);
            views
        };
        dirty.patch_words(stage.word_roots, &stage.words, &mut stage.top[stage.constants_at..], |u| {
            self.user_value(compute, u.slot, u.root, u.dword)
        });
        let twins_from = heaps.slots.len();
        for u in &stage.dynamic_words {
            let v = match u.root {
                RootType::Other(kind) if kind == victory_shader::emit::USER_MEMORY_BASE && memory.is_some() => {
                    memory.as_ref().map_or(0, |(_, r)| r.base)
                }
                RootType::Other(kind) if kind == victory_shader::emit::USER_VIEW_COUNT && views.count.is_some() => {
                    views.count.unwrap_or(0)
                }
                RootType::Other(kind) if kind == USER_GROUP_BASE => 0,
                RootType::Other(kind) if kind == victory_shader::emit::USER_DISPATCH_THREADS_X => dispatch_limit,
                RootType::Other(kind) if kind == victory_shader::emit::USER_PIXEL_MASK => self.pixel_mask.unwrap_or(0xf),
                // Each submission binds the windows (`metal_const_window::patch`).
                RootType::Other(kind) if kind == victory_shader::emit::USER_CONST_WINDOW_HEAP => {
                    output.windows.word_at = u32::try_from(stage.constants_at + u.index as usize * 4).ok();
                    crate::backend::metal_const_window::HEAP_WORD_RECORDED
                }
                // A bounded window's rows: none (its zero buffer) until a submission binds it.
                RootType::Other(kind) if kind == victory_shader::emit::USER_CONST_WINDOW_ROWS => {
                    if let Ok(at) = u32::try_from(stage.constants_at + u.index as usize * 4) {
                        output.windows.rows_at.push((u.slot, at));
                    }
                    0
                }
                RootType::Other(kind) if kind == victory_shader::emit::USER_VIEW_BIAS => 0,
                RootType::Other(kind) if kind == victory_shader::emit::USER_HALF_TWIN => {
                    self.metal_half_twin(m, compute, u.slot, u.dword, &mut heaps.slots, Some(&mut heaps.deferred))
                }
                RootType::Other(kind)
                    if kind == victory_shader::emit::USER_VIEW_ADDRESS || kind == victory_shader::emit::USER_VIEW_ADDRESS + 1 =>
                {
                    self.host_word(compute, kind, u.slot, u.dword, None)
                }
                RootType::Other(crate::rt::USER_RT_BASE) => match self.metal_rt_base() {
                    Some(base) => base,
                    None => return Err(MetalPackDrop::HostWord),
                },
                RootType::Other(kind) => {
                    static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if SKIPPED.fetch_add(1, Ordering::Relaxed).is_power_of_two() {
                        tracing::info!(kind, "Metal: a shader needs a host word this backend does not build: skipped");
                    }
                    return Err(MetalPackDrop::HostWord);
                }
                _ => self.user_value(compute, u.slot, u.root, u.dword),
            };
            let at = stage.constants_at + u.index as usize * 4;
            stage.top[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        heaps.twins.extend_from_slice(&heaps.slots[twins_from..]);
        let write_address = |bytes: &mut [u8], index: usize, address: u64| {
            if let Some(at) = top_template.offset_of(index).map(|at| at as usize)
                && let Some(dst) = bytes.get_mut(at..at + 8)
            { dst.copy_from_slice(&address.to_le_bytes()); }
        };
        output.top.clone_from(&stage.top);
        crate::up_census::add(crate::up_census::Count::TopPacks, 1);
        crate::up_census::add(crate::up_census::Count::TopBytes, stage.top.len() as u64);
        {
            let windows = !host.constant_windows.is_empty();
            let window_zero = if windows { m.const_window_zero().ok_or(MetalPackDrop::HostWord)? } else { 0 };
            let constants_at = stage.constants_at;
            for (i, &r) in stage.root_layout.iter().enumerate() {
                let window = if windows {
                    self.metal_const_window(m, host, r, window_zero, |u| top_word(&output.top, constants_at, u),
                        top_template.offset_of(i), &mut output.windows, &mut heaps.slots, &mut heaps.deferred)
                } else {
                    None
                };
                let memory_root = Self::metal_memory_root(memory.as_ref(), r);
                if let Some(gpu) = window.or(memory_root).or_else(|| views.root(r)) {
                    if memory_root.is_some()
                        && t.stores
                        && matches!(r, RootSlot::Srv(victory_shader::emit::SLOT_MEMORY))
                        && crate::backend::metal_depth_uav_scope::tracking_enabled()
                        && shader.has_raw_memory_stores()
                    {
                        crate::backend::metal_depth_uav_scope::note_gpu_write_unbounded();
                    }
                    write_address(&mut output.top, i, gpu);
                    continue;
                }
                let slot = match r {
                    RootSlot::Constants(_) => continue,
                    RootSlot::Cbv(s) | RootSlot::Srv(s) | RootSlot::Uav(s) | RootSlot::TableSrv(s) | RootSlot::TableUav(s) => s,
                };
                let va = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(Root::View(va)) => *va,
                    _ => 0,
                };
                let root = &mut stage.resolved_roots[i];
                let constant = matches!(r, RootSlot::Cbv(_));
                let extent = root.extent(va, constant);
                let is_uav_root = matches!(r, RootSlot::Uav(_) | RootSlot::TableUav(_));
                let gpu = if extent == 0 { 0 } else {
                    crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Root, is_uav_root,
                        || self.metal_bind.window_hint(m, va, extent, Some(&root.hint)))
                        .map_or(0, |(buffer, offset)| {
                            let gpu = buffer.gpu_address + offset;
                            if buffer.guest_window.is_some() && let Some(at) = top_template.offset_of(i) {
                                let table = matches!(r, RootSlot::TableSrv(_) | RootSlot::TableUav(_));
                                output.guest_roots.push(crate::backend::metal_guest::GuestRoot::new(&buffer, va, extent, at, table, is_uav_root));
                            }
                            gpu
                        })
                };
                if is_uav_root && va != 0 {
                    crate::backend::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(va, Some(extent), gpu);
                }
                count_root_null(va, extent, gpu);
                match r {
                    RootSlot::TableSrv(_) | RootSlot::TableUav(_) => {
                        let entry = if gpu == 0 {
                            victory_metal::ir::DescriptorEntry::NULL
                        } else {
                            victory_metal::ir::DescriptorEntry::buffer(gpu, extent)
                        };
                        if let Some(at) = top_template.offset_of(i) {
                            output.tables.push((at, entry));
                        }
                    }
                    _ => {
                        write_address(&mut output.top, i, gpu);
                    }
                }
            }
        }
        if let Some((buffer, _)) = memory { heaps.views = Some(buffer); }
        if dirty == RootMask::ALL || dirty.intersects(stage.reachable_roots) {
            stage.exact_slots.clear();
            stage.exact = self.metal_heap_slots(compute, shader, t, &mut stage.exact_slots).is_some();
        }
        if dirty == RootMask::ALL || dirty.intersects(stage.descriptor_roots) {
            self.visit_metal_slots(compute, t, dirty, |i, slot| {
                stage.slot_uses[i] = slot.map(|(heap, index, handle)| heap.deferred_slot(index, handle));
            });
            stage.deferred.clear();
            stage.deferred.extend(stage.slot_uses.iter().flatten().copied());
            crate::backend::metal_plan_pso_depth_fast::pre_dedup_deferred_slots_gated(&mut stage.deferred);
        }
        if !trace_writes {
            // classify_slots records hits and misses alike. The final heap
            // binding below supplies the very same buffer, and the boundary
            // validates each current descriptor (including provisional ones).
            heaps.deferred.extend_from_slice(&stage.deferred);
        } else {
            let requests = self.metal_slot_requests(compute, t);
            for (&(heap, _, handle), result) in requests.iter().zip(m.classify_slots(&requests, &mut heaps.deferred)) {
                if let Some((buffer, missing)) = result {
                    if trace_writes && missing.is_none() {
                        crate::backend::metal_render::trace_uav(handle, &mut heaps.trace_uavs);
                    }
                    if heap.samplers() { heaps.samplers = Some(buffer); } else { heaps.views = Some(buffer); }
                }
            }
        }
        stage.dirty = RootMask::default();
        Ok(stage.exact)
    }

    #[cfg(windows)]
    fn metal_slot_requests(&self, compute: bool, t: &crate::pipeline::Translated) -> Vec<crate::backend::metal::SlotRequest> {
        let mut requests = Vec::new();
        self.visit_metal_slots(compute, t, RootMask::ALL, |_, request| requests.extend(request));
        requests
    }

    fn visit_metal_slots(&self, compute: bool, t: &crate::pipeline::Translated, dirty: RootMask,
        mut visit: impl FnMut(usize, Option<crate::backend::metal::SlotRequest>))
    {
        let request = |root: u8, offset: u64| {
            let Root::Table(base) = self.roots_ref(compute).get(usize::from(root))? else { return None };
            let handle = base.checked_add(offset)?;
            let heap = self.heap_of(handle)?;
            Some((heap, heap.index(handle)?, handle))
        };
        let mut i = 0;
        for u in t.used.iter().filter(|u| u.root == RootType::Table) {
            if dirty.contains(u.slot) {
                visit(i, request(u.slot, u64::from(u.table_offset_dwords) * 4));
            }
            i += 1;
        }
        for index in &t.host.root_indexed_views {
            if dirty.contains(index.table_slot) || dirty.contains(index.constant_slot) {
                let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                let slot = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                visit(i, request(index.table_slot, u64::from(slot) * 32));
            }
            i += 1;
        }
    }

    /// For a shader that reads title memory by address
    /// (`backend::metal_memory`): its views made ready from what the root
    /// arguments name, in the run of the bound view heap; the heap's Metal
    /// buffer and what to bind. `None` for other shaders.
    #[cfg(windows)]
    fn metal_memory(
        &self,
        m: &crate::backend::metal::MetalBackend,
        compute: bool,
        host: &victory_shader::emit::HostShader,
    ) -> Result<Option<(std::sync::Arc<victory_metal::Buffer>, crate::backend::metal_memory::Ready)>, crate::backend::metal_memory::MemoryDrop> {
        use crate::backend::metal_memory::{MemoryDrop, wants};
        if !wants(&host.root_srvs, &host.root_uavs, host.user_data.iter().map(|u| u.root)) {
            return Ok(None);
        }
        let h = self.heaps[0];
        if h == 0 || crate::descriptor::heap(h as This).samplers() {
            once!("Metal: a shader reads title memory by address with no view heap bound: dropped");
            return Err(MemoryDrop::NoViewHeap);
        }
        let mut inputs = self.metal_bind.memory_inputs[usize::from(compute)].borrow_mut();
        if !inputs.valid {
            inputs.addresses.clear();
            inputs.constants.clear();
            for root in self.roots_ref(compute) {
                match root {
                    Root::View(address) => inputs.addresses.push(*address),
                    Root::Constants(values) => inputs.constants.extend_from_slice(values),
                    _ => {}
                }
            }
            inputs.valid = true;
        }
        // Lifted = takes `USER_RT_BASE`: it traces the native structures.
        let lifted = crate::backend::metal_rt::lifted(host.user_data.iter().map(|u| u.root));
        if lifted && crate::rt_as_view_addr::mode() != crate::rt_as_view_addr::Mode::Off {
            self.rt_tlas_census(m, h);
        }
        let count = crate::descriptor::heap(h as This).count();
        let ready = m.memory_ready(h, count, &inputs.addresses, &inputs.constants, crate::pipeline::metal_sight(lifted))?;
        if lifted && compute && crate::rt_gpu_probe::on() {
            crate::rt_gpu_probe::at_lifted_dispatch(m, &ready.0, ready.1.directory, ready.1.base, self.metal_rt_base());
        }
        Ok(Some(ready))
    }

    /// `VICTORY_RT_AS_VIEW_ADDR=census|1`, at a lifted dispatch every
    /// `TLAS_CENSUS_EVERY` frames: each top level's stub at its `Dest`
    /// against the slot table and bound view heap `h` (`[vm-rt-tlas-census]`).
    #[cfg(windows)]
    fn rt_tlas_census(&self, m: &crate::backend::metal::MetalBackend, h: usize) {
        let frame = crate::frame::current();
        if !crate::rt_as_view_addr::tlas_census_turn(frame) {
            return;
        }
        let entries = m.rt_heap_entries(h);
        let base = self.metal_rt_base();
        let rows = crate::backend::metal_rt_bridge::tlas_rows(entries.as_deref());
        if rows.is_empty() {
            crate::rt_as_view_addr::tlas_census_log(&format!(
                "frame={frame} heap={h:#x} rt_base={base:?} no top level in a slot (or no native ray tracing)"
            ));
        }
        for row in &rows {
            crate::rt_as_view_addr::tlas_census_log(&row.line(frame, h as u64, base));
        }
    }

    /// The heap slot of ray-tracing slot 0 of the bound view heap (C4,
    /// `USER_RT_BASE`). Fixed per heap: the nine entries and their place
    /// never change (`metal_rt_bridge::slot_entries`). Without native ray
    /// tracing they are empty, and a lifted program never reaches them: it
    /// traces only through a stub of ours.
    #[cfg(windows)]
    fn metal_rt_base(&self) -> Option<u32> {
        let h = self.heaps[0];
        if h == 0 || crate::descriptor::heap(h as This).samplers() {
            return None;
        }
        crate::backend::metal_rt_bridge::slot_base(crate::descriptor::heap(h as This).count())
    }

    /// For a shader that reads the bound view heap's slots by number or
    /// clamps title view indices (`backend::metal_memory::wants_count`): the
    /// heap's title count, and its view tables when it reads those.
    #[cfg(windows)]
    fn metal_views(
        &self,
        m: &crate::backend::metal::MetalBackend,
        host: &victory_shader::emit::HostShader,
    ) -> Result<MetalViews, crate::backend::metal_memory::MemoryDrop> {
        use crate::backend::metal_memory::{MemoryDrop, wants_count, wants_tables};
        // The sampler heap's buffer lives as long as the heap, permanently
        // resident (`MetalBackend::new_heap`), and is the one bound at the
        // sampler heap's bind point.
        let samplers = if host.root_srvs.contains(&victory_shader::emit::SLOT_SAMPLER_HEAP) {
            let h = self.heaps[1];
            let Some(buffer) = (h != 0).then(|| m.record_heap(h)).flatten() else {
                once!("Metal: a shader reads sampler biases with no sampler heap bound: dropped");
                return Err(MemoryDrop::NoSamplerHeap);
            };
            Some(buffer.gpu_address)
        } else {
            None
        };
        if !wants_count(&host.root_srvs, host.user_data.iter().map(|u| u.root)) {
            return Ok(MetalViews { samplers, ..MetalViews::default() });
        }
        let h = self.heaps[0];
        if h == 0 || crate::descriptor::heap(h as This).samplers() {
            once!("Metal: a shader reads view heap slots by number with no view heap bound: dropped");
            return Err(MemoryDrop::NoViewHeap);
        }
        let title = crate::descriptor::heap(h as This);
        let count = title.count();
        crate::backend::metal_memory::note_index_clamp(
            &title.metal_clamp_logged, victory_shader::emit::heap_index_clamp(), h, count, host.user_data.iter().map(|u| u.root),
        );
        let tables = if wants_tables(&host.root_srvs) { Some(m.view_tables(h, count)?) } else { None };
        Ok(MetalViews { count: Some(count), tables, samplers })
    }

    /// The memory directory or faults address bound at root slot `r`, when
    /// it is one of the memory roots and the shader's memory is ready.
    #[cfg(windows)]
    fn metal_memory_root(
        memory: Option<&(std::sync::Arc<victory_metal::Buffer>, crate::backend::metal_memory::Ready)>,
        r: crate::backend::metal::RootSlot,
    ) -> Option<u64> {
        use crate::backend::metal::RootSlot;
        let (_, ready) = memory?;
        match r {
            RootSlot::Srv(s) => ready.root(true, s),
            RootSlot::Uav(s) => ready.root(false, s),
            _ => None,
        }
    }

    /// What a constant window's root CBV (`SLOT_CONST_WINDOWS + k`) or the
    /// windows' shadow counters (`SLOT_CONST_WINDOW_FAULTS`) hold as recorded
    /// (`backend::metal_const_window`); `None` for every other root. A window
    /// gets the zero buffer (`zero`); the heap slot it names for the stage's
    /// user data `user` (index → dword) goes to `windows` with the root's
    /// place `at` in the top-level buffer, for each submission to bind from
    /// the live heap entry there, and to the command's deferred and exact
    /// slots (`deferred`, `slots`), so each submission refreshes that entry
    /// and keeps what it names resident. No lock, no view read here.
    #[cfg(windows)]
    #[allow(clippy::too_many_arguments)]
    fn metal_const_window(
        &self,
        m: &crate::backend::metal::MetalBackend,
        host: &victory_shader::emit::HostShader,
        r: crate::backend::metal::RootSlot,
        zero: u64,
        user: impl Fn(u32) -> u32,
        at: Option<u32>,
        windows: &mut crate::backend::metal_const_window::StageWindows,
        slots: &mut Vec<u32>,
        deferred: &mut Vec<crate::backend::metal_submit_plan::DeferredSlot>,
    ) -> Option<u64> {
        use crate::backend::metal::RootSlot;
        use crate::backend::metal_const_window::{WindowBinding, heap_slot};
        let (k, window) = match r {
            RootSlot::Uav(victory_shader::emit::SLOT_CONST_WINDOW_FAULTS) => {
                return Some(m.const_window_faults().unwrap_or(0));
            }
            RootSlot::Cbv(s) => host.constant_windows.iter().enumerate().find(|(_, w)| w.slot == s)?,
            _ => return None,
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)).filter(|heap| !heap.samplers()),
        };
        let slot = heap.and_then(|heap| {
            let index = heap_slot(window, &user, heap.count(), victory_shader::emit::view_heap_limit())?;
            let handle = heap.handle(index)?;
            deferred.push(heap.deferred_slot(index, handle));
            slots.push(index);
            Some((std::ptr::from_ref(heap) as usize, index))
        });
        if let Some(at) = at {
            windows.windows.push(WindowBinding { at, bit: k as u8, bytes: window.bytes, slot });
        }
        Some(zero)
    }

    #[cfg(windows)]
    fn depth_image_slots<'a>(
        &self,
        compute: bool,
        shaders: impl IntoIterator<Item = &'a crate::pipeline::Translated>,
        previous: Option<&mut crate::backend::metal_depth_sync::DepthImageSlots>,
    ) -> crate::backend::metal_depth_sync::DepthImageSlots {
        let mut cached = self.metal_bind.depth_slots[usize::from(compute)].borrow_mut();
        if !cached.valid {
            let roots = std::cell::Cell::new(RootMask::default());
            cached.slots.reads.get_or_insert_with(Vec::new).clear();
            cached.slots.writes.get_or_insert_with(Vec::new).clear();
            cached.slots.write_kinds = crate::backend::metal_depth_sync::DepthWriteKinds::NONE;
            for shader in shaders {
                cached.slots.add(&shader.depth_images, |root, slot| {
                    if root == RootType::ResourceHeap { return 0; }
                    let mut used = roots.get();
                    used.mark(slot);
                    roots.set(used);
                    self.user_value(compute, slot, root, 0)
                });
            }
            cached.roots = roots.get();
            cached.valid = true;
        }
        let mut slots = previous.map(std::mem::take).unwrap_or_else(crate::backend::metal_depth_sync::DepthImageSlots::empty);
        slots.reads.clone_from(&cached.slots.reads);
        slots.writes.clone_from(&cached.slots.writes);
        slots.write_kinds = cached.slots.write_kinds;
        slots
    }

    /// Compute dispatch in full native Metal mode (no D3D12 `HostPipeline` or `HostList`).
    #[cfg(windows)]
    pub(crate) fn metal_dispatch_direct(&mut self, x: u32, y: u32, z: u32, flags: u32) {
        use crate::backend::metal::ComputeGrid;
        if !self.metal_record_dispatch(ComputeGrid::Direct([x, y, z]), flags) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn bind_metal_heaps(&self, m: &crate::backend::metal::MetalBackend,
        views: &mut Option<std::sync::Arc<victory_metal::Buffer>>,
        samplers: &mut Option<std::sync::Arc<victory_metal::Buffer>>)
    {
        for (heap, out) in self.heaps.into_iter().zip([views, samplers]) {
            if heap != 0 && (out.is_none())
                && let Some(buffer) = m.record_heap(heap)
            {
                *out = Some(buffer);
            }
        }
    }

    #[cfg(windows)]
    fn metal_record_dispatch(&mut self, grid: crate::backend::metal::ComputeGrid, flags: u32) -> bool {
        if crate::free_run::unrecorded() {
            crate::free_run::note_null(0, 1);
            return true;
        }
        use crate::backend::metal::{ComputeGrid, Drop, backend, count};
        use crate::backend::metal_render::MetalOp;
        let _stage = crate::backend::metal_frame_profile::scope(crate::backend::metal_frame_profile::Stage::Record);
        let _ours = crate::free_run::threads::timed(crate::free_run::threads::Cat::Record);
        let drop = |reason| {
            crate::backend::metal_telemetry::record(
                crate::backend::metal_telemetry::DropKind::Compute,
                crate::pipeline::metal_shader_hash(self.pipeline as This, "compute"),
                reason,
                1,
            );
            // The structure builder's stages run all or none.
            crate::pipeline::metal_builder_dropped(self.pipeline as This);
            false
        };
        let Some(m) = backend() else {
            count(Drop::NoBackend);
            return drop("Metal backend unavailable");
        };
        // A pass that only serves rays, or a stage of the structure builder,
        // while the structures are off: left out on purpose, not a drop.
        if crate::pipeline::metal_leaves_out(self.pipeline as This) {
            return true;
        }
        let Some(spec) = crate::pipeline::metal_spec(self.pipeline as This) else {
            count(Drop::NoPipeline);
            return drop("Metal compute pipeline unavailable");
        };
        let Some(cs) = spec.shaders.iter().find(|s| s.stage == "compute") else {
            return drop("no compute shader");
        };
        // `VICTORY_AB` shader lever: the side is fixed here, as the dispatch is recorded, and
        // rides to the encoder in the command's pipeline.
        let ab_side = crate::backend::metal::ab_dispatch_side(cs);
        let cached = self.metal_bind.compute.iter()
            .position(|(shader, mp, _)| std::sync::Arc::ptr_eq(shader, cs) && mp.ab_side == ab_side);
        let mp = match cached.map_or_else(|| m.compute_pipeline_side(cs, ab_side), |i| Ok(self.metal_bind.compute[i].1.clone())) {
            Ok(pso) => pso,
            Err(error) => {
                count(Drop::NoPipeline);
                return drop(error.drop_reason());
            }
        };
        let Some(tr) = cs.translated() else { return drop("compute shader did not translate"); };
        let mut words = cached.map_or_else(|| ComputeWords::new(&tr.host.user_data), |i| self.metal_bind.compute[i].2);
        if matches!(grid, ComputeGrid::Direct(_)) && words.has_guard.is_none() {
            words.guard(&tr.host.user_data);
            if let Some(i) = cached { self.metal_bind.compute[i].2.has_guard = words.has_guard; }
        }
        if cached.is_none() {
            if self.metal_bind.compute.len() >= 8 { self.metal_bind.compute.remove(0); }
            self.metal_bind.compute.push((cs.clone(), mp.clone(), words));
        }
        let (grid, limit) = match grid {
            ComputeGrid::Direct(dimensions) => {
                let Some((groups, limit)) = crate::dispatch_dims::plan(dimensions, tr.threads, flags, words.has_guard.unwrap_or(false)) else {
                    return drop("invalid dispatch dimensions");
                };
                if groups.contains(&0) {
                    return true;
                }
                (ComputeGrid::Direct(groups), limit)
            }
            // ExecuteIndirect's arguments are already threadgroup counts.
            indirect @ ComputeGrid::Indirect(_) => (indirect, 0),
        };
        let bind = &mut self.metal_bind;
        bind_pso(&mut bind.compute_owner, &mp, true, &mut bind.stages, &mut bind.depth_slots);
        let mut recycled = self.command_pool.computes.pop();
        let mut previous = recycled.as_mut().and_then(std::sync::Arc::get_mut);
        let mut args = StageArgs {
            top: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.top)),
            tables: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.tables)),
            guest_roots: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.guest_roots)),
            windows: crate::backend::metal_const_window::StageWindows::reuse(previous.as_deref_mut().map(|cmd| &mut cmd.const_windows)),
        };
        let mut heaps = HeapBindings {
            slots: reuse_vec(previous.as_deref_mut().and_then(|cmd| cmd.heap_slots.as_mut())),
            deferred: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.deferred_slots)),
            trace_uavs: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.trace_uavs)),
            ..Default::default()
        };
        let mut laps = crate::free_run::threads::record_laps();
        let exact =
            match self.metal_pack_stage(m, 2, cs, tr, &mp.top_level, limit, &mut heaps, &mut args) {
                Ok(packed) => packed,
                Err(why) => {
                    why.count();
                    return drop(why.reason());
                }
            };
        laps.lap(crate::free_run::threads::RecordLap::Pack);
        self.bind_metal_heaps(m, &mut heaps.views, &mut heaps.samplers);
        let ambient = {
            let layer = words.layer
                .map(|(slot, dword)| self.user_value(true, slot, RootType::Constants, dword));
            let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
            crate::backend::metal_ambient::AmbientDispatch::resolve(
                m, cs, &tr.used, heap,
                |slot| match self.roots_ref(true).get(usize::from(slot))? {
                    Root::Table(address) => Some(*address),
                    _ => None,
                },
                layer,
                matches!(grid, ComputeGrid::Indirect(_)),
            )
        };
        laps.lap(crate::free_run::threads::RecordLap::Bind);
        if exact { heaps.slots.extend_from_slice(&self.metal_bind.stages[2].borrow().exact_slots); }
        let depth_images = self.depth_image_slots(true, [tr], previous.map(|cmd| &mut cmd.depth_images));
        let indirect_writes = self.metal_indirect_writes(cs, tr, &mp.top_level);
        let slot_access = self.metal_slot_access(cs);
        let binding_slots = if exact { None } else { self.metal_binding_slots(cs, &heaps.twins) };
        let resolve_slots = self.metal_resolve_slots(cs, &heaps.twins);
        laps.lap(crate::free_run::threads::RecordLap::Meta);
        count(Drop::Ran);
        crate::backend::metal_plan_pso_depth_fast::pre_dedup_deferred_slots_gated(&mut heaps.deferred);
        if crate::backend::metal_state_contract::enabled() {
            if exact {
                self.note_state_contract(&cs.hash, &[], None, Some(&heaps.slots), &depth_images);
            } else {
                self.state_contract.compute_unexact();
            }
        }
        let census_info = if crate::backend::metal_deps_census::enabled() {
            use crate::backend::metal_deps_census::{CensusComputeInfo, UnexactClass};
            let head = crate::backend::metal_deps_census::head_u64(&cs.hash);
            if exact {
                self.deps_census.note_dispatch(head, None);
                None
            } else {
                let (reason, mut class, bindings) = self.metal_stage_unexact_info(true, cs, tr);
                let mut slots = Vec::new();
                if class == UnexactClass::T {
                    for (binding, is_write) in bindings {
                        if let Some(slot) = self.metal_binding_slot_for(true, self.heaps[0], binding) {
                            slots.push((slot, is_write));
                        } else {
                            class = UnexactClass::W;
                            slots.clear();
                            break;
                        }
                    }
                    if class == UnexactClass::T {
                        for &twin in &heaps.twins {
                            slots.push((twin, false));
                        }
                    }
                }
                self.deps_census.note_dispatch(head, Some((reason, class)));
                Some(Box::new(CensusComputeInfo { class, slots }))
            }
        } else {
            None
        };
        let rt_probe = crate::rt_gpu_probe::take(heaps.views.as_ref());
        let rt_uses = crate::rt_use_heaps::at_push(cs, &tr.host);
        let barrier_access = crate::backend::metal_barrier_access::tracking_enabled()
            .then(|| self.barrier_access.tag_op(self.metal.len() as u32));
        self.metal.push(MetalOp::Compute(store_command(recycled, crate::backend::metal::MetalCmd {
            pso: mp,
            heap: heaps.views,
            sampler_heap: heaps.samplers,
            deferred_slots: heaps.deferred,
            heap_slots: exact.then_some(heaps.slots),
            top: args.top,
            grid,
            tables: args.tables,
            shader: cs.clone(),
            ambient,
            depth_images,
            trace_uavs: heaps.trace_uavs,
            guest_roots: args.guest_roots,
            const_windows: args.windows,
            indirect_writes,
            slot_access,
            binding_slots,
            resolve_slots,
            rt_probe,
            rt_uses,
            barrier_access,
            census_info,
        })));
        laps.lap(crate::free_run::threads::RecordLap::Push);
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Resolves graphics/mesh pipeline + attachments + root arguments and pushes a `MetalOp::Draw`.
    #[cfg(windows)]
    fn metal_record_draw(
        &mut self,
        call: crate::backend::metal_render::MetalDrawCall,
        is_mesh: bool,
        index_start: Option<u32>,
    ) -> bool {
        if crate::free_run::unrecorded() {
            crate::free_run::note_null(1, 0);
            return true;
        }
        let Err(reason) = self.try_metal_record_draw(call, is_mesh, index_start) else { return true };
        use crate::backend::metal_telemetry::{self, DropKind};
        let (kind, stage) = if is_mesh { (DropKind::Mesh, "mesh") } else { (DropKind::Draw, "vertex") };
        let hash = crate::pipeline::metal_shader_hash(self.pipeline as This, stage);
        metal_telemetry::record(kind, hash, reason, 1);
        false
    }

    #[cfg(windows)]
    pub(crate) fn record_draw_raster(&self, has_attachment: bool) -> Result<crate::backend::metal_render_map::RecordedRaster, &'static str> {
        let viewport = self.viewports.first().map(|v| [
            f64::from(v.TopLeftX), f64::from(v.TopLeftY), f64::from(v.Width), f64::from(v.Height),
            f64::from(v.MinDepth), f64::from(v.MaxDepth),
        ]);
        let scissor = self.scissors.first().map(|r| {
            let x = r.left.max(0) as u64;
            let y = r.top.max(0) as u64;
            let w = r.right.saturating_sub(r.left.max(0)).max(0) as u64;
            let h = r.bottom.saturating_sub(r.top.max(0)).max(0) as u64;
            [x, y, w, h]
        });

        let grid = crate::backend::metal_render_map::DrawRaster::record(
            self.targets_set.then_some(self.target_handles.len()), self.depth_handle != 0,
            has_attachment, viewport, scissor,
        )?;
        Ok(crate::backend::metal_render_map::RecordedRaster { grid, viewport, scissor })
    }

    #[cfg(windows)]
    fn try_metal_record_draw(
        &mut self,
        call: crate::backend::metal_render::MetalDrawCall,
        is_mesh: bool,
        index_start: Option<u32>,
    ) -> Result<(), &'static str> {
        use crate::backend::metal::backend;
        use crate::backend::metal_render::{MetalDrawCmd, MetalOp};
        use victory_metal::{msc, sys};
        let _stage = crate::backend::metal_frame_profile::scope(crate::backend::metal_frame_profile::Stage::Record);
        let _ours = crate::free_run::threads::timed(crate::free_run::threads::Cat::Record);

        let m = backend().ok_or("Metal backend unavailable")?;
        let spec = crate::pipeline::metal_spec(self.pipeline as This).ok_or("Metal graphics pipeline unavailable")?;
        let input = spec.input.as_ref().ok_or("Metal graphics pipeline unavailable")?;
        // Resolve color targets and depth target first so PSO formats match the render pass.
        let mut recycled = self.command_pool.draws.pop();
        let mut previous = recycled.as_mut().and_then(std::sync::Arc::get_mut);
        let mut targets = reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.targets));
        let mut bound_colors = [0u32; 8];
        let mut twin_draw = false;
        for idx in 0..self.target_handles.len() {
            let view = self.bound_colors[idx];
            let target = view.and_then(|v| v.resolve(&self.metal_bind, m));
            if let (Some(format), Some(target)) = (bound_colors.get_mut(idx), &target) { *format = target.attachment_pixel().0; }
            if let (Some(view), Some(target)) = (view, &target) && view.named != 0 {
                let shader = || spec.shaders.iter().find(|s| s.stage == "pixel").map_or("-", |s| s.hash.as_str());
                let applied = target.format_view.is_some();
                note_twin_target(&target.texture, view.named, || crate::backend::metal_rtv_format::User::Draw(shader()), applied);
                twin_draw |= applied;
            }
            targets.push(target);
        }
        let depth_view = self.bound_depth;
        let depth = depth_view.and_then(|v| v.resolve(&self.metal_bind, m));
        let raster = self.record_draw_raster(depth.is_some() || targets.iter().any(Option::is_some))?;
        let bound_depth = depth.as_ref().map_or(0, |d| d.texture.pixel.0);
        let bound_stencil = depth
            .as_ref()
            .filter(|d| crate::backend::metal_render::has_stencil_fmt(d.texture.pixel))
            .map_or(0, |d| d.texture.pixel.0);
        self.bound_target_formats = Some(crate::backend::metal_graphics_variant::BoundTargetFormats {
            colors: bound_colors,
            depth: bound_depth,
            stencil: bound_stencil,
        });

        let wants_rect_geometry = !is_mesh && self.topology == RECTANGLES;
        // Under the title's sample mask a vertex and pixel draw of triangles takes its pipeline's
        // masked twin (`metal_set_sample_mask`); the title's pipeline draws every pixel until the
        // twin is made, or where it cannot be.
        let masked = self.pixel_mask.is_some()
            && !is_mesh
            && !wants_rect_geometry
            && spec.shaders.iter().any(|s| s.stage == "pixel");
        let epoch = crate::backend::metal_render::graphics_epoch();
        let graphics = &mut self.metal_bind.graphics;
        let current = self.metal_bind.last_graphics.filter(|&i| {
            let (key, generation, _) = &graphics[i];
            *generation == epoch && key.colors == bound_colors && key.depth == bound_depth
                && key.stencil == bound_stencil && key.rects == wants_rect_geometry && key.masked == masked
        });
        let mp = if let Some(i) = current {
            graphics[i].2.clone()
        } else {
            let key = GraphicsKey { pipeline: self.pipeline, strides: self.strides, colors: bound_colors, depth: bound_depth, stencil: bound_stencil, rects: wants_rect_geometry, masked };
            if let Some(i) = graphics.iter().position(|(old, generation, _)| *generation == epoch && *old == key) {
                self.metal_bind.last_graphics = Some(i);
                graphics[i].2.clone()
            } else {
                let request = |masked| m.graphics_pipeline(self.pipeline, &spec.shaders, input, &self.strides, &bound_colors, bound_depth, bound_stencil, wants_rect_geometry, masked);
                let twin = if masked { request(true).ok() } else { None };
                if masked && twin.is_some() {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| tracing::info!("Metal: a draw under the title's sample mask takes a pixel shader that discards the pixels it leaves out"));
                }
                // (the title's pipeline in the twin's place is not kept under the twin's key)
                let keep = !masked || twin.is_some();
                let mp = match twin {
                    Some(mp) => mp,
                    None => request(false).map_err(|error| error.drop_reason())?,
                };
                if keep && crate::backend::metal_render::graphics_epoch() == epoch {
                    graphics.retain(|(_, generation, _)| *generation == epoch);
                    if graphics.len() >= 8 { graphics.remove(0); }
                    self.metal_bind.last_graphics = Some(graphics.len());
                    graphics.push((key, epoch, mp.clone()));
                }
                mp
            }
        };
        if mp.mesh != is_mesh {
            return Err("pipeline stage does not match draw");
        }
        if mp.triangle_list_only && !crate::backend::metal_graphics_variant::supports_triangle_attribute_draw(self.topology) {
            return Err("per-vertex fragment attributes require triangle-list draws");
        }
        // A pipeline that leaves the bound depth-stencil untouched gets a twin
        // without its formats, built in the background, so a pass of only such
        // draws can drop the attachment. (A masked twin keeps its attachment.)
        if bound_depth != 0 && !masked && bound_colors.iter().any(|&format| format != 0)
            && mp.wants_depthless() && crate::backend::metal_render::omit_unused_ds()
        {
            m.request_depthless(&mp, self.pipeline, &spec.shaders, input, &self.strides, &bound_colors, wants_rect_geometry);
        }
        // The twins without the color slots a pass found unwritten (VICTORY_METAL_TBDR_TRIM_COLOR),
        // asked for at encode and built here, where the guest pipeline is known (a masked
        // pipeline's asks are refused: it keeps its attachments).
        if mp.trim_twins.pending() {
            m.request_trimmed(&mp, masked, self.pipeline, &spec.shaders, input, &self.strides, wants_rect_geometry);
        }
        if spec.depth_bounds {
            let stores = |t: &crate::pipeline::Translated| t.stores || t.image_stores;
            let draw = crate::backend::metal_depth_bounds::Draw {
                enabled: true,
                bounds: self.depth_bounds,
                has_depth: depth.is_some(),
                stores: stores(&mp.primary_translation) || mp.pixel_translation.as_deref().is_some_and(stores),
            };
            let pixel = crate::pipeline::metal_shader_hash(self.pipeline as This, "pixel");
            if crate::backend::metal_depth_bounds::filter(draw, pixel, input) {
                // Exact for empty bounds; partial ones only under the `skip` A/B.
                return Ok(());
            }
        }
        let geometry = mp.geometry.is_some();
        let primary_tr = mp.primary_translation.as_ref();
        let bind = &mut self.metal_bind;
        bind_pso(&mut bind.graphics_owner, &mp, false, &mut bind.stages, &mut bind.depth_slots);

        let mut heaps = HeapBindings {
            slots: reuse_vec(previous.as_deref_mut().and_then(|cmd| cmd.heap_slots.as_mut())),
            deferred: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.deferred_slots)),
            trace_uavs: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.trace_uavs)),
            ..Default::default()
        };
        let mut primary = StageArgs {
            top: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.primary_top)),
            tables: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.primary_tables)),
            guest_roots: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.primary_guest_roots)),
            windows: crate::backend::metal_const_window::StageWindows::reuse(previous.as_deref_mut().map(|cmd| &mut cmd.primary_windows)),
        };
        let mut pixel = StageArgs {
            top: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.pixel_top)),
            tables: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.pixel_tables)),
            guest_roots: reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.pixel_guest_roots)),
            windows: crate::backend::metal_const_window::StageWindows::reuse(previous.as_deref_mut().map(|cmd| &mut cmd.pixel_windows)),
        };
        let mut laps = crate::free_run::threads::record_laps();
        let primary_exact = self.metal_pack_stage(
            m, 0, &mp.primary_shader, primary_tr, &mp.primary_top, 0, &mut heaps, &mut primary,
        ).map_err(MetalPackDrop::reason)?;
        let pixel_exact = match (&mp.pixel_translation, &mp.pixel_top, &mp.pixel_shader) {
            (Some(tr), Some(top), Some(shader)) => self.metal_pack_stage(
                m, 1, shader, tr, top, 0, &mut heaps, &mut pixel,
            ).map_err(MetalPackDrop::reason)?,
            _ => true,
        };
        laps.lap(crate::free_run::threads::RecordLap::Pack);
        self.bind_metal_heaps(m, &mut heaps.views, &mut heaps.samplers);
        laps.lap(crate::free_run::threads::RecordLap::Bind);

        if crate::backend::metal_ui_draw_dump::active()
            && crate::backend::metal_ui_draw_dump::wants_frame(crate::queue::current_title_frame())
        {
            self.capture_ui_draw_dump(&mp, &targets, &raster, &call, index_start);
        }
        let prompt_override = if crate::backend::metal_prompt_replace::active() {
            self.try_prompt_replace(&mp, &targets, &raster, &call, index_start)
        } else {
            None
        };
        // Resolve hardware vertex buffers directly from zero-copy title memory,
        // expanding `RECTANGLES` (topology == 17, 3 verts -> 6 verts = 2 tris) on CPU.
        let mut vertex_buffers = reuse_vec(previous.as_deref_mut().map(|cmd| &mut cmd.vertex_buffers));
        let mut staged_vbs = previous.as_deref_mut().map(|cmd| std::mem::take(&mut cmd.staged_vbs)).unwrap_or_default();
        let mut staged_count = 0;
        let mut call = call;
        let expand_rects = !is_mesh && !geometry
            && self.topology == RECTANGLES
            && matches!(call, crate::backend::metal_render::MetalDrawCall::Draw { vertex_count, .. } if vertex_count >= 3);
        let geometry_vertices = if geometry {
            let mut entries = [msc::VertexBufferEntry::default(); msc::VERTEX_TABLE_SLOTS];
            for (slot, entry) in entries.iter_mut().enumerate() {
                if mp.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let view = self.vertex[slot];
                if view.address == 0 || view.size == 0 {
                    continue;
                }
                let (buffer, offset) = crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Vertex, false,
                    || self.metal_bind.window_hint(m, view.address, u64::from(view.size), Some(&self.metal_bind.vertex_windows[slot])))
                    .ok_or("geometry vertex buffer unavailable")?;
                *entry = msc::VertexBufferEntry { address: buffer.gpu_address + offset, length: view.size, stride: view.stride };
                vertex_buffers.push((msc::VERTEX_BUFFER_BIND_POINT + slot as u8, buffer, offset));
            }
            let bytes = msc::vertex_table_bytes(&entries);
            Some(if let Some(mut table) = previous.as_deref_mut().and_then(|cmd| cmd.geometry_vertices.take()) {
                *table = bytes;
                table
            } else { Box::new(bytes) })
        } else {
            None
        };
        if !geometry && !is_mesh && mp.vertex_slots != 0 {
            let mut expanded_ok = false;
            if let Some(mut repl) = prompt_override
                && let crate::backend::metal_render::MetalDrawCall::DrawIndexed {
                    instance_count,
                    base_instance,
                    ..
                } = call
            {
                for slot in 0..24u32 {
                    if (mp.vertex_slots & (1u32 << slot)) == 0 {
                        continue;
                    }
                    if slot == repl.vertex_slot {
                        if staged_count == staged_vbs.len() {
                            staged_vbs.push((0, Vec::new()));
                        }
                        let (binding, dst) = &mut staged_vbs[staged_count];
                        *binding = msc::VERTEX_BUFFER_BIND_POINT + slot as u8;
                        *dst = std::mem::take(&mut repl.vertices_bytes);
                        staged_count += 1;
                        continue;
                    }
                    let v = self.vertex[slot as usize];
                    if v.address == 0 || v.size == 0 {
                        continue;
                    }
                    if let Some((buf, off)) = crate::backend::metal_dual_name::at(
                        crate::backend::metal_dual_name::Site::Vertex,
                        false,
                        || {
                            self.metal_bind.window_hint(
                                m,
                                v.address,
                                u64::from(v.size),
                                Some(&self.metal_bind.vertex_windows[slot as usize]),
                            )
                        },
                    ) {
                        vertex_buffers.push((msc::VERTEX_BUFFER_BIND_POINT + slot as u8, buf, off));
                    } else {
                        crate::backend::metal_picture::count(
                            crate::backend::metal_picture::Count::VertexBufferUnbound,
                            1,
                        );
                    }
                }
                if staged_count != 0 {
                    call = crate::backend::metal_render::MetalDrawCall::DrawGenerated {
                        primitive_type: sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle,
                        indices: repl.indices,
                        instance_count,
                        base_vertex: 0,
                        base_instance,
                    };
                    expanded_ok = true;
                }
            }
            if !expanded_ok && expand_rects
                && let crate::backend::metal_render::MetalDrawCall::Draw { vertex_start, vertex_count, instance_count, base_instance, .. } = call
            {
                let rects = (vertex_count / 3) as usize;

                let mut ok = rects > 0;
                for slot in 0..24u32 {
                    if (mp.vertex_slots & (1u32 << slot)) == 0 {
                        continue;
                    }
                    let elems: smallvec::SmallVec<[(u32, u32); 16]> = mp
                        .rect_elements
                        .iter()
                        .filter(|&&(s, _, _)| s == slot)
                        .map(|&(_, off, fmt)| (off, fmt))
                        .collect();
                    let v = self.vertex[slot as usize];
                    if v.address == 0 || v.size == 0 {
                        continue;
                    }
                    if elems.is_empty() {
                        // Per-instance slot: bind normally.
                        if let Some((buf, off)) = crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Vertex, false,
                            || self.metal_bind.window_hint(m, v.address, u64::from(v.size), Some(&self.metal_bind.vertex_windows[slot as usize]))) {
                            vertex_buffers.push((msc::VERTEX_BUFFER_BIND_POINT + slot as u8, buf, off));
                        } else {
                            crate::backend::metal_picture::count(crate::backend::metal_picture::Count::VertexBufferUnbound, 1);
                        }
                        continue;
                    }
                    let stride = v.stride as usize;
                    let src_bytes = rects * 3 * stride;
                    let from = v.address + vertex_start * stride as u64;
                    if stride == 0 || !crate::texture::committed(from as *const u8, src_bytes) {
                        ok = false;
                        break;
                    }
                    if staged_count == staged_vbs.len() { staged_vbs.push((0, Vec::new())); }
                    let (binding, dst) = &mut staged_vbs[staged_count];
                    *binding = msc::VERTEX_BUFFER_BIND_POINT + slot as u8;
                    dst.resize(rects * 6 * stride, 0);
                    // SAFETY: verified committed title memory.
                    let src = unsafe { std::slice::from_raw_parts(from as *const u8, src_bytes) };
                    crate::primitive::expand_rects(src, dst, stride, &elems);
                    staged_count += 1;
                }
                if ok && staged_count != 0 {
                    call = crate::backend::metal_render::MetalDrawCall::Draw {
                        primitive_type: sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle,
                        vertex_start: 0,
                        vertex_count: (rects * 6) as u64,
                        instance_count,
                        base_instance,
                    };
                    expanded_ok = true;
                } else {
                    staged_count = 0;
                    vertex_buffers.clear();
                }
            }
            if !expanded_ok {
                for slot in 0..24u32 {
                    if (mp.vertex_slots & (1u32 << slot)) == 0 {
                        continue;
                    }
                    let v = self.vertex[slot as usize];
                    if v.address == 0 || v.size == 0 {
                        continue;
                    }
                    if let Some((buf, off)) = crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Vertex, false,
                            || self.metal_bind.window_hint(m, v.address, u64::from(v.size), Some(&self.metal_bind.vertex_windows[slot as usize]))) {
                        vertex_buffers.push((msc::VERTEX_BUFFER_BIND_POINT + slot as u8, buf, off));
                    } else {
                        crate::backend::metal_picture::count(crate::backend::metal_picture::Count::VertexBufferUnbound, 1);
                    }
                }
            }
        }

        staged_vbs.truncate(staged_count);
        // The vertex buffers are none of the laps.
        laps.skip();

        let depth_images = self.depth_image_slots(
            false, std::iter::once(primary_tr).chain(mp.pixel_translation.as_deref()), previous.map(|cmd| &mut cmd.depth_images),
        );
        let depth_write_scope = if depth_images.writes.is_none() {
            self.depth_write_scope.snapshot()
        } else {
            None
        };
        let cbv_write_queries = if depth_images.writes.is_none()
            && crate::backend::metal_depth_uav_scope::mode().enabled()
            && let Some(primary_static) = primary_tr.depth_images.writes.as_deref()
            && let Some(pixel_tr) = mp.pixel_translation.as_deref()
            && let Some(pixel_cbv) = pixel_tr.cbv_image_writes.as_deref()
        {
            let user_view_count = pixel_tr
                .host
                .user_data
                .iter()
                .any(|u| u.root == victory_shader::native::RootType::Other(victory_shader::emit::USER_VIEW_COUNT))
                .then(|| {
                    let h = self.heaps[0];
                    (h != 0 && !crate::descriptor::heap(h as This).samplers())
                        .then(|| crate::descriptor::heap(h as This).count())
                })
                .flatten();
            let heap_limit = crate::backend::metal_depth_uav_scope::effective_heap_limit(
                victory_shader::emit::view_heap_limit(),
                user_view_count,
            );
            Some(std::sync::Arc::new(
                crate::backend::metal_depth_uav_scope::DrawCbvWriteQueries::build(
                    primary_static,
                    pixel_cbv,
                    heap_limit,
                    |root, slot| self.user_value(false, slot, root, 0),
                ),
            ))
        } else {
            None
        };
        // Ray-off ambient light in skin's probe inputs before the frame's
        // first skin draw (`metal_ambient::SkinFill`).
        if let Some(ps_tr) = mp.pixel_translation.as_deref()
            && let Some(ps) = spec.shaders.iter().find(|s| s.stage == "pixel")
            && let Some(fill) = crate::backend::metal_ambient::SkinFill::resolve(
                m,
                ps,
                &ps_tr.used,
                |slot| match self.roots_ref(false).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => Some(table),
                    _ => None,
                },
                crate::backend::metal_render::recording_frame(),
            )
        {
            self.metal.push(MetalOp::SkinFill(std::sync::Arc::new(fill)));
        }
        if let Some(ps_tr) = mp.pixel_translation.as_deref()
            && let Some(ps) = spec.shaders.iter().find(|s| s.stage == "pixel")
            && crate::backend::metal_render::bink_trace_enabled()
        {
            self.metal_bink_constants(&ps.hash, &ps_tr.used);
        }
        if twin_draw {
            crate::backend::metal_rtv_format::count(crate::backend::metal_rtv_format::User::Draw(""));
        }
        let heap_slots = (primary_exact && pixel_exact).then(|| {
            heaps.slots.extend_from_slice(&self.metal_bind.stages[0].borrow().exact_slots);
            if mp.pixel_shader.is_some() { heaps.slots.extend_from_slice(&self.metal_bind.stages[1].borrow().exact_slots); }
            heaps.slots
        });
        if crate::backend::metal_state_contract::enabled() {
            let shader = spec.shaders.iter().find(|s| s.stage == "pixel").or_else(|| spec.shaders.first()).map_or("", |s| s.hash.as_str());
            // A pipeline that neither tests nor writes depth or stencil does not touch the bound
            // attachment (`VICTORY_METAL_OMIT_UNUSED_DS` drops it); one that only tests reads it.
            let (touched, writes) = mp.depth_stencil_touch();
            if depth.is_some() && !touched {
                self.state_contract.ds_untouched();
            }
            let depth_access = depth_view.filter(|_| touched).map(|view| view.read_only.depth || !writes);
            self.note_state_contract(shader, &targets, depth.as_ref().zip(depth_access), heap_slots.as_deref(), &depth_images);
        }
        let census_textures = crate::backend::metal_deps_census::enabled().then(|| {
            Box::new(self.collect_census_draw_textures(
                heap_slots.as_deref(),
                primary_exact,
                pixel_exact,
                &mp.primary_shader,
                primary_tr,
                mp.pixel_shader.as_ref(),
                mp.pixel_translation.as_deref(),
                &depth_images,
            ))
        });
        laps.lap(crate::free_run::threads::RecordLap::Meta);
        crate::backend::metal_plan_pso_depth_fast::pre_dedup_deferred_slots_gated(&mut heaps.deferred);
        self.metal.push(MetalOp::Draw(store_command(recycled, MetalDrawCmd {
            pso: mp,
            heap: heaps.views,
            sampler_heap: heaps.samplers,
            deferred_slots: heaps.deferred,
            heap_slots,
            primary_top: primary.top,
            primary_tables: primary.tables,
            pixel_top: pixel.top,
            pixel_tables: pixel.tables,
            targets,
            depth,
            dsv_read_only: depth_view.map_or_else(Default::default, |view| view.read_only),
            raster,
            blend_factor: self.blend,
            stencil_ref: self.stencil.map(|s| s as u8),
            vertex_buffers,
            staged_vbs,
            geometry_vertices,
            call,
            depth_images,
            depth_write_scope,
            cbv_write_queries,
            trace_uavs: heaps.trace_uavs,
            census_textures,
            primary_guest_roots: primary.guest_roots,
            pixel_guest_roots: pixel.guest_roots,
            primary_windows: primary.windows,
            pixel_windows: pixel.windows,
        })));
        laps.lap(crate::free_run::threads::RecordLap::Push);
        DRAWN.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// `VICTORY_METAL_UI_DRAW_DUMP` + `VICTORY_METAL_UI_DRAW_DUMP_FRAME`:
    /// snapshot candidate Plane 1 UI draw metadata and guest buffers (VB, IB, CBV)
    /// while the title memory is live; filtered to the exact Plane 1 on `PresentX`.
    #[cfg(windows)]
    fn capture_ui_draw_dump(
        &self,
        mp: &crate::backend::metal_render::MetalGraphics,
        targets: &[Option<crate::backend::metal_render::MetalTargetRef>],
        raster: &crate::backend::metal_render_map::RecordedRaster,
        call: &crate::backend::metal_render::MetalDrawCall,
        index_start: Option<u32>,
    ) {
        use crate::backend::metal_render::MetalDrawCall;
        use crate::backend::metal_render_map::d3d12_input_class;
        use crate::backend::metal_ui_draw_dump::{
            self as dump, CbvDump, DEFAULT_ROOT_CBV_BYTES, DrawDump, IndexBufferDump,
            IndirectInfo, MAX_CBV_DUMP_BYTES, MAX_INDEX_DUMP_BYTES, MAX_VERTEX_DUMP_BYTES,
            ReadStatus, TargetInfo, VertexBufferDump,
        };
        use crate::descriptor::View;

        let target_infos: Vec<TargetInfo> = targets
            .iter()
            .enumerate()
            .filter_map(|(slot, t)| {
                let t = t.as_ref()?;
                let guest_address = crate::resource::texture_memory(t.resource as This)
                    .map_or(0, |(addr, _)| addr as u64);
                Some(TargetInfo {
                    slot: slot as u32,
                    resource_key: t.resource,
                    guest_address,
                    width: t.texture.desc.width,
                    height: t.texture.desc.height,
                    dxgi_format: t.texture.desc.format,
                    level: t.level,
                    slice: t.slice,
                })
            })
            .collect();
        if !dump::is_plane1_candidate(&target_infos) {
            return;
        }

        // The title's first index: `Some` only for draws that read the bound index buffer.
        let start_index = index_start.unwrap_or(0);
        let mut budget = dump::remaining_budget();
        let read_guest = |addr: u64, out: &mut [u8]| -> bool {
            crate::bink_trace::read_memory(addr as usize, out)
        };

        let (
            draw_kind,
            vertex_count,
            index_count,
            instance_count,
            start_vertex,
            start_instance,
            base_vertex,
            mesh_grid,
            indirect,
            has_index_buf,
        ) = match call {
            MetalDrawCall::Draw {
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
                ..
            } => (
                "draw",
                *vertex_count,
                0,
                *instance_count,
                *vertex_start,
                *base_instance,
                0,
                None,
                None,
                false,
            ),
            MetalDrawCall::DrawIndexed {
                index_count,
                instance_count,
                base_vertex,
                base_instance,
                ..
            } => (
                "draw_indexed",
                0,
                *index_count,
                *instance_count,
                0,
                *base_instance,
                *base_vertex,
                None,
                None,
                true,
            ),
            MetalDrawCall::DrawGenerated {
                indices,
                instance_count,
                base_vertex,
                base_instance,
                ..
            } => {
                // A non-indexed console draw (fan, line loop, quads) generates
                // `first..first + count`: report that vertex range, not the
                // index buffer a previous indexed draw left bound.
                let (start_vertex, vertex_count) = match (index_start, indices.iter().min(), indices.iter().max()) {
                    (None, Some(&lo), Some(&hi)) => (u64::from(lo), u64::from(hi - lo) + 1),
                    _ => (0, 0),
                };
                (
                    "draw_generated",
                    vertex_count,
                    indices.len() as u64,
                    *instance_count,
                    start_vertex,
                    *base_instance,
                    *base_vertex,
                    None,
                    None,
                    index_start.is_some(),
                )
            }
            MetalDrawCall::DrawIndirect { args, .. } => (
                "draw_indirect",
                0,
                0,
                0,
                0,
                0,
                0,
                None,
                Some(IndirectInfo {
                    stride: u64::from(args.stride),
                    max_count: args.max_count,
                }),
                false,
            ),
            MetalDrawCall::DrawIndexedIndirect { args, .. } => (
                "draw_indexed_indirect",
                0,
                0,
                0,
                0,
                0,
                0,
                None,
                Some(IndirectInfo {
                    stride: u64::from(args.stride),
                    max_count: args.max_count,
                }),
                true,
            ),
            MetalDrawCall::DrawExpandedIndirect { expanded, args } => (
                "draw_expanded_indirect",
                0,
                expanded.indices.len() as u64,
                0,
                0,
                0,
                0,
                None,
                Some(IndirectInfo {
                    stride: u64::from(args.stride),
                    max_count: args.max_count,
                }),
                expanded.indexed,
            ),
            MetalDrawCall::DrawMesh { grid } => (
                "draw_mesh",
                0,
                0,
                0,
                0,
                0,
                0,
                Some(*grid),
                None,
                false,
            ),
            MetalDrawCall::DrawMeshIndirect { args } => (
                "draw_mesh_indirect",
                0,
                0,
                0,
                0,
                0,
                0,
                None,
                Some(IndirectInfo {
                    stride: u64::from(args.stride),
                    max_count: args.max_count,
                }),
                false,
            ),
        };

        // Index buffer (read first so oversized ring-buffer VBs can be sliced around min..=max).
        let mut indexed_bounds = None;
        let index_buffer = if has_index_buf {
            let v = self.index;
            let (format_name, element_bytes) = dump::index_format_info(v.format);
            let dump_offset_bytes = u64::from(start_index).saturating_mul(u64::from(element_bytes));
            let avail = u64::from(v.size).saturating_sub(dump_offset_bytes);
            let requested = if matches!(call, MetalDrawCall::DrawIndexed { .. }) && index_count > 0 {
                let drawn = index_count.saturating_mul(u64::from(element_bytes));
                if v.size > 0 { drawn.min(avail) } else { drawn }
            } else {
                avail
            }
            .min(usize::MAX as u64) as usize;
            let (data, status) = dump::read_bounded_bytes(
                v.address.saturating_add(dump_offset_bytes),
                requested,
                MAX_INDEX_DUMP_BYTES,
                budget,
                read_guest,
            );
            budget = budget.saturating_sub(data.len());
            indexed_bounds = dump::index_min_max(&data, element_bytes);
            Some(IndexBufferDump {
                guest_address: v.address,
                size_bytes: v.size,
                dxgi_format: v.format,
                format_name,
                element_bytes,
                dump_offset_bytes,
                requested_bytes: requested,
                read_bytes: data.len(),
                status,
                file: None,
                data,
            })
        } else {
            None
        };

        // Vertex buffers: capture all slots referenced by PSO vertex_slots or input layout.
        let mut slot_mask = mp.vertex_slots;
        for elem in &mp.inputs {
            if elem.input_slot < 24 {
                slot_mask |= 1u32 << elem.input_slot;
            }
        }
        let mut vertex_buffers = Vec::new();
        for slot in 0..24u32 {
            if slot_mask & (1u32 << slot) == 0 {
                continue;
            }
            let v = self.vertex[slot as usize];
            let elem = mp.inputs.iter().find(|e| e.input_slot == slot);
            let slot_class = elem.map_or("unknown", |e| dump::slot_class_name(e.slot_class));
            let is_instance =
                elem.is_some_and(|e| e.slot_class == d3d12_input_class::PER_INSTANCE_DATA);
            let step_rate = elem.map_or(0, |e| e.instance_step_rate);
            let (dump_offset_bytes, requested_bytes) = dump::vertex_dump_range(
                v.size,
                v.stride,
                is_instance,
                step_rate,
                start_vertex,
                vertex_count,
                start_instance,
                instance_count,
                base_vertex,
                indexed_bounds,
            );
            let (data, status) = dump::read_bounded_bytes(
                v.address.saturating_add(dump_offset_bytes),
                requested_bytes,
                MAX_VERTEX_DUMP_BYTES,
                budget,
                read_guest,
            );
            budget = budget.saturating_sub(data.len());
            vertex_buffers.push(VertexBufferDump {
                slot,
                guest_address: v.address,
                size_bytes: v.size,
                stride_bytes: v.stride,
                slot_class,
                dump_offset_bytes,
                requested_bytes,
                read_bytes: data.len(),
                status,
                file: None,
                data,
            });
        }

        // Bound CBVs for primary (VS/MS) and pixel (PS) stages.
        let roots = self.roots_ref(false);
        let mut cbvs = Vec::new();
        let stages: [(&'static str, Option<&[UsedResource]>); 2] = [
            (
                if mp.mesh { "mesh" } else { "vertex" },
                Some(mp.primary_translation.used.as_slice()),
            ),
            (
                "pixel",
                mp.pixel_translation.as_deref().map(|t| t.used.as_slice()),
            ),
        ];
        for (stage, used_opt) in stages {
            let Some(used) = used_opt else { continue };
            for u in used.iter().filter(|u| u.kind == ResourceType::Cbv) {
                let root_arg = roots.get(usize::from(u.slot));
                let (binding_kind, table_offset_dwords, guest_address, declared_size_bytes, requested_bytes, data, status) =
                    match (u.root, root_arg) {
                        (RootType::Descriptor, Some(&Root::View(va))) => {
                            let (data, status) = dump::read_bounded_bytes(
                                va,
                                DEFAULT_ROOT_CBV_BYTES,
                                MAX_CBV_DUMP_BYTES,
                                budget,
                                read_guest,
                            );
                            (
                                "root_cbv",
                                None,
                                va,
                                None,
                                DEFAULT_ROOT_CBV_BYTES,
                                data,
                                status,
                            )
                        }
                        (RootType::Constants, Some(Root::Constants(words))) => {
                            let bytes: Vec<u8> =
                                words.iter().flat_map(|w| w.to_le_bytes()).collect();
                            let len = bytes.len();
                            let (data, status) = if len == 0 {
                                (Vec::new(), ReadStatus::Empty)
                            } else if len > budget {
                                let take = budget;
                                (bytes[..take].to_vec(), ReadStatus::BudgetExceeded)
                            } else {
                                (bytes, ReadStatus::Ok)
                            };
                            (
                                "root_constants",
                                None,
                                0,
                                Some(len as u32),
                                len,
                                data,
                                status,
                            )
                        }
                        (RootType::Table, Some(&Root::Table(handle))) => {
                            let view = crate::descriptor::view(
                                handle + ((u64::from(u.table_offset_dwords) * 4) & !31),
                            );
                            match view {
                                Some(View::Constant(va, sz)) => {
                                    let req = sz as usize;
                                    let (data, status) = dump::read_bounded_bytes(
                                        va,
                                        req,
                                        MAX_CBV_DUMP_BYTES,
                                        budget,
                                        read_guest,
                                    );
                                    (
                                        "table_cbv",
                                        Some(u.table_offset_dwords),
                                        va,
                                        Some(sz),
                                        req,
                                        data,
                                        status,
                                    )
                                }
                                _ => (
                                    "table_cbv",
                                    Some(u.table_offset_dwords),
                                    0,
                                    None,
                                    0,
                                    Vec::new(),
                                    ReadStatus::Unmapped,
                                ),
                            }
                        }
                        _ => (
                            "unbound",
                            None,
                            0,
                            None,
                            0,
                            Vec::new(),
                            ReadStatus::Unmapped,
                        ),
                    };
                budget = budget.saturating_sub(data.len());
                cbvs.push(CbvDump {
                    stage,
                    binding_kind,
                    root_slot: u16::from(u.slot),
                    register_space: 0,
                    register_index: u.lower_bound,
                    table_offset_dwords,
                    guest_address,
                    declared_size_bytes,
                    requested_bytes,
                    read_bytes: data.len(),
                    status,
                    file: None,
                    data,
                });
            }
        }

        dump::stage_draw(DrawDump {
            vs_hash: mp.primary_shader.hash.clone(),
            ps_hash: mp.pixel_shader.as_ref().map(|s| s.hash.clone()),
            primary_stage: if mp.mesh { "mesh" } else { "vertex" },
            d3d_topology: self.topology,
            draw_kind,
            vertex_count,
            index_count,
            instance_count,
            start_vertex,
            start_index,
            start_instance,
            base_vertex_location: base_vertex,
            mesh_grid,
            indirect,
            viewport: raster.viewport,
            scissor: raster.scissor,
            targets: target_infos,
            input_layout: mp.inputs.clone(),
            vertex_buffers,
            index_buffer,
            cbvs,
        });
    }

    /// E8 Stage 5b: recognize Plane 1 vector UI `(disc, ring, glyph)` triples,
    /// emit deduplicated census logs when `VICTORY_INPUT_PROMPTS_CENSUS=1`, and
    /// build non-mutating replacement VB/IB slices when PlayStation or KeyboardMouse
    /// prompt replacement is active and a map entry matches.
    #[cfg(windows)]
    fn try_prompt_replace(
        &self,
        mp: &crate::backend::metal_render::MetalGraphics,
        targets: &[Option<crate::backend::metal_render::MetalTargetRef>],
        raster: &crate::backend::metal_render_map::RecordedRaster,
        call: &crate::backend::metal_render::MetalDrawCall,
        index_start: Option<u32>,
    ) -> Option<crate::backend::metal_prompt_replace::PromptDrawOverride> {
        use crate::backend::metal_prompt_replace::{
            self as pr, D3D_TOPOLOGY_TRIANGLELIST, DXGI_FORMAT_R16_UINT, MAX_CBV_READ_BYTES,
            SHAPE_ENTRY_BYTES, UI_VERTEX_STRIDE, UiVertex, ViewportRect,
        };
        use crate::backend::metal_render::MetalDrawCall;
        use crate::backend::metal_ui_draw_dump::{
            self as dump, MAX_INDEX_DUMP_BYTES, MAX_VERTEX_DUMP_BYTES, TargetInfo,
        };
        use crate::descriptor::View;

        if mp.mesh
            || mp.geometry.is_some()
            || self.topology != D3D_TOPOLOGY_TRIANGLELIST
            || self.index.format != DXGI_FORMAT_R16_UINT
        {
            return None;
        }
        let MetalDrawCall::DrawIndexed {
            index_count,
            instance_count: 1,
            base_vertex,
            ..
        } = *call
        else {
            return None;
        };
        if index_count < 9 || index_count % 3 != 0 {
            return None;
        }

        let strides: [u32; 24] = std::array::from_fn(|i| self.vertex[i].stride);
        let vertex_slot = pr::find_ui_vector_vertex_slot(&mp.inputs, &strides)?;

        let target_infos: Vec<TargetInfo> = targets
            .iter()
            .enumerate()
            .filter_map(|(slot, t)| {
                let t = t.as_ref()?;
                let guest_address = crate::resource::texture_memory(t.resource as This)
                    .map_or(0, |(addr, _)| addr as u64);
                Some(TargetInfo {
                    slot: slot as u32,
                    resource_key: t.resource,
                    guest_address,
                    width: t.texture.desc.width,
                    height: t.texture.desc.height,
                    dxgi_format: t.texture.desc.format,
                    level: t.level,
                    slice: t.slice,
                })
            })
            .collect();
        if !pr::is_plane1_candidate(&target_infos) {
            return None;
        }

        let viewport = match raster.viewport {
            Some([x, y, w, h, _, _]) if w > 0.0 && h > 0.0 => ViewportRect {
                x: x as f32,
                y: y as f32,
                width: w as f32,
                height: h as f32,
            },
            _ => {
                let t0 = target_infos.first()?;
                if t0.width == 0 || t0.height == 0 {
                    return None;
                }
                ViewportRect {
                    x: 0.0,
                    y: 0.0,
                    width: t0.width as f32,
                    height: t0.height as f32,
                }
            }
        };

        let read_guest = |addr: u64, out: &mut [u8]| -> bool {
            crate::bink_trace::read_memory(addr as usize, out)
        };

        // Read vertex `b0` CBV holding 64-byte per-shape entries.
        let roots = self.roots_ref(false);
        let cbv_u = mp
            .primary_translation
            .used
            .iter()
            .find(|u| u.kind == ResourceType::Cbv && u.lower_bound == 0)?;
        let cbv_b0 = match (cbv_u.root, roots.get(usize::from(cbv_u.slot))) {
            (RootType::Descriptor, Some(&Root::View(va))) => {
                dump::read_bounded_bytes(
                    va,
                    MAX_CBV_READ_BYTES,
                    MAX_CBV_READ_BYTES,
                    MAX_CBV_READ_BYTES,
                    read_guest,
                )
                .0
            }
            (RootType::Table, Some(&Root::Table(handle))) => {
                let view = crate::descriptor::view(
                    handle + ((u64::from(cbv_u.table_offset_dwords) * 4) & !31),
                );
                match view {
                    Some(View::Constant(va, sz)) => {
                        let req = (sz as usize).min(MAX_CBV_READ_BYTES);
                        dump::read_bounded_bytes(
                            va,
                            req,
                            MAX_CBV_READ_BYTES,
                            MAX_CBV_READ_BYTES,
                            read_guest,
                        )
                        .0
                    }
                    _ => return None,
                }
            }
            (RootType::Constants, Some(Root::Constants(words))) => {
                words.iter().flat_map(|w| w.to_le_bytes()).collect()
            }
            _ => return None,
        };
        if cbv_b0.len() < SHAPE_ENTRY_BYTES * 3 {
            return None;
        }

        // Read `R16_UINT` index buffer slice for this draw.
        let start_index = index_start.unwrap_or(0);
        let ib_view = self.index;
        let ib_off = u64::from(start_index).saturating_mul(2);
        let ib_bytes_needed = usize::try_from(index_count.saturating_mul(2)).ok()?;
        if ib_bytes_needed == 0 || ib_bytes_needed > MAX_INDEX_DUMP_BYTES {
            return None;
        }
        let (ib_data, _) = dump::read_bounded_bytes(
            ib_view.address.saturating_add(ib_off),
            ib_bytes_needed,
            MAX_INDEX_DUMP_BYTES,
            MAX_INDEX_DUMP_BYTES,
            read_guest,
        );
        if ib_data.len() != ib_bytes_needed {
            return None;
        }
        let mut raw_indices = Vec::with_capacity(index_count as usize);
        let mut min_idx = u16::MAX;
        let mut max_idx = 0u16;
        for chunk in ib_data.chunks_exact(2) {
            let idx = u16::from_le_bytes([chunk[0], chunk[1]]);
            min_idx = min_idx.min(idx);
            max_idx = max_idx.max(idx);
            raw_indices.push(idx);
        }

        let first_vert_i64 = i64::from(min_idx) + i64::from(base_vertex);
        if first_vert_i64 < 0 {
            return None;
        }
        let first_vert = first_vert_i64 as u64;
        let vert_count = usize::from(max_idx - min_idx) + 1;
        let vb_bytes_needed = vert_count.checked_mul(UI_VERTEX_STRIDE as usize)?;
        if vb_bytes_needed > MAX_VERTEX_DUMP_BYTES {
            return None;
        }
        let vb_view = self.vertex[vertex_slot as usize];
        let vb_off = first_vert.saturating_mul(u64::from(UI_VERTEX_STRIDE));
        let (vb_data, _) = dump::read_bounded_bytes(
            vb_view.address.saturating_add(vb_off),
            vb_bytes_needed,
            MAX_VERTEX_DUMP_BYTES,
            MAX_VERTEX_DUMP_BYTES,
            read_guest,
        );
        if vb_data.len() != vb_bytes_needed {
            return None;
        }

        let mut vertices = Vec::with_capacity(vert_count);
        for chunk in vb_data.chunks_exact(UI_VERTEX_STRIDE as usize) {
            vertices.push(UiVertex::from_le_bytes(chunk)?);
        }
        for idx in &mut raw_indices {
            *idx -= min_idx;
        }

        let triples = pr::recognize_prompt_triples(&vertices, &raw_indices, &cbv_b0, viewport);
        if triples.is_empty() {
            return None;
        }

        if pr::census_active() {
            pr::record_census(&triples);
        }

        let family = pr::replacement_family()?;
        let map = pr::prompt_map();
        pr::build_replaced_draw_buffers(vertex_slot, &vertices, &raw_indices, &triples, family, map)
    }

    /// `VICTORY_METAL_BINK_TRACE=1`: for the first draws of the SDR Bink
    /// pixel shaders, what their optional 3D LUT stage depends on: b3's
    /// flag at 0x70, its YUV matrix rows and luma floor, and the view bound
    /// at t10. b3 is read when the draw is recorded, not when the GPU runs
    /// it. Logs only; nothing it reads is made or changed.
    #[cfg(windows)]
    fn metal_bink_constants(&self, shader: &str, used: &[UsedResource]) {
        use crate::backend::metal_render::{BinkConstants, three_d_frame_count};
        use crate::descriptor::View;
        // PS_BinkNoAlpha, PS_Bink.
        const SDR: [&str; 2] = ["3bfe730f7e24ee1a", "e85aaf54ee791f05"];
        const DRAWS: u32 = 24;
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if !SDR.contains(&shader) || LOGGED.fetch_add(1, Ordering::Relaxed) >= DRAWS {
            return;
        }
        let roots = self.roots_ref(false);
        let root = |u: &UsedResource| roots.get(usize::from(u.slot));
        // A table range's descriptor: the table's first plus the range's
        // offset (32-byte descriptors).
        let table_view = |u: &UsedResource| match root(u) {
            Some(&Root::Table(handle)) => crate::descriptor::view(handle + ((u64::from(u.table_offset_dwords) * 4) & !31)),
            _ => None,
        };
        let read = |address: u64| {
            let mut bytes = vec![0; BinkConstants::BYTES];
            crate::bink_trace::read_memory(address as usize, &mut bytes).then_some(bytes)
        };
        let cb = used.iter().find(|u| u.kind == ResourceType::Cbv && u.lower_bound == 3);
        let (cb_source, cb_address, bytes) = match cb.map(|u| (u.root, root(u))) {
            None => ("not read by the translation", 0, None),
            Some((RootType::Descriptor, Some(&Root::View(va)))) => ("root view", va, read(va)),
            Some((RootType::Constants, Some(Root::Constants(words)))) => {
                ("root constants", 0, Some(words.iter().flat_map(|w| w.to_le_bytes()).collect()))
            }
            Some((RootType::Table, _)) => match cb.and_then(table_view) {
                Some(View::Constant(va, _)) => ("table", va, read(va)),
                _ => ("table without a constant view", 0, None),
            },
            Some(_) => ("root argument not set", 0, None),
        };
        let constants = bytes.as_deref().map(BinkConstants::decode);
        let lut = used.iter().find(|u| u.kind == ResourceType::Srv && u.lower_bound == 10);
        let lut_view = lut.and_then(table_view);
        let (resource, view_format) = match &lut_view {
            Some(View::Shader(r, words)) => (Some(*r), words.map_or(0, |w| w[0])),
            Some(View::Placed(false, desc, words)) => (
                crate::resource::existing_placed_texture(crate::backend::metal_views::placed_address(words), desc)
                    .map(|r| r as usize),
                words[0],
            ),
            _ => (None, 0),
        };
        let lut_desc = resource.and_then(|r| crate::resource::texture_memory(r as This)).map(|(_, d)| d);
        let frame_3d = three_d_frame_count();
        tracing::info!(
            frame_3d = %if frame_3d == 0 { String::from("pre-3D") } else { frame_3d.to_string() },
            shader, cb_source, cb_address = format_args!("{cb_address:#x}"),
            lut_flag = ?constants.map(|c| c.lut_flag),
            y_floor = ?constants.map(|c| c.y_floor),
            rows = ?constants.map(|c| c.rows),
            unread_rows = ?constants.map(|c| c.unread),
            t10_read = lut.is_some(),
            t10_view = ?lut_view.as_ref().map(|v| match v {
                View::Shader(..) => "shader",
                View::Placed(..) => "placed",
                View::Constant(..) => "constant",
                View::Unordered(..) => "unordered",
                View::Sampler(_) | View::ConsoleSampler(_) => "sampler",
            }),
            t10_resource = ?resource,
            t10_view_format = view_format,
            t10_format = ?lut_desc.map(|d| d.format),
            t10_dimension = ?lut_desc.map(|d| d.dimension),
            t10_size = ?lut_desc.map(|d| [d.width, u64::from(d.height), u64::from(d.depth_or_array_size)]),
            t10_mips = ?lut_desc.map(|d| d.mip_levels),
            "Metal Bink constants and LUT (b3 read at record)"
        );
    }

    // Check the bound guest topology before console primitive expansion or
    // indirect argument rewriting can turn it into a Metal triangle draw.
    #[cfg(windows)]
    fn metal_draw_topology_supported(&self) -> bool {
        if crate::backend::metal_graphics_variant::supports_triangle_attribute_draw(self.topology) {
            return true;
        }
        let needs_triangle_list = crate::pipeline::metal_spec(self.pipeline as This)
            .is_some_and(|spec| spec.requires_triangle_list());
        if needs_triangle_list {
            use crate::backend::metal_telemetry::{self, DropKind};
            let hash = crate::pipeline::metal_shader_hash(self.pipeline as This, "vertex");
            metal_telemetry::record(DropKind::Draw, hash, "per-vertex fragment attributes require triangle-list draws", 1);
        }
        !needs_triangle_list
    }

    #[cfg(windows)]
    pub(crate) fn metal_draw(&mut self, vertices: u32, instances: u32, first: u32, first_instance: u32) {
        use crate::backend::metal_render::{MetalDrawCall, map_primitive_type};
        if vertices == 0 || instances == 0 {
            return;
        }
        if !self.metal_draw_topology_supported() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if let Some(expansion) = crate::primitive::ListExpansion::from_topology(self.topology) {
            if !self.metal_draw_console(expansion, vertices, instances, first, None, first_instance) {
                DROPPED.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        let call = MetalDrawCall::Draw {
            primitive_type: map_primitive_type(self.topology),
            vertex_start: u64::from(first),
            vertex_count: u64::from(vertices),
            instance_count: instances,
            base_instance: first_instance,
        };
        if !self.metal_record_draw(call, false, None) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(windows)]
    pub(crate) fn metal_draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        use crate::backend::metal::backend;
        use crate::backend::metal_render::{MetalDrawCall, map_primitive_type};
        use victory_metal::sys;
        if indices == 0 || instances == 0 || self.index.address == 0 || !self.metal_draw_topology_supported() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if let Some(expansion) = crate::primitive::ListExpansion::from_topology(self.topology) {
            if !self.metal_draw_console(expansion, indices, instances, first, Some(base), first_instance) {
                DROPPED.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        let Some(m) = backend() else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        };
        // DXGI_FORMAT_R16_UINT = 57, DXGI_FORMAT_R32_UINT = 42.
        let (index_type, elem_bytes) = if self.index.format == 57 {
            (sys::WMTIndexType::WMTIndexTypeUInt16, 2u64)
        } else {
            (sys::WMTIndexType::WMTIndexTypeUInt32, 4u64)
        };
        if self.topology == RECTANGLES
            && u64::from(first) + u64::from(indices) > u64::from(self.index.size) / elem_bytes
        {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let byte_off = u64::from(first) * elem_bytes;
        let need = u64::from(indices) * elem_bytes;
        let Some((ibuf, ioff)) = crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Index, false,
            || self.metal_bind.window_hint(m, self.index.address + byte_off, need.max(4), Some(&self.metal_bind.index_window))) else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::backend::metal_direct_indirect::note_drop(crate::backend::metal_direct_indirect::DropSite::Recording);
            return;
        };
        let call = MetalDrawCall::DrawIndexed {
            primitive_type: map_primitive_type(self.topology),
            index_type,
            index_count: u64::from(indices),
            index_buffer: ibuf,
            index_buffer_offset: ioff,
            instance_count: instances,
            base_vertex: base,
            base_instance: first_instance,
        };
        if !self.metal_record_draw(call, false, Some(first)) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(windows)]
    fn metal_draw_console(
        &mut self,
        expansion: crate::primitive::ListExpansion,
        count: u32,
        instances: u32,
        first: u32,
        indexed_base: Option<i32>,
        first_instance: u32,
    ) -> bool {
        use crate::backend::metal_render::{MetalDrawCall, map_primitive_type};
        use crate::primitive::TitleIndices;

        let Some(index_count) = expansion.index_count(count) else { return false };
        if index_count == 0 {
            return true;
        }
        let mut indices = self.command_pool.indices.pop().unwrap_or_default();
        if indices.try_reserve_exact(index_count as usize).is_err() {
            return false;
        }
        if indexed_base.is_some() {
            let v = self.index;
            let Some(source) = TitleIndices::new(v.address, v.size, v.format, first, count).and_then(|view| view.read()) else {
                return false;
            };
            expansion.emit(count, source, |i| indices.push(i));
        } else {
            if first.checked_add(count - 1).is_none() {
                return false;
            }
            expansion.emit(count, |i| first + i, |i| indices.push(i));
        }
        self.metal_record_draw(MetalDrawCall::DrawGenerated {
            primitive_type: map_primitive_type(expansion.host_topology()),
            indices,
            instance_count: instances,
            base_vertex: indexed_base.unwrap_or(0),
            base_instance: first_instance,
        }, false, indexed_base.map(|_| first))
    }

    #[cfg(windows)]
    pub(crate) fn metal_dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        use crate::backend::metal_render::MetalDrawCall;
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        let call = MetalDrawCall::DrawMesh { grid: [u64::from(x), u64::from(y), u64::from(z)] };
        if !self.metal_record_draw(call, true, None) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(windows)]
    pub(crate) fn metal_execute_indirect(
        &mut self,
        plan: crate::backend::metal_submit_plan::IndirectPlan,
        arguments: u64,
        count: Option<u64>,
        round: u64,
        args_memory: crate::resource::BufferMemoryKind,
        count_memory: crate::resource::BufferMemoryKind,
    ) -> bool {
        use crate::backend::metal::{ComputeGrid, backend};
        use crate::backend::metal_render::{MetalDrawCall, MetalIndirectArgs, map_primitive_type};
        use crate::backend::metal_submit_plan::{IndirectCommand, IndirectPlan};
        use victory_metal::sys;
        if !arguments.is_multiple_of(4) || arguments.checked_add(plan.bytes).is_none() {
            return false;
        }
        let Some(m) = backend() else {
            crate::backend::metal_telemetry::unimplemented("ExecuteIndirect", "Metal backend unavailable");
            return false;
        };
        let IndirectPlan { command, stride, max_count, bytes } = plan;
        let args = {
            let Some((buffer, offset)) = crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Args, false,
                || self.metal_bind.window(m, arguments, bytes)) else {
                // The arguments go unwritten and unread: what reads them next may see stale ones.
                // The caller notes the drop once (`list::execute_indirect`, `DispatchMeshX`'s telemetry).
                return false;
            };
            let count = if let Some(address) = count {
                let Some(window) = crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Args, false,
                    || self.metal_bind.window(m, address, 4)) else {
                    // Noted once by the caller, as above.
                    return false;
                };
                Some(window)
            } else {
                None
            };
            MetalIndirectArgs {
                buffer,
                offset,
                stride,
                max_count,
                count,
                stale: false,
                round,
                args_memory,
                count_memory,
            }
        };
        match command {
            IndirectCommand::Dispatch => return self.metal_record_dispatch(ComputeGrid::Indirect(args), 0),
            IndirectCommand::Mesh => return self.metal_record_draw(MetalDrawCall::DrawMeshIndirect { args }, true, None),
            IndirectCommand::Draw | IndirectCommand::DrawIndexed => {}
        }
        if !self.metal_draw_topology_supported() {
            return false;
        }
        let indexed = command == IndirectCommand::DrawIndexed;
        let expansion = crate::primitive::ListExpansion::from_topology(self.topology);
        crate::primitive::note_indirect_topology(self.topology, expansion);
        if let Some(expansion) = expansion.filter(|e| e.indirect_unit().is_some()) {
            match self.metal_execute_expanded(expansion, indexed, &args) {
                Some(ran) => return ran,
                None => crate::primitive::note_expanded_refused(),
            }
        }
        let translate = self.topology == RECTANGLES || args.count.is_some();
        let index = if indexed {
            let (index_type, width) = if self.index.format == 57 {
                (sys::WMTIndexType::WMTIndexTypeUInt16, 2)
            } else {
                (sys::WMTIndexType::WMTIndexTypeUInt32, 4)
            };
            if self.index.address == 0 || self.index.size < width {
                return false;
            }
            // Release the chunk lock before recording resolves shader root views.
            let buffer = crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Index, false,
                || self.metal_bind.window_hint(m, self.index.address, u64::from(self.index.size), Some(&self.metal_bind.index_window)));
            let Some((buffer, offset)) = buffer else { return false };
            Some((index_type, buffer, offset, self.index.size / width))
        } else {
            None
        };
        let primitive_type = map_primitive_type(self.topology);
        let (commands, records) = if translate { (1, max_count) } else { (max_count, 1) };
        let mut any = false;
        for record in 0..commands {
            let args = MetalIndirectArgs {
                offset: args.offset + u64::from(record) * u64::from(stride),
                max_count: records,
                ..args.clone()
            };
            let call = match &index {
                Some((index_type, index_buffer, index_buffer_offset, index_capacity)) => MetalDrawCall::DrawIndexedIndirect {
                    primitive_type, index_type: *index_type, index_buffer: index_buffer.clone(),
                    index_buffer_offset: *index_buffer_offset, index_capacity: *index_capacity, args,
                },
                None => MetalDrawCall::DrawIndirect { primitive_type, args },
            };
            any |= self.metal_record_draw(call, false, None);
        }
        any
    }

    /// An indirect quad list or quad strip: Metal has neither, and drawn as
    /// triangles a quad loses half its area. The index view (or vertices 0,
    /// 1, 2, ...) is expanded here from its start, as a direct draw's is,
    /// and the GPU points each record into that list
    /// (`IndirectKind::Expanded`). The indices are read when recorded, as
    /// for direct console draws. `None`: a view too large or unreadable,
    /// left to the triangle draw.
    #[cfg(windows)]
    fn metal_execute_expanded(
        &mut self,
        expansion: crate::primitive::ListExpansion,
        indexed: bool,
        args: &crate::backend::metal_render::MetalIndirectArgs,
    ) -> Option<bool> {
        use crate::backend::metal_render::{ExpandedIndirect, MetalDrawCall};
        use crate::primitive::{ExpandedList, ListExpansion, TitleIndices};
        let v = self.index;
        let list = if indexed {
            ExpandedList::of_view(expansion, v.size / if v.format == 57 { 2 } else { 4 })?
        } else {
            ExpandedList::of_vertices(expansion, self.vertex.iter().map(|v| (v.size, v.stride)))?
        };
        let read = if indexed {
            Some(TitleIndices::new(v.address, v.size, v.format, 0, list.source)?.read()?)
        } else {
            None
        };
        let mut indices = self.command_pool.indices.pop().unwrap_or_default();
        indices.clear();
        indices.try_reserve_exact(list.indices as usize).ok()?;
        match read {
            Some(read) => expansion.emit(list.source, read, |i| indices.push(i)),
            None => expansion.emit(list.source, |i| i, |i| indices.push(i)),
        }
        let expanded = ExpandedIndirect { indices, strip: expansion == ListExpansion::QuadStrip, indexed };
        Some(self.metal_record_draw(MetalDrawCall::DrawExpandedIndirect { expanded, args: args.clone() }, false, None))
    }

    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        text
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x, 1, 1) };
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if let Some(view) = host.mirror(index, handle, true) {
            readable(list, u.kind, &view);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    ///
    /// `half`: the table descriptors the shader moves sixteen bits a channel
    /// through as unsigned integers (`HostShader::half_views`). A table with
    /// a 16-bit float or signed buffer view at one of them is made afresh as
    /// well, with that view in the unsigned format of the same layout
    /// (`backend::metal_views::half_view`; the shader's
    /// `USER_HALF_TWIN` word is 0 here): the title's own slot keeps the
    /// title's format for the shaders that read it as floats.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        half: &[(u8, u32)],
        compute: bool,
    ) -> Vec<(u8, u32)> {
        use crate::backend::metal_views::{half_inexact, half_view};
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        let mut fresh: Vec<u8> = used
            .iter()
            .filter(tables)
            .filter(|u| u.kind == ResourceType::Cbv)
            .map(|u| u.slot)
            .collect();
        // The view shown in place of the title's at dword `at` of the table
        // in root parameter `slot`, if the shader moves halves there and the
        // title's view is a 16-bit float or signed buffer view.
        let halved = |state: &Self, slot: u8, at: u32| -> Option<View> {
            if !half.contains(&(slot, at)) {
                return None;
            }
            let Some(&Root::Table(table)) = state.roots_ref(compute).get(usize::from(slot)) else {
                return None;
            };
            half_view(&crate::descriptor::view(table + u64::from(at) * 4)?)
        };
        for &(slot, at) in half {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let Some(view) = crate::descriptor::view(table + u64::from(at) * 4) else {
                continue;
            };
            if half_view(&view).is_some() {
                if !fresh.contains(&slot) {
                    fresh.push(slot);
                }
            } else if let Some(format) = half_inexact(&view) {
                once!(
                    format,
                    "a shader moves a buffer's 16-bit channels as integers through a view whose values the console converts: they are read and written unconverted"
                );
            }
        }
        // Tables reaching past a host heap smaller than the title's (the
        // host's limit, 1,000,000 views on NVIDIA) are made afresh too: the
        // title's slots there have no host slot of their own.
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                fresh.push(u.slot);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        for u in used.iter().filter(tables) {
            if !fresh.contains(&u.slot) {
                self.table_entry(list, u, compute);
            }
        }
        let mut made = Vec::new();
        for slot in fresh {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries: Vec<&UsedResource> = used
                .iter()
                .filter(tables)
                .filter(|u| u.slot == slot)
                .collect();
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Vec<u32> = indexed
                .iter()
                .filter(|index| index.table_slot == slot)
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            // The descriptors the shader moves halves through are made too,
            // and the table reaches them: they may lie past the range starts
            // the entries give (a range of several views names only its
            // first; review on fxceless #927).
            selected.extend(half.iter().filter(|&&(s, _)| s == slot).map(|&(_, at)| at / 8));
            selected.sort_unstable();
            selected.dedup();
            let n = entries
                .iter()
                .map(|u| u.table_offset_dwords / 8)
                .chain(selected.last().copied())
                .max()
                .unwrap_or(0)
                + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words).
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { (at as *const [u32; 3]).read_unaligned() }.hash(&mut h);
                    // (Another table than the same slots made for a shader
                    // that reads them in the title's formats.)
                    if half.contains(&(slot, k * 8)) {
                        (u32::MAX, slot, k).hash(&mut h);
                    }
                }
                (table, n, h.finish())
            };
            if let Some(&first) = self.fresh_tables.get(&key) {
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u.kind, &view);
                    }
                }
                for k in selected {
                    if entries.iter().any(|u| u.table_offset_dwords / 8 == k) {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic(n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, first);
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, host.id(), first, n));
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let used = entries.iter().find(|u| u.table_offset_dwords / 8 == k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        let Some((gpu, to)) = list.scratch(u64::from(size)) else {
                            host.make_null(index);
                            continue;
                        };
                        list.defer_fill(to, address as *const u8, size as usize);
                        host.constant_at(index, gpu, size);
                    }
                    Some(view) => {
                        match halved(self, slot, k * 8) {
                            Some(shown) => host.make_at(index, &shown),
                            None => host.make_at(index, &view),
                        }
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable(list, kind, &view);
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror(title + k, table + u64::from(k) * 32, true);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let expansion = crate::primitive::ListExpansion::from_topology(self.topology);
        let ran = ready
            && (!rects || self.rectangles(list, vertices, first))
            && expansion.is_none_or(|expansion| {
                self.host_draw_console(list, expansion, vertices, instances, first, None, first_instance)
            });
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            if expansion.is_none() {
                // SAFETY: an open list with everything set.
                unsafe {
                    list.list.DrawInstanced(count, instances, from, first_instance);
                }
            }
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn host_draw_console(
        &self,
        list: &HostList,
        expansion: crate::primitive::ListExpansion,
        count: u32,
        instances: u32,
        first: u32,
        indexed_base: Option<i32>,
        first_instance: u32,
    ) -> bool {
        use crate::primitive::TitleIndices;

        let Some(index_count) = expansion.index_count(count) else { return false };
        if index_count == 0 || instances == 0 {
            return true;
        }
        let source = if indexed_base.is_some() {
            let v = self.index;
            let Some(source) = TitleIndices::new(v.address, v.size, v.format, first, count) else { return false };
            Some(source)
        } else {
            if first.checked_add(count - 1).is_none() {
                return false;
            }
            None
        };
        let size = index_count * 4;
        let Some((gpu, ptr)) = list.scratch(u64::from(size)) else { return false };
        let address = ptr as usize;
        let fill = move |vertex: &dyn Fn(u32) -> u32| {
            let mut out = address as *mut u32;
            expansion.emit(count, vertex, |index| {
                // SAFETY: emit writes exactly index_count words into the list's scratch.
                unsafe {
                    out.write(index);
                    out = out.add(1);
                }
            });
        };
        if let Some(source) = source {
            list.defer_host(move || {
                if let Some(vertex) = source.read() {
                    fill(&vertex);
                } else {
                    // SAFETY: unreadable title indices produce degenerate primitives in scratch.
                    unsafe { (address as *mut u32).write_bytes(0, index_count as usize) };
                }
            });
        } else {
            fill(&|i| first + i);
        }
        let view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: gpu,
            SizeInBytes: size,
            Format: DXGI_FORMAT_R32_UINT,
        };
        // SAFETY: prepare bound the draw state and the list retains the index upload.
        unsafe {
            list.list.IASetIndexBuffer(Some(&view));
            list.list.DrawIndexedInstanced(index_count, instances, 0, indexed_base.unwrap_or(0), first_instance);
        }
        true
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading_range(from, n * 3 * stride);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let expansion = crate::primitive::ListExpansion::from_topology(self.topology);
        let ran = !lost
            && self.prepare(list, expansion.is_none())
            && expansion.is_none_or(|expansion| {
                self.host_draw_console(list, expansion, indices, instances, first, Some(base), first_instance)
            });
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            if expansion.is_none() {
                // SAFETY: an open list with everything set.
                unsafe {
                    list.list.DrawIndexedInstanced(indices, instances, first, base, first_instance);
                }
            }
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        if max == 0 {
            return true;
        }
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max);
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        // A dispatch that may have more groups than the host runs in one
        // dimension, by a program that takes the number of its first group.
        let parts = if kind == DISPATCH && max == 1 && count.is_none() {
            group_base(p).zip(host_signature(DISPATCH, crate::indirect::PART_BYTES as u32))
        } else {
            None
        };
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match hit {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if parts.is_some() {
                    crate::indirect::bound_split(list, (&args.buffer, offset))
                } else if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            crate::indirect::done(list, &bounded);
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            if let Some(((param, dword), signature)) = &parts {
                for part in 0..crate::indirect::SPLIT {
                    list.list.SetComputeRoot32BitConstant(*param, part * crate::indirect::PART, *dword);
                    let at = u64::from(part) * crate::indirect::PART_BYTES;
                    list.list.ExecuteIndirect(signature, 1, &bounded, at, None, 0);
                }
                list.list.SetComputeRoot32BitConstant(*param, 0, *dword);
            } else {
                list.list.ExecuteIndirect(
                    &signature,
                    max,
                    &bounded,
                    at,
                    counter.as_ref().map(|(s, _)| &s.buffer),
                    counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                )
            }
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        crate::indirect::done(list, &bounded);
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

#[cfg(test)]
mod incremental_tests {
    use super::*;

    #[test]
    fn compute_word_metadata_matches_reflection_scans() {
        use victory_shader::emit::{USER_DISPATCH_THREADS_X, UserData};
        let words = [
            UserData { index: 12, slot: 1, root: RootType::Table, dword: 0 },
            UserData { index: 9, slot: 3, root: RootType::Constants, dword: 2 },
            UserData { index: 4, slot: 8, root: RootType::Constants, dword: 1 },
            UserData { index: 4, slot: 2, root: RootType::Constants, dword: 3 },
            UserData { index: 7, slot: 0, root: RootType::Other(USER_DISPATCH_THREADS_X), dword: 0 },
        ];
        for n in 0..=words.len() {
            let words = &words[..n];
            let mut cached = ComputeWords::new(words);
            let expected = words.iter().any(|u| u.root == RootType::Other(USER_DISPATCH_THREADS_X));
            assert_eq!(cached.has_guard, None);
            assert_eq!(cached.guard(words), expected);
            assert_eq!(cached.has_guard, Some(expected));
            assert_eq!(cached.layer, words.iter().filter(|u| u.root == RootType::Constants).min_by_key(|u| u.index).map(|u| (u.slot, u.dword)));
        }
    }

    #[test]
    fn table_changes_preserve_memory_inputs_until_a_view_or_constant_changes() {
        let mut state = State::default();
        for compute in [false, true] {
            let i = usize::from(compute);
            state.metal_bind.memory_inputs[i].get_mut().valid = true;
            state.set_table(compute, 5, 128);
            state.set_table(compute, 5, 256);
            assert!(state.metal_bind.memory_inputs[i].get_mut().valid);
            state.set_view(compute, 5, 4096);
            assert!(!state.metal_bind.memory_inputs[i].get_mut().valid);
            state.metal_bind.memory_inputs[i].get_mut().valid = true;
            state.set_table(compute, 5, 512);
            assert!(!state.metal_bind.memory_inputs[i].get_mut().valid);
            state.set_constants(compute, 5, &[1, 2], 0);
            state.metal_bind.memory_inputs[i].get_mut().valid = true;
            state.set_table(compute, 5, 1024);
            assert!(!state.metal_bind.memory_inputs[i].get_mut().valid);
        }
    }

    #[test]
    fn reused_root_windows_recheck_the_cbv_cap_after_a_layout_change() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        // SAFETY: the test owns this allocation until the final release.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), PAGE * 3, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!memory.is_null());
        assert_eq!(unsafe { VirtualAlloc(memory, PAGE * 2, MEM_COMMIT, PAGE_READWRITE) }, memory);
        let mut root = RootWindow::default();
        let srv = root.extent(memory as u64, false);
        assert_eq!(srv, 2 * PAGE as u64);
        assert_eq!(root.extent(memory as u64, true), PAGE as u64);
        assert_eq!(root.extent(memory as u64, false), srv);
        assert_ne!(unsafe { VirtualFree(memory, 0, MEM_RELEASE) }, 0);
    }

    /// Release-mode microbenchmark. The reference measures just the old
    /// mandatory registry lookup, so excludes its other root validation work.
    #[test]
    #[ignore = "repeatable timing of shared root-buffer lookups"]
    fn bench_root_extent_reads() {
        use std::{hint::black_box, sync::Barrier, thread, time::Instant};

        const READS: usize = 100_000;
        for readers in [1, 4] {
            for churn in [false, true] {
                let storage = [0u8; 256];
                let base = storage.as_ptr() as u64;
                let address = base + 64;
                crate::shadow::register(base as usize, base, 256);
                let mut samples = [Vec::new(), Vec::new()];
                for trial in 0..7 {
                    for side in [trial % 2, (trial + 1) % 2] {
                        let gate = Barrier::new(readers + 1);
                        let elapsed = thread::scope(|scope| {
                            let mut handles = Vec::new();
                            for reader in 0..readers {
                                let gate = &gate;
                                handles.push(scope.spawn(move || {
                                    let mut root = RootWindow::default();
                                    gate.wait();
                                    for n in 0..READS {
                                        if churn && reader == 0 && n % 256 == 0 {
                                            if n % 512 == 0 {
                                                crate::shadow::register(address as usize, address, 32);
                                            } else {
                                                crate::shadow::unregister(address as usize, address);
                                            }
                                        }
                                        let at = black_box(address);
                                        let len = if side == 0 {
                                            crate::shadow::buffer_extent(at).unwrap().1 - at
                                        } else {
                                            root.extent(at, false)
                                        };
                                        assert!(len == 192 || (churn && len == 32));
                                    }
                                }));
                            }
                            let start = Instant::now();
                            gate.wait();
                            for h in handles { h.join().unwrap(); }
                            start.elapsed().as_nanos() as f64 / (readers * READS) as f64
                        });
                        crate::shadow::unregister(address as usize, address);
                        samples[side].push(elapsed);
                    }
                }
                crate::shadow::unregister(base as usize, base);
                for series in &mut samples { series.sort_by(f64::total_cmp); }
                println!("root extent readers={readers} churn={churn} ns/read registry={:?} cached={:?}",
                         samples[0], samples[1]);
            }
        }
    }

    #[test]
    fn root_extent_sees_overlapping_registrations_and_address_reuse() {
        let storage = [0u8; 256];
        let base = storage.as_ptr() as u64;
        let address = base + 64;
        let outer = base as usize;
        let inner = address as usize;
        crate::shadow::register(outer, base, 256);
        let mut root = RootWindow::default();
        assert_eq!(root.extent(address, false), 192);
        assert_eq!(root.extent(address, false), 192);
        crate::shadow::register(inner, address, 32);
        assert_eq!(root.extent(address, false), 32);
        crate::shadow::register(inner, address, 16);
        assert_eq!(root.extent(address, false), 16);
        crate::shadow::unregister(inner, address);
        assert_eq!(root.extent(address, false), 192);
        crate::shadow::unregister(outer, base);
    }

    #[test]
    fn recycle_skips_snapshots_still_owned_by_a_submission() {
        use std::sync::Arc;
        let mut pool = Vec::new();
        let submitted = Arc::new(vec![3, 5]);
        CommandPool::recycle(&mut pool, submitted.clone(), Vec::clear);
        assert!(pool.is_empty());
        assert_eq!(submitted.as_slice(), [3, 5]);
        let allocation = Arc::as_ptr(&submitted);
        CommandPool::recycle(&mut pool, submitted, Vec::clear);
        assert_eq!(pool.len(), 1);
        assert_eq!(Arc::as_ptr(&pool[0]), allocation);
        assert!(pool[0].is_empty());
    }

    #[test]
    fn changing_the_heap_invalidates_each_stage_and_rebinding_it_preserves_the_cache() {
        #[repr(C)]
        struct HeapInput {
            desc: D3D12_DESCRIPTOR_HEAP_DESC,
            placement: [u64; 2],
        }
        let input = HeapInput {
            desc: D3D12_DESCRIPTOR_HEAP_DESC { NumDescriptors: 1, ..Default::default() },
            placement: [0; 2],
        };
        let mut heap = std::ptr::null();
        assert_eq!(crate::descriptor::create_heap(std::ptr::null(), (&raw const input).cast(),
            &crate::resource::PAGEABLE_IIDS[0], &mut heap), crate::object::S_OK);
        let mut state = State::default();
        state.set_heaps(&[heap]);
        for stage in &mut state.metal_bind.stages {
            let stage = stage.get_mut();
            stage.dirty = RootMask::default();
            stage.views = Some(MetalViews::default());
        }
        for depth in &mut state.metal_bind.depth_slots { depth.get_mut().valid = true; }
        for changed in [false, true] {
            state.set_heaps(if changed { &[] } else { std::slice::from_ref(&heap) });
            for stage in &state.metal_bind.stages {
                let stage = stage.borrow();
                assert_eq!(stage.dirty, if changed { RootMask::ALL } else { RootMask::default() });
                assert_eq!(stage.views.is_none(), changed);
            }
            assert!(state.metal_bind.depth_slots.iter().all(|depth| depth.borrow().valid != changed));
        }
        assert_eq!(crate::object::slot::<extern "system" fn(This) -> u32>(heap, 0x10)(heap), 0);
    }

    #[test]
    fn a_replacement_pso_invalidates_its_stage_layouts_and_depth_slots() {
        use std::sync::{Arc, Weak};
        let original = Arc::new(7);
        let replacement = Arc::new(7);
        for compute in [false, true] {
            let mut owner: Weak<_> = Arc::downgrade(&original);
            let mut cache = MetalBindCache::default();
            for stage in &mut cache.stages { stage.get_mut().initialized = true; }
            for depth in &mut cache.depth_slots { depth.get_mut().valid = true; }
            bind_pso(&mut owner, &original, compute, &mut cache.stages, &mut cache.depth_slots);
            assert!(cache.stages.iter().all(|stage| stage.borrow().initialized));
            assert!(cache.depth_slots.iter().all(|depth| depth.borrow().valid));
            bind_pso(&mut owner, &replacement, compute, &mut cache.stages, &mut cache.depth_slots);
            assert_eq!(cache.stages.each_ref().map(|s| s.borrow().initialized), [compute, compute, !compute]);
            assert_eq!(cache.depth_slots.each_ref().map(|d| d.borrow().valid), [compute, !compute]);
            assert!(owner.ptr_eq(&Arc::downgrade(&replacement)));
        }
    }

    #[test]
    fn setters_dirty_only_changed_graphics_or_compute_bindings_and_reset_discards_them() {
        let mut state = State::default();
        state.set_constants(false, 65, &[11, 22], 0);
        state.set_table(true, 4, 128);
        for stage in &mut state.metal_bind.stages { stage.get_mut().dirty = RootMask::default(); }
        state.set_constants(false, 65, &[22], 1);
        state.set_table(true, 4, 128);
        assert!(state.metal_bind.stages.iter().all(|s| s.borrow().dirty == RootMask::default()));
        state.set_constants(false, 65, &[99], 1);
        state.set_table(true, 4, 256);
        let mut graphics = RootMask::default();
        graphics.mark(65);
        let mut compute = RootMask::default();
        compute.mark(4);
        assert_eq!(state.metal_bind.stages[0].borrow().dirty, graphics);
        assert_eq!(state.metal_bind.stages[1].borrow().dirty, graphics);
        assert_eq!(state.metal_bind.stages[2].borrow().dirty, compute);
        state.metal_bind.last_graphics = Some(0);
        let v = VertexView { address: 64, size: 16, stride: 4 };
        state.set_vertex_buffers(3, &[v]);
        assert_eq!(state.strides[3], 4);
        assert!(state.metal_bind.last_graphics.is_none());
        state.metal_bind.last_graphics = Some(0);
        state.metal_bind.vertex_windows[3].set(Some(1));
        state.metal_bind.vertex_windows[4].set(Some(2));
        state.set_vertex_buffers(3, &[VertexView { address: 128, ..v }]);
        assert_eq!(state.metal_bind.last_graphics, Some(0));
        assert_eq!(state.metal_bind.vertex_windows[3].get(), None);
        assert_eq!(state.metal_bind.vertex_windows[4].get(), Some(2));
        state.set_pipeline(std::ptr::dangling());
        assert!(state.metal_bind.last_graphics.is_none());
        assert_eq!(state.metal_bind.stages[2].borrow().dirty, compute);
        let root_storage = [state.graphics.as_ptr(), state.compute.as_ptr()];
        state.reset(std::ptr::null());
        assert!(state.graphics.is_empty() && state.compute.is_empty());
        assert_eq!([state.graphics.as_ptr(), state.compute.as_ptr()], root_storage);
        assert_eq!(state.strides, [0; 32]);
        assert!(state.metal_bind.stages.iter().all(|s| !s.borrow().initialized));
    }

    /// `VICTORY_METAL_RECORD_FAST`: clearing in place leaves the cache as
    /// replacing it does, round after round (nothing of a list reaches the
    /// next), and keeps the storage it grew.
    #[test]
    fn clearing_the_bind_cache_in_place_matches_replacing_it_across_resets() {
        fn fill(cache: &mut MetalBindCache, round: u8) {
            for (i, stage) in cache.stages.iter_mut().enumerate() {
                let stage = stage.get_mut();
                stage.initialized = true;
                stage.views = Some(MetalViews::default());
                stage.dirty = RootMask::default();
                stage.dirty.mark(round + i as u8);
                stage.top.extend_from_slice(&[round; 16]);
            }
            for depth in &mut cache.depth_slots {
                let depth = depth.get_mut();
                depth.valid = true;
                depth.roots.mark(3 + round);
                depth.slots.reads.get_or_insert_with(Vec::new).extend([1, 2, u32::from(round)]);
                depth.slots.writes = round.is_multiple_of(2).then(|| vec![7; 9]);
            }
            cache.last_graphics = Some(usize::from(round));
            cache.vertex_windows[5].set(Some(1));
            cache.index_window.set(Some(2));
            for inputs in &mut cache.memory_inputs {
                let inputs = inputs.get_mut();
                inputs.valid = true;
                inputs.addresses.push(u64::from(round));
            }
            cache.next_window.set(usize::from(round) + 3);
            cache.holes.get_mut().record(0x1000, 64, 9, 9);
            for resource in 0..12 {
                cache.textures.get_mut().push(CachedTexture { resource, epoch: u64::from(round), texture: std::sync::Weak::new() });
            }
        }
        fn seen(cache: &MetalBindCache) -> String {
            let stages: Vec<_> = cache.stages.iter().map(|stage| {
                let s = stage.borrow();
                format!("{} {} {:?} {:?}", s.initialized, s.views.is_none(), s.dirty, s.top)
            }).collect();
            let depth: Vec<_> = cache.depth_slots.iter().map(|depth| {
                let d = depth.borrow();
                let list = |l: &Option<Vec<u32>>| l.as_deref().unwrap_or_default().to_vec();
                format!("{} {:?} {:?} {:?} {:?}", d.valid, d.roots, list(&d.slots.reads), list(&d.slots.writes), d.slots.write_kinds)
            }).collect();
            let inputs: Vec<_> = cache.memory_inputs.iter().map(|i| {
                let i = i.borrow();
                (i.valid, i.addresses.clone(), i.constants.clone())
            }).collect();
            let textures: Vec<_> = cache.textures.borrow().iter().map(|t| (t.resource, t.epoch)).collect();
            format!(
                "{stages:?} {depth:?} {:?} {:?} {:?} {} {} {inputs:?} {} {} {} {textures:?} {} {}",
                cache.last_graphics,
                cache.vertex_windows.each_ref().map(std::cell::Cell::get),
                cache.index_window.get(),
                cache.graphics_owner.upgrade().is_none(),
                cache.compute_owner.upgrade().is_none(),
                cache.windows.borrow().len(),
                cache.next_window.get(),
                cache.holes.borrow().contains(0x1000, 64, 9),
                cache.graphics.len(),
                cache.compute.len(),
            )
        }
        let (mut replaced, mut kept) = (MetalBindCache::default(), MetalBindCache::default());
        assert_eq!(seen(&replaced), seen(&kept));
        for round in 0..4 {
            fill(&mut replaced, round);
            fill(&mut kept, round);
            assert_eq!(seen(&replaced), seen(&kept));
            replaced.clear_replacing();
            kept.clear_in_place();
            assert_eq!(seen(&replaced), seen(&kept), "round {round}");
            assert!(kept.textures.borrow().is_empty() && kept.textures.borrow().capacity() >= 12);
            assert!(kept.depth_slots.iter().all(|d| d.borrow().slots.reads.as_ref().is_some_and(|r| r.capacity() >= 3)));
        }
    }

    #[test]
    fn rebinding_a_reused_cpu_descriptor_selects_its_new_target() {
        let mut slot = [0u64; 14];
        let handle = slot.as_mut_ptr() as u64;
        let mut state = State::default();
        let first = std::ptr::dangling::<crate::object::Object>();
        let second = first.wrapping_add(1);
        crate::descriptor::create_rtv(std::ptr::null(), first, std::ptr::null(), handle);
        state.metal_set_targets(&[handle], 0);
        crate::descriptor::create_rtv(std::ptr::null(), second, std::ptr::null(), handle);
        assert_eq!(state.bound_colors[0].unwrap().resource, first as usize);
        state.metal_set_targets(&[handle], 0);
        assert_eq!(state.bound_colors[0].unwrap().resource, second as usize);
    }
}

#[cfg(windows)]
fn metal_mip_size(desc: &crate::resource::ResourceDesc, mip: u32) -> [u64; 3] {
    let depth = if desc.dimension == 4 { u64::from(desc.depth_or_array_size) } else { 1 };
    [desc.width, u64::from(desc.height), depth].map(|axis| axis.checked_shr(mip).unwrap_or(0).max(1))
}

#[cfg(windows)]
fn metal_copy_region(
    source: [u64; 3],
    bounds: Option<[u32; 6]>,
    destination: [u64; 3],
    destination_origin: [u64; 3],
) -> Option<([u64; 3], [u64; 3])> {
    let (origin, end) = bounds.map_or(([0; 3], source), |[l, t, f, r, b, k]| {
        ([l, t, f].map(u64::from), [r, b, k].map(u64::from))
    });
    let size = std::array::from_fn(|axis| {
        end[axis].min(source[axis]).saturating_sub(origin[axis])
            .min(destination[axis].saturating_sub(destination_origin[axis]))
    });
    (!size.contains(&0)).then_some((origin, size))
}

#[cfg(windows)]
fn metal_copy_footprint(
    format: u32,
    offset: u64,
    row: u32,
    footprint: [u64; 3],
    origin: [u64; 3],
    size: [u64; 3],
    buffer_len: u64,
) -> Option<(u64, u32, u64)> {
    let props = crate::backend::metal_map::format_props(crate::resource::pc_format(format) as i32)?;
    let [bw, bh, block_bytes] = [props.block_width, props.block_height, props.block_size_bytes].map(u64::from);
    if bw == 0 || bh == 0 || block_bytes == 0 || !origin[0].is_multiple_of(bw) || !origin[1].is_multiple_of(bh) {
        return None;
    }
    let row = u64::from(row);
    let image = row.checked_mul(footprint[1].div_ceil(bh))?;
    let x = (origin[0] / bw).checked_mul(block_bytes)?;
    let y = (origin[1] / bh).checked_mul(row)?;
    let z = origin[2].checked_mul(image)?;
    let last_row = size[0].div_ceil(bw).checked_mul(block_bytes)?;
    if x.checked_add(last_row)? > row {
        return None;
    }
    let at = offset.checked_add(x)?.checked_add(y)?.checked_add(z)?;
    let span = (size[2] - 1).checked_mul(image)?
        .checked_add((size[1].div_ceil(bh) - 1).checked_mul(row)?)?
        .checked_add(last_row)?;
    (at.checked_add(span)? <= buffer_len).then_some((at, u32::try_from(image).ok()?, span))
}

#[cfg(all(windows, test))]
mod metal_copy_tests {
    use super::*;

    #[test]
    fn full_and_boxed_copies_preserve_volume_depth() {
        assert_eq!(
            metal_copy_region([32, 16, 8], None, [32, 16, 8], [0; 3]),
            Some(([0; 3], [32, 16, 8]))
        );
        assert_eq!(
            metal_copy_region([32, 16, 8], Some([4, 4, 3, 20, 12, 7]), [32, 16, 8], [2, 2, 6]),
            Some(([4, 4, 3], [16, 8, 2]))
        );
        assert_eq!(metal_copy_region([32, 16, 8], None, [32, 16, 8], [0, 0, 8]), None);
        assert_eq!(metal_copy_region([32, 16, 8], Some([4, 4, 3, 20, 12, 3]), [32, 16, 8], [0; 3]), None);
    }

    #[test]
    fn boxed_volume_uses_the_footprint_slice_stride() {
        let args = (28, 512, 256, [32, 12, 4], [4, 2, 1], [8, 3, 2]);
        let (format, offset, row, footprint, origin, size) = args;
        let at = 512 + 16 + 2 * 256 + 12 * 256;
        let span = 12 * 256 + 2 * 256 + 32;
        assert_eq!(
            metal_copy_footprint(format, offset, row, footprint, origin, size, at + span),
            Some((at, 12 * 256, span))
        );
        assert_eq!(metal_copy_footprint(format, offset, row, footprint, origin, size, at + span - 1), None);
    }

    #[test]
    fn bc_readback_uses_encoded_block_rows_and_the_destination_origin() {
        assert_eq!(
            metal_copy_footprint(98, 512, 256, [17, 13, 1], [4, 4, 0], [13, 9, 1], 4096),
            Some((512 + 256 + 16, 4 * 256, 2 * 256 + 4 * 16))
        );
        assert_eq!(metal_copy_footprint(98, 512, 256, [17, 13, 1], [1, 4, 0], [13, 9, 1], 4096), None);
    }
}

/// Where a compute pipeline's program takes the number of its first thread
/// group (`victory_shader::emit::USER_GROUP_BASE`): the root parameter of
/// its user data and the dword in it.
fn group_base(p: &crate::pipeline::host::HostPipeline) -> Option<(u32, u32)> {
    compute_word(p, victory_shader::emit::USER_GROUP_BASE)
}

fn compute_word(p: &crate::pipeline::host::HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let base = RootType::Other(kind);
    let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
    Some((param, word.index))
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source));
            if !aliased
                && let Some(t) = crate::resource::host_resource(*resource as This)
                && crate::texture::title_written(t)
            {
                // Of a texture the title placed, the mips the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, t, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if let Some(t) = crate::resource::host_resource(*resource as This) {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

const RECTANGLES: u32 = 17;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}
