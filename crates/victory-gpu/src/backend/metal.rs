//! The Metal backend's state (DESIGN.md "P1 implementation path", step 1):
//! the device and queue, title memory as GPU memory ([`Chunks`], sparse over
//! the whole address space: Metal Shader Converter's shaders get addresses
//! through descriptors and root parameters), and Metal pipelines for title
//! pipelines.
//!
//! Selected with `VICTORY_METAL` (`compute`: compute dispatches run on
//! Metal; meant for null-GPU runs while draws still go nowhere). Nothing
//! here runs unless it is set.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_metal::archive::{BinaryArchive, RenderArchiveLookup, RenderArchiveStatus, RenderBinaryArchive};
use victory_metal::chunks::{Chunks, TitleRange};
use victory_metal::ir::{DescriptorEntry, TopLevel};
use victory_metal::msc::{Converted, RootParam, Stage, StaticSampler};
use victory_metal::render::RenderPipeline;
use victory_metal::{Buffer, ComputePipeline, Device, Object, Queue};
use victory_shader::emit::{HostShader, ROOT_CBV_SPACE, USER_DATA_SPACE};

use crate::descriptor::{SlotMemory, SlotScope};
use crate::pipeline::Shader;
use crate::pipeline::host::{GraphicsState, HostPipeline};
use super::metal_alias_slots::{AliasSlots, EncodedView, EncodedViews};
use super::metal_archive_files::{self, MAX_RENDER_GENERATIONS, Publication, RenderArchiveFiles};
use super::metal_archive_saver::ArchiveSaver;
use super::metal_build_cache::BuildCache;
use super::metal_compile_stats::{CompileStats, STATS};
use super::metal_graphics_recipes::UsedGraphics;
use super::metal_pso_manifest::PsoManifest;
use super::metal_manifest::UsedShaders;
use super::metal_pso_worker::{
    ARCHIVE_SHARDS, ArchivePhase, graphics_archive_slot, Compiler, ON_WORKER, Outcome, Phase, PipelineCache,
    Prepared, Unavailable, archive_phase, compiler_service_error, describe_job, set_phase,
};
use super::metal_render::{GraphicsPipelines, TitleWindow};
use super::metal_shader_worker::Lane;

mod pure_slots;
mod buffer_pure_fast;
mod prepare_ordinary;
mod direct_pin;
pub(crate) use pure_slots::{cbv_write_through, pool_write_resolve, record_prep_close, write_ahead};
mod tex_evict;
mod heaps_lock;
mod heap_wt;
use heaps_lock::{HeapsGuard, HeapsSite};
mod warm;
pub use warm::{MetalWarmer, warm_metal};
mod pending_exact;
mod tex_offlock;
mod parallel_sync_heap;

mod boundary;
mod stale_boundary;
mod descriptor_sync;
mod slot_fast_paths;
mod residency_and_retire;
mod heaps_and_pins;
mod view_and_sampler_caches;
mod pso_and_archives;
mod ab_shader;
pub(crate) use ab_shader::{AbPair, bounds_checked as ab_bounds_checked, dispatch_side as ab_dispatch_side};
#[cfg(test)]
mod tests;
pub(crate) use descriptor_sync::*;
pub(crate) use slot_fast_paths::*;
pub(crate) use residency_and_retire::*;
pub use pso_and_archives::*;
use super::{metal_bind_warm, metal_boundary_dirty, metal_cbv_wt, metal_ccs_hazards, metal_const_window,
    metal_decommit, metal_depth_uav_scope, metal_direct_census, metal_direct_msl, metal_direct_msl_cache,
    metal_direct_pin, metal_dual_name, metal_evicted_fast, metal_fast_slots, metal_fence_sites, metal_frame_profile,
    metal_guest, metal_guest_fallback, metal_heap, metal_hs_pending_v2, metal_hs_unlocked, metal_lever_telemetry,
    metal_lockfree_facts, metal_map, metal_memory, metal_ordinary_fast_v4, metal_ordinary_flat_v5,
    metal_parallel_sync_heap, metal_pending_fast, metal_pending_offlock_v2, metal_picture, metal_plan_pso_depth_fast,
    metal_plan_scratch, metal_pool, metal_prepare_ordinary, metal_provisional, metal_pure_page_cache,
    metal_pure_slots, metal_pure_typed, metal_pure_write_fast, metal_refresh_ahead, metal_refresh_prune,
    metal_remap_queue, metal_render, metal_render_map, metal_retire, metal_rt, metal_rt_bridge, metal_same_entry,
    metal_shader_capture, metal_shutdown, metal_static_samplers, metal_submit_plan, metal_submit_trace,
    metal_tex_evict, metal_texture, metal_texture_content, metal_texture_heap, metal_texture_offlock,
    metal_texture_trim, metal_va_radix, metal_view_same, metal_views, title_memory};

/// What `VICTORY_METAL` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Compute,
    Render,
}

impl Mode {
    pub(crate) fn is_on(self) -> bool {
        self != Mode::Off
    }

    pub(crate) fn renders(self) -> bool {
        self == Mode::Render
    }
}

static MODE: OnceLock<Mode> = OnceLock::new();

pub(crate) fn mode() -> Mode {
    *MODE.get_or_init(|| match std::env::var("VICTORY_METAL").as_deref() {
        Ok("compute") => {
            tracing::warn!("VICTORY_METAL=compute: compute dispatches run on Metal (experimental)");
            install_translation_budget();
            Mode::Compute
        }
        Ok("render" | "all" | "1") => {
            tracing::warn!("VICTORY_METAL=render: full native Metal backend (compute + render + mesh + present, no D3D12)");
            super::metal_render::configure_shader_target();
            install_translation_budget();
            Mode::Render
        }
        Ok(other) if !other.is_empty() && other != "0" => {
            tracing::warn!(value = other, "VICTORY_METAL: unknown value, Metal stays off");
            Mode::Off
        }
        _ => Mode::Off,
    })
}

/// Both runtime Metal modes: no runaway translation holds a compile worker
/// (and a dispatch waiting for it) for minutes (`VICTORY_SHADER_BUDGET_MS`,
/// `crate::pipeline::parse_translation_budget`). The offline warm sets its
/// mode itself and runs without one: what it translates is the full-quality
/// entry a budgeted run prefers (`victory_shader::budget`).
fn install_translation_budget() {
    let budget = crate::pipeline::parse_translation_budget(std::env::var("VICTORY_SHADER_BUDGET_MS").ok().as_deref());
    victory_shader::budget::set_translation_budget(budget);
}

thread_local! {
    static RECORDING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(crate) struct RecordingScope;

pub(crate) fn recording_scope() -> RecordingScope {
    RECORDING.with(|depth| depth.set(depth.get() + 1));
    RecordingScope
}

impl std::ops::Drop for RecordingScope {
    fn drop(&mut self) { RECORDING.with(|depth| depth.set(depth.get() - 1)); }
}

pub(super) fn recording() -> bool {
    RECORDING.with(|depth| depth.get() != 0)
}

/// Submissions run on Metal so far (the fence for retired wrappers).
pub(crate) static SUBMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

type AliasCleanup = Box<dyn FnOnce() + Send>;

/// A provisional slot (its texture shown with fewer levels than its view
/// names) changes what it shows only when its texture's levels, validity or
/// identity do, so a `heap_epoch` move keeps such a slot as it is when its
/// texture is the same live one, still waiting for levels, with the same
/// validity generation and levels filled
/// (`TextureUploads::provisional_unchanged`, which also queues its upload as
/// making the slot again does). `VICTORY_METAL_PROVISIONAL_LEVELS=shadow`
/// makes it again anyway and counts the slots whose entry changed although
/// the rule would have kept them (`hs_prov_mismatch`, WARN on the first 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProvisionalLevels {
    Shadow,
    On,
}

/// `VICTORY_METAL_PENDING_STAMPS` (off by default). A title slot written in
/// `boundary_slots` because the title wrote it (pending) gets no stamp
/// today: `write_record_reporting` invalidates it and nothing publishes,
/// so every later title write of the same record is resolved in full
/// again. `on` publishes a stamp after such a write as refresh does
/// (`refresh_slots_locked`): epoch and `SlotMemory` read before the
/// writes, scope from `resource_slot_scope`, the same cacheable test, and
/// only after the boundary's `uploads.finish()`; never with the global
/// scope (an inexact one), never on a slot the pure pass owns
/// (`pure_owns`: its arithmetic stamps are the only ones there), and not at
/// all while W1 writes pool slots ahead (`pending_stamps_now`). `shadow`
/// publishes into a separate stamp table instead (invalidated with the
/// real one, and overwritten by every real publication, so it stands for
/// the table `on` would have), keeps writing every slot, and compares the
/// entry with what a hold would have kept wherever a held stamp skips a
/// write: pending slots, refresh's own checks (any role) and the pure pass
/// (`pend_stamp_*`, WARN on the first 8).
pub(crate) use super::metal_pending_fast::{
    PendingStampDecision, PendingStamps, decide_pending_stamp, pending_stamp_publish_allowed,
    pending_stamps_for,
};

/// Where a pending stamp's hold was checked in shadow: the pending loop,
/// `refresh_slots_locked` (any role), or the pure pass (`pure_pass`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StampSite {
    Pending,
    Refresh,
    Pure,
}

/// `pending_stamps()` for this boundary: off while the title's threads
/// write pool slots ahead (`VICTORY_METAL_SLOT_WRITE_AHEAD`, W1), whose
/// skip on a held stamp the shadow does not compare.
fn pending_stamps_now() -> PendingStamps {
    let mode = pending_stamps();
    if mode == PendingStamps::Off || !super::metal_pure_slots::ahead() { return mode; }
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| tracing::warn!(
        "Metal: VICTORY_METAL_PENDING_STAMPS has no effect with VICTORY_METAL_SLOT_WRITE_AHEAD: pending writes publish no stamp"));
    PendingStamps::Off
}

/// `VICTORY_METAL_PENDING_STAMPS=shadow`: a slot a stamp would have kept
/// came out different when written again.
fn pending_stamp_mismatch(slot: u32, key: [u32; 2], kind: usize, site: StampSite,
    before: Option<DescriptorEntry>, after: Option<DescriptorEntry>) {
    use super::metal_frame_profile::{Counter, count};
    static SEEN: AtomicU64 = AtomicU64::new(0);
    // By the stamp's scope kind, wherever the hold was checked; then by site.
    count([Counter::PendStampMismatchRange, Counter::PendStampMismatchRange, Counter::PendStampMismatchPool,
        Counter::PendStampMismatchStatic, Counter::PendStampMismatchTexture][kind], 1);
    match site {
        StampSite::Pending => {}
        StampSite::Refresh => count(Counter::PendStampRefreshMismatch, 1),
        StampSite::Pure => count(Counter::PendStampPureMismatch, 1),
    }
    if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(slot, ?key, kind, ?site, ?before, ?after,
            "pending stamps shadow: a slot the stamp would keep came out different (VICTORY_METAL_PENDING_STAMPS)");
    }
}

fn entry_now(heap: &MetalHeap, slot: u32) -> Option<DescriptorEntry> {
    // SAFETY: a title slot lies in the heap's allocation, and every CPU
    // writer holds the heaps lock the caller holds.
    (slot < heap.count).then(|| unsafe { heap.entries.add(slot as usize).read() })
}

/// `VICTORY_METAL_PROVISIONAL_LEVELS=shadow`: a provisional slot the rule
/// would have kept came out different when made again.
fn provisional_mismatch(slot: u32, key: [u32; 2], before: Option<DescriptorEntry>, after: Option<DescriptorEntry>) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    super::metal_frame_profile::count(super::metal_frame_profile::Counter::HsProvMismatch, 1);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(slot, ?key, ?before, ?after,
            "provisional levels shadow: a slot the rule would keep came out different (VICTORY_METAL_PROVISIONAL_LEVELS)");
    }
}

/// One slot refresh in `boundary_slots`, counted with the frame profile on:
/// a cell, and whether its entry came out as it was (twins never count as
/// unchanged).
struct CellCount(Option<Option<DescriptorEntry>>);

impl CellCount {
    fn before(heap: &MetalHeap, slot: u32) -> Self {
        Self(super::metal_frame_profile::enabled().then(|| entry_now(heap, slot)))
    }

    fn after(self, heap: &MetalHeap, slot: u32, cells: super::metal_frame_profile::Counter,
        same: super::metal_frame_profile::Counter) {
        let Some(before) = self.0 else { return };
        super::metal_frame_profile::count(cells, 1);
        if before.is_some() && before == entry_now(heap, slot) {
            super::metal_frame_profile::count(same, 1);
        }
    }
}

thread_local! {
    static CAPTURE_WINDOW_GUARD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct WindowGuardScope(bool);

impl std::ops::Drop for WindowGuardScope {
    fn drop(&mut self) {
        CAPTURE_WINDOW_GUARD.set(self.0);
    }
}

/// What encoding a buffer slot learned of guest memory: the range to index
/// it by for remaps, and why its wrapper was refused (a busy mapping lock,
/// or a hole only a remap fills).
#[derive(Default)]
pub(super) struct SlotGuest {
    range: Option<(u64, u64)>,
    miss: super::metal_guest_fallback::GuestMiss,
    scope: Option<SlotScope>,
    window_guard: Option<(u64, u64, SlotMemory, bool)>,
}

impl SlotGuest {
    /// What a slow resolution of `[va, va+bytes)` through the hit's stable
    /// or alias wrapper would record: the request as its remap index range,
    /// and its window as the scope.
    fn fast_hit(&mut self, va: u64, bytes: u64, hit: super::metal_fast_slots::Hit<Buffer>) -> (Buffer, u64) {
        self.range = Some((va, va + bytes));
        // A fast hit is a stable or alias window (guest wrappers stay out of FastWindows).
        if CAPTURE_WINDOW_GUARD.get() {
            self.window_guard = Some((hit.check.0, hit.check.1 - hit.check.0, hit.memory, hit.buffer.in_pool()));
        }
        if matches!(self.scope, Some(SlotScope::Global)) {
            let (start, end) = hit.check;
            self.scope = Some(SlotScope::Range(start, end - start, hit.memory));
        }
        let mut buffer = hit.buffer;
        buffer.guest_window = Some((va, bytes, hit.offset));
        (buffer, hit.offset)
    }
}

thread_local! {
    /// Requests over holes awaiting a remap, by title memory generation
    /// (`descriptor_window` and its hit-only form).
    static DESCRIPTOR_HOLES: std::cell::RefCell<super::metal_submit_plan::GuestHoles> = Default::default();
    /// How this thread's last `descriptor_window` answered
    /// (`VICTORY_METAL_PREPARE_ORDINARY=shadow`).
    static WINDOW_SEEN: std::cell::Cell<super::metal_prepare_ordinary::Seen> =
        const { std::cell::Cell::new(super::metal_prepare_ordinary::Seen::None) };
}

thread_local! {
    /// The windows of the deferred refresh running on this thread
    /// ([`MetalBackend::fast_windows`]).
    static FAST_WINDOWS: std::cell::RefCell<Option<super::metal_fast_slots::FastWindows<Buffer>>> =
        const { std::cell::RefCell::new(None) };
    /// The chunk index of the same windows (`VICTORY_METAL_RADIX_VA_CACHE`),
    /// cleared with them.
    static FAST_RADIX: std::cell::RefCell<super::metal_va_radix::RadixWindows<Buffer, u64>> =
        const { std::cell::RefCell::new(super::metal_va_radix::RadixWindows::new()) };
    /// W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4`): submit-thread mirror of
    /// `MetalBackend::typed`, guarded by `typed_evict_gen`.
    static TYPED_MIRROR: std::cell::RefCell<Option<super::metal_ordinary_fast_v4::TypedMirror>> =
        const { std::cell::RefCell::new(None) };
}

/// Drops this thread's radix windows (and their wrapper references).
fn clear_fast_radix() {
    if super::metal_va_radix::enabled() {
        FAST_RADIX.with(|radix| if let Ok(mut radix) = radix.try_borrow_mut() { radix.clear() });
    }
}

/// Ends the thread's fast windows: the wrappers they used are aged once,
/// as each slow lookup would have, and their references let go.
struct FastWindowScope<'a>(Option<&'a MetalBackend>);

impl std::ops::Drop for FastWindowScope<'_> {
    fn drop(&mut self) {
        let Some(backend) = self.0 else { return };
        clear_fast_radix();
        let Some(cache) = FAST_WINDOWS.with(|cache| cache.try_borrow_mut().ok().and_then(|mut cache| cache.take())) else { return };
        let buffers: Vec<_> = cache.into_buffers().collect();
        if !buffers.is_empty() {
            let _touch = super::metal_frame_profile::sub(super::metal_frame_profile::DeferredSub::FastWindow);
            backend.chunks().touch_spans(&buffers);
        }
    }
}

/// W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4`): installs `MetalBackend`'s
/// persistent `FAST_WINDOWS` + `FAST_RADIX` (in `Mode::On` only — never in
/// `Mode::Shadow`) and `BoundaryScratch`'s `TypedMirror` into TLS for the
/// duration of `boundary_slots`, returning them cleanly on drop. Never calls
/// `touch_spans` on dropped/cleared windows; only genuinely hit windows are
/// touched periodically.
struct PersistentFastScope<'a> {
    backend: &'a MetalBackend,
    typed_out: &'a mut super::metal_ordinary_fast_v4::TypedMirror,
    installed_windows: bool,
    installed_typed: bool,
}

impl std::ops::Drop for PersistentFastScope<'_> {
    fn drop(&mut self) {
        let force_clear = self.backend.persistent_windows_must_clear();
        if self.installed_typed
            && let Some(mut mirror) = TYPED_MIRROR.with(|cell| cell.try_borrow_mut().ok().and_then(|mut c| c.take()))
        {
            if force_clear {
                mirror.clear();
            }
            *self.typed_out = mirror;
        }
        if self.installed_windows {
            let radix = FAST_RADIX.with(|r| {
                r.try_borrow_mut()
                    .map(|mut r| std::mem::replace(&mut *r, super::metal_va_radix::RadixWindows::new()))
                    .unwrap_or_else(|_| super::metal_va_radix::RadixWindows::new())
            });
            if let Some(windows) = FAST_WINDOWS.with(|cache| cache.try_borrow_mut().ok().and_then(|mut c| c.take())) {
                let end_epochs = self.backend.current_window_epochs();
                let radix_enabled = super::metal_va_radix::enabled();
                let outcome = self
                    .backend
                    .persistent_windows
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .return_after_boundary(windows, radix, end_epochs, force_clear, |at, len| {
                        use super::metal_fast_slots::Validity;
                        radix_enabled.then(|| SummedWindows.mapping(at, len)).flatten()
                    });
                // Never touch dropped/idle buffers; only touch genuinely hit buffers.
                drop(outcome.dropped);
                if !outcome.to_touch.is_empty() {
                    let _touch = super::metal_frame_profile::sub(super::metal_frame_profile::DeferredSub::FastWindow);
                    self.backend.chunks().touch_spans(&outcome.to_touch);
                }
            }
        }
    }
}

/// The live checks of a fast window: mapping versions, the generations a
/// buffer slot's scope holds by, and whether the wrapper is still cached.
struct LiveWindows;

impl super::metal_fast_slots::Validity<Buffer> for LiveWindows {
    type Version = smallvec::SmallVec<[u64; 8]>;
    fn mapping(&self, at: u64, len: u64) -> Option<Self::Version> {
        crate::watch::mapping_snapshot(at as usize, len as usize)
    }
    fn memory(&self, at: u64, len: u64) -> SlotMemory {
        SlotMemory::for_range(at, len)
    }
    fn live(&self, buffer: &Buffer) -> bool {
        buffer.span_live()
    }
}

/// [`LiveWindows`] with the mapping versions as one sum
/// ([`super::metal_va_radix`]): every sequence only grows, so equal sums are
/// equal sequences, and any odd one still reads as `None`.
struct SummedWindows;

impl super::metal_fast_slots::Validity<Buffer> for SummedWindows {
    type Version = u64;
    fn mapping(&self, at: u64, len: u64) -> Option<u64> {
        crate::watch::mapping_version_sum(at as usize, len as usize)
    }
    fn memory(&self, at: u64, len: u64) -> SlotMemory {
        SlotMemory::for_range(at, len)
    }
    fn live(&self, buffer: &Buffer) -> bool {
        buffer.span_live()
    }
}

#[derive(Default)]
struct GuestRemaps {
    queued: super::metal_remap_queue::RemapQueue<(u64, u64)>,
    dirty: Vec<(u64, u64)>,
    evicted: Vec<Buffer>,
}

struct RetiredTitleBacking {
    buffers: Vec<Buffer>,
    views: Vec<victory_metal::texture::Texture>,
    cleanup: Option<AliasCleanup>,
}

impl MetalBackend {
    pub(super) fn wait_for_gpu(
        &self,
        cb: &victory_metal::CommandBuffer,
        operation: &'static str,
    ) -> victory_metal::Result<()> {
        let _stage = super::metal_frame_profile::nested(super::metal_frame_profile::Stage::FenceWait);
        let _site = super::metal_fence_sites::guard(super::metal_fence_sites::Site::GpuWait);
        cb.wait().inspect_err(|error| {
            self.note_gpu_error(operation, error);
        })
    }

    pub(super) fn note_gpu_error(&self, operation: &'static str, error: &victory_metal::Error) {
        if !super::metal_shutdown::mark_lost(&error.0) { return; }
        super::metal_render::wake_device_lost();
        // SAFETY: the device is live, including after a command-buffer error.
        let allocated = unsafe { victory_metal::sys::MTLDevice_currentAllocatedSize(self.device.handle()) };
        let wrapped = self.wrapped_snapshot.load(Ordering::Acquire);
        tracing::error!(operation, allocated_mib = allocated >> 20, wrapped_mib = wrapped >> 20,
            nonwrapped_mib = allocated.saturating_sub(wrapped) >> 20, %error, "Metal device lost; rejecting new submissions");
    }

    /// The no-copy wrappers over stable aliases and guest snapshots.
    pub(crate) fn chunks(&self) -> std::sync::MutexGuard<'_, Chunks> {
        self.chunks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The constant windows' zero buffer (`metal_const_window`): 64 KiB of
    /// zeros, resident, of their own (not the memory directory's sentinel),
    /// bound where a window's slot holds no buffer or its loads take the heap.
    pub(crate) fn const_window_zero(&self) -> Option<u64> {
        self.memory.const_window_zero(&self.device, &self.chunks)
    }

    /// The constant windows' shadow counters: GPU address, and the words
    /// read now (`metal_const_window::note_faults`).
    pub(crate) fn const_window_faults(&self) -> Option<u64> {
        let gpu = self.memory.const_window_faults(&self.device, &self.chunks);
        if let Some(words) = self.memory.const_window_fault_words() {
            super::metal_const_window::note_faults(words);
        }
        gpu
    }
}

/// The view-relative minimum LOD stored by the Metal texture encoder.
fn view_min_lod(entry: DescriptorEntry) -> f32 {
    if entry.gpu_va == 0 && entry.texture_view_id != 0 {
        f32::from_bits(entry.metadata as u32)
    } else {
        0.0
    }
}

/// The title address, stride and kind of a buffer view
/// (`rt_as_view_addr::table_entry`; also of a ray-tracing structure view
/// under `VICTORY_RT_AS_VIEW_ADDR=1`).
fn table_entry(view: Option<&crate::descriptor::View>) -> (u64, u32) {
    use crate::descriptor::host::{buffer_range, view_kind, view_stride};
    use crate::rt_as_view_addr::{self as as_view, EntryReads, Mode};
    let mode = as_view::mode();
    let reads = EntryReads { address: |v: &_| buffer_range(v).map(|r| r.0), stride: view_stride, kind: view_kind };
    let entry = as_view::table_entry(view, mode, reads);
    if mode != Mode::Off
        && entry.0 == 0
        && let Some(view) = view
        && as_view::is_structure(view)
    {
        as_view::note_zero_heap(view, entry.0);
    }
    entry
}

use super::metal_pure_write_fast::write_live_entry;

/// Why dispatches did not run on Metal, counted for the log.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Drop {
    Ran,
    NoBackend,
    NoPipeline,
    MemoryDirectory,
    UserDataLayout,
    SlotMissing,
    SlotTyped,
    SlotUnmapped,
    /// A host-computed user-data word this backend does not build.
    HostWord,
}

/// Dispatches dropped as [`Drop::MemoryDirectory`], by reason
/// ([`super::metal_memory::MemoryDrop`]).
static MEMORY_DROPS: [std::sync::atomic::AtomicU64; super::metal_memory::MemoryDrop::ALL.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; super::metal_memory::MemoryDrop::ALL.len()];

/// Counts a dispatch dropped for title memory by address, by reason.
pub(crate) fn count_memory(why: super::metal_memory::MemoryDrop) {
    MEMORY_DROPS[why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    count(Drop::MemoryDirectory);
}

/// Empty slots by the kind of view (texture SRV, texture UAV, placed
/// texture, console sampler, D3D12 sampler refused, other).
static EMPTY: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn empty_kind(view: &crate::descriptor::View) -> usize {
    use crate::descriptor::View;
    match view {
        View::Shader(..) => 0,
        View::Unordered(..) => 1,
        View::Placed(..) => 2,
        View::ConsoleSampler(_) => 3,
        View::Sampler(_) => 4,
        View::Constant(..) => 5,
    }
}

static COUNTS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// Counts one outcome; every 2^k dispatches (from 64Ki on) logs the totals.
pub(crate) fn count(what: Drop) {
    use std::sync::atomic::Ordering::Relaxed;
    COUNTS[what as usize].fetch_add(1, Relaxed);
    static ALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = ALL.fetch_add(1, Relaxed) + 1;
    if n >= 1 << 16 && n.is_power_of_two() {
        let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
        tracing::info!(
            dispatches = n,
            ran = c[0],
            no_backend = c[1],
            no_pipeline = c[2],
            memory_directory = c[3],
            memory_no_view_heap = MEMORY_DROPS[0].load(Relaxed),
            memory_buffers = MEMORY_DROPS[1].load(Relaxed),
            memory_no_room = MEMORY_DROPS[2].load(Relaxed),
            memory_view_limit = MEMORY_DROPS[3].load(Relaxed),
            no_sampler_heap = MEMORY_DROPS[4].load(Relaxed),
            user_data_layout = c[4],
            slot_missing = c[5],
            slot_typed = c[6],
            slot_unmapped = c[7],
            host_word = c[8],
            empty_texture_srv = EMPTY[0].load(Relaxed),
            empty_texture_uav = EMPTY[1].load(Relaxed),
            empty_placed = EMPTY[2].load(Relaxed),
            empty_console_sampler = EMPTY[3].load(Relaxed),
            empty_sampler_refused = EMPTY[4].load(Relaxed),
            empty_other = EMPTY[5].load(Relaxed),
            "Metal compute: outcomes so far (slot_* count dispatches that ran with an empty heap slot)"
        );
    }
}

/// A title pipeline as a Metal compute pipeline.
pub(crate) struct MetalCompute {
    pub(crate) pso: ComputePipeline,
    pub(crate) threadgroup: [u64; 3],
    pub(crate) image_stores: bool,
    /// Its code can store to buffer memory (true when not known).
    pub(crate) stores: bool,
    /// Top-level byte offsets of its `TableUav` and `Uav` root slots, for
    /// the indirect interval overlap guard.
    pub(crate) uav_table_offsets: Vec<u32>,
    pub(crate) uav_root_offsets: Vec<u32>,
    /// An empty top-level argument buffer of its root signature.
    pub(crate) top_level: TopLevel,
    /// Opt-in shader capture (W12-314, #5906 V5): the MSC and Direct MSL artifacts of the
    /// program, only when `metal_shader_capture::enabled()`; `None` in steady state.
    pub(crate) capture_pair: Option<super::metal_shader_capture::CapturePair>,
    /// The `VICTORY_AB` side this pipeline serves ([`ab_shader`]); `None`: the ordinary one.
    pub(crate) ab_side: Option<u8>,
    /// Whether this `VICTORY_AB` paired program's A and B sides differ (`Pairing::Paired { differ: true }`).
    /// Used by Part B per-hash GPU profiling to isolate only differing shaders.
    pub(crate) ab_differ: bool,
    /// The compatibility flags MSC converted its code with when not the run's (a
    /// `VICTORY_MSC_COMPAT_FLAGS` side, a program `VICTORY_MSC_BOUNDS_SHADERS` lists); `None`
    /// for the run's and for direct MSL ([`ab_bounds_checked`]).
    pub(crate) msc_compat: Option<u32>,
}

/// One compute dispatch as recorded into a title list: everything resolved
/// at record time (root arguments are, as on the console), run when the
/// list is submitted ([`MetalBackend::run`]).
#[derive(Clone)]
pub(crate) struct MetalCmd {
    pub(crate) pso: Arc<MetalCompute>,
    /// Heap buffers live as long as the title's heaps: shared, not
    /// retained again (a retain and a release are calls into the host).
    pub(crate) heap: Option<Arc<Buffer>>,
    pub(crate) sampler_heap: Option<Arc<Buffer>>,
    /// Exact view-heap slots, or None when the shader can compute its indices.
    pub(crate) heap_slots: Option<Vec<u32>>,
    pub(crate) deferred_slots: Vec<super::metal_submit_plan::DeferredSlot>,
    pub(crate) top: Vec<u8>,
    pub(crate) grid: ComputeGrid,
    /// One-view tables: (offset in `top` of the table's address, its one
    /// entry), written into the submission's table ring when run.
    pub(crate) tables: Vec<(u32, DescriptorEntry)>,
    pub(crate) shader: Arc<Shader>,
    pub(crate) ambient: Option<super::metal_ambient::AmbientDispatch>,
    pub(crate) depth_images: super::metal_depth_sync::DepthImageSlots,
    pub(crate) trace_uavs: Vec<super::metal_render_trace::WriteKey>,
    pub(crate) guest_roots: Vec<super::metal_guest::GuestRoot>,
    /// Constant windows, bound at each submission (`metal_const_window`).
    pub(crate) const_windows: super::metal_const_window::StageWindows,
    pub(crate) indirect_writes: Option<Vec<super::metal_submit_plan::ComputeWriteBinding>>,
    /// `VICTORY_METAL_PARTICLE_CONCURRENT`: what the shader does through
    /// each view-heap slot of its bound tables
    /// ([`super::metal_ccs_summary::SlotAccess`]); `None` with the switch
    /// off or when the program's accesses do not trace.
    pub(crate) slot_access: Option<Arc<super::metal_ccs_summary::SlotAccess>>,
    /// A dispatch with no exact slot list (`heap_slots` `None` because its
    /// heap reads do not resolve): with `VICTORY_METAL_RT_RESOLVE_EXACT`, a
    /// ray-resolve program's slots it may store through
    /// ([`super::metal_ccs_summary::write_binding_slots`]), for its write
    /// set alone (`metal_ccs_hazards::collect_writes`); with
    /// `VICTORY_METAL_CCS_EXTENDED` (E2), any other compute program's slots
    /// of every binding ([`super::metal_ccs_summary::binding_slots`]), for
    /// its full access list too when `metal_ccs_hazards::reads_listed`;
    /// with `VICTORY_METAL_4E7B_SPLIT_READS`, those or, for a program with an
    /// unnamed buffer access, its store slots
    /// ([`super::metal_ccs_summary::split_binding_slots`]).
    /// `None` otherwise, or when an access cannot be named.
    pub(crate) binding_slots: Option<Vec<u32>>,
    /// `VICTORY_METAL_RT_RESOLVE_BATCH`: a ray-resolve dispatch's slots of
    /// every binding and its store-only slots
    /// ([`super::metal_ccs_summary::resolve_slots`]), read only for the
    /// `RT_RESOLVE_BATCH_HEAD` encoder (`metal_ccs_hazards::collect_planned`,
    /// its forced hoist guard too): the access list of a
    /// dispatch with no exact one (`heap_slots`), and with either list which
    /// slots take plain stores; `None` otherwise, or when some buffer access
    /// cannot be named that way.
    pub(crate) resolve_slots: Option<super::metal_ccs_summary::ResolveSlots>,
    /// `VICTORY_RT_GPU_PROBE`: probes of the top levels encoded right after
    /// this (lifted) dispatch in its encoder; `None` with the switch off.
    pub(crate) rt_probe: Option<Arc<crate::rt_gpu_probe::Launch>>,
    /// `VICTORY_RT_USE_HEAPS`: what this (lifted) dispatch's encoder makes
    /// resident, once; `None` with the switch off or for a dispatch not lifted.
    pub(crate) rt_uses: Option<Arc<crate::rt_use_heaps::UseSet>>,
    /// `VICTORY_METAL_BARRIER_ACCESS_CENSUS`: `(list_handle, op_index)` of this
    /// dispatch in its recording command list; `None` with the switch off.
    pub(crate) barrier_access: Option<(Arc<super::metal_barrier_access::ListHandle>, u32)>,
    /// `VICTORY_METAL_DEPS_CENSUS=1`: unexact class (`T`/`B`/`W`) and resolved
    /// named binding slots for unexact dispatches; `None` when off or exact.
    pub(crate) census_info: Option<Box<super::metal_deps_census::CensusComputeInfo>>,
}

#[derive(Clone)]
pub(crate) enum ComputeGrid {
    Direct([u32; 3]),
    Indirect(super::metal_render::MetalIndirectArgs),
}

/// Memory for the one-view tables of a submission (resident, GPU reads it
/// in place); reused from the start by every submission, which is safe
/// because a submission is waited for before the next one runs.
pub(crate) struct Ring {
    pub(crate) buffer: Buffer,
    pub(crate) entries: *mut DescriptorEntry,
    pub(crate) capacity: usize,
}
// Only touched under the ring lock.
unsafe impl Send for Ring {}

#[derive(Default)]
struct PendingResidency {
    permanent: Vec<victory_metal::ResidencyAllocation>,
    removable: Vec<victory_metal::ResidencyAllocation>,
}

impl PendingResidency {
    fn flush(&mut self, residency: &victory_metal::ResidencySet) -> usize {
        let count = self.permanent.len() + self.removable.len();
        // Their causes were counted when they were queued.
        let _credited = victory_metal::credited_adds();
        residency.add(&self.permanent);
        residency.add_removable(&self.removable);
        self.permanent.clear();
        self.removable.clear();
        count
    }
}

pub(crate) struct MetalBackend {
    pub(crate) device: Device,
    recommended: u64,
    wrapped_snapshot: Arc<AtomicU64>,
    pressure_hint: Arc<AtomicU64>,
    pub(super) allocation_gate: Arc<Mutex<()>>,
    pub(crate) queue: Queue,
    pub(crate) chunks: Mutex<Chunks>,
    pub(super) pso_compiler: Compiler,
    archive_saver: ArchiveSaver,
    pub(super) compiler: Arc<PipelineCompiler>,
    pub(super) graphics: GraphicsPipelines,
    pub(super) used_shaders: Arc<UsedShaders>,
    pub(super) used_graphics: Arc<UsedGraphics>,
    pub(super) pso_manifest: Arc<PsoManifest>,
    /// Metal view heaps (bind point 0), by title heap object.
    heaps: Mutex<MetalHeaps>,
    /// Monotonic descriptor-heap epoch; bumped before any alias/remap rewrite
    /// or heap invalidation (elided in `refresh_texture_aliases_locked` under
    /// `VICTORY_METAL_PENDING_OFFLOCK_V2=1` only when zero records were
    /// invalidated and zero alias cells were rewritten).
    pub(super) heap_epoch: Arc<AtomicU64>,
    view_snapshots: super::metal_plan_scratch::ViewSnapshotCache<HeapViewSnapshots>,
    /// Title memory by address (`SLOT_MEMORY`): directory, faults, views.
    memory: super::metal_memory::MetalMemory,
    retired_title: Mutex<victory_metal::retire::Retirement<RetiredTitleBacking>>,
    guest_remaps: Mutex<GuestRemaps>,
    guest_changes: AtomicBool,
    // A recorded list can still hold a snapshot after the last submitted
    // command has completed. Seal these once no recorded buffers name them.
    guest_backings: Mutex<Vec<RetiredTitleBacking>>,
    /// Texture buffer views for typed buffer views, by (title address,
    /// bytes, DXGI format): the entry to write (it keeps the view alive).
    typed: Mutex<HashMap<(u64, u64, u32), (victory_metal::texture::Texture, DescriptorEntry)>>,
    /// W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4`): monotonic generation bumped
    /// under `self.typed` lock on every eviction/removal from `self.typed`.
    pub(super) typed_evict_gen: AtomicU64,
    /// W12-290 (`VICTORY_METAL_ORDINARY_FLAT_V5=1`): last 3D frame index at
    /// which `SlotFactsTable::rotate_probed_epoch()` ran under `HeapsGuard`.
    last_probed_epoch_frame: AtomicU64,
    /// W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4=1`): persistent cross-boundary
    /// `FAST_WINDOWS` + `FAST_RADIX` behind a leaf mutex so pressure reclaim,
    /// `retire_title_backing`, and shutdown can drop all `Buffer` clones before
    /// `Chunks::evict_lru` / `has_evictable` runs.
    persistent_windows: Mutex<super::metal_ordinary_fast_v4::PersistentWindows<Buffer>>,
    /// Title textures by resource object (`None`: could not be made), the
    /// title-filled placed ones also by the memory they were filled from.
    pub(crate) textures: Mutex<super::metal_retire::TextureMap<Arc<super::metal_texture::MetalTexture>>>,
    pub(super) texture_heaps: Mutex<super::metal_texture_heap::TextureHeaps>,
    /// Resident empty texture heaps made off the submission path.
    pub(super) spare_heaps: Option<super::metal_spare_heaps::SpareHeaps>,
    pub(super) texture_denials: Mutex<super::metal_texture_heap::TextureFailures>,
    /// Title memory remapped or released since the last boundary, for the
    /// textures made from it (`evict_remapped_textures`).
    pub(super) texture_remaps: Mutex<super::metal_remap_queue::RemapQueue<super::metal_retire::TextureRemap>>,
    /// Orders remaps against the textures made from that memory.
    pub(super) texture_remap_seq: AtomicU64,
    /// `VICTORY_METAL_DIRTY_HEAP_BOUNDARY`: the newest `texture_remap_seq`
    /// a take of `texture_remaps` has emptied, and the producers announced
    /// before locking `texture_remaps`.
    pub(super) texture_remaps_taken: super::metal_boundary_dirty::RemapGate,
    /// Textures a remap took out, until they may go to retirement.
    pub(super) remap_retired: Mutex<super::metal_retire::RemapRetirement<Arc<super::metal_texture::MetalTexture>>>,
    pub(super) allocation_generation: AtomicU64,
    /// Title-filled textures (glyph atlases, video frames, streamed pages)
    /// checked for CPU-side updates in unified console memory.
    pub(crate) title_refresh: Arc<Mutex<super::metal_texture::TitleTextureRefresh>>,
    pub(crate) texture_uploads: Mutex<()>,
    pub(super) recorded_uploads: Mutex<HashMap<usize, std::sync::Weak<super::metal_texture::MetalTexture>>>,
    pub(super) changed_color_targets: Arc<super::metal_texture::ChangedTextureAddresses>,
    /// Old `gpuResourceID`s of trimmed textures that regrew to full chain,
    /// whose live heap slots must be re-encoded via `HeapViews.texture_cells`.
    pub(super) pending_regrow_rebind: super::metal_texture::ChangedTextureAddresses,
    /// Cached trimmed textures with a view regrow's replacement waiting for
    /// its regrow copy (`MetalBackend::promote_filled_regrows`).
    pub(super) regrow_waiting: Mutex<Vec<Arc<super::metal_texture::MetalTexture>>>,
    /// Regrows in the cache whose old slots wait for a submit boundary
    /// (`MetalBackend::release_held_regrows`).
    pub(super) regrow_held: Mutex<Vec<super::metal_texture::HeldRegrow>>,
    pub(super) texture_writes: Arc<Mutex<super::metal_texture::TextureWrites>>,
    /// Textures whose parked provisional slots wait to be made again
    /// (`VICTORY_METAL_PROVISIONAL_INDEX`, [`Self::refresh_evicted_slots_locked`]).
    pub(super) provisional_woken: Arc<super::metal_provisional::WakeQueue>,
    /// Texture views keyed by their resolved Metal arguments, by the
    /// allocation they view (they go with it: `reclaim_retired`).
    pub(crate) views: Mutex<super::metal_retire::ViewCache<super::metal_texture::TextureViewKey, (victory_metal::Object, u64)>>,
    /// Depth and writeback views by texture ID, with a filter over the IDs
    /// (`metal_view_ids`; `VICTORY_METAL_PURE_TEX_FAST`).
    pub(super) depth_views: super::metal_view_ids::ViewsById<super::metal_texture::DepthView>,
    pub(super) writeback_views: super::metal_view_ids::ViewsById<super::metal_writeback::View>,
    pub(crate) null_textures: Mutex<HashMap<(u32, u32, bool), (victory_metal::texture::Texture, DescriptorEntry)>>,
    /// The shared null count the last boundary read (`make_wanted_nulls`).
    pub(super) nulls_seen: AtomicU64,
    /// Owned backing allocations to add before shaders dereference their IDs.
    pending_residency: Mutex<PendingResidency>,
    /// The one-view tables' memory; the lock also serializes submissions.
    pub(crate) ring: Mutex<Option<Ring>>,
    /// Staging ring for VS/MS/PS argument buffers and draw params.
    pub(crate) data_ring: Mutex<Option<super::metal_render::DataRing>>,
    pub(crate) fx: Mutex<super::metal_fx::MetalFxState>,
    /// Direct `CAMetalLayer` presenter for `PresentX`.
    pub(crate) presenter: Mutex<Option<super::metal_render::MetalPresenter>>,
    /// Sampler states by their D3D12 description words.
    samplers: Mutex<HashMap<[u32; 13], (victory_metal::sampler::SamplerState, DescriptorEntry)>>,
    /// The sampler states by their Metal description: D3D12 descriptions
    /// that differ only in what Metal does not keep (the LOD bias, which
    /// goes in the entry; a compare function with comparison off) share
    /// one. Apple7 samples wrong past 1024 distinct samplers (F8/F9).
    sampler_states: Mutex<HashMap<[u32; 11], victory_metal::sampler::SamplerState>>,
    /// The GPU detile kernels, compiled on first use (`None`: they failed).
    detiler: OnceLock<Option<super::metal_detile::Detiler>>,
    /// Rectangle clear and ResolveSubresource pipelines, built with their
    /// common formats on a thread of their own when the backend starts.
    pub(super) clear_resolve: OnceLock<victory_metal::Result<victory_metal::clear_resolve::ClearResolve>>,
}

#[derive(Default)]
struct MetalHeaps {
    /// By title heap address. Fx-hashed (M6 C3): every refreshed slot looks
    /// its heap up here once or more (boundary, pure pass, publication),
    /// tens of thousands of times a heavy frame under the heaps lock.
    heaps: crate::fx::Map<usize, MetalHeap>,
    /// Entries are plain data and can be shared by copies of a title record.
    encoded: HeapViews,
}

/// The part of [`MetalHeaps`] that releasing retired textures updates. A
/// caller that already holds the heaps lock lends it to admission.
#[derive(Default)]
pub(super) struct HeapViews {
    // MetalHeaps keys and physical destinations, including twin slots.
    texture_cells: super::metal_submit_plan::ViewReferences<(usize, u32)>,
    records: EncodedViews<DescriptorEntry>,
    by_id: super::metal_submit_plan::ViewReferences<[u32; 2]>,
    by_address: super::metal_submit_plan::ViewReferences<[u32; 2]>,
}

fn texture_id(entry: DescriptorEntry) -> Option<u64> {
    (entry.gpu_va == 0 && entry.texture_view_id != 0).then_some(entry.texture_view_id)
}

impl HeapViews {
    fn insert(&mut self, key: [u32; 2], view: EncodedView<DescriptorEntry>) {
        // Not while a regrow holds slots: its old texture's records keep
        // them naming it (`metal_texture::HeldRegrow`).
        if self.records.len() >= 65_536 && super::metal_texture::HELD_REGROWS.load(Ordering::Acquire) == 0 {
            self.records.clear();
            self.by_id = Default::default();
            self.by_address = Default::default();
        }
        let old = self.records.insert(key, view);
        self.by_id.replace(key, old.and_then(|v| texture_id(v.entry)), texture_id(view.entry));
        self.by_address.replace(key, old.and_then(|v| v.sampled_address), view.sampled_address);
    }
}

impl AsMut<HeapViews> for MetalHeaps {
    fn as_mut(&mut self) -> &mut HeapViews {
        &mut self.encoded
    }
}

type DepthHeapSnapshot = Arc<HashMap<u64, Arc<super::metal_texture::DepthHeapViews>>>;
type WritebackHeapSnapshot = Arc<HashMap<u64, Arc<super::metal_writeback::HeapViews>>>;
type HeapViewSnapshots = (DepthHeapSnapshot, WritebackHeapSnapshot);

/// The view heaps under one heaps lock ([`MetalBackend::slot_probe`]): the
/// hazard planner's slot probes of one dispatch. Each probe reads `read` of
/// the slot's view under the views lock ([`crate::descriptor::read_view_at`]),
/// so no view (and no resource pointer of one) outlives either lock.
pub(super) struct SlotProbe<'a> {
    heaps: HeapsGuard<'a>,
}

/// A title view heap as Metal Shader Converter descriptor entries, in
/// memory of our own the GPU reads in place. Slots are refreshed when a
/// shader that reads them is bound ([`MetalBackend::refresh_slot`]).
pub(crate) struct MetalHeap {
    pub(crate) buffer: Arc<Buffer>,
    freshness: Arc<MetalSlotCache>,
    entries: *mut DescriptorEntry,
    count: u32,
    aliases: AliasSlots,
    /// What shaders read of the slots by number (`metal_memory::ViewTables`),
    /// made when the first such shader binds the heap.
    tables: Option<super::metal_memory::HeapTables>,
    /// Where the clamp slot, the twins and the title-memory run lie past
    /// the title's slots.
    layout: super::metal_memory::HeapLayout,
    /// Slots past `count` holding the unsigned twins of title slots
    /// ([`MetalBackend::half_twin`]).
    twins: super::metal_views::HalfTwins,
    depth_views: Arc<super::metal_texture::DepthHeapViews>,
    writeback_views: Arc<super::metal_writeback::HeapViews>,
    memory_slots: super::metal_retire::IntervalIndex,
    guest_slots: super::metal_retire::GuestSlots,
    gpu_slots: super::metal_retire::GuestSlots,
    evicted_slots: super::metal_submit_plan::RetrySlots,
    /// Slots left null because their texture was refused transiently.
    texture_retries: super::metal_texture_heap::TextureRetries,
    /// The records of slots holding texture entries (idle eviction).
    texture_keys: super::metal_tex_evict::SlotKeys,
    title: usize,
    provisional: super::metal_provisional::ProvisionalSlots,
    /// What each provisional slot's entry was made from
    /// ([`provisional_levels`]).
    provisional_tokens: crate::fx::Map<u32, super::metal_texture::ProvisionalToken>,
    /// Slots the pure pass wrote with a pool buffer entry, with
    /// `VICTORY_METAL_PURE_INDEX` (`metal_pure_slots::Index`): with `1` in
    /// place of their `gpu_slots` records; a pool section's retirement
    /// nulls those whose entry names it.
    pool_marked: super::metal_pure_slots::SlotBits,
    /// The pure pass's slots' title ranges, with the pure index on
    /// in place of their `guest_slots` records (shadow: beside them); the
    /// remap re-encode asks both.
    pool_ranges: super::metal_pure_slots::PoolRanges,
    view_same: super::metal_view_same::HeapViewSame,
    /// `VICTORY_METAL_LOCKFREE_FACTS` (W12-236): the lock-free facts of the
    /// slots below the title-memory run, marked at every write of a slot's
    /// entry or keys and refilled as the heaps lock goes
    /// ([`MetalHeap::close_facts`]). Empty with the switch off.
    facts: super::metal_lockfree_facts::FactsSink,
    /// `VICTORY_METAL_ORDINARY_FLAT_V5` (W12-276): dense 1-byte-per-slot
    /// `SlotTag + DirtySideMask` table (~1.19 MiB for 1.245M slots). Empty (0 B)
    /// when the switch is off.
    slot_meta: super::metal_ordinary_flat_v5::SlotMetaTable,
}

// Keep the title's large sparse heaps cheap to initialize.
const STAMP_PAGE_SIZE: usize = 1024;

pub(crate) struct MetalSlotCache {
    buffer: Arc<Buffer>,
    /// Lined with `VICTORY_METAL_DEFERRED_ORDINARY_V3=1`.
    pages: Box<[OnceLock<super::metal_deferred_ordinary_v3::StampPage>]>,
    count: u32,
    table_roots: OnceLock<super::metal_memory::TableRoots>,
    memory_base: u32,
    twins: Box<[OnceLock<Box<[TwinStamp]>>]>,
    /// The heap's given twin slots, by title slot (`MetalHeap::twins`).
    given_twins: Arc<super::metal_views::TwinSnapshot>,
    /// `VICTORY_METAL_PENDING_STAMPS=shadow`: the stamps pending writes
    /// would publish, kept apart (pages made on first use), invalidated
    /// with the real ones.
    shadow: Box<[OnceLock<super::metal_deferred_ordinary_v3::StampPage>]>,
    /// `VICTORY_METAL_RECORD_PREP2`: answers the title's threads prepared
    /// at Close (pages made on first use; no directory while it cannot run).
    prep: Box<[OnceLock<Box<[super::metal_record_prep2::PrepCell]>>]>,
    /// W12-238 `VICTORY_METAL_LOCKFREE_HEAP_WT`: the heap's write-through
    /// cells (the ones its `facts` sink marks), for the title's threads.
    wt: OnceLock<Arc<super::metal_lockfree_heap_wt::WtTable>>,
    /// #5918 `VICTORY_METAL_STALE_SLOTS`: the stale bits, marked by every
    /// write through this cache (made only with the lever on).
    stale: Option<super::metal_stale_slots::StaleSlots>,
}

#[derive(Default)]
struct TwinStamp {
    key: AtomicU64,
    slot: std::sync::atomic::AtomicU32,
}

impl MetalSlotCache {
    fn new(buffer: Arc<Buffer>, count: u32, memory_base: u32, given_twins: Arc<super::metal_views::TwinSnapshot>) -> Self {
        Self {
            buffer,
            pages: (0..(memory_base as usize).div_ceil(STAMP_PAGE_SIZE)).map(|_| OnceLock::new()).collect(),
            count,
            table_roots: OnceLock::new(),
            memory_base,
            twins: (0..(count as usize).div_ceil(STAMP_PAGE_SIZE)).map(|_| OnceLock::new()).collect(),
            given_twins,
            shadow: (0..(memory_base as usize).div_ceil(STAMP_PAGE_SIZE)).map(|_| OnceLock::new()).collect(),
            prep: (0..super::metal_record_prep2::prep_pages(
                super::metal_record_prep2::can_run() || super::metal_cbv_wt::enabled(), memory_base as usize, STAMP_PAGE_SIZE))
                .map(|_| OnceLock::new()).collect(),
            wt: OnceLock::new(),
            stale: super::metal_stale_slots::active().then(|| super::metal_stale_slots::StaleSlots::new(memory_base)),
        }
    }

    /// #5918: the stale bits, with the lever on.
    pub(super) fn stale_slots(&self) -> Option<&super::metal_stale_slots::StaleSlots> {
        self.stale.as_ref()
    }

    /// #5918: a stamp write past this cache's API (source b).
    #[inline]
    fn mark_stale(&self, index: u32) {
        super::metal_stale_slots::marked(self.stale.as_ref(), index);
    }

    /// Slot `index`'s prepared answer cell, if its page was made.
    fn prep_cell(&self, index: u32) -> Option<&super::metal_record_prep2::PrepCell> {
        if index >= self.memory_base { return None; }
        let index = index as usize;
        self.prep.get(index / STAMP_PAGE_SIZE)?.get()?.get(index % STAMP_PAGE_SIZE)
    }

    /// Slot `index`'s prepared answer cell, its page made if need be.
    fn prep_cell_made(&self, index: u32) -> Option<&super::metal_record_prep2::PrepCell> {
        if index >= self.memory_base { return None; }
        let index = index as usize;
        let page = self.prep.get(index / STAMP_PAGE_SIZE)?.get_or_init(|| {
            (0..STAMP_PAGE_SIZE).map(|_| super::metal_record_prep2::PrepCell::default()).collect()
        });
        page.get(index % STAMP_PAGE_SIZE)
    }

    fn shadow_stamp(&self, index: u32) -> Option<crate::descriptor::SlotStampRef<'_>> {
        if index >= self.memory_base { return None; }
        let index = index as usize;
        self.shadow[index / STAMP_PAGE_SIZE].get()?.get_ref(index % STAMP_PAGE_SIZE)
    }

    /// Whether slot `index` takes a stamp (title slots below the memory base).
    fn stampable(&self, index: u32) -> bool {
        index < self.memory_base
    }

    fn twin_choice(&self, index: u32, key: [u32; 2]) -> Option<u32> {
        let index = index as usize;
        let stamp = self.twins.get(index / STAMP_PAGE_SIZE)?.get()?.get(index % STAMP_PAGE_SIZE)?;
        let packed = u64::from(key[0]) | (u64::from(key[1]) << 32);
        if stamp.key.load(Ordering::Acquire) != packed { return None; }
        let slot = stamp.slot.load(Ordering::Relaxed);
        (stamp.key.load(Ordering::Acquire) == packed).then_some(slot)
    }

    fn remember_twin(&self, index: u32, key: [u32; 2], slot: u32) {
        let index = index as usize;
        let page = self.twins[index / STAMP_PAGE_SIZE].get_or_init(|| {
            (0..STAMP_PAGE_SIZE).map(|_| TwinStamp::default()).collect()
        });
        let stamp = &page[index % STAMP_PAGE_SIZE];
        stamp.key.store(0, Ordering::Release);
        stamp.slot.store(slot, Ordering::Relaxed);
        stamp.key.store(u64::from(key[0]) | (u64::from(key[1]) << 32), Ordering::Release);
    }

    fn mark_ahead(&self, index: u32) {
        if let Some(stamp) = self.stamp(index) { stamp.mark_ahead(); }
    }

    /// W12-149: hints slot `index`'s stamp lines (none read or changed).
    fn prefetch_stamp(&self, index: u32) {
        if let Some(stamp) = self.stamp(index) {
            let (at, size) = stamp.as_prefetch_bounds();
            super::metal_ordinary_memo::prefetch(at);
            super::metal_ordinary_memo::prefetch(at.wrapping_add(size - 1));
        }
    }

    fn stamp(&self, index: u32) -> Option<crate::descriptor::SlotStampRef<'_>> {
        if index >= self.memory_base { return None; }
        let index = index as usize;
        self.pages[index / STAMP_PAGE_SIZE].get()?.get_ref(index % STAMP_PAGE_SIZE)
    }

    pub(crate) fn invalidate(&self, index: u32) {
        super::metal_stale_slots::invalidate([self.stamp(index), self.shadow_stamp(index)], self.stale.as_ref(), index);
    }

    /// Invalidates slot `index` only when its stamp currently holds a
    /// non-zero epoch, avoiding redundant Release RMWs on slots already
    /// invalidated by `note_title_write` while preserving seqlock safety for
    /// any concurrent reader observing a live stamp.
    pub(crate) fn invalidate_if_published(&self, index: u32) {
        super::metal_stale_slots::invalidate_if_published([self.stamp(index), self.shadow_stamp(index)], self.stale.as_ref(), index);
    }

    pub(crate) fn note_title_write(&self, index: u32, handle: u64) {
        super::metal_stale_slots::note_title_write([self.stamp(index), self.shadow_stamp(index)],
            crate::descriptor::record_key(handle), self.stale.as_ref(), index);
    }

    fn publish(&self, index: u32, key: [u32; 2], epoch: u64, memory: Option<crate::descriptor::SlotMemory>, scope: crate::descriptor::SlotScope) {
        let index = index as usize;
        let page = self.pages[index / STAMP_PAGE_SIZE]
            .get_or_init(|| super::metal_deferred_ordinary_v3::StampPage::for_mode(STAMP_PAGE_SIZE));
        if let Some(stamp) = page.get_ref(index % STAMP_PAGE_SIZE) {
            stamp.publish_scoped(key, epoch, memory, scope);
        }
        // The shadow table stands for the table `on` would have: every
        // stamp published here replaces a shadow one too.
        if let Some(shadow) = self.shadow[index / STAMP_PAGE_SIZE].get().and_then(|p| p.get_ref(index % STAMP_PAGE_SIZE)) {
            shadow.publish_scoped(key, epoch, memory, scope);
        }
        super::metal_stale_slots::marked(self.stale.as_ref(), index as u32);
    }

    fn publish_shadow(&self, index: u32, key: [u32; 2], epoch: u64, memory: Option<crate::descriptor::SlotMemory>, scope: crate::descriptor::SlotScope) {
        let index = index as usize;
        let page = self.shadow[index / STAMP_PAGE_SIZE].get_or_init(|| {
            super::metal_deferred_ordinary_v3::StampPage::new_with_flat_v5(
                STAMP_PAGE_SIZE,
                false,
                super::metal_ordinary_flat_v5::on(),
            )
        });
        if let Some(stamp) = page.get_ref(index % STAMP_PAGE_SIZE) {
            stamp.publish_scoped(key, epoch, memory, scope);
        }
    }
}

/// The exact record read out of the title slot. Decode it on demand for
/// the view tables, freshness scope, and Metal entry.
struct SlotRecord {
    key: Option<[u32; 2]>,
    /// `VICTORY_METAL_VIEW_CONST_FAST`, read once by the loop that made the record.
    const_fast: bool,
    resolved: std::cell::OnceCell<Option<((crate::descriptor::View, Option<u64>), SlotFacts)>>,
    scope: Option<SlotScope>,
}

/// What a slot's view reads of the title resource it names, read with the
/// view under the views lock ([`crate::descriptor::view_with_at`]): the
/// title's release of the resource may run once the lock is let go, so
/// the pure pass and the refresh-ahead helper read these, never the
/// resource behind the view's clone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SlotFacts {
    /// A shader or unordered view's buffer: its memory and size (`None`: a texture, or no resource).
    buffer: Option<(u64, u64)>,
    /// The view's table entry ([`table_entry`]).
    table: (u64, u32),
}

impl SlotRecord {
    fn new(key: Option<[u32; 2]>) -> Self {
        Self::with_mode(key, crate::descriptor::view_const_fast())
    }

    /// [`Self::new`] with `VICTORY_METAL_VIEW_CONST_FAST` given: a loop over
    /// many slots reads the switch once ([`crate::descriptor::view_const_fast`]).
    fn with_mode(key: Option<[u32; 2]>, const_fast: bool) -> Self {
        Self { key, const_fast, resolved: std::cell::OnceCell::new(), scope: None }
    }

    fn resolved(&self) -> Option<&((crate::descriptor::View, Option<u64>), SlotFacts)> {
        self.resolved.get_or_init(|| {
            let [index, generation] = self.key?;
            let (view, (address, facts)) = crate::descriptor::view_with_at(self.const_fast, index, generation, SlotFacts::read)?;
            Some(((view, address), facts))
        }).as_ref()
    }

    /// The view and its sampled alias address. The view's clone names a
    /// resource that may be released by now: read it through [`Self::facts`].
    fn resolve(&self) -> Option<&(crate::descriptor::View, Option<u64>)> {
        self.resolved().map(|(resolved, _)| resolved)
    }

    /// [`Self::resolve`] if it ran already.
    fn cached(&self) -> Option<Option<&(crate::descriptor::View, Option<u64>)>> {
        self.resolved.get().map(|resolved| resolved.as_ref().map(|(resolved, _)| resolved))
    }

    /// What the view read of its resource while it was alive (default: no view).
    fn facts(&self) -> SlotFacts {
        self.resolved().map(|(_, facts)| *facts).unwrap_or_default()
    }
}

/// Off-lock staged texture revalidation state for `VICTORY_METAL_PENDING_OFFLOCK_V2`.
struct OfflockV2Pre {
    resource: usize,
    remap_seq: u64,
    tex_gen: super::metal_pending_offlock_v2::TexGenStamp,
}

/// A pending title slot taken before the boundary's heaps lock
/// (`VICTORY_METAL_HS_STAGE_UNLOCKED` / `VICTORY_METAL_PENDING_OFFLOCK_V2`).
struct PreSlot {
    index: u32,
    key: Option<[u32; 2]>,
    /// Decoded before the lock; kept under it while the key is unchanged.
    record: SlotRecord,
    /// shadow: the entry made before the lock, and whether it was provisional.
    unlocked: Option<(DescriptorEntry, bool)>,
    /// W12-260: off-lock staged texture revalidation state.
    offlock_v2: Option<OfflockV2Pre>,
}

/// The title texture a view's entry is made from (`encode_slot_indexed`).
fn view_texture(view: &crate::descriptor::View) -> Option<crate::object::This> {
    use crate::descriptor::View;
    match view {
        View::Shader(r, _) | View::Unordered(r, _, _) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
            Some(*r as crate::object::This)
        }
        View::Placed(_, resource, desc) if desc[1] != 1 => {
            crate::resource::texture_at(super::metal_views::placed_address(desc), resource)
        }
        _ => None,
    }.filter(|r| !r.is_null())
}

pub(crate) type SlotRequest = (&'static crate::descriptor::Heap, u32, u64);
type SlotResult = Option<(Arc<Buffer>, Option<super::metal_heap::Missing>)>;
type SlotPublication = ([u32; 2], Option<SlotMemory>, SlotScope);

/// What the helper's rest writes for one pool batch did
/// (`MetalBackend::write_rest_ahead`): the (heap, slot) it published, and
/// whether the submit thread had taken the list.
struct RestWrite {
    published: crate::fx::Set<(usize, u32)>,
    late: bool,
}

#[derive(Default)]
pub(super) struct BoundaryScratch {
    plan: super::metal_submit_plan::BoundarySlots,
    pending_publish: Vec<(usize, u32, SlotPublication)>,
    publish: Vec<(usize, u32, SlotPublication)>,
    pure_pages: Option<Box<super::metal_pure_page_cache::PurePageCache>>,
    /// W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4`): submit-thread `TypedMirror`
    /// and off-lock pre-resolution scratch buffers.
    typed_mirror: super::metal_ordinary_fast_v4::TypedMirror,
    offlock_pre: Vec<(usize, super::metal_ordinary_fast_v4::PreResolvedMeta)>,
    offlock_handled: Vec<bool>,
    /// The live entries at the slots of the submission's constant windows,
    /// read after the boundary's last slot write (`metal_const_window`).
    pub(super) windows: super::metal_const_window::Entries,
    /// W12-310 (`VICTORY_METAL_PARALLEL_SYNC_HEAP`): reusable parallel sync-heap scratch.
    par_sync: parallel_sync_heap::ParSyncScratch,
}

struct SlotWrite {
    entry: DescriptorEntry,
    missing: Option<super::metal_heap::Missing>,
    guest_miss: super::metal_guest_fallback::GuestMiss,
    scope: SlotScope,
    entry_written: bool,
}

struct ResolvedSlot {
    key: Option<[u32; 2]>,
    entry: DescriptorEntry,
    sampled_address: Option<u64>,
    missing: Option<super::metal_heap::Missing>,
    provisional: Option<u64>,
    provisional_token: Option<super::metal_texture::ProvisionalToken>,
    denied: bool,
    shown_nothing: Option<super::metal_picture::Count>,
    guest: SlotGuest,
}

struct LiveGuardEnv {
    aliases_clean: bool,
    pending_offlock_v2: super::metal_pending_offlock_v2::Mode,
}

impl super::metal_view_same::GuardEnv for LiveGuardEnv {
    type MappingVersion = u64;

    fn buffer_bytes(&self, resource: usize) -> Option<(usize, u64)> {
        crate::resource::buffer_bytes(resource as crate::object::This).map(|(p, w)| (p as usize, w))
    }

    fn mapping_version(&self, at: u64, len: u64) -> Option<u64> {
        crate::watch::mapping_version_sum(at as usize, len as usize)
    }

    fn range_memory(&self, at: u64, len: u64) -> SlotMemory {
        SlotMemory::for_range(at, len)
    }

    fn texture_epoch(&self, bucket: usize) -> u64 {
        super::metal_retire::texture_epoch(bucket)
    }

    fn aliases_clean(&self) -> bool {
        self.aliases_clean
    }

    fn texture_gen_holds(&self, key: usize, stamp: super::metal_pending_offlock_v2::TexGenStamp) -> bool {
        super::metal_pending_offlock_v2::texture_gen_holds(key, stamp)
    }

    fn pending_offlock_v2_on(&self) -> bool {
        self.pending_offlock_v2.is_active()
    }
}

/// L1c `VICTORY_METAL_ORDINARY_VIEW_SAME` (`1` or `shadow`) for one
/// deferred ordinary refresh (`refresh_slots_locked`).
struct OrdinaryViewSame<'a> {
    /// Taken after the boundary's remap and alias phases (`boundary_slots`).
    setup: super::metal_view_same::DeferredSetup,
    pending_offlock_v2: super::metal_pending_offlock_v2::Mode,
    /// With the frame profile on: the slots the boundary's pending phase wrote.
    after_pending: Option<&'a crate::fx::Set<(usize, u32)>>,
}

fn effective_guard_kind(
    guard: super::metal_view_same::ViewGuard,
    heap: &MetalHeap,
    index: u32,
) -> super::metal_view_same::GuardKind {
    use super::metal_view_same::{GuardKind, ViewGuard};
    match guard {
        ViewGuard::Static => GuardKind::Static,
        ViewGuard::Texture { .. } => GuardKind::Texture,
        ViewGuard::Buffer { is_pool, .. } => {
            if is_pool || heap.pool_ranges.get(index).is_some() || heap.pool_marked.contains(index) {
                GuardKind::BufferPool
            } else {
                GuardKind::BufferDirect
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ViewSamePrediction {
    key: [u32; 2],
    key_matched: bool,
    entry: DescriptorEntry,
    table_as: (u64, u32),
    sampled_address: Option<u64>,
    guest_range: Option<(u64, u64)>,
    kind: super::metal_pending_fast::FastKind,
    guard_kind: super::metal_view_same::GuardKind,
    scope: SlotScope,
}

#[derive(Clone, Copy)]
struct ResolvedSummary {
    key: Option<[u32; 2]>,
    entry: DescriptorEntry,
    sampled_address: Option<u64>,
    missing: Option<super::metal_heap::Missing>,
    provisional: Option<u64>,
    denied: bool,
    shown_nothing: Option<super::metal_picture::Count>,
    guest_range: Option<(u64, u64)>,
    guest_miss: super::metal_guest_fallback::GuestMiss,
    window_guard: Option<(u64, u64, SlotMemory, bool)>,
}

/// The min-LOD clamp word `finish_write_record` writes for `entry`;
/// whether it changed (with `skip_unchanged`, else `false`).
fn finish_min_lod(heap: &mut MetalHeap, index: u32, entry: DescriptorEntry, skip_unchanged: bool) -> bool {
    let Some(tables) = &mut heap.tables else { return false };
    if skip_unchanged {
        tables.tables.set_min_lod_if_changed(index, view_min_lod(entry))
    } else {
        tables.tables.set_min_lod(index, view_min_lod(entry));
        false
    }
}

/// What `finish_write_record` resolved, for the same-entry check.
struct SameEntryFacts {
    key: Option<[u32; 2]>,
    entry: DescriptorEntry,
    sampled_address: Option<u64>,
    guest_range: Option<(u64, u64)>,
    missing: bool,
    provisional: bool,
    denied: bool,
}

struct TwinWrite {
    entry: DescriptorEntry,
    kept: bool,
    missing: bool,
    guest_miss: super::metal_guest_fallback::GuestMiss,
    entry_written: bool,
}

// The entries are only written under the heaps lock.
unsafe impl Send for MetalHeap {}

pub(super) static BACKEND: OnceLock<Option<MetalBackend>> = OnceLock::new();

fn system_limit(recommended: u64) -> u64 {
    victory_metal::retire::Budget::total_limit_bytes(recommended)
}

/// The slots of `heap`'s pool set whose entry names an address in one of
/// `ranges` (GPU address, length): what `gpu_slots.affected(ranges)` would
/// give for the pure pass's slots (`VICTORY_METAL_PURE_INDEX`).
fn pool_slots_naming(heap: &MetalHeap, ranges: &[(u64, u64)]) -> Vec<u32> {
    heap.pool_marked.iter().filter(|&slot| slot < heap.count).filter(|&slot| {
        // SAFETY: a title slot of this heap; CPU writes hold the heaps lock, as the caller does.
        let gpu = unsafe { heap.entries.add(slot as usize).read() }.gpu_va;
        gpu != 0 && ranges.iter().any(|&(start, len)| gpu >= start && gpu - start < len)
    }).collect()
}

static HARD_VRAM_LIMIT: OnceLock<u64> = OnceLock::new();

pub(crate) fn flush_archive_for_shutdown() {
    // First: a worker still translating (a runaway program, say) stops at its
    // next budget check, its job completes and wakes whoever waits for it, so
    // neither the submit thread's join below (it may wait for that job) nor
    // the compiler join step is held by it.
    victory_shader::budget::cancel_translations();
    if super::metal_shutdown::requested() {
        super::metal_splash_gate::cancel();
        crate::queue::stop_metal_submit();
    }
    super::metal_compile_hud::close();
    super::metal_telemetry::flush();
    let Some(Some(backend)) = BACKEND.get() else { return };
    static FLUSHED: OnceLock<()> = OnceLock::new();
    FLUSHED.get_or_init(|| {
        let start = Instant::now();
        let [flush, join, rest] = super::metal_shutdown::archive_deadlines(
            std::env::var("VICTORY_METAL_ARCHIVE_SHUTDOWN_SECS").ok().as_deref());
        shutdown_step("flush manifest and available archives", start + flush, || {
            backend.used_shaders.flush(true);
            backend.used_graphics.flush(true);
            backend.pso_manifest.flush(true);
            backend.archive_saver.stop_and_join();
            backend.compiler.flush_archives(true, false);
        });
        shutdown_step("join compiler workers", start + join, move || {
            backend.pso_compiler.close();
            // (bounded: the step ends before its deadline whatever a worker does)
            let until = (start + join).checked_sub(Duration::from_millis(250)).unwrap_or(start);
            backend.pso_compiler.join_workers_until(until);
        });
        shutdown_step("flush remaining archives", start + rest, || {
            // The first shutdown step may still be joining the saver after its deadline.
            backend.archive_saver.stop_and_join();
            backend.compiler.flush_archives(true, true);
        });
        STATS.log_shutdown();
    });
}

fn shutdown_step(name: &'static str, deadline: Instant, run: impl FnOnce() + Send + 'static) {
    let (done, finished) = std::sync::mpsc::channel();
    let worker = std::thread::Builder::new().name(format!("Metal shutdown: {name}"))
        .spawn(move || {
            run();
            let _ = done.send(());
        });
    match worker {
        Ok(_) if finished.recv_timeout(deadline.saturating_duration_since(Instant::now())).is_ok() => {}
        Ok(_) => tracing::warn!(step = name, "Metal archive shutdown step did not finish"),
        Err(error) => tracing::warn!(step = name, %error, "Metal archive shutdown step could not start"),
    }
}

/// The backend, made on first use when [`mode`] is not `Off`.
pub(crate) fn backend() -> Option<&'static MetalBackend> {
    BACKEND
        .get_or_init(|| {
            if mode() == Mode::Off {
                return None;
            }
            match MetalBackend::new() {
                Ok(b) => {
                    tracing::info!(device = %b.device.name(), "Metal backend ready");
                    // W12-70: the parallel submit workers start here, off any lock.
                    let _ = super::metal_par_submit::global();
                    // W12-310: pre-warm parallel sync-heap workers off any lock when enabled.
                    if super::metal_parallel_sync_heap::enabled() {
                        let _ = super::metal_parallel_sync_heap::global_pool();
                    }
                    if mode().renders() {
                        // Compiles the clear and resolve library and common
                        // pipelines off the submit path; it waits for this
                        // initialisation to finish first.
                        let warm = std::thread::Builder::new()
                            .name("metal-clear-resolve".into())
                            .spawn(|| {
                                victory_metal::thread_qos::own_thread_start();
                                if let Some(backend) = backend() {
                                    let _ = backend.clear_resolve();
                                }
                            });
                        if let Err(error) = warm {
                            tracing::warn!(%error, "Metal: could not start the ClearResolve warm-up");
                        }
                    }
                    // Native ray tracing (`VICTORY_RT=native`): before any
                    // view heap, which takes the slot entries it makes.
                    super::metal_rt_bridge::start(&b.device, &b.queue);
                    if b.spare_heaps.is_some() {
                        let spawned = std::thread::Builder::new().name("metal-spare-heaps".into()).spawn(|| {
                            // As every long-lived backend thread (t3/thread-qos).
                            victory_metal::thread_qos::own_thread_start();
                            if let Some(backend) = backend() && let Some(spares) = &backend.spare_heaps {
                                spares.run(&backend.device, |bytes| backend.admit_spare_heap(bytes));
                            }
                        });
                        if let Err(error) = spawned {
                            tracing::warn!(%error, "Metal: could not start the spare texture heap thread");
                        }
                    }
                    // `VICTORY_MEM_CENSUS=1`: the memory census thread (off: nothing starts).
                    super::metal_mem_census::start();
                    // SAFETY: the callback takes no arguments and accesses the static backend.
                    if unsafe { atexit(shutdown_backend) } != 0 {
                        tracing::warn!("Metal: could not register backend shutdown");
                    }
                    Some(b)
                }
                Err(e) => {
                    tracing::error!(error = %e, "Metal backend could not start (is victorymetal installed in this wine?)");
                    None
                }
            }
        })
        .as_ref()
}

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
}

extern "C" fn shutdown_backend() {
    // VICTORY_METAL_COMPILE_SPLASH_GATE: open the gate before the join, so
    // a present held behind the splash (or one still queued) does not wait
    // on a shutdown that is requested only after the join.
    super::metal_splash_gate::cancel();
    // Join the submit thread first: no native encode or retirement runs
    // past the shutdown. Device loss requests shutdown too; the title
    // refresh still stops below.
    crate::queue::stop_metal_submit();
    if let Some(Some(backend)) = BACKEND.get() {
        backend.title_refresh.lock().unwrap_or_else(|e| e.into_inner()).stop();
    }
    super::metal_shutdown::request();
}

impl MetalBackend {
    fn new() -> victory_metal::Result<Self> {
        if !victory_metal::sys::available() {
            return Err(victory_metal::Error("victorymetal.dll is not installed in this wine".into()));
        }
        let _pool = victory_metal::Pool::new();
        let device = Device::first()?;
        super::metal_async_queue::init_wrap_mode(&device, mode().renders());
        // VICTORY_METAL_TEXTURE_CLASSES=1: the residency commit observer, before the first commit.
        super::metal_texture_classes::init();
        let recommended = device.recommended_max_working_set_size();
        let hard_limit = *HARD_VRAM_LIMIT.get_or_init(|| victory_metal::retire::Budget::from_env().hard_limit_bytes(recommended));
        let mut chunks = Chunks::sparse(&device)?;
        chunks.set_title_resolver(super::title_memory::title_memory_resolve);
        chunks.set_hole_generation(|| [super::title_memory::title_memory_generation(), crate::watch::vm_generation()]);
        chunks.configure_admission(system_limit(recommended), hard_limit, super::metal_render::latest_submission);
        let ceiling = chunks.ceiling();
        let host = victory_metal::host::start(&device);
        let pin = victory_metal::host::pin_budget(ceiling.total);
        tracing::info!(recommended_mib = recommended >> 20, hard_limit_mib = ceiling.nonwrapped >> 20, system_limit_mib = ceiling.total >> 20,
            wrapped_budget_mib = ceiling.wrapped >> 20, wrapped_floor_mib = ceiling.wrapped_floor() >> 20,
            host_watched = host.is_some(), foreign_gpu_mib = host.map_or(0, |h| h.foreign_gpu() >> 20),
            host_wired_mib = host.map_or(0, |h| h.wired >> 20), host_free_mib = host.and_then(|h| h.available()).unwrap_or(0) >> 20,
            swap_used_mib = host.map_or(0, |h| h.swap_used >> 20), pin_budget_mib = pin.bytes >> 20, pin_limit = pin.limit.name(),
            "Metal VRAM admission ceiling");
        let wrapped_snapshot = chunks.wrapped_snapshot();
        let pressure_hint = chunks.pressure_hint();
        let allocation_gate = chunks.allocation_gate();
        let queue = device.new_queue(64)?;
        super::metal_async_queue::init_queue(&device, super::metal_render::open_cb_enabled());
        super::metal_async_queue::add_residency_set(&queue, chunks.residency());
        let spare_heaps = mode().renders().then(|| super::metal_spare_heaps::SpareHeaps::from_env(&device, &queue)).flatten();
        let compiler = Arc::new(PipelineCompiler::new(device.clone()));
        let mut pso_compiler = Compiler::from_env();
        pso_compiler.configure_device(&device);
        if mode().renders() && pso_compiler.async_enabled() && pso_compiler.shaders.enabled() {
            compiler.preload_graphics_archives(&mut pso_compiler);
        }
        let cache_dir = metal_cache_dir();
        let used_shaders = Arc::new(UsedShaders::open(
            cache_dir.as_ref().map(|dir| dir.join("used-pipelines.manifest")),
        ));
        let used_graphics = Arc::new(UsedGraphics::open(
            cache_dir
                .as_ref()
                .filter(|_| mode().renders())
                .map(|dir| dir.join("used-graphics-recipes.v1")),
        ));
        let pso_manifest = Arc::new(PsoManifest::open(
            cache_dir
                .as_ref()
                .filter(|_| mode().renders() && super::metal_pso_manifest::enabled())
                .map(|dir| dir.join("pso-manifest.v2")),
        ));
        STATS.start();
        Ok(Self {
            device,
            recommended,
            wrapped_snapshot,
            pressure_hint,
            allocation_gate,
            queue,
            chunks: Mutex::new(chunks),
            pso_compiler,
            archive_saver: ArchiveSaver::default(),
            compiler,
            graphics: GraphicsPipelines::default(),
            used_shaders,
            used_graphics,
            pso_manifest,
            heaps: Mutex::new(MetalHeaps::default()),
            heap_epoch: Arc::new(AtomicU64::new(1)),
            view_snapshots: Default::default(),
            memory: Default::default(),
            typed: Mutex::new(HashMap::new()),
            typed_evict_gen: AtomicU64::new(1),
            last_probed_epoch_frame: AtomicU64::new(0),
            persistent_windows: Mutex::new(Default::default()),
            retired_title: Mutex::new(victory_metal::retire::Retirement::new()),
            guest_remaps: Mutex::default(),
            guest_changes: AtomicBool::new(false),
            guest_backings: Mutex::default(),
            samplers: Mutex::new(HashMap::new()),
            sampler_states: Mutex::new(HashMap::new()),
            detiler: OnceLock::new(),
            clear_resolve: OnceLock::new(),
            ring: Mutex::new(None),
            data_ring: Mutex::new(None),
            fx: Mutex::new(super::metal_fx::MetalFxState::new()),
            presenter: Mutex::new(None),
            textures: Mutex::default(),
            texture_heaps: Mutex::default(),
            spare_heaps,
            texture_denials: Mutex::default(),
            texture_remaps: Mutex::default(),
            texture_remap_seq: AtomicU64::new(0),
            texture_remaps_taken: Default::default(),
            remap_retired: Mutex::default(),
            allocation_generation: AtomicU64::new(0),
            title_refresh: Arc::new(Mutex::new(if mode().renders() {
                super::metal_texture::TitleTextureRefresh::new()
            } else {
                Default::default()
            })),
            texture_uploads: Mutex::new(()),
            recorded_uploads: Mutex::default(),
            changed_color_targets: Default::default(),
            pending_regrow_rebind: super::metal_texture::ChangedTextureAddresses::without_tex_gen(),
            regrow_waiting: Mutex::default(),
            regrow_held: Mutex::default(),
            texture_writes: Default::default(),
            provisional_woken: Default::default(),
            views: Mutex::default(),
            depth_views: super::metal_view_ids::ViewsById::new(),
            writeback_views: super::metal_view_ids::ViewsById::new(),
            null_textures: Mutex::new(HashMap::new()),
            nulls_seen: AtomicU64::new(0),
            pending_residency: Mutex::default(),
        })
    }

    fn texture_retry_clock(&self) -> super::metal_texture_heap::RetryClock {
        super::metal_texture_heap::RetryClock {
            frame: super::metal_render::recording_frame(),
            generation: self.allocation_generation.load(Ordering::Acquire),
            breaker: victory_metal::retire::growth_blocked(),
        }
    }

    /// The submit thread's reclaim between submissions (no open buffer):
    /// retired textures and title memory, and wrappers under pressure, as
    /// at a submission boundary that encodes nothing.
    pub(crate) fn reclaim_on_submit_thread(&self) {
        let _pool = victory_metal::Pool::new();
        let _ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        self.process_guest_remaps();
        self.reclaim_retired();
        self.reclaim_wrapped_at_boundary(&super::metal_retire::HeapUse::default());
    }

    /// Runs the dispatches of one submission in order in one command buffer
    /// (a buffer barrier between dispatches) and waits for it: the title's
    /// fences may be signalled after this returns. False if it failed.
    pub(crate) fn run(&self, cmds: &[Arc<MetalCmd>]) -> bool {
        if cmds.is_empty() {
            return true;
        }
        if super::metal_shutdown::requested() { return false; }
        // The native submission path, which re-resolves old lists' guest arguments.
        let ops: Vec<_> = cmds.iter().cloned().map(super::metal_render::MetalOp::Compute).collect();
        self.submit_ops(&ops).is_some_and(|serial| {
            super::metal_render::wait_submission(serial);
            true
        })
    }

    /// Record only the identity of a heap; descriptor writes are visible
    /// when the recorded list executes.
    pub(crate) fn record_heap(&self, heap_ptr: usize) -> Option<Arc<Buffer>> {
        if heap_ptr == 0 { return None; }
        let heap = crate::descriptor::heap(heap_ptr as crate::object::This);
        if let Some(cache) = heap.metal_slots.get() {
            return Some(cache.buffer.clone());
        }
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::RecordHeap);
        self.heap_entry(&mut state.heaps, heap_ptr, heap.count()).map(|h| h.buffer.clone())
    }

    pub(crate) fn classify_slots(&self, requests: &[SlotRequest], deferred: &mut Vec<super::metal_submit_plan::DeferredSlot>) -> Vec<SlotResult> {
        requests.iter().map(|&(heap, index, handle)| {
            let ptr = std::ptr::from_ref(heap) as usize;
            if index >= heap.count() { return None; }
            // Keep hits as well, since a list can be executed again after
            // its descriptors have changed.
            deferred.push(super::metal_submit_plan::DeferredSlot { heap: ptr, index, handle, twin: None });
            self.fresh_slot((heap, index, handle)).or_else(|| {
                self.record_heap(ptr).map(|buffer| (buffer, None))
            })
        }).collect()
    }

    fn fresh_slot(&self, request: SlotRequest) -> SlotResult {
        self.fresh_slot_cache(request).map(|cache| (cache.buffer.clone(), None))
    }

    fn fresh_slot_cache(&self, (heap, index, handle): SlotRequest) -> Option<&'static MetalSlotCache> {
        let cache = heap.metal_slots.get()?;
        if index >= cache.count { return None; }
        let stamp = cache.stamp(index)?;
        let key = crate::descriptor::record_key(handle)?;
        stamp.holds_scoped(key, || self.heap_epoch.load(Ordering::Acquire)).then_some(cache)
    }

    fn slot_holds(&self, cache: &MetalSlotCache, index: u32, key: [u32; 2]) -> bool {
        cache.stamp(index).is_some_and(|stamp| stamp.holds_scoped(key, || self.heap_epoch.load(Ordering::Acquire)))
    }

    fn publish_slots(&self, state: &MetalHeaps, epoch: u64, publish: impl IntoIterator<Item = (usize, u32, SlotPublication)>) {
        if !super::metal_pure_slots::batch_write() {
            for (heap_ptr, index, (key, memory, scope)) in publish {
                state.heaps[&heap_ptr].freshness.publish(index, key, epoch, memory, scope);
            }
            return;
        }
        // VICTORY_METAL_PURE_BATCH_WRITE: the heap of the previous publication
        // serves the next one of the same heap; the same stamps, in the same order.
        let mut hot: Option<(usize, &MetalHeap)> = None;
        let (mut hits, mut lookups) = (0u64, 0u64);
        for (heap_ptr, index, (key, memory, scope)) in publish {
            let heap = match hot {
                Some((ptr, heap)) if ptr == heap_ptr => {
                    hits += 1;
                    heap
                }
                _ => {
                    lookups += 1;
                    let heap = &state.heaps[&heap_ptr];
                    hot = Some((heap_ptr, heap));
                    heap
                }
            };
            heap.freshness.publish(index, key, epoch, memory, scope);
        }
        super::metal_pure_slots::BATCH_COUNTS.add_publish(hits, lookups);
    }

    fn refresh_record_cell(&self, heap: &mut MetalHeap, encoded: &mut HeapViews, slot: u32,
        key: [u32; 2], uploads: &mut super::metal_texture::TextureUploads<'_>) {
        if slot < heap.count {
            self.write_record(heap, encoded, slot, Some(key), uploads, false);
        } else {
            let view = crate::descriptor::view_at(key[0], key[1])
                .map(|view| super::metal_views::half_view(&view).unwrap_or(view));
            self.write_twin(heap, encoded, slot, Some(key), view, uploads, false);
        }
    }

    /// The depth and writeback views `entry`'s texture ID gained that slot
    /// `index` does not hold yet; `adopt_gained_views` adds them.
    fn gained_views(
        &self,
        heap: &MetalHeap,
        index: u32,
        entry: DescriptorEntry,
    ) -> (Option<super::metal_texture::DepthView>, Option<super::metal_writeback::View>) {
        let Some(id) = texture_id(entry) else { return (None, None) };
        let depth = self.depth_views.gained(id, || heap.depth_views.contains_key(&index));
        let writeback = self.writeback_views.gained(id, || heap.writeback_views.contains_key(&index));
        (depth, writeback)
    }

    #[cfg(test)]
    fn encode_slot(
        &self,
        view: crate::descriptor::View,
        uploads: &mut super::metal_texture::TextureUploads<'_>,
    ) -> Result<DescriptorEntry, super::metal_heap::Missing> {
        self.encode_slot_indexed(&view, uploads, &mut SlotGuest::default(), None, false)
    }

    fn descriptor_window(&self, va: u64, bytes: u64, guest: &mut SlotGuest) -> Option<(Buffer, u64)> {
        self.descriptor_window_from(va, bytes, guest, None)
    }

    /// Turns on [`super::metal_fast_slots`] for this thread until the scope
    /// drops.
    fn fast_windows(&self) -> FastWindowScope<'_> {
        let opened = FAST_WINDOWS.with(|cache| {
            cache.try_borrow_mut().is_ok_and(|mut cache| cache.is_none() && cache.replace(Default::default()).is_none())
        });
        if opened { clear_fast_radix(); }
        FastWindowScope(opened.then_some(self))
    }

    /// The entry of a typed buffer view: a texture buffer view of the
    /// title range in the view's format, made once per (range, format)
    /// ([`Self::typed_view`] over the wrapper the range resolves to).
    fn typed_entry(&self, va: u64, bytes: u64, format: u32, guest: &mut SlotGuest) -> Option<DescriptorEntry> {
        let (buffer, offset) = self.descriptor_window(va, bytes, guest)?;
        self.typed_view(&buffer, offset, bytes, format).ok().map(|(entry, _)| entry)
    }

    #[inline]
    fn entry_words(e: DescriptorEntry) -> super::metal_ordinary_fast_v4::EntryWords {
        [e.gpu_va, e.texture_view_id, e.metadata]
    }

    #[inline]
    fn words_entry(w: super::metal_ordinary_fast_v4::EntryWords) -> DescriptorEntry {
        DescriptorEntry { gpu_va: w[0], texture_view_id: w[1], metadata: w[2] }
    }

    /// W12-259 (`VICTORY_METAL_ORDINARY_FAST_V4`): snapshots all provenance
    /// epochs governing [`super::metal_ordinary_fast_v4::PersistentWindows`].
    fn current_window_epochs(&self) -> super::metal_ordinary_fast_v4::WindowEpochs {
        super::metal_ordinary_fast_v4::WindowEpochs {
            title_memory_gen: super::title_memory::title_memory_generation(),
            wrapper_gen: crate::descriptor::SlotMemory::now().wrappers,
            allocation_gen: self.allocation_generation.load(Ordering::Acquire),
            pool_retires: victory_metal::pool::section_retires(),
        }
    }

    /// Whether VRAM pressure or shutdown requires dropping persisted window
    /// clones immediately so wrapper eviction is never blocked.
    fn persistent_windows_must_clear(&self) -> bool {
        self.pressure_hint.load(Ordering::Acquire) != 0 || super::metal_shutdown::requested()
    }

    fn typed_mirror_get(&self, backend_id: usize, current_gen: u64, key: (u64, u64, u32)) -> super::metal_ordinary_fast_v4::MirrorLookup {
        use super::metal_ordinary_fast_v4::MirrorLookup;
        TYPED_MIRROR.with(|cell| {
            let Ok(mut cell) = cell.try_borrow_mut() else { return MirrorLookup::Inactive; };
            let Some(mirror) = cell.as_mut() else { return MirrorLookup::Inactive; };
            match mirror.get(backend_id, current_gen, key) {
                Some(entry) => MirrorLookup::Hit(entry),
                None => MirrorLookup::Miss,
            }
        })
    }

    /// The entry of a sampler from its D3D12_SAMPLER_DESC words (filter,
    /// address U/V/W, mip LOD bias, max anisotropy, comparison, border
    /// color ×4, min/max LOD): a sampler state usable from argument
    /// buffers, made once per description.
    /// The GPU detile kernels (compiled once).
    pub(crate) fn detiler(&self) -> Option<&super::metal_detile::Detiler> {
        self.detiler
            .get_or_init(|| match super::metal_detile::Detiler::new(&self.device) {
                Ok(d) => Some(d),
                Err(e) => {
                    tracing::warn!(error = %e, "Metal: the detile kernels did not compile; textures are detiled on the CPU");
                    None
                }
            })
            .as_ref()
    }

}

type PsoKey = [u8; 32];

fn archive_shard(key: PsoKey) -> usize {
    usize::from(key[0]) % ARCHIVE_SHARDS
}

use super::metal_archive_prefix::{
    ArchiveKind, apply_direct_archive_prefixes, apply_render_staging_prefix, archive_stem,
    graphics_archive_prefix, hash_direct_native_fcmp,
};
#[cfg(test)]
use super::metal_archive_prefix::{
    agx_exchange_slim_archive_prefix, agx_fp16_sat_archive_prefix, agx_uniform_archive_prefix,
    agx_vec_ballot_archive_prefix, archive_kind_prefix, barrier_diet_archive_prefix,
    bounds_v2_archive_prefix, bounds_v3_archive_prefix,
    fast_bounds_archive_prefix, lean_archive_prefix, remat_v3_archive_prefix,
    render_staging_prefix, tex_read_archive_prefix, typed_buf_cse_archive_prefix,
};

fn compute_pso_key(hash: &str) -> PsoKey {
    // The archive and disk key, remembered with VICTORY_METAL_OP_PLAN_FAST. A program converted
    // with the bounds check on top of the run's flags (`VICTORY_MSC_BOUNDS_SHADERS`) keys apart;
    // every other key is the one from before the list.
    super::metal_pso_worker::memo_pso_key(hash, |hash| {
        if crate::msc_bounds::raises(hash) {
            *blake3::hash(format!("{hash} msc-bounds").as_bytes()).as_bytes()
        } else {
            *blake3::hash(hash.as_bytes()).as_bytes()
        }
    })
}

struct ConvertedCompute {
    shader: Arc<Converted>,
    image_stores: bool,
    stores: bool,
    uav_offsets: (Vec<u32>, Vec<u32>),
    /// The program's hash and direct MSL (`VICTORY_SHADER_DIRECT_MSL=1`; `None` otherwise).
    direct: Option<(String, super::metal_direct_msl::DirectSource)>,
    /// Whether direct MSL asked for the program (`metal_direct_msl::wants`): with `direct`
    /// `None`, the printer refused it.
    direct_wanted: bool,
    /// The compatibility flags `shader` was converted with (`None`: the run's).
    compat: Option<u32>,
}

type ArchiveSlot = OnceLock<Option<Mutex<PipelineArchive>>>;

/// An archive shard held for a PSO job's archive phase. The mutex is
/// released before the scheduler slot (field order).
struct LockedArchive<'a> {
    guard: std::sync::MutexGuard<'a, PipelineArchive>,
    _phase: Option<ArchivePhase>,
}

impl std::ops::Deref for LockedArchive<'_> {
    type Target = PipelineArchive;
    fn deref(&self) -> &PipelineArchive {
        &self.guard
    }
}

impl std::ops::DerefMut for LockedArchive<'_> {
    fn deref_mut(&mut self) -> &mut PipelineArchive {
        &mut self.guard
    }
}

pub(super) struct PipelineCompiler {
    pub(super) device: Device,
    pub(super) failures: FailedPsos,
    pub(super) depth_stencils: Mutex<HashMap<victory_metal::render::DepthStencilDesc, victory_metal::render::DepthStencilState>>,
    compute: PipelineCache<PsoKey, MetalCompute>,
    libraries: BuildCache<blake3::Hash, Object, victory_metal::Error>,
    archive_directory: Option<(PathBuf, String)>,
    compute_archives: [ArchiveSlot; ARCHIVE_SHARDS],
    direct_compute_archives: [ArchiveSlot; ARCHIVE_SHARDS],
    narrow_compute_archives: [ArchiveSlot; ARCHIVE_SHARDS],
    air_compute_archives: [ArchiveSlot; ARCHIVE_SHARDS],
    air_narrow_compute_archives: [ArchiveSlot; ARCHIVE_SHARDS],
    render_archives: Arc<[ArchiveSlot; ARCHIVE_SHARDS]>,
    render_lookup: Arc<RenderArchiveLookup>,
    mesh_archives: Arc<[ArchiveSlot; ARCHIVE_SHARDS]>,
    mesh_lookup: Arc<RenderArchiveLookup>,
    render_air_archives: Arc<[ArchiveSlot; ARCHIVE_SHARDS]>,
    render_air_lookup: Arc<RenderArchiveLookup>,
    mesh_air_archives: Arc<[ArchiveSlot; ARCHIVE_SHARDS]>,
    mesh_air_lookup: Arc<RenderArchiveLookup>,
}

impl std::ops::Drop for PipelineCompiler {
    fn drop(&mut self) {
        self.flush_archives(true, false);
    }
}

pub(super) struct FailedPsos {
    path: Option<PathBuf>,
    build: blake3::Hash,
    failed: Mutex<HashSet<PsoKey>>,
}

/// The backend sources a stored PSO failure is scoped to: a change in any of them
/// builds the failed pipelines again. Every non-test source under `metal_render/`
/// is listed once (`pso_build_sources_cover_every_metal_render_submodule`).
const PSO_BUILD_SOURCES: &[&str] = &[
    include_str!("metal.rs"), include_str!("metal_render.rs"), include_str!("metal_render_map.rs"),
    include_str!("metal/boundary.rs"), include_str!("metal/descriptor_sync.rs"),
    include_str!("metal/slot_fast_paths.rs"), include_str!("metal/residency_and_retire.rs"),
    include_str!("metal/heaps_and_pins.rs"), include_str!("metal/view_and_sampler_caches.rs"),
    include_str!("metal/pso_and_archives.rs"), include_str!("metal/tests.rs"),
    include_str!("metal_render/bink_probe.rs"), include_str!("metal_render/depth_index_trace.rs"),
    include_str!("metal_render/dispatch_census.rs"), include_str!("metal_render/part_cache.rs"),
    include_str!("metal_render/dispatch_constants.rs"), include_str!("metal_render/light_trace.rs"),
    include_str!("metal_render/scene_writers.rs"), include_str!("metal_render/rectangles.rs"),
    include_str!("metal_render/presenter.rs"), include_str!("metal_render/offset_rebind.rs"),
    include_str!("metal_render/merge_plan.rs"), include_str!("metal_render/pipelines.rs"),
    include_str!("metal_render/native_depth.rs"), include_str!("metal_render/pass_state.rs"),
    include_str!("metal_render/frame_trace.rs"), include_str!("metal_render/bink_probe/metal.rs"),
    include_str!("metal_render/null_present.rs"), include_str!("metal_render/rtv_format.rs"),
    include_str!("metal_render/clear_forward.rs"), include_str!("metal_render/fast_compute_plan.rs"),
    include_str!("metal_render/fast_plan_core.rs"), include_str!("metal_render/fast_wave.rs"),
    include_str!("metal_render/direct_indirect.rs"),
    include_str!("metal_pso_worker.rs"),
    include_str!("metal_map.rs"), include_str!("../pipeline.rs"), include_str!("../shader_cache.rs"),
    include_str!("../pipeline/mesh_compact.rs"), include_str!("../pipeline/pso_tg_cap.rs"),
    include_str!("../pipeline/mesh_tg_cap.rs"),
    include_str!("../../../victory-metal/src/msc.rs"), include_str!("../../../victory-metal/src/archive.rs"),
    include_str!("../../../victory-metal/src/render.rs"),
];

fn hash_pso_sources<'a>(build: &mut blake3::Hasher, sources: impl IntoIterator<Item = &'a str>) {
    for source in sources {
        build.update(&(source.len() as u64).to_le_bytes());
        build.update(source.as_bytes());
    }
}

impl FailedPsos {
    fn load(path: Option<PathBuf>, build: blake3::Hash) -> Self {
        let mut failed = HashSet::new();
        if let Some(path) = path.as_ref() {
            match crate::read_file(path) {
                Ok(bytes) => {
                    let build = build.to_hex();
                    for line in String::from_utf8_lossy(&bytes).lines() {
                        if let Some((fingerprint, key)) = line.split_once(' ')
                            && fingerprint == build.as_str()
                            && let Ok(hash) = blake3::Hash::from_hex(key)
                        {
                            failed.insert(*hash.as_bytes());
                        }
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => tracing::warn!(%error, path = %path.display(), "Metal PSO failure cache could not be read"),
            }
        }
        Self { path, build, failed: Mutex::new(failed) }
    }
}

/// `VICTORY_METAL_PSO_TG_CAP` makes MSC's compute pipelines with another descriptor under
/// the same keys, so a failure recorded with the cap must not skip the build without it
/// (or the other way); hashed only when on (the lever off keeps its fingerprint).
fn hash_tg_cap(build: &mut blake3::Hasher, on: bool) {
    if let Some(tag) = crate::pipeline::pso_tg_cap::fingerprint(on) {
        build.update(tag);
    }
}

/// `VICTORY_METAL_MESH_TG_CAP` makes mesh pipelines with another descriptor (under keys of
/// their own, but a failure cache must never skip an uncapped build on a capped failure):
/// hashed only when on (the lever off, or a bridge that cannot carry the caps, keeps the
/// fingerprint of before).
fn hash_mesh_tg_cap(build: &mut blake3::Hasher, on: bool) {
    if let Some(tag) = crate::pipeline::mesh_tg_cap::fingerprint(on) {
        build.update(tag);
    }
}

/// VICTORY_METAL_MESH_COMPACT_ALWAYS builds other mesh pipelines under the same
/// keys, so a failure recorded with one mode must not skip the build in another;
/// hashed only when on (the lever off keeps its fingerprint).
fn hash_mesh_compact(build: &mut blake3::Hasher, mode: crate::pipeline::mesh_compact::Mode) {
    if let Some(tag) = crate::pipeline::mesh_compact::fingerprint(mode) {
        build.update(tag);
    }
}

enum PipelineBinaryArchive {
    Compute(Option<BinaryArchive>),
    Render(RenderBinaryArchive),
}

struct PipelineArchive {
    binary: PipelineBinaryArchive,
    kind: ArchiveKind,
    shard: usize,
    path: PathBuf,
    staging: PathBuf,
    staging_host: String,
    last_attempt: Instant,
    last_render_save: Instant,
    last_render_failure: Option<Instant>,
    dirty: bool,
    collected_since_save: u64,
    warned_serialization: bool,
    hits: u64,
    compiles: u64,
    saves: u64,
    reported: (u64, u64),
    lookup_time: Duration,
    compile_time: Duration,
}

pub(crate) use super::metal_compute_encode_v3::{RootSlot, root_layout, root_layout_into};

/// The static samplers' tables ([`MetalBackend::bind_static_samplers`]),
/// by their samplers, cut from resident slabs that are never freed.
#[derive(Default)]
struct StaticSamplerTables {
    /// Each table's address and how many of its entries are null.
    by_words: HashMap<Vec<[u32; 13]>, (u64, usize)>,
    slabs: Vec<StaticSamplerSlab>,
    samplers: u64,
    biased: u64,
    null: u64,
}

struct StaticSamplerSlab {
    cpu: usize,
    buffer: Buffer,
    used: usize,
}

fn save_conversion(path: &Path, c: &Converted) -> Result<(), String> {
    let bytes = c.to_bytes();
    let mut file = tempfile::Builder::new()
        .prefix("vmsc-").suffix(".tmp")
        .tempfile_in(path.parent().unwrap_or_else(|| Path::new(".")))
        .map_err(|error| format!("creating temp for {}: {error}", path.display()))?;
    file.write_all(&bytes).map_err(|error| format!("writing {}: {error}", file.path().display()))?;
    // Close the handle before renaming on Wine. TempPath cleans up on failure.
    let tmp = file.into_temp_path();
    if let Err(error) = tmp.persist(path) {
        // A reader of another writer's completed entry can prevent replacement
        // on Wine even with delete sharing. Accept only the identical conversion.
        if !crate::read_file(path).is_ok_and(|published| published == bytes) {
            return Err(format!("publishing {}: {error}", path.display()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod conversion_publication_tests;

#[cfg(test)]
#[path = "metal_texture/stream_tests.rs"]
mod stream_tests;

#[cfg(test)]
mod pso_tests;
