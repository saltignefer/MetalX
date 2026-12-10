//! P2 + P3 native Metal rendering, mesh shaders, clears, copies, and direct
//! `CAMetalLayer` presentation (`VICTORY_METAL=render|all`).
//!
//! Runs directly on Apple Metal through `victorymetal` without D3D12/D3DMetal:
//! - Graphics pipelines (VS+PS with optional `MTLVertexDescriptor`) and Mesh
//!   pipelines (MS+PS) compiled via Apple's Metal Shader Converter (cached on disk).
//! - Consecutive draws and clears targeting the same attachments coalesce into
//!   a single `MTLRenderCommandEncoder`.
//! - Top-level argument buffers (for VS, MS, and PS) and MSC draw parameters
//!   (bind points 4 & 5) are staged into a zero-copy resident data ring buffer.
//! - `PresentX` blits the console backbuffer (any pixel format / size) into a
//!   `CAMetalLayer` drawable via a tiny built-in MSL fullscreen-triangle shader.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use victory_metal::chunks::{Chunks, TitleRange};
use victory_metal::clear_resolve::{
    ClearRect, ClearResolve, ClearScissor, ClearValue, ResolvePlan, ResolveTexture, clear_scissors,
};
use victory_metal::events::SharedEvent;
use victory_metal::indirect::{
    ClampCounter, IndirectArena, IndirectBatch, IndirectKind, IndirectSource, IndirectSubmission,
    IndirectTranslator,
};
use victory_metal::ir::{DescriptorEntry, TopLevel};
use victory_metal::msc::{self, Stage};
use victory_metal::present::{MetalLayer, PRESENT_MSL, PresentTransfer};
use victory_metal::render::{
    ColorResolve, DepthAttachment, DepthStencilDesc, DepthStencilState, MeshPipelineDesc, Render, RenderPassColor,
    RenderPassDesc, RenderPipeline, RenderPipelineDesc, StencilAttachment, StencilOpDesc, VertexAttr,
    VertexLayout,
};
use victory_metal::{Buffer, CommandBuffer, Compute, Device, PassBatch, Queue, ResidencySet, sys};

use super::metal::{
    CACHED_PSO_FAILURE, ComputeGrid, MetalBackend, MetalCmd, PipelineCompiler, Ring, SUBMITTED, convert_cached, render_archive_slot,
    render_desc,
};
use super::metal_depth_access::{
    AttachedDepth, DepthAccessId, DepthBatch, DepthWriteExclusions, PassView,
    depth_write_excluded, executed_shadow,
};
use super::metal_depth_sync::{
    AttachmentPlane, AttachmentSkip, DepthFreshness, DepthImageSlots, DepthSubresource, attachment_native_loads, sync_l2_counts, sync_l2_switch,
};
use super::metal_ccs_hazards::{self, DispatchAccess, EncoderHazards, HazardWave, HoistGuard, ShaderTag, WaveDecision};
use super::metal_indirect_classes;
use super::metal_tbdr_trim_color as trim_color;
use super::metal_direct_indirect as direct_indirect;
use super::metal_hazard_xlate_batch as xlate_wave;
use super::metal_null_present::{CURRENT_FRAME, THREE_D_FRAMES, null_present};
use super::metal_async_queue::{self as async_queue, Lane as QueueLane};
use super::metal_rt_producer_track as rt_track;
use super::metal_flight_queue::FlightQueue;
use super::metal_stage_dedup::{self, TopKind};
use super::metal_stage_fence as stage_fence;
use super::metal_graphics_recipes::ShaderPair;
use super::metal_graphics_variant::{GraphicsVariant, compile_with_rect_fallback, try_rect_fallback};
use super::metal_guest_fallback::GuestMiss;
use super::metal_plan_scratch as plan_scratch;
use super::metal_frame_profile::{self as frame_profile, Counter as FrameCounter, EncoderBreak, OpTag, Split, encoder_break, Stage as FrameStage};
use super::metal_submit_plan::{ComputeBatchAccess, ComputeWriteBinding, IndirectMemoryRange, IndirectXlateBatch, RtResolveExact, WriteList, batch_writes, compute_indirect_batches, compute_xlate_batch_rule, prove_store_backing, write_list};
use super::metal_gpu_profile as gpu_profile;
use super::metal_tbdr_store_elide as store_elide;
use super::metal_tbdr_pass_diet as pass_diet;
use super::metal_compute_fold as compute_fold;
use super::metal_particle_probe;
use super::metal_copy_in_cs::{KeptHelper, build_copy_in_cs_pipeline, copy_in_cs_pipeline, kept_copy_bytes, kept_in_cs, kept_in_cs_helpers, kept_kind, live_passes_in, note_blit_fallbacks, note_kept_retry, trailing_fallback_gap};
use super::metal_encode_phases::{self as encode_phases, Class as EncodeClass, Lap as EncodeLap, Nested as EncodeNested};
use victory_metal::gpu_profile::EncoderClass;
use super::metal_fx::{FrameGenInput, MetalFrameGen, UpscaleTextures};
use super::metal_pso_worker::{Outcome, Phase, PipelineCache, Prepared, describe_job, set_phase};
use super::metal_render_map::{self, PipelineStateInput, RecordedRaster, UavPassOrdering};
use super::metal_render_trace::{DrawDepthReads, Selection, WriteKey, copy_depth_reason, depth_trace_frame, image_label, plane_written, shadow_mark_reason};
use super::metal_native_slot::NativeSlot;
use super::metal_render_merge;
use super::metal_tbdr_defer;
use super::metal_submit_plan::{
    BufferEnd, ClearFoldOp, ComputeCommandKind, ComputeStep, ConcurrentCs, ConcurrentCsConfig, SerialCs, CopyAccess, CopyRanges, CopyRegion, DEPTH_SYNC_ENCODERS, DiscardScope, DispatchGrid, FoldedClears, GpuRange, HoistOp,
    HoistedIndirect, IndirectInterval, IndirectOverlapGuard, IntervalSites, SitePlace, XlateRollingSites, rolling_savings, translated_batches, batch_merges, IndirectWriterExact, Plane, RenderBatch, RenderPush, ResolveFit, Staging, TILE_LOOKBACK, TileOp, buffer_end, fill_compute_pass_plan, discarded_before,
    texture_copy_run, fold_clear_prefix,
    AttachmentDepth, BarrierMerge, BarrierScope, DepthUse, MergeBlock, MergeDraw, PassBlit, ReadOnlyRuns, RunDepth, WrittenAttachment, DsvReadOnly, blit_crosses_pass, lever_on, omit_depth_attachment, stage_read_only,
    DrawAbi, depthless_twin_fits,
    MergeOptions, PlanHash, ScheduleOp, ClearUse, merge_options, op_plan_fast, attachment_slots, clear_order_into, hoist_windows, enclose_readonly_draws_refusing_into, indirect_segment, indirect_segment_sync, inline_resolve_slot, overwritten_after, recycle, sync_hoist_splits_saved,
    fence_each_dispatch, split_before_next_pass, staging, unbarriered_dispatches,
};
use super::metal_shader_worker::Lane;
use super::metal_clear_batch::{self as clear_batch, ClearMember, ClearNext};
use super::metal_telemetry::{self, DropKind};
use super::metal_warm_report::BuildError;
use super::metal_texture::{DepthCopyTrace, DepthHeapViews, DepthPassTargets, DepthTargets, DepthUavSync, MetalTexture, SubmittedTextureUploads, TextureUpload, UploadAllocation};
use super::metal_texture_upload_budget::{Admission, CAPACITY, UploadBudget};
use super::metal_writeback::{Batch as WritebackBatch, Targets as WritebackTargets};
use crate::object::This;
use crate::pipeline::Shader;
use crate::shader_cache::PixelVariant;

mod bink_probe;
pub(crate) use bink_probe::BinkConstants;
mod clear_forward;
mod deps_census;
mod depth_index_trace;
mod dispatch_census;
pub(super) mod part_cache;
mod dispatch_constants;
mod light_trace;
mod scene_writers;
mod rectangles;
mod presenter;
pub(crate) use presenter::{MetalPresenter, secondary_window_bounds};
use presenter::snapshot_dir;
mod offset_rebind;
mod fast_compute_plan;
mod rt_resolve_scope;
mod hazard_xlate_batch;
mod parallel_draw_encode;
use super::metal_indirect_batch_v2 as indirect_batch_v2;
use offset_rebind::Rebind;
#[cfg(test)]
mod triangle_attribute_tests;
#[cfg(test)]
mod pass_state_tests;
#[cfg(test)]
mod render_tests;
use rectangles::{GeometryStage, RectangleBindings};
mod merge_plan;
pub(super) use merge_plan::*;
mod uav_in_pass;
mod pipelines;
pub(super) use pipelines::*;
mod native_depth;
use native_depth::*;
mod pass_state;
use pass_state::*;
mod frame_trace;
pub(crate) use frame_trace::*;
mod plane_census;

/// Zero-copy staging ring for top-level argument buffers and draw params
/// (aligned to 16 bytes and recycled after the GPU finishes with them).
pub(crate) struct DataRing {
    pub(crate) buffer: Buffer,
    pub(crate) ptr: *mut u8,
    pub(crate) capacity: usize,
}
unsafe impl Send for DataRing {}

impl DataRing {
    fn new(device: &Device, residency: &ResidencySet, bytes: usize) -> Option<Self> {
        let bytes = bytes.checked_next_multiple_of(64 << 10)?;
        let (buffer, ptr) = allocate_staging(device, residency, bytes)?;
        Some(Self { buffer, ptr, capacity: bytes })
    }

    pub(super) fn release(self, residency: &ResidencySet) {
        drop(RetiredStaging { residency, buffer: Some(self.buffer), ptr: self.ptr });
    }

    fn grow(slot: &mut Option<Self>, device: &Device, residency: &ResidencySet, bytes: usize) -> Option<()> {
        let ring = Self::new(device, residency, bytes)?;
        if let Some(old) = slot.replace(ring) {
            drop(RetiredStaging { residency, buffer: Some(old.buffer), ptr: old.ptr });
        }
        Some(())
    }
}

/// One provenance observation shared by descriptor indexing, freshness and binding.
pub(super) struct TitleWindow {
    va: u64,
    len: u64,
    pub(super) provenance: TitleRange,
    pub(super) bounds: Option<(u64, u64)>,
}

impl TitleWindow {
    pub(super) fn resolve(va: u64, len: u64) -> Self {
        Self::observed(va, len, super::title_memory::title_memory_resolve(va, len))
    }

    /// A window over a provenance the caller already observed (and checked):
    /// binding validates against it, so a remap since is refused, never bound
    /// as what the range names now.
    pub(super) fn observed(va: u64, len: u64, provenance: TitleRange) -> Self {
        let bounds = Chunks::window_lock_range(va, len, provenance);
        Self { va, len, provenance, bounds }
    }
}

impl MetalBackend {
    /// `VICTORY_METAL_DIRECT_PIN=sole`: a pinned range changed its GPU name
    /// at this submission's boundary (a pin made or ended). Work already
    /// encoded may name the old name: the open buffer, and flights not yet
    /// completed. One page has one GPU name at a time on the GPU as well:
    /// the open buffer is committed now, so the work naming the new name
    /// starts in a buffer of its own, and that buffer waits on the GPU for
    /// the end of the one before (`submissions_chained`, the order event of
    /// every buffer), which ends after every earlier flight. No CPU wait.
    /// Without the chain the submit thread waits for the flights that may
    /// name the old name. Only at a switch (a few per run), never in a frame
    /// without one.
    fn close_name_switch(&self, open: &mut Option<OpenBuffer>, switch: super::metal_direct_pin::NameSwitch) {
        frame_profile::count(FrameCounter::NameSwitches, switch.count);
        let completed = completed_submission();
        let live = open.is_some() || switch.old_serial > completed;
        if !live { return; }
        frame_profile::count(FrameCounter::NameSwitchLive, switch.count);
        if open.is_some() {
            let _forced = forced_by(ForcedBy::NameSwitch);
            commit_open(open, self);
        }
        if submissions_chained() {
            async_queue::full_join();
            frame_profile::count(FrameCounter::NameSwitchChained, switch.count);
        } else {
            // The serial being encoded is not committed yet: wait for the newest flight.
            wait_submission(switch.old_serial.min(latest_submission()));
            frame_profile::count(FrameCounter::NameSwitchWaited, switch.count);
        }
    }

    /// A title range as one GPU representation: the no-copy wrapper of its
    /// bytes in place (a physical section alias, a stable direct window, or
    /// a guest snapshot of a fully mapped scatter run), never a copy.
    /// `None` binds nothing: an unmapped hole stays null until the remap
    /// that fills it. For recording, which binds once: a busy mapping lock
    /// is waited for, holding no chunks, instead of leaving the range null.
    pub(crate) fn title_window(&self, va: u64, len: u64) -> Option<(Buffer, u64)> {
        self.title_window_with(va, len, true)
    }

    /// [`Self::title_window`] for a caller with a fallback of its own (the
    /// queue's CPU write or copy): `None` over a busy mapping lock.
    pub(crate) fn title_window_now(&self, va: u64, len: u64) -> Option<(Buffer, u64)> {
        self.title_window_with(va, len, false)
    }

    fn title_window_with(&self, va: u64, len: u64, wait: bool) -> Option<(Buffer, u64)> {
        self.try_reclaim_wrapped_pressure();
        let mut miss = GuestMiss::default();
        let mut result = self.title_window_reporting(va, len, &mut miss, None);
        if result.is_none() && miss.contended && wait {
            result = self.title_window_waiting(va, len);
        }
        if result.is_none() && self.try_reclaim_wrapped_pressure() {
            result = self.title_window_reporting(va, len, &mut GuestMiss::default(), None);
        }
        result
    }

    /// [`Self::title_window`] once the guest window's mapping is free: the
    /// caller holds no chunks, which a writer may need while it holds the
    /// mapping (to retire direct memory).
    fn title_window_waiting(&self, va: u64, len: u64) -> Option<(Buffer, u64)> {
        let provenance = super::title_memory::title_memory_resolve(va, len);
        if !matches!(provenance, TitleRange::Guest { .. }) {
            return self.title_window_reporting(va, len, &mut GuestMiss::default(), None);
        }
        let Some((start, end)) = Chunks::window_lock_range(va, len, provenance) else {
            return self.title_window_reporting(va, len, &mut GuestMiss::default(), None);
        };
        let _mapping = crate::watch::title_memory_reading_range(start as usize, (end - start) as usize);
        self.title_window_reporting(va, len, &mut GuestMiss::default(), Some((start, end)))
    }

    /// Resolve with a stable mapping but no chunks lock during the Metal
    /// allocation. Guest cache hits retain the existing seqlock protocol.
    pub(super) fn title_window_reporting(&self, va: u64, len: u64,
        miss: &mut GuestMiss, held: Option<(u64, u64)>) -> Option<(Buffer, u64)> {
        if len == 0 || va.checked_add(len).is_none() { return None; }
        let result = self.bind_title_window(TitleWindow::resolve(va, len), miss, held);
        // VICTORY_METAL_FRAME_PROFILE with a live pin: the name it got (`metal_dual_name`).
        if let Some((buffer, offset)) = &result { super::metal_dual_name::note_resolved(va, len, buffer.gpu_address + offset); }
        result
    }

    pub(super) fn bind_title_window(&self, window: TitleWindow,
        miss: &mut GuestMiss, held: Option<(u64, u64)>) -> Option<(Buffer, u64)> {
        let TitleWindow { va, len, provenance, bounds } = window;
        if len == 0 || va.checked_add(len).is_none() { return None; }
        let Some((start, end)) = bounds else {
            // Count the refusal against the provenance we observed; do not
            // resolve it again under chunks and accidentally start a wrap.
            let mut chunks = self.chunks();
            let result = chunks.window_buffer_resolved(va, len, provenance);
            if provenance == TitleRange::Remappable {
                chunks.stats.guest_hole_fallback += 1;
                frame_profile::count(FrameCounter::GuestHoleFallback, 1);
                miss.awaits_remap = true;
            }
            return result;
        };
        let (at, bytes) = (start as usize, (end - start) as usize);
        if matches!(provenance, TitleRange::Guest { .. }) {
            let mut chunks = self.chunks();
            self.evict_guest_changes_locked(&mut chunks);
            if let Some(hit) = super::metal_guest_fallback::resident_guest_lookup(
                &mut *chunks,
                || crate::watch::mapping_snapshot(at, bytes).map(|version| (version, super::title_memory::title_memory_generation())),
                |chunks| self.evict_guest_changes_locked(chunks),
                || super::title_memory::title_memory_resolve(va, len) == provenance,
                |chunks| chunks.cached_guest_buffer(va, len, start, end),
            ) { return Some(hit); }
        }
        let Ok(_reading) = super::metal_memory::try_read_guest_window(
            provenance, (start, end), held, crate::watch::title_memory_reading_now,
        ) else {
            miss.contended = true;
            self.chunks().stats.guest_hole_fallback += 1;
            frame_profile::count(FrameCounter::GuestHoleFallback, 1);
            frame_profile::count(FrameCounter::GuestContendedFallback, 1);
            return None;
        };
        let before = {
            let mut chunks = self.chunks();
            self.evict_guest_changes_locked(&mut chunks);
            chunks.stats
        };
        let generation = crate::descriptor::SlotMemory::for_range(start, end - start);
        let validate = || super::title_memory::title_memory_resolve(va, len) == provenance
            && crate::descriptor::SlotMemory::for_range(start, end - start) == generation;
        let result = Chunks::window_buffer_shared_reporting(&self.chunks, va, len, provenance, &mut miss.denied, validate);
        if matches!(provenance, TitleRange::Guest { .. }) {
            let after = self.chunks().stats;
            frame_profile::count(FrameCounter::GuestWraps, after.guest.count - before.guest.count);
            frame_profile::count(FrameCounter::GuestWrapBytes, after.guest.bytes - before.guest.bytes);
            frame_profile::count(FrameCounter::GuestHoleFallback, after.guest_hole_fallback - before.guest_hole_fallback);
        }
        result
    }

}

#[cfg(test)]
#[test]
#[ignore = "requires Metal residency and no-copy buffers through the Wine bridge (VICTORY_METAL=compute)"]
fn a_scatter_range_binds_in_place_or_not_at_all() {
    use super::title_memory::title_memory_alias_view;
    use victory_metal::chunks::PAGE;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    let backend = super::metal::backend().unwrap();
    let page = PAGE as usize;
    // Reserved only: the scatter views name pages nothing maps in place.
    let guest = unsafe { VirtualAlloc(std::ptr::null(), 2 * page, MEM_RESERVE, PAGE_READWRITE) } as usize;
    let alias = unsafe { VirtualAlloc(std::ptr::null(), 3 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(guest, 0);
    assert_ne!(alias, 0);
    title_memory_alias_view(guest, page, alias, 3 * page, 0);
    title_memory_alias_view(guest + page, page, alias, 3 * page, 2 * page);

    let va = guest as u64;
    // The scatter (not mapped in place) gets no copy: nothing binds.
    assert!(backend.title_window(va, 2 * PAGE).is_none());
    // One page is one alias view: the section wrapper itself, read and
    // written in place.
    let (buffer, offset) = backend.title_window(va + PAGE, PAGE).unwrap();
    assert_eq!(buffer.cpu_address.map(|at| at + offset), Some(alias as u64 + 2 * PAGE));
    assert!(!buffer.guest);

    drop(buffer);
    super::metal::title_memory_remapped(va, 2 * PAGE);
    super::title_memory::title_memory_alias_release(alias, 3 * page, move || {
        unsafe { VirtualFree(alias as *mut _, 0, MEM_RELEASE) };
    });
    unsafe { VirtualFree(guest as *mut _, 0, MEM_RELEASE) };
}

#[cfg(test)]
#[test]
#[ignore = "requires Metal residency and no-copy buffers through the Wine bridge (VICTORY_METAL=compute)"]
fn a_busy_mapping_lock_retries_a_guest_range_instead_of_copying_it() {
    use super::title_memory::title_memory_alias_view;
    use victory_metal::chunks::PAGE;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    let backend = super::metal::backend().unwrap();
    let page = PAGE as usize;
    // Two committed guest pages over scattered alias pages: one guest window.
    let guest = unsafe { VirtualAlloc(std::ptr::null(), 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    let alias = unsafe { VirtualAlloc(std::ptr::null(), 3 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(guest, 0);
    assert_ne!(alias, 0);
    title_memory_alias_view(guest, page, alias, 3 * page, 0);
    title_memory_alias_view(guest + page, page, alias, 3 * page, 2 * page);
    let va = guest as u64;

    // Another thread changes title memory: the mapping lock is busy.
    let (held, hold) = (std::sync::mpsc::channel(), std::sync::mpsc::channel::<()>());
    let remapper = std::thread::spawn(move || {
        let _remapping = crate::watch::title_memory_remapping();
        held.0.send(()).unwrap();
        hold.1.recv().ok();
    });
    held.1.recv().unwrap();
    let mut miss = GuestMiss::default();
    assert!(backend.title_window_reporting(va, 2 * PAGE, &mut miss, None).is_none());
    assert!(miss.contended && !miss.awaits_remap);
    assert!(miss.retries_next_submission(true, true));
    // Recording waits for the remap instead, holding no chunks.
    let waiting = std::thread::spawn(move || backend.title_window(va, 2 * PAGE).map(|(buffer, _)| buffer.guest));
    hold.0.send(()).unwrap();
    remapper.join().unwrap();
    assert_eq!(waiting.join().unwrap(), Some(true));

    // The retry, once the lock is free, wraps the guest range in place.
    let mut miss = GuestMiss::default();
    let (buffer, _) = backend.title_window_reporting(va, 2 * PAGE, &mut miss, None).unwrap();
    assert!(buffer.guest);
    assert_eq!(miss, GuestMiss::default());

    drop(buffer);
    super::metal::title_memory_remapped(va, 2 * PAGE);
    super::title_memory::title_memory_alias_release(alias, 3 * page, move || {
        unsafe { VirtualFree(alias as *mut _, 0, MEM_RELEASE) };
    });
    unsafe { VirtualFree(guest as *mut _, 0, MEM_RELEASE) };
}

fn allocate_staging(device: &Device, residency: &ResidencySet, bytes: usize) -> Option<(Buffer, *mut u8)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    // SAFETY: fresh committed allocation owned by the staging ring.
    let mem = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    if mem.is_null() {
        return None;
    }
    // SAFETY: the allocation stays mapped until the ring is retired.
    let Ok(buffer) = (unsafe { device.wrap(mem, bytes as u64) }) else {
        unsafe { VirtualFree(mem, 0, MEM_RELEASE) };
        return None;
    };
    #[cfg(windows)]
    let _cause = victory_metal::add_cause(victory_metal::AddCause::Staging);
    residency.add_removable(&[buffer.residency_allocation()]);
    Some((buffer, mem.cast()))
}

impl Ring {
    fn new_removable(device: &Device, residency: &ResidencySet, capacity: usize) -> Option<Self> {
        let bytes = (capacity * size_of::<DescriptorEntry>()).next_multiple_of(64 << 10);
        let (buffer, ptr) = allocate_staging(device, residency, bytes)?;
        Some(Self { buffer, entries: ptr.cast(), capacity: bytes / size_of::<DescriptorEntry>() })
    }

    pub(super) fn grow(slot: &mut Option<Self>, device: &Device, residency: &ResidencySet, capacity: usize) -> Option<()> {
        let ring = Self::new_removable(device, residency, capacity)?;
        if let Some(old) = slot.replace(ring) {
            drop(RetiredStaging { residency, buffer: Some(old.buffer), ptr: old.entries.cast() });
        }
        Some(())
    }
}

/// Owns a replaced ring once all its GPU submissions have completed.
struct RetiredStaging<'a> {
    residency: &'a ResidencySet,
    buffer: Option<Buffer>,
    ptr: *mut u8,
}

impl Drop for RetiredStaging<'_> {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        let buffer = self.buffer.take().unwrap();
        self.residency.remove(&[buffer.residency_allocation()]);
        drop(buffer);
        // SAFETY: the ring was replaced after all of its submissions completed,
        // its residency was removed, and its buffer has been released.
        unsafe { VirtualFree(self.ptr.cast(), 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires Metal residency and no-copy buffers through the Wine bridge"]
fn staging_ring_growth_retires_previous_allocations() {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION};
    let _pool = victory_metal::Pool::new();
    let device = Device::first().unwrap();
    let residency = ResidencySet::new(&device).unwrap();
    let assert_freed = |ptr: *mut u8| {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        assert_ne!(unsafe { victory_core::host_pages::virtual_query(ptr.cast(), &mut info, size_of_val(&info)) }, 0);
        assert_eq!(info.State, MEM_FREE);
    };

    let mut tables = None;
    Ring::grow(&mut tables, &device, &residency, 1 << 16).unwrap();
    let old = tables.as_ref().unwrap();
    let (ptr, handle) = (old.entries.cast(), old.buffer.handle());
    Ring::grow(&mut tables, &device, &residency, 1 << 17).unwrap();
    assert_ne!(tables.as_ref().unwrap().buffer.handle(), handle);
    assert_eq!(residency.stats().unique_allocations, 1);
    assert_freed(ptr);

    let mut data = None;
    DataRing::grow(&mut data, &device, &residency, 1 << 16).unwrap();
    let old = data.as_ref().unwrap();
    let (ptr, handle) = (old.ptr, old.buffer.handle());
    DataRing::grow(&mut data, &device, &residency, 1 << 17).unwrap();
    assert_ne!(data.as_ref().unwrap().buffer.handle(), handle);
    assert_eq!(residency.stats().unique_allocations, 2);
    assert_freed(ptr);

    let tables = tables.unwrap();
    drop(RetiredStaging { residency: &residency, buffer: Some(tables.buffer), ptr: tables.entries.cast() });
    let data = data.unwrap();
    drop(RetiredStaging { residency: &residency, buffer: Some(data.buffer), ptr: data.ptr });
    assert_eq!(residency.stats().unique_allocations, 0);
}

/// Rasterizer state snapshot derived from `metal_render_map::RasterMap`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MetalRasterState {
    pub(crate) fill_mode: sys::WMTTriangleFillMode,
    pub(crate) cull_mode: sys::WMTCullMode,
    pub(crate) depth_clip_mode: sys::WMTDepthClipMode,
    pub(crate) winding: sys::WMTWinding,
    pub(crate) depth_bias: f32,
    pub(crate) slope_scale: f32,
    pub(crate) depth_bias_clamp: f32,
}

/// A compiled Metal graphics or mesh pipeline ready for drawing.
pub(crate) struct MetalGraphics {
    pub(crate) pso: RenderPipeline,
    pub(crate) depth_stencil: DepthStencilState,
    /// Its depth write was turned off (`VICTORY_NO_DEPTH_WRITE`): its draws
    /// are counted.
    no_depth_write: bool,
    pub(crate) raster: MetalRasterState,
    /// Primary stage (vertex or mesh) shader & its top-level argument layout.
    pub(crate) primary_shader: Arc<Shader>,
    pub(crate) primary_translation: Arc<crate::pipeline::Translated>,
    pub(crate) primary_top: TopLevel,
    /// Optional pixel/fragment stage shader & its top-level argument layout.
    pub(crate) pixel_shader: Option<Arc<Shader>>,
    pub(crate) pixel_translation: Option<Arc<crate::pipeline::Translated>>,
    trace_color_writes: u8,
    /// Color slots its draws write: a pixel shader and a nonzero write mask.
    color_writes: u8,
    pub(crate) pixel_top: Option<TopLevel>,
    /// Vertex stage: whether MSC expects `IRRuntimeDrawParams` at bind points 4/5.
    pub(crate) needs_draw_params: bool,
    /// True for a mesh pipeline (MS + optional PS).
    pub(crate) mesh: bool,
    pub(crate) geometry: Option<msc::GeometryConfig>,
    pub(crate) triangle_list_only: bool,
    /// Mesh threadgroup size from MSC reflection (`[x, y, z]`).
    pub(crate) mesh_tg: [u64; 3],
    /// Bitmask of vertex buffer slots referenced by this pipeline's input layout.
    pub(crate) vertex_slots: u32,
    /// Input layout elements (needed for rectangle expansion if any).
    pub(crate) inputs: Vec<metal_render_map::InputElement>,
    /// Per-vertex `(slot, byte_offset, dxgi_format)` tuples for `RECTANGLES` expansion.
    pub(crate) rect_elements: Vec<(u32, u32, u32)>,
    /// Metal attachment pixel formats this PSO was compiled for.
    depth_write: bool,
    depth_compare: u8,
    stencil_write: bool,
    /// A stencil face compares with something other than `Always`.
    stencil_test: bool,
    /// This pipeline built without depth and stencil formats, once built: the
    /// pipeline of its draws in a pass that drops a depth-stencil attachment
    /// no draw uses (`VICTORY_METAL_OMIT_UNUSED_DS`).
    pub(crate) depthless: OnceLock<Arc<MetalGraphics>>,
    /// Settled once its twin can never stand in (`VICTORY_METAL_ENCODE_REST_FAST`).
    depthless_gate: super::metal_depthless_gate::DepthlessGate,
    /// Its twins without the color attachments a pass drops
    /// (`VICTORY_METAL_TBDR_TRIM_COLOR`), by their attachment formats.
    pub(crate) trim_twins: super::metal_tbdr_trim_color::TrimTwins<Arc<MetalGraphics>>,
    /// The color formats it was built for (0 for a slot without one).
    pub(crate) color_formats: [u32; 8],
    /// Color slots its draws write for the trim (`metal_tbdr_trim_color::trim_writes`).
    trim_writes: u8,
    pub(crate) depth_format: u32,
    pub(crate) stencil_format: u32,
    sample_count: u8,
    pub(crate) name: String,
    pub(crate) writes_shader_memory: bool,
    /// Neither stage writes anything but its attachments, its translator's
    /// root UAVs included ([`stage_read_only`]).
    read_only_stages: bool,
    primary_uav_table_offsets: Vec<u32>,
    pixel_uav_table_offsets: Vec<u32>,
    primary_uav_root_offsets: Vec<u32>,
    pixel_uav_root_offsets: Vec<u32>,
}

impl MetalGraphics {
    /// How its draws use a bound depth-stencil attachment.
    fn depth_use(&self) -> DepthUse {
        DepthUse {
            test: self.depth_compare != sys::WMTCompareFunction::WMTCompareFunctionAlways.0,
            write: self.depth_write || self.no_depth_write,
            stencil: self.stencil_write || self.stencil_test,
            twin: self.depthless.get().is_some(),
        }
    }

    /// What its draws' encoding depends on besides its attachment formats.
    fn draw_abi(&self) -> DrawAbi {
        DrawAbi {
            mesh: self.mesh,
            geometry: self.geometry.map(|g| [g.vertex_output_size, g.max_input_primitives, g.max_payload_size]),
            triangle_list_only: self.triangle_list_only,
            needs_draw_params: self.needs_draw_params,
            mesh_tg: self.mesh_tg,
            vertex_slots: self.vertex_slots,
        }
    }

    /// Whether `twin` runs the same shaders with the same bindings.
    fn same_bindings(&self, twin: &MetalGraphics) -> bool {
        twin.primary_shader.hash == self.primary_shader.hash
            && twin.pixel_shader.as_ref().map(|shader| &shader.hash) == self.pixel_shader.as_ref().map(|shader| &shader.hash)
            && twin.primary_uav_table_offsets == self.primary_uav_table_offsets
            && twin.pixel_uav_table_offsets == self.pixel_uav_table_offsets
            && twin.primary_uav_root_offsets == self.primary_uav_root_offsets
            && twin.pixel_uav_root_offsets == self.pixel_uav_root_offsets
            && twin.rect_elements == self.rect_elements
    }

    /// The trim's view of one of its draws ([`metal_tbdr_trim_color::plan`]).
    fn trim_draw(&self) -> super::metal_tbdr_trim_color::Draw<'_, Arc<MetalGraphics>> {
        super::metal_tbdr_trim_color::Draw {
            writes: self.trim_writes,
            colors: self.color_formats,
            depth: self.depth_format,
            stencil: self.stencil_format,
            twins: &self.trim_twins,
        }
    }

    /// The pipeline its draws encode with in a pass that drops its
    /// depth-stencil attachment (`omit_depth`) and the color slots `trim`.
    pub(crate) fn in_pass(&self, omit_depth: bool, trim: u8) -> &MetalGraphics {
        match self.trim_draw().pick(self.depthless.get().is_some(), omit_depth, trim) {
            trim_color::Pick::Trimmed(twin) => twin,
            trim_color::Pick::Depthless => self.depthless.get().map_or(self, |twin| twin),
            trim_color::Pick::Own => self,
        }
    }

    /// `VICTORY_METAL_STATE_CONTRACT`: whether its draws test or write a bound
    /// depth-stencil attachment at all, and whether they write it (the title's
    /// own depth write counts where a switch turned it off).
    pub(crate) fn depth_stencil_touch(&self) -> (bool, bool) {
        (!self.depth_use().untouched(), self.depth_write || self.no_depth_write || self.stencil_write)
    }

    /// Whether its draws leave a bound depth-stencil attachment untouched,
    /// and its depthless twin is not built yet.
    pub(crate) fn wants_depthless(&self) -> bool {
        let usage = self.depth_use();
        usage.untouched() && !usage.twin
    }
}

/// `VICTORY_METAL_OMIT_UNUSED_DS` (on unless `0`): a render pass whose draws
/// neither test nor write depth or stencil, and that clears neither, binds no
/// depth-stencil attachment ([`omit_depth_attachment`]).
pub(crate) fn omit_unused_ds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = lever_on(std::env::var("VICTORY_METAL_OMIT_UNUSED_DS").ok().as_deref());
        tracing::info!(on, "Metal render passes drop unused depth-stencil attachments (VICTORY_METAL_OMIT_UNUSED_DS)");
        on
    })
}

/// `VICTORY_METAL_MESH_ZERO_AXIS` (on only with `1`): an indirect mesh record
/// `(x, 0, 0)` with `x > 0` runs as `(x, 1, 1)`, as a direct `DispatchMeshX`
/// draws, instead of launching no group. Read once, with the translator.
fn mesh_zero_axis() -> bool {
    let on = victory_flags::flag_var!("VICTORY_METAL_MESH_ZERO_AXIS").as_deref() == Some("1");
    tracing::info!(on, "Metal indirect mesh records with a zero axis run one-dimensional (VICTORY_METAL_MESH_ZERO_AXIS)");
    on
}

/// `VICTORY_METAL_DEPTH_SYNC_L2` (on only with `1`): a render pass asks no
/// to-native depth copy for an attachment plane it does not load: one of an
/// attachment it drops, or one it loads `DontCare`
/// ([`attachment_native_loads`]).
pub(crate) fn depth_sync_l2() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = sync_l2_switch(std::env::var("VICTORY_METAL_DEPTH_SYNC_L2").ok().as_deref());
        tracing::info!(on, "Metal render passes skip depth copies of attachment planes they do not load (VICTORY_METAL_DEPTH_SYNC_L2)");
        on
    })
}

/// A skipped attachment copy ([`depth_sync_l2`]); the totals are logged at
/// powers of two of the copies saved.
fn note_depth_sync_l2(skip: AttachmentSkip, bytes: u64) {
    let saved = sync_l2_counts::note(skip, bytes);
    if saved != 0 && saved.is_power_of_two() {
        tracing::info!("{}", sync_l2_counts::line());
    }
}

/// Passes encoded without their unused depth-stencil attachment, and the
/// load and store bytes that saves (one load and one store of each plane).
static OMITTED_DEPTH_PASSES: AtomicU64 = AtomicU64::new(0);
static OMITTED_DEPTH_BYTES: AtomicU64 = AtomicU64::new(0);

fn note_omitted_depth(target: &MetalTargetRef) {
    let (width, height, samples) = target.raster_extent();
    let pixel = target.texture.pixel.0;
    let per_pixel = u64::from(gpu_profile::plane_bytes(pixel, gpu_profile::DEPTH))
        + if has_stencil(target.texture.pixel) { u64::from(gpu_profile::plane_bytes(pixel, gpu_profile::STENCIL)) } else { 0 };
    let bytes = 2 * u64::from(width) * u64::from(height) * u64::from(samples) * per_pixel;
    let passes = OMITTED_DEPTH_PASSES.fetch_add(1, Ordering::Relaxed) + 1;
    let total = OMITTED_DEPTH_BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes;
    if passes.is_power_of_two() {
        tracing::info!(passes, saved_load_store_mb = total >> 20, pixel, width, height,
            "Metal render pass dropped its unused depth-stencil attachment");
    }
}

/// One render target or depth-stencil attachment reference.
#[derive(Clone)]
pub(crate) struct MetalTargetRef {
    pub(crate) resource: usize,
    pub(crate) texture: Arc<MetalTexture>,
    pub(crate) level: u16,
    pub(crate) slice: u16,
    /// A view of `texture` in the format the render target view names (the
    /// sRGB or R32 twin of its own, `metal_rtv_format`): the color attachment
    /// of its draws and clears. Hazards, tiles and keys still use `texture`.
    pub(crate) format_view: Option<(sys::obj_handle_t, sys::WMTPixelFormat)>,
}

impl MetalTargetRef {
    /// The attachment as well as the subresource: a pass binds one view of
    /// a texture, so draws through its twin view never share a pass (or a
    /// folded clear) with draws through the texture.
    fn key(&self) -> (usize, u16, u16, sys::obj_handle_t) {
        (self.resource, self.level, self.slice, self.format_view.map_or(0, |(view, _)| view))
    }

    /// The texture a color pass binds for this target.
    pub(crate) fn attachment(&self) -> sys::obj_handle_t {
        self.format_view.map_or_else(|| self.texture.texture.handle(), |(view, _)| view)
    }

    /// The format a color pass binds this target in, and its pipelines are built for.
    pub(crate) fn attachment_pixel(&self) -> sys::WMTPixelFormat {
        self.format_view.map_or(self.texture.pixel, |(_, pixel)| pixel)
    }

    fn raster_extent(&self) -> (u32, u32, u8) {
        let desc = &self.texture.desc;
        let mip = |size: u32| size.checked_shr(u32::from(self.level)).unwrap_or(0).max(1);
        (mip(desc.width as u32), mip(desc.height), desc.sample_count.max(1) as u8)
    }

    /// Plane 0 is color or depth, plane 1 stencil.
    fn plane(&self, plane: u8) -> Plane {
        Plane { texture: self.texture.texture.handle(), resource: self.resource, level: self.level, slice: self.slice, plane }
    }

    /// The depth plane, and the stencil plane if the format has one.
    fn depth_planes(&self) -> impl Iterator<Item = Plane> + '_ {
        std::iter::once(self.plane(0)).chain(has_stencil(self.texture.pixel).then(|| self.plane(1)))
    }
}

/// The TBDR load and store actions of the attachments of one submission's
/// passes.
struct TilePlan<'a> {
    ops: &'a [&'a MetalOp],
    /// Where the discards are, in order.
    discards: Vec<usize>,
    tiles: std::cell::OnceCell<Vec<TileOp>>,
    /// What each op does to color planes, for `VICTORY_METAL_TBDR_LOAD_ELIDE`.
    forward: std::cell::OnceCell<Vec<super::metal_clear_forward::ForwardOp>>,
    /// `VICTORY_METAL_TBDR_STORE_ELIDE`'s decisions by plane, pass boundary
    /// and side (true: store), so each is counted once.
    elided: std::cell::RefCell<HashMap<(Plane, usize, bool), bool>>,
    /// The depth view snapshot `VICTORY_METAL_TBDR_PASS_DIET` proves blind
    /// draws with; `None` while it is off or a trace reads attachments.
    diet: Option<&'a HashMap<u64, Arc<DepthHeapViews>>>,
    /// Its decisions by plane and pass boundary, each counted once.
    dieted: std::cell::RefCell<HashMap<(Plane, usize), bool>>,
}

impl<'a> TilePlan<'a> {
    fn new(ops: &'a [&'a MetalOp], diet: Option<&'a HashMap<u64, Arc<DepthHeapViews>>>) -> Self {
        let discards = ops.iter().enumerate().filter(|(_, op)| matches!(op, MetalOp::Discard { .. })).map(|(n, _)| n).collect();
        Self { ops, discards, tiles: std::cell::OnceCell::new(), forward: std::cell::OnceCell::new(), elided: Default::default(),
            diet, dieted: Default::default() }
    }

    fn tiles(&self) -> &[TileOp] {
        self.tiles.get_or_init(|| self.ops.iter().copied().map(tile_op).collect())
    }

    /// The load of `plane` of `target` by a pass that starts with op `at`:
    /// skipped while a discard leaves it undefined.
    fn load(&self, target: &MetalTargetRef, plane: u8, at: usize) -> sys::WMTLoadAction {
        // Ops before the first discard in reach cannot make it undefined.
        let reach = at.saturating_sub(TILE_LOOKBACK);
        let first = self.discards.partition_point(|&n| n < reach);
        if let Some(&discard) = self.discards.get(first)
            && discard < at
            && (discarded_before(&self.tiles()[discard..at], &target.plane(plane))
                || self.elide(target, plane, at, false, |mode, bytes| {
                    store_elide::decide_load(mode, &self.tiles()[discard..at], &target.plane(plane), bytes)
                }))
        {
            sys::WMTLoadAction::WMTLoadActionDontCare
        } else {
            sys::WMTLoadAction::WMTLoadActionLoad
        }
    }

    /// The load of color `target` by a draw pass that starts with op `at`,
    /// and its clear value: [`Self::load`], or a clear to the value a full
    /// clear left it at (`VICTORY_METAL_TBDR_LOAD_ELIDE`).
    fn color_load(&self, target: &MetalTargetRef, at: usize) -> (sys::WMTLoadAction, Option<[f64; 4]>) {
        let load = self.load(target, 0, at);
        if load != sys::WMTLoadAction::WMTLoadActionLoad || !super::metal_clear_forward::enabled() {
            return (load, None);
        }
        let ops = self.forward.get_or_init(|| self.ops.iter().copied().map(clear_forward::forward_op).collect());
        match super::metal_clear_forward::forwarded_clear(&ops[..at], &target.plane(0), clear_forward::view(target)) {
            Some(color) => {
                super::metal_clear_forward::note_folded(clear_forward::load_bytes(target));
                (sys::WMTLoadAction::WMTLoadActionClear, Some(color))
            }
            None => (load, None),
        }
    }

    /// The store of `plane` of `target` by a pass that ends before op
    /// `from`: skipped when a full clear or discard overwrites it before
    /// anything might read it. A texture the guest reads back keeps it.
    fn store(&self, target: &MetalTargetRef, plane: u8, from: usize) -> sys::WMTStoreAction {
        let later = || self.tiles().get(from..).unwrap_or_default();
        if target.texture.writeback.is_none()
            && (overwritten_after(later(), &target.plane(plane))
                || self.elide(target, plane, from, true, |mode, bytes| {
                    store_elide::decide_store(mode, later(), &target.plane(plane), store_elide_aspect(target, plane), bytes)
                })
                || self.diet(target, plane, from))
        {
            sys::WMTStoreAction::WMTStoreActionDontCare
        } else {
            sys::WMTStoreAction::WMTStoreActionStore
        }
    }

    /// `VICTORY_METAL_TBDR_STORE_ELIDE`'s answer for a load (`store`
    /// false) or store of `plane` of `target` the base plan keeps, by
    /// `decide` with the mode and the plane's bytes. Each plane of each pass
    /// boundary `at` is decided and counted once; asked again, it answers
    /// the same.
    fn elide(&self, target: &MetalTargetRef, plane: u8, at: usize, store: bool, decide: impl FnOnce(store_elide::Mode, u64) -> bool) -> bool {
        let mode = store_elide::mode();
        if mode == store_elide::Mode::Off {
            return false;
        }
        let key = (target.plane(plane), at, store);
        if let Some(&skip) = self.elided.borrow().get(&key) {
            return skip;
        }
        let skip = decide(mode, store_elide_bytes(target, plane));
        self.elided.borrow_mut().insert(key, skip);
        skip
    }
}

impl TilePlan<'_> {
    /// `VICTORY_METAL_TBDR_PASS_DIET`'s answer for a depth or stencil store
    /// of `target` by a pass ending before op `from` that the plans above
    /// keep: later draws proven blind to its texture ([`draw_blind`]) are
    /// looked past. Each plane of each pass boundary is decided once.
    fn diet(&self, target: &MetalTargetRef, plane: u8, from: usize) -> bool {
        let Some(heaps) = self.diet else { return false };
        let aspect = store_elide_aspect(target, plane);
        if aspect == store_elide::Aspect::Color || !target.texture.tracks_depth_views() {
            return false;
        }
        let key = (target.plane(plane), from);
        if let Some(&skip) = self.dieted.borrow().get(&key) {
            return skip;
        }
        let attachment = AttachmentDepth { texture: target.texture.texture.handle(), resource: target.resource };
        let later = self.tiles().get(from..).unwrap_or_default();
        let skip = pass_diet::decide_store(pass_diet::mode(), later, &target.plane(plane), aspect, store_elide_bytes(target, plane),
            |i| matches!(self.ops[from + i], MetalOp::Draw(draw) if draw_blind(draw, heaps, attachment)));
        self.dieted.borrow_mut().insert(key, skip);
        skip
    }
}

/// Whether no view `draw` can reach names the depth texture `attachment`
/// (its Metal texture or its guest resource), by the heap snapshot depth
/// synchronization resolves the draw's depth reads with
/// ([`pass_diet::slots_blind`]).
fn draw_blind(draw: &MetalDrawCmd, heaps: &HashMap<u64, Arc<DepthHeapViews>>, attachment: AttachmentDepth) -> bool {
    let views = draw.heap.as_ref().and_then(|heap| heaps.get(&heap.handle()));
    pass_diet::slots_blind(no_depth_views(draw.heap.as_deref(), &draw.depth_images), views.is_some(),
        draw.depth_images.reads.as_deref(), draw.depth_images.writes.as_deref(), draw.heap_slots.as_deref(),
        |slot| views.and_then(|views| views.get(&slot)).is_some_and(|view| {
            let texture = view.texture();
            attachment.named_by(texture.texture.handle(), texture.resource_key)
        }))
}

/// Which plane `plane` of `target` is, for the store elision counts.
fn store_elide_aspect(target: &MetalTargetRef, plane: u8) -> store_elide::Aspect {
    let pixel = target.texture.pixel.0;
    if plane == 1 || (gpu_profile::plane_bytes(pixel, gpu_profile::DEPTH) == 0 && gpu_profile::plane_bytes(pixel, gpu_profile::STENCIL) != 0) {
        store_elide::Aspect::Stencil
    } else if gpu_profile::plane_bytes(pixel, gpu_profile::DEPTH) != 0 {
        store_elide::Aspect::Depth
    } else {
        store_elide::Aspect::Color
    }
}

/// The bytes one load or store of `plane` of `target` moves.
fn store_elide_bytes(target: &MetalTargetRef, plane: u8) -> u64 {
    let (width, height, samples) = target.raster_extent();
    let aspect = match store_elide_aspect(target, plane) {
        store_elide::Aspect::Color => gpu_profile::COLOR,
        store_elide::Aspect::Depth => gpu_profile::DEPTH,
        store_elide::Aspect::Stencil => gpu_profile::STENCIL,
    };
    u64::from(width) * u64::from(height) * u64::from(samples) * u64::from(gpu_profile::plane_bytes(target.texture.pixel.0, aspect))
}

/// What `op` does to attachment contents, for the TBDR load/store plan.
fn tile_op(op: &MetalOp) -> TileOp {
    match op {
        MetalOp::Discard { resource, texture, subresource } => TileOp::Discard(DiscardScope {
            texture: texture.texture.handle(),
            resource: *resource,
            sub: *subresource,
        }),
        MetalOp::ResolveUnread { .. } => TileOp::Inert,
        // A memory barrier, and a note for the next native depth user (`uav_exit`).
        MetalOp::UavBarrier(_) | MetalOp::DepthToNative { .. } => TileOp::Order,
        MetalOp::ClearRtv { target, .. } => TileOp::Clear { cleared: vec![target.plane(0)], kept: Vec::new() },
        MetalOp::ClearDsv { target, clear_depth, clear_stencil } => {
            let (mut cleared, mut kept) = (Vec::new(), Vec::new());
            for (plane, clears) in target.depth_planes().zip([clear_depth.is_some(), clear_stencil.is_some()]) {
                if clears { cleared.push(plane) } else { kept.push(plane) }
            }
            TileOp::Clear { cleared, kept }
        }
        MetalOp::ClearRects { target, value, .. } => TileOp::Clear {
            cleared: Vec::new(),
            kept: match value {
                ClearValue::Color(_) => vec![target.plane(0)],
                ClearValue::DepthStencil { .. } => target.depth_planes().collect(),
            },
        },
        MetalOp::Draw(draw) => {
            let attachments = draw.targets.iter().flatten().map(|target| target.plane(0))
                .chain(draw.depth.iter().flat_map(MetalTargetRef::depth_planes))
                .collect();
            if super::metal_submit_plan::dontcare_skip_draw() && attachment_only(draw) {
                super::metal_lever_telemetry::add(super::metal_lever_telemetry::Count::DontcareDraws, 1);
                TileOp::AttachmentDraw { attachments }
            } else {
                TileOp::Draw { attachments, writes: draw.pso.writes_shader_memory || draw.writes_image() }
            }
        }
        _ => TileOp::Other,
    }
}

#[derive(Clone)]
pub(crate) struct MetalIndirectArgs {
    pub(crate) buffer: Buffer,
    pub(crate) offset: u64,
    pub(crate) stride: u32,
    pub(crate) max_count: u32,
    pub(crate) count: Option<(Buffer, u64)>,
    /// Its guest mapping could not be refreshed at submission: `buffer`
    /// is the recorded allocation, which may not be the one the producers
    /// wrote (`metal_guest`). Never dispatched direct.
    pub(crate) stale: bool,
    /// The base of the title resource the arguments were taken from (0
    /// unknown): one binning round's (`metal_rt_resolve_scope::round_key`).
    pub(crate) round: u64,
    /// Heap/backing memory kind of the arguments buffer (`metal_barrier_access`).
    pub(crate) args_memory: crate::resource::BufferMemoryKind,
    /// Heap/backing memory kind of the optional count buffer (`metal_barrier_access`).
    pub(crate) count_memory: crate::resource::BufferMemoryKind,
}

impl MetalIndirectArgs {
    fn source(&self, kind: IndirectKind) -> IndirectSource<'_> {
        IndirectSource {
            kind,
            records: (&self.buffer, self.offset),
            stride: self.stride,
            max_count: self.max_count,
            count: self.count.as_ref().map(|(buffer, offset)| (buffer, *offset)),
        }
    }

    fn dispatch_ranges(&self) -> Option<Vec<IndirectMemoryRange>> {
        let bytes = u64::from(self.max_count.checked_sub(1)?) * u64::from(self.stride) + 12;
        let range = |buffer: &Buffer, offset: u64, bytes: u64| {
            if buffer.gpu_address == 0 {
                return None;
            }
            let gpu = GpuRange::new(buffer.gpu_address.checked_add(offset)?, bytes)?;
            let (va, len, start) = buffer.guest_window?;
            let delta = offset.checked_sub(start)?;
            if delta.checked_add(bytes)? > len {
                return None;
            }
            let title = GpuRange::new(va.checked_add(delta)?, bytes)?;
            Some(IndirectMemoryRange { gpu, title: Some(title) })
        };
        let mut ranges = vec![range(&self.buffer, self.offset, bytes)?];
        if let Some((buffer, offset)) = &self.count {
            ranges.push(range(buffer, *offset, 4)?);
        }
        Some(ranges)
    }
    /// The title bytes `[start, end)` of its records (each `record_bytes`
    /// long) and of its count; `None` when one is not inside its buffer's
    /// title window.
    fn title_ranges(&self, record_bytes: u64) -> Option<SmallVec<[(u64, u64); 2]>> {
        let title = |buffer: &Buffer, offset: u64, bytes: u64| {
            let (va, len, start) = buffer.guest_window?;
            let delta = offset.checked_sub(start)?;
            if delta.checked_add(bytes)? > len {
                return None;
            }
            let begin = va.checked_add(delta)?;
            Some((begin, begin.checked_add(bytes)?))
        };
        let bytes = u64::from(self.max_count.checked_sub(1)?) * u64::from(self.stride) + record_bytes;
        let mut ranges = SmallVec::new();
        ranges.push(title(&self.buffer, self.offset, bytes)?);
        if let Some((buffer, offset)) = &self.count {
            ranges.push(title(buffer, *offset, 4)?);
        }
        Some(ranges)
    }

    /// The GPU bytes of its records (each `record_bytes` long) and of its
    /// count; `None` for a buffer without a GPU address.
    fn ranges(&self, record_bytes: u64) -> (Option<GpuRange>, Option<GpuRange>) {
        let args_bytes = match self.max_count.checked_sub(1) {
            Some(last) => u64::from(last) * u64::from(self.stride) + record_bytes,
            None => 0,
        };
        let args_range = (self.buffer.gpu_address != 0)
            .then(|| GpuRange::new(self.buffer.gpu_address.saturating_add(self.offset), args_bytes))
            .flatten();
        let count_range = self.count.as_ref().and_then(|(buf, off)| {
            (buf.gpu_address != 0)
                .then(|| GpuRange::new(buf.gpu_address.saturating_add(*off), 4))
                .flatten()
        });
        (args_range, count_range)
    }
}

/// The list an indirect quad draw draws from (`DrawState::metal_execute_expanded`).
#[derive(Clone, Debug)]
pub(crate) struct ExpandedIndirect {
    /// The whole index view (or vertices from 0) expanded to triangles.
    pub(crate) indices: Vec<u32>,
    pub(crate) strip: bool,
    /// The title's records are DrawIndexedInstanced, not DrawInstanced.
    pub(crate) indexed: bool,
}

/// Which draw call a [`MetalDrawCmd`] executes.
#[derive(Clone)]
pub(crate) enum MetalDrawCall {
    Draw {
        primitive_type: sys::WMTPrimitiveType,
        vertex_start: u64,
        vertex_count: u64,
        instance_count: u32,
        base_instance: u32,
    },
    DrawIndexed {
        primitive_type: sys::WMTPrimitiveType,
        index_type: sys::WMTIndexType,
        index_count: u64,
        index_buffer: Buffer,
        index_buffer_offset: u64,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    },
    DrawGenerated {
        primitive_type: sys::WMTPrimitiveType,
        indices: Vec<u32>,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    },
    DrawIndirect {
        primitive_type: sys::WMTPrimitiveType,
        args: MetalIndirectArgs,
    },
    DrawIndexedIndirect {
        primitive_type: sys::WMTPrimitiveType,
        index_type: sys::WMTIndexType,
        index_buffer: Buffer,
        index_buffer_offset: u64,
        index_capacity: u32,
        args: MetalIndirectArgs,
    },
    /// An indirect quad list or strip: triangles from a u32 list staged with
    /// the draw, its records translated into that list.
    DrawExpandedIndirect {
        expanded: ExpandedIndirect,
        args: MetalIndirectArgs,
    },
    DrawMesh {
        grid: [u64; 3],
    },
    DrawMeshIndirect {
        args: MetalIndirectArgs,
    },
}

impl MetalDrawCall {
    fn reads_indirect_args(&self) -> bool {
        matches!(self, Self::DrawIndirect { .. } | Self::DrawIndexedIndirect { .. } | Self::DrawExpandedIndirect { .. } | Self::DrawMeshIndirect { .. })
    }

    /// Its indirect arguments and the bytes of one record.
    fn indirect_record(&self) -> Option<(&MetalIndirectArgs, u64)> {
        match self {
            Self::DrawIndirect { args, .. } => Some((args, 16)),
            Self::DrawIndexedIndirect { args, .. } => Some((args, 20)),
            Self::DrawExpandedIndirect { expanded, args } => Some((args, if expanded.indexed { 20 } else { 16 })),
            Self::DrawMeshIndirect { args } => Some((args, 12)),
            _ => None,
        }
    }

    fn indirect_arg_ranges(&self) -> (Option<GpuRange>, Option<GpuRange>) {
        self.indirect_record().map_or((None, None), |(args, record_bytes)| args.ranges(record_bytes))
    }

    /// For an indirect draw, the title bytes of its arguments and count
    /// (`None` inside when not all known).
    fn indirect_title_ranges(&self) -> Option<Option<SmallVec<[(u64, u64); 2]>>> {
        self.indirect_record().map(|(args, record_bytes)| args.title_ranges(record_bytes))
    }
}

/// One recorded draw call for the native Metal backend.
#[derive(Clone)]
pub(crate) struct MetalDrawCmd {
    pub(crate) pso: Arc<MetalGraphics>,
    pub(crate) heap: Option<Arc<Buffer>>,
    pub(crate) sampler_heap: Option<Arc<Buffer>>,
    /// Exact view-heap slots, or None when the shader can compute its indices.
    pub(crate) heap_slots: Option<Vec<u32>>,
    pub(crate) deferred_slots: Vec<super::metal_submit_plan::DeferredSlot>,
    pub(crate) primary_top: Vec<u8>,
    pub(crate) primary_tables: Vec<(u32, DescriptorEntry)>,
    pub(crate) pixel_top: Vec<u8>,
    pub(crate) pixel_tables: Vec<(u32, DescriptorEntry)>,
    pub(crate) targets: Vec<Option<MetalTargetRef>>,
    pub(crate) depth: Option<MetalTargetRef>,
    /// The planes `depth`'s guest view leaves read-only ([`written_attachment`]).
    pub(crate) dsv_read_only: DsvReadOnly,
    pub(crate) raster: RecordedRaster,
    pub(crate) blend_factor: Option<[f32; 4]>,
    pub(crate) stencil_ref: Option<u8>,
    /// `(metal_buffer_index = 6 + slot, buffer, offset)`
    pub(crate) vertex_buffers: Vec<(u8, Buffer, u64)>,
    /// Expanded vertex buffer data staged into `DataRing` (e.g. `RECTANGLES` topology).
    pub(crate) staged_vbs: Vec<(u8, Vec<u8>)>,
    pub(crate) geometry_vertices: Option<Box<[u8; msc::VERTEX_TABLE_SLOTS * 16]>>,
    pub(crate) call: MetalDrawCall,
    pub(crate) depth_images: DepthImageSlots,
    pub(crate) depth_write_scope: Option<Arc<DepthWriteExclusions<MetalTexture>>>,
    pub(crate) cbv_write_queries: Option<Arc<super::metal_depth_uav_scope::DrawCbvWriteQueries>>,
    pub(crate) trace_uavs: Vec<super::metal_render_trace::WriteKey>,
    /// `VICTORY_METAL_DEPS_CENSUS=1`: resolved shader texture accesses and exactness (`None` when off).
    pub(crate) census_textures: Option<Box<super::metal_deps_census::DrawCensusTextures>>,
    pub(crate) primary_guest_roots: Vec<super::metal_guest::GuestRoot>,
    pub(crate) pixel_guest_roots: Vec<super::metal_guest::GuestRoot>,
    /// Constant windows of each stage, bound at each submission (`metal_const_window`).
    pub(crate) primary_windows: super::metal_const_window::StageWindows,
    pub(crate) pixel_windows: super::metal_const_window::StageWindows,
}

impl MetalDrawCmd {
    fn depth_binding(&self) -> DepthBinding<'_> {
        self.depth_binding_with(None)
    }

    fn depth_binding_with<'a>(&'a self, slots_override: Option<&'a DepthImageSlots>) -> DepthBinding<'a> {
        DepthBinding {
            heap: self.heap.as_deref(),
            slots: slots_override.unwrap_or(&self.depth_images),
            scope: self.depth_write_scope.as_deref(),
            attachment: self.depth.as_ref().map(MetalTargetRef::attached_depth),
        }
    }

    pub(super) fn writes_image(&self) -> bool {
        self.heap.is_some() && (
            self.pso.primary_translation.image_stores
                || self.pso.pixel_translation.as_ref().is_some_and(|s| s.image_stores)
        )
    }
}

/// One chronological operation recorded into a command list for Metal.
#[derive(Clone)]
pub(crate) enum MetalOp {
    Compute(Arc<MetalCmd>),
    /// Skin's probe inputs get the ray-off ambient light before the skin
    /// draw after it ([`super::metal_ambient::SkinFill`]).
    SkinFill(Arc<super::metal_ambient::SkinFill>),
    Upscale(Arc<(crate::ffx::UpscaleDispatch, UpscaleTextures)>),
    /// Ray-tracing structure builds of one run, in submit order
    /// (`metal_rt_bridge`).
    Rt(Arc<super::metal_rt_bridge::RtRun>),
    Draw(Arc<MetalDrawCmd>),
    Wait(crate::list::ValueWait),
    Write {
        address: u64,
        what: crate::queue::Written,
        bytes: usize,
    },
    WriteBuffer {
        dst: Buffer,
        offset: u64,
        address: u64,
        value: u64,
        bytes: usize,
    },
    DepthToNative { resource: usize },
    /// A guest barrier batch that orders memory, and what it orders. The
    /// encoder orders all memory at every one; plans read the scope.
    UavBarrier(BarrierScope),
    ClearRtv {
        target: MetalTargetRef,
        color: [f64; 4],
    },
    ClearDsv {
        target: MetalTargetRef,
        clear_depth: Option<f32>,
        clear_stencil: Option<u8>,
    },
    ClearRects {
        target: MetalTargetRef,
        scissors: Vec<ClearScissor>,
        value: ClearValue,
    },
    Resolve {
        src: Arc<MetalTexture>,
        dst: Arc<MetalTexture>,
        dst_resource: usize,
        plan: ResolvePlan,
    },
    /// A guest `DiscardResource` of whole subresources, which leaves their
    /// contents undefined until written. Encodes nothing: the next pass may
    /// skip loading them, the pass before may skip storing them.
    Discard {
        resource: usize,
        texture: Arc<MetalTexture>,
        /// One mip and slice (every plane), or `None` for all of them.
        subresource: Option<(u16, u16)>,
    },
    /// The next op is a [`MetalOp::Resolve`] whose destination the last
    /// `draws` draws before this op cannot access: the guest's barriers
    /// keep it out of shader reach throughout them. Encodes nothing.
    ResolveUnread { draws: usize },
    CopyTexture {
        dst: Arc<MetalTexture>,
        dst_mip: u32,
        dst_slice: u32,
        dst_origin: [u64; 3],
        src: Arc<MetalTexture>,
        src_mip: u32,
        src_slice: u32,
        src_origin: [u64; 3],
        size: [u64; 3],
        /// How the copy reaches matching formats (`MetalBackend::copy_cast`).
        cast: super::metal_texture::CopyCast,
    },
    CopyBufferToTexture {
        src: Buffer,
        src_offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
        size: [u64; 3],
        dst: Arc<MetalTexture>,
        dst_slice: u32,
        dst_mip: u32,
        dst_origin: [u64; 3],
    },
    CopyTextureToBuffer {
        src: Arc<MetalTexture>,
        src_slice: u32,
        src_mip: u32,
        src_origin: [u64; 3],
        size: [u64; 3],
        dst: Buffer,
        dst_offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
    },
    CopyMemory {
        dst: usize,
        src: usize,
        len: usize,
    },
    CopyBuffer {
        dst: Buffer,
        dst_offset: u64,
        src: Buffer,
        src_offset: u64,
        len: u64,
        /// The title bytes read and written, to tell which copies can share
        /// a blit encoder (two wrappers of the same pages alias).
        ranges: CopyRanges,
        /// Metal's blit refuses it (an offset or length not a multiple of 4,
        /// or ranges that overlap): a compute byte copy instead
        /// ([`MetalBackend::encode_byte_copy`]).
        byte_copy: bool,
    },
}

/// A submit-time plan borrows the recording. Only commands whose contents
/// must change (rebound buffers or synthetic barrier scopes) are owned here.
pub(super) enum PlannedOp<'a> {
    Borrowed(&'a MetalOp),
    Owned(Box<MetalOp>),
}

impl PlannedOp<'_> {
    pub(super) fn as_ref(&self) -> &MetalOp {
        match self {
            Self::Borrowed(op) => op,
            Self::Owned(op) => op,
        }
    }
}

impl MetalOp {
    /// Renderer state this op uses that the title cannot fence: its packet
    /// stays on the primary queue (`metal_async_queue::first_private`).
    pub(crate) fn private(&self) -> Option<async_queue::Private> {
        match self {
            Self::Upscale(_) => Some(async_queue::Private::Upscale),
            Self::Rt(_) => Some(async_queue::Private::Rt),
            Self::SkinFill(_) => Some(async_queue::Private::Ambient),
            Self::Compute(cmd) if cmd.ambient.is_some() => Some(async_queue::Private::Ambient),
            _ => None,
        }
    }

    fn tag(&self) -> OpTag {
        match self {
            Self::Compute(_) => OpTag::Compute,
            Self::SkinFill(_) => OpTag::SkinFill,
            Self::Rt(_) => OpTag::Rt,
            Self::Upscale(_) => OpTag::Upscale,
            Self::Draw(_) => OpTag::Draw,
            Self::Wait(_) => OpTag::Wait,
            Self::Write { .. } => OpTag::Write,
            Self::WriteBuffer { .. } => OpTag::WriteBuffer,
            Self::DepthToNative { .. } => OpTag::DepthToNative,
            Self::UavBarrier(_) => OpTag::UavBarrier,
            Self::ClearRtv { .. } => OpTag::ClearRtv,
            Self::ClearDsv { .. } => OpTag::ClearDsv,
            Self::ClearRects { .. } => OpTag::ClearRects,
            Self::Resolve { .. } => OpTag::Resolve,
            Self::Discard { .. } => OpTag::Discard,
            Self::ResolveUnread { .. } => OpTag::ResolveUnread,
            Self::CopyTexture { .. } => OpTag::CopyTexture,
            Self::CopyBufferToTexture { .. } => OpTag::CopyBufferToTexture,
            Self::CopyTextureToBuffer { .. } => OpTag::CopyTextureToBuffer,
            Self::CopyMemory { .. } => OpTag::CopyMemory,
            Self::CopyBuffer { .. } => OpTag::CopyBuffer,
        }
    }

    fn copy_access(&self) -> Option<CopyAccess> {
        let tex = |t: &MetalTexture, mip, slice, mut origin: [u64; 3], mut size: [u64; 3]| {
            // A partially covered BC block still aliases the entire block.
            if let Some(format) = super::metal_map::format_props(crate::resource::pc_format(t.desc.format) as i32) {
                for (i, block) in [format.block_width, format.block_height].into_iter().enumerate() {
                    let block = u64::from(block.max(1));
                    let end = origin[i].saturating_add(size[i]).div_ceil(block);
                    origin[i] /= block;
                    size[i] = end - origin[i];
                }
            } else {
                origin = [0; 3];
                size = [u64::MAX; 3];
            }
            CopyRegion::Texture { handle: t.texture.handle(), resource: t.resource_key, mip, slice, origin, size }
        };
        let buf = |b: &Buffer, offset: u64, row: u32, image: u32, size: [u64; 3]| {
            // Include row padding. bytes_per_image bounds the rows even for BC formats.
            let last_image = u64::from(row).saturating_mul(size[1]);
            let pitch = u64::from(image);
            let span = pitch.saturating_mul(size[2].saturating_sub(1))
                .saturating_add(if pitch == 0 { last_image } else { last_image.min(pitch) });
            CopyRegion::Buffer { handle: b.handle(), lo: offset, hi: offset.saturating_add(span) }
        };
        let (read, write) = match self {
            Self::CopyTexture { src, src_mip, src_slice, src_origin, dst, dst_mip, dst_slice, dst_origin, size, .. } =>
                (tex(src, *src_mip, *src_slice, *src_origin, *size), tex(dst, *dst_mip, *dst_slice, *dst_origin, *size)),
            Self::CopyBufferToTexture { src, src_offset, bytes_per_row, bytes_per_image, size, dst, dst_mip, dst_slice, dst_origin } =>
                (buf(src, *src_offset, *bytes_per_row, *bytes_per_image, *size), tex(dst, *dst_mip, *dst_slice, *dst_origin, *size)),
            Self::CopyTextureToBuffer { src, src_mip, src_slice, src_origin, size, dst, dst_offset, bytes_per_row, bytes_per_image } =>
                (tex(src, *src_mip, *src_slice, *src_origin, *size), buf(dst, *dst_offset, *bytes_per_row, *bytes_per_image, *size)),
            _ => return None,
        };
        Some(CopyAccess { read, write })
    }

    /// `VICTORY_METAL_DEPTH_SYNC_ELIDE` E1: the depth subresource this copy
    /// overwrites whole (`encodes`: the run's unready filter keeps it).
    fn depth_overwrite(&self, encodes: bool) -> Option<super::metal_depth_elide::Overwritten> {
        use super::metal_depth_elide::CopyWrite;
        let (dst, mip, slice, origin, size, source, write) = match self {
            Self::CopyTexture { dst, dst_mip, dst_slice, dst_origin, size, src, src_mip, cast, .. } => {
                let direct = matches!(cast, super::metal_texture::CopyCast::Direct);
                let write = CopyWrite::Texture {
                    src: src.pixel.0, dst: dst.pixel.0,
                    src_samples: src.desc.sample_count.max(1), dst_samples: dst.desc.sample_count.max(1), direct,
                };
                (dst, *dst_mip, *dst_slice, *dst_origin, *size, src.metal_mip(*src_mip).is_some() && encodes, write)
            }
            Self::CopyBufferToTexture { dst, dst_mip, dst_slice, dst_origin, size, bytes_per_image, .. } =>
                (dst, *dst_mip, *dst_slice, *dst_origin, *size, true, CopyWrite::Buffer { bytes_per_image: *bytes_per_image }),
            _ => return None,
        };
        let key = dst.depth_subresource(u16::try_from(mip).ok()?, u16::try_from(slice).ok()?, 0);
        super::metal_depth_elide::overwritten(
            super::metal_depth_elide::Overwritten { texture: key.texture, level: key.level, slice: key.slice },
            write,
            super::metal_depth_elide::copy_covers(origin, size, dst.extent(mip)),
            source && dst.metal_mip(mip).is_some(),
            has_stencil(dst.pixel),
        )
    }

    fn copy_depth<'a>(&'a self, reads: &mut DepthTargets<'a>, writes: &mut DepthTargets<'a>) {
        if let Self::CopyTexture { src, src_mip, src_slice, .. } | Self::CopyTextureToBuffer { src, src_mip, src_slice, .. } = self {
            src.add_native_depth(reads, *src_mip as u16, *src_slice as u16, [true; 2]);
        }
        if let Self::CopyTexture { dst, dst_mip, dst_slice, .. } | Self::CopyBufferToTexture { dst, dst_mip, dst_slice, .. } = self {
            dst.add_native_depth(writes, *dst_mip as u16, *dst_slice as u16, [true; 2]);
        }
    }
}

fn indirect_draw_source(op: &MetalOp) -> Option<IndirectSource<'_>> {
    match op {
        MetalOp::Draw(draw) => draw.call.translated_source(draw.pso.geometry),
        _ => None,
    }
}

fn indirect_hoist_op(op: &MetalOp) -> HoistOp {
    match op {
        MetalOp::Draw(draw) => HoistOp::Draw { writes: draw.pso.writes_shader_memory },
        MetalOp::ClearRtv { .. } | MetalOp::ClearDsv { .. } => HoistOp::Clear,
        MetalOp::UavBarrier(_) => HoistOp::Barrier,
        _ => HoistOp::Boundary,
    }
}

fn draw_may_write_indirect_args(draw: &MetalDrawCmd) -> bool {
    let pso = &draw.pso;
    // Attachmentless draws request UAV ordering even if the decoded shader
    // programs have no stores. Keep that ordering in the render encoder.
    pso.writes_shader_memory && (!draw.raster.grid.requires_uav_boundary()
        || pso.geometry.is_some()
        || pso.primary_translation.stores || pso.primary_translation.image_stores
        || pso.pixel_translation.as_ref().is_some_and(|pixel| pixel.stores || pixel.image_stores))
}

/// Whether `draw` can write to buffer memory (excludes read-only and
/// `image_stores`-only draws, which write only private Metal textures).
fn draw_may_write_buffer(draw: &MetalDrawCmd) -> bool {
    let pso = &draw.pso;
    pso.writes_shader_memory && (draw.raster.grid.requires_uav_boundary()
        || pso.geometry.is_some()
        || pso.primary_translation.stores
        || pso.pixel_translation.as_ref().is_some_and(|pixel| pixel.stores))
}

/// Top-level argument buffer byte offsets of `TableUav` and non-faults `Uav`
/// root slots for one stage, precomputed once at PSO creation.
pub(super) fn uav_root_offsets(host: &victory_shader::emit::HostShader, top: &TopLevel) -> (Vec<u32>, Vec<u32>) {
    use super::metal::{RootSlot, root_layout};
    let mut table_offsets = Vec::new();
    let mut root_offsets = Vec::new();
    for (idx, slot) in root_layout(host).into_iter().enumerate() {
        match slot {
            RootSlot::TableUav(_) => {
                if let Some(at) = top.offset_of(idx) {
                    table_offsets.push(at);
                }
            }
            RootSlot::Uav(s)
                if s != victory_shader::emit::SLOT_FAULTS && s != victory_shader::emit::SLOT_CONST_WINDOW_FAULTS =>
            {
                if let Some(at) = top.offset_of(idx) {
                    root_offsets.push(at);
                }
            }
            _ => {}
        }
    }
    (table_offsets, root_offsets)
}

/// The bytes of one D3D12 dispatch argument record.
const DISPATCH_ARGS_BYTES: u64 = 12;

fn record_uav_entry(entry: DescriptorEntry, guard: &mut IndirectOverlapGuard) {
    if let Some(range) = GpuRange::new(entry.gpu_va, entry.metadata & 0xffff_ffff) {
        guard.record_uav(range);
    }
}

/// Records the one-view tables at `uav_offsets` (`TableUav` root slots).
fn record_table_uavs(tables: &[(u32, DescriptorEntry)], uav_offsets: &[u32], guard: &mut IndirectOverlapGuard) {
    for &(at, entry) in tables {
        if uav_offsets.contains(&at) {
            record_uav_entry(entry, guard);
        }
    }
}

/// Records the root UAV addresses at `offsets` of `top`, 4 MiB long when
/// no guest root gives their size.
fn record_root_uavs(offsets: &[u32], top: &[u8], guest_roots: &[super::metal_guest::GuestRoot], guard: &mut IndirectOverlapGuard) {
    for &at in offsets {
        let at_usize = at as usize;
        if let Some(bytes) = top.get(at_usize..at_usize + 8) {
            let gpu_va = u64::from_le_bytes(bytes.try_into().unwrap());
            let len = guest_roots
                .iter()
                .find(|r| {
                    let (_, _, offset, table, _) = r.trace_binding();
                    offset == at && !table
                })
                .map_or(4 << 20, |r| r.trace_binding().1);
            if let Some(range) = GpuRange::new(gpu_va, len) {
                guard.record_uav(range);
            }
        }
    }
}

/// What [`MetalBackend::mark_interval_early`] decided for one encoder:
/// translations moved to their interval's start and the sites they form;
/// translations kept in place because an earlier dispatch of the interval
/// binds a buffer UAV over their bytes, or binds what the guard cannot list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct IntervalTally {
    hoisted: u64,
    sites: u64,
    overlap: u64,
    unknown: u64,
    /// `VICTORY_METAL_XLATE_ROLLING_SITES`: translations kept in place that
    /// opened a site, and later ones that joined such a site.
    restarts: u64,
    rolled: u64,
}

static INDIRECT_SAME_PASS_OVERLAP: AtomicU64 = AtomicU64::new(0);
static INDIRECT_SYNC_CUTS_SAVED: AtomicU64 = AtomicU64::new(0);
static INDIRECT_HOIST_CUTS_SAVED: AtomicU64 = AtomicU64::new(0);
static INDIRECT_GUARD_NS: AtomicU64 = AtomicU64::new(0);

/// Times into `indirect_guard_ns` (none with `VICTORY_METAL_CLOCK_DIET=1`).
struct IndirectGuardTimer(Option<Instant>);

thread_local! {
    /// Set while R1's `shadow` dry pass runs its guard: no lap of its own.
    static INDIRECT_GUARD_QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl IndirectGuardTimer {
    #[inline]
    fn start() -> Self {
        Self(crate::clock_diet::start(!INDIRECT_GUARD_QUIET.with(std::cell::Cell::get)))
    }
}

impl Drop for IndirectGuardTimer {
    #[inline]
    fn drop(&mut self) {
        if let Some(start) = self.0 {
            INDIRECT_GUARD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// Cumulative `(indirect_same_pass_overlap, indirect_arg_only_barriers, indirect_sync_cuts_saved, indirect_hoist_cuts_saved, indirect_guard_ns)`.
pub(crate) fn indirect_writer_exact_counts() -> (u64, u64, u64, u64, u64) {
    (
        INDIRECT_SAME_PASS_OVERLAP.load(Ordering::Relaxed),
        crate::list::indirect_arg_only_barriers(),
        INDIRECT_SYNC_CUTS_SAVED.load(Ordering::Relaxed),
        INDIRECT_HOIST_CUTS_SAVED.load(Ordering::Relaxed),
        INDIRECT_GUARD_NS.load(Ordering::Relaxed),
    )
}

pub(crate) fn indirect_writer_exact() -> IndirectWriterExact {
    static MODE: OnceLock<IndirectWriterExact> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = IndirectWriterExact::parse(std::env::var("VICTORY_METAL_INDIRECT_WRITER_EXACT").ok().as_deref());
        match mode {
            IndirectWriterExact::Shadow => {
                tracing::info!("Metal indirect writer exact: shadow mode (legacy cuts/hoists kept, overlap guard + savings counters active)");
            }
            IndirectWriterExact::On => {
                tracing::info!("Metal indirect writer exact: sync rule enabled with same-pass UAV overlap guard");
            }
        }
        mode
    })
}

fn indirect_xlate_batch() -> IndirectXlateBatch {
    static MODE: OnceLock<IndirectXlateBatch> = OnceLock::new();
    *MODE.get_or_init(|| IndirectXlateBatch::parse(std::env::var("VICTORY_METAL_INDIRECT_XLATE_BATCH").ok().as_deref()))
}

/// `VICTORY_METAL_RT_XLATE_BATCH` (`1`, `shadow`; default off): batch the
/// indirect translations of serial encoders with ray-resolve dispatches
/// ([`compute_xlate_batch_rule`]).
fn rt_xlate_batch() -> IndirectXlateBatch {
    static MODE: OnceLock<IndirectXlateBatch> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = IndirectXlateBatch::parse(std::env::var("VICTORY_METAL_RT_XLATE_BATCH").ok().as_deref());
        if mode != IndirectXlateBatch::Off {
            tracing::info!(?mode, "Metal ray-resolve indirect translations batched in serial encoders");
        }
        mode
    })
}

fn trace_indirect_split(frame: u64, start: usize, draws: &[&MetalOp], consumer: &MetalDrawCmd) {
    let (kind, args) = match &consumer.call {
        MetalDrawCall::DrawIndirect { args, .. } => ("draw", args),
        MetalDrawCall::DrawIndexedIndirect { args, .. } => ("indexed", args),
        MetalDrawCall::DrawExpandedIndirect { args, .. } => ("expanded", args),
        MetalDrawCall::DrawMeshIndirect { args } => ("mesh", args),
        _ => return,
    };
    let writers: Vec<_> = draws.iter().enumerate().filter_map(|(offset, op)| {
        let MetalOp::Draw(draw) = op else { return None };
        if !draw_may_write_indirect_args(draw) { return None; }
        let primary = &draw.pso.primary_translation;
        let pixel = draw.pso.pixel_shader.as_ref().zip(draw.pso.pixel_translation.as_ref())
            .map(|(shader, t)| (shader.hash.as_str(), t.stores, t.image_stores));
        Some((start + offset, (&draw.pso.primary_shader.hash, primary.stores, primary.image_stores), pixel))
    }).collect();
    tracing::debug!(target: "metal_indirect_splits", frame, ?writers,
        consumer_op = start + draws.len(), consumer_shader = %consumer.pso.primary_shader.hash,
        consumer_pixel = ?consumer.pso.pixel_shader.as_ref().map(|shader| &shader.hash),
        kind, translates = consumer.call.translated_source(consumer.pso.geometry).is_some(),
        geometry = consumer.pso.geometry.is_some(), records = args.max_count, stride = args.stride,
        arguments = ?(args.buffer.handle(), args.offset), count = ?args.count.as_ref().map(|(buffer, offset)| (buffer.handle(), *offset)),
        "Metal render pass split before indirect draw");
}

/// Resolve aligned immediate writes before splitting a guest queue packet.
pub(crate) fn gpu_write(address: u64, what: crate::queue::Written, bytes: usize) -> Option<MetalOp> {
    let crate::queue::Written::Value(value) = what else { return None };
    if address == 0 || address % 4 != 0 || !matches!(bytes, 4 | 8) {
        return None;
    }
    let backend = super::metal::backend()?;
    memory_order(&backend.device)?;
    // Built here, off the encoder, as the byte copier is: the encoder only
    // looks it up (`write_in_cs_pipeline`).
    build_write_in_cs_pipeline(&backend.device);
    use super::metal_dual_name::{Site, at};
    let (dst, offset) = at(Site::CopyDst, true, || backend.title_window_now(address, bytes as u64))?;
    Some(MetalOp::WriteBuffer { dst, offset, address, value, bytes })
}

/// Resolve copies that can stay on Metal. CPU memmoves are kept in the
/// guest queue and run after its previous submission completes.
/// A copy at any alignment, or with overlapping ranges, stays on Metal as a
/// byte copy.
pub(crate) fn gpu_copy(dst: usize, src: usize, len: usize) -> Option<MetalOp> {
    let byte_copy = blit_refuses(dst, src, len);
    if byte_copy && !byte_copy_takes(dst, src, len) {
        return None;
    }
    let backend = super::metal::backend()?;
    memory_order(&backend.device)?;
    if byte_copy { byte_copier(&backend.device)?; } else { build_copy_in_cs_pipeline(&backend.device); }
    let len = len as u64;
    let ranges = CopyRanges::new(src as u64, dst as u64, len);
    use super::metal_dual_name::{Site, at};
    let (src, src_offset) = at(Site::CopySrc, false, || backend.title_window_now(src as u64, len))?;
    let (dst, dst_offset) = at(Site::CopyDst, true, || backend.title_window_now(dst as u64, len))?;
    Some(MetalOp::CopyBuffer { dst, dst_offset, src, src_offset, len, ranges, byte_copy })
}

/// Metal's buffer blit needs offsets and a length that are multiples of 4,
/// and its source and destination must not overlap.
fn blit_refuses(dst: usize, src: usize, len: usize) -> bool {
    dst.abs_diff(src) < len || !(dst | src | len).is_multiple_of(4)
}

/// The most bytes of an overlapping byte copy: they go through scratch.
const BYTE_COPY_SCRATCH_MAX: u64 = 16 << 20;

/// Whether the byte copy takes a copy the blit refuses.
fn byte_copy_takes(dst: usize, src: usize, len: usize) -> bool {
    use crate::queue::{DeferCount, count_deferred};
    let limit = if dst.abs_diff(src) < len { BYTE_COPY_SCRATCH_MAX } else { victory_metal::byte_copy::MAX_LEN };
    let fits = len as u64 <= limit;
    if !fits { count_deferred(DeferCount::ByteCopyTooLong); }
    fits
}

/// Byte copies the encoder refused (no scratch, no pipeline, a failed
/// encoder): memmoves once the GPU work up to `serial` completed, as the
/// held path makes them, instead of losing them. Work after them in the
/// same submission has run on the GPU without them.
/// Each made copy marks its destination written, as a worker copy does.
fn copy_after_submission(copies: &[CopyRanges], serial: u64) {
    use crate::queue::{DeferCount, count_deferred};
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    wait_submission(serial);
    if super::metal_shutdown::device_lost() { return; }
    let copies: Vec<_> = copies.iter()
        .map(|ranges| (ranges.src.0 as usize, ranges.dst.0 as usize, (ranges.src.1 - ranges.src.0) as usize))
        .collect();
    let first = crate::queue::run_late_copies(&copies, &WARNED, cpu_copy_committed, |dst, len| {
        cpu_copy_written(dst, len);
        count_deferred(DeferCount::ByteCopyCpuFallback);
    });
    if first {
        tracing::warn!(copies = copies.len(), serial,
            "Metal byte copy not encoded: copied on the CPU after its submission, which ran the work encoded after it without it");
    }
}

/// The compute byte copy (`None`: its pipeline failed to build).
fn byte_copier(device: &Device) -> Option<&'static victory_metal::byte_copy::ByteCopier> {
    static COPIER: OnceLock<Option<victory_metal::byte_copy::ByteCopier>> = OnceLock::new();
    let copier = COPIER.get_or_init(|| victory_metal::byte_copy::ByteCopier::new(device)
        .inspect_err(|error| tracing::warn!(%error, "Metal byte copy pipeline unavailable: such copies stay on the CPU"))
        .ok()).as_ref();
    if copier.is_none() { crate::queue::count_deferred(crate::queue::DeferCount::ByteCopyNoPipeline); }
    copier
}

/// The value write kernel of `VICTORY_METAL_WRITE_BUFFER_IN_CS`, built by
/// [`build_write_in_cs_pipeline`] when the first value write is made.
static WRITE_IN_CS_PIPELINE: OnceLock<Option<victory_metal::ComputePipeline>> = OnceLock::new();

/// Builds the value write kernel once, with the lever on. Called where a
/// value write is made (`gpu_write`), never under the submission locks.
fn build_write_in_cs_pipeline(device: &Device) {
    use super::metal_write_in_cs as write_in_cs;
    if !write_in_cs::enabled() { return; }
    WRITE_IN_CS_PIPELINE.get_or_init(|| device.compute_pipeline_msl(write_in_cs::MSL, write_in_cs::FUNCTION)
        .inspect_err(|error| tracing::warn!(%error, "[vm-write-buf-cs] write kernel unavailable: writes keep the blit"))
        .ok());
}

/// The value write kernel if already built: `None` with the lever off,
/// before any value write was made (nothing to keep) or when it failed to
/// build (writes keep the blit). Never compiles: the encoder calls it under
/// the submission and ring locks.
fn write_in_cs_pipeline() -> Option<&'static victory_metal::ComputePipeline> {
    WRITE_IN_CS_PIPELINE.get().and_then(Option::as_ref)
}

/// Whether a title compute encoder may take `op` in between its dispatches
/// as a value write with `VICTORY_METAL_WRITE_BUFFER_IN_CS` on, for the
/// guest queue's list boundary barriers: such a write does not end the
/// encoder. A list records a value write as
/// `MetalOp::Write` and `submit_metal` makes it a `WriteBuffer`
/// (`gpu_write`), so a recorded one counts too: a 4 or 8 byte value at a
/// 4-byte aligned address. Its window offset is not known yet, so this may
/// take a write the encoder later splits at; that costs only a barrier.
pub(crate) fn may_keep_write(op: &MetalOp) -> bool {
    match op {
        MetalOp::WriteBuffer { .. } => kept_in_cs(op, true, false),
        MetalOp::Write { address, what: crate::queue::Written::Value(_), bytes } =>
            matches!(*bytes, 4 | 8) && *address % 4 == 0,
        _ => false,
    }
}

/// The (encoded dispatch count, first pipeline) of each part of the compute
/// run `ops` between its kept value writes and buffer copies, as each
/// part's own encoder would choose its concurrency
/// (`ConcurrentCsConfig::choose_across_writes`).
/// `grids` has one per dispatch; a dropped one is not encoded.
fn parts_between_writes<'a>(ops: &'a [&'a MetalOp], grids: &[DispatchGrid]) -> Vec<(usize, &'a str)> {
    let mut grids = grids.iter();
    let mut parts = Vec::new();
    let mut part: Option<(usize, &'a str)> = None;
    for &op in ops {
        match op {
            MetalOp::Compute(cmd) => {
                let encoded = *grids.next().expect("a grid per dispatch") != DispatchGrid::Dropped;
                part.get_or_insert((0, cmd.shader.hash.as_str())).0 += usize::from(encoded);
            }
            op if kept_kind(op) => parts.extend(part.take()),
            _ => {}
        }
    }
    parts.extend(part);
    parts
}

pub(crate) fn record_upscale(dispatch: &crate::ffx::UpscaleDispatch) -> bool {
    if !super::metal::mode().renders()
        || dispatch.composition.id != 0
        || dispatch.sharpening.is_some()
    {
        return false;
    }
    let Some(backend) = super::metal::backend() else { return false };
    let mut fx = backend.fx.lock().unwrap_or_else(|e| e.into_inner());
    if !fx.upscaler.enabled() {
        super::metal_fx::xray_fallback(backend, CURRENT_FRAME.load(Ordering::Relaxed) + 1, dispatch);
        return false;
    }
    let Some(textures) = UpscaleTextures::resolve(dispatch, |id| {
        if !crate::resource::is_live_texture(id) {
            return None;
        }
        backend.texture_for(id as This)
    }) else { return false };
    // Optional inputs that the title actually supplied must resolve as well.
    if (dispatch.exposure.id != 0 && textures.exposure.is_none())
        || (dispatch.reactive.id != 0 && textures.reactive.is_none())
        || (dispatch.depth.id != 0 && textures.depth.is_none())
        || (dispatch.motion.id != 0 && textures.motion.is_none())
    {
        return false;
    }
    if !matches!(fx.upscaler.process(&backend.device, None, dispatch, &textures, &|_| {}), Ok(Some(_))) {
        return false;
    }
    drop(fx);
    crate::list::record_metal_upscale(
        dispatch.command_list,
        MetalOp::Upscale(Arc::new((*dispatch, textures))),
    )
}

/// True if a Metal pixel format has a stencil plane.
pub(crate) fn has_stencil_fmt(fmt: sys::WMTPixelFormat) -> bool {
    matches!(
        fmt,
        sys::WMTPixelFormat::WMTPixelFormatStencil8
            | sys::WMTPixelFormat::WMTPixelFormatDepth24Unorm_Stencil8
            | sys::WMTPixelFormat::WMTPixelFormatDepth32Float_Stencil8
            | sys::WMTPixelFormat::WMTPixelFormatX24_Stencil8
            | sys::WMTPixelFormat::WMTPixelFormatX32_Stencil8
    )
}

fn has_stencil(fmt: sys::WMTPixelFormat) -> bool {
    has_stencil_fmt(fmt)
}

/// Converts a D3D12 primitive topology enum (`D3D_PRIMITIVE_TOPOLOGY`) to `WMTPrimitiveType`.
pub(crate) fn map_primitive_type(d3d_topology: u32) -> sys::WMTPrimitiveType {
    match d3d_topology {
        1 => sys::WMTPrimitiveType::WMTPrimitiveTypePoint,
        2 => sys::WMTPrimitiveType::WMTPrimitiveTypeLine,
        3 => sys::WMTPrimitiveType::WMTPrimitiveTypeLineStrip,
        5 => sys::WMTPrimitiveType::WMTPrimitiveTypeTriangleStrip,
        _ => sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle,
    }
}

/// Extracts `(mip_level, array_slice)` from an RTV record.
pub(crate) fn rtv_subresource(record: &crate::descriptor::RtvRecord) -> (u16, u16) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(d) = record.desc() else {
        return (0, 0);
    };
    // SAFETY: discriminated by ViewDimension.
    unsafe {
        match d.ViewDimension {
            D3D12_RTV_DIMENSION_TEXTURE1D => (d.Anonymous.Texture1D.MipSlice as u16, 0),
            D3D12_RTV_DIMENSION_TEXTURE1DARRAY => (
                d.Anonymous.Texture1DArray.MipSlice as u16,
                d.Anonymous.Texture1DArray.FirstArraySlice as u16,
            ),
            D3D12_RTV_DIMENSION_TEXTURE2D => (d.Anonymous.Texture2D.MipSlice as u16, 0),
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY => (
                d.Anonymous.Texture2DArray.MipSlice as u16,
                d.Anonymous.Texture2DArray.FirstArraySlice as u16,
            ),
            D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => (0, d.Anonymous.Texture2DMSArray.FirstArraySlice as u16),
            D3D12_RTV_DIMENSION_TEXTURE3D => (
                d.Anonymous.Texture3D.MipSlice as u16,
                d.Anonymous.Texture3D.FirstWSlice as u16,
            ),
            _ => (0, 0),
        }
    }
}

/// Extracts `(mip_level, array_slice)` from a DSV record.
pub(crate) fn dsv_subresource(record: &crate::descriptor::RtvRecord) -> (u16, u16) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(d) = record.depth_desc() else {
        return (0, 0);
    };
    // SAFETY: discriminated by ViewDimension.
    unsafe {
        match d.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE1D => (d.Anonymous.Texture1D.MipSlice as u16, 0),
            D3D12_DSV_DIMENSION_TEXTURE1DARRAY => (
                d.Anonymous.Texture1DArray.MipSlice as u16,
                d.Anonymous.Texture1DArray.FirstArraySlice as u16,
            ),
            D3D12_DSV_DIMENSION_TEXTURE2D => (d.Anonymous.Texture2D.MipSlice as u16, 0),
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY => (
                d.Anonymous.Texture2DArray.MipSlice as u16,
                d.Anonymous.Texture2DArray.FirstArraySlice as u16,
            ),
            D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => (0, d.Anonymous.Texture2DMSArray.FirstArraySlice as u16),
            _ => (0, 0),
        }
    }
}

/// Builds `(VertexAttr, VertexLayout)` lists from `PipelineStateInput`, MSC
/// reflected vertex inputs, and the title's live vertex buffer strides.
fn build_vertex_layout(
    input: &PipelineStateInput,
    map: &metal_render_map::RenderPipelineMap,
    reflected: &[msc::VertexInputInfo],
    live_strides: &[u32; 32],
) -> (Vec<VertexAttr>, Vec<VertexLayout>, u32) {
    let mut attrs = Vec::new();
    let mut used_slots = 0u32;
    for (i, (el, amap)) in input.elements.iter().zip(&map.vertex.attributes).enumerate() {
        let Some(fmt) = amap.format else { continue };
        let sem_full = format!("{}{}", el.semantic_name, el.semantic_index);
        let attr_idx = reflected
            .iter()
            .find(|r| {
                r.name.eq_ignore_ascii_case(&sem_full)
                    || (el.semantic_index == 0 && r.name.eq_ignore_ascii_case(&el.semantic_name))
            })
            .map(|r| {
                let raw = u32::from(r.attribute_index);
                if raw < 11 { 11 + raw } else { raw }
            })
            .unwrap_or(11 + i as u32);
        if el.input_slot < 24 {
            used_slots |= 1u32 << el.input_slot;
            attrs.push(VertexAttr {
                attribute_index: attr_idx,
                format: fmt as u64 as u32,
                offset: amap.offset,
                buffer_index: u32::from(msc::VERTEX_BUFFER_BIND_POINT) + el.input_slot,
            });
        }
    }
    let mut layouts = Vec::new();
    for (slot, lopt) in map.vertex.layouts.iter().enumerate() {
        if let Some(l) = lopt
            && slot < 24
            && (used_slots & (1u32 << slot)) != 0
        {
            let stride = live_strides[slot].max(l.stride).max(4);
            layouts.push(VertexLayout {
                buffer_index: u32::from(msc::VERTEX_BUFFER_BIND_POINT) + slot as u32,
                stride,
                step_function: l.step_function as u64 as u32,
                step_rate: l.step_rate.max(1),
            });
        }
    }
    (attrs, layouts, used_slots)
}

fn depth_stencil_desc(map: &metal_render_map::DepthStencilMap) -> DepthStencilDesc {
    let face = |f: &metal_render_map::StencilMap| StencilOpDesc {
        enabled: f.read_mask != 0 || f.write_mask != 0,
        stencil_fail_op: f.stencil_fail as u64 as u8,
        depth_fail_op: f.depth_fail as u64 as u8,
        depth_stencil_pass_op: f.depth_pass as u64 as u8,
        compare_func: f.compare as u64 as u8,
        read_mask: f.read_mask,
        write_mask: f.write_mask,
    };
    DepthStencilDesc {
        depth_compare: map.depth_compare as u64 as u8,
        depth_write: map.depth_write,
        front: face(&map.front),
        back: face(&map.back),
    }
}

fn raster_state(map: &metal_render_map::RasterMap) -> MetalRasterState {
    MetalRasterState {
        fill_mode: sys::WMTTriangleFillMode(map.fill.map_or(0, |v| v as u64 as u8)),
        cull_mode: sys::WMTCullMode(map.cull.map_or(0, |v| v as u64 as u8)),
        depth_clip_mode: sys::WMTDepthClipMode(map.depth_clip_mode as u64 as u8),
        winding: sys::WMTWinding(map.winding as u64 as u8),
        depth_bias: map.depth_bias.depth_bias as f32,
        slope_scale: map.depth_bias.slope_scale,
        depth_bias_clamp: map.depth_bias.clamp,
    }
}

/// Last color render target drawn to (for diagnostics snapshot if backbuffer is black).
static LAST_DRAW_TARGET: std::sync::Mutex<Option<Arc<MetalTexture>>> = std::sync::Mutex::new(None);

/// The number of the frame being recorded: one past the last presented.
pub(crate) fn recording_frame() -> u64 {
    CURRENT_FRAME.load(Ordering::Relaxed).saturating_add(1)
}
static GRAPHICS_PSOS: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_PSO_US: AtomicU64 = AtomicU64::new(0);
static METALFX_UPSCALES: AtomicU64 = AtomicU64::new(0);
static FRAMEGEN_PRESENTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn metalfx_upscale_count() -> u64 {
    METALFX_UPSCALES.load(Ordering::Relaxed)
}

/// `VICTORY_METAL_BINK_TRACE=1`.
pub(crate) fn bink_trace_enabled() -> bool {
    bink_probe::enabled()
}

pub(crate) fn three_d_frame_count() -> u64 {
    THREE_D_FRAMES.load(Ordering::Relaxed)
}

/// Statistics for Metal draws & presents.
static DRAW_OK: AtomicU64 = AtomicU64::new(0);
static ATTACHMENTLESS_DRAWS: AtomicU64 = AtomicU64::new(0);
static INDEXED_INDIRECT_DRAWS: AtomicU64 = AtomicU64::new(0);
static INDIRECT_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static DRAW_SKIP: AtomicU64 = AtomicU64::new(0);
static MESH_OK: AtomicU64 = AtomicU64::new(0);
static PASS_COUNT: AtomicU64 = AtomicU64::new(0);

static GRAPHICS_GEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn graphics_epoch() -> u64 {
    GRAPHICS_GEN.load(Ordering::Acquire)
}

fn gpu_fault_info() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_METAL_GPU_FAULT_INFO").is_some_and(|v| v == "1"))
}

pub(crate) fn profiling() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_PROFILE").is_some_and(|v| v == "1"))
}

fn profile_clock() -> Option<Instant> {
    profiling().then(Instant::now)
}

fn elapsed_us(start: Option<Instant>) -> u64 {
    start.map_or(0, |start| start.elapsed().as_micros() as u64)
}

const FRAMES_IN_FLIGHT: usize = 3;
// A present waits for the frame this many presents back, so a staging slot
// is taken again only after the frame that filled it has run.
const _: () = assert!(super::metal_present_pace::MAX_IN_FLIGHT < FRAMES_IN_FLIGHT);
/// The largest per-frame slots the staging rings grow to: 24 MiB of table
/// entries and 32 MiB of argument bytes per frame in flight.
const MAX_STAGING_TABLES: usize = 1 << 20;
const MAX_STAGING_BYTES: usize = 32 << 20;

#[derive(Clone, Copy, Default)]
struct StagingFrame {
    tables: usize,
    bytes: usize,
    last: u64,
}

#[derive(Default)]
struct NativeEncoding {
    staging: [StagingFrame; FRAMES_IN_FLIGHT],
    slot: usize,
    depth: DepthUavSync,
    ambient: OnceLock<Option<super::metal_ambient::Ambient>>,
    trace: Option<FrameTrace>,
    sky_probe: super::metal_fx::sky_probe::Probe,
    scene_writers: scene_writers::Probe,
    light_trace: light_trace::LightTrace,
    depth_index_trace: depth_index_trace::Trace,
    bink_probe: bink_probe::Probe,
    indirect: OnceLock<victory_metal::Result<IndirectTranslator>>,
    indirect_arena: IndirectArena,
    present_work: crate::PresentWork,
    scratch: PassScratch,
    boundary_scratch: super::metal::BoundaryScratch,
    open: Option<OpenBuffer>,
}

use crate::queue::{OpenDue, open_commit_reason, should_flush_open};
use super::metal_cb_coalesce as cb_coalesce;
use super::metal_cb_coalesce_v3 as cb_coalesce_v3;
use super::metal_async_cb_keep as cb_keep;
use super::metal_fgraph_probe as fgraph_probe;

/// Submissions coalesce into an open command buffer whenever Metal renders.
pub(crate) fn open_cb_enabled() -> bool {
    super::metal::mode().renders()
}

struct OpenBuffer {
    lane: QueueLane,
    cb: CommandBuffer,
    writes: Vec<MemoryWrite>,
    clamps: Option<ClampCounter>,
    targets: WritebackTargets,
    readbacks: Vec<CaptureReadback>,
    started: Instant,
    /// What its submissions may write (`metal_rt_producer_track`).
    rt_proof: rt_track::Proof,
}

impl OpenBuffer {
    fn commit(self, backend: &MetalBackend) -> Option<u64> {
        let _pool = victory_metal::Pool::new();
        let _lane = async_queue::enter(self.lane);
        let encoders = self.cb.encoder_count();
        note_commit(CommitReason::Open(open_commit_reason(encoders, self.started.elapsed())), encoders);
        rt_track::vouch(self.rt_proof);
        let serial = backend.commit_native(self.cb, None, None, self.writes, self.clamps, self.targets, self.readbacks);
        let seal_serial = serial.unwrap_or_else(latest_submission);
        super::metal_rt_bridge::seal(seal_serial);
        super::metal_depth_uav_scope::note_open_cb_committed(seal_serial);
        serial
    }
}

/// [`NativeEncoding::flush_open`] on the field alone, for callers holding
/// other parts of the state.
fn commit_open(open: &mut Option<OpenBuffer>, backend: &MetalBackend) -> Option<u64> {
    cb_keep::committing(open.as_ref().map(|open| open.lane));
    let serial = open.take().and_then(|open| open.commit(backend));
    NATIVE.set_uncommitted(false);
    serial
}

thread_local! {
    /// `VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE=1`: the open compute-lane
    /// buffer of the submission this thread encodes, lent while its boundary
    /// writes slots ([`LentOpen`]).
    static LENT_OPEN: std::cell::RefCell<Option<OpenBuffer>> = const { std::cell::RefCell::new(None) };
}

/// Lends an open compute-lane buffer (`cb_keep::lends`) for the boundary's
/// slot writes. The first upload they commit commits it first
/// ([`close_lent_for_upload`]). If nothing commits it, the drop gives it
/// back to `open`.
struct LentOpen<'a> {
    open: &'a mut Option<OpenBuffer>,
}

impl<'a> LentOpen<'a> {
    fn lend(open: &'a mut Option<OpenBuffer>) -> Self {
        if cb_keep::lends(open.as_ref().map(|open| open.lane)) {
            let lent = open.take();
            LENT_OPEN.with_borrow_mut(|slot| {
                debug_assert!(slot.is_none(), "one lent buffer at a time");
                *slot = lent;
            });
        }
        Self { open }
    }
}

impl Drop for LentOpen<'_> {
    fn drop(&mut self) {
        if let Some(open) = LENT_OPEN.with_borrow_mut(Option::take) {
            *self.open = Some(open);
        }
    }
}

/// Before a primary-queue upload buffer this thread commits reads the
/// compute lane's boundary (`TextureUploads::submit`): a lent open compute
/// buffer commits first, unless an upload is already behind it
/// (`cb_keep::close_for_upload`). The upload then waits for it on the GPU,
/// and its commit never waits for the upload on the CPU (`order_commit`).
pub(super) fn close_lent_for_upload(backend: &MetalBackend) {
    let mut lent = LENT_OPEN.with_borrow_mut(|slot| {
        if slot.is_some() && cb_keep::close_for_upload() { slot.take() } else { None }
    });
    if lent.is_some() {
        commit_open(&mut lent, backend);
        // A commit refused before its order (shutdown) leaves it held.
        async_queue::release_held_order();
    }
}

/// `VICTORY_METAL_COMPUTE_ENCODE_V2`: the most access memo entries
/// [`PassScratch`] keeps room for between encoders.
const ACCESS_MEMO_ROOM: usize = 4096;

/// The per-pass vectors of `submit_ops`, kept empty between passes and
/// submissions so encoding a pass reuses their allocations (`recycle` gives
/// them each pass's lifetime).
#[derive(Default)]
struct PassScratch {
    staged: Vec<StagedDraw>,
    render_steps: Vec<Render<'static>>,
    rectangle_steps: Vec<Render<'static>>,
    encoded_draws: Vec<&'static Arc<MetalDrawCmd>>,
    compute_cmds: Vec<&'static MetalCmd>,
    compute_op_indices: Vec<usize>,
    compute_grids: Vec<DispatchGrid>,
    compute_plan: Vec<ComputeStep>,
    compute_encoded: Vec<&'static MetalCmd>,
    compute_tops: Vec<ComputeTop<'static>>,
    compute_steps: Vec<Compute<'static>>,
    overlap_guard: IndirectOverlapGuard,
    /// `VICTORY_METAL_COMPUTE_ENCODE_V2`: the encoder access memo's room
    /// (empty, at most [`ACCESS_MEMO_ROOM`] entries).
    access_memo: Option<fast_compute_plan::AccessMemo>,
    /// `VICTORY_METAL_E5_PARALLEL_COMPUTE`: reusable ordinal-indexed pre-encode slots.
    e5_pre_slots: Vec<super::metal_e5_parallel_compute::PreEncodeSlot>,
    /// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): per-dispatch V2 metadata scratch.
    e5_v2_metas: Vec<super::metal_e5_parallel_compute::V2SlotMeta>,
    /// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): submission-coalesced compute pre-encode.
    e5_sub_compute: super::metal_e5_parallel_compute::SubmissionComputePreEncode,
    /// W12-311 (`VICTORY_METAL_E5_PARALLEL_DRAW`): reusable draw pre-encode slots.
    e5_draw_slots: Vec<super::metal_e5_parallel_draw::PreDrawSlot>,
}

/// The staged shader arguments and expanded vertex/index data of one draw.
struct StagedDraw {
    primary_off: Option<u64>,
    pixel_off: Option<u64>,
    draw_params_off: Option<u64>,
    index_type_off: Option<u64>,
    generated_index_off: Option<u32>,
    vb_offs: SmallVec<[(u8, u64); 4]>,
    rects: Option<RectangleBindings>,
}

/// Where a dispatch's top-level argument buffer is bound from.
enum ComputeTop<'a> {
    Ring(u64),
    Inline(std::borrow::Cow<'a, [u8]>),
}

impl NativeEncoding {
    fn next_frame(&mut self, last: u64) {
        self.staging[self.slot].last = last;
        self.slot = (self.slot + 1) % FRAMES_IN_FLIGHT;
        wait_submission(self.staging[self.slot].last);
        self.staging[self.slot] = StagingFrame::default();
    }

    /// Commits the open buffer, if any. Afterwards no native work is
    /// uncommitted: callers hold the state and have no buffer in hand.
    fn flush_open(&mut self, backend: &MetalBackend) -> Option<u64> {
        commit_open(&mut self.open, backend)
    }

    /// Leaves `open` for the next submission; it stays uncommitted.
    fn keep_open(&mut self, open: OpenBuffer) {
        debug_assert!(self.open.is_none(), "one open command buffer at a time");
        if cb_coalesce_v3::tracks_open_writes() {
            cb_coalesce_v3::publish_open_writes(
                !async_queue::active(),
                open.writes.iter().filter(|w| w.is_value()).map(|w| cb_coalesce_v3::OpenWrite {
                    address: w.address as u64,
                    bytes: w.bytes as u64,
                    value: w.value,
                }),
            );
        }
        self.open = Some(open);
        NATIVE.set_uncommitted(true);
    }

}

// Serializes native rendering and presentation on the singleton backend.
// Whoever encodes or presents owns the state, open command buffer included,
// for the whole time; every mode and thread takes the same lock, so no
// second owner can get an empty stand-in and drop the open buffer.
static NATIVE: NativeSlot<NativeEncoding> = NativeSlot::new();

pub(crate) fn flush_open_metal(force: bool) {
    if !open_cb_enabled() { return; }
    let Some(backend) = super::metal::BACKEND.get().and_then(Option::as_ref) else { return };
    let mut native = NATIVE.take();
    let due = native.open.as_ref().map_or(force && NATIVE.uncommitted(), |open| {
        should_flush_open(force, open.cb.encoder_count(), open.started.elapsed())
    });
    if due {
        native.flush_open(backend);
    } else {
        cb_keep::shadow_flush(force);
    }
}

/// How long the open command buffer has been open; `ZERO` when another
/// thread holds the native state. `None`: no open buffer.
pub(crate) fn open_metal_age() -> Option<Duration> {
    if !open_cb_enabled() || !NATIVE.uncommitted() { return None; }
    match NATIVE.try_take() {
        Some(native) => native.open.as_ref().map(|open| open.started.elapsed()),
        None => Some(Duration::ZERO),
    }
}

/// Whether each native command buffer waits on the GPU for the one
/// committed before it ([`MemoryOrder::begin_buffer`]): work encoded after
/// a flight then runs after it.
pub(crate) fn submissions_chained() -> bool {
    open_cb_enabled()
        && super::metal::BACKEND.get().and_then(Option::as_ref).is_some_and(|backend| memory_order(&backend.device).is_some())
}

/// Runs `run` with no open buffer and no native encoding until it returns,
/// for title-memory retirement off the submit path.
pub(super) fn with_flushed_render<T>(run: impl FnOnce() -> T) -> T {
    if !open_cb_enabled() { return run(); }
    let Some(backend) = super::metal::BACKEND.get().and_then(Option::as_ref) else { return run() };
    let mut native = NATIVE.take();
    let forced = forced_by(ForcedBy::TitleRelease);
    native.flush_open(backend);
    drop(forced);
    run()
}

/// Runs `seal` at a retirement boundary of the native submission path:
/// with no native command buffer uncommitted (an open one is committed
/// first when this caller can), and none starting meanwhile. `None`: the
/// boundary is held back (an encode is in progress, here or elsewhere),
/// so nothing may be sealed behind `latest_submission()` now. Without open
/// buffers every caller's ring lock already excludes an encode.
pub(crate) fn at_native_boundary<T>(seal: impl FnOnce() -> T) -> Option<T> {
    if !open_cb_enabled() { return Some(seal()); }
    NATIVE.boundary(
        |native| {
            if let Some(backend) = super::metal::BACKEND.get().and_then(Option::as_ref) {
                let _forced = forced_by(ForcedBy::Retire);
                native.flush_open(backend);
            }
        },
        seal,
    )
}

/// Recording can reclaim under pressure only if native work is already committed.
pub(super) fn try_committed_native_boundary(run: impl FnOnce() -> bool) -> bool {
    if open_cb_enabled() {
        NATIVE.try_committed(run).unwrap_or(false)
    } else {
        run()
    }
}

/// Commits an open buffer so `latest_submission()` covers all native work,
/// before a wait on it. Inside an encode this thread cannot, and says so.
pub(crate) fn commit_open_metal() {
    if !NATIVE.uncommitted() { return; }
    if NATIVE.held_here() {
        tracing::error!("Metal retirement inside an encode with an uncommitted command buffer");
        return;
    }
    if super::metal_texture_format_view::upgrade_lock_held_here() {
        // Lock order: NATIVE before the upgrade lock. Waiting here could
        // deadlock with a boundary that holds NATIVE and wants the lock.
        tracing::error!("Metal: open buffer commit refused under the texture upgrade lock");
        return;
    }
    let _forced = forced_by(ForcedBy::TitleRelease);
    flush_open_metal(true);
}

/// A serial past the newest commit can only be an open buffer's reserved
/// serial. Commit that buffer when its state is free, or the wait never ends.
fn commit_reserved_serial() {
    if !NATIVE.uncommitted() { return; }
    let Some(backend) = super::metal::BACKEND.get().and_then(Option::as_ref) else { return };
    if let Some(mut native) = NATIVE.try_take() {
        let _forced = forced_by(ForcedBy::WaitSerial);
        native.flush_open(backend);
    }
}

/// `VICTORY_METAL_CB_COALESCE_V2`: commits the open buffer for a waiter on
/// a parked signal when the native state is free; never blocks. False:
/// someone holds it (the encode commits at its end, the nudged submit
/// thread at its next turn).
pub(super) fn try_flush_open_for_waiter() -> bool {
    if !NATIVE.uncommitted() { return true; }
    if super::metal_texture_format_view::upgrade_lock_held_here() { return false; }
    let Some(backend) = super::metal::BACKEND.get().and_then(Option::as_ref) else { return false };
    let Some(mut native) = NATIVE.try_take() else { return false };
    let _forced = forced_by(ForcedBy::FenceWaiter);
    native.flush_open(backend);
    true
}

/// At a shutdown request (set before this): the open buffer will never be
/// committed, so its parked signals complete now. Under the flights lock,
/// which `signal_after` parks under after it saw no request.
pub(super) fn release_parked_at_shutdown() {
    let _flights = FLIGHTS.lock();
    cb_coalesce::release_orphans();
}

/// Brackets explicit blits that read or write guest memory addressed by
/// shaders through GPU pointers, which bypass Metal's hazard tracking.
struct MemoryOrder {
    event: victory_metal::events::Event,
    value: AtomicU64,
    boundary: AtomicU64,
    /// Newest boundary on this lane known complete on the GPU (updated by the completion worker).
    completed_boundary: AtomicU64,
    probe: Option<ChainProbe>,
    /// The queue its buffers go to: each lane chains on its own event.
    lane: QueueLane,
}

/// `VICTORY_METAL_CHAIN_PROBE=1` (diagnostic arms only): shows on the GPU
/// that each chained buffer starts after the one it waits for ended. At the
/// end of a buffer, before its boundary signal, a blit copies the boundary
/// value (written by the CPU into `stamps`) into its cell; at the start of
/// the next buffer, after its waits, a blit copies the cell of the boundary
/// it waited for into a log slot. When that buffer completes the slot must
/// hold the boundary (`chain_probe_bad` counts the ones that do not). All
/// three buffers are untracked, so Metal adds no order of its own. Costs two
/// blit encoders a buffer, and a buffer with nothing else is committed.
struct ChainProbe {
    stamps: Buffer,
    cells: Buffer,
    log: Buffer,
    next: AtomicU64,
    /// The open buffer's log slot and the boundary it waited for.
    open: Mutex<Option<(u64, u64)>>,
    /// The same, by the boundary the buffer signals, until it completes.
    pending: Mutex<HashMap<u64, (u64, u64)>>,
}

impl ChainProbe {
    /// Boundary values in flight at once, at most (cells and stamps).
    const CELLS: u64 = 1 << 16;
    /// Chained buffers in flight at once, at most (log slots).
    const LOG: u64 = 1 << 12;

    fn new(device: &Device) -> Option<Self> {
        let make = |slots: u64| device.shared_untracked_buffer(slots * 8)
            .inspect_err(|error| tracing::warn!(%error, "Metal chain probe unavailable")).ok();
        Some(Self {
            stamps: make(Self::CELLS)?, cells: make(Self::CELLS)?, log: make(Self::LOG)?,
            next: AtomicU64::new(0), open: Mutex::new(None), pending: Mutex::new(HashMap::new()),
        })
    }

    /// After the waits of a buffer that waited for `boundary`.
    fn begin(&self, buffer: &CommandBuffer, boundary: u64) {
        let slot = self.next.fetch_add(1, Ordering::Relaxed) % Self::LOG;
        let Ok(mut blit) = buffer.blit_encoder() else { return };
        blit.copy_buffer(&self.cells, (boundary % Self::CELLS) * 8, &self.log, slot * 8, 8);
        blit.finish();
        *self.open.lock().unwrap_or_else(|e| e.into_inner()) = Some((slot, boundary));
    }

    /// Before the signal of `boundary` that ends a buffer.
    fn end(&self, buffer: &CommandBuffer, boundary: u64) {
        let at = (boundary % Self::CELLS) * 8;
        // SAFETY: a shared buffer of CELLS slots; the GPU reads this slot only
        // in the blit below, and the slot comes round again only CELLS
        // boundaries later, long after that blit ran.
        unsafe { ((self.stamps.cpu_address.unwrap() + at) as *mut u64).write_volatile(boundary) };
        if let Ok(mut blit) = buffer.blit_encoder() {
            blit.copy_buffer(&self.stamps, at, &self.cells, at, 8);
            blit.finish();
        }
        if let Some(open) = self.open.lock().unwrap_or_else(|e| e.into_inner()).take() {
            self.pending.lock().unwrap_or_else(|e| e.into_inner()).insert(boundary, open);
        }
    }

    /// When the buffer that signals `boundary` completed (`ok`: without an error).
    fn complete(&self, boundary: u64, ok: bool) {
        let Some((slot, waited)) = self.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&boundary) else { return };
        if !ok {
            frame_profile::count(FrameCounter::OrderUnproven, 1);
            return;
        }
        // SAFETY: a shared buffer of LOG slots, written by the completed buffer's blit.
        let seen = unsafe { ((self.log.cpu_address.unwrap() + slot * 8) as *const u64).read_volatile() };
        frame_profile::count(FrameCounter::ChainProbeChecked, 1);
        if seen != waited {
            frame_profile::count(FrameCounter::ChainProbeBad, 1);
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(boundary, waited, seen, "Metal chain probe: a buffer started before the one it waited for ended");
            }
        }
    }
}

/// `VICTORY_METAL_CHAIN_PROBE=1`.
fn chain_probe_enabled() -> bool {
    crate::queue::opt_in(std::env::var_os("VICTORY_METAL_CHAIN_PROBE").as_deref())
}

/// Signals a failed flight's boundary on the GPU-only order event from a
/// queue of its own (events order work across the queues of one device),
/// so the buffer that waits for it does not time out. Only for a buffer
/// Metal ran: one never committed left no boundary to wait for.
fn recover_gpu_boundary(device: &Device, event: &victory_metal::events::Event, boundary: u64) {
    static QUEUE: OnceLock<Option<Queue>> = OnceLock::new();
    let Some(queue) = QUEUE.get_or_init(|| device.new_queue(4)
        .inspect_err(|error| tracing::error!(%error, "Metal order recovery queue unavailable")).ok()).as_ref() else { return };
    let Ok(buffer) = queue.command_buffer() else { return };
    buffer.encode_signal_event(event, boundary);
    if super::metal_shutdown::commit(buffer).is_some() {
        frame_profile::count(FrameCounter::OrderSignalRecovered, 1);
        tracing::warn!(boundary, "Metal order boundary of a failed buffer signaled from the recovery queue");
    }
}

/// `VICTORY_METAL_FGRAPH_PROBE`: a side buffer that could not be committed,
/// or failed on the GPU, never signals `value`; the direct buffer waiting
/// for it gets it from the recovery queue.
pub(super) fn recover_probe_signal(event: &victory_metal::events::Event, value: u64) {
    let Some(backend) = super::metal::BACKEND.get().and_then(Option::as_ref) else { return };
    recover_gpu_boundary(&backend.device, event, value);
}

impl MemoryOrder {
    /// The waits are queued (`VICTORY_METAL_BRIDGE_DIET`: with the first pass).
    fn begin_buffer(&self, buffer: &CommandBuffer) {
        let boundary = self.boundary.load(Ordering::Relaxed);
        let mut boundary_elided = false;
        if boundary != 0 {
            let completed = self.completed_boundary.load(Ordering::Acquire);
            if super::metal_cb_overlap::should_elide_boundary_wait(boundary, completed)
                == super::metal_cb_overlap::BoundaryWaitAction::Elide
            {
                boundary_elided = true;
                frame_profile::count(FrameCounter::CbWaitElided, 1);
            } else {
                frame_profile::note_event(buffer);
                frame_profile::count(FrameCounter::CbWaitBoundary, 1);
                frame_profile::count(FrameCounter::CbWaitBoundaryGpu, 1);
                buffer.queue_wait_for_event(&self.event, boundary);
            }
        }
        if let Some(value) = async_queue::begin(self.lane)
            && let Some(other) = lane_order(self.lane.other())
        {
            frame_profile::note_event(buffer);
            buffer.encode_wait_for_event(&other.event, value);
        }
        if self.lane == QueueLane::Compute {
            async_queue::wait_uploads(buffer);
        }
        if let Some(after) = CPU_WRITES.get().and_then(Option::as_ref)
            && let Some(value) = after.mark.wait_for()
        {
            let completed = after.mark.completed();
            let reachable = after.reachable.load(Ordering::Acquire);
            match super::metal_cb_overlap::cpu_write_wait_action(value, reachable, completed) {
                super::metal_cb_overlap::CpuWaitAction::Elide => {
                    frame_profile::count(FrameCounter::CbWaitElided, 1);
                }
                super::metal_cb_overlap::CpuWaitAction::Wait(target) => {
                    frame_profile::note_event(buffer);
                    frame_profile::count(FrameCounter::CbWaitCpuWrites, 1);
                    if frame_profile::enabled() {
                        // Only writes into CPU-only memory still pending: nothing on the GPU reads them.
                        frame_profile::count(
                            if reachable > completed { FrameCounter::CwWaitReachable } else { FrameCounter::CwWaitHostOnly },
                            1,
                        );
                    }
                    buffer.queue_wait_for_event(&after.event, target);
                }
            }
        }
        if boundary != 0 && !boundary_elided && let Some(probe) = &self.probe {
            probe.begin(buffer, boundary);
        }
    }

    fn end_buffer(&self, buffer: &CommandBuffer) -> u64 {
        frame_profile::note_event(buffer);
        let boundary = self.value.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(probe) = &self.probe {
            probe.end(buffer, boundary);
        }
        buffer.encode_signal_event(&self.event, boundary);
        boundary
    }

    fn barrier(&self, buffer: &CommandBuffer) {
        buffer.hazard_boundary();
        self.order_after_boundary(buffer);
    }

    fn order_after_boundary(&self, buffer: &CommandBuffer) {
        if !buffer.intra_fence_barrier() {
            self.event_barrier(buffer);
        } else {
            buffer.close_independent_fence_group();
        }
    }

    fn batch_barrier<'a>(&'a self, passes: &mut PassBatch<'_, 'a>) {
        let buffer = passes.command_buffer();
        buffer.hazard_boundary();
        self.join_batch(passes, !buffer.intra_fence_barrier());
    }

    fn join_batch<'a>(&'a self, passes: &mut PassBatch<'_, 'a>, needs_event: bool) {
        if needs_event {
            frame_profile::note_event(passes.command_buffer());
            let value = self.value.fetch_add(1, Ordering::Relaxed) + 1;
            passes.event_barrier(&self.event, value);
        } else {
            passes.command_buffer().close_independent_fence_group();
        }
    }

    fn finish_group(&self, buffer: &CommandBuffer) {
        if buffer.independent_fence_group_needs_join() {
            self.event_barrier(buffer);
        } else {
            buffer.close_independent_fence_group();
        }
    }

    fn event_barrier(&self, buffer: &CommandBuffer) {
        frame_profile::note_event(buffer);
        let value = self.value.fetch_add(1, Ordering::Relaxed) + 1;
        buffer.encode_event_barrier(&self.event, value);
    }
}

/// Counts a native command buffer's commit and its encoders, while the frame
/// profile is on.
fn note_commit(reason: CommitReason, encoders: usize) {
    if fgraph_probe::active() {
        // By who commits, not by the buffer's state (`open_commit_reason`
        // names a commit a wait forces on a buffer already due `Age` or
        // `Full`): a named site the CPU waits behind always joins.
        fgraph_probe::note_reason(match (reason, FORCED_BY.get()) {
            (CommitReason::Open(_), ForcedBy::Reclaim) => fgraph_probe::CommitKind::Reclaim,
            (CommitReason::Open(OpenDue::Age), ForcedBy::Other) => fgraph_probe::CommitKind::Age,
            (CommitReason::Open(OpenDue::Full), ForcedBy::Other) => fgraph_probe::CommitKind::Full,
            _ => fgraph_probe::CommitKind::Visible,
        });
    }
    if !frame_profile::enabled() { return; }
    let split = match reason {
        CommitReason::Open(OpenDue::Age) => cb_coalesce::Split::Age,
        CommitReason::Open(OpenDue::Full) => cb_coalesce::Split::Full,
        CommitReason::Open(OpenDue::Forced) => {
            let site = FORCED_BY.get();
            cb_coalesce::Split::Forced { site: site as usize, name: site.name() }
        }
        CommitReason::Other => cb_coalesce::Split::Other,
    };
    cb_coalesce::note_split(split);
    cb_coalesce_v3::note_flush(split);
    frame_profile::count(FrameCounter::CbCommits, 1);
    if let CommitReason::Open(OpenDue::Forced) = reason {
        frame_profile::count(FORCED_BY.get().counter(), 1);
        FORCED_COMMITS.set(FORCED_COMMITS.get() + 1);
    }
    frame_profile::count(match reason {
        CommitReason::Open(OpenDue::Age) => FrameCounter::CbCommitAge,
        CommitReason::Open(OpenDue::Full) => FrameCounter::CbCommitFull,
        CommitReason::Open(OpenDue::Forced) => FrameCounter::CbCommitForced,
        CommitReason::Other => FrameCounter::CbCommitOther,
    }, 1);
    frame_profile::count(FrameCounter::CbEncoders, encoders as u64);
    frame_profile::count(FrameCounter::CbEncodersMax, encoders as u64);
}

/// Who commits an open buffer early (`OpenDue::Forced`), for the frame
/// profile (`cb_forced_*`): set by the caller around its commit
/// ([`forced_by`]), `Other` where none is named.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum ForcedBy {
    Other,
    /// At the head of a held line (`queue::drain_batch`): a list waiting
    /// for a memory value, a CPU write, a copy, a fence signal.
    MemoryWait,
    HeldWrite,
    HeldCopy,
    HeldSignal,
    /// The wait for the title's queues before a present.
    Settle,
    Present,
    /// A CPU wait for an open buffer's reserved serial.
    WaitSerial,
    /// A retirement boundary (`at_native_boundary`).
    Retire,
    /// A release of title memory (direct release, title retirement).
    TitleRelease,
    /// A reclaim on the submit thread or at a submission boundary.
    Reclaim,
    /// A pinned range changed its GPU name (`VICTORY_METAL_DIRECT_PIN=sole`).
    NameSwitch,
    /// A line's fence wait for a signal parked on the open buffer
    /// (`VICTORY_METAL_CB_COALESCE_V2`).
    FenceWaiter,
}

impl ForcedBy {
    fn name(self) -> &'static str {
        match self {
            Self::Other => "other",
            Self::MemoryWait => "memory_wait",
            Self::HeldWrite => "held_write",
            Self::HeldCopy => "held_copy",
            Self::HeldSignal => "held_signal",
            Self::Settle => "settle",
            Self::Present => "present",
            Self::WaitSerial => "wait_serial",
            Self::Retire => "retire",
            Self::TitleRelease => "title_release",
            Self::Reclaim => "reclaim",
            Self::NameSwitch => "name_switch",
            Self::FenceWaiter => "fence_waiter",
        }
    }

    fn counter(self) -> FrameCounter {
        match self {
            Self::Other => FrameCounter::CbForcedOther,
            Self::MemoryWait => FrameCounter::CbForcedMemoryWait,
            Self::HeldWrite => FrameCounter::CbForcedHeldWrite,
            Self::HeldCopy => FrameCounter::CbForcedHeldCopy,
            Self::HeldSignal => FrameCounter::CbForcedHeldSignal,
            Self::Settle => FrameCounter::CbForcedSettle,
            Self::Present => FrameCounter::CbForcedPresent,
            Self::WaitSerial => FrameCounter::CbForcedWaitSerial,
            Self::Retire => FrameCounter::CbForcedRetire,
            Self::TitleRelease => FrameCounter::CbForcedTitleRelease,
            Self::Reclaim => FrameCounter::CbForcedReclaim,
            Self::NameSwitch => FrameCounter::CbForcedNameSwitch,
            Self::FenceWaiter => FrameCounter::CbForcedOther,
        }
    }
}

thread_local! {
    static FORCED_BY: std::cell::Cell<ForcedBy> = const { std::cell::Cell::new(ForcedBy::Other) };
    /// Open buffers this thread committed early, counted with the frame profile on.
    static FORCED_COMMITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Open buffers this thread committed early (`OpenDue::Forced`); counts
/// only while the frame profile is on.
pub(crate) fn forced_commits() -> u64 {
    FORCED_COMMITS.get()
}

/// Restores the previous [`ForcedBy`] when dropped.
pub(crate) struct ForcedScope(Option<ForcedBy>);

impl Drop for ForcedScope {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            FORCED_BY.set(previous);
        }
    }
}

/// Names `site` as the cause of the open buffer commits this thread makes
/// until the scope drops (an inner scope wins). Nothing without the frame
/// profile.
pub(crate) fn forced_by(site: ForcedBy) -> ForcedScope {
    // `VICTORY_METAL_FGRAPH_PROBE` joins by it as well (`note_commit`).
    ForcedScope((frame_profile::enabled() || fgraph_probe::active()).then(|| FORCED_BY.replace(site)))
}

/// Why a native command buffer was committed, for the frame profile.
#[derive(Clone, Copy)]
enum CommitReason {
    /// Age, the encoder limit, or forced early (a wait, present or boundary).
    Open(OpenDue),
    /// Without open buffers, or after a recording failure.
    Other,
}

static ORDERS: [OnceLock<Option<MemoryOrder>>; 2] = [OnceLock::new(), OnceLock::new()];

/// The order of the lane this thread encodes or commits for.
fn memory_order(device: &Device) -> Option<&'static MemoryOrder> {
    // `VICTORY_METAL_FGRAPH_PROBE`: the side buffer's barriers never use a
    // value of the direct lane's event, which the direct buffers' boundaries
    // count on.
    if fgraph_probe::in_side() {
        return PROBE_ORDER.get().and_then(Option::as_ref);
    }
    lane_memory_order(device, async_queue::current())
}

/// `VICTORY_METAL_FGRAPH_PROBE`: the order event of the side buffers'
/// barriers ([`init_probe_order`]).
static PROBE_ORDER: OnceLock<Option<MemoryOrder>> = OnceLock::new();

/// `VICTORY_METAL_FGRAPH_PROBE`: the direct lane's order and the side
/// buffers' own, before the probe turns on.
pub(super) fn init_probe_order(device: &Device) -> bool {
    lane_memory_order(device, QueueLane::Direct).is_some() && PROBE_ORDER.get_or_init(|| {
        let event = victory_metal::events::Event::new(device)
            .inspect_err(|error| tracing::error!(%error, "Metal frame graph probe order event unavailable"))
            .ok()?;
        Some(MemoryOrder {
            event, value: AtomicU64::new(0), boundary: AtomicU64::new(0), completed_boundary: AtomicU64::new(0),
            probe: None, lane: QueueLane::Direct,
        })
    }).is_some()
}

pub(super) fn order_barrier(device: &Device, passes: &mut PassBatch<'_, '_>) -> bool {
    let Some(order) = memory_order(device) else {
        return false;
    };
    order.batch_barrier(passes);
    true
}

/// Both lanes' orders, made before the async compute lanes turn on: a lane
/// never runs without the event that chains its buffers.
pub(super) fn init_lane_orders(device: &Device) -> bool {
    [QueueLane::Direct, QueueLane::Compute].into_iter().all(|lane| lane_memory_order(device, lane).is_some())
}

fn lane_memory_order(device: &Device, lane: QueueLane) -> Option<&'static MemoryOrder> {
    ORDERS[lane.index()].get_or_init(|| {
        // A GPU-only `MTLEvent` (Apple: start with `MTLEvent` unless the CPU
        // or another device takes part; a shared event can add overhead). The
        // CPU never needs its value: a failed flight's boundary is signaled
        // from a recovery queue instead ([`recover_gpu_boundary`]).
        let event = victory_metal::events::Event::new(device)
            .inspect_err(|error| tracing::error!(%error, "Metal GPU-only order event unavailable"))
            .ok()?;
        let probe = chain_probe_enabled().then(|| ChainProbe::new(device)).flatten();
        tracing::info!(event = "gpu", probe = probe.is_some(), ?lane, "Metal memory order");
        Some(MemoryOrder {
            event,
            value: AtomicU64::new(0),
            boundary: AtomicU64::new(0),
            completed_boundary: AtomicU64::new(0),
            probe,
            lane,
        })
    }).as_ref()
}

/// A lane's order, once made.
fn lane_order(lane: QueueLane) -> Option<&'static MemoryOrder> {
    ORDERS[lane.index()].get().and_then(Option::as_ref)
}

/// A primary-queue side buffer (a regrow copy, a format upgrade copy) waits
/// on the GPU for the compute lane's committed work, as one queue's
/// tracking ordered it before.
pub(super) fn wait_async_lane(buffer: &CommandBuffer) {
    let value = async_queue::compute_committed();
    if value != 0 && let Some(order) = lane_order(QueueLane::Compute) {
        buffer.encode_wait_for_event(&order.event, value);
    }
}

/// A synchronous primary-queue buffer signaling the upload `value`
/// completed (`ok`: without an error): compute-lane commits stop waiting
/// for it, and a failed one's value is signaled from the recovery queue.
pub(super) fn side_upload_done(device: &Device, value: Option<u64>, ok: bool) {
    if !ok {
        direct_indirect::note_drop(direct_indirect::DropSite::Gpu);
    }
    if let Some((event, value)) = async_queue::side_upload_completed(value, ok) {
        recover_gpu_boundary(device, event, value);
    }
}

pub(super) fn has_memory_order(device: &Device) -> bool {
    memory_order(device).is_some()
}

struct GeneratedPresent {
    shown: bool,
}

struct MemoryWrite {
    address: usize,
    bytes: usize,
    value: u64,
    /// An immediate value, or guest memory only the GPU would have written
    /// (kept for a buffer that is never committed, `metal_invalid_writes`).
    effect: super::metal_invalid_writes::Effect,
    /// Noted for crash reports (`crate::note_write`) only once its buffer is
    /// committed to Metal: a value write kept in a compute encoder
    /// (`VICTORY_METAL_WRITE_BUFFER_IN_CS`).
    note_at_commit: bool,
}

impl MemoryWrite {
    fn value(address: usize, bytes: usize, value: u64) -> Self {
        Self { address, bytes, value, effect: super::metal_invalid_writes::Effect::Value, note_at_commit: false }
    }

    fn lost(kind: super::metal_invalid_writes::Lost, address: u64, len: u64) -> Self {
        Self {
            address: address as usize, bytes: len as usize, value: 0,
            effect: super::metal_invalid_writes::Effect::Lost(kind), note_at_commit: false,
        }
    }

    fn noted_at_commit(self) -> Self {
        Self { note_at_commit: true, ..self }
    }

    fn is_value(&self) -> bool {
        self.effect == super::metal_invalid_writes::Effect::Value
    }
}

struct Flight {
    serial: u64,
    recording_frame: u64,
    buffer: Arc<CommandBuffer>,
    signals: Vec<(usize, u64, crate::fence::MetalSignal)>,
    writes: Vec<MemoryWrite>,
    framegen: Option<GeneratedPresent>,
    _drawable: Option<victory_metal::present::Drawable>,
    clamps: Option<ClampCounter>,
    writeback: Option<WritebackBatch>,
    readbacks: Vec<CaptureReadback>,
    boundary: Option<u64>,
    /// The Metal queue it went to: its boundary is on that lane's order event.
    lane: QueueLane,
    /// Guest-queue CPU writes and copies to run once the flight completes ([`write_after`]).
    cpu_writes: crate::queue::CpuWork,
    /// `VICTORY_METAL_FGRAPH_PROBE`: the side buffers committed with it. The
    /// flight completes after them ([`complete_native`]).
    probe_side: Vec<fgraph_probe::Side>,
}

enum CaptureReadback {
    Light(light_trace::Readback),
    Bink(bink_probe::Readback),
    DepthIndex(depth_index_trace::Readback),
    DepthUavShadow(native_depth::ShadowReadback),
    DispatchConstants(dispatch_constants::Readback),
    ShaderCapture(Box<super::metal_shader_capture::Readback>),
    IndirectAccessShadow {
        frame: u64,
        flight: super::metal_barrier_access::shadow_gpu::ShadowFlight,
    },
}

impl CaptureReadback {
    /// The command buffer containing these copies must have completed successfully.
    unsafe fn publish(&self) {
        // SAFETY: guaranteed by the completion worker.
        unsafe {
            match self {
                Self::Light(readback) => readback.publish(),
                Self::Bink(readback) => readback.publish(),
                Self::DepthIndex(readback) => readback.publish(),
                Self::DepthUavShadow(readback) => readback.publish(),
                Self::DispatchConstants(readback) => readback.publish(),
                Self::ShaderCapture(readback) => readback.publish(),
                Self::IndirectAccessShadow { frame, flight } => flight.publish(*frame),
            }
        }
    }
}

enum Completion {
    Native(Flight),
    Upload { buffer: Arc<CommandBuffer>, batch: SubmittedTextureUploads, budgeted: bool },
}

struct Flights {
    last: u64,
    pending: VecDeque<Completion>,
    upload_budget: UploadBudget,
    clamp_pool: Vec<ClampCounter>,
    clamped_records: u64,
}

static FLIGHTS: FlightQueue<Flights> = FlightQueue::new(Flights {
    last: 0,
    pending: VecDeque::new(),
    upload_budget: UploadBudget::new(),
    clamp_pool: Vec::new(),
    clamped_records: 0,
});
static UPLOAD_SPACE_CHANGED: Condvar = Condvar::new();
static COMPLETED: AtomicU64 = AtomicU64::new(0);
static LATEST: AtomicU64 = AtomicU64::new(0);
static FRAMEGEN_FAILED: AtomicU64 = AtomicU64::new(0);

/// The heap slots a submission's ops name, by heap buffer.
pub(super) fn heap_use<'a>(heaps: impl Iterator<Item = (&'a Buffer, Option<&'a [u32]>)>) -> super::metal_retire::HeapUse {
    let mut used = super::metal_retire::HeapUse::default();
    for (heap, slots) in heaps {
        used.add(heap.handle(), slots);
    }
    used
}

pub(crate) fn completed_submission() -> u64 {
    COMPLETED.load(Ordering::Acquire)
}

pub(crate) fn wait_submission(serial: u64) {
    if completed_submission() < serial {
        let _stage = frame_profile::nested(FrameStage::FenceWait);
        let _site = super::metal_fence_sites::guard(super::metal_fence_sites::Site::Submission);
        cb_keep::shadow_wait(serial);
        let state = FLIGHTS.lock();
        let mut state = state;
        while completed_submission() < serial && !super::metal_shutdown::device_lost() {
            if serial > state.last && NATIVE.uncommitted() {
                drop(state);
                commit_reserved_serial();
                state = FLIGHTS.lock();
                if serial > state.last && NATIVE.held_here() && NATIVE.uncommitted() {
                    // Only this thread could commit it: waiting would hang.
                    tracing::error!(serial, "Metal wait for an uncommitted command buffer this thread holds open");
                    break;
                }
                if completed_submission() >= serial { break; }
            }
            if super::metal_shutdown::requested() && serial > state.last && !FLIGHTS.committing() { break; }
            state = FLIGHTS.changed.wait_timeout(state, Duration::from_millis(50))
                .unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

/// [`wait_submission`] for a committed `serial`, bounded: false if
/// `deadline` passes, shutdown is requested or the device is lost first, so
/// a stalled GPU never holds the caller (or a process exit) for ever.
///
/// The flights lock is held only for in-memory bookkeeping (no Metal call
/// is made under it), so taking it never outlasts the bound.
pub(crate) fn wait_submission_bounded(serial: u64, deadline: Instant) -> bool {
    if completed_submission() >= serial { return true; }
    if super::metal_shutdown::requested() || super::metal_shutdown::device_lost() { return false; }
    let _stage = frame_profile::nested(FrameStage::FenceWait);
    let _site = super::metal_fence_sites::guard(super::metal_fence_sites::Site::Bounded);
    let mut state = FLIGHTS.lock();
    while completed_submission() < serial {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() || super::metal_shutdown::requested() || super::metal_shutdown::device_lost() { return false; }
        state = FLIGHTS.changed.wait_timeout(state, left.min(Duration::from_millis(50)))
            .unwrap_or_else(|e| e.into_inner()).0;
    }
    true
}

pub(super) fn wake_device_lost() {
    FLIGHTS.changed.notify_all();
    UPLOAD_SPACE_CHANGED.notify_all();
}

pub(crate) fn oldest_pending_submission() -> Option<u64> {
    FLIGHTS.lock().pending.iter().find_map(|completion| match completion {
        Completion::Native(flight) => Some(flight.serial),
        _ => None,
    })
}

pub(crate) fn latest_submission() -> u64 {
    LATEST.load(Ordering::Acquire)
}

/// Lock-free count of committed native command buffers still in flight on the GPU.
pub(crate) fn in_flight_native_cbs() -> u64 {
    LATEST.load(Ordering::Acquire).saturating_sub(COMPLETED.load(Ordering::Acquire))
}

pub(super) fn submissions_idle() -> bool {
    let flights = FLIGHTS.lock();
    flights.pending.is_empty() && completed_submission() == flights.last
        && flights.upload_budget.admission(CAPACITY) == Admission::Fits && !FLIGHTS.committing()
}

/// A guest GPU wait can go behind a known producer on the same Metal
/// queue. The serial also orders later CPU writes and signals of that queue.
/// With CPU values or copies left to the completion worker
/// (`crate::queue::producers_on_cpu`), a flight's CPU work is a producer too,
/// newer than its GPU writes.
pub(crate) fn pending_memory_wait(wait: &crate::list::ValueWait) -> Option<(bool, u64)> {
    let (address, bytes) = wait.place();
    let end = address.checked_add(bytes)?;
    let cpu = crate::queue::producers_on_cpu();
    let flights = FLIGHTS.lock();
    if let Some(found) = cb_coalesce_v3::match_open_writes(
        !async_queue::active(),
        address as u64,
        end as u64,
        flights.last + 1,
        |value| wait.holds_for(value),
    ) {
        return Some(found);
    }
    let pending = flights.pending.iter().rev().filter_map(|completion| match completion {
        Completion::Native(flight) => Some((
            flight.serial,
            cpu.then_some(&flight.cpu_writes),
            flight.writes.iter().filter(|write| write.is_value()).map(|write| (write.address as u64, write.bytes as u64, write.value)),
        )),
        Completion::Upload { .. } => None,
    });
    crate::queue::newest_producer(pending, address as u64, end as u64, |value| wait.holds_for(value))
}

/// Shadow-mode probe of the open-CB write mirror before a baseline `Held::Value` flush.
pub(crate) fn shadow_probe_open_memory_wait(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    let end = address.checked_add(bytes)?;
    let _flights = FLIGHTS.lock();
    cb_coalesce_v3::shadow_probe_open_writes(
        !async_queue::active(),
        address as u64,
        end as u64,
        |value| wait.holds_for(value),
    )
}

pub(crate) fn pending_fence_wait(fence: usize, value: u64) -> Option<u64> {
    let flights = FLIGHTS.lock();
    flights.pending.iter().find_map(|completion| match completion {
        Completion::Native(flight) if flight.signals.iter().any(|&(target, signal, _)| target == fence && signal >= value) => Some(flight.serial),
        _ => None,
    })
}

/// True: parked on the open buffer's reserved serial (`VICTORY_METAL_CB_COALESCE_V2`).
pub(crate) fn signal_after(serial: u64, signal: crate::fence::MetalSignal, fence: usize, value: u64) -> bool {
    let mut flights = FLIGHTS.lock();
    if let Some(flight) = flights.pending.iter_mut().find_map(|completion| match completion {
        Completion::Native(flight) if flight.serial == serial => Some(flight),
        _ => None,
    }) {
        flight.signals.push((fence, value, signal));
    } else if serial > flights.last && cb_coalesce::mode() == cb_coalesce::Mode::On
        && !super::metal_shutdown::requested()
    {
        // The open buffer's reserved serial: its commit adopts the signal.
        cb_coalesce::park(serial, fence, value, signal);
        return true;
    } else {
        signal.complete();
    }
    false
}

/// CPU writes and copies the completion worker runs when their flight
/// completes (`crate::queue::deferred`), and
/// the event it then signals to the flight's serial. Command buffers begun
/// after an op was attached wait on that event, so the GPU never reads the
/// bytes before the worker wrote them.
struct CpuWrites {
    event: SharedEvent,
    mark: crate::queue::AfterMark,
    /// Under the frame profile: the newest flight with an attached write
    /// into memory the GPU can reach (not `TitleRange::Host`), for
    /// `cw_wait_*` ([`count_attach`]).
    reachable: AtomicU64,
}

/// Under the frame profile: an attached op by kind, bytes and the memory
/// class of what it writes (`cw_attach_*`, `cw_target_*`). True when that
/// memory is not CPU-only (`TitleRange::Host`, which nothing on the GPU or
/// in encoding reads).
fn count_attach(op: &crate::queue::CpuOp) -> bool {
    use super::metal_memory::TitleRange;
    use crate::queue::{CpuOp, Written};
    let (at, len) = match *op {
        CpuOp::Write { address, bytes, .. } => (address, if bytes == 4 { 4 } else { 8 }),
        CpuOp::Copy { dst, len, .. } => (dst as u64, len as u64),
    };
    let class = super::title_memory::title_memory_resolve(at, len.max(1));
    let host = class == TitleRange::Host;
    let (kind, bytes) = match *op {
        CpuOp::Write { what: Written::Value(_), .. } if host => (FrameCounter::CwAttachHostValue, FrameCounter::CwAttachHostValueBytes),
        CpuOp::Write { what: Written::Value(_), .. } => (FrameCounter::CwAttachValue, FrameCounter::CwAttachValueBytes),
        CpuOp::Write { .. } => (FrameCounter::CwAttachTimestamp, FrameCounter::CwAttachTimestampBytes),
        CpuOp::Copy { .. } => (FrameCounter::CwAttachCopy, FrameCounter::CwAttachCopyBytes),
    };
    frame_profile::count(kind, 1);
    frame_profile::count(bytes, len);
    frame_profile::count(match class {
        TitleRange::Host => FrameCounter::CwTargetHost,
        TitleRange::Direct { .. } => FrameCounter::CwTargetDirect,
        TitleRange::Alias { .. } => FrameCounter::CwTargetAlias,
        TitleRange::Guest { .. } => FrameCounter::CwTargetGuest,
        TitleRange::Remappable => FrameCounter::CwTargetRemappable,
    }, 1);
    !host
}

static CPU_WRITES: OnceLock<Option<CpuWrites>> = OnceLock::new();

/// Whether a native buffer is open (uncommitted).
pub(crate) fn open_metal_uncommitted() -> bool {
    NATIVE.uncommitted()
}

/// Leaves the guest queue's CPU write or copy `op` behind the flight
/// `serial` to the completion worker. Refused: not attachable (an open
/// buffer, no event, the flight completed); the caller runs it after
/// waiting, as before.
/// True when `op` touches GPU-reachable memory (not CPU-only `TitleRange::Host`).
/// For `CpuOp::Copy`, BOTH `dst` and `src` must be `TitleRange::Host` to be host-only:
/// a GPU-to-Host readback copies from GPU-reachable `src` to `Host` `dst`, so eliding
/// the `CPU_WRITES` wait would let the next CB overwrite `src` during the worker's `memmove`.
fn cpu_op_gpu_reachable(op: &crate::queue::CpuOp) -> bool {
    use super::metal_memory::TitleRange;
    super::metal_cb_overlap::cpu_op_is_gpu_reachable(op, |at, len| {
        super::title_memory::title_memory_resolve(at, len) == TitleRange::Host
    })
}

pub(crate) fn write_after(serial: u64, op: crate::queue::CpuOp) -> Result<(), crate::queue::CpuRefused> {
    use crate::queue::CpuRefused;
    let bubble_cut_on = super::metal_cb_overlap::bubble_cut_active();
    let bubble_cut_any = super::metal_cb_overlap::bubble_cut_mode() != super::metal_cb_overlap::BubbleCutMode::Off;
    let gpu_reachable = if bubble_cut_any || frame_profile::enabled() {
        cpu_op_gpu_reachable(&op)
    } else {
        true
    };
    // Buffers already open began without the CPU_WRITES wait. Host-only writes
    // (`TitleRange::Host`) are never read by the GPU, so under
    // `VICTORY_METAL_CB_BUBBLE_CUT=1` they can attach without closing an open CB.
    if NATIVE.uncommitted() && (!bubble_cut_on || gpu_reachable) {
        return Err(CpuRefused::OpenBuffer);
    }
    let Some(backend) = super::metal::BACKEND.get().and_then(Option::as_ref) else { return Err(CpuRefused::Unattached) };
    let Some(after) = CPU_WRITES.get_or_init(|| SharedEvent::new(&backend.device).ok()
        .map(|event| CpuWrites { event, mark: Default::default(), reachable: AtomicU64::new(0) })).as_ref()
        else { return Err(CpuRefused::Unattached) };
    let mut flights = FLIGHTS.lock();
    let Some(flight) = flights.pending.iter_mut().find_map(|completion| match completion {
        Completion::Native(flight) if flight.serial == serial => Some(flight),
        _ => None,
    }) else { return Err(CpuRefused::Unattached) };
    flight.cpu_writes.push(op);
    // Publish `reachable` BEFORE `after.mark.attach(serial)` so any reader observing
    // `after.mark.wait_for() == Some(serial)` is guaranteed to see `reachable >= serial`.
    if gpu_reachable {
        after.reachable.fetch_max(serial, Ordering::AcqRel);
    }
    after.mark.attach(serial);
    // Before the lock drops: an RT settle never skips this write.
    rt_track::attached(serial);
    super::metal_rt_ordered_settle::attached(
        serial,
        || { let (start, end) = op.target(); Some(super::metal_rt_ordered_settle::Bytes { start, end }) },
        completed_submission,
    );
    if frame_profile::enabled() {
        let _ = count_attach(&op);
    }
    Ok(())
}

/// The copies ask what the held path asks before it copies.
fn cpu_copy_committed(at: usize, len: usize) -> bool {
    crate::texture::committed(at as *const u8, len)
}

/// A worker or GPU byte copy wrote title memory after the line moved on:
/// `crate::queue::copy_written`.
fn cpu_copy_written(dst: usize, len: usize) {
    crate::queue::copy_written(dst, len);
}

/// Per-submission snapshot of pending deferred `CpuOp` (`Write` or `Copy`)
/// destinations and their canonical `XMemMapPhysicalPages` physical section spans.
/// Captured ONCE per submission so CBV taint checks never take `O(draws * cbv_refs * pending_ops)`
/// `FLIGHTS` + `REGISTRY.read()` locks.
#[derive(Default)]
pub(super) struct PendingCpuWritesSnapshot {
    set: super::metal_depth_uav_scope::FlightWriteSet,
}

impl PendingCpuWritesSnapshot {
    pub(super) fn capture() -> Self {
        let Some(after) = CPU_WRITES.get().and_then(Option::as_ref) else {
            return Self::default();
        };
        if after.mark.wait_for().is_none() {
            return Self::default();
        }
        let pending_dsts: Vec<(u64, u64)> = {
            let flights = FLIGHTS.lock();
            flights
                .pending
                .iter()
                .flat_map(|completion| match completion {
                    Completion::Native(flight) => flight.cpu_writes.ops(),
                    Completion::Upload { .. } => &[],
                })
                .map(|op| match *op {
                    crate::queue::CpuOp::Write { address, bytes, .. } => {
                        (address, if bytes == 4 { 4 } else { 8 })
                    }
                    crate::queue::CpuOp::Copy { dst, len, .. } => (dst as u64, len as u64),
                })
                .collect()
        };
        let mut set = super::metal_depth_uav_scope::FlightWriteSet::default();
        for (dst, dst_len) in pending_dsts {
            if dst == 0 || dst_len == 0 {
                continue;
            }
            if dst.checked_add(dst_len).is_none() {
                set.record_unbounded();
                break;
            }
            set.record_range(dst, Some(dst_len));
            let mut spans = Vec::new();
            if super::title_memory::title_memory_alias_spans(dst, dst_len, |a, l| spans.push((a, l))) {
                for (a, l) in spans {
                    set.record_alias_range(a, l);
                }
            } else {
                set.record_alias_unbounded();
            }
        }
        Self { set }
    }

    pub(super) fn overlaps(&self, at: u64, len: u64) -> bool {
        if self.set.is_empty() {
            return false;
        }
        if self.set.overlaps(at, len, 0, 0) {
            return true;
        }
        if !self.set.has_alias_writes() {
            return false;
        }
        let need_class = self.set.is_alias_unbounded();
        match super::metal_depth_uav_scope::collect_alias_query(at, len, need_class) {
            Some((spans, is_alias_or_remappable)) => {
                self.set.overlaps_alias_query(Some(&spans), is_alias_or_remappable)
            }
            None => true,
        }
    }
}

/// Before a release of `[at, at + len)`: waits for the flight whose CPU
/// work writes or reads it (`crate::queue::newest_user`), as the held path
/// ran that work before the release. Called on the submit thread or with
/// it idle, so no attach races the lookup; the flight is committed, and the
/// completion worker takes no lock the caller holds.
pub(crate) fn wait_cpu_work_over(at: u64, len: u64) {
    let Some(after) = CPU_WRITES.get().and_then(Option::as_ref) else { return };
    if after.mark.wait_for().is_none() { return; }
    let serial = {
        let flights = FLIGHTS.lock();
        crate::queue::newest_user(flights.pending.iter().filter_map(|completion| match completion {
            Completion::Native(flight) => Some((flight.serial, &flight.cpu_writes)),
            Completion::Upload { .. } => None,
        }), at, at.saturating_add(len))
    };
    let Some(serial) = serial else { return };
    let start = Instant::now();
    wait_submission(serial);
    crate::queue::note_release_wait(start.elapsed());
}

/// The first half of the completion worker's share of [`write_after`]:
/// takes the work attached to the flight `serial`, still pending, under the
/// flights lock and runs it without it. The working-set probes and the
/// memmoves then do not stall the submit thread's commits and attaches.
fn run_taken_cpu_writes(serial: u64) {
    // Nothing was ever attached to it or a later flight: skip the lock.
    if !CPU_WRITES.get().and_then(Option::as_ref).is_some_and(|after| after.mark.attached_since(serial)) { return; }
    let taken = match FLIGHTS.lock().pending.front_mut() {
        Some(Completion::Native(flight)) if flight.serial == serial => flight.cpu_writes.take(),
        _ => return,
    };
    if taken.is_empty() { return; }
    let runs = crate::queue::cpu_work_runs(super::metal_shutdown::device_lost());
    let skips = crate::queue::run_cpu_ops(&taken, runs, cpu_copy_committed, cpu_copy_written);
    crate::queue::note_cpu_skips(skips);
}

/// The second half, under the flights lock before the flight's signals:
/// runs what was attached after [`run_taken_cpu_writes`] took its share and
/// marks it done, so what a fence orders after the writes sees them.
/// The copies it made, for [`cpu_copy_written`] once the lock is released,
/// what it skipped, and the event the caller signals with the flight's
/// serial once the lock is released (a Metal call), if it had CPU work.
fn complete_cpu_writes(flight: &mut Flight, copied: &mut Vec<(usize, usize)>) -> (crate::queue::CpuSkips, Option<&'static CpuWrites>) {
    if flight.cpu_writes.is_empty() { return Default::default(); }
    let runs = crate::queue::cpu_work_runs(super::metal_shutdown::device_lost());
    let skips = flight.cpu_writes.run(runs, cpu_copy_committed, |dst, len| copied.push((dst, len)));
    // A failed producer signals too: nothing may wait for it forever.
    let after = CPU_WRITES.get().and_then(Option::as_ref);
    if let Some(after) = after {
        after.mark.done(flight.serial);
    }
    (skips, after)
}

/// Title ranges GPU byte copies wrote, until their submission completed.
static GPU_COPIED: std::sync::Mutex<crate::queue::GpuCopied> = std::sync::Mutex::new(crate::queue::GpuCopied::new());

/// The GPU byte copies of the submission `serial` (`None`: not committed)
/// wrote `copied`: once it completed, each destination is marked written as
/// a worker copy's is ([`cpu_copy_written`]).
fn byte_copies_written(serial: Option<u64>, copied: Vec<(usize, usize)>) {
    use super::metal_invalid_writes::{self as invalid, Lost};
    // Copies of a buffer never committed, or of a flight already known
    // failed, did not happen: not marked written.
    if invalid::enabled() && serial.is_none_or(invalid::serial_lost) {
        copied.into_iter().for_each(|(dst, len)| invalid::note_lost(Lost::ByteCopy, dst as u64, len as u64));
        return;
    }
    let Some(serial) = serial else {
        copied.into_iter().for_each(|(dst, len)| cpu_copy_written(dst, len));
        return;
    };
    let mut pending = GPU_COPIED.lock().unwrap_or_else(|e| e.into_inner());
    for (dst, len) in copied {
        pending.push(serial, dst, len);
    }
    // The completion worker may have passed it before the push.
    let done = pending.completed(completed_submission());
    drop(pending);
    done.into_iter().for_each(|(dst, len)| cpu_copy_written(dst, len));
}

/// The completion worker's half of [`byte_copies_written`], after
/// [`COMPLETED`] reached `serial`.
/// [`mark_gpu_copied`] for a flight that failed or was never committed:
/// its byte copies are lost, and so are those pushed for it later.
fn lose_gpu_copied(serial: u64) {
    use super::metal_invalid_writes::{self as invalid, Lost};
    invalid::lose_serial(serial);
    let lost = GPU_COPIED.lock().unwrap_or_else(|e| e.into_inner()).completed(serial);
    lost.into_iter().for_each(|(dst, len)| invalid::note_lost(Lost::ByteCopy, dst as u64, len as u64));
}

fn mark_gpu_copied(serial: u64) {
    let done = {
        let mut pending = GPU_COPIED.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() { return; }
        pending.completed(serial)
    };
    done.into_iter().for_each(|(dst, len)| cpu_copy_written(dst, len));
}

fn start_completion_worker() {
    static WORKER: OnceLock<()> = OnceLock::new();
    WORKER.get_or_init(|| {
        std::thread::Builder::new().name("Metal completion".into()).spawn(|| { victory_metal::thread_qos::own_thread_start(); complete_native() })
            .expect("start Metal completion worker");
    });
}

fn wait_for_upload_space(mut flights: MutexGuard<'_, Flights>, bytes: u64) -> MutexGuard<'_, Flights> {
    while flights.upload_budget.admission(bytes) == Admission::Wait && !super::metal_shutdown::requested() {
        // The shutdown registry can close without waiting for the Metal worker.
        flights = UPLOAD_SPACE_CHANGED.wait_timeout(flights, Duration::from_millis(50))
            .unwrap_or_else(|e| e.into_inner()).0;
    }
    flights
}

/// Waits until `bytes` of uploads fit, before a side buffer takes the
/// commit order (`async_queue::order_side_buffer`): it never waits for
/// upload space while holding it.
pub(super) fn wait_upload_space_for(bytes: u64) {
    drop(wait_for_upload_space(FLIGHTS.lock(), bytes.min(CAPACITY)));
}

pub(super) fn drain_texture_uploads() -> bool {
    let flights = FLIGHTS.lock();
    drop(wait_for_upload_space(flights, CAPACITY));
    !super::metal_shutdown::requested()
}

pub(super) fn drain_completion_worker(deadline: Instant) {
    let pending = |flights: &mut Flights| {
        !flights.pending.is_empty() || flights.upload_budget.admission(CAPACITY) == Admission::Wait
            || FLIGHTS.committing()
    };
    let flights = FLIGHTS.lock();
    let (flights, timeout) = FLIGHTS.changed.wait_timeout_while(
        flights, deadline.saturating_duration_since(Instant::now()), pending,
    ).unwrap_or_else(|e| e.into_inner());
    drop(flights);
    if timeout.timed_out() {
        tracing::warn!("Metal completion worker drain timed out");
    } else {
        metal_particle_probe::flush();
    }
    // Recorded at encode time / completed buffers so far, so flushed even when the drain timed out.
    metal_ccs_hazards::flush_conflict_all();
    super::metal_barrier_access::flush();
    super::metal_state_contract::flush();
    super::metal_deps_census::flush();
    gpu_profile::flush();
    crate::ab::flush();
}

impl MetalBackend {
    pub(super) fn commit_texture_uploads(
        &self,
        buffer: CommandBuffer,
        uploads: &mut Vec<TextureUpload>,
        bytes: u64,
        recycle: Option<mpsc::Sender<Vec<UploadAllocation>>>,
        wait: &mut Duration,
    ) -> bool {
        debug_assert!(
            bytes != 0
                || (!uploads.is_empty()
                    && uploads.iter().all(super::metal_texture::TextureUpload::has_regrow_copy)),
            "0-byte texture upload batch must contain regrow copies only"
        );
        self.note_commit_residency();
        let _stage = frame_profile::scope(FrameStage::Upload);
        let mut flights = FLIGHTS.lock();
        if flights.upload_budget.admission(bytes) == Admission::Wait {
            let _stage = frame_profile::nested(FrameStage::FenceWait);
            let _site = super::metal_fence_sites::guard(super::metal_fence_sites::Site::UploadBudget);
            let start = Instant::now();
            flights = wait_for_upload_space(flights, bytes);
            *wait += start.elapsed();
        }
        if super::metal_shutdown::requested()
            || !matches!(flights.upload_budget.admission(bytes), Admission::Fits | Admission::Empty)
        {
            return false;
        }
        // Both callers hold texture_uploads, so nobody else can claim the
        // admitted space. Completion can only free more space until publication.
        drop(flights);
        start_completion_worker();
        let upload_signal = async_queue::signal_upload(&buffer);
        FLIGHTS.commit(|| super::metal_shutdown::commit(buffer), |flights, buffer| {
            async_queue::upload_committed(upload_signal);
            // Native submissions committed from here on run after its regrow copies.
            for upload in uploads.iter() {
                upload.note_committed_after(flights.last);
            }
            // A binder can use the new content once its producer is queued.
            let batch = SubmittedTextureUploads::new(std::mem::take(uploads), Arc::clone(&self.title_refresh), recycle, Arc::clone(&self.heap_epoch));
            let budgeted = bytes != 0;
            if budgeted {
                flights.upload_budget.submitted(bytes);
            }
            flights.pending.push_back(Completion::Upload { buffer, batch, budgeted });
        }).is_some()
    }

    /// One compile splash frame (`VICTORY_METAL_COMPILE_SPLASH_GATE`) onto
    /// the presenter's drawable, committed after all native work like a present.
    ///
    /// The drawable and the splash texture come first, with the native state
    /// free: `nextDrawable` can block for a second on an exhausted layer,
    /// and nothing else waits on the native state for it meanwhile. A cancel
    /// or shutdown seen after that wait drops the frame unpresented.
    pub(super) fn present_splash(&self, splash: &mut super::metal_splash_gate::SplashSurface, progress: f32) -> bool {
        use super::metal_splash_gate::stopping;
        if stopping() { return false; }
        let (drawable, width, height) = {
            let guard = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
            let Some(presenter) = guard.as_ref() else { return false };
            let Some(drawable) = presenter.next_drawable() else { return false };
            (drawable, presenter.width, presenter.height)
        };
        if stopping() { return false; }
        // A slot whose last reader completed; every slot in flight skips the frame.
        let Some(slot) = splash.frame(&self.device, width, height, progress, completed_submission()) else { return false };
        let serial = {
            let mut native = NATIVE.take();
            let forced = forced_by(ForcedBy::Present);
            native.flush_open(self);
            drop(forced);
            let guard = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
            let Some(presenter) = guard.as_ref() else { return false };
            let Some(texture) = splash.texture(slot) else { return false };
            let Ok(cb) = self.present_command_buffer() else { return false };
            // DXGI_FORMAT_B8G8R8A8_UNORM: the splash pixels go out as stored.
            let Some(drawable) = presenter.encode_onto(&cb, drawable, 87, std::iter::once(texture)) else { return false };
            note_commit(CommitReason::Other, cb.encoder_count());
            self.commit_native(cb, Some(drawable), None, Vec::new(), None, WritebackTargets::default(), Vec::new())
        };
        let Some(serial) = serial else { return false };
        splash.submitted(slot, serial);
        true
    }

    fn present_command_buffer(&self) -> victory_metal::Result<CommandBuffer> {
        if open_cb_enabled() {
            self.render_command_buffer()
        } else {
            let mut cb = self.queue.command_buffer()?;
            // Off, one cached check: the present encoders carry `Present`.
            gpu_profile::enable(&mut cb, &self.device);
            Ok(cb)
        }
    }

    fn render_command_buffer(&self) -> victory_metal::Result<CommandBuffer> {
        let mut cb = async_queue::queue_for(&self.queue).command_buffer()?;
        gpu_profile::enable(&mut cb, &self.device);
        self.enable_render_order(&mut cb);
        Ok(cb)
    }

    /// `VICTORY_METAL_FGRAPH_PROBE`: a side buffer on the second queue. It
    /// begins after the direct lane's last committed boundary and takes its
    /// fences from its own queue's pool, never the direct buffers'.
    fn probe_side_buffer(&self) -> Option<CommandBuffer> {
        let mut cb = async_queue::second_queue()?.command_buffer()
            .inspect_err(|error| tracing::warn!(%error, "Metal frame graph probe: side buffer unavailable")).ok()?;
        gpu_profile::enable(&mut cb, &self.device);
        cb.enable_intra_fences(&self.device);
        if let Some(direct) = lane_order(QueueLane::Direct) {
            let boundary = direct.boundary.load(Ordering::Relaxed);
            if boundary != 0 {
                cb.encode_wait_for_event(&direct.event, boundary);
            }
        }
        fgraph_probe::chain_side(&cb);
        Some(cb)
    }

    fn enable_render_order(&self, cb: &mut CommandBuffer) {
        let Some(order) = memory_order(&self.device) else { return };
        static POOL: OnceLock<victory_metal::events::FencePool> = OnceLock::new();
        let fences = cb.enable_pooled_intra_fences(&self.device, open_cb_enabled().then(|| POOL.get_or_init(Default::default)));
        if open_cb_enabled() {
            order.begin_buffer(cb);
        } else if fences {
            order.event_barrier(cb);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_native(
        &self,
        buffer: CommandBuffer,
        drawable: Option<victory_metal::present::Drawable>,
        framegen: Option<GeneratedPresent>,
        writes: Vec<MemoryWrite>,
        clamps: Option<ClampCounter>,
        targets: WritebackTargets,
        readbacks: Vec<CaptureReadback>,
    ) -> Option<u64> {
        let rt_writes = rt_track::take_proof(!writes.is_empty() || !targets.is_empty() || !readbacks.is_empty());
        if super::metal_shutdown::requested() {
            self.clear_persistent_windows();
            // `VICTORY_METAL_FGRAPH_PROBE`: its parked side buffer is never committed either.
            fgraph_probe::discard_side();
            let _flights = FLIGHTS.lock();
            cb_coalesce_v3::clear_open_writes();
            return None;
        }
        // Never drop an encoded buffer for residency: its bottom-of-pipe
        // writes are what the title waits on.
        self.note_commit_residency();
        let _stage = frame_profile::nested(FrameStage::Commit);
        // Before the writeback and the end signal: what the CPU reads back
        // and the serial's completion follow the side buffers.
        let has_readback = !targets.is_empty() || !readbacks.is_empty();
        let probe_side = if fgraph_probe::active() {
            fgraph_probe::join(&buffer, !writes.is_empty() || clamps.is_some() || has_readback, has_readback)
        } else {
            Vec::new()
        };
        // Test switch: the buffer is dropped as one whose recording failed.
        if !buffer.recording_failed() && writes.iter().any(MemoryWrite::is_value) && super::metal_invalid_writes::force_invalid() {
            buffer.invalidate();
        }
        if buffer.recording_failed() && super::metal_invalid_writes::enabled() {
            // Never committed: write what the CPU knows, once every earlier
            // submission completed. This thread holds the native state, so
            // no later buffer is committed before these values land.
            let lost_writeback = targets.backings().map(|(address, len)| (super::metal_invalid_writes::Effect::Lost(
                super::metal_invalid_writes::Lost::Writeback), address, len, 0));
            super::metal_invalid_writes::settle(
                writes.iter().map(|write| (write.effect, write.address as u64, write.bytes as u64, write.value)).chain(lost_writeback),
                || {
                    let latest = latest_submission();
                    wait_submission(latest);
                    // Returned early (device lost, shutdown, or `latest` is a
                    // buffer this thread holds open): order not guaranteed.
                    if completed_submission() < latest {
                        super::metal_invalid_writes::note_order_unproven();
                    }
                },
                |address, bytes, value| crate::queue::Written::Value(value).write(address as *mut u8, bytes),
            );
        }
        let writeback = if targets.is_empty() || buffer.recording_failed() {
            None
        } else {
            memory_order(&self.device)
                .ok_or_else(|| victory_metal::Error("Metal writeback ordering event unavailable".into()))
                .and_then(|order| {
                    // Bindless UAV writes are invisible to Metal's hazard tracker.
                    order.barrier(&buffer);
                    let _class = gpu_profile::scope(&buffer, EncoderClass::Writeback);
                    WritebackBatch::encode(&self.device, &buffer, targets)
                        .inspect(|_| encoder_break(EncoderBreak::Reason(Split::Writeback), 1))
                })
                .inspect_err(|error| {
                    tracing::warn!(%error, "Metal UAV writeback could not encode");
                    direct_indirect::note_drop(direct_indirect::DropSite::Encode);
                })
                .ok()
        };
        let chained = open_cb_enabled();
        let order = memory_order(&self.device);
        let boundary = if chained {
            order.map(|order| order.end_buffer(&buffer))
        } else {
            if buffer.has_intra_fences() {
                order.unwrap().event_barrier(&buffer);
            }
            None
        };
        // An open buffer's reserved serial is the next commit's only while
        // every native commit happens under the native state.
        debug_assert!(NATIVE.held_here(), "native Metal commit outside the native state");
        start_completion_worker();
        // No primary-queue side buffer reads the compute lane's boundary
        // while a compute buffer commits (`async_queue::order_side_buffer`).
        let _order = async_queue::order_commit(order.map_or_else(async_queue::current, |order| order.lane));
        // A refused stand-in can leave a wait with no producer. Retire this
        // buffer through the normal failure FIFO (including its reserved
        // serial and shared-event boundary), without committing it to Metal.
        FLIGHTS.commit(|| {
            if buffer.recording_failed() {
                Some((Arc::new(buffer), Vec::new()))
            } else {
                super::metal_shutdown::commit(buffer).map(|buffer| {
                    for write in writes.iter().filter(|write| write.note_at_commit) {
                        crate::note_write(write.address, write.bytes, 1);
                    }
                    (buffer, writes)
                })
            }
        }, |flights, (buffer, writes)| {
            // A buffer never committed to Metal signals nothing, and the
            // GPU-only event cannot be signaled on the CPU: the next buffer
            // keeps waiting for the last boundary that is on the queue.
            let signaled = boundary.filter(|_| !buffer.recording_failed()).zip(order);
            let lane = order.map_or_else(async_queue::current, |order| order.lane);
            if let Some((boundary, order)) = signaled {
                order.boundary.store(boundary, Ordering::Relaxed);
            }
            flights.last += 1;
            let serial = flights.last;
            super::metal_deps_census::on_cb_committed(deps_census::cb_token(&buffer), serial);
            // A failed recording counts, as an unproven buffer does.
            rt_track::committed(lane, serial, rt_writes || buffer.recording_failed());
            fgraph_probe::note_direct_commit(!buffer.recording_failed());
            match signaled {
                Some((boundary, order)) => async_queue::committed(order.lane, serial, boundary),
                // A fence the title signals after it still follows the lane's earlier work.
                None => async_queue::failed(lane, serial),
            }
            cb_coalesce_v3::clear_open_writes();
            flights.pending.push_back(Completion::Native(Flight {
                serial, recording_frame: recording_frame(), buffer, signals: cb_coalesce::adopt(serial), writes, framegen, _drawable: drawable, clamps, writeback, readbacks, boundary, lane,
                cpu_writes: Default::default(),
                probe_side,
            }));
            LATEST.store(serial, Ordering::Release);
            serial
        }).or_else(|| {
            // Never committed: clear open-write mirror and complete parked signals.
            fgraph_probe::note_direct_commit(false);
            {
                let _flights = FLIGHTS.lock();
                cb_coalesce_v3::clear_open_writes();
            }
            cb_coalesce::release_orphans();
            None
        })
    }

    /// Reserves translated argument space for each source and makes sure
    /// the submission has a clamp counter; nothing is encoded yet.
    fn prepare_indirect<'t, 'a>(
        &self,
        translator: &'t OnceLock<victory_metal::Result<IndirectTranslator>>,
        arena: &mut IndirectSubmission<'_>,
        clamps: &mut Option<ClampCounter>,
        sources: impl Iterator<Item = Option<IndirectSource<'a>>>,
    ) -> victory_metal::Result<(&'t IndirectTranslator, Vec<Option<IndirectBatch<'a>>>)> {
        let translator = translator.get_or_init(|| IndirectTranslator::new(&self.device).map(|t| t.mesh_zero_axis(mesh_zero_axis())))
            .as_ref().map_err(Clone::clone)?;
        let count_work = frame_profile::enabled()
            || metal_particle_probe::enabled()
            || super::metal_barrier_access::enabled();
        let mut batches: Vec<Option<IndirectBatch<'a>>> = Vec::with_capacity(sources.size_hint().0);
        for source in sources {
            let batch = source.and_then(|source| {
                let previous = batches.last().and_then(Option::as_ref);
                translator.prepare(&self.device, arena, completed_submission, source, previous, count_work)
                    .inspect_err(|error| tracing::warn!(%error, "Metal indirect arguments unavailable"))
                    .ok()
            });
            batches.push(batch);
        }
        if clamps.is_none() && batches.iter().any(Option::is_some) {
            let pooled = FLIGHTS.lock().clamp_pool.pop();
            *clamps = Some(match pooled {
                Some(counter) => counter,
                None => ClampCounter::new(&self.device)?,
            });
        }
        Ok((translator, batches))
    }

    /// Collects CPU-known buffer-UAV GPU byte ranges `[gpu_va, gpu_va + len)`
    /// bound by `draw` (root `TableUav`/`Uav`, `deferred_slots`, and exact
    /// `heap_slots`) for the Condition 2 overlap guard.
    fn collect_draw_buffer_uav_ranges(&self, draw: &MetalDrawCmd, guard: &mut IndirectOverlapGuard) {
        if !draw_may_write_buffer(draw) {
            return;
        }
        record_table_uavs(&draw.primary_tables, &draw.pso.primary_uav_table_offsets, guard);
        record_table_uavs(&draw.pixel_tables, &draw.pso.pixel_uav_table_offsets, guard);
        record_root_uavs(&draw.pso.primary_uav_root_offsets, &draw.primary_top, &draw.primary_guest_roots, guard);
        record_root_uavs(&draw.pso.pixel_uav_root_offsets, &draw.pixel_top, &draw.pixel_guest_roots, guard);
        self.record_slot_uavs(&draw.deferred_slots, draw.heap.as_deref(), draw.heap_slots.as_deref(), guard);
    }

    /// The compute side of [`Self::collect_draw_buffer_uav_ranges`], for
    /// `VICTORY_METAL_INDIRECT_INTERVAL`. False when `cmd` may store where
    /// the guard cannot see: a view heap it indexes itself (no exact
    /// slots), or an ambient replacement after it. `rt` (the forced hoist
    /// guard of a `VICTORY_METAL_RT_RESOLVE_BATCH` encoder,
    /// [`metal_ccs_hazards::rt_batch_head`]): a ray-resolve dispatch with no
    /// exact slots records its `resolve_slots` instead, the slots of every
    /// binding it reaches; `HoistGuard` lists the same dispatch
    /// ([`metal_ccs_hazards::collect_planned`]) and is unknown where they do
    /// not name every buffer access.
    fn collect_compute_buffer_uav_ranges(&self, cmd: &MetalCmd, guard: &mut IndirectOverlapGuard, rt: bool) -> bool {
        if cmd.ambient.is_some() {
            return false;
        }
        if !cmd.pso.stores {
            return true;
        }
        let resolve = cmd.resolve_slots.as_ref().filter(|_| rt && cmd.shader.is_ray_resolve());
        let slots = cmd.heap_slots.as_deref().or(resolve.map(|resolve| resolve.slots.as_slice()));
        if cmd.heap.is_some() && slots.is_none() {
            return false;
        }
        record_table_uavs(&cmd.tables, &cmd.pso.uav_table_offsets, guard);
        record_root_uavs(&cmd.pso.uav_root_offsets, &cmd.top, &cmd.guest_roots, guard);
        self.record_slot_uavs(&cmd.deferred_slots, cmd.heap.as_deref(), slots, guard);
        true
    }

    /// Finds the nearest intervening compute dispatch in `cmds[start..end)` that writes
    /// (via UAV/root/heap) to `args` or its optional count buffer.
    fn find_nearest_writer(
        &self,
        cmds: &[&MetalCmd],
        start: usize,
        end: usize,
        args: &MetalIndirectArgs,
        guard: &mut IndirectOverlapGuard,
    ) -> Option<super::metal_barrier_access::NearestWriter> {
        use super::metal_barrier_access::{NearestWriter, parse_head_hash};
        if start >= end {
            return None;
        }
        let (args_range, count_range) = args.ranges(DISPATCH_ARGS_BYTES);
        if args_range.is_none() || (args.count.is_some() && count_range.is_none()) {
            return Some(NearestWriter::UnknownInInterval);
        }
        let mut any_unknown = false;
        for idx in (start..end).rev() {
            guard.clear();
            let exact = self.collect_compute_buffer_uav_ranges(cmds[idx], guard, false);
            if guard.overlaps_indirect(args_range, count_range) {
                return Some(NearestWriter::Exact {
                    kind: "compute",
                    op_index: idx,
                    head: parse_head_hash(&cmds[idx].shader.hash),
                });
            }
            any_unknown |= !exact;
        }
        any_unknown.then_some(NearestWriter::UnknownInInterval)
    }

    /// Classifies whether any compute dispatch in `cmds[head..n]` writes (via UAV/root/heap)
    /// to `args` or its optional count buffer, for E12a `[vm-barrier-access]` `no_info` census.
    fn classify_no_info_write(
        &self,
        cmds: &[&MetalCmd],
        head: usize,
        n: usize,
        args: &MetalIndirectArgs,
        guard: &mut IndirectOverlapGuard,
    ) -> super::metal_barrier_access::NoInfoWrite {
        use super::metal_barrier_access::{NearestWriter, NoInfoWrite};
        match self.find_nearest_writer(cmds, head, n, args, guard) {
            Some(NearestWriter::Exact { .. }) => NoInfoWrite::Written,
            Some(NearestWriter::UnknownInInterval) => NoInfoWrite::Unknown,
            None => NoInfoWrite::Clean,
        }
    }

    /// `VICTORY_METAL_INDIRECT_INTERVAL`: turns `Indirect` grids of one
    /// compute encoder's `ops` (`grids` in dispatch order) into
    /// `IndirectEarly` where no earlier dispatch of the same title barrier
    /// interval can store to the argument or count bytes, as
    /// [`fill_compute_pass_plan`] places them: one site per interval over
    /// consecutive dispatches, so a dispatch kept in place after the site
    /// opened keeps the interval's later ones in place too.
    ///
    /// With `exact` (hoisting forced on the particle encoder), each earlier
    /// dispatch must also list all its accesses ([`HoistGuard`]), and none
    /// may write the argument or count bytes by Metal or by title address:
    /// the Metal-range guard alone skips failed slot probes and misses a
    /// producer that wraps the same title bytes at another Metal address.
    /// `backed`: each access is named by its backing too, so a producer
    /// through another title view of the section counts as well.
    /// `rt` (with `exact` only): both list a ray-resolve dispatch through
    /// its `resolve_slots`, as the encoder's hazard wave does
    /// (`metal_ccs_hazards::collect_planned`), and a dispatch whose stores
    /// are not proven sole GPU names keeps the interval in place (`add_rt`).
    /// `sole`: the encoder's plan requires sole backing
    /// (`metal_submit_plan::sole_backing_head`).
    fn mark_interval_early(
        &self, ops: &[&MetalOp], grids: &mut [DispatchGrid], guard: &mut IndirectOverlapGuard, exact: bool, backed: bool,
        rt: bool, windows: &super::metal_const_window::Entries, mut memo: Option<&mut fast_compute_plan::AccessMemo>,
        sole: bool, rolling: bool,
    ) -> IntervalTally {
        let rt = rt && exact;
        let _guard_timer = IndirectGuardTimer::start();
        let mut tally = IntervalTally::default();
        guard.clear();
        // F2's indexed guard and planned write lists stay with its switch:
        // `VICTORY_METAL_COMPUTE_ENCODE_V2` passes the memo alone.
        let fast = super::metal_fast_plan::enabled() && memo.is_some();
        if fast {
            super::metal_fast_plan::hit(super::metal_fast_plan::Hit::F2Memo);
        }
        let mut hoist = HoistGuard::new(fast);
        let writes_only = metal_ccs_hazards::hoist_by_writes(exact, rt, metal_ccs_hazards::hoist_writes_only_enabled());
        let (mut n, mut collected, mut unknown) = (0, 0, false);
        // `VICTORY_METAL_XLATE_ROLLING_SITES`: the dispatch whose translation
        // opened the open site in place, and whether a later one joined it.
        // A site no translation joins is a plain `Indirect`, as without the switch.
        // Only on a forced guard that meets a store through another mapping
        // of the arguments' section (W12-157 Astra P1).
        let rolling = rolling
            && metal_ccs_hazards::hoist_sees_aliases(exact, backed, sole);
        let mut sites = IntervalSites::new(rolling);
        let mut rolled: Option<(usize, bool)> = None;
        let lone = |grids: &mut [DispatchGrid], rolled: Option<(usize, bool)>, tally: &mut IntervalTally| {
            if let Some((at, false)) = rolled {
                grids[at] = DispatchGrid::Indirect;
                tally.restarts -= 1;
            }
        };
        for (k, op) in ops.iter().enumerate() {
            let MetalOp::Compute(cmd) = op else {
                // A title barrier or a skin fill ends the interval.
                guard.clear();
                hoist.clear();
                (collected, unknown) = (k + 1, false);
                lone(grids, rolled.take(), &mut tally);
                sites.clear();
                continue;
            };
            let index = n;
            n += 1;
            if grids[index] != DispatchGrid::Indirect {
                continue;
            }
            let ComputeGrid::Indirect(args) = &cmd.grid else { unreachable!("an indirect grid") };
            while !unknown && collected < k {
                if let MetalOp::Compute(prev) = ops[collected] {
                    unknown = !self.collect_compute_buffer_uav_ranges(prev, guard, rt);
                    if writes_only {
                        // `VICTORY_METAL_HOIST_WRITES_ONLY`: only stores can
                        // stale the arguments. A proven write list overrides
                        // the Metal-range guard's refusal; an unlisted or
                        // unproven store keeps the interval in place. The
                        // encoder's memoized collect answers when it lists
                        // the same writes (no write set collect of its own).
                        let planned = match (prev.ambient.is_none() && fast, memo.as_deref_mut()) {
                            (true, Some(memo)) => hoist.add_planned_writes(
                                self.collect_planned(Some(memo), &mut None, prev, windows, backed, rt, sole),
                                |gpu, title| self.sole_gpu_name(gpu, title),
                            ),
                            _ => None,
                        };
                        unknown = !planned.unwrap_or_else(|| {
                            let writes = prev.ambient.is_none().then(|| metal_ccs_hazards::collect_writes(self, prev, windows));
                            hoist.add_writes(writes.as_ref(), |gpu, title| self.sole_gpu_name(gpu, title))
                        });
                        collected += 1;
                        continue;
                    }
                    // An unknown earlier dispatch already keeps every later
                    // translation of the interval in place: no more probes.
                    if exact && !hoist.earlier_unknown() {
                        let mut fresh = None;
                        let access = self.collect_planned(memo.as_deref_mut(), &mut fresh, prev, windows, backed, rt, sole);
                        if rt { hoist.add_rt(access) } else { hoist.add(access) }
                        // Hoisting is ruled out for the rest of the interval:
                        // later dispatches skip their UAV collects too.
                        unknown |= hoist.earlier_unknown();
                    }
                }
                collected += 1;
            }
            let (args_range, count_range) = args.ranges(DISPATCH_ARGS_BYTES);
            let listed = args_range.is_some() && (args.count.is_none() || count_range.is_some());
            let reads = exact.then(|| metal_ccs_hazards::indirect_reads(args, backed));
            let hoistable = if unknown || !listed || reads.as_ref().is_some_and(|reads| hoist.unknown(reads)) {
                tally.unknown += 1;
                false
            } else if guard.overlaps_indirect(args_range, count_range) || reads.as_ref().is_some_and(|reads| hoist.overlaps(reads)) {
                tally.overlap += 1;
                false
            } else {
                true
            };
            let opened = sites.open();
            match sites.place(hoistable) {
                SitePlace::Early => {
                    grids[index] = DispatchGrid::IndirectEarly;
                    tally.hoisted += 1;
                    tally.sites += u64::from(!opened);
                    if let Some((_, joined)) = &mut rolled {
                        *joined = true;
                        tally.rolled += 1;
                    }
                }
                SitePlace::InPlace => {}
                SitePlace::Restart => {
                    // The fence before this translation orders every earlier
                    // dispatch: the guard starts over from this one.
                    lone(grids, rolled.replace((index, false)), &mut tally);
                    grids[index] = DispatchGrid::IndirectSite;
                    tally.restarts += 1;
                    guard.clear();
                    hoist.clear();
                    (collected, unknown) = (k, false);
                }
            }
        }
        lone(grids, rolled, &mut tally);
        tally
    }

    /// Records the buffer UAVs among `deferred_slots` and the exact
    /// `heap_slots` of `heap`.
    fn record_slot_uavs(
        &self, deferred_slots: &[super::metal_submit_plan::DeferredSlot], heap: Option<&Buffer>,
        heap_slots: Option<&[u32]>, guard: &mut IndirectOverlapGuard,
    ) {
        use super::metal_compute_encode_v3 as v3;
        if v3::is_on() {
            return self.record_slot_uavs_v3(deferred_slots, heap, heap_slots, guard);
        }
        let before = guard.ranges().len();
        if super::metal_fast_plan::enabled() {
            super::metal_fast_plan::hit(super::metal_fast_plan::Hit::F3Probe);
            self.record_slot_uavs_fast(deferred_slots, heap, heap_slots, guard);
        } else {
            let is_uav_view = |view: &crate::descriptor::View| {
                matches!(view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..))
            };
            let mut seen_slots = SmallVec::<[u32; 16]>::new();
            for &slot in deferred_slots {
                let physical = slot.twin.unwrap_or(slot.index);
                if seen_slots.contains(&physical) {
                    continue;
                }
                seen_slots.push(physical);
                if let Some(view) = crate::descriptor::view(slot.handle)
                    && is_uav_view(&view)
                    && let Some(entry) = self.trace_descriptor(slot)
                {
                    record_uav_entry(entry, guard);
                }
            }
            if let (Some(heap), Some(slots)) = (heap, heap_slots) {
                for &slot in slots {
                    if seen_slots.contains(&slot) {
                        continue;
                    }
                    seen_slots.push(slot);
                    if let Some((entry, Some(view))) = self.probe_heap_descriptor(heap, slot)
                        && is_uav_view(&view)
                    {
                        record_uav_entry(entry, guard);
                    }
                }
            }
        }
        if v3::is_shadow() {
            let mut shadow_guard = IndirectOverlapGuard::default();
            self.record_slot_uavs_v3(deferred_slots, heap, heap_slots, &mut shadow_guard);
            v3::mismatch(guard.ranges()[before..] == *shadow_guard.ranges(), "record_slot_uavs");
        }
    }

    fn compute_indirect_writes(&self, cmd: &MetalCmd) -> Option<Vec<IndirectMemoryRange>> {
        use super::metal_compute_encode_v3 as v3;
        if v3::is_on() {
            return self.compute_indirect_writes_v3(cmd);
        }
        let default = if super::metal_fast_plan::enabled() {
            super::metal_fast_plan::hit(super::metal_fast_plan::Hit::F3Probe);
            self.compute_indirect_writes_fast(cmd)
        } else {
            self.compute_indirect_writes_with(cmd, |index| self.probe_descriptor(cmd, index))
        };
        if v3::is_shadow() {
            let mine = self.compute_indirect_writes_v3(cmd);
            v3::mismatch(default == mine, "compute_indirect_writes");
        }
        default
    }

    /// [`Self::compute_indirect_writes`], each heap binding's entry and view
    /// from `probe` (called once per heap binding, in order).
    fn compute_indirect_writes_with(
        &self, cmd: &MetalCmd, mut probe: impl FnMut(u32) -> Option<(DescriptorEntry, Option<crate::descriptor::View>)>,
    ) -> Option<Vec<IndirectMemoryRange>> {
        let mut ranges = Vec::new();
        for &binding in cmd.indirect_writes.as_ref()? {
            let (entry, title) = match binding {
                ComputeWriteBinding::RootTable(offset) => {
                    let entry = cmd.tables.iter().find(|(at, _)| *at == offset)?.1;
                    let title = cmd.guest_roots.iter().find_map(|root| {
                        let (va, bytes, at, table, _) = root.trace_binding();
                        (table && at == offset).then(|| GpuRange::new(va, bytes)).flatten()
                    });
                    (entry, title)
                }
                ComputeWriteBinding::Heap(index) => {
                    let (entry, view) = probe(index)?;
                    if entry == DescriptorEntry::NULL {
                        continue;
                    }
                    let view = view?;
                    if matches!(view, crate::descriptor::View::Unordered(_, counter, _) if counter != 0) {
                        return None;
                    }
                    // Reuse the descriptor window calculation without wrapping
                    // or allocating any buffer.
                    let mut title = None;
                    match super::metal_heap::entry(&view, &mut |address, bytes| {
                        title = GpuRange::new(address, bytes);
                        entry.gpu_va
                    }) {
                        Ok(_) => {}
                        Err(super::metal_heap::Missing::Typed { va, bytes, .. }) => title = GpuRange::new(va, bytes),
                        Err(_) => return None,
                    }
                    (entry, title)
                }
            };
            if entry == DescriptorEntry::NULL {
                continue;
            }
            let gpu = GpuRange::new(entry.gpu_va, entry.metadata & 0xffff_ffff)?;
            // A stale or untracked title window cannot prove disjointness.
            let title = title?;
            if title.end - title.start < gpu.end - gpu.start {
                return None;
            }
            ranges.push(IndirectMemoryRange { gpu, title: Some(title) });
        }
        Some(ranges)
    }

    /// Whether Metal range `gpu` is the sole GPU name of the title bytes
    /// `title` it holds ([`RtResolveExact`] write sets): the bytes are
    /// private title memory (a registered non-remappable reservation, which
    /// no section view can map at another title address) and a stable
    /// wrapper cached over them puts them at `gpu`. A stable-wrapper hit
    /// alone is not enough: over an unregistered high-address `Direct`
    /// range two views of one writable section each get their own wrapper,
    /// disjoint under both names (Astra P1).
    /// `VICTORY_METAL_COMPUTE_ENCODE_V2`: once per pair per compute encoder.
    pub(super) fn sole_gpu_name(&self, gpu: GpuRange, title: GpuRange) -> bool {
        super::metal_compute_encode_v2::sole_name([gpu.start, gpu.end, title.start, title.end], || {
            let len = title.end - title.start;
            super::title_memory::title_memory_private(title.start, len)
                && self.chunks().stable_names(title.start, len, gpu.start) == Some(true)
        })
    }

    /// `list` ([`write_list`]): a dispatch whose store operands are unknown
    /// takes the exact collector's write list under it
    /// ([`super::metal_submit_plan::resolve_write_set`]). `prove_backing`
    /// (`classes` rule): store operands not proven sole GPU names are
    /// unknown writers ([`prove_store_backing`]).
    fn compute_batch_accesses(
        &self, ops: &[&MetalOp], grids: &[DispatchGrid], windows: &super::metal_const_window::Entries, list: WriteList,
        prove_backing: bool,
    ) -> Vec<ComputeBatchAccess> {
        let mut accesses = Vec::with_capacity(grids.len());
        let mut boundary = false;
        let mut rt_memo = super::metal_rt_writes_memo::begin(list);
        for &op in ops {
            let MetalOp::Compute(cmd) = op else {
                boundary = true;
                continue;
            };
            let grid = grids[accesses.len()];
            if grid == DispatchGrid::Dropped {
                accesses.push(ComputeBatchAccess { writes: Some(Vec::new()), boundary_before: std::mem::take(&mut boundary), ..Default::default() });
                continue;
            }
            let args = match &cmd.grid {
                ComputeGrid::Indirect(args) => args.dispatch_ranges(),
                ComputeGrid::Direct(_) => None,
            };
            let unknown_args = grid == DispatchGrid::Indirect && args.is_none();
            let stores = prove_store_backing(self.compute_indirect_writes(cmd), prove_backing, |gpu, title| self.sole_gpu_name(gpu, title));
            // Static store operands with `1`: proven or not, checked against
            // the collector's lists by `compute_indirect_batches` (Astra P1).
            let unproven_backing = list.applies() && stores.as_ref().is_some_and(|stores| {
                stores.iter().any(|write| !write.title.is_some_and(|title| self.sole_gpu_name(write.gpu, title)))
            });
            // A helper or a dispatch whose arguments are not named ends the
            // batch whatever it stores: no collect.
            let cuts = cmd.ambient.is_some() || unknown_args;
            let (writes, listed) = batch_writes(stores, list, cuts, || cmd.shader.is_ray_resolve(), || {
                if matches!(list, WriteList::Ray(mode) if mode != RtResolveExact::On) {
                    // `shadow`: telemetry only. No probe unless its line can
                    // be logged (asked under the line's own tracing target),
                    // and the fence alone, no write list.
                    if metal_ccs_hazards::rt_resolve_log_enabled() {
                        let access = metal_ccs_hazards::collect_writes(self, cmd, windows);
                        metal_ccs_hazards::note_rt_resolve(&access, Some(access.write_fence().unwrap_or(metal_ccs_hazards::WriteFence::Shadow)));
                    }
                    return None;
                }
                // `VICTORY_METAL_RT_WRITES_MEMO`: one collect per distinct key.
                if let Some(memo) = rt_memo.as_mut() {
                    return memo.listed(self, cmd, windows, |access, writes| {
                        indirect_batch_v2::note_listed(list, writes.as_ref().err().copied(), |fence| metal_ccs_hazards::note_rt_resolve(access, fence));
                        writes.ok()
                    });
                }
                let access = metal_ccs_hazards::collect_writes(self, cmd, windows);
                // Each write's Metal address must be the sole GPU name of its
                // bytes ([`Self::sole_gpu_name`]); a guest snapshot, a pool or
                // pin buffer, an unregistered `Direct` range or no wrapper
                // found is not proven (Astra P1).
                let writes = access.listed(|gpu, title| self.sole_gpu_name(gpu, title));
                indirect_batch_v2::note_listed(list, writes.as_ref().err().copied(), |fence| metal_ccs_hazards::note_rt_resolve(&access, fence));
                writes.ok()
            });
            accesses.push(ComputeBatchAccess {
                args,
                writes,
                exact: listed,
                unproven_backing,
                boundary_before: std::mem::take(&mut boundary) || unknown_args,
                boundary_after: cmd.ambient.is_some() || unknown_args,
            });
        }
        encode_phases::batch_dispatches(list, accesses.len());
        accesses
    }

    /// Clamps a sync-rule hoisted segment `start..start + raw` before any
    /// indirect draw at `k >= check_from` whose args/count buffer overlaps an
    /// earlier buffer-writing draw's UAV in the same unbarriered span.
    fn clamp_hoisted_segment(
        &self,
        ops: &[&MetalOp],
        start: usize,
        raw: usize,
        check_from: usize,
        cur_frame: u64,
        guard: &mut IndirectOverlapGuard,
    ) -> usize {
        if start + raw <= check_from {
            return raw;
        }
        let _guard_timer = IndirectGuardTimer::start();
        guard.clear();
        let mut has_writer = false;
        let mut collected_until = start;
        for (offset, op) in ops[start..start + raw].iter().enumerate() {
            let k = start + offset;
            match op {
                MetalOp::UavBarrier(_) => {
                    guard.clear();
                    has_writer = false;
                    collected_until = k + 1;
                }
                MetalOp::Draw(d) => {
                    if k >= check_from && has_writer && d.call.reads_indirect_args() {
                        while collected_until < k {
                            if let MetalOp::Draw(prev) = ops[collected_until] {
                                self.collect_draw_buffer_uav_ranges(prev, guard);
                            }
                            collected_until += 1;
                        }
                        let (args_range, count_range) = d.call.indirect_arg_ranges();
                        if guard.overlaps_indirect(args_range, count_range) {
                            let count = INDIRECT_SAME_PASS_OVERLAP.fetch_add(1, Ordering::Relaxed) + 1;
                            if count <= 8 || count.is_power_of_two() {
                                tracing::warn!(
                                    frame = cur_frame,
                                    overlaps = count,
                                    op = k,
                                    consumer = %d.pso.primary_shader.hash,
                                    "Metal hoisted indirect draw overlaps earlier buffer UAV"
                                );
                            }
                            return offset;
                        }
                    }
                    if draw_may_write_buffer(d) {
                        has_writer = true;
                    }
                }
                _ => {}
            }
        }
        raw
    }

    /// Orders an encoder that reads indirect arguments after the earlier
    /// encoders of `cb`: a shader may have written them through a GPU address.
    fn order_indirect(&self, passes: &mut PassBatch<'_, '_>) -> victory_metal::Result<()> {
        if passes.command_buffer().encoder_count() != 0 {
            let order = memory_order(&self.device)
                .ok_or(victory_metal::Error("Metal indirect ordering event unavailable".into()))?;
            order.batch_barrier(passes);
        }
        Ok(())
    }

    /// `VICTORY_METAL_FGRAPH_PROBE_SYNC=args`: before encoding an indirect
    /// argument/count consumer on the direct CB, flush queued passes and wait
    /// on the specific side CB (if any) that may have written those buffers.
    fn sync_probe_for_indirect_args(&self, passes: &mut PassBatch<'_, '_>) -> bool {
        if !fgraph_probe::sync_args_active() || fgraph_probe::in_side() || !fgraph_probe::needs_args_sync() {
            return true;
        }
        let ok = passes.flush() == 0;
        fgraph_probe::sync_direct_for_args(passes.command_buffer());
        ok
    }

    /// Translates the arguments of a render pass's indirect draws in a
    /// compute encoder before the pass.
    fn encode_indirect<'a>(
        &self,
        passes: &mut PassBatch<'_, '_>,
        translator: &OnceLock<victory_metal::Result<IndirectTranslator>>,
        arena: &mut IndirectSubmission<'_>,
        clamps: &mut Option<ClampCounter>,
        sources: impl Iterator<Item = Option<IndirectSource<'a>>>,
    ) -> victory_metal::Result<Vec<Option<IndirectBatch<'a>>>> {
        let (translator, batches) = self.prepare_indirect(translator, arena, clamps, sources)?;
        if batches.iter().all(Option::is_none) {
            return Ok(batches);
        }
        let counter = clamps.as_ref().expect("prepared with the translations");
        let plan = translator.plan_site(&batches);
        let mut steps = Vec::new();
        let stats = translator.append_site(&batches, &plan, counter, &mut steps);
        frame_profile::note_indirect(&stats);
        if !self.sync_probe_for_indirect_args(passes) {
            return Err(victory_metal::Error("indirect probe sync flush failed".into()));
        }
        let cb = passes.command_buffer();
        self.order_indirect(passes)?;
        let mark = gpu_profile::mark(cb);
        // SAFETY: finish_last consumes the records while the translator,
        // counter, source buffers and prepared batches above are all live.
        unsafe { passes.compute_with_live_objects(&steps, true, gpu_fault_info().then_some("indirect argument translation")) };
        if !passes.finish_last() { return Err(victory_metal::Error("indirect translation encoder refused".into())); }
        encoder_break(EncoderBreak::Reason(Split::IndirectTranslate), 1);
        if dispatch_census::enabled() {
            let barriers = steps.iter().filter(|step| matches!(step, Compute::Barrier)).count() as u64;
            dispatch_census::record(|census| census.helper_encoder(dispatch_census::Helper::IndirectArgs, native_dispatches(&steps), barriers));
        }
        gpu_profile::note(cb, mark, if stats.batched_runs != 0 { EncoderClass::TranslateBatch } else { EncoderClass::Translate });
        frame_profile::note_translation(cb);
        Ok(batches)
    }

    /// A copy Metal's blit refuses ([`gpu_copy`]): a compute byte copy, through
    /// scratch from `arena` when the title ranges overlap (the two windows may
    /// be different wrappers of the same pages). Ordered as the buffer blits
    /// are: shaders reach these bytes by address, past Metal's hazard tracking.
    fn encode_byte_copy(
        &self,
        passes: &mut PassBatch<'_, '_>,
        arena: &mut IndirectSubmission<'_>,
        (src, src_offset): (&Buffer, u64),
        (dst, dst_offset): (&Buffer, u64),
        len: u64,
        ranges: &CopyRanges,
    ) -> bool {
        use crate::queue::{DeferCount, count_deferred};
        let Some(copier) = byte_copier(&self.device) else { return false };
        let overlap = ranges.src.0 < ranges.dst.1 && ranges.dst.0 < ranges.src.1;
        let scratch = if overlap {
            match arena.scratch(len, completed_submission, |bytes| self.device.private_buffer(bytes)) {
                Ok(scratch) => Some(scratch),
                Err(error) => {
                    tracing::warn!(%error, len, "Metal byte copy scratch unavailable");
                    count_deferred(DeferCount::ByteCopyEncodeFailed);
                    return false;
                }
            }
        } else {
            None
        };
        let Some(plan) = victory_metal::byte_copy::Plan::new(src_offset, dst_offset, len, scratch.as_ref().map(|&(_, at)| at)) else {
            count_deferred(DeferCount::ByteCopyTooLong);
            return false;
        };
        let mut steps = Vec::new();
        if !copier.append_steps(&plan, src, dst, scratch.as_ref().map(|(buffer, _)| &**buffer), &mut steps) {
            count_deferred(DeferCount::ByteCopyEncodeFailed);
            return false;
        }
        let order = memory_order(&self.device).expect("Metal memory ordering event");
        order.batch_barrier(passes);
        let cb = passes.command_buffer();
        let mark = gpu_profile::mark(cb);
        // SAFETY: finish_last consumes the records while the pipeline (static),
        // the op's windows and the scratch buffer (held by the arena and here)
        // are live.
        unsafe { passes.compute_with_live_objects(&steps, false, gpu_fault_info().then_some("byte copy")) };
        let encoded = passes.finish_last();
        if encoded {
            // A compute encoder: `note_copy` labels blits only.
            gpu_profile::note(cb, mark, EncoderClass::ByteCopy);
            encoder_break(EncoderBreak::Helper(OpTag::CopyBuffer), 1);
            count_deferred(DeferCount::GpuByteCopy);
            if overlap { count_deferred(DeferCount::GpuByteCopyScratch); }
        } else {
            count_deferred(DeferCount::ByteCopyEncodeFailed);
        }
        order.batch_barrier(passes);
        encoded
    }
}

fn complete_native() {
    loop {
        let (buffer, native, writeback, readbacks, origin, boundary, probe_side) = {
            let flights = FLIGHTS.lock();
            let mut flights = FLIGHTS.changed.wait_while(flights, |flights| flights.pending.is_empty())
                .unwrap_or_else(|e| e.into_inner());
            match flights.pending.front_mut().expect("a pending Metal buffer") {
                Completion::Native(flight) => (Arc::clone(&flight.buffer), true, flight.writeback.take(), std::mem::take(&mut flight.readbacks),
                    (flight.serial, flight.recording_frame), flight.boundary.map(|boundary| (boundary, flight.lane)), std::mem::take(&mut flight.probe_side)),
                Completion::Upload { buffer, .. } => (Arc::clone(buffer), false, None, Vec::new(), (0, 0), None, Vec::new()),
            }
        };
        let events = crate::queue::submit_events_enabled();
        let mut returned = None;
        // `VICTORY_METAL_FGRAPH_PROBE`: the serial completes after the side
        // buffers committed with it, so whatever is kept or freed by serial
        // (staging, retirements, title releases) outlives its passes. The
        // side buffers first: the direct one may wait on the GPU for a value
        // a failed side buffer never signals.
        for (side, value) in probe_side {
            let result = match super::metal::backend() {
                Some(backend) => backend.wait_for_gpu(&side, "frame graph probe side buffer"),
                None => side.wait(),
            };
            if let Err(error) = result {
                tracing::warn!(serial = origin.0, value, %error, "Metal frame graph probe: side buffer failed on GPU");
                direct_indirect::note_drop(direct_indirect::DropSite::Gpu);
                fgraph_probe::recover(value);
            } else {
                use victory_metal::sys::{MTLCommandBuffer_property, WMTCommandBufferProperty as Property};
                // SAFETY: `side` is a retained MTLCommandBuffer this thread holds, and it
                // completed: both properties read fixed timestamps (ns of the host clock).
                let (start_ns, end_ns) = unsafe {
                    (MTLCommandBuffer_property(side.handle(), Property::WMTCommandBufferPropertyGPUStartTime),
                        MTLCommandBuffer_property(side.handle(), Property::WMTCommandBufferPropertyGPUEndTime))
                };
                fgraph_probe::note_side_gpu_ns(start_ns, end_ns);
            }
        }
        let result = if native && let Some(backend) = super::metal::backend() {
            let result = backend.wait_for_gpu(&buffer, "native submission");
            returned = frame_profile::enabled().then(Instant::now);
            let done = SUBMITTED.fetch_add(1, Ordering::AcqRel) + 1;
            // Stable wrappers never retire: with events, skip the lock too.
            if !events {
                backend.chunks.lock().unwrap_or_else(|e| e.into_inner()).retire(done);
            }
            result
        } else {
            let result = buffer.wait();
            if let Err(ref error) = result && let Some(backend) = super::metal::backend() {
                backend.note_gpu_error("texture upload", error);
            }
            result
        };
        let profiled = native && buffer.has_gpu_profile();
        if native && result.is_ok() {
            gpu_profile::completed(&buffer, origin.0, origin.1);
        }
        if result.is_ok() && crate::ab::active() && !profiled
            && let Some((start_ns, end_ns)) = buffer.gpu_time_ns()
        {
            crate::ab::note_gpu_span(start_ns, end_ns);
        }
        if result.is_ok() && let Some(writeback) = writeback {
            // SAFETY: the GPU finished the readback. Keep the flight in the FIFO
            // until the guest bytes are published so signal_after still queues behind it.
            unsafe { writeback.publish() };
        }
        if result.is_ok() {
            for readback in &readbacks {
                // SAFETY: this command buffer's readback blits completed.
                unsafe { readback.publish() };
            }
        }
        // A failed producer may never signal its final event. Unblock only
        // the chain boundary of this completed flight, from a Metal call
        // made without the flights lock: a stalled driver never holds a
        // bounded waiter (`wait_submission_bounded`) on the lock.
        if result.is_err() {
            // What the failed buffer would have written, indirect arguments among it, may be unwritten.
            direct_indirect::note_drop(direct_indirect::DropSite::Gpu);
        }
        if native && result.is_err()
            && let Some((boundary, lane)) = boundary
            && let Some(backend) = super::metal::BACKEND.get().and_then(Option::as_ref)
            && let Some(order) = lane_order(lane)
            && !buffer.recording_failed()
        {
            recover_gpu_boundary(&backend.device, &order.event, boundary);
        }
        drop(buffer);
        if native {
            run_taken_cpu_writes(origin.0);
        }
        let mut copied = Vec::new();
        let mut flights = FLIGHTS.lock();
        match flights.pending.pop_front().expect("a pending Metal buffer") {
            Completion::Native(mut flight) => {
                if let Err(ref error) = result {
                    tracing::warn!(serial = flight.serial, recording_frame = flight.recording_frame,
                        boundary = ?flight.boundary, %error, "Metal native submission failed on GPU");
                    if flight.framegen.is_some() {
                        FRAMEGEN_FAILED.store(flight.serial, Ordering::Release);
                    }
                } else if flight.framegen.as_ref().is_some_and(|generated| generated.shown) {
                    FRAMEGEN_PRESENTS.fetch_add(1, Ordering::Relaxed);
                    frame_profile::count(FrameCounter::FramegenPresents, 1);
                }
                if let Some(boundary) = flight.boundary
                    && let Some(order) = lane_order(flight.lane)
                {
                    order.completed_boundary.fetch_max(boundary, Ordering::Release);
                    if let Some(probe) = order.probe.as_ref() {
                        probe.complete(boundary, result.is_ok());
                    }
                }
                let mut particle = (0, 0, 0);
                if let Some(mut counter) = flight.clamps.take() {
                    let mut empty_heads = Vec::new();
                    // SAFETY: the GPU has finished with this command buffer.
                    unsafe { counter.take_head_empty(&mut empty_heads) };
                    // SAFETY: the GPU has finished with this command buffer.
                    let counts = unsafe { counter.take() };
                    if result.is_ok() {
                        if !empty_heads.is_empty() {
                            super::metal_barrier_access::note_empty_heads(flight.recording_frame, &empty_heads);
                        }
                        direct_indirect::note_bounded(counts.direct_bounded);
                        for (what, n) in [
                            (FrameCounter::IndirectMeshRecords, counts.mesh_records),
                            (FrameCounter::IndirectMeshGroups, counts.mesh_groups),
                            (FrameCounter::IndirectDispatchGroups, counts.dispatch_groups),
                            (FrameCounter::IndirectDrawRecords, counts.draw_records),
                            (FrameCounter::IndirectDrawInstances, counts.draw_instances),
                            (FrameCounter::IndirectDispatchRecords, counts.dispatch_records),
                            (FrameCounter::IndirectDispatchEmpty, counts.dispatch_empty),
                            (FrameCounter::RtResolveRecords, counts.resolve_records),
                            (FrameCounter::RtResolveEmpty, counts.resolve_empty),
                            (FrameCounter::RtResolveGroups, counts.resolve_groups),
                            (FrameCounter::RtResolveClamped, counts.resolve_clamped),
                            (FrameCounter::IndirectMeshZeroAxis, counts.mesh_zero_axis),
                            (FrameCounter::IndirectMesh3d, counts.mesh_3d),
                            (FrameCounter::IndirectInstMax, counts.draw_instances_max),
                            (FrameCounter::IndirectVertsInstMax, counts.draw_drawn_max),
                            (FrameCounter::IndirectInstDropped, counts.draw_dropped),
                        ] {
                            frame_profile::count(what, u64::from(n));
                        }
                        particle = (counts.particle_records, counts.particle_empty, counts.particle_groups);
                    }
                    let records = counts.clamped;
                    if result.is_ok() && records != 0 {
                        let previous = flights.clamped_records;
                        flights.clamped_records += u64::from(records);
                        let total = flights.clamped_records;
                        if previous == 0 || total.ilog2() > previous.ilog2() {
                            tracing::warn!(serial = flight.serial, records, total, "Metal indirect grids clamped");
                        }
                    }
                    flights.clamp_pool.push(counter);
                }
                // Every success, records or not, so a later frame closes the open one.
                if result.is_ok() {
                    metal_particle_probe::note(flight.recording_frame, particle.0, particle.1, particle.2);
                }
                let (skips, after) = complete_cpu_writes(&mut flight, &mut copied);
                for (_, _, signal) in flight.signals.drain(..) {
                    signal.complete();
                }
                COMPLETED.store(flight.serial, Ordering::Release);
                FLIGHTS.changed.notify_all();
                drop(flights);
                super::metal_depth_uav_scope::note_flight_completed(flight.serial);
                // The writes are in memory; the GPU-side event is a Metal call.
                if let Some(after) = after {
                    after.event.signal(flight.serial);
                }
                for (dst, len) in copied {
                    cpu_copy_written(dst, len);
                }
                crate::queue::note_cpu_skips(skips);
                // A flight that failed or was never committed copied nothing.
                if result.is_err() && super::metal_invalid_writes::enabled() {
                    lose_gpu_copied(flight.serial);
                } else {
                    mark_gpu_copied(flight.serial);
                }
                // With events the submit thread runs while this one releases
                // the flight's command buffer and drawable.
                if events {
                    crate::queue::wake_metal_queues_completed(returned);
                    drop(flight);
                } else {
                    drop(flight);
                    crate::queue::wake_metal_queues_completed(returned);
                }
            }
            Completion::Upload { buffer, batch, budgeted } => {
                drop(flights);
                drop(buffer);
                // A failed upload may never signal what compute-lane buffers wait for.
                if let Some((event, value)) = async_queue::upload_completed(result.is_ok())
                    && let Some(backend) = super::metal::backend()
                {
                    recover_gpu_boundary(&backend.device, event, value);
                }
                batch.retire(result);
                let mut flights = FLIGHTS.lock();
                if budgeted {
                    flights.upload_budget.retire_oldest();
                }
                UPLOAD_SPACE_CHANGED.notify_all();
                FLIGHTS.changed.notify_all();
            }
        }
        if super::metal_shutdown::device_lost() {
            // Flights left behind never complete here: release their waiters.
            if let Some(after) = CPU_WRITES.get().and_then(Option::as_ref) {
                after.event.signal(u64::MAX);
            }
            return;
        }
    }
}

/// Native dispatch commands among `steps`.
fn native_dispatches(steps: &[Compute<'_>]) -> u64 {
    steps.iter().filter(|step| matches!(step, Compute::Dispatch { .. } | Compute::DispatchIndirect { .. })).count() as u64
}

/// Whether the guest queue puts a UAV barrier between the command lists of
/// one execute ([`ConcurrentCsConfig::list_boundary_barriers`]).
pub(crate) fn cs_list_boundary_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| ConcurrentCsConfig::get().list_boundary_barriers())
}

/// Whether a compute encoder that `cmd` heads may be concurrent: only a run
/// of title compute that holds one needs list boundary barriers.
pub(crate) fn cs_may_head_concurrent(cmd: &MetalCmd) -> bool {
    // `VICTORY_METAL_RT_RESOLVE_SCOPE=chain`: a ray-resolve dispatch's run may be taken by its scope.
    super::metal_rt_resolve_scope::may_head_concurrent_env(ConcurrentCsConfig::get().takes(&cmd.shader.hash), || cmd.shader.is_ray_resolve())
}

pub(crate) fn cs_particle_batch_transition() -> bool {
    metal_ccs_hazards::particle_batch_transition()
}

/// Counts the list boundary barriers of one execute in this frame's profile.
pub(crate) fn note_cs_list_boundary_barriers(barriers: u64) {
    frame_profile::count(FrameCounter::CsListBoundaryBarriers, barriers);
}

/// One native dispatch of a hazard-ordered encoder
/// (`VICTORY_METAL_PARTICLE_CONCURRENT`): a barrier goes before it, into
/// `steps` (`None` in shadow), when it conflicts with its wave. `tally`
/// counts it for the encoder's head (`[vm-ccs-hazards] heads`). `repeat`:
/// a later native record of the same title dispatch as the one before;
/// `shader` its hash, which `[vm-ccs-conflict]` names; `indirect` is the
/// title dispatch kind, independent of where its arguments were translated.
fn hazard_dispatch(
    steps: Option<&mut Vec<Compute<'_>>>,
    wave: &mut HazardWave,
    access: &DispatchAccess,
    tally: &mut EncoderHazards,
    repeat: bool,
    shader: &str,
    indirect: bool,
) -> WaveDecision {
    frame_profile::count(FrameCounter::CcsHazardDispatches, 1);
    frame_profile::count(FrameCounter::CcsHazardUnknown, u64::from(access.unknown()));
    // Why the unknown ones are: `[vm-ccs-hazards]`.
    metal_ccs_hazards::note_planned(access);
    let census_wave = steps.as_ref().and_then(|_| deps_census::wave_textures(wave));
    let (decision, conflict) = wave.decide_record(access, shader, indirect, repeat, metal_ccs_hazards::conflicts_logged().then(|| ShaderTag::of(shader)));
    // A dry plan's left-out ray-resolve barrier is `rt_resolve_batch_shadow`
    // alone (W12-104b P2-2), never the live `rt_resolve_batch_elided`.
    if steps.is_some() { tally.note(access, decision) } else { tally.note_dry(access, decision) }
    if tally.blame_on {
        tally.blame(access, shader);
    }
    // Every program of the encoder by head: `[vm-ccs-members]`.
    if metal_ccs_hazards::members::enabled() {
        metal_ccs_hazards::members::note(shader, access.unknown(), access.why());
    }
    match decision {
        WaveDecision::First => {}
        WaveDecision::Concurrent | WaveDecision::RtResolveBatchElided => frame_profile::count(FrameCounter::CcsHazardConcurrent, 1),
        WaveDecision::ParticleBatchElided => {
            frame_profile::count(FrameCounter::CcsHazardConcurrent, 1);
            if steps.is_some() { frame_profile::count(FrameCounter::ParticleBatchElided, 1); }
        }
        WaveDecision::Barrier => {
            let is_live = steps.is_some();
            if let Some(steps) = steps {
                // `VICTORY_METAL_NARROW_CS_BARRIER=1`: buffers alone for a buffer conflict.
                steps.push(if wave.barrier_buffers_only() { Compute::BufferBarrier } else { Compute::Barrier });
            }
            frame_profile::count(FrameCounter::CcsHazardBarriers, 1);
            // Why: `[vm-ccs-conflicts]`.
            if let Some(conflict) = &conflict {
                metal_ccs_hazards::note_conflict(conflict, repeat);
                if is_live {
                    deps_census::note_compute_hop(conflict, census_wave.as_deref(), access);
                }
            }
            // Every pair behind it: `[vm-ccs-conflict-all]`.
            wave.note_all(repeat, recording_frame());
        }
    }
    decision
}

/// `VICTORY_METAL_DIRECT_INDIRECT_COMPUTE`: the route of each of an
/// encoder's dispatches (none with the switch off) and the gate events it
/// saw; the translations of eligible ones `1` translates are tagged
/// (`IndirectBatch::tag_direct`), under `shadow` too. `light_traced`: light tracing captures
/// the encoder's translated records.
fn direct_indirect_routes(
    cmds: &[&MetalCmd], translated: &mut [Option<IndirectBatch<'_>>], plan: &[ComputeStep], concurrent: bool,
    concurrent_mode: Option<ConcurrentCs>, batch_plans: Option<&[(std::ops::Range<usize>, victory_metal::indirect::IndirectSitePlan)]>,
    frame: u64, light_traced: bool,
) -> (Vec<direct_indirect::Route>, direct_indirect::Epoch) {
    let mode = direct_indirect::mode();
    if mode == direct_indirect::Mode::Off {
        return (Vec::new(), direct_indirect::Epoch::default());
    }
    // `shadow` keeps the gate too, so it counts what `1` would.
    let (gate, epoch) = direct_indirect::plan(frame);
    let fencing = match concurrent_mode {
        _ if !concurrent => direct_indirect::Fencing::Serial,
        Some(ConcurrentCs::EveryDispatch) => direct_indirect::Fencing::EveryDispatch,
        _ => direct_indirect::Fencing::Concurrent,
    };
    let observed = direct_indirect::observed(light_traced, frame_profile::enabled(), metal_particle_probe::enabled());
    let routes = direct_indirect::routes(mode, plan, cmds.len(), fencing, gate, |n| {
        let ComputeGrid::Indirect(args) = &cmds[n].grid else { return None };
        Some(direct_indirect::Facts {
            max_count: args.max_count, counted: args.count.is_some(), stride: args.stride, offset: args.offset,
            buffer_len: args.buffer.len, gpu_address: args.buffer.gpu_address,
            translated: translated.get(n).is_some_and(Option::is_some),
            batch_head: batch_plans.is_some_and(|plans| plans.iter().any(|(range, _)| range.start == n)),
            ambient: cmds[n].ambient.is_some(), observed, hazard_ordered: concurrent_mode == Some(ConcurrentCs::Hazards),
            stale: args.stale,
        })
    });
    for (route, batch) in routes.iter().zip(translated.iter_mut()) {
        if *route == direct_indirect::Route::Tag && let Some(batch) = batch {
            batch.tag_direct();
        }
    }
    (routes, epoch)
}

/// The plan of one compute encoder over title `ops` (from op index `start`;
/// `grids` one per dispatch, `dispatches` of them): title barriers and skin
/// fills (and value writes and buffer copies kept in the encoder) keep
/// their places among the dispatches.
fn fill_title_pass_plan(
    ops: &[&MetalOp], start: usize, dispatches: usize, grids: &[DispatchGrid],
    concurrent: bool, fence_helpers: bool, plan: &mut Vec<ComputeStep>,
) {
    if dispatches == ops.len() {
        fill_compute_pass_plan(grids.iter().copied(), concurrent, fence_helpers, plan);
    } else {
        let mut dispatch_grids = grids.iter().copied();
        let pass_grids = ops.iter().enumerate().map(|(offset, op)| match op {
            MetalOp::SkinFill(_) => DispatchGrid::SkinFill(start + offset),
            MetalOp::UavBarrier(_) => DispatchGrid::Barrier,
            MetalOp::WriteBuffer { .. } | MetalOp::CopyBuffer { .. } => DispatchGrid::WriteBuffer(start + offset),
            MetalOp::Compute(_) => dispatch_grids.next().expect("a grid per dispatch"),
            _ => unreachable!("unplanned compute op"),
        });
        fill_compute_pass_plan(pass_grids, concurrent, fence_helpers, plan);
    }
}

fn compute_command_kind(step: &Compute<'_>) -> ComputeCommandKind {
    match step {
        Compute::Dispatch { .. } | Compute::DispatchIndirect { .. } => ComputeCommandKind::Dispatch,
        Compute::Barrier | Compute::BufferBarrier => ComputeCommandKind::Barrier,
        _ => ComputeCommandKind::Binding,
    }
}

impl MetalBackend {
    /// The rectangle clear and resolve pipelines: the library and common
    /// formats are built once, by the warm-up thread the backend starts or
    /// by the first caller (others wait for it).
    pub(super) fn clear_resolve(&self) -> victory_metal::Result<&ClearResolve> {
        self.clear_resolve
            .get_or_init(|| {
                let start = Instant::now();
                let _pool = victory_metal::Pool::new();
                let made = ClearResolve::new(&self.device);
                match &made {
                    Ok(pipelines) => {
                        let failed = pipelines.warm();
                        for error in failed.iter().take(4) {
                            tracing::warn!(%error, "Metal ClearResolve warm-up pipeline failed");
                        }
                        tracing::info!(
                            pipelines = pipelines.compiled(), failed = failed.len(),
                            ms = start.elapsed().as_millis() as u64,
                            "Metal ClearResolve library and common pipelines compiled"
                        );
                    }
                    Err(error) => tracing::warn!(%error, "Metal ClearResolve library failed to compile"),
                }
                made
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Builds the pipelines the clears and resolves of `ops` need that the
    /// warm-up did not, before the native lock: Metal compiles take tens of
    /// milliseconds, and presentation waits on that lock.
    fn prepare_clear_resolve(&self, ops: &[&MetalOp]) {
        if !ops.iter().any(|op| matches!(op, MetalOp::ClearRects { .. } | MetalOp::Resolve { .. })) {
            return;
        }
        let Ok(pipelines) = self.clear_resolve() else { return };
        let (before, start) = (pipelines.compiled(), Instant::now());
        for &op in ops {
            // A failure here is reported when the op is encoded.
            let _ = match op {
                MetalOp::ClearRects { target, value, .. } => pipelines.prepare_clear(
                    target.attachment_pixel().0,
                    target.texture.desc.sample_count.max(1) as u8,
                    *value,
                ),
                MetalOp::Resolve { plan, .. } => pipelines.prepare_resolve(plan),
                _ => continue,
            };
        }
        let compiled = pipelines.compiled() - before;
        if compiled != 0 {
            tracing::info!(
                compiled, ms = start.elapsed().as_millis() as u64,
                "Metal ClearResolve pipelines compiled for a new format (outside the native lock)"
            );
        }
    }

    /// Encodes with the clear and resolve pipelines under the native lock;
    /// a pipeline [`Self::prepare_clear_resolve`] missed compiles here, and
    /// is reported.
    fn with_clear_resolve(
        &self,
        encode: impl FnOnce(&ClearResolve) -> victory_metal::Result<()>,
    ) -> victory_metal::Result<()> {
        let pipelines = self.clear_resolve()?;
        let (before, start) = (pipelines.compiled(), Instant::now());
        let result = encode(pipelines);
        let compiled = pipelines.compiled() - before;
        if compiled != 0 {
            tracing::warn!(
                compiled, ms = start.elapsed().as_millis() as u64,
                "Metal ClearResolve pipeline compiled under the native lock"
            );
        }
        result
    }

    /// Runs a chronological stream of compute, render, clear, and copy ops on Metal.
    pub(crate) fn submit_ops(&self, ops: &[MetalOp]) -> Option<u64> {
        self.submit_ops_prepared(&ops.iter().collect::<Vec<_>>(), None)
    }

    /// [`Self::submit_ops`] for a queued list's segment, with the cell its
    /// ordinary slots' descriptions may be in (`VICTORY_METAL_PREPARE_ORDINARY`).
    pub(crate) fn submit_ops_prepared(&self, ops: &[&MetalOp],
        prepared: Option<&super::metal_refresh_ahead::Prepared>) -> Option<u64> {
        self.submit_ops_listed(ops, prepared, &[])
    }

    /// [`Self::submit_ops_prepared`] for ops from several command lists of
    /// one execute: `list_starts`, ascending, are the indices in `ops` that
    /// open a later list (the shadow planner's list boundaries,
    /// `metal_submit_plan::dispatches_after_list_start`).
    pub(crate) fn submit_ops_listed(&self, ops: &[&MetalOp],
        prepared: Option<&super::metal_refresh_ahead::Prepared>, list_starts: &[usize]) -> Option<u64> {
        self.submit_ops_listed_with_deps(ops, prepared, list_starts, &[])
    }

    pub(crate) fn submit_ops_listed_with_deps(&self, ops: &[&MetalOp],
        prepared: Option<&super::metal_refresh_ahead::Prepared>, list_starts: &[usize],
        deps_barriers: &[super::metal_deps_census::BarrierEvent]) -> Option<u64> {
        let mut deps_barrier_cursor = 0usize;
        if ops.is_empty() || super::metal_shutdown::requested() {
            return None;
        }
        // Taken before the plans below rewrite `ops`: they keep dispatches
        // in order. Only a dry pass reads them (Astra P1, P3).
        let list_splits = if !list_starts.is_empty()
            && super::metal_submit_plan::dry_list_splits_on(ConcurrentCsConfig::get(), frame_profile::enabled())
        {
            super::metal_submit_plan::dispatches_after_list_start(ops.iter().map(|op| matches!(op, MetalOp::Compute(_))), list_starts)
        } else { Vec::new() };
        let _frame_profile = frame_profile::scope(FrameStage::SyncHeap);
        {
            // Pipelines compiled outside the native lock are a pipeline lookup.
            let _stage = frame_profile::nested(FrameStage::PsoLookup);
            self.prepare_clear_resolve(ops);
            super::metal_barrier_access::shadow_gpu::build_pipeline(&self.device);
        }
        let profile_start = profile_clock();
        let setup = frame_profile::nested(FrameStage::SubmitSetup);
        // The state, open command buffer included, is this thread's until
        // the submission ends (F-B2).
        let mut state = {
            let _stage = frame_profile::nested(FrameStage::NativeLockWait);
            NATIVE.take()
        };
        let native = &mut *state;
        let coalesce = open_cb_enabled();
        // The boundary's reclaim below runs only with no open buffer: commit
        // it when it is due, or when that reclaim has work.
        if native.open.as_ref().is_some_and(|open| should_flush_open(false, open.cb.encoder_count(), open.started.elapsed()))
            || (native.open.is_some() && (self.boundary_reclaim_wanted()
                || (!crate::queue::async_metal_submit() && self.retirement_pending())))
        {
            let _forced = forced_by(ForcedBy::Reclaim);
            let _census = plan_scratch::lap(FrameCounter::PlanCensusFlushOpenNs);
            native.flush_open(self);
        }
        let slot = native.slot;
        let ambient = &mut native.ambient;
        let mut trace = if pass_trace_enabled() {
            Some(native.trace.get_or_insert_with(|| FrameTrace::new(pass_trace().unwrap().clone())))
        } else {
            None
        };
        // Queue CPU-updated glyph atlases and movie planes before draws sample them.
        let cur_frame = CURRENT_FRAME.load(Ordering::Relaxed).saturating_add(1);
        let depth_trace = depth_trace_frame(cur_frame);
        // VICTORY_METAL_DEPTH_SYNC_ELIDE: its census asks every sync's reason, as the trace does.
        let depth_census = super::metal_depth_elide::census(frame_profile::enabled());
        let blit_diet = super::metal_depth_blit_diet::mode();
        let depth_reasons = depth_trace.is_some() || depth_census;
        let mut depth_index_trace = native.depth_index_trace.select(depth_trace);
        let sky_selection = super::metal_fx::sky_probe::selection(cur_frame)
            .and_then(|selection| Some((selection, memory_order(&self.device)?)));
        let sky_probe = &mut native.sky_probe;
        let mut scene_writers = native.scene_writers.select(cur_frame, three_d_frame_count(),
            sky_selection.is_some_and(|(selection, _)| selection.cuts()));
        if let Some(probe) = scene_writers.as_deref_mut() {
            probe.note_scene_work(
                MESH_OK.load(Ordering::Relaxed).saturating_sub(native.present_work.meshes),
                DRAW_OK.load(Ordering::Relaxed).saturating_sub(native.present_work.draws),
            );
        }
        let mut light_trace = native.light_trace.select(cur_frame);
        let mut bink_probe = bink_probe::enabled().then_some(&mut native.bink_probe);
        static LAST_REFRESH_FRAME: AtomicU64 = AtomicU64::new(0);
        let title_refresh = LAST_REFRESH_FRAME.swap(cur_frame, Ordering::Relaxed) != cur_frame;
        // `VICTORY_METAL_ASYNC_CB_KEEP=1`: an open compute-lane buffer that
        // must close, or that an upload of this submission would leave
        // behind (a CPU wait at its commit), closes before the first upload.
        if cb_keep::close_at_start(native.open.as_ref().map(|open| open.lane),
            || title_refresh || cb_keep::may_upload(ops) || !self.recorded_uploads.lock().unwrap_or_else(|e| e.into_inner()).is_empty(),
            || self.boundary_reclaim_wanted() || (!crate::queue::async_metal_submit() && self.retirement_pending()))
        {
            commit_open(&mut native.open, self);
        }
        if title_refresh {
            let _stage = frame_profile::nested(FrameStage::SubmitTextureRefresh);
            self.refresh_title_textures(cur_frame);
        }
        let _pool = {
            let _census = plan_scratch::lap(FrameCounter::PlanCensusPoolNs);
            victory_metal::Pool::new()
        };
        let ring_census = plan_scratch::lap(FrameCounter::PlanCensusRingLockNs);
        let mut ring_guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let mut data_guard = self.data_ring.lock().unwrap_or_else(|e| e.into_inner());
        drop(ring_census);

        // No submission is being encoded under the ring lock.
        // The heap slots these ops name stay through the boundary's eviction;
        // their root and explicit buffers are held by the ops themselves.
        // W12-243 VICTORY_METAL_DEFERRED_ORDINARY_V3: from here to the view
        // heaps this thread takes the heaps lock again and again; the
        // refresh-ahead helper keeps off it meanwhile.
        let slot_sync_intent = super::metal_deferred_ordinary_v3::intent();
        let heap_use_stage = frame_profile::nested(FrameStage::SubmitHeapUse);
        let mut current = heap_use(ops.iter().filter_map(|op| match op {
            MetalOp::Compute(cmd) => cmd.heap.as_deref().map(|heap| (heap, cmd.heap_slots.as_deref())),
            MetalOp::Draw(draw) => draw.heap.as_deref().map(|heap| (heap, draw.heap_slots.as_deref())),
            _ => None,
        }));
        for &op in ops {
            let sampler = match op {
                MetalOp::Compute(cmd) => cmd.sampler_heap.as_deref(),
                MetalOp::Draw(cmd) => cmd.sampler_heap.as_deref(),
                _ => None,
            };
            if let Some(heap) = sampler { current.add(heap.handle(), None); }
        }
        drop(heap_use_stage);
        // An open buffer holds earlier submissions' work, whose wrappers and
        // evicted buffers `current` does not name: the boundary reclaims
        // only with none open. The submit thread reclaims retired work
        // between its items.
        if native.open.is_none() {
            let _stage = frame_profile::nested(FrameStage::SubmitReclaim);
            if !crate::queue::async_metal_submit() {
                self.reclaim_retired();
            }
            self.reclaim_wrapped_at_boundary(&current);
        }
        if super::metal_shutdown::requested() {
            self.clear_persistent_windows();
            return None;
        }
        // Late cross-format recreations a descriptor refresh deferred: the
        // open buffer's producers first, then the copies, outside the heaps lock.
        let late_census = plan_scratch::lap(FrameCounter::PlanCensusLateUpgradesNs);
        self.run_late_upgrades(|| {
            if native.open.is_some() { commit_open(&mut native.open, self); }
        });
        drop(late_census);
        {
            let _stage = frame_profile::nested(FrameStage::SubmitHeapSync);
            let remap = native.open.is_none();
            {
                // `VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE=1`: an upload the
                // slot writes commit closes the open compute buffer first.
                let _lent = LentOpen::lend(&mut native.open);
                self.boundary_slots(&current, ops, remap, &mut native.boundary_scratch, prepared);
            }
            if super::metal_submit_trace::active() {
                super::metal_submit_trace::on_submit(three_d_frame_count() + 1, ops);
            }
            if let Some(switch) = super::metal_direct_pin::take_name_switch() {
                self.close_name_switch(&mut native.open, switch);
            }
        }
        // What the constant windows' slots hold now (empty with them off).
        let window_entries = std::mem::take(&mut native.boundary_scratch.windows);
        // Use each command's exact slots even when a different command in
        // the submission can index the whole heap.
        let sampled_census = plan_scratch::lap(FrameCounter::PlanCensusSampledCpuNs);
        self.refresh_sampled_cpu_textures(cur_frame, || heap_use(ops.iter().filter_map(|op| {
            match op {
                MetalOp::Compute(cmd) => Some((cmd.heap.as_deref()?, Some(cmd.heap_slots.as_deref()?))),
                MetalOp::Draw(cmd) => Some((cmd.heap.as_deref()?, Some(cmd.heap_slots.as_deref()?))),
                _ => None,
            }
        })), || {
            // Older draws sharing the texture must precede the in-place copies.
            if native.open.is_some() { commit_open(&mut native.open, self); }
        });
        drop(sampled_census);
        let refreshed = {
            let _stage = frame_profile::nested(FrameStage::SubmitGuestRebind);
            self.refresh_guest_ops(ops)
        };
        // The depth views and resolver of the submission, from here to the
        // end of its encoding: the merge plan (`2`) resolves the depth access
        // of read-only draws once, and the encoding finds it resolved. Nothing
        // below changes the snapshot, and the resolver only adds parts of it.
        let views_census = plan_scratch::lap(FrameCounter::PlanCensusViewHeapsNs);
        let (depth_heaps, writeback_heaps) = self.view_heaps();
        drop(slot_sync_intent);
        drop(views_census);
        let refreshed_refs = refreshed.as_ref().map(|ops| ops.iter().map(|op| op.as_ref()).collect::<Vec<_>>());
        let planned_ops;
        // Declared before the resolver, which may borrow from it, so it outlives it.
        #[allow(clippy::needless_late_init)]
        let planned_refs;
        // Parts kept across submissions (VICTORY_METAL_PART_CACHE, on by default).
        super::metal_plan_pso_depth_fast::maybe_report();
        let mut depth_resolver = part_cache::Resolution::start(&depth_heaps);
        let mut draw_depth_batch = DepthBatch::default();
        let plan_stage = frame_profile::nested(FrameStage::SubmitOpPlan);
        let writer_exact = indirect_writer_exact();
        let xlate_batch = indirect_xlate_batch();
        let offset_rebind = offset_rebind::enabled();
        let rt_xlate = rt_xlate_batch();
        let batch_v2_mode = indirect_batch_v2::mode();
        let rescued_mode = indirect_batch_v2::rescued_mode();
        let skip_empty = metal_indirect_classes::SkipEmptyIndirect::get();
        let rt_resolve_exact = RtResolveExact::get();
        let concurrent_cs = ConcurrentCsConfig::get();
        let indirect_interval = IndirectInterval::get();
        let rolling_sites = XlateRollingSites::get();
        if frame_profile::breaks_enabled() {
            let mut width = 0;
            let mut longest = 0;
            let mut barriers = 0;
            for &op in ops {
                if matches!(op, MetalOp::UavBarrier(_)) {
                    longest = longest.max(width);
                    width = 0;
                    barriers += 1;
                } else { width += 1; }
            }
            encoder_break(EncoderBreak::Reason(Split::UavBarriers), barriers);
            encoder_break(EncoderBreak::Reason(Split::Epochs), barriers + 1);
            encoder_break(EncoderBreak::Reason(Split::MaxEpochOps), longest.max(width));
        }
        let options = merge_options();
        let pre_plan_ops = refreshed_refs.as_deref().unwrap_or(ops);
        let mut exact_draw_slots = native_depth::SubmissionExactDrawSlots::build(self, pre_plan_ops, &depth_heaps);
        // Noted after encoding, which counts the passes it splits again.
        let merge_census = plan_scratch::lap(FrameCounter::PlanCensusMergeNs);
        let (planned, tbdr) = plan_merge_order(pre_plan_ops, options, &mut depth_resolver,
            &depth_heaps, list_starts, Some(&mut exact_draw_slots));
        drop(merge_census);
        // The unplanned ops stay alive: the resolver keeps their slot lists.
        planned_ops = planned;
        let refs_census = plan_scratch::lap(FrameCounter::PlanCensusRefsNs);
        planned_refs = planned_ops.as_ref().map(|ops| ops.iter().map(|op| op.as_ref()).collect::<Vec<_>>());
        drop(refs_census);
        let ops = planned_refs.as_deref().or(refreshed_refs.as_deref()).unwrap_or(ops);
        let barriers_census = plan_scratch::lap(FrameCounter::PlanCensusBarriersNs);
        let (barrier_ops, mut barrier_tally) = clear_batch::plan_barriers(ops);
        drop(barriers_census);
        let ops = barrier_ops.as_deref().unwrap_or(ops);
        let depth_uav_scope = native_depth::SubmissionDepthUavScope::build(
            self,
            ops,
            &depth_heaps,
        );
        drop(plan_stage);

        // Size table ring (DescriptorEntry) and data ring (argument buffers + draw params).
        let staging_stage = frame_profile::nested(FrameStage::SubmitStaging);
        let need_tables: usize = ops
            .iter()
            .map(|op| match op {
                MetalOp::Compute(c) => c.tables.len(),
                MetalOp::Draw(d) => d.primary_tables.len() + d.pixel_tables.len(),
                _ => 0,
            })
            .sum();
        let need_draw_bytes: usize = ops
            .iter()
            .map(|op| match op {
                MetalOp::Draw(d) => {
                    let vb_bytes: usize = d.staged_vbs.iter().map(|(_, b)| b.len().max(16).next_multiple_of(16)).sum();
                    let index_bytes = match &d.call {
                        MetalDrawCall::DrawGenerated { indices, .. }
                        | MetalDrawCall::DrawExpandedIndirect { expanded: ExpandedIndirect { indices, .. }, .. } => {
                            size_of_val(&indices[..]).next_multiple_of(16)
                        }
                        _ => 0,
                    };
                    d.primary_top.len().max(16).next_multiple_of(16)
                        + d.pixel_top.len().max(16).next_multiple_of(16)
                        + vb_bytes
                        + index_bytes
                        + 64 // draw params + index type
                        + d.geometry_vertices.as_ref().map_or(0, |table| table.len().next_multiple_of(16) + 16)
                }
                MetalOp::WriteBuffer { .. } => 16,
                _ => 0,
            })
            .sum();
        let need_compute_bytes: usize = ops.iter().map(|op| match op {
            MetalOp::Compute(c) if !c.top.is_empty() => c.top.len().max(16).next_multiple_of(16),
            _ => 0,
        }).sum();
        let need_bytes = need_draw_bytes + need_compute_bytes.min(MAX_STAGING_BYTES.saturating_sub(need_draw_bytes));
        let mut waits = 0;
        let mut commit_wait_us = 0;
        let mut wait_for_space = |serial| {
            if serial > completed_submission() {
                let start = profile_clock();
                wait_submission(serial);
                commit_wait_us += elapsed_us(start);
                waits += 1;
            }
        };
        // A frame that outgrows its slot grows the rings (one wait for the
        // GPU, then none) rather than waiting for its own submissions on
        // every overflow; at their limit the slot is waited for and reused.
        let used = native.staging[slot];
        let table_slot = ring_guard.as_ref().map_or(0, |r| r.capacity / FRAMES_IN_FLIGHT);
        let byte_slot = data_guard.as_ref().map_or(0, |r| (r.capacity / FRAMES_IN_FLIGHT) & !15);
        let grow_tables = match staging(table_slot, used.tables, need_tables, 1 << 16, MAX_STAGING_TABLES) {
            Staging::Grow(n) => Some(n),
            _ => None,
        };
        let grow_data = match staging(byte_slot, used.bytes, need_bytes, 4 << 20, MAX_STAGING_BYTES) {
            Staging::Grow(n) => Some(n),
            _ => None,
        };
        if grow_tables.is_some() || grow_data.is_some() {
            let replacing = (grow_tables.is_some() && ring_guard.is_some()) || (grow_data.is_some() && data_guard.is_some());
            if replacing {
                commit_open(&mut native.open, self);
                frame_profile::count(FrameCounter::StagingWaits, 1);
                wait_for_space(native.staging.iter().map(|frame| frame.last).max().unwrap_or(0));
                if super::metal_shutdown::device_lost() { return None; }
                native.staging.fill(StagingFrame::default());
                tracing::info!(
                    tables = grow_tables.unwrap_or(table_slot), bytes = grow_data.unwrap_or(byte_slot),
                    frame_tables = used.tables + need_tables, frame_bytes = used.bytes + need_bytes,
                    "Metal staging rings grown (per frame in flight)"
                );
            }
            let chunks = self.chunks();
            let residency = chunks.residency();
            if let Some(tables) = grow_tables {
                Ring::grow(&mut ring_guard, &self.device, residency, tables * FRAMES_IN_FLIGHT)?;
            }
            if let Some(bytes) = grow_data {
                if DataRing::grow(&mut data_guard, &self.device, residency, bytes * FRAMES_IN_FLIGHT).is_none()
                    && need_draw_bytes > byte_slot
                {
                    return None;
                }
            }
        }

        let staging = &mut native.staging[slot];
        let table_capacity = ring_guard.as_ref().map_or(0, |r| r.capacity / FRAMES_IN_FLIGHT);
        let byte_capacity = data_guard.as_ref().map_or(0, |r| (r.capacity / FRAMES_IN_FLIGHT) & !15);
        if staging.tables + need_tables > table_capacity || staging.bytes + need_draw_bytes > byte_capacity {
            // The slot's last serial may be the open buffer's reserved one.
            commit_open(&mut native.open, self);
            frame_profile::count(FrameCounter::StagingWaits, 1);
            wait_for_space(staging.last);
            if super::metal_shutdown::device_lost() { return None; }
            *staging = StagingFrame::default();
        }
        let base_table = slot * table_capacity;
        let base_byte = slot * byte_capacity;
        // Cells: a merged compute pass the bridge refuses gives back what it
        // staged before it is encoded again (`VICTORY_METAL_WRITE_BUFFER_IN_CS`).
        let next_table = std::cell::Cell::new(base_table + staging.tables);
        let next_byte = std::cell::Cell::new(base_byte + staging.bytes);
        // If the ring reaches its size cap, compute can still use inline bytes.
        // Reserve space for draws, whose argument buffers require staging.
        let mut compute_byte_budget = byte_capacity.saturating_sub(staging.bytes + need_draw_bytes);
        drop(staging_stage);
        let census_on = dispatch_census::enabled();
        let stage_dedup = metal_stage_dedup::enabled();
        let fence_mode = stage_fence::mode();

        enum TopDestination<'a> {
            Ring { offset: u64, len: usize },
            Inline(&'a mut [u8]),
        }

        let push_tables = |destination: TopDestination<'_>, tables: &[(u32, DescriptorEntry)],
            windows: &super::metal_const_window::StageWindows|
        {
            let top = match destination {
                TopDestination::Ring { offset, len } => {
                    let r = data_guard.as_ref().expect("top was staged");
                    // SAFETY: push_bytes initialized this exclusive, unused range.
                    unsafe { std::slice::from_raw_parts_mut(r.ptr.add(offset as usize), len) }
                }
                TopDestination::Inline(top) => top,
            };
            // The submission's copy binds what the windows' slots hold now.
            if !windows.is_empty() {
                super::metal_const_window::patch(top, windows, &window_entries);
            }
            if let Some(r) = ring_guard.as_ref() {
                for &(at, entry) in tables {
                    let table = next_table.get();
                    if table < base_table + table_capacity {
                        // SAFETY: this range was reserved above and is unused by any flight.
                        unsafe { r.entries.add(table).write(entry) };
                        let gpu = r.buffer.gpu_address + (table * size_of::<DescriptorEntry>()) as u64;
                        let at = at as usize;
                        if at + 8 <= top.len() {
                            top[at..at + 8].copy_from_slice(&gpu.to_le_bytes());
                        }
                        next_table.set(table + 1);
                    }
                }
            }
        };

        let mut push_bytes = |bytes: &[u8]| -> Option<u64> {
            let r = data_guard.as_ref()?;
            let aligned = next_byte.get().next_multiple_of(16);
            if aligned + bytes.len().max(16) > base_byte + byte_capacity {
                return None;
            }
            // SAFETY: within the range reserved for this submission.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), r.ptr.add(aligned), bytes.len()) };
            next_byte.set(aligned + bytes.len().max(16));
            Some(aligned as u64)
        };

        let depth_encoding = &mut native.depth;
        let mut fragment_depth_barriers = depth_encoding.barrier_count();
        let mut depth_sync_us = 0;
        let mut sync_depth = |depth: &mut DepthUavSync, passes: &mut PassBatch<'_, '_>, native: &DepthPassTargets<'_>, shaders: Option<&PassView<'_, &MetalTexture>>, reason: &dyn Fn(DepthSubresource) -> &'static str| {
            // A read part kept by reference names reads (VICTORY_METAL_DEPTH_SPARSE).
            if !native.is_empty() || shaders.is_some_and(|view| !view.parts.is_empty() || !view.pass.shadow.is_empty() || !view.pass.writes.is_empty()) {
                passes.drain();
            }
            let cb = passes.command_buffer();
            let _stage = frame_profile::nested(FrameStage::DepthSync);
            let _class = gpu_profile::scope(cb, EncoderClass::DepthSync);
            let _census = deps_census::unexact_blit(cb);
            let start = profile_start.map(|_| Instant::now());
            let trace = depth_trace.map(|frame| DepthCopyTrace { frame, reason, log: true })
                .or_else(|| depth_census.then_some(DepthCopyTrace { frame: cur_frame, reason, log: false }));
            let encoders_before = census_on.then(|| cb.encoder_count());
            let result = if let Some(view) = shaders {
                let access = view.pass;
                if frame_profile::enabled() {
                    super::metal_depth_sync::plan_counts::pass(native.len(), access.shadow.len(), access.writes.len(), access.resolved_writes.len());
                }
                depth.copy_view(&self.device, cb, native, view, trace)
                    .and_then(|_| depth.order_shadow_view(&self.device, cb, view))
            } else {
                depth.copy(&self.device, cb, &[(native, DepthFreshness::Native)], trace)
            };
            if let Some(before) = encoders_before {
                let encoders = cb.encoder_count().saturating_sub(before) as u64;
                dispatch_census::record(|census| census.depth_sync_encoders(encoders));
            }
            depth_sync_us += elapsed_us(start);
            result.inspect_err(|error| tracing::warn!(%error, "Metal depth UAV synchronization failed"))
        };

        // Commit all texture and view additions before shaders use their
        // descriptor IDs. Upload blits bind their textures directly.
        // The copies of `ops` left out, decided in submission order.
        let unready_copies = {
            let _stage = frame_profile::nested(FrameStage::SubmitResidency);
            self.flush_submission_residency(ops)
        };
        // From here on the buffer in hand is never dropped on an exit path:
        // an open one carries earlier submissions' work and a serial already
        // handed out. Failures `break` to the end, which commits or keeps it.
        // An open buffer of the other lane, or one begun before a cross-lane
        // wait or an upload it must follow, ends here (`metal_async_queue`).
        // Untracked title wrappers (`VICTORY_METAL_WRAP_UNTRACKED=1`) in a
        // buffer without intra fences: Metal orders nothing between its
        // encoders, so a submission never joins it. The next buffer waits
        // for this one's order boundary on the GPU (`begin_buffer`).
        cb_keep::shadow_check(async_queue::current());
        if native.open.as_ref().is_some_and(|open| cb_keep::must_close(open.lane)
            || (victory_metal::title_wraps_untracked() && !open.cb.has_intra_fences()
                && super::metal_lever_telemetry::counted(super::metal_lever_telemetry::Count::WrapUnfencedCloses)))
        {
            commit_open(&mut native.open, self);
        }
        let mut resumed = native.open.is_some();
        let new_cb = |this: &Self| {
            let _census = plan_scratch::lap(FrameCounter::PlanCensusNewCbNs);
            this.render_command_buffer()
        };
        let OpenBuffer { lane, mut cb, mut writes, mut clamps, targets: mut writeback_targets, mut readbacks, mut started, mut rt_proof } =
            match native.open.take() {
                Some(open) => open,
                None => match new_cb(self) {
                    Ok(cb) => OpenBuffer { lane: async_queue::current(), cb, writes: Vec::new(), clamps: None, targets: WritebackTargets::default(), readbacks: Vec::new(), started: Instant::now(), rt_proof: rt_track::Proof::default() },
                    Err(error) => {
                        // Nothing was taken: no buffer is open.
                        tracing::warn!(%error, "Metal command buffer unavailable");
                        direct_indirect::note_drop(direct_indirect::DropSite::Gpu);
                        return None;
                    }
                },
            };
        NATIVE.set_uncommitted(true);
        cb_keep::begin(lane);
        super::metal_cb_overlap::live::observe_submission(lane, ops);
        // Every buffer this submission encodes into carries all its ops.
        let rt_writes = rt_track::submission_writes(ops);
        rt_proof = rt_proof.with(rt_writes);
        let mut indirect = native.indirect_arena.begin();
        let mut all_ok = EncodeOk(true);
        let mut last_serial = None;
        let mut budget_splits = 0;
        // Byte copies that could not be encoded: memmoves after the GPU work.
        let mut unencoded_copies: Vec<CopyRanges> = Vec::new();
        // Title ranges byte copies write: marked written once they ran.
        let mut byte_copied: Vec<(usize, usize)> = Vec::new();

        drop(setup);
        let setup_us = elapsed_us(profile_start);
        if trace_planes() {
            trace_texture_writes(cur_frame, ops);
        }
        let encode_start = profile_start.map(|_| Instant::now());
        let staging_wait_us = commit_wait_us;
        let mut compute_passes = 0;
        let mut particle_batch_elided = 0;
        let mut metalfx_us = 0;
        // VICTORY_METAL_TBDR_PASS_DIET: never with a trace that reads attachments back.
        let diet_heaps = (pass_diet::mode() != pass_diet::Mode::Off && light_trace.is_none() && depth_index_trace.is_none()
            && scene_writers.is_none()).then_some(&*depth_heaps);
        let tiles = TilePlan::new(ops, diet_heaps);
        let mut i = 0;
        let mut no_fold_before = 0;
        // `VICTORY_METAL_FOLD_CLEAR_PASS`: the first op, plan and counts of
        // the current run of clears, planned once; the counts join the
        // totals when it is replaced or dropped.
        let mut clear_run: Option<(usize, clear_batch::Run, clear_batch::RunTally)> = None;
        // `VICTORY_METAL_WRITE_BUFFER_IN_CS`: runs starting before this op
        // keep their value writes' blits. A pass that took writes and then
        // failed is encoded again from its first dispatch up to here, split
        // at the writes as without the lever, so no dispatch or write of it
        // is lost to the merge.
        let mut writes_split_until = 0;
        // `VICTORY_METAL_COMPUTE_WRITE_FOLD`: ops before this one lead no
        // dispatch (a lookahead from an earlier op passed them).
        let mut no_lead_before = 0;
        // Writes and copies a pass left to their blit before the next
        // dispatch: fallbacks once the blit encodes them.
        let mut blit_fallback = 0..0;
        let mut scratch = std::mem::take(&mut native.scratch);
        let mut hoisted = HoistedIndirect::new();
        let mut shadow_hoist_until = 0usize;
        let mut previous_render: Option<&MetalDrawCmd> = None;
        let mut group_attachments = std::collections::BTreeSet::new();
        // The encoder count of `cb` at its last op-boundary event barrier.
        let mut unfenced_joined = 0;
        let mut passes = PassBatch::for_submission(&cb, coalesce);
        // A lap an early return left running is not this submission's.
        encode_phases::discard();
        // W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): coalesce compute pre-encode
        // across all compute encoders in this submission into ONE Fork-Join pass.
        if super::metal_e5_parallel_compute::v2_enabled() {
            self.e5_preencode_submission_compute(ops, &window_entries, &mut scratch.e5_sub_compute);
        }
        // `VICTORY_METAL_FGRAPH_PROBE`: while a compute pass encodes into the
        // side buffer, the direct buffer, the side buffer's encoder count
        // when it came in, and the scope that orders its barriers.
        let mut probe_side: Option<(CommandBuffer, usize, fgraph_probe::SideScope)> = None;
        while i < ops.len() && !super::metal_shutdown::requested() {
            if !deps_barriers.is_empty() {
                deps_census::drain_barriers(deps_barriers, &mut deps_barrier_cursor, i);
            }
            // `VICTORY_METAL_FGRAPH_PROBE`: the direct buffer again.
            if let Some((direct, at, scope)) = probe_side.take() {
                all_ok.require(passes.flush() == 0);
                drop(passes);
                drop(scope);
                // Its next pass, from a later op, follows every pass in it.
                cb.hazard_boundary();
                let side = std::mem::replace(&mut cb, direct);
                fgraph_probe::add(fgraph_probe::Count::MovedEncoders, side.encoder_count().saturating_sub(at) as u64);
                fgraph_probe::park_side(side);
                passes = PassBatch::for_submission(&cb, coalesce);
            }
            encode_phases::begin(EncodeLap::Loop);
            // `VICTORY_METAL_COMPUTE_WRITE_FOLD`: writes and copies right
            // before a dispatch head its encoder, unless a probe, trace or
            // profile sample splits that dispatch off.
            let lead_start = i;
            if i >= no_lead_before && i >= writes_split_until && light_trace.is_none() && scene_writers.is_none() && sky_selection.is_none() {
                let (lead, none_before) = compute_fold::leading_in(&ops[i..], write_in_cs_pipeline().is_some(), copy_in_cs_pipeline().is_some());
                if lead == 0 || matches!(&ops[i + lead], MetalOp::Compute(next) if gpu_profile::wants_dispatch(&cb, next)
                    || (super::metal_shader_capture::enabled()
                        && super::metal_shader_capture::wants_compute(next, three_d_frame_count()))) {
                    // No op the scan passed leads (a sampled or shader-captured dispatch
                    // refuses every gap before it alike): scan each once.
                    no_lead_before = i + lead.max(none_before);
                } else { i += lead; }
            }
            let clear_start = i;
            let folded = if i >= no_fold_before && matches!(ops[i], MetalOp::ClearRtv { .. } | MetalOp::ClearDsv { .. }) {
                fold_draw_clears(&ops[i..])
            } else {
                FoldedClears::default()
            };
            let fold_count = folded.count;
            let draw_index = i + fold_count;
            let standalone_clear = fold_count == 0 && scene_writers.is_none()
                && matches!(ops[i], MetalOp::ClearRtv { .. } | MetalOp::ClearDsv { .. });
            let in_clear_run = |run: &Option<(usize, clear_batch::Run, clear_batch::RunTally)>| {
                run.as_ref().is_some_and(|(start, run, _)| (*start..start + run.members.len()).contains(&i))
            };
            if standalone_clear && !in_clear_run(&clear_run) {
                clear_run = Some(clear_batch::mode()).filter(|&mode| mode != clear_batch::Mode::Off).map(|mode| {
                    let run = plan_clear_run(ops, i, no_fold_before);
                    let mut tally = clear_batch::RunTally::new(mode, &run);
                    if mode == clear_batch::Mode::Shadow {
                        for batch in run.batches() {
                            tally.note_pass(batch.len, run.next);
                        }
                    }
                    (i, run, tally)
                });
            }
            let clear_pass = match &clear_run {
                Some((start, run, tally)) if tally.mode() == clear_batch::Mode::On && standalone_clear && in_clear_run(&clear_run) =>
                    Some((run.batch_at(i - start), run.next)),
                _ => None,
            };
            let sky_capture = sky_selection.and_then(|(selection, _)| match ops[draw_index] {
                MetalOp::Compute(cmd) => sky_probe.wants(self, selection, cur_frame, cmd),
                _ => None,
            });
            // Depth synchronization uses two blit encoders and can add one
            // compute encoder. Draws and indirect dispatches can also translate args.
            let next_encoders = if let Some((batch, _)) = &clear_pass {
                1 + if batch.depth { DEPTH_SYNC_ENCODERS } else { 0 }
            } else { match ops[draw_index] {
                MetalOp::DepthToNative { .. } | MetalOp::Discard { .. } | MetalOp::ResolveUnread { .. } | MetalOp::UavBarrier(_) => 0,
                MetalOp::CopyBuffer { .. } | MetalOp::WriteBuffer { .. } => 1,
                MetalOp::ClearRtv { .. } if !matches!(ops.get(i + 1).copied(), Some(MetalOp::ClearDsv { .. })) => 1,
                MetalOp::ClearRects { value: ClearValue::Color(_), .. } => 1,
                MetalOp::Resolve { plan, .. } => plan.encoders() + if plan.depth_reads().is_some() { DEPTH_SYNC_ENCODERS } else { 0 },
                MetalOp::Compute(cmd) if matches!(cmd.grid, ComputeGrid::Indirect(_)) => 5,
                MetalOp::Draw(_) => 5,
                // Three depth encoders, up to eight X-ray readbacks and one
                // budget unit for the opaque MetalFX call.
                MetalOp::Upscale(_) => 12,
                MetalOp::Rt(run) => run.encoder_bound(),
                _ => 4,
            } };
            // One final blit can download all the written subresources in this fragment.
            let readback_encoders = usize::from(!writeback_targets.is_empty()
                || (matches!(ops[i], MetalOp::Compute(_)) && !writeback_heaps.is_empty()))
                + 2 * usize::from(sky_capture.is_some());
            // Age bounds the time we keep a buffer across submissions. During
            // active encoding retain the configured encoder/watchdog limits.
            let trace_encoders = light_trace.as_deref().map_or(0, light_trace::LightTrace::encoder_bound)
                + usize::from(depth_index_trace.is_some())
                + usize::from(depth_uav_scope.is_shadow())
                + 2 * usize::from(scene_writers.is_some());
            if cb.recording_failed() || split_before_next_pass(cb.encoder_count(), next_encoders + readback_encoders + trace_encoders)
                || (coalesce && cb.encoder_count() >= super::metal_submit_plan::open_flush_encoders())
                || async_queue::must_split(lane)
            {
                let next = match async_queue::queue_for(&self.queue).command_buffer() {
                    Ok(next) => next,
                    Err(error) => {
                        tracing::warn!(%error, remaining_ops = ops.len() - i, "Metal could not open the next command buffer");
                        all_ok.fail();
                        break;
                    }
                };
                all_ok.require(passes.flush() == 0);
                drop(passes);
                let start = profile_clock();
                // What came open from earlier submissions leaves with it,
                // committed or failed; the new buffer carries none of it.
                resumed = false;
                note_commit(if coalesce && !cb.recording_failed() { CommitReason::Open(OpenDue::Full) } else { CommitReason::Other },
                    cb.encoder_count());
                rt_track::vouch(std::mem::replace(&mut rt_proof, rt_track::Proof::default().with(rt_writes)));
                let Some(serial) = self.commit_native(
                    std::mem::replace(&mut cb, next), None, None, std::mem::take(&mut writes), clamps.take(),
                    std::mem::take(&mut writeback_targets), std::mem::take(&mut readbacks),
                ) else {
                    // Nothing of it runs; what it retired is in buffers up to the latest.
                    super::metal_rt_bridge::seal(latest_submission());
                    all_ok.fail();
                    passes = PassBatch::for_submission(&cb, coalesce);
                    break;
                };
                // Ray-tracing work encoded so far belongs to this buffer.
                super::metal_rt_bridge::seal(serial);
                last_serial = Some(serial);
                indirect.submitted(serial);
                // Completion orders GPU-address writes and keeps split fragments
                // from piling up or waiting on an event a failed buffer never signals.
                gpu_profile::enable(&mut cb, &self.device);
                if !coalesce {
                    wait_submission(serial);
                    if super::metal_shutdown::device_lost() {
                        // The new buffer is fresh and empty: nothing is left uncommitted.
                        scratch.e5_sub_compute.clear();
                        super::metal_depth_uav_scope::note_submission_sealed(serial);
                        native.scratch = scratch;
                        NATIVE.set_uncommitted(false);
                        return last_serial;
                    }
                    if memory_order(&self.device).is_some() {
                        cb.enable_intra_fences(&self.device);
                    }
                } else {
                    self.enable_render_order(&mut cb);
                }
                started = Instant::now();
                fragment_depth_barriers = depth_encoding.barrier_count();
                commit_wait_us += elapsed_us(start);
                waits += 1;
                budget_splits += 1;
                encoder_break(EncoderBreak::Reason(Split::BudgetSplit), 1);
                frame_profile::count(FrameCounter::CbSplits, 1);
                indirect = native.indirect_arena.begin();
                hoisted.reset(i);
                shadow_hoist_until = i;
                previous_render = None;
                group_attachments.clear();
                unfenced_joined = 0;
                passes = PassBatch::for_submission(&cb, coalesce);
            }
            // Untracked title wrappers in a buffer without intra fences (their
            // allocation failed): Metal orders none of its encoders, so each
            // op's passes start after every earlier pass in it, e.g. two
            // overlapping copies split into two blit passes (`texture_copy_run`).
            if victory_metal::title_wraps_untracked() && !cb.has_intra_fences() && cb.encoder_count() > unfenced_joined
                && let Some(order) = memory_order(&self.device)
            {
                super::metal_lever_telemetry::add(super::metal_lever_telemetry::Count::WrapUnfencedJoins, 1);
                order.join_batch(&mut passes, true);
                unfenced_joined = cb.encoder_count();
            }
            i = draw_index;
            if !matches!(ops[i], MetalOp::Draw(_)) && cb.in_independent_fence_group() {
                memory_order(&self.device).unwrap().join_batch(&mut passes, cb.independent_fence_group_needs_join());
                group_attachments.clear();
            }
            // Drain the join as well as its producers before a direct helper.
            if matches!(ops[i], MetalOp::ClearRects { .. } | MetalOp::Resolve { .. } | MetalOp::SkinFill(_)
                | MetalOp::Rt(_) | MetalOp::Upscale(_)) {
                passes.drain();
            }
            let folded_clears = &ops[clear_start..draw_index];
            match ops[i] {
                MetalOp::Compute(first) => {
                    let _stage = frame_profile::nested(FrameStage::EncodeCompute);
                    let _v2 = super::metal_compute_encode_v2::encoder();
                    let _v3 = super::metal_compute_encode_v3::encoder();
                    encode_phases::begin(EncodeLap::ComputeGroup);
                    let mut depth_access = DepthBatch::default();
                    join_compute_depth(&mut depth_access, &mut depth_resolver, &depth_heaps, first, false);
                    let (start, led) = compute_fold::run_head(lead_start, clear_start, i);
                    let writer_dispatch = scene_writers.as_deref().is_some_and(|probe| probe.split_compute(self, first));
                    let shader_capture = !led && super::metal_shader_capture::enabled()
                        && super::metal_shader_capture::wants_compute(first, three_d_frame_count());
                    // A sampled dispatch keeps no writes: never claim one
                    // whose encoder leading writes already head.
                    let may_sample = compute_fold::may_sample(led, sky_capture.is_some());
                    let dispatch_sample = if may_sample {
                        gpu_profile::claim_dispatch(&cb, first, cur_frame)
                    } else { None };
                    let ab_sample = if may_sample {
                        gpu_profile::claim_ab_dispatch(&cb, first)
                    } else { None };
                    let isolate_sample = dispatch_sample.is_some() || ab_sample.is_some();
                    i += 1;
                    // `VICTORY_METAL_WRITE_BUFFER_IN_CS` and
                    // `VICTORY_METAL_COPY_BUFFER_IN_CS`: value writes and blit
                    // copies between two dispatches stay in the pass, but not
                    // in one a probe or a profile sample splits off, nor while
                    // the local light trace reads the pass's bindings back
                    // after it (a dispatch after the write would change what
                    // it reads), nor in a pass encoded again after a failed
                    // merge.
                    let keeps_buffer_ops = !isolate_sample && !writer_dispatch && !shader_capture && sky_capture.is_none()
                        && light_trace.is_none() && start >= writes_split_until;
                    let write_pipeline = write_in_cs_pipeline().filter(|_| keeps_buffer_ops);
                    let copy_pipeline = copy_in_cs_pipeline().filter(|_| keeps_buffer_ops);
                    // Direct and indirect dispatches in one UAV access interval
                    // share one encoder. Native access boundaries end the pass.
                    let compute_break = loop {
                        // Title barriers between dispatches stay in the pass
                        // (encoded as memory barriers when it is concurrent).
                        let next_index = i + ops[i..].iter().take_while(|op| matches!(op, MetalOp::UavBarrier(_))
                            || matches!(op, MetalOp::SkinFill(_)) || kept_in_cs(op, write_pipeline.is_some(), copy_pipeline.is_some())).count();
                        let Some(MetalOp::Compute(next)) = ops.get(next_index).copied() else {
                            break EncoderBreak::ComputeNext(ops.get(i).copied().map_or(OpTag::End, MetalOp::tag));
                        };
                        // Across a value write or copy only into an encoder
                        // of the mode the dispatch after it would head: the
                        // merge keeps every side's concurrency, and the
                        // queue's list boundary barriers stay where they
                        // cover it.
                        if ops[i..next_index].iter().copied().any(kept_kind)
                            && !rt_resolve_scope::joins_across_write(concurrent_cs, ops, start, next_index, &first.shader.hash, &next.shader.hash, true)
                        {
                            break EncoderBreak::ComputeNext(ops.get(i).copied().map_or(OpTag::End, MetalOp::tag));
                        }
                        if isolate_sample || gpu_profile::wants_dispatch(&cb, next)
                            || writer_dispatch || scene_writers.as_deref().is_some_and(|probe| probe.split_compute(self, next))
                            || shader_capture || (super::metal_shader_capture::enabled() && super::metal_shader_capture::wants_compute(next, three_d_frame_count()))
                            || sky_capture.is_some() || sky_selection.is_some_and(|(selection, _)| {
                            sky_probe.wants(self, selection, cur_frame, next).is_some()
                        }) {
                            break EncoderBreak::ComputeNext(OpTag::Compute);
                        }
                        let after_barrier = next_index != i;
                        if !join_compute_depth(&mut depth_access, &mut depth_resolver, &depth_heaps, next, after_barrier) {
                            break EncoderBreak::Reason(Split::ComputeDepthConflict);
                        }
                        i = next_index + 1;
                    };
                    // `VICTORY_METAL_COMPUTE_WRITE_FOLD`: writes and copies
                    // after the last dispatch no dispatch follows.
                    let tail = compute_fold::trailing_in(&ops[i..], write_pipeline.is_some(), copy_pipeline.is_some());
                    let compute_break = if tail == 0 { compute_break } else {
                        i += tail;
                        EncoderBreak::ComputeNext(ops.get(i).copied().map_or(OpTag::End, MetalOp::tag))
                    };
                    // The first value write or copy kept in the pass: should
                    // the pass drop its dispatches, the ops from there on are
                    // encoded again, the writes and copies by their blit, as
                    // without the levers.
                    let first_write = (write_pipeline.is_some() || copy_pipeline.is_some()).then(|| ops[start..i].iter().copied()
                        .position(kept_kind).map(|at| start + at)).flatten();
                    // Writes and blit copies between this pass and a next
                    // dispatch that keep their blit, counted as the blit
                    // encodes them (the next dispatch may lead them). A pass
                    // that took writes or copies marks them once encoded:
                    // encoded again, its last part marks them.
                    let fallback_gap = i..i + trailing_fallback_gap(&ops[i..], write_in_cs_pipeline().is_some(), copy_in_cs_pipeline().is_some());
                    if first_write.is_none() { blit_fallback = fallback_gap.clone(); }
                    encode_phases::begin(EncodeLap::ComputeDepth);
                    settle_timed(&mut depth_access);
                    encode_phases::encoder(EncodeClass::Compute, i - start);
                    let mut cmds: Vec<&MetalCmd> = recycle(std::mem::take(&mut scratch.compute_cmds));
                    let mut compute_op_indices = std::mem::take(&mut scratch.compute_op_indices);
                    compute_op_indices.clear();
                    for (rel_idx, op) in ops[start..i].iter().enumerate() {
                        if let MetalOp::Compute(cmd) = op {
                            cmds.push(cmd.as_ref());
                            compute_op_indices.push(start + rel_idx);
                        }
                    }
                    // The default orders all title dispatches implicitly.
                    // Opt-in concurrency relies on the title's explicit barriers
                    // because bindless resource disjointness cannot be proven here.
                    let single_concurrent = cmds.len() == 1
                        && matches!(first.grid, ComputeGrid::Direct(_)) && first.ambient.is_none();
                    let pass = depth_access.view();
                    // `VICTORY_METAL_FGRAPH_PROBE`: what the pass's depth sync encodes is its own.
                    // (queued passes count already: no drain for it)
                    let probe_encoders = fgraph_probe::active().then(|| cb.encoder_count());
                    if sync_depth(depth_encoding, &mut passes, &pass.pass.native, Some(&pass), &|_| "compute_read").is_err() {
                        if first_write.is_some() {
                            // The merged depth set failed: encode the run
                            // again split at its writes and copies, each part
                            // with its own depth sync, as without the levers.
                            note_kept_retry(&ops[start..i]);
                            writes_split_until = i;
                            i = start;
                            continue;
                        }
                        for cmd in &cmds {
                            metal_telemetry::record(DropKind::Compute, Some(&cmd.shader.hash), "depth UAV sync failed", 1);
                        }
                        all_ok.fail();
                        continue;
                    }
                    if let Some(before) = probe_encoders && probe_side.is_none() {
                        let facts = fgraph_probe::PassFacts {
                            // The skin fills after the last dispatch join this encoder too.
                            private: ops[start..i].iter().any(|op| op.private().is_some())
                                || matches!(ops.get(i).copied(), Some(MetalOp::SkinFill(_)))
                                // Rays against structures the direct queue builds and refits.
                                || cmds.iter().any(|cmd| cmd.shader.is_ray_resolve()),
                            readback: !writeback_heaps.is_empty() && cmds.iter().any(|cmd| cmd.pso.image_stores),
                            depth: cb.encoder_count() != before || !pass.pass.writes.is_empty(),
                            depth_copies: cb.encoder_count() != before,
                            special: isolate_sample || writer_dispatch || shader_capture || sky_capture.is_some()
                                || light_trace.is_some(),
                            fence: cb.in_independent_fence_group(),
                            indirect_args_after_direct: cb.encoder_count() != 0
                                && cmds.iter().any(|cmd| matches!(cmd.grid, ComputeGrid::Indirect(_))),
                            head: &first.shader.hash,
                        };
                        let sync_mode = fgraph_probe::sync_mode();
                        let keep_mode = fgraph_probe::keep_mode();
                        let mut keep = fgraph_probe::decide(fgraph_probe::probe(), sync_mode, keep_mode, &facts);
                        if keep.is_none()
                            && fgraph_probe::needs_direct_flush_for_indirect(sync_mode, keep_mode, &facts)
                        {
                            // Commit the open direct CB first so its depth copies for this
                            // pass and indirect-arg writes advance `direct.boundary` and the
                            // fresh side CB waits on that already-committed boundary
                            // (strictly acyclic, zero deadlock).
                            match async_queue::queue_for(&self.queue).command_buffer() {
                                Ok(next) => {
                                    all_ok.require(passes.flush() == 0);
                                    drop(passes);
                                    let start_commit = profile_clock();
                                    resumed = false;
                                    note_commit(
                                        if coalesce && !cb.recording_failed() {
                                            CommitReason::Open(OpenDue::Full)
                                        } else {
                                            CommitReason::Other
                                        },
                                        cb.encoder_count(),
                                    );
                                    rt_track::vouch(std::mem::replace(&mut rt_proof, rt_track::Proof::default().with(rt_writes)));
                                    let Some(serial) = self.commit_native(
                                        std::mem::replace(&mut cb, next), None, None, std::mem::take(&mut writes), clamps.take(),
                                        std::mem::take(&mut writeback_targets), std::mem::take(&mut readbacks),
                                    ) else {
                                        super::metal_rt_bridge::seal(latest_submission());
                                        all_ok.fail();
                                        passes = PassBatch::for_submission(&cb, coalesce);
                                        scratch.compute_cmds = recycle(cmds);
                                        scratch.compute_op_indices = compute_op_indices;
                                        break;
                                    };
                                    super::metal_rt_bridge::seal(serial);
                                    last_serial = Some(serial);
                                    indirect.submitted(serial);
                                    gpu_profile::enable(&mut cb, &self.device);
                                    if !coalesce {
                                        wait_submission(serial);
                                        if super::metal_shutdown::device_lost() {
                                            scratch.e5_sub_compute.clear();
                                            scratch.compute_cmds = recycle(cmds);
                                            scratch.compute_op_indices = compute_op_indices;
                                            super::metal_depth_uav_scope::note_submission_sealed(serial);
                                            native.scratch = scratch;
                                            NATIVE.set_uncommitted(false);
                                            return last_serial;
                                        }
                                        if memory_order(&self.device).is_some() {
                                            cb.enable_intra_fences(&self.device);
                                        }
                                    } else {
                                        self.enable_render_order(&mut cb);
                                    }
                                    if let Some(t) = start_commit { started = t; }
                                    fragment_depth_barriers = depth_encoding.barrier_count();
                                    commit_wait_us += elapsed_us(start_commit);
                                    indirect = native.indirect_arena.begin();
                                    hoisted.reset(i);
                                    shadow_hoist_until = i;
                                    previous_render = None;
                                    group_attachments.clear();
                                    unfenced_joined = 0;
                                    passes = PassBatch::for_submission(&cb, coalesce);
                                    fgraph_probe::add(fgraph_probe::Count::DirectFlushes, 1);
                                }
                                Err(error) => {
                                    tracing::warn!(%error, "Metal frame graph probe: could not flush direct CB for indirect compute");
                                    keep = Some(if facts.depth_copies { fgraph_probe::Keep::Depth } else { fgraph_probe::Keep::IndirectArgs });
                                }
                            }
                        }
                        let side = if keep.is_none() { fgraph_probe::take_side(|| self.probe_side_buffer()) } else { None };
                        if keep.is_none() {
                            keep = match &side {
                                None => Some(fgraph_probe::Keep::Special),
                                // Both buffers order their encoders by fences, or the pass stays: a
                                // buffer without them takes the loop's event join per op, which the
                                // side buffer does not get.
                                Some(side) if !(side.has_intra_fences() && cb.has_intra_fences()) => Some(fgraph_probe::Keep::Fence),
                                Some(_) => None,
                            };
                        }
                        match (keep, side) {
                            (None, Some(side)) => {
                                all_ok.require(passes.flush() == 0);
                                drop(passes);
                                fgraph_probe::add(fgraph_probe::Count::MovedDispatches, cmds.len() as u64);
                                probe_side = Some((std::mem::replace(&mut cb, side), cb.encoder_count(), fgraph_probe::enter_side()));
                                passes = PassBatch::for_submission(&cb, coalesce);
                            }
                            (keep, side) => {
                                if let Some(side) = side { fgraph_probe::park_side(side); }
                                fgraph_probe::kept(keep.unwrap_or(fgraph_probe::Keep::Special));
                            }
                        }
                    }
                    encode_phases::begin(EncodeLap::ComputeRest);
                    let mut rest_clock = encode_phases::clock();
                    // Every indirect dispatch's arguments are translated in
                    // this encoder, right before the dispatch.
                    let indirect_sources = cmds.iter().map(|cmd| match &cmd.grid {
                        ComputeGrid::Indirect(args) => Some(args.source(IndirectKind::Dispatch)),
                        ComputeGrid::Direct(_) => None,
                    });
                    let has_indirect_dispatch = cmds.iter().any(|cmd| matches!(cmd.grid, ComputeGrid::Indirect(_)));
                    if probe_side.is_none() && has_indirect_dispatch {
                        all_ok.require(self.sync_probe_for_indirect_args(&mut passes));
                    }
                    let (translator, mut translated) = if has_indirect_dispatch {
                        match self
                            .prepare_indirect(&native.indirect, &mut indirect, &mut clamps, indirect_sources)
                            .and_then(|prepared| self.order_indirect(&mut passes).map(|()| prepared))
                        {
                            Ok((translator, batches)) => (Some(translator), batches),
                            Err(error) => {
                                tracing::warn!(%error, "Metal indirect dispatch translation failed");
                                (None, Vec::new())
                            }
                        }
                    } else {
                        (None, Vec::new())
                    };
                    // The frame profile counts ray-resolve dispatch records apart
                    // (`rt_resolve_records`, `rt_resolve_empty`).
                    if frame_profile::enabled() {
                        for (cmd, batch) in cmds.iter().zip(translated.iter_mut()) {
                            if let Some(batch) = batch
                                && cmd.shader.is_ray_resolve()
                            {
                                batch.tag_ray_resolve();
                            }
                        }
                    }
                    // `[vm-particle-empty]`: the particle encoder's records again.
                    if !translated.is_empty() && metal_particle_probe::probes(&first.shader.hash) {
                        translated.iter_mut().flatten().for_each(|batch| batch.tag_particle());
                    }
                    // `[vm-barrier-access]`: per-head empty indirect dispatch counts.
                    if !translated.is_empty()
                        && super::metal_barrier_access::enabled()
                        && let Some(counter) = clamps.as_mut()
                        && let Some(slot) = counter.intern_empty_head(
                            super::metal_barrier_access::parse_head_hash(&first.shader.hash),
                        )
                    {
                        translated.iter_mut().flatten().for_each(|batch| batch.tag_empty_head(slot));
                    }
                    // Translation follows the title dispatch in this encoder;
                    // concurrent mode also needs its trailing memory barrier.
                    // Keep intervening UAV markers so the render consumer joins
                    // this encoder.
                    encode_phases::split(&mut rest_clock, EncodeNested::Xlate);
                    let draw_start = i + ops[i..].iter().take_while(|op| matches!(op, MetalOp::UavBarrier(_))).count();
                    // `VICTORY_METAL_FGRAPH_PROBE`: a pass in the side buffer translates
                    // no draw's arguments. The draws stay in the direct buffer, which
                    // nothing orders after this encoder: each translates its own there.
                    let following = if probe_side.is_none() && !isolate_sample && sky_capture.is_none() && !shader_capture && matches!(ops.get(draw_start).copied(), Some(MetalOp::Draw(_))) {
                        if writer_exact.active() {
                            let raw = indirect_segment_sync(ops[draw_start..].iter().copied().map(indirect_hoist_op));
                            self.clamp_hoisted_segment(ops, draw_start, raw, draw_start + 1, cur_frame, &mut scratch.overlap_guard)
                        } else {
                            indirect_segment(ops[draw_start..].iter().copied().map(indirect_hoist_op))
                        }
                    } else { 0 };
                    let draw_sources = &ops[draw_start..draw_start + following];
                    let next_translations = if draw_sources.iter().any(|op| indirect_draw_source(op).is_some()) {
                        self.prepare_indirect(&native.indirect, &mut indirect, &mut clamps,
                            draw_sources.iter().copied().map(indirect_draw_source)).ok()
                            .filter(|(_, batches)| batches.iter().flatten().next().is_some())
                    } else { None };
                    if probe_side.is_none() && next_translations.is_some() {
                        all_ok.require(self.sync_probe_for_indirect_args(&mut passes));
                    }
                    encode_phases::split(&mut rest_clock, EncodeNested::NextXlate);
                    let next_plan = next_translations.as_ref().map(|(translator, batches)| translator.plan_site(batches));
                    let mut grids = std::mem::take(&mut scratch.compute_grids);
                    grids.clear();
                    grids.extend(cmds.iter().enumerate().map(|(n, cmd)| match cmd.grid {
                        ComputeGrid::Direct(_) => DispatchGrid::Direct,
                        ComputeGrid::Indirect(_) if translated.get(n).is_some_and(Option::is_some) => DispatchGrid::Indirect,
                        ComputeGrid::Indirect(_) => DispatchGrid::Dropped,
                    }));
                    // A pass that took value writes is concurrent only when
                    // each part between them would be on its own, in the same
                    // mode: a single (multi-record indirect) dispatch keeps
                    // its serial order. Hoisting never makes a dispatch dropped.
                    let encoded_count = grids.iter().filter(|&&grid| grid != DispatchGrid::Dropped).count();
                    // `VICTORY_METAL_RT_RESOLVE_SCOPE`: the head the chooser and
                    // the waves are asked with, the RT listing of the wave and
                    // of its forced hoist guard (`VICTORY_METAL_RT_RESOLVE_BATCH`,
                    // `resolve_slots`), the live sole-backing rule (`shadow`
                    // switches leave it as off), and `shadow`'s dry head.
                    let super::metal_rt_resolve_scope::EncoderPlan { head: scope_head, rt_wave, rt_hoist, sole, taken, dry: scope_dry } = rt_resolve_scope::plan(concurrent_cs, &cmds);
                    let concurrent_choice = rt_resolve_scope::choose(concurrent_cs, scope_head, taken, encoded_count, first_write.is_some(), &ops[start..i], &grids);
                    // A hazard-ordered encoder hoists its interval translations
                    // whatever the run's setting, by the exact guard; one that
                    // stays serial does not. Shadow plans from the grids before
                    // any hoisting.
                    let forced = ConcurrentCs::hoists(concurrent_choice);
                    // `VICTORY_METAL_CCS_HEAP_RESOLVE=1` (H4): every hazard-ordered plan names its bytes by backing.
                    let backed = concurrent_cs.proves_backing(&first.shader.hash) || metal_ccs_hazards::heap_resolve_backs_live();
                    // `VICTORY_METAL_HAZARD_XLATE_BATCH` (G2): a hazard-ordered encoder's translations by dry hazard wave.
                    let xlate_wave::EncoderGate { mode: xlate_mode, interval: xlate_interval, memo: xlate_memo, skip: _ } =
                        xlate_wave::gate_env(forced, backed, || translated.iter().any(Option::is_some));
                    let interval = if !xlate_interval { IndirectInterval::Off } else if forced { IndirectInterval::On } else { indirect_interval };
                    let mut plan_tally = metal_indirect_classes::PlanTally::default();
                    // Kept ops may have merged live passes under other heads
                    // (`uukpp`): any pass with a shadow head is profiled. A
                    // hazard-ordered encoder is counted live alone.
                    let shadow_passes = (frame_profile::enabled() && !forced
                        && (concurrent_cs.shadow_head(&first.shader.hash) || ops[start..i].iter().copied().any(kept_kind)))
                        .then(|| live_passes_in(&ops[start..i], |head, next| concurrent_cs.joins_across_write_as_live(head, next)))
                        .filter(|passes| passes.iter().any(|pass| concurrent_cs.shadow_head(&cmds[pass.cmds.start].shader.hash)));
                    let shadow_grids = shadow_passes.as_ref().map(|_| grids.clone());
                    // `shadow`: an encoder `chain` would order by hazards, planned dry below.
                    let scope_dry = rt_resolve_scope::dry_gate(concurrent_cs, scope_dry, forced, encoded_count, first_write.is_some(), &ops[start..i], &grids)
                        .map(|head| (head, grids.clone()));
                    // `VICTORY_METAL_FAST_COMPUTE_PLAN` (F2): each dispatch's accesses, once.
                    // `VICTORY_METAL_COMPUTE_ENCODE_V2`: the same memo, sorted with its
                    // room kept, where a second user shares it: the forced hoist guard
                    // of an indirect interval (the live order lists the same
                    // dispatches) or a dry plan. Otherwise one user lists each
                    // dispatch once anyway.
                    let e5_v2_active = super::metal_e5_parallel_compute::v2_enabled()
                        && forced
                        && super::metal_lockfree_facts::mode() == super::metal_lockfree_facts::Mode::On;
                    let e5_active = !e5_v2_active
                        && super::metal_e5_parallel_compute::enabled()
                        && forced
                        && super::metal_lockfree_facts::mode() == super::metal_lockfree_facts::Mode::On;
                    let shared = (forced && grids.contains(&DispatchGrid::Indirect)) || shadow_passes.is_some();
                    let e5_needs_memo = (e5_v2_active
                        && (scratch.e5_sub_compute.is_active()
                            || cmds.len() >= super::metal_e5_parallel_compute::V2_MIN_DISPATCHES_FOR_PARALLEL))
                        || (e5_active && cmds.len() >= super::metal_e5_parallel_compute::MIN_DISPATCHES_FOR_PARALLEL);
                    let mut access_memo = if (super::metal_compute_encode_v3::enabled() && shared) || e5_needs_memo {
                        Some(
                            scratch
                                .access_memo
                                .take()
                                .filter(fast_compute_plan::AccessMemo::is_flat)
                                .unwrap_or_else(fast_compute_plan::AccessMemo::flat),
                        )
                    } else if super::metal_compute_encode_v2::enabled() && shared {
                        Some(scratch.access_memo.take().unwrap_or_else(fast_compute_plan::AccessMemo::sorted))
                    } else {
                        super::metal_fast_plan::enabled().then(|| {
                            super::metal_fast_plan::hit(super::metal_fast_plan::Hit::F2Memo);
                            fast_compute_plan::AccessMemo::default()
                        })
                    };
                    if xlate_memo && access_memo.is_none() {
                        access_memo = Some(fast_compute_plan::AccessMemo::default());
                    }
                    if e5_v2_active {
                        if let Some(memo) = access_memo.as_mut() {
                            self.e5_preencode_compute_batch_v2(
                                &cmds,
                                &compute_op_indices,
                                &grids,
                                &window_entries,
                                backed,
                                rt_wave,
                                sole,
                                &mut scratch.e5_sub_compute,
                                &mut scratch.e5_pre_slots,
                                &mut scratch.e5_v2_metas,
                                memo,
                            );
                        } else {
                            super::metal_e5_parallel_compute::note_v2_batch(false, 0, 0);
                        }
                    } else if e5_active {
                        if let Some(memo) = access_memo.as_mut() {
                            self.e5_preencode_compute_batch(
                                &cmds,
                                &grids,
                                &window_entries,
                                backed,
                                rt_wave,
                                sole,
                                &mut scratch.e5_pre_slots,
                                memo,
                            );
                        } else {
                            super::metal_e5_parallel_compute::note_batch(false, 0, 0);
                        }
                    }
                    encode_phases::split(&mut rest_clock, EncodeNested::Choose);
                    if interval != IndirectInterval::Off && grids.contains(&DispatchGrid::Indirect) {
                        let mut rolled = (rolling_sites == XlateRollingSites::Shadow && frame_profile::enabled()).then(|| grids.clone());
                        let tally = self.mark_interval_early(
                            &ops[start..i], &mut grids, &mut scratch.overlap_guard, forced, backed, rt_hoist, &window_entries, access_memo.as_mut(),
                            sole, rolling_sites == XlateRollingSites::On,
                        );
                        if let Some(rolled) = &mut rolled {
                            // What `1` would save: its plan against this one's.
                            self.mark_interval_early(
                                &ops[start..i], rolled, &mut scratch.overlap_guard, forced, backed, rt_hoist, &window_entries, access_memo.as_mut(),
                                sole, true,
                            );
                            let (concurrent, fence_helpers) = (concurrent_choice.is_ok() || single_concurrent, concurrent_choice.is_ok());
                            let mut plans = [Vec::new(), Vec::new()];
                            for (grids, plan) in [&grids, &*rolled].into_iter().zip(&mut plans) {
                                fill_title_pass_plan(&ops[start..i], start, cmds.len(), grids, concurrent, fence_helpers, plan);
                            }
                            let saved = rolling_savings(&plans[0], &plans[1]);
                            frame_profile::count(FrameCounter::XlateRollingSavedSites, saved.sites);
                            frame_profile::count(FrameCounter::XlateRollingSavedBarriers, saved.barriers);
                        }
                        // `shadow` encodes every translation in place below.
                        if interval != IndirectInterval::Shadow {
                            frame_profile::count(FrameCounter::XlateRollingSites, tally.restarts);
                            frame_profile::count(FrameCounter::XlateRollingJoined, tally.rolled);
                        }
                        plan_tally.interval(tally.hoisted, tally.sites, tally.overlap, tally.unknown);
                        frame_profile::count(FrameCounter::IndirectIntervalHoisted, tally.hoisted);
                        frame_profile::count(FrameCounter::IndirectIntervalSites, tally.sites);
                        frame_profile::count(FrameCounter::IndirectIntervalOverlap, tally.overlap);
                        frame_profile::count(FrameCounter::IndirectIntervalUnknown, tally.unknown);
                        if interval == IndirectInterval::Shadow {
                            for grid in grids.iter_mut().filter(|grid| matches!(grid, DispatchGrid::IndirectEarly | DispatchGrid::IndirectSite)) {
                                *grid = DispatchGrid::Indirect;
                            }
                        }
                        encode_phases::split(&mut rest_clock, EncodeNested::Interval);
                    }
                    // `[vm-barrier-access]` / E12 Part B (`VICTORY_METAL_INDIRECT_ACCESS_HOIST`):
                    // each dispatch's title barrier interval head, and access-protected hoisting.
                    let access_hoist_mode = super::metal_barrier_access::hoist_mode();
                    let ops_is_dispatch: Vec<bool> = if super::metal_barrier_access::tracking_enabled() {
                        ops[start..i].iter().map(|op| matches!(op, MetalOp::Compute(_))).collect()
                    } else {
                        Vec::new()
                    };
                    let mut shadow_access_entries = Vec::new();
                    if access_hoist_mode != super::metal_barrier_access::HoistMode::Off
                        && xlate_interval
                        && grids.contains(&DispatchGrid::Indirect)
                    {
                        let title_ranges: Vec<Option<SmallVec<[(u64, u64); 2]>>> = cmds
                            .iter()
                            .enumerate()
                            .map(|(n, cmd)| {
                                (grids[n] == DispatchGrid::Indirect)
                                    .then(|| match &cmd.grid {
                                        ComputeGrid::Indirect(args) => args.title_ranges(DISPATCH_ARGS_BYTES),
                                        ComputeGrid::Direct(_) => None,
                                    })
                                    .flatten()
                            })
                            .collect();
                        let hoist_info: Vec<super::metal_barrier_access::IndirectHoistInfo<'_>> = cmds
                            .iter()
                            .enumerate()
                            .map(|(n, cmd)| {
                                let (cpu_written, stale) = match &cmd.grid {
                                    ComputeGrid::Indirect(args) => (
                                        args.args_memory.is_cpu_written() || args.count_memory.is_cpu_written(),
                                        args.stale,
                                    ),
                                    ComputeGrid::Direct(_) => (false, false),
                                };
                                super::metal_barrier_access::IndirectHoistInfo {
                                    barrier_access: cmd.barrier_access.as_ref(),
                                    ranges: title_ranges[n].as_deref(),
                                    cpu_written,
                                    stale,
                                }
                            })
                            .collect();
                        let access_plan = super::metal_barrier_access::plan_access_hoist(
                            access_hoist_mode,
                            &ops_is_dispatch,
                            &mut grids,
                            &hoist_info,
                        );
                        if access_hoist_mode == super::metal_barrier_access::HoistMode::On {
                            frame_profile::count(FrameCounter::IndirectAccessHoisted, access_plan.hoisted);
                        } else {
                            shadow_access_entries = access_plan.shadow;
                        }
                    }
                    let barrier_heads = if super::metal_barrier_access::enabled() {
                        super::metal_barrier_access::interval_heads(ops_is_dispatch.iter().copied())
                    } else {
                        Vec::new()
                    };
                    // `[vm-barrier-access]`: classify every non-hoisted indirect translation.
                    if super::metal_barrier_access::enabled() && grids.contains(&DispatchGrid::Indirect) {
                        for (n, cmd) in cmds.iter().enumerate() {
                            if grids[n] == DispatchGrid::Indirect
                                && let ComputeGrid::Indirect(args) = &cmd.grid
                            {
                                let ranges = args.title_ranges(DISPATCH_ARGS_BYTES);
                                let head = barrier_heads.get(n).copied().unwrap_or(n);
                                super::metal_barrier_access::note_nonhoisted_indirect(
                                    cur_frame,
                                    cmds.get(head).and_then(|c| c.barrier_access.as_ref()),
                                    cmd.barrier_access.as_ref(),
                                    ranges.as_deref().unwrap_or(&[]),
                                    || (args.args_memory, self.classify_no_info_write(&cmds, head, n, args, &mut scratch.overlap_guard)),
                                );
                            }
                        }
                    }
                    for (cmd, _) in cmds.iter().zip(&grids).filter(|(_, grid)| **grid == DispatchGrid::Dropped) {
                        metal_telemetry::record(DropKind::Compute, Some(&cmd.shader.hash), "indirect translation failed", 1);
                        all_ok.fail();
                    }
                    let mut encoded: Vec<&MetalCmd> = recycle(std::mem::take(&mut scratch.compute_encoded));
                    encoded.extend(cmds.iter().zip(&grids)
                        .filter(|(_, grid)| **grid != DispatchGrid::Dropped)
                        .map(|(cmd, _)| *cmd));
                    if encoded.is_empty() && !ops[start..i].iter().any(|op| matches!(op, MetalOp::SkinFill(_))) {
                        if let Some(at) = first_write {
                            // Edge writes would fold again: their blits.
                            if compute_fold::enabled() { writes_split_until = i; }
                            i = at;
                        }
                        continue;
                    }
                    let concurrent_mode = concurrent_choice.ok();
                    let concurrent = single_concurrent || concurrent_mode.is_some();
                    frame_profile::count(FrameCounter::CsMultiEncoders, u64::from(encoded.len() >= 2));
                    match concurrent_choice {
                        Ok(_) => frame_profile::count(FrameCounter::CsConcurrentEncoders, 1),
                        Err(SerialCs::NotOnly) => frame_profile::count(FrameCounter::CsSerialNotOnly, 1),
                        Err(SerialCs::Skipped) => frame_profile::count(FrameCounter::CsSerialSkipped, 1),
                        Err(SerialCs::Off | SerialCs::Single | SerialCs::WriteParts) => {}
                    }
                    const EMPTY_BINDING: [u8; size_of::<DescriptorEntry>()] = [0; size_of::<DescriptorEntry>()];
                    // What the staging rings held before this pass's tops and
                    // tables: given back if the bridge refuses a pass that took
                    // writes, before it is encoded again.
                    let staged_before = (next_table.get(), next_byte.get(), compute_byte_budget);
                    let mut tops: Vec<ComputeTop<'_>> = recycle(std::mem::take(&mut scratch.compute_tops));
                    encode_phases::split(&mut rest_clock, EncodeNested::PostInterval);
                    let mut dedup = metal_stage_dedup::StageDedup::new(stage_dedup);
                    tops.extend(cmds.iter().zip(&grids).map(|(cmd, grid)| {
                        if *grid == DispatchGrid::Dropped || cmd.top.is_empty() {
                            return ComputeTop::Inline(std::borrow::Cow::Borrowed(&EMPTY_BINDING));
                        }
                        let bytes = cmd.top.len().max(16).next_multiple_of(16);
                        // The budget gates only a fresh copy: a reused offset costs no bytes.
                        let ring = dedup.top(TopKind::Compute, true, &cmd.top, &cmd.tables, &cmd.const_windows, || {
                            if bytes > compute_byte_budget {
                                return None;
                            }
                            let offset = push_bytes(&cmd.top)?;
                            compute_byte_budget -= bytes;
                            push_tables(TopDestination::Ring { offset, len: cmd.top.len() }, &cmd.tables, &cmd.const_windows);
                            Some(offset)
                        });
                        if let Some(offset) = ring {
                            return ComputeTop::Ring(offset);
                        }
                        let mut top = std::borrow::Cow::Borrowed(cmd.top.as_slice());
                        if !cmd.tables.is_empty() || !cmd.const_windows.is_empty() {
                            push_tables(TopDestination::Inline(top.to_mut()), &cmd.tables, &cmd.const_windows);
                        }
                        ComputeTop::Inline(top)
                    }));
                    drop(dedup);
                    encode_phases::split(&mut rest_clock, EncodeNested::Stage);
                    let data_buf = data_guard.as_ref().map(|r| &r.buffer);
                    let mut state = ComputePassState { offset_rebind, ..Default::default() };
                    // Title barriers keep their place among the dispatches.
                    let mut plan = std::mem::take(&mut scratch.compute_plan);
                    let mut compute_batch_plans = Vec::new();
                    let mut grouped_grids = None;
                    // `VICTORY_METAL_INDIRECT_BATCH_V2`: the rule is the serial one of a plain serial encoder.
                    let mut batch_v2 = false;
                    // The batch plan's own steps, inside `BatchPlan`.
                    let mut batch_clock = rest_clock;
                    let batch_rule = if grids.iter().filter(|&&grid| grid == DispatchGrid::Indirect).count() >= 2 {
                        let markers = concurrent_mode == Some(ConcurrentCs::Markers);
                        let early = grids.iter().any(|grid| matches!(grid, DispatchGrid::IndirectEarly | DispatchGrid::IndirectSite));
                        let base = compute_xlate_batch_rule(
                            markers,
                            concurrent,
                            xlate_batch,
                            rt_xlate,
                            early,
                            grids.contains(&DispatchGrid::IndirectSite),
                            skip_empty.batches(&first.shader.hash),
                            || cmds.iter().any(|cmd| cmd.shader.is_ray_resolve()),
                        );
                        let (rule, v2) = indirect_batch_v2::rule(base, batch_v2_mode, markers || concurrent || early);
                        batch_v2 = v2;
                        rule
                    } else {
                        None
                    };
                    // Whether the batches below are ray-resolve ones (counted apart).
                    let rt_batching = batch_rule.is_some_and(|(_, ray)| ray);
                    if let Some((batch_mode, ray)) = batch_rule {
                        let list = write_list(ray, rt_resolve_exact, batch_v2, rescued_mode, metal_ccs_hazards::rescuer_live);
                        let prove_backing = !ray && concurrent_mode != Some(ConcurrentCs::Markers);
                        let accesses = self.compute_batch_accesses(&ops[start..i], &grids, &window_entries, list, prove_backing);
                        encode_phases::split(&mut batch_clock, EncodeNested::BatchAccesses);
                        let (groups, stats) = compute_indirect_batches(&accesses);
                        // A batch headed at an interval site is dropped and merges nothing.
                        let groups: Vec<_> = translated_batches(&grids, groups).collect();
                        encode_phases::split(&mut batch_clock, EncodeNested::BatchGroups);
                        let groups = if batch_v2 { indirect_batch_v2::verified(&accesses, groups) } else { groups };
                        let merged = groups.iter().map(|range| batch_merges(&accesses, range.clone())).sum();
                        frame_profile::count(FrameCounter::XlateWouldMerge, merged);
                        frame_profile::count(FrameCounter::XlateSplitBoundary, stats.split_boundary);
                        frame_profile::count(FrameCounter::XlateSplitUnknown, stats.split_unknown);
                        frame_profile::count(FrameCounter::XlateSplitWriter, stats.split_writer);
                        frame_profile::count(FrameCounter::XlateShadowConflicts, stats.shadow_conflicts);
                        if ray {
                            frame_profile::count(FrameCounter::RtXlateWouldMerge, merged);
                        }
                        if let Some(translator) = translator {
                            for range in groups {
                                compute_batch_plans.push((range.clone(), translator.plan_site(&translated[range])));
                            }
                        }
                        if batch_v2 {
                            // What each group saves against one translation before each dispatch.
                            let (mut avoided, mut saved) = (0, 0);
                            for (range, site) in &compute_batch_plans {
                                let singles: u64 = translated[range.clone()].iter().flatten().map(|batch| batch.dispatch_stats().helpers).sum();
                                let batched = if site.stats().calls == 0 { singles } else { site.stats().helpers };
                                avoided += singles.saturating_sub(1);
                                saved += singles.saturating_sub(batched);
                            }
                            indirect_batch_v2::note(batch_mode, compute_batch_plans.len() as u64, avoided, saved);
                        }
                        if batch_mode == IndirectXlateBatch::On && !compute_batch_plans.is_empty() {
                            let mut grouped = grids.clone();
                            for (range, _) in &compute_batch_plans {
                                for grid in &mut grouped[range.start + 1..range.end] {
                                    if *grid == DispatchGrid::Indirect {
                                        // The dispatch still uses its indirect grid below;
                                        // only its translation already ran at the batch head.
                                        *grid = DispatchGrid::Direct;
                                    }
                                }
                            }
                            grouped_grids = Some(grouped);
                        }
                        encode_phases::split(&mut batch_clock, EncodeNested::BatchVerifySite);
                    } else {
                        encode_phases::restart(&mut batch_clock);
                    }
                    let planning_grids = grouped_grids.as_deref().unwrap_or(&grids);
                    fill_title_pass_plan(&ops[start..i], start, cmds.len(), planning_grids, concurrent, concurrent_mode.is_some(), &mut plan);
                    encode_phases::split(&mut batch_clock, EncodeNested::BatchFill);
                    encode_phases::split(&mut rest_clock, EncodeNested::BatchPlan);
                    let (mut direct_routes, direct_epoch) = direct_indirect_routes(&cmds, &mut translated, &plan, concurrent,
                        concurrent_mode, grouped_grids.is_some().then_some(&compute_batch_plans[..]), cur_frame, light_trace.is_some());
                    // A direct dispatch's translation fence, left out.
                    let mut skip_fence = false;
                    // G2: the dry wave plan; under `1` its batched plan replaces `plan`.
                    let mut xlate_waves = xlate_mode.and_then(|mode| self.hazard_xlate_plan(mode, &first.shader.hash, scope_head, &ops[start..i], start,
                        &cmds, &grids, &translated, &direct_routes, access_memo.as_mut(), &window_entries, xlate_wave::Collects { backed, rt: rt_wave, sole }, &mut plan));
                    let class_census = concurrent_cs.indirect_census(&first.shader.hash)
                        .then(|| metal_indirect_classes::RunCensus::of(metal_indirect_classes::run_items(&ops[start..i], &grids)));
                    if let (Some(passes), Some(mut shadow_grids)) = (shadow_passes, shadow_grids) {
                        // In shadow mode, `joins_across_write` may have merged
                        // particle passes with unrelated dispatches across
                        // kept ops; live mode splits there, so plan each pass
                        // live mode would have encoded, under its own head.
                        for pass in passes {
                            let shadow_ops = &ops[start + pass.ops.start..start + pass.ops.end];
                            let (c0, shadow_cmds) = (pass.cmds.start, &cmds[pass.cmds.clone()]);
                            let shadow_grids = &mut shadow_grids[pass.cmds];
                            let head = &shadow_cmds[0].shader.hash;
                            if !concurrent_cs.shadow_head(head) {
                                continue;
                            }
                            let shadow_encoded = shadow_grids.iter().filter(|&&g| g != DispatchGrid::Dropped).count();
                            let run_shadow = if shadow_ops.iter().copied().any(kept_kind) {
                                concurrent_cs.hazards_shadow_across_writes(head, parts_between_writes(shadow_ops, shadow_grids))
                            } else {
                                concurrent_cs.hazards_shadow(shadow_encoded, head)
                            };
                            if !run_shadow {
                                continue;
                            }
                            // What `1` would plan, counted; the encoder is unchanged.
                            // The live chooser with the particle switch on says
                            // whether `1` would order this encoder by hazards.
                            let pass_backed = concurrent_cs.proves_backing(head) || metal_ccs_hazards::heap_resolve_backs_live();
                            // The dry wave's ray-resolve listing (`HazardWave::dry_for_head`).
                            let pass_rt = metal_ccs_hazards::rt_batch_head(head, true);
                            // The dry plan's sole-backing rule, as `1` takes it.
                            let pass_sole = super::metal_submit_plan::sole_backing_head(head, true);
                            // F2's memo holds accesses collected with the
                            // encoder's `backed`, `rt_wave` and live `sole`:
                            // another proof, listing or backing requirement
                            // collects anew.
                            let shares = super::metal_rt_resolve_scope::shares_memo((pass_backed, pass_rt, pass_sole), (backed, rt_wave, sole));
                            let mut memo = if shares { access_memo.as_mut() } else { None };
                            let (backed, rt_wave, sole) = (pass_backed, pass_rt, pass_sole);
                            // `1`'s list boundary barriers (Astra P2-P4), as
                            // title barriers of the pass: the hoist guard and
                            // the plan open a new interval there.
                            let splits = if list_splits.is_empty() { Vec::new() } else {
                                let ordinal = ops[..start + pass.ops.start].iter().filter(|op| matches!(op, MetalOp::Compute(_))).count();
                                super::metal_submit_plan::pass_list_splits(&list_splits, ordinal, shadow_cmds.len())
                            };
                            let split_barrier = MetalOp::UavBarrier(BarrierScope::all());
                            let split_ops;
                            let shadow_ops = if splits.is_empty() { shadow_ops } else {
                                split_ops = super::metal_submit_plan::with_list_barriers(shadow_ops, |op| matches!(op, MetalOp::Compute(_)), &splits, &split_barrier);
                                &split_ops[..]
                            };
                            let mut shadow_tally = metal_indirect_classes::PlanTally::default();
                            if shadow_grids.contains(&DispatchGrid::Indirect) {
                                let t = self.mark_interval_early(shadow_ops, shadow_grids, &mut scratch.overlap_guard, true, backed, rt_wave, &window_entries, memo.as_deref_mut(), sole, rolling_sites == XlateRollingSites::On);
                                shadow_tally.interval(t.hoisted, t.sites, t.overlap, t.unknown);
                            }
                            let mut shadow_plan = Vec::new();
                            fill_title_pass_plan(shadow_ops, start + pass.ops.start, shadow_cmds.len(), shadow_grids, true, true, &mut shadow_plan);
                            let mut wave = HazardWave::dry_for_head(head);
                            // The memo's accesses were listed as this wave lists them.
                            debug_assert_eq!(wave.rt_resolve_batch_on(), rt_wave);
                            let mut tally = EncoderHazards::for_encoder();
                            for &step in &shadow_plan {
                                match step {
                                    ComputeStep::Barrier => wave.clear(),
                                    ComputeStep::Dispatch(n) => {
                                        let c = shadow_cmds[n];
                                        let mut fresh = None;
                                        let access = self.collect_planned(memo.as_deref_mut(), &mut fresh, c, &window_entries, backed, rt_wave, sole);
                                        let records = match &c.grid {
                                            ComputeGrid::Direct(_) => 1,
                                            ComputeGrid::Indirect(_) => translated[c0 + n].as_ref().map_or(0, |batch| batch.records().count()),
                                        };
                                        for record in 0..records {
                                            hazard_dispatch(None, &mut wave, access, &mut tally, record > 0, &c.shader.hash, matches!(&c.grid, ComputeGrid::Indirect(_)));
                                        }
                                        // Its replacement kernels are fenced on both sides.
                                        if c.ambient.is_some() {
                                            wave.clear();
                                        }
                                    }
                                    ComputeStep::SkinFill(_) | ComputeStep::Translate(_) | ComputeStep::TranslateSite { .. }
                                    | ComputeStep::WriteBuffer { .. } => {}
                                }
                            }
                            metal_ccs_hazards::note_encoder(head, &tally);
                            if metal_ccs_hazards::members::enabled() {
                                metal_ccs_hazards::members::close(head, recording_frame());
                            }
                            if backed {
                                shadow_tally.hazards(&tally);
                                metal_indirect_classes::note_plan(head, &shadow_tally);
                            }
                        }
                    }
                    if let Some((head, dry_grids)) = scope_dry {
                        self.rt_scope_dry(head, ops, start, i, &cmds, dry_grids, &translated, &plan, concurrent, &list_splits,
                            &mut scratch.overlap_guard, &window_entries, rolling_sites == XlateRollingSites::On);
                    }
                    // The groups of each interval site, in plan order; they
                    // outlive the steps that encode them.
                    let site_plans: Vec<_> = plan.iter().filter_map(|step| match *step {
                        ComputeStep::TranslateSite { first, end } =>
                            Some(translator.expect("translated").plan_site(&translated[first..end])),
                        _ => None,
                    }).collect();
                    let mut site_plans = site_plans.iter();
                    // The helper dispatches of each value write and copy
                    // step, in plan order.
                    let write_plans: Vec<_> = if first_write.is_some() {
                        plan.iter().filter_map(|step| match *step {
                            ComputeStep::WriteBuffer { first, end } => Some(kept_in_cs_helpers(&ops[first..end])),
                            _ => None,
                        }).collect()
                    } else { Vec::new() };
                    // Steps of kept value writes or copies (`write_groups`),
                    // and of them those holding a value write (each a blit
                    // split `metal_write_in_cs` counts as saved).
                    let write_groups = write_plans.len() as u64;
                    let value_write_groups = write_plans.iter()
                        .filter(|helpers| helpers.iter().any(|helper| matches!(helper, KeptHelper::Write { .. })))
                        .count() as u64;
                    let mut write_plans = write_plans.iter();
                    encode_phases::split(&mut rest_clock, EncodeNested::PostPlan);
                    let mut steps: Vec<Compute<'_>> = recycle(std::mem::take(&mut scratch.compute_steps));
                    steps.reserve(plan.len() * 4);
                    let sky_update = std::cell::OnceCell::new();
                    // Backend dispatches this encoder adds, for the census.
                    let mut tally = dispatch_census::EncoderTally::default();
                    let mut xlate_passes = 0;
                    let mut xlate_sites = 0;
                    let mut xlate_batches = 0;
                    let mut xlate_batch_calls = 0;
                    let mut rt_xlate_batched = 0;
                    let mut rt_xlate_saved = 0;
                    let mut batch_plans = compute_batch_plans.iter().peekable();
                    let mut hazards = (concurrent_mode == Some(ConcurrentCs::Hazards)).then(|| HazardWave::for_head(scope_head));
                    debug_assert!(hazards.as_ref().is_none_or(|wave| wave.rt_resolve_batch_on() == rt_wave));
                    let mut hazard_tally = EncoderHazards::for_encoder();
                    // `VICTORY_METAL_CCS_HEAP_RESOLVE=shadow`: `1`'s plan of the encoder, counted only.
                    let mut heap_dry = hazards.as_ref().and_then(|_| metal_ccs_hazards::HeapResolveDry::for_head(scope_head));
                    // `VICTORY_METAL_CCS_HEAP_RESOLVE_V2`: its tally, and under `shadow` `1`'s plan of the encoder.
                    let v2_unbacked = !concurrent_cs.proves_backing(&first.shader.hash);
                    let mut heap_v2 = hazards.as_ref().and_then(|_| metal_ccs_hazards::HeapResolveV2Plan::for_head(scope_head, !v2_unbacked));
                    // `VICTORY_RT_USE_HEAPS`: declared before the encoder's first lifted dispatch.
                    let mut rt_used = crate::rt_use_heaps::EncoderOnce::default();
                    // E12 Part B (`shadow`): per-encoder GPU hash snapshot/verify slots.
                    let mut shadow_flight = super::metal_barrier_access::shadow_gpu::ShadowFlight::default();
                    let shadow_pso = (!shadow_access_entries.is_empty())
                        .then(super::metal_barrier_access::shadow_gpu::pipeline)
                        .flatten();
                    let mut shadow_slots: Vec<(usize, [u8; 16], [u8; 16])> = Vec::new();
                    let mut shadow_tracked_entries = Vec::new();
                    if shadow_pso.is_some() {
                        // Writer searches only feed the first 64 mismatch lines.
                        let detail_open = super::metal_barrier_access::shadow_mismatch_detail_open();
                        for entry in &shadow_access_entries {
                            if matches!(direct_routes.get(entry.dispatch_index), Some(direct_indirect::Route::Direct { .. })) {
                                continue;
                            }
                            if grids.get(entry.dispatch_index).copied() == Some(DispatchGrid::Dropped) {
                                continue;
                            }
                            if let ComputeGrid::Indirect(args) = &cmds[entry.dispatch_index].grid {
                                let meta = entry.into_slot_meta(
                                    super::metal_barrier_access::parse_head_hash(&cmds[entry.dispatch_index].shader.hash),
                                    detail_open
                                        .then(|| self.find_nearest_writer(&cmds, entry.snapshot_before, entry.dispatch_index, args, &mut scratch.overlap_guard))
                                        .flatten(),
                                );
                                if let Some((chunk_idx, slot)) = shadow_flight.alloc_slot(&self.device, meta) {
                                    let has_count = args.count.is_some();
                                    let snap_params = super::metal_barrier_access::shadow_gpu::encode_params(
                                        slot, args.stride, args.max_count, false, has_count,
                                    );
                                    let verify_params = super::metal_barrier_access::shadow_gpu::encode_params(
                                        slot, args.stride, args.max_count, true, has_count,
                                    );
                                    shadow_tracked_entries.push(*entry);
                                    shadow_slots.push((chunk_idx, snap_params, verify_params));
                                }
                            }
                        }
                    }
                    let mut shadow_tracker = super::metal_barrier_access::ShadowPlanTracker::new(shadow_tracked_entries);
                    for &step in &plan {
                        // E12 Part B (`shadow`): snapshot GPU argument bytes at the hoisted point
                        // right before the first step of `snapshot_before`.
                        if let Some(shadow_pso) = shadow_pso && shadow_tracker.has_snapshots(step) {
                            if concurrent && !steps.is_empty() && !matches!(steps.last(), Some(Compute::Barrier)) {
                                steps.push(Compute::Barrier);
                            }
                            let snap_start = steps.len();
                            shadow_tracker.take_snapshots(step, |idx, entry| {
                                let (chunk_idx, ref snap_params, _) = shadow_slots[idx];
                                if let ComputeGrid::Indirect(args) = &cmds[entry.dispatch_index].grid {
                                    super::metal_barrier_access::shadow_gpu::append_dispatch(
                                        shadow_pso,
                                        &args.buffer,
                                        args.offset,
                                        args.count.as_ref().map(|(b, o)| (b, *o)),
                                        shadow_flight.chunk(chunk_idx),
                                        snap_params,
                                        &mut steps,
                                    );
                                }
                            });
                            if concurrent {
                                steps.push(Compute::Barrier);
                            }
                            state.compact_helper_steps(&mut steps, snap_start, concurrent);
                        }
                        // A gate event since the plan sends a direct dispatch back to its translation.
                        if let ComputeStep::Translate(n) = step && let Some(route) = direct_routes.get_mut(n) {
                            *route = direct_indirect::confirm(*route, direct_epoch);
                        }
                        let n = match step {
                            ComputeStep::Barrier if std::mem::take(&mut skip_fence) => continue,
                            ComputeStep::Barrier => {
                                steps.push(Compute::Barrier);
                                if let Some(wave) = &mut hazards {
                                    wave.clear();
                                }
                                if let Some(dry) = &mut heap_dry { dry.clear(); }
                                if let Some(v2) = &mut heap_v2 { v2.clear(); }
                                continue;
                            }
                            ComputeStep::SkinFill(op) => {
                                let MetalOp::SkinFill(fill) = ops[op] else { unreachable!("planned skin fill") };
                                let start = steps.len();
                                if let Some(helper) = ambient.get_or_init(|| new_ambient(&self.device))
                                    && helper.append_skin_fill(&mut steps, fill) {
                                    state.compact_helper_steps(&mut steps, start, concurrent);
                                    if census_on { tally.helper(dispatch_census::Helper::SkinFill, native_dispatches(&steps[start..])); }
                                }
                                continue;
                            }
                            ComputeStep::Translate(n) if matches!(direct_routes.get(n), Some(direct_indirect::Route::Direct { .. })) => {
                                skip_fence = concurrent;
                                // The dispatch binds all it uses, so its translation can go back before it.
                                state.forget();
                                continue;
                            }
                            ComputeStep::Translate(n) => {
                                // E12 Part B (`shadow`): verify GPU argument bytes at the in-place point.
                                if let Some(shadow_pso) = shadow_pso && shadow_tracker.has_verifies(step) {
                                    if concurrent && !steps.is_empty() && !matches!(steps.last(), Some(Compute::Barrier)) {
                                        steps.push(Compute::Barrier);
                                    }
                                    let verify_start = steps.len();
                                    shadow_tracker.take_verifies(step, |idx, entry| {
                                        let (chunk_idx, _, ref verify_params) = shadow_slots[idx];
                                        if let ComputeGrid::Indirect(args) = &cmds[entry.dispatch_index].grid {
                                            super::metal_barrier_access::shadow_gpu::append_dispatch(
                                                shadow_pso,
                                                &args.buffer,
                                                args.offset,
                                                args.count.as_ref().map(|(b, o)| (b, *o)),
                                                shadow_flight.chunk(chunk_idx),
                                                verify_params,
                                                &mut steps,
                                            );
                                        }
                                    });
                                    if concurrent {
                                        steps.push(Compute::Barrier);
                                    }
                                    state.compact_helper_steps(&mut steps, verify_start, concurrent);
                                }
                                let batch = translated[n].as_ref().expect("planned for a translated dispatch");
                                let counter = clamps.as_ref().expect("prepared with the translations");
                                let start = steps.len();
                                let translator = translator.expect("translated");
                                let stats = if grouped_grids.is_some() && batch_plans.peek().is_some_and(|(range, _)| range.start == n) {
                                    let (range, site) = batch_plans.next().unwrap();
                                    let stats = translator.append_site(&translated[range.clone()], site, counter, &mut steps);
                                    xlate_batches += 1;
                                    xlate_batch_calls += stats.calls;
                                    if rt_batching {
                                        // What the same translations cost one before each dispatch.
                                        let singles: u64 = translated[range.clone()].iter().flatten()
                                            .map(|batch| batch.dispatch_stats().helpers).sum();
                                        rt_xlate_batched += stats.calls.saturating_sub(1);
                                        rt_xlate_saved += singles.saturating_sub(stats.helpers);
                                    }
                                    stats
                                } else {
                                    translator.append_steps(batch, counter, &mut steps);
                                    if super::metal_barrier_access::enabled()
                                        && let ComputeGrid::Indirect(args) = &cmds[n].grid
                                    {
                                        let ranges = args.title_ranges(DISPATCH_ARGS_BYTES);
                                        let head = barrier_heads.get(n).copied().unwrap_or(n);
                                        super::metal_barrier_access::note_break_dispatch(
                                            cur_frame,
                                            super::metal_barrier_access::parse_head_hash(&first.shader.hash),
                                            cmds.get(head).and_then(|c| c.barrier_access.as_ref()),
                                            cmds[n].barrier_access.as_ref(),
                                            ranges.as_deref().unwrap_or(&[]),
                                            || (args.args_memory, self.classify_no_info_write(&cmds, head, n, args, &mut scratch.overlap_guard)),
                                        );
                                    }
                                    batch.dispatch_stats()
                                };
                                xlate_passes += stats.helpers;
                                xlate_sites += 1;
                                frame_profile::note_indirect(&stats);
                                state.compact_helper_steps(&mut steps, start, concurrent);
                                if census_on { tally.helper(dispatch_census::Helper::IndirectArgs, native_dispatches(&steps[start..])); }
                                continue;
                            }
                            ComputeStep::TranslateSite { first, end } => {
                                let site_plan = site_plans.next().expect("a plan per site");
                                // G2 after a mismatch: every translation in place, no site.
                                if xlate_waves.as_mut().and_then(xlate_wave::Encoder::live).is_some_and(|live| !live.site(first, end)) {
                                    continue;
                                }
                                let counter = clamps.as_ref().expect("prepared with the translations");
                                let start = steps.len();
                                let stats = translator.expect("translated")
                                    .append_site(&translated[first..end], site_plan, counter, &mut steps);
                                frame_profile::note_indirect(&stats);
                                state.compact_helper_steps(&mut steps, start, concurrent);
                                if census_on { tally.helper(dispatch_census::Helper::IndirectArgs, native_dispatches(&steps[start..])); }
                                continue;
                            }
                            ComputeStep::WriteBuffer { .. } => {
                                // The plan fenced it on a concurrent encoder.
                                let start = steps.len();
                                for (k, helper) in write_plans.next().expect("a write plan per step").iter().enumerate() {
                                    // Two buffers may name the same memory, and
                                    // a copy may read what a write before it
                                    // stored: keep their order.
                                    if k != 0 && concurrent { steps.push(Compute::Barrier); }
                                    match helper {
                                        KeptHelper::Write { dst, params } => {
                                            use super::metal_write_in_cs::{DST_INDEX, PARAMS_INDEX};
                                            let pipeline = write_pipeline.expect("value writes kept with their kernel");
                                            steps.push(Compute::Pipeline { pipeline, threads_per_group: [1, 1, 1] });
                                            steps.push(Compute::Buffer { buffer: *dst, offset: 0, index: DST_INDEX });
                                            steps.push(Compute::Bytes { bytes: params, index: PARAMS_INDEX });
                                            steps.push(Compute::Dispatch { groups: [1, 1, 1] });
                                        }
                                        KeptHelper::Copy { src, src_offset, dst, dst_offset, params, groups } => {
                                            use super::metal_copy_in_cs::{DST_INDEX, PARAMS_INDEX, SRC_INDEX, THREADS_PER_GROUP};
                                            let pipeline = copy_pipeline.expect("buffer copies kept with their kernel");
                                            steps.push(Compute::Pipeline { pipeline, threads_per_group: [THREADS_PER_GROUP, 1, 1] });
                                            steps.push(Compute::Buffer { buffer: *dst, offset: *dst_offset, index: DST_INDEX });
                                            steps.push(Compute::Buffer { buffer: *src, offset: *src_offset, index: SRC_INDEX });
                                            steps.push(Compute::Bytes { bytes: params, index: PARAMS_INDEX });
                                            steps.push(Compute::Dispatch { groups: [*groups, 1, 1] });
                                        }
                                    }
                                }
                                if let Some(wave) = &mut hazards {
                                    wave.clear();
                                }
                                if let Some(dry) = &mut heap_dry { dry.clear(); }
                                if let Some(v2) = &mut heap_v2 { v2.clear(); }
                                state.compact_helper_steps(&mut steps, start, concurrent);
                                continue;
                            }
                            ComputeStep::Dispatch(n) => n,
                        };
                        // E12 Part B (`shadow`): verify GPU argument bytes before `Dispatch(n)` for
                        // any snapped record that had no standalone `ComputeStep::Translate(n)`
                        // (e.g. `grouped_grids` batch members or `TranslateSite` / G2 members).
                        if let Some(shadow_pso) = shadow_pso && shadow_tracker.has_verifies(step) {
                            if concurrent && !steps.is_empty() && !matches!(steps.last(), Some(Compute::Barrier)) {
                                steps.push(Compute::Barrier);
                            }
                            let verify_start = steps.len();
                            shadow_tracker.take_verifies(step, |idx, entry| {
                                let (chunk_idx, _, ref verify_params) = shadow_slots[idx];
                                if let ComputeGrid::Indirect(args) = &cmds[entry.dispatch_index].grid {
                                    super::metal_barrier_access::shadow_gpu::append_dispatch(
                                        shadow_pso,
                                        &args.buffer,
                                        args.offset,
                                        args.count.as_ref().map(|(b, o)| (b, *o)),
                                        shadow_flight.chunk(chunk_idx),
                                        verify_params,
                                        &mut steps,
                                    );
                                }
                            });
                            if concurrent {
                                steps.push(Compute::Barrier);
                            }
                            state.compact_helper_steps(&mut steps, verify_start, concurrent);
                        }
                        let c = cmds[n];
                        let mut fresh = None;
                        let access = if hazards.is_some() {
                            Some(self.collect_planned(access_memo.as_mut(), &mut fresh, c, &window_entries, backed, rt_wave, sole))
                        } else { None };
                        // G2 `1`: the first record is decided before the bindings, so a translation in place goes before them.
                        let prev_xlate_sites = xlate_sites;
                        let early = if let Some(live) = xlate_waves.as_mut().and_then(xlate_wave::Encoder::live)
                            && let Some((wave, access)) = hazards.as_mut().zip(access)
                            && (matches!(c.grid, ComputeGrid::Direct(_)) || translated[n].as_ref().is_some_and(|batch| batch.records().next().is_some()))
                        {
                            live.first_record(n, &mut hazard_xlate_batch::FirstRecord { n, cmd: c, access, steps: &mut steps, wave,
                                twins: (&mut heap_dry, &mut heap_v2), hazards: &mut hazard_tally, state: &mut state,
                                census: census_on.then_some(&mut tally), translator, translated: &translated, counter: clamps.as_ref(),
                                counts: (&mut xlate_passes, &mut xlate_sites) });
                            true
                        } else { false };
                        if early && xlate_sites > prev_xlate_sites
                            && super::metal_barrier_access::enabled()
                            && let ComputeGrid::Indirect(args) = &c.grid
                        {
                            let ranges = args.title_ranges(DISPATCH_ARGS_BYTES);
                            let head = barrier_heads.get(n).copied().unwrap_or(n);
                            super::metal_barrier_access::note_break_dispatch(
                                cur_frame,
                                super::metal_barrier_access::parse_head_hash(&first.shader.hash),
                                cmds.get(head).and_then(|cmd| cmd.barrier_access.as_ref()),
                                c.barrier_access.as_ref(),
                                ranges.as_deref().unwrap_or(&[]),
                                || (args.args_memory, self.classify_no_info_write(&cmds, head, n, args, &mut scratch.overlap_guard)),
                            );
                        }
                        crate::ab::note_encoded(c.pso.ab_side);
                        if state.pipeline_changed(c.pso.pso.handle(), c.pso.threadgroup) {
                            steps.push(Compute::Pipeline { pipeline: &c.pso.pso, threads_per_group: c.pso.threadgroup });
                        }
                        // The indirect translator uses these same slots. Rebind
                        // even absent heaps and arguments to clear its bindings.
                        for (heap, index) in [
                            (&c.heap, msc::DESCRIPTOR_HEAP_BIND_POINT),
                            (&c.sampler_heap, msc::SAMPLER_HEAP_BIND_POINT),
                        ] {
                            let binding = match heap {
                                Some(buffer) => ComputeBinding::Buffer((buffer.handle(), 0)),
                                None => ComputeBinding::Empty,
                            };
                            if state.binding_changed(index, binding) {
                                steps.push(match heap {
                                    Some(buffer) => Compute::Buffer { buffer, offset: 0, index },
                                    None => Compute::Bytes { bytes: &EMPTY_BINDING, index },
                                });
                            }
                        }
                        let index = msc::ARGUMENT_BUFFER_BIND_POINT;
                        match &tops[n] {
                            ComputeTop::Ring(offset) => {
                                let buffer = data_buf.expect("top was staged");
                                state.push_buffer(&mut steps, buffer, *offset, index);
                            }
                            ComputeTop::Inline(top) => {
                                if c.top.is_empty() {
                                    if state.binding_changed(index, ComputeBinding::Empty) {
                                        steps.push(Compute::Bytes { bytes: top, index });
                                    }
                                } else {
                                    state.invalidate_binding(index);
                                    steps.push(Compute::Bytes { bytes: top, index });
                                }
                            }
                        }
                        if let Some(set) = &c.rt_uses && rt_used.first() {
                            crate::rt_use_heaps::append_steps(set, &mut steps);
                        }
                        let heap_rule = heap_dry.as_ref().map(|_| self.hazard_access_heap_resolve(c, &window_entries, rt_wave, sole));
                        let v2_rule = heap_v2.as_ref().filter(|v2| v2.dry()).map(|_| self.hazard_access_heap_resolve_v2(c, &window_entries, backed, rt_wave, sole));
                        match &c.grid {
                            ComputeGrid::Direct(groups) => {
                                if let Some((wave, access)) = hazards.as_mut().zip(access) {
                                    if !early {
                                        hazard_dispatch(Some(&mut steps), wave, access, &mut hazard_tally, false, &c.shader.hash, false);
                                    }
                                    if let Some((dry, rule)) = heap_dry.as_mut().zip(heap_rule.as_ref()) {
                                        dry.record(access, rule, &c.shader.hash, false, false);
                                    }
                                    if let Some(v2) = &mut heap_v2 {
                                        v2.record(access, v2_rule.as_ref(), || metal_ccs_hazards::backing_unproven(access), &c.shader.hash, false, false);
                                    }
                                }
                                steps.push(Compute::Dispatch { groups: groups.map(u64::from) });
                            }
                            ComputeGrid::Indirect(args) if matches!(direct_routes.get(n), Some(direct_indirect::Route::Direct { .. })) => {
                                // Hazard-ordered encoders are never direct (`direct_indirect::eligible`).
                                steps.push(Compute::DispatchIndirect { buffer: &args.buffer, offset: args.offset });
                                if let direct_indirect::Route::Direct { fence_after: true, .. } = direct_routes[n] { steps.push(Compute::Barrier); }
                            }
                            ComputeGrid::Indirect(_) => {
                                let batch = translated[n].as_ref().expect("planned for a translated dispatch");
                                for (k, record) in batch.records().enumerate() {
                                    if let Some((wave, access)) = hazards.as_mut().zip(access) {
                                        if !(early && k == 0) {
                                            let decision = hazard_dispatch(Some(&mut steps), wave, access, &mut hazard_tally, k > 0, &c.shader.hash, true);
                                            if let Some(live) = xlate_waves.as_mut().and_then(xlate_wave::Encoder::live) {
                                                live.decided(n, k, decision);
                                            }
                                        }
                                        if let Some((dry, rule)) = heap_dry.as_mut().zip(heap_rule.as_ref()) {
                                            dry.record(access, rule, &c.shader.hash, true, k > 0);
                                        }
                                        if let Some(v2) = &mut heap_v2 {
                                            v2.record(access, v2_rule.as_ref(), || metal_ccs_hazards::backing_unproven(access), &c.shader.hash, true, k > 0);
                                        }
                                    }
                                    steps.push(Compute::DispatchIndirect { buffer: record.buffer, offset: record.args_offset });
                                }
                            }
                        }
                        if let Some(access) = fresh.take() {
                            access.recycle();
                        }
                        if let Some(dispatch) = &c.ambient {
                            let helper = ambient.get_or_init(|| new_ambient(&self.device));
                            if let Some(helper) = helper {
                                let start = steps.len();
                                if helper.append_after_dispatch(&mut steps, dispatch, &sky_update) {
                                    if concurrent {
                                        // These replacement kernels were written for a serial encoder.
                                        // Order their dispatches, including the next title consumer.
                                        let tail = steps.split_off(start);
                                        if let Some(wave) = &mut hazards {
                                            // ... and their first after the title dispatch they follow.
                                            steps.push(Compute::Barrier);
                                            wave.clear();
                                        }
                                        if let Some(dry) = &mut heap_dry { dry.clear(); }
                                        if let Some(v2) = &mut heap_v2 { v2.clear(); }
                                        let mut dispatched = false;
                                        for step in tail {
                                            if matches!(step, Compute::Barrier) { dispatched = false; }
                                            if matches!(step, Compute::Dispatch { .. } | Compute::DispatchIndirect { .. }) {
                                                if dispatched { steps.push(Compute::Barrier); }
                                                dispatched = true;
                                            }
                                            steps.push(step);
                                        }
                                        steps.push(Compute::Barrier);
                                        if let Some(wave) = &mut hazards {
                                            wave.clear();
                                        }
                                        if let Some(dry) = &mut heap_dry { dry.clear(); }
                                        if let Some(v2) = &mut heap_v2 { v2.clear(); }
                                    }
                                    state.compact_helper_steps(&mut steps, start, concurrent);
                                    if census_on { tally.helper(dispatch_census::Helper::Ambient, native_dispatches(&steps[start..])); }
                                }
                            }
                        }
                        // `VICTORY_RT_GPU_PROBE`: they write only their own records, so no
                        // title dispatch orders against them; the next one rebinds.
                        if let Some(launch) = &c.rt_probe {
                            let start = steps.len();
                            crate::rt_gpu_probe::append_steps(launch, &mut steps);
                            state.compact_helper_steps(&mut steps, start, concurrent);
                        }
                    }
                    scratch.compute_plan = plan;
                    if let Some(dry) = heap_dry {
                        dry.finish(hazard_tally.barriers);
                    }
                    if let Some(v2) = heap_v2 {
                        v2.finish(hazard_tally.barriers);
                    }
                    if let Some(encoder) = xlate_waves.take() {
                        encoder.finish(hazard_tally.dispatches, hazard_tally.concurrent, hazard_tally.barriers);
                    }
                    if hazards.is_some() {
                        metal_ccs_hazards::note_encoder(&first.shader.hash, &hazard_tally);
                        if metal_ccs_hazards::members::enabled() {
                            metal_ccs_hazards::members::close(&first.shader.hash, recording_frame());
                        }
                        plan_tally.hazards(&hazard_tally);
                        particle_batch_elided += hazard_tally.particle_batch_elided;
                    }
                    if let Some(census) = &class_census {
                        metal_indirect_classes::note_encoder(&first.shader.hash, census, forced.then_some(&plan_tally));
                    }
                    frame_profile::count(FrameCounter::XlatePasses, xlate_passes);
                    frame_profile::count(FrameCounter::XlateBarriers, if concurrent { xlate_sites * 2 } else { 0 });
                    frame_profile::count(FrameCounter::XlateBatches, xlate_batches);
                    frame_profile::count(FrameCounter::XlateBatchCalls, xlate_batch_calls);
                    frame_profile::count(FrameCounter::RtXlateBatched, rt_xlate_batched);
                    frame_profile::count(FrameCounter::RtXlateSavedPasses, rt_xlate_saved);
                    let mut skin_end = i;
                    if !isolate_sample && sky_capture.is_none() && !writer_dispatch && !shader_capture {
                        while let Some(MetalOp::SkinFill(fill)) = ops.get(skin_end).copied() {
                            let Some(helper) = ambient.get_or_init(|| new_ambient(&self.device)) else { break };
                            let start = steps.len();
                            if !helper.append_skin_fill(&mut steps, fill) { break; }
                            if hazards.is_some() {
                                // Hazard order trusts no title barrier: fence the
                                // fill from the dispatches on both sides.
                                if !matches!(steps[..start].last(), Some(Compute::Barrier)) {
                                    steps.insert(start, Compute::Barrier);
                                }
                                steps.push(Compute::Barrier);
                            }
                            state.compact_helper_steps(&mut steps, start, concurrent);
                            if census_on { tally.helper(dispatch_census::Helper::SkinFill, native_dispatches(&steps[start..])); }
                            skin_end += 1;
                        }
                    }
                    // Both sets of translations enter this same encoder; the
                    // incoming ordering boundary was already installed above.
                    let next_translations = next_translations.filter(|_| translator.is_some() || self.order_indirect(&mut passes).is_ok());
                    if let Some((translator, batches)) = &next_translations {
                        let counter = clamps.as_ref().expect("prepared with translations");
                        if concurrent {
                            steps.push(Compute::Barrier);
                        }
                        let start = steps.len();
                        let plan = next_plan.as_ref().expect("planned with the translations");
                        frame_profile::note_indirect(&translator.append_site(batches, plan, counter, &mut steps));
                        state.compact_helper_steps(&mut steps, start, concurrent);
                        if census_on { tally.helper(dispatch_census::Helper::IndirectArgs, native_dispatches(&steps[start..])); }
                    }
                    if concurrent_mode == Some(ConcurrentCs::EveryDispatch) {
                        fence_each_dispatch(&mut steps, Compute::Barrier, compute_command_kind);
                    }
                    if hazards.as_ref().is_some_and(HazardWave::batch_pending) && !matches!(steps.last(), Some(Compute::Barrier)) {
                        steps.push(Compute::Barrier);
                        frame_profile::count(FrameCounter::CcsHazardBarriers, 1);
                    }
                    if concurrent_mode.is_some() && frame_profile::enabled() {
                        frame_profile::count(FrameCounter::CsConcurrentUnbarriered, unbarriered_dispatches(steps.iter().map(compute_command_kind)));
                    }
                    compute_passes += 1;
                    let label = gpu_fault_info().then(|| format!("dispatches={} first_cs={}", encoded.len(), first.shader.hash));
                    let writer_pass = scene_writers.as_deref_mut().map(|probe| {
                        if matches!(sky_capture, Some(super::metal_fx::sky_probe::Pass::Composite)) && !encoded.is_empty() {
                            probe.composite(self, first);
                        }
                        probe.compute_batch(self, &encoded)
                    });
                    let writer_traced = scene_writers.as_deref_mut().zip(writer_pass.as_ref())
                        .is_some_and(|(probe, info)| probe.before(self, &mut passes, info));
                    if let (Some(pass), Some((selection, order))) = (sky_capture, sky_selection) {
                        sky_probe.claim(selection, cur_frame, pass);
                        all_ok.require(passes.flush() == 0);
                        order.barrier(&cb);
                        sky_probe.capture(self, &cb, selection, cur_frame, first, pass, true);
                        order.barrier(&cb);
                    }
                    // A drop or bounded record since the plan puts the direct dispatches' translations back.
                    // Run BEFORE `single_native_dispatch` / `capture_pre` so shader capture sees the final step list.
                    if !direct_indirect::handoff(&direct_routes, direct_epoch) {
                        let direct: Vec<(*const Buffer, usize)> = direct_routes.iter().enumerate()
                            .filter(|(_, route)| matches!(route, direct_indirect::Route::Direct { .. }))
                            .filter_map(|(n, _)| match &cmds[n].grid { ComputeGrid::Indirect(args) => Some((&args.buffer as *const Buffer, n)), _ => None })
                            .collect();
                        let counter = clamps.as_ref().expect("prepared with the translations");
                        let translator = translator.expect("translated");
                        direct_indirect::revert(&mut steps, |step| match step {
                            Compute::DispatchIndirect { buffer, .. } => direct.iter().find(|(at, _)| std::ptr::eq(*at, *buffer)).map(|&(_, n)| n),
                            _ => None,
                        }, |n, out| {
                            let (c, batch) = (cmds[n], translated[n].as_ref().expect("planned for a translated dispatch"));
                            let mut translation = Vec::new();
                            translator.append_steps(batch, counter, &mut translation);
                            // A serial encoder takes no fence (`compact_helper_steps`).
                            out.extend(translation.into_iter().filter(|step| concurrent || !matches!(step, Compute::Barrier)));
                            if concurrent { out.push(Compute::Barrier); }
                            out.push(Compute::Pipeline { pipeline: &c.pso.pso, threads_per_group: c.pso.threadgroup });
                            for (heap, index) in [(&c.heap, msc::DESCRIPTOR_HEAP_BIND_POINT), (&c.sampler_heap, msc::SAMPLER_HEAP_BIND_POINT)] {
                                out.push(match heap {
                                    Some(buffer) => Compute::Buffer { buffer, offset: 0, index },
                                    None => Compute::Bytes { bytes: &EMPTY_BINDING, index },
                                });
                            }
                            let index = msc::ARGUMENT_BUFFER_BIND_POINT;
                            out.push(match &tops[n] {
                                ComputeTop::Ring(offset) => Compute::Buffer { buffer: data_buf.expect("top was staged"), offset: *offset, index },
                                ComputeTop::Inline(top) => Compute::Bytes { bytes: top, index },
                            });
                            out.extend(batch.records().map(|record| Compute::DispatchIndirect { buffer: record.buffer, offset: record.args_offset }));
                        });
                        if concurrent_mode == Some(ConcurrentCs::EveryDispatch) {
                            fence_each_dispatch(&mut steps, Compute::Barrier, compute_command_kind);
                        }
                    }
                    // Only scan steps when profiling or shader capture is armed (zero steady-state scan).
                    let dispatch_sample = dispatch_sample.filter(|_| {
                        encoded.len() == 1
                            && steps.iter().filter(|step| matches!(step,
                                Compute::Dispatch { .. } | Compute::DispatchIndirect { .. })).count() == 1
                    });
                    let ab_sample = ab_sample.filter(|_| encoded.len() == 1);
                    if let Some(sample) = dispatch_sample && dispatch_constants::enabled() {
                        if let Some(readback) = dispatch_constants::capture(self, &mut passes, first, sample) {
                            readbacks.push(CaptureReadback::DispatchConstants(readback));
                        } else {
                            tracing::warn!(frame = sample.frame, hash = %first.shader.hash, ordinal = sample.ordinal, "[vm-gpuprof-dispatch-cbv] unavailable");
                        }
                    }
                    let single_title_dispatch = shader_capture
                        && encoded.len() == 1
                        && first.ambient.is_none()
                        && super::metal_shader_capture::count_title_dispatches(&steps, first.pso.pso.handle()) == 1;
                    let mut shader_capture_pending = if single_title_dispatch {
                        let top_slice: &[u8] = match tops.first() {
                            Some(ComputeTop::Inline(bytes)) => bytes.as_ref(),
                            Some(ComputeTop::Ring(offset)) => data_guard
                                .as_ref()
                                .filter(|ring| (*offset as usize).saturating_add(first.top.len()) <= ring.capacity)
                                // SAFETY: `data_guard` is locked and `offset..offset+len` was written in this pass.
                                .map_or(first.top.as_slice(), |ring| unsafe {
                                    std::slice::from_raw_parts(ring.ptr.add(*offset as usize), first.top.len())
                                }),
                            None => first.top.as_slice(),
                        };
                        super::metal_shader_capture::capture_pre(
                            self, &mut passes, first, three_d_frame_count(), top_slice, &steps,
                        )
                    } else { None };
                    let mark = gpu_profile::mark(&cb);
                    // Ambient textures, translations and depth freshness have
                    // immediate success-dependent state. Finish those passes
                    // while their owners and the original error path are live.
                    // Kept value writes publish their CPU value (and kept
                    // copies their lost-write notes) once the bridge
                    // accepted the encoder, as their blit did.
                    encode_phases::split(&mut rest_clock, EncodeNested::Steps);
                    let eager = writer_traced || sky_capture.is_some() || shader_capture_pending.is_some() || !passes.is_batching() || sky_update.get().is_some() || next_translations.is_some()
                        || depth_access.has_shadow_reads() || !depth_access.writes().is_empty()
                        || (!writeback_heaps.is_empty() && cmds.iter().any(|cmd| cmd.pso.image_stores))
                        || write_groups != 0
                        || !shadow_flight.is_empty();
                    // The memory order barriers the writes' and copies' blit
                    // had on both sides, now around the encoder that holds
                    // them.
                    let write_order = memory_order(&self.device).filter(|_| write_groups != 0);
                    if let Some(order) = write_order { order.batch_barrier(&mut passes); }
                    // SAFETY: ops, the locked data ring, indirect arena,
                    // translator and clamp counter outlive this fragment. The
                    // ambient helper's mutable sky state is consumed eagerly.
                    // Inline options and top-level bytes are copied at queue time.
                    unsafe { passes.compute_with_live_objects(&steps, concurrent, label.as_deref()) };
                    let encoded_pass = !eager || passes.finish_last();
                    encode_phases::split(&mut rest_clock, EncodeNested::Record);
                    encode_phases::eager_flush(eager);
                    if let Some(order) = write_order { order.batch_barrier(&mut passes); }
                    let indirect_dispatches = steps.iter().filter(|step| matches!(step, Compute::DispatchIndirect { .. })).count();
                    let step_counts = (census_on || mark.is_some()).then(|| (native_dispatches(&steps),
                        steps.iter().filter(|step| matches!(step, Compute::Barrier | Compute::BufferBarrier)).count() as u64));
                    // The steps borrow the sky update and the ambient helper.
                    scratch.compute_steps = recycle(steps);
                    if encoded_pass {
                        if !shadow_flight.is_empty() {
                            shadow_flight.unverified = shadow_tracker.unverified();
                            readbacks.push(CaptureReadback::IndirectAccessShadow {
                                frame: cur_frame,
                                flight: shadow_flight,
                            });
                        }
                        if write_groups != 0 {
                            let (mut kept, mut kept_copies, mut copied) = (0, 0, 0);
                            for op in &ops[start..i] {
                                match op {
                                    MetalOp::WriteBuffer { address, value, bytes, .. } => {
                                        // Noted for crash reports once the buffer is committed.
                                        writes.push(MemoryWrite::value(*address as usize, *bytes, *value).noted_at_commit());
                                        kept += 1;
                                    }
                                    MetalOp::CopyBuffer { ranges, len, .. } => {
                                        if super::metal_invalid_writes::enabled() {
                                            // What the copy writes into guest memory, should this buffer never be committed.
                                            writes.push(MemoryWrite::lost(
                                                super::metal_invalid_writes::Lost::CopyBuffer, ranges.dst.0, ranges.dst.1 - ranges.dst.0));
                                        }
                                        kept_copies += 1;
                                        copied += *len;
                                    }
                                    _ => {}
                                }
                            }
                            if kept != 0 { super::metal_write_in_cs::note(kept, value_write_groups, 0); }
                            if kept_copies != 0 { super::metal_copy_in_cs::note(kept_copies, copied, 0); }
                        }
                        if first_write.is_some() { blit_fallback = fallback_gap; }
                        if let Some((_, batches)) = next_translations {
                            hoisted.hoist(draw_start, draw_start + following, batches);
                        }
                        let why = if skin_end > i {
                            EncoderBreak::ComputeNext(ops.get(skin_end).copied().map_or(OpTag::End, MetalOp::tag))
                        } else { compute_break };
                        encoder_break(why, 1);
                        frame_profile::note_pass(&cb, 'c', &first.shader.hash);
                        let compute_head = gpu_profile::head(&first.shader.hash);
                        gpu_profile::note_title(&cb, mark, EncoderClass::Title, (compute_head, 0), 0, encoded.len());
                        deps_census::note_compute_pass(self, &cb, mark, &cmds, compute_head, &window_entries,
                            concurrent_cs.proves_backing(&first.shader.hash), rt_wave);
                        // Kept copies bring the copy traffic their blit carried.
                        if write_groups != 0 { gpu_profile::note_kept_copies(&cb, mark, || kept_copy_bytes(&ops[start..i])); }
                        if let Some((dispatch_steps, barriers)) = step_counts {
                            let title_grids = || cmds.iter().zip(&grids).enumerate().filter_map(|(n, (cmd, grid))| match (grid, &cmd.grid) {
                                (DispatchGrid::Direct, ComputeGrid::Direct(groups)) => Some((cmd, dispatch_census::TitleGrid::Direct(*groups))),
                                (DispatchGrid::Indirect | DispatchGrid::IndirectEarly | DispatchGrid::IndirectSite, _) => Some((cmd, dispatch_census::TitleGrid::Indirect {
                                    records: translated[n].as_ref().map_or(0, |batch| batch.records().count() as u64),
                                })),
                                _ => None,
                            });
                            let title_records: u64 = title_grids().map(|(_, grid)| match grid {
                                dispatch_census::TitleGrid::Direct(_) => 1,
                                dispatch_census::TitleGrid::Indirect { records } => records,
                            }).sum();
                            gpu_profile::note_helpers(&cb, mark, dispatch_steps.saturating_sub(title_records));
                            if census_on {
                                dispatch_census::record(|census| {
                                    for (cmd, grid) in title_grids() {
                                        census.title(&cmd.shader.hash, grid);
                                    }
                                    census.compute_encoder(encoded.len(), title_records, dispatch_steps, barriers, concurrent, &tally);
                                    census.profile_dispatches(encoded.len() as u64);
                                });
                            }
                        }
                        if let Some(sample) = dispatch_sample {
                            gpu_profile::note_dispatch(&cb, mark, sample);
                        }
                        if let Some(sample) = ab_sample {
                            gpu_profile::note_ab_dispatch(&cb, mark, sample);
                        }
                        if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()).filter(|_| writer_traced) {
                            probe.after(self, &mut passes, info, true);
                        }
                        if let Some(pending) = shader_capture_pending.take()
                            && let Some(readback) = super::metal_shader_capture::capture_post(self, &mut passes, pending)
                        {
                            readbacks.push(CaptureReadback::ShaderCapture(Box::new(readback)));
                        }
                        if let (Some(pass), Some((selection, order))) = (sky_capture, sky_selection) {
                            order.barrier(&cb);
                            sky_probe.capture(self, &cb, selection, cur_frame, first, pass, false);
                            order.barrier(&cb);
                        }
                        i = skin_end;
                        if let Some(update) = sky_update.into_inner()
                            && let Some(Some(helper)) = ambient.get_mut()
                        {
                            helper.finish_sky_update(update);
                        }
                        INDIRECT_DISPATCHES.fetch_add(indirect_dispatches as u64, Ordering::Relaxed);
                        frame_profile::count(FrameCounter::Dispatches, encoded.len() as u64);
                        if let Some(trace) = trace.as_deref_mut() {
                            trace.compute(&ops[start..i], indirect_dispatches);
                        }
                        if let Some(trace) = light_trace.as_deref_mut() {
                            trace.compute(self, &mut passes, &mut readbacks, &cmds, &translated);
                        }
                        trace_depth_shadow_marks(depth_trace, "compute", &mut depth_resolver, &depth_heaps, depth_access.writes(),
                            encoded.iter().map(|cmd| DepthBinding::for_compute(cmd)));
                        depth_encoding.shadow_accessed_view(&depth_access.view());
                        for cmd in &encoded {
                            if cmd.pso.image_stores
                                && let Some(slots) = &cmd.depth_images.writes
                                && let Some(views) = cmd.heap.as_ref().and_then(|heap| writeback_heaps.get(&heap.handle()))
                            {
                                for view in slots.iter().filter_map(|slot| views.get(slot)) {
                                    writeback_targets.add(view);
                                }
                            }
                        }
                    } else if write_groups != 0 {
                        // The bridge refused the encoder that held the writes
                        // or copies, the buffer still usable (a stand-in):
                        // encode the run again split at them, so they take
                        // their blits and each part its own encoder, as
                        // without the levers. A part that fails again is
                        // dropped then.
                        // The refused encoder's stand-in holds only its fences,
                        // so nothing reads what it staged: the parts stage again
                        // from there and never run out of ring for their tables.
                        let (table, byte, budget) = staged_before;
                        next_table.set(table);
                        next_byte.set(byte);
                        compute_byte_budget = budget;
                        note_kept_retry(&ops[start..i]);
                        writes_split_until = i;
                        i = start;
                    } else {
                        for cmd in &encoded {
                            metal_telemetry::record(DropKind::Compute, Some(&cmd.shader.hash), "compute encoder failed", 1);
                        }
                        all_ok.fail();
                    }
                    scratch.compute_tops = recycle(tops);
                    scratch.compute_encoded = recycle(encoded);
                    scratch.compute_grids = grids;
                    scratch.compute_op_indices = compute_op_indices;
                    scratch.compute_cmds = recycle(cmds);
                    if let Some(mut memo) = access_memo.filter(fast_compute_plan::AccessMemo::is_kept) {
                        if super::metal_compute_encode_v2::enabled() {
                            super::metal_compute_encode_v2::note_memo(memo.computed, memo.reused);
                        }
                        if super::metal_compute_encode_v3::enabled() {
                            super::metal_compute_encode_v3::note_memo(memo.reused);
                        }
                        memo.drain(|access| {
                            if let Some(leftover) = scratch.e5_sub_compute.reclaim_access(access) {
                                leftover.recycle();
                            }
                        });
                        memo.trim(ACCESS_MEMO_ROOM);
                        scratch.access_memo = Some(memo);
                    } else if super::metal_compute_encode_v3::enabled() {
                        super::metal_compute_encode_v3::maybe_log();
                    }
                    encode_phases::split(&mut rest_clock, EncodeNested::Tail);
                }
                MetalOp::ClearRtv { .. } | MetalOp::ClearDsv { .. } if clear_pass.is_some() => {
                    // `VICTORY_METAL_FOLD_CLEAR_PASS=1`: the standalone clears
                    // of a run in one pass (`metal_clear_batch`).
                    let _stage = frame_profile::nested(FrameStage::ResolveClear);
                    let Some((batch, next)) = clear_pass else { unreachable!() };
                    let start = i;
                    let mut end = start + batch.len;
                    let mut depth = ops[start..end].iter().zip(start..).find_map(|(op, at)| match op {
                        MetalOp::ClearDsv { target, clear_depth, clear_stencil } => Some((at, target, *clear_depth, *clear_stencil)),
                        _ => None,
                    });
                    if let Some((at, target, clear_depth, clear_stencil)) = depth {
                        let mut reads = DepthPassTargets::default();
                        target.add_native_depth(&mut reads, [clear_depth.is_none(), clear_stencil.is_none()]);
                        if sync_depth(depth_encoding, &mut passes, &reads, None, &|_| "clear_preserve").is_err() {
                            all_ok.fail();
                            depth = None;
                            if at == start {
                                // Dropped, as the standalone `ClearDsv` drops it.
                                i = start + 1;
                                continue;
                            }
                            // The pass stops before it: the depth clear and the
                            // clears after it are the next step's.
                            end = at;
                        }
                    }
                    i = end;
                    let members = &ops[start..end];
                    let next = if end < start + batch.len { ClearNext::Other } else { next };
                    let (width, height, sample_count) = clear_target(ops[start]).map_or((1, 1, 1), MetalTargetRef::raster_extent);
                    let mut colors: Vec<_> = members.iter().filter_map(|op| match op {
                        MetalOp::ClearRtv { target, color } => Some((target, *color)),
                        _ => None,
                    }).collect();
                    // A pass without pipelines binds its colors in any slot;
                    // widest first needs no tile padding.
                    colors.sort_by_key(|(target, _)| std::cmp::Reverse(gpu_profile::plane_bytes(target.texture.pixel.0, gpu_profile::COLOR)));
                    let mut pass = RenderPassDesc {
                        colors: colors.iter().map(|&(target, clear)| Some(RenderPassColor {
                            texture: target.attachment(),
                            level: target.level,
                            slice: target.slice,
                            load_action: sys::WMTLoadAction::WMTLoadActionClear,
                            store_action: tiles.store(target, 0, end),
                            clear,
                        })).collect(),
                        depth: None,
                        stencil: None,
                        width,
                        height,
                        sample_count,
                    };
                    if let Some((_, target, clear_depth, clear_stencil)) = depth {
                        target.set_depth_clear(&mut pass, clear_depth, clear_stencil, &tiles, start, end);
                    }
                    let mark = gpu_profile::mark(&cb);
                    passes.render(&pass, &[], None);
                    if (depth.is_none() && passes.is_batching()) || passes.finish_last() {
                        encoder_break(EncoderBreak::Helper(ops[start].tag()), 1);
                        if mark.is_some() {
                            let textures: Vec<&MetalTexture> = members.iter().copied().filter_map(clear_target).map(|target| &*target.texture).collect();
                            gpu_profile::note(&cb, mark, EncoderClass::Clear);
                            gpu_profile::note_render(&cb, mark, &pass, &textures);
                        }
                        if super::metal_deps_census::enabled() {
                            let color_targets: Vec<&MetalTargetRef> = colors.iter().map(|(t, _)| *t).collect();
                            deps_census::note_clear_pass(&cb, mark, &color_targets, depth.map(|(_, t, _, _)| t), &pass);
                        }
                        if let Some((at, target, clear_depth, clear_stencil)) = depth {
                            if let Some(trace) = light_trace.as_deref_mut() {
                                trace.depth_clear(target, &pass, at);
                            }
                            target.native_depth_written([clear_depth.is_some(), clear_stencil.is_some()]);
                        }
                        PASS_COUNT.fetch_add(1, Ordering::Relaxed);
                        if let Some(trace) = trace.as_deref_mut() {
                            trace.clear(members);
                        }
                        if let Some((_, _, tally)) = clear_run.as_mut() {
                            tally.note_pass(members.len(), next);
                        }
                        barrier_tally.batch(start, end);
                    } else {
                        all_ok.fail();
                    }
                }
                MetalOp::ClearRtv { target, color } => {
                    let _stage = frame_profile::nested(FrameStage::ResolveClear);
                    let start = i;
                    let mut pass = RenderPassDesc {
                        colors: vec![Some(RenderPassColor {
                            texture: target.attachment(),
                            level: target.level,
                            slice: target.slice,
                            load_action: sys::WMTLoadAction::WMTLoadActionClear,
                            store_action: sys::WMTStoreAction::WMTStoreActionStore,
                            clear: *color,
                        })],
                        depth: None,
                        stencil: None,
                        width: (target.texture.desc.width as u32 >> target.level).max(1),
                        height: (target.texture.desc.height >> target.level).max(1),
                        sample_count: target.texture.desc.sample_count.max(1) as u8,
                    };
                    i += 1;
                    let mut folded_depth = None;
                    // Fold an adjacent ClearDsv with the same dimensions.
                    if i < ops.len()
                        && let MetalOp::ClearDsv { target: dt, clear_depth, clear_stencil } = ops[i]
                        && (dt.texture.desc.width as u32 >> dt.level).max(1) == pass.width
                        && (dt.texture.desc.height >> dt.level).max(1) == pass.height
                        && dt.texture.desc.sample_count.max(1) as u8 == pass.sample_count
                    {
                        let mut reads = DepthPassTargets::default();
                        dt.add_native_depth(&mut reads, [clear_depth.is_none(), clear_stencil.is_none()]);
                        if sync_depth(depth_encoding, &mut passes, &reads, None, &|_| "clear_preserve").is_ok() {
                            dt.set_depth_clear(&mut pass, *clear_depth, *clear_stencil, &tiles, start, i + 1);
                            folded_depth = Some((dt, [clear_depth.is_some(), clear_stencil.is_some()]));
                            i += 1;
                        } else {
                            all_ok.fail();
                        }
                    }
                    if let Some(Some(color)) = pass.colors.first_mut() {
                        color.store_action = tiles.store(target, 0, i);
                    }
                    let writer_pass = scene_writers.as_deref().filter(|_| pass.colors[0].is_some_and(|color|
                        color.store_action != sys::WMTStoreAction::WMTStoreActionDontCare))
                        .and_then(|probe| probe.operation(ops[start]));
                    if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                        probe.before(self, &mut passes, info);
                    }
                    let mark = gpu_profile::mark(&cb);
                    passes.render(&pass, &[], None);
                    let encoded = (writer_pass.is_none() && folded_depth.is_none() && passes.is_batching()) || passes.finish_last();
                    if encoded {
                        barrier_tally.batch(start, i);
                        encoder_break(EncoderBreak::Helper(OpTag::ClearRtv), 1);
                        if mark.is_some() {
                            let textures: Vec<&MetalTexture> =
                                std::iter::once(&*target.texture).chain(folded_depth.map(|(dt, _)| &*dt.texture)).collect();
                            gpu_profile::note(&cb, mark, EncoderClass::Clear);
                            gpu_profile::note_render(&cb, mark, &pass, &textures);
                        }
                        deps_census::note_clear_pass(&cb, mark, &[target], folded_depth.map(|(dt, _)| dt), &pass);
                        if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                            probe.after(self, &mut passes, info, true);
                        }
                        if let Some((target, aspects)) = folded_depth {
                            if let Some(trace) = light_trace.as_deref_mut() {
                                trace.depth_clear(target, &pass, start + 1);
                            }
                            target.native_depth_written(aspects);
                        }
                        PASS_COUNT.fetch_add(1, Ordering::Relaxed);
                        if let Some(trace) = trace.as_deref_mut() {
                            trace.clear(&ops[start..i]);
                        }
                    } else {
                        all_ok.fail();
                    }
                }
                MetalOp::ClearDsv { target, clear_depth, clear_stencil } => {
                    let _stage = frame_profile::nested(FrameStage::ResolveClear);
                    let mut reads = DepthPassTargets::default();
                    target.add_native_depth(&mut reads, [clear_depth.is_none(), clear_stencil.is_none()]);
                    if sync_depth(depth_encoding, &mut passes, &reads, None, &|_| "clear_preserve").is_err() {
                        all_ok.fail();
                        i += 1;
                        continue;
                    }
                    let mut pass = RenderPassDesc {
                        colors: Vec::new(),
                        depth: None,
                        stencil: None,
                        width: (target.texture.desc.width as u32 >> target.level).max(1),
                        height: (target.texture.desc.height >> target.level).max(1),
                        sample_count: target.texture.desc.sample_count.max(1) as u8,
                    };
                    target.set_depth_clear(&mut pass, *clear_depth, *clear_stencil, &tiles, i, i + 1);
                    let mark = gpu_profile::mark(&cb);
                    passes.render(&pass, &[], None);
                    if passes.finish_last() {
                        encoder_break(EncoderBreak::Helper(OpTag::ClearDsv), 1);
                        gpu_profile::note(&cb, mark, EncoderClass::Clear);
                        gpu_profile::note_render(&cb, mark, &pass, &[&*target.texture]);
                        deps_census::note_clear_pass(&cb, mark, &[], Some(target), &pass);
                        if let Some(trace) = light_trace.as_deref_mut() {
                            trace.depth_clear(target, &pass, i);
                        }
                        target.native_depth_written([clear_depth.is_some(), clear_stencil.is_some()]);
                        PASS_COUNT.fetch_add(1, Ordering::Relaxed);
                        if let Some(trace) = trace.as_deref_mut() {
                            trace.clear(&ops[i..=i]);
                        }
                    } else {
                        all_ok.fail();
                    }
                    i += 1;
                }
                MetalOp::ClearRects { target, scissors, value } => {
                    let _stage = frame_profile::nested(FrameStage::ResolveClear);
                    let _class = gpu_profile::scope(&cb, EncoderClass::ClearRects);
                    let mut reads = DepthPassTargets::default();
                    let aspects = match *value {
                        ClearValue::Color(_) => [false; 2],
                        ClearValue::DepthStencil { depth, stencil } => {
                            let stencil_plane = has_stencil(target.texture.pixel);
                            let mut preserve = [true, stencil_plane];
                            // E2: a plane cleared through a rectangle over the whole mip needs no preserve.
                            if super::metal_depth_elide::eliding() && target.texture.tracks_depth_views()
                                && target.texture.pixel != sys::WMTPixelFormat::WMTPixelFormatStencil8
                            {
                                let (width, height, _) = target.raster_extent();
                                let covers = scissors.iter().any(|scissor| scissor.covers([width, height]));
                                let compute_lane = async_queue::current() == QueueLane::Compute;
                                preserve = super::metal_depth_elide::rect_preserve(
                                    [depth.is_some(), stencil.is_some()], covers, stencil_plane, true, compute_lane);
                                for plane in (0..2).filter(|&plane| depth_census && !preserve[plane] && (plane == 0 || stencil_plane)) {
                                    let key = target.texture.depth_subresource(target.level, target.slice, plane);
                                    super::metal_depth_elide::note_rect_elided(
                                        target.texture.depth_native_sync_bytes(key, depth_encoding.last_exit(target.texture.resource_key)));
                                }
                                if preserve == [false; 2] { passes.drain(); }
                            }
                            target.add_native_depth(&mut reads, preserve);
                            [depth.is_some(), stencil.is_some()]
                        }
                    };
                    let writer_pass = scene_writers.as_deref().and_then(|probe| probe.operation(ops[i]));
                    if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                        probe.before(self, &mut passes, info);
                    }
                    let result = sync_depth(depth_encoding, &mut passes, &reads, None, &|_| "rect_clear_preserve").and_then(|()| {
                        let _census = deps_census::unexact_render(&cb);
                        self.with_clear_resolve(|pipelines| pipelines.clear_rects(
                            &cb, &Self::clear_attachment(target), (target.level, target.slice),
                            target.texture.desc.sample_count.max(1) as u8, scissors, *value,
                        ))
                    });
                    if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                        probe.after(self, &mut passes, info, result.is_ok());
                    }
                    match result {
                        Ok(()) => {
                            encoder_break(EncoderBreak::Helper(OpTag::ClearRects), 1);
                            target.native_depth_written(aspects);
                            PASS_COUNT.fetch_add(1, Ordering::Relaxed);
                            if let Some(trace) = trace.as_deref_mut() {
                                trace.clear(&ops[i..=i]);
                            }
                        }
                        Err(error) => {
                            tracing::warn!(%error, "Metal rectangle clear failed to encode");
                            all_ok.fail();
                        }
                    }
                    i += 1;
                }
                MetalOp::Resolve { src, dst, dst_resource, plan } => {
                    let _stage = frame_profile::nested(FrameStage::ResolveClear);
                    let _class = gpu_profile::scope(&cb, EncoderClass::Resolve);
                    let (level, slice) = plan.dst_subresource();
                    let depth = plan.depth_reads();
                    let mut reads = DepthPassTargets::default();
                    if let Some(aspects) = depth {
                        src.add_native_depth(&mut reads, 0, plan.src_slice(), [true, false]);
                        dst.add_native_depth(&mut reads, level, slice, aspects);
                    }
                    let reason = |key| {
                        if key == src.depth_subresource(0, plan.src_slice(), 0) {
                            "resolve_source"
                        } else {
                            "resolve_destination_preserve"
                        }
                    };
                    let writer_pass = scene_writers.as_deref().and_then(|probe| probe.operation(ops[i]));
                    if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                        probe.before(self, &mut passes, info);
                    }
                    let result = sync_depth(depth_encoding, &mut passes, &reads, None, &reason).and_then(|()| {
                        let _census = deps_census::unexact_blit(&cb);
                        self.with_clear_resolve(|pipelines| pipelines.resolve_identified(
                            &cb, (&src.texture, src.resolve_generation), (&dst.texture, dst.resolve_generation), *plan,
                        ))
                    });
                    if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                        probe.after(self, &mut passes, info, result.is_ok());
                    }
                    match result {
                        Ok(()) => {
                            encoder_break(EncoderBreak::Helper(OpTag::Resolve), plan.encoders() as u64);
                            if depth.is_some() {
                                dst.depth_written(dst.depth_subresource(level, slice, 0), DepthFreshness::Native);
                            }
                            if let Some(trace) = trace.as_deref_mut() {
                                trace.writes.insert(WriteKey::Resource(*dst_resource));
                                trace.passes.push(("resolve", format!("resource={dst_resource:#x} mip={level} slice={slice}")));
                            }
                        }
                        Err(error) => {
                            tracing::warn!(%error, "Metal ResolveSubresource failed to encode");
                            all_ok.fail();
                        }
                    }
                    i += 1;
                }
                MetalOp::Draw(first_draw) => {
                    let _stage = frame_profile::nested(FrameStage::EncodeDraw);
                    encode_phases::begin(EncodeLap::RenderGroup);
                    let attachmentless = first_draw.raster.grid.requires_uav_boundary();
                    // Join outstanding attachment-only siblings before a UAV
                    // consumer (including its depth/indirect preparation). With
                    // intra-fences disabled, bracket the pass with shared events.
                    let event_order = if attachmentless {
                        let Some(order) = memory_order(&self.device) else {
                            report_draw_drops(&ops[i..=i], "UAV render ordering unavailable");
                            DRAW_SKIP.fetch_add(1, Ordering::Relaxed);
                            all_ok.fail();
                            i += 1;
                            continue;
                        };
                        match UavPassOrdering::plan(cb.has_intra_fences(), cb.in_independent_fence_group()) {
                            UavPassOrdering::SerialFence => None,
                            UavPassOrdering::JoinIndependentEncoders => {
                                order.batch_barrier(&mut passes);
                                None
                            }
                            UavPassOrdering::SharedEvents => Some(order),
                        }
                    } else { None };
                    // Keep one pass while the exact attachments are bound.
                    // A depth transition in the guest list ends the pass.
                    let (clear_depth, clear_stencil) = (folded.depth, folded.stencil);
                    if super::metal_plan_pso_depth_fast::is_on() && draw_depth_batch.can_reuse() {
                        draw_depth_batch.reset();
                    } else {
                        draw_depth_batch = DepthBatch::default();
                    }
                    let depth_access = &mut draw_depth_batch;
                    let first_active = exact_draw_slots
                        .active_depth_slots(first_draw)
                        .or_else(|| depth_uav_scope.active_slots(i));
                    join_draw_depth(
                        depth_access,
                        &mut depth_resolver,
                        &depth_heaps,
                        first_draw,
                        first_active,
                    );
                    let mut exact_shadow_batch: Option<DepthBatch<&MetalTexture>> = if exact_draw_slots.is_shadow()
                        && exact_draw_slots.resolved_depth_slots(first_draw).is_some()
                    {
                        let mut b = DepthBatch::default();
                        join_draw_depth(
                            &mut b,
                            &mut depth_resolver,
                            &depth_heaps,
                            first_draw,
                            exact_draw_slots.resolved_depth_slots(first_draw),
                        );
                        Some(b)
                    } else {
                        None
                    };
                    // For exact `splits_avoided` accounting:
                    // - In `On` mode, skip mirror double-join when `VICTORY_METAL_PLAN_PSO_DEPTH_FAST=on`
                    //   (keep it ONLY in `Shadow` mode where shadow verification needs it).
                    // - In `Shadow` mode, lazily mirror the narrowed (`On`) batch once a draw in
                    //   this pass resolves non-depth, and count each `RenderDepthConflict` split
                    //   that `Shadow` (`Off`) took while `On` would have merged.
                    let mirror_on = depth_uav_scope.is_on() && !super::metal_plan_pso_depth_fast::is_on();
                    let mut mirror_depth_access: Option<DepthBatch<&MetalTexture>> = if mirror_on && depth_uav_scope.active_slots(i).is_some() {
                        let mut b = DepthBatch::default();
                        join_draw_depth(&mut b, &mut depth_resolver, &depth_heaps, first_draw, None);
                        Some(b)
                    } else if depth_uav_scope.is_shadow() && depth_uav_scope.resolved_slots(i).is_some() {
                        let mut b = DepthBatch::default();
                        join_draw_depth(&mut b, &mut depth_resolver, &depth_heaps, first_draw, depth_uav_scope.resolved_slots(i));
                        Some(b)
                    } else {
                        None
                    };
                    let mut batch = RenderBatch::default();
                    batch.push(true, false, draw_may_write_indirect_args(first_draw));
                    let start = i;
                    let mut overlap_collected_until = start;
                    let mut pass_overlap_cut = false;
                    let mut pass_sync_saved = 0u64;
                    scratch.overlap_guard.clear();
                    i += 1;
                    let render_break = loop {
                        let Some(MetalOp::Draw(next)) = ops.get(i).copied() else {
                            break EncoderBreak::RenderNext(ops.get(i).copied().map_or(OpTag::End, MetalOp::tag));
                        };
                        let same_attachments = same_targets(first_draw, next, options.level > 0);
                        let mut overlap_hit = false;
                        let pushed = batch.push_with_policy(
                            same_attachments,
                            next.call.reads_indirect_args(),
                            draw_may_write_indirect_args(next),
                            writer_exact,
                            || {
                                let _guard_timer = IndirectGuardTimer::start();
                                while overlap_collected_until < i {
                                    if let MetalOp::Draw(prev) = ops[overlap_collected_until] {
                                        self.collect_draw_buffer_uav_ranges(prev, &mut scratch.overlap_guard);
                                    }
                                    overlap_collected_until += 1;
                                }
                                let (args_range, count_range) = next.call.indirect_arg_ranges();
                                let hit = scratch.overlap_guard.overlaps_indirect(args_range, count_range);
                                if hit {
                                    overlap_hit = true;
                                }
                                hit
                            },
                        );
                        if overlap_hit {
                            let count = INDIRECT_SAME_PASS_OVERLAP.fetch_add(1, Ordering::Relaxed) + 1;
                            if count <= 8 || count.is_power_of_two() {
                                tracing::warn!(
                                    frame = cur_frame,
                                    overlaps = count,
                                    op = i,
                                    consumer = %next.pso.primary_shader.hash,
                                    mode = ?writer_exact,
                                    "Metal indirect draw overlaps same-pass buffer UAV"
                                );
                            }
                        }
                        let sync_saved = match pushed {
                            RenderPush::Joined { sync_saved } => sync_saved,
                            RenderPush::Attachments => {
                                break EncoderBreak::Reason(
                                    if options.level == 0 && frame_profile::breaks_enabled() && same_targets(first_draw, next, true) {
                                        Split::RenderTrailingNulls
                                    } else {
                                        Split::RenderAttachments
                                    },
                                );
                            }
                            RenderPush::WriterTranslate { overlap_fallback, shadow_would_save } => {
                                if overlap_fallback {
                                    pass_overlap_cut = true;
                                }
                                if shadow_would_save {
                                    pass_sync_saved += 1;
                                }
                                break EncoderBreak::Reason(Split::RenderWriterTranslate);
                            }
                        };
                        let next_active = exact_draw_slots
                            .active_depth_slots(next)
                            .or_else(|| depth_uav_scope.active_slots(i));
                        let next_resolved = depth_uav_scope.resolved_slots(i);
                        let next_exact_resolved = exact_draw_slots.resolved_depth_slots(next);
                        if exact_draw_slots.is_shadow()
                            && next_exact_resolved.is_some()
                            && exact_shadow_batch.is_none()
                        {
                            let mut b = DepthBatch::default();
                            for op in &ops[start..i] {
                                if let MetalOp::Draw(prev) = op {
                                    let _ = join_draw_depth(&mut b, &mut depth_resolver, &depth_heaps, prev, exact_draw_slots.resolved_depth_slots(prev));
                                }
                            }
                            exact_shadow_batch = Some(b);
                        }
                        if (mirror_on && depth_uav_scope.active_slots(i).is_some()
                            || depth_uav_scope.is_shadow() && next_resolved.is_some())
                            && mirror_depth_access.is_none()
                        {
                            let mut b = DepthBatch::default();
                            for op in &ops[start..i] {
                                if let MetalOp::Draw(prev) = op {
                                    let _ = join_draw_depth(&mut b, &mut depth_resolver, &depth_heaps, prev, None);
                                }
                            }
                            mirror_depth_access = Some(b);
                        }
                        if !join_draw_depth(
                            depth_access,
                            &mut depth_resolver,
                            &depth_heaps,
                            next,
                            next_active,
                        ) {
                            if depth_uav_scope.is_shadow()
                                && let Some(ref mut scoped) = mirror_depth_access
                                && join_draw_depth(scoped, &mut depth_resolver, &depth_heaps, next, next_resolved)
                            {
                                super::metal_depth_uav_scope::note_split_avoided(merge_plan::attachment_bytes(first_draw) * 2);
                            }
                            if exact_draw_slots.is_shadow()
                                && let Some(ref mut scoped) = exact_shadow_batch
                                && join_draw_depth(scoped, &mut depth_resolver, &depth_heaps, next, next_exact_resolved)
                            {
                                super::metal_tbdr_exact_slots::note_submission(super::metal_tbdr_exact_slots::SubmissionStats {
                                    depth_conflicts_avoided: 1,
                                    bytes_saved: merge_plan::attachment_bytes(first_draw) * 2,
                                    ..Default::default()
                                });
                            }
                            TBDR_DEPTH_CONFLICTS.fetch_add(1, Ordering::Relaxed);
                            break EncoderBreak::Reason(Split::RenderDepthConflict);
                        }
                        if exact_draw_slots.is_shadow()
                            && let Some(ref mut scoped) = exact_shadow_batch
                        {
                            let _ = join_draw_depth(scoped, &mut depth_resolver, &depth_heaps, next, next_exact_resolved);
                        }
                        if mirror_on
                            && let Some(ref mut off) = mirror_depth_access
                            && !join_draw_depth(off, &mut depth_resolver, &depth_heaps, next, None)
                        {
                            super::metal_depth_uav_scope::note_split_avoided(merge_plan::attachment_bytes(first_draw) * 2);
                            *off = DepthBatch::default();
                            join_draw_depth(off, &mut depth_resolver, &depth_heaps, next, None);
                        } else if depth_uav_scope.is_shadow()
                            && let Some(ref mut scoped) = mirror_depth_access
                        {
                            let _ = join_draw_depth(scoped, &mut depth_resolver, &depth_heaps, next, next_resolved);
                        }
                        if sync_saved {
                            pass_sync_saved += 1;
                        }
                        i += 1;
                    };
                    encode_phases::begin(EncodeLap::RenderDepth);
                    settle_timed(depth_access);
                    encode_phases::encoder(EncodeClass::Render, i - start);
                    let mut attachment_reads = DrawDepthReads::default();
                    let l2 = depth_sync_l2();
                    let check_omit = || first_draw.depth.is_some() && omit_depth_attachment(
                        omit_unused_ds(),
                        first_draw.targets.iter().any(Option::is_some),
                        clear_depth.is_some() || clear_stencil.is_some(),
                        ops[start..i].iter().map(|op| match op {
                            MetalOp::Draw(draw) => draw.pso.depth_use(),
                            _ => DepthUse { test: true, ..DepthUse::default() },
                        }),
                    );
                    // When L2 is on, decide before sync_depth so sync and attachment
                    // binding agree; when L2 is off, keep the post-sync decision point.
                    let omit_depth_before = l2 && check_omit();
                    // VICTORY_METAL_DEPTH_BLIT_DIET: the loaded planes no op of the pass uses.
                    let mut diet_planes = [false; 2];
                    if let Some(target) = &first_draw.depth {
                        // A shader sampling the cleared DSV needs its stored contents.
                        let samples_clear = [clear_depth.is_some(), clear_stencil.is_some()]
                            .into_iter().enumerate().any(|(plane, clears)| {
                                clears && depth_access.reads_natively(&target.texture.depth_subresource(target.level, target.slice, plane))
                            });
                        if samples_clear {
                            encoder_break(EncoderBreak::Reason(Split::RenderSamplesClear), 1);
                            no_fold_before = draw_index;
                            i = clear_start;
                            continue;
                        }
                        let cleared = [clear_depth.is_some(), clear_stencil.is_some()];
                        let planes = [0u8, 1].map(|plane| AttachmentPlane {
                            cleared: cleared[usize::from(plane)],
                            undefined: l2 && !omit_depth_before
                                && tiles.load(target, plane, clear_start) == sys::WMTLoadAction::WMTLoadActionDontCare,
                        });
                        let (mut loads, skips) = attachment_native_loads(l2, omit_depth_before, planes);
                        if blit_diet != super::metal_depth_blit_diet::Mode::Off {
                            use super::metal_depth_blit_diet as diet;
                            let used = diet::planes_used(ops[start..i].iter().map(|op| match op {
                                MetalOp::Draw(draw) => {
                                    let used = draw.pso.depth_use();
                                    [used.test || used.write, used.stencil]
                                }
                                _ => [true; 2],
                            }));
                            diet_planes = diet::unused_loads(loads, used, diet::Attachment {
                                single_sample: target.texture.desc.sample_count <= 1,
                                has_stencil: has_stencil(target.texture.pixel),
                                // The light trace reads the native planes before the pass.
                                native_capture: light_trace.is_some(),
                            });
                            if diet_planes.contains(&true) {
                                diet::note_pass();
                            }
                            let dropped = diet::dropped(blit_diet, diet_planes);
                            for plane in (0..2).filter(|&plane| diet_planes[plane]) {
                                let key = target.texture.depth_subresource(target.level, target.slice, plane);
                                // A draw's native view of it keeps its copy: nothing saved.
                                let bytes = if depth_access.reads_natively(&key) {
                                    0
                                } else {
                                    target.texture.depth_native_sync_bytes(key, depth_encoding.last_exit(target.texture.resource_key))
                                };
                                diet::note_candidate(plane, bytes, dropped[plane]);
                                loads[plane] &= !dropped[plane];
                            }
                        }
                        for (plane, skip) in skips.into_iter().enumerate() {
                            if let Some(skip) = skip {
                                let key = target.texture.depth_subresource(target.level, target.slice, plane);
                                // A draw's native view of it keeps its copy: nothing skipped.
                                let bytes = if depth_access.reads_natively(&key) {
                                    0
                                } else {
                                    target.texture.depth_native_sync_bytes(key, depth_encoding.last_exit(target.texture.resource_key))
                                };
                                note_depth_sync_l2(skip, bytes);
                            }
                        }
                        if depth_reasons {
                            for (plane, _) in loads.into_iter().enumerate().filter(|&(_, loads)| loads) {
                                let key = target.texture.depth_subresource(target.level, target.slice, plane);
                                attachment_reads.load(key, depth_access.reads_natively(&key));
                            }
                        }
                        depth_access.each_native(|native| target.add_native_depth(native, loads));
                    }
                    let pass = depth_access.view();
                    if sync_depth(depth_encoding, &mut passes, &pass.pass.native, Some(&pass), &|key| attachment_reads.reason(key)).is_err() {
                        if fold_count != 0 {
                            no_fold_before = draw_index;
                            i = clear_start;
                            continue;
                        }
                        all_ok.fail();
                        DRAW_SKIP.fetch_add((i - start) as u64, Ordering::Relaxed);
                        report_draw_drops(&ops[start..i], "depth UAV sync failed");
                        continue;
                    }
                    encode_phases::begin(EncodeLap::RenderRest);

                    // Decided before the trim, which keeps an attachment the pass binds after it.
                    let omit_depth = if l2 { omit_depth_before } else { check_omit() };
                    let mut colors = Vec::with_capacity(first_draw.targets.len());
                    for (slot, t) in first_draw.targets.iter().enumerate() {
                        if let Some(t) = t {
                            let (load_action, clear) = match folded.colors.get(slot).copied().flatten() {
                                Some(clear) => (sys::WMTLoadAction::WMTLoadActionClear, Some(clear)),
                                None => tiles.color_load(t, clear_start),
                            };
                            colors.push(Some(RenderPassColor {
                                texture: t.attachment(),
                                level: t.level,
                                slice: t.slice,
                                load_action,
                                store_action: tiles.store(t, 0, i),
                                clear: clear.unwrap_or([0.0; 4]),
                            }));
                        } else {
                            colors.push(None);
                        }
                    }
                    // VICTORY_METAL_TBDR_TRIM_COLOR: a slot no draw writes and nothing clears binds
                    // nothing once every draw has its trimmed twin (`metal_tbdr_trim_color::plan`).
                    let trim_mode = trim_color::mode();
                    let mut trim_note = None;
                    if trim_mode != trim_color::Mode::Off {
                        let (bound, cleared) = trim_color::pass_slots(&colors, |c| c.load_action == sys::WMTLoadAction::WMTLoadActionClear);
                        let draws: Vec<_> = ops[start..i].iter().map(|op| match op {
                            MetalOp::Draw(draw) => Some(draw.pso.trim_draw()),
                            _ => None,
                        }).collect();
                        let planned = trim_color::plan(trim_mode, bound, cleared, first_draw.depth.is_some(), omit_depth, &draws);
                        let bytes = |mask| plane_census::slot_bytes(&colors, &first_draw.targets, mask);
                        trim_note = Some((planned, bytes(planned.would), bytes(planned.mask)));
                        trim_color::trim_slots(&mut colors, planned.mask);
                    }
                    let trim_mask = trim_note.map_or(0, |(planned, ..)| planned.mask);
                    let target = first_draw.targets.iter().flatten().next().or(first_draw.depth.as_ref());
                    let Some((pw, ph, samples)) = first_draw.raster.grid.pass_extent(target.map(MetalTargetRef::raster_extent), first_draw.pso.sample_count) else {
                        if fold_count != 0 {
                            no_fold_before = draw_index;
                            i = clear_start;
                            continue;
                        }
                        DRAW_SKIP.fetch_add((i - start) as u64, Ordering::Relaxed);
                        report_draw_drops(&ops[start..i], "attachments unavailable");
                        continue;
                    };
                    // Counted once the pass encodes (a pass that starts over is planned again).
                    if let Some((planned, would, trimmed)) = trim_note {
                        trim_color::COUNTERS.note(&planned, would, trimmed);
                    }
                    if snapshot_dir().is_some() && let Some(Some(t0)) = first_draw.targets.first() {
                        *LAST_DRAW_TARGET.lock().unwrap_or_else(|e| e.into_inner()) = Some(t0.texture.clone());
                    }
                    let mut pass = RenderPassDesc { colors, depth: None, stencil: None, width: pw, height: ph, sample_count: samples };
                    if let Some(target) = &first_draw.depth {
                        if omit_depth {
                            note_omitted_depth(target);
                        } else {
                            target.set_depth_clear(&mut pass, clear_depth, clear_stencil, &tiles, clear_start, i);
                        }
                    }
                    let resolved = inline_resolve(&tiles, i, &ops[start..i], &mut pass);
                    if super::metal_tbdr_plane_census::enabled() {
                        plane_census::note(&pass, first_draw, &ops[start..i]);
                    }
                    let mut mesh_trace = light_trace.as_deref_mut()
                        .and_then(|trace| trace.mesh_candidate(first_draw, &pass, &ops[start..i]))
                        .map(|id| (id, light_trace::MeshCommands::default()));

                    if hoisted.starts_segment(start) {
                        let sync_active = writer_exact.active();
                        let segment_count = if sync_active {
                            if pass_overlap_cut {
                                i - start
                            } else {
                                let raw = indirect_segment_sync(ops[start..].iter().copied().map(indirect_hoist_op));
                                self.clamp_hoisted_segment(ops, start, raw, i, cur_frame, &mut scratch.overlap_guard)
                            }
                        } else {
                            indirect_segment(ops[start..].iter().copied().map(indirect_hoist_op))
                        };
                        if sync_active && segment_count > 1 {
                            let hoist_ops: Vec<HoistOp> = ops[start..start + segment_count].iter().copied().map(indirect_hoist_op).collect();
                            let saved = sync_hoist_splits_saved(&hoist_ops, |o| indirect_draw_source(ops[start + o]).is_some());
                            if saved != 0 {
                                INDIRECT_HOIST_CUTS_SAVED.fetch_add(saved, Ordering::Relaxed);
                            }
                        } else if writer_exact == IndirectWriterExact::Shadow && start >= shadow_hoist_until {
                            let sync_len = indirect_segment_sync(ops[start..].iter().copied().map(indirect_hoist_op));
                            shadow_hoist_until = (start + sync_len).max(i);
                            if sync_len > 1 {
                                let hoist_ops: Vec<HoistOp> = ops[start..start + sync_len].iter().copied().map(indirect_hoist_op).collect();
                                let saved = sync_hoist_splits_saved(&hoist_ops, |o| indirect_draw_source(ops[start + o]).is_some());
                                if saved != 0 {
                                    INDIRECT_HOIST_CUTS_SAVED.fetch_add(saved, Ordering::Relaxed);
                                }
                            }
                        }
                        let end = i.max(start + segment_count);
                        let mut batches = Vec::new();
                        if end > i && ops[start..end].iter().any(|op| indirect_draw_source(op).is_some()) {
                            match self.encode_indirect(&mut passes, &native.indirect, &mut indirect, &mut clamps, ops[start..end].iter().copied().map(indirect_draw_source)) {
                                Ok(translated) => batches = translated,
                                Err(error) => tracing::warn!(%error, "Metal indirect draw translation failed"),
                            }
                        }
                        hoisted.hoist(start, end, batches);
                    }
                    // A pass that runs past its hoisted segment (across a
                    // stripped barrier) translates the rest itself.
                    let (mut translated, rest) = hoisted.take(start..i);
                    if ops[rest..i].iter().any(|op| indirect_draw_source(op).is_some()) {
                        match self.encode_indirect(&mut passes, &native.indirect, &mut indirect, &mut clamps, ops[rest..i].iter().copied().map(indirect_draw_source)) {
                            Ok(batches) => translated.extend(batches),
                            Err(error) => tracing::warn!(%error, "Metal indirect draw translation failed"),
                        }
                    }
                    if fgraph_probe::sync_args_active()
                        && ops[start..i].iter().any(|op| matches!(op, MetalOp::Draw(d) if d.call.reads_indirect_args())) {
                        all_ok.require(self.sync_probe_for_indirect_args(&mut passes));
                    }

                    // Stage shader arguments and expanded vertex/index data before encoding.
                    let writers = metal_render_merge::writers_apply(tbdr_merge_indirect(), metal_render_merge::same_attach_writers());
                    let mut staged = std::mem::take(&mut scratch.staged);
                    staged.clear();
                    staged.reserve(i - start);
                    let e5_draw_mode = super::metal_e5_parallel_draw::mode();
                    let e5_draw_eligible = (i - start) >= super::metal_e5_parallel_draw::MIN_DRAWS_FOR_PARALLEL;
                    let mut pre_draws_ready = false;
                    if matches!(e5_draw_mode, super::metal_e5_parallel_compute::Mode::On(_)) && e5_draw_eligible {
                        let ring_view = parallel_draw_encode::DrawRingView {
                            data: data_guard.as_ref(),
                            tables: ring_guard.as_ref(),
                            start_byte: next_byte.get(),
                            byte_limit: base_byte + byte_capacity,
                            start_table: next_table.get(),
                            table_limit: base_table + table_capacity,
                        };
                        let (nb, nt) = parallel_draw_encode::preencode_draw_pass_on(
                            &ops[start..i],
                            pw,
                            ph,
                            omit_depth,
                            trim_mask,
                            stage_dedup,
                            writers,
                            &window_entries,
                            &ring_view,
                            &mut scratch.e5_draw_slots,
                            &mut staged,
                        );
                        next_byte.set(nb);
                        next_table.set(nt);
                        pre_draws_ready = true;
                    } else {
                        let serial_start_byte = next_byte.get();
                        let serial_start_table = next_table.get();
                        let mut dedup = metal_stage_dedup::StageDedup::new(stage_dedup);
                        for op in &ops[start..i] {
                            if let MetalOp::Draw(d) = op {
                                let mut stage_top = |top: &[u8], tables: &[(u32, DescriptorEntry)],
                                    windows: &super::metal_const_window::StageWindows|
                                {
                                    if top.is_empty() {
                                        return None;
                                    }
                                    let offset = push_bytes(top)?;
                                    push_tables(TopDestination::Ring { offset, len: top.len() }, tables, windows);
                                    Some(offset)
                                };
                                // Rectangle (geometry) draws stage their own records around the tops.
                                let eligible = d.pso.geometry.is_none();
                                let primary_off = dedup.top(TopKind::Primary, eligible, &d.primary_top, &d.primary_tables, &d.primary_windows,
                                    || stage_top(&d.primary_top, &d.primary_tables, &d.primary_windows));
                                let pixel_off = dedup.top(TopKind::Pixel, eligible, &d.pixel_top, &d.pixel_tables, &d.pixel_windows,
                                    || stage_top(&d.pixel_top, &d.pixel_tables, &d.pixel_windows));
                                let mut vb_offs = SmallVec::new();
                                for (bi, bytes) in &d.staged_vbs {
                                    if let Some(off) = push_bytes(bytes) {
                                        vb_offs.push((*bi, off));
                                    }
                                }
                                let rects = RectangleBindings::stage(d, &mut push_bytes);
                                let generated_index_off = if let MetalDrawCall::DrawGenerated { indices, .. }
                                    | MetalDrawCall::DrawExpandedIndirect { expanded: ExpandedIndirect { indices, .. }, .. } = &d.call
                                {
                                    // SAFETY: the index vector is contiguous initialized u32 data.
                                    let bytes = unsafe {
                                        std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), size_of_val(&indices[..]))
                                    };
                                    push_bytes(bytes).and_then(|offset| u32::try_from(offset).ok())
                                } else {
                                    None
                                };
                                let (draw_params_off, index_type_off) = if !d.pso.mesh && d.pso.geometry.is_none() {
                                    match &d.call {
                                        MetalDrawCall::Draw { vertex_start, vertex_count, instance_count, base_instance, .. } => {
                                            let dp: [u32; 5] = [*vertex_count as u32, *instance_count, *vertex_start as u32, *base_instance, 0];
                                            // SAFETY: plain u32 array as bytes.
                                            let dp_bytes = unsafe { std::slice::from_raw_parts(dp.as_ptr().cast::<u8>(), 20) };
                                            (push_bytes(dp_bytes), dedup.index_type(0, &mut push_bytes))
                                        }
                                        MetalDrawCall::DrawIndexed { index_type, index_count, index_buffer_offset, instance_count, base_vertex, base_instance, .. } => {
                                            let dp: [u32; 5] = [*index_count as u32, *instance_count, *index_buffer_offset as u32, *base_vertex as u32, *base_instance];
                                            // SAFETY: plain u32 array as bytes.
                                            let dp_bytes = unsafe { std::slice::from_raw_parts(dp.as_ptr().cast::<u8>(), 20) };
                                            let ir_idx: u16 = if *index_type == sys::WMTIndexType::WMTIndexTypeUInt16 { 1 } else { 2 };
                                            (push_bytes(dp_bytes), dedup.index_type(ir_idx, &mut push_bytes))
                                        }
                                        MetalDrawCall::DrawGenerated { indices, instance_count, base_vertex, base_instance, .. } => {
                                            if let Some(offset) = generated_index_off {
                                                let args = [indices.len() as u32, *instance_count, offset, *base_vertex as u32, *base_instance];
                                                let bytes = args.map(u32::to_le_bytes);
                                                (push_bytes(bytes.as_flattened()), dedup.index_type(2, &mut push_bytes))
                                            } else {
                                                (None, None)
                                            }
                                        }
                                        MetalDrawCall::DrawIndirect { .. } => (None, dedup.index_type(0, &mut push_bytes)),
                                        MetalDrawCall::DrawIndexedIndirect { index_type, .. } => {
                                            let ir_idx: u16 = if *index_type == sys::WMTIndexType::WMTIndexTypeUInt16 { 1 } else { 2 };
                                            (None, dedup.index_type(ir_idx, &mut push_bytes))
                                        }
                                        MetalDrawCall::DrawExpandedIndirect { .. } => (None, dedup.index_type(2, &mut push_bytes)),
                                        _ => (None, None),
                                    }
                                } else {
                                    (None, None)
                                };
                                staged.push(StagedDraw { primary_off, pixel_off, draw_params_off, index_type_off, generated_index_off, vb_offs, rects });
                            }
                        }
                        drop(dedup);
                        if e5_draw_mode == super::metal_e5_parallel_compute::Mode::Shadow && e5_draw_eligible {
                            let ring_view = parallel_draw_encode::DrawRingView {
                                data: data_guard.as_ref(),
                                tables: ring_guard.as_ref(),
                                start_byte: serial_start_byte,
                                byte_limit: base_byte + byte_capacity,
                                start_table: serial_start_table,
                                table_limit: base_table + table_capacity,
                            };
                            parallel_draw_encode::shadow_verify_draw_pass(
                                &ops[start..i],
                                pw,
                                ph,
                                omit_depth,
                                trim_mask,
                                stage_dedup,
                                writers,
                                &window_entries,
                                &ring_view,
                                next_byte.get(),
                                next_table.get(),
                                &staged,
                                &mut scratch.e5_draw_slots,
                            );
                        } else if e5_draw_mode != super::metal_e5_parallel_compute::Mode::Off {
                            super::metal_e5_parallel_draw::note_pass(false, 0, (i - start) as u64);
                        }
                    }

                    let data_buf = data_guard.as_ref().map(|r| &r.buffer);
                    let mut steps: Vec<Render<'_>> = recycle(std::mem::take(&mut scratch.render_steps));
                    steps.reserve((i - start) * 14);
                    let mut state = RenderPassState { offset_rebind, ..Default::default() };
                    let mut rectangle_steps: Vec<Render<'_>> = recycle(std::mem::take(&mut scratch.rectangle_steps));
                    let mut previous_stored = false;
                    let mut encoded_draws: Vec<&Arc<MetalDrawCmd>> = recycle(std::mem::take(&mut scratch.encoded_draws));
                    encoded_draws.reserve(i - start);
                    let mut encoded_draw_ops: Vec<usize> = if depth_uav_scope.is_enabled() {
                        Vec::with_capacity(i - start)
                    } else {
                        Vec::new()
                    };
                    let mut dropped = 0;
                    for (idx, op) in ops[start..i].iter().enumerate() {
                        let MetalOp::Draw(d) = op else { continue };
                        let st = &staged[idx];
                        let pre = pre_draws_ready
                            .then(|| scratch.e5_draw_slots.get(idx))
                            .flatten()
                            .filter(|s| s.status == super::metal_e5_parallel_draw::PreDrawStatus::Ready);
                        if matches!(&d.call, MetalDrawCall::DrawGenerated { .. } | MetalDrawCall::DrawExpandedIndirect { .. })
                            && st.generated_index_off.is_none()
                        {
                            dropped += 1;
                            report_draw_drops(std::slice::from_ref(op), "generated index staging failed");
                            continue;
                        }
                        let batch = translated.get(idx).and_then(Option::as_ref);
                        if d.call.translated_source(d.pso.geometry).is_some() && batch.is_none() {
                            dropped += 1;
                            report_draw_drops(std::slice::from_ref(op), "indirect translation failed");
                            continue;
                        }
                        let stored = pre.map_or_else(
                            || metal_render_merge::fenced_store(d.pso.writes_shader_memory, d.pso.read_only_stages, writers),
                            |p| p.state.stored,
                        );
                        if previous_stored || (!encoded_draws.is_empty() && stored) {
                            steps.push(Render::Barrier);
                        }
                        previous_stored = stored;
                        state.begin_draw(match pre.map(|p| p.state.stage) {
                            Some(super::metal_e5_parallel_draw::DrawStage::Object) => RenderStage::Object,
                            Some(super::metal_e5_parallel_draw::DrawStage::Mesh) => RenderStage::Mesh,
                            Some(super::metal_e5_parallel_draw::DrawStage::Vertex) => RenderStage::Vertex,
                            None if d.pso.geometry.is_some() => RenderStage::Object,
                            None if d.pso.mesh => RenderStage::Mesh,
                            None => RenderStage::Vertex,
                        });
                        // Without the depth-stencil attachment, the pipeline built without its formats.
                        let pso = d.pso.in_pass(omit_depth, trim_mask);
                        state.push(&mut steps, Render::Pipeline { pipeline: &pso.pso });
                        state.push(&mut steps, Render::DepthStencil { state: &pso.depth_stencil });
                        if d.pso.no_depth_write {
                            super::metal_picture::count(super::metal_picture::Count::NoDepthWriteDraws, 1);
                        }
                        let r = d.pso.raster;
                        state.push(&mut steps, Render::Rasterizer {
                            fill_mode: r.fill_mode,
                            cull_mode: r.cull_mode,
                            depth_clip_mode: r.depth_clip_mode,
                            winding: r.winding,
                            depth_bias: r.depth_bias,
                            slope_scale: r.slope_scale,
                            depth_bias_clamp: r.depth_bias_clamp,
                        });
                        let (vp, sc) = pre.map_or_else(
                            || metal_render_map::raster_bounds(pw, ph, d.raster.viewport, d.raster.scissor),
                            |p| (p.state.viewport, p.state.scissor),
                        );
                        let [x, y, width, height, znear, zfar] = vp;
                        state.push(&mut steps, Render::Viewport(sys::WMTViewport {
                            originX: x, originY: y, width, height, znear, zfar,
                        }));
                        let [x, y, width, height] = sc;
                        state.push(&mut steps, Render::Scissor(sys::WMTScissorRect { x, y, width, height }));
                        // A draw of a later list that sets neither inherits nothing.
                        for step in pass_state::list_dynamic_state(d.blend_factor, d.stencil_ref) {
                            state.push(&mut steps, step);
                        }
                        if d.pso.geometry.is_some() {
                            if let Some(buffer) = &d.heap {
                                state.push(&mut steps, Render::FragmentBuffer { buffer, offset: 0, index: msc::DESCRIPTOR_HEAP_BIND_POINT });
                            }
                            if let Some(buffer) = &d.sampler_heap {
                                state.push(&mut steps, Render::FragmentBuffer { buffer, offset: 0, index: msc::SAMPLER_HEAP_BIND_POINT });
                            }
                            if let (Some(buf), Some(rects)) = (data_buf, &st.rects) {
                                if let Some(offset) = st.pixel_off {
                                    state.push(&mut steps, Render::FragmentBuffer { buffer: buf, offset, index: msc::ARGUMENT_BUFFER_BIND_POINT });
                                }
                                // A rectangle that emits no draw (no whole triangle)
                                // stamps nothing ([`gpu_profile::pass_stamp`]).
                                if rects.encode(d, buf, st.primary_off, batch, &mut rectangle_steps) {
                                    encoded_draws.push(d);
                                    if depth_uav_scope.is_enabled() {
                                        encoded_draw_ops.push(start + idx);
                                    }
                                }
                                for step in rectangle_steps.drain(..) {
                                    state.push(&mut steps, step);
                                }
                            } else {
                                dropped += 1;
                                report_draw_drops(std::slice::from_ref(op), "rectangle staging unavailable");
                            }
                            continue;
                        }
                        if d.pso.mesh {
                            if let Some(b) = &d.heap {
                                state.push(&mut steps, Render::MeshBuffer { buffer: b, offset: 0, index: msc::DESCRIPTOR_HEAP_BIND_POINT });
                                state.push(&mut steps, Render::FragmentBuffer { buffer: b, offset: 0, index: msc::DESCRIPTOR_HEAP_BIND_POINT });
                            }
                            if let Some(b) = &d.sampler_heap {
                                state.push(&mut steps, Render::MeshBuffer { buffer: b, offset: 0, index: msc::SAMPLER_HEAP_BIND_POINT });
                                state.push(&mut steps, Render::FragmentBuffer { buffer: b, offset: 0, index: msc::SAMPLER_HEAP_BIND_POINT });
                            }
                            if let (Some(buf), Some(off)) = (data_buf, st.primary_off) {
                                state.push(&mut steps, Render::MeshBuffer { buffer: buf, offset: off, index: msc::ARGUMENT_BUFFER_BIND_POINT });
                            }
                            if let (Some(buf), Some(off)) = (data_buf, st.pixel_off) {
                                state.push(&mut steps, Render::FragmentBuffer { buffer: buf, offset: off, index: msc::ARGUMENT_BUFFER_BIND_POINT });
                            }
                        } else {
                            if let Some(b) = &d.heap {
                                state.push(&mut steps, Render::VertexBuffer { buffer: b, offset: 0, index: msc::DESCRIPTOR_HEAP_BIND_POINT });
                                state.push(&mut steps, Render::FragmentBuffer { buffer: b, offset: 0, index: msc::DESCRIPTOR_HEAP_BIND_POINT });
                            }
                            if let Some(b) = &d.sampler_heap {
                                state.push(&mut steps, Render::VertexBuffer { buffer: b, offset: 0, index: msc::SAMPLER_HEAP_BIND_POINT });
                                state.push(&mut steps, Render::FragmentBuffer { buffer: b, offset: 0, index: msc::SAMPLER_HEAP_BIND_POINT });
                            }
                            if let (Some(buf), Some(off)) = (data_buf, st.primary_off) {
                                state.push(&mut steps, Render::VertexBuffer { buffer: buf, offset: off, index: msc::ARGUMENT_BUFFER_BIND_POINT });
                            }
                            if let (Some(buf), Some(off)) = (data_buf, st.pixel_off) {
                                state.push(&mut steps, Render::FragmentBuffer { buffer: buf, offset: off, index: msc::ARGUMENT_BUFFER_BIND_POINT });
                            }
                            if let Some(buf) = data_buf {
                                if let Some(off) = st.draw_params_off {
                                    state.push(&mut steps, Render::VertexBuffer { buffer: buf, offset: off, index: msc::DRAW_ARGS_BIND_POINT });
                                }
                                if let Some(off) = st.index_type_off {
                                    state.push(&mut steps, Render::VertexBuffer { buffer: buf, offset: off, index: msc::UNIFORMS_BIND_POINT });
                                }
                            }
                            for (bi, vb, off) in &d.vertex_buffers {
                                state.push(&mut steps, Render::VertexBuffer { buffer: vb, offset: *off, index: *bi });
                            }
                            if let Some(buf) = data_buf {
                                for &(bi, off) in &st.vb_offs {
                                    state.push(&mut steps, Render::VertexBuffer { buffer: buf, offset: off, index: bi });
                                }
                            }
                        }
                        let first_draw_step = steps.len();
                        match &d.call {
                            MetalDrawCall::Draw { primitive_type, vertex_start, vertex_count, instance_count, base_instance } => {
                                steps.push(Render::Draw {
                                    primitive_type: *primitive_type,
                                    vertex_start: *vertex_start,
                                    vertex_count: *vertex_count,
                                    instance_count: *instance_count,
                                    base_instance: *base_instance,
                                });
                            }
                            MetalDrawCall::DrawIndexed {
                                primitive_type,
                                index_type,
                                index_count,
                                index_buffer,
                                index_buffer_offset,
                                instance_count,
                                base_vertex,
                                base_instance,
                            } => {
                                steps.push(Render::DrawIndexed {
                                    primitive_type: *primitive_type,
                                    index_type: *index_type,
                                    index_count: *index_count,
                                    index_buffer,
                                    index_buffer_offset: *index_buffer_offset,
                                    instance_count: *instance_count,
                                    base_vertex: *base_vertex,
                                    base_instance: *base_instance,
                                });
                            }
                            MetalDrawCall::DrawGenerated { primitive_type, indices, instance_count, base_vertex, base_instance } => {
                                steps.push(Render::DrawIndexed {
                                    primitive_type: *primitive_type,
                                    index_type: sys::WMTIndexType::WMTIndexTypeUInt32,
                                    index_count: indices.len() as u64,
                                    index_buffer: data_buf.expect("generated indices were staged"),
                                    index_buffer_offset: u64::from(st.generated_index_off.expect("checked before encoding")),
                                    instance_count: *instance_count,
                                    base_vertex: *base_vertex,
                                    base_instance: *base_instance,
                                });
                            }
                            MetalDrawCall::DrawIndirect { args, .. } | MetalDrawCall::DrawIndexedIndirect { args, .. } => {
                                let mut encode = |buffer, offset| {
                                    state.push(&mut steps, Render::VertexBuffer { buffer, offset, index: msc::DRAW_ARGS_BIND_POINT });
                                    steps.push(d.call.indirect_draw(buffer, offset));
                                };
                                if let Some(batch) = batch {
                                    for record in batch.records() {
                                        encode(record.buffer, record.args_offset);
                                    }
                                } else {
                                    // Read by Metal as the title wrote it: no bound applies.
                                    frame_profile::count(FrameCounter::IndirectDrawUntranslated, 1);
                                    encode(&args.buffer, args.offset);
                                }
                            }
                            MetalDrawCall::DrawExpandedIndirect { .. } => {
                                let index_buffer = data_buf.expect("expanded indices were staged");
                                let index_buffer_offset = u64::from(st.generated_index_off.expect("checked before encoding"));
                                for record in batch.expect("expanded indirect draws are translated").records() {
                                    state.push(&mut steps, Render::VertexBuffer { buffer: record.buffer, offset: record.args_offset, index: msc::DRAW_ARGS_BIND_POINT });
                                    steps.push(Render::DrawIndexedIndirect {
                                        primitive_type: sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle,
                                        index_type: sys::WMTIndexType::WMTIndexTypeUInt32,
                                        index_buffer,
                                        index_buffer_offset,
                                        args_buffer: record.buffer,
                                        args_offset: record.args_offset,
                                    });
                                }
                            }
                            MetalDrawCall::DrawMesh { grid } => {
                                MESH_OK.fetch_add(1, Ordering::Relaxed);
                                steps.push(Render::DrawMesh { grid: *grid, object_tg: [1, 1, 1], mesh_tg: d.pso.mesh_tg });
                            }
                            MetalDrawCall::DrawMeshIndirect { .. } => {
                                for record in batch.unwrap().records() {
                                    MESH_OK.fetch_add(1, Ordering::Relaxed);
                                    steps.push(Render::DrawMeshIndirect {
                                        args_buffer: record.buffer,
                                        args_offset: record.args_offset,
                                        object_tg: [1, 1, 1],
                                        mesh_tg: d.pso.mesh_tg,
                                    });
                                }
                            }
                        }
                        if let Some((_, trace)) = &mut mesh_trace && d.pso.mesh {
                            trace.record(idx, steps.len() - first_draw_step);
                        }
                        encoded_draws.push(d);
                        if depth_uav_scope.is_enabled() {
                            encoded_draw_ops.push(start + idx);
                        }
                    }
                    if let Some(trace) = light_trace.as_deref_mut() {
                        trace.before_render(self, &mut passes, &mut readbacks, encoded_draws.iter().map(|draw| draw.as_ref()), &pass);
                    }
                    if let Some((id, mesh_commands)) = &mesh_trace
                        && let Some(trace) = light_trace.as_deref_mut()
                        && let Some(depth) = &first_draw.depth
                    {
                        trace.mesh_before(self, &mut passes, &mut readbacks, light_trace::MeshPass {
                            id: *id, desc: &pass, depth, start, planned: &ops[start..i], prepared: encoded_draws.len(),
                            mesh_commands, translated: &translated, staged: &staged, staging: data_buf,
                        });
                    }
                    if let Some(trace) = depth_index_trace.as_deref_mut() {
                        trace.before_render(self, &mut passes, &mut readbacks, &depth_heaps, start,
                            encoded_draws.iter().map(|draw| draw.as_ref()));
                    }
                    if depth_uav_scope.is_shadow() {
                        depth_uav_scope.record_shadow_readback(self, &mut passes, &mut readbacks, &encoded_draw_ops);
                    }
                    if exact_draw_slots.is_shadow() {
                        exact_draw_slots.record_shadow_readback(self, &mut passes, &mut readbacks, &encoded_draws);
                    }
                    let writer_pass = scene_writers.as_deref_mut().map(|probe| {
                        probe.note_scene_work(
                            MESH_OK.load(Ordering::Relaxed).saturating_sub(native.present_work.meshes),
                            (encoded_draws.len() as u64) + DRAW_OK.load(Ordering::Relaxed).saturating_sub(native.present_work.draws),
                        );
                        let mut info = probe.render(self, encoded_draws.iter().map(|draw| draw.as_ref()), &pass);
                        if resolved.is_some() && let Some(resolve) = probe.operation(ops[i + 1]) {
                            info.inline_resolve(resolve);
                        }
                        info
                    });
                    let writer_traced = scene_writers.as_deref_mut().zip(writer_pass.as_ref())
                        .is_some_and(|(probe, info)| probe.before(self, &mut passes, info));
                    let label = gpu_fault_info().then(|| format!(
                        "draws={} first_shader={} target={}x{}",
                        i - start, first_draw.pso.primary_shader.hash, pw, ph,
                    ));
                    let mark = gpu_profile::mark(&cb);
                    let known_attachments = resolved.is_none() && !depth_access.has_shadow_reads()
                        && depth_access.writes().is_empty() && !encoded_draws.is_empty()
                        && encoded_draws.iter().all(|draw| attachment_only(draw));
                    let independent = !writer_traced && !cb.tracks_encoder_hazards() && cb.has_intra_fences()
                        && known_attachments;
                    let attachments = if independent {
                        first_draw.targets.iter().filter_map(Option::as_ref)
                            .chain(first_draw.depth.iter())
                            .map(|target| (target.resource, target.texture.texture.handle()))
                            .collect::<std::collections::BTreeSet<_>>()
                    } else {
                        std::collections::BTreeSet::new()
                    };
                    if !cb.in_independent_fence_group() {
                        group_attachments.clear();
                    } else if !independent || attachments.iter().any(|(r, t)| group_attachments.iter().any(|(earlier_r, earlier_t)| r == earlier_r || t == earlier_t)) {
                        memory_order(&self.device).unwrap().join_batch(&mut passes, cb.independent_fence_group_needs_join());
                        group_attachments.clear();
                    }
                    cb.set_fence_wait_prev(!independent);
                    let resolves = resolved.as_ref().map(|(color, _)| *color);
                    let sky_target = first_draw.targets.first().and_then(Option::as_ref).filter(|t|
                        t.texture.pixel == sys::WMTPixelFormat::WMTPixelFormatRGBA16Float
                        && (t.texture.desc.width >> t.level).max(1) == 128 && (t.texture.desc.height >> t.level).max(1) == 128);
                    let depth_writes = first_draw.depth.as_ref().map(|_| [
                        clear_depth.is_some() || encoded_draws.iter().any(|draw| draw.pso.depth_write),
                        clear_stencil.is_some() || encoded_draws.iter().any(|draw| draw.pso.stencil_write),
                    ]);
                    let eager = mesh_trace.is_some() || writer_traced || !passes.is_batching() || attachmentless || fold_count != 0 || resolved.is_some() || sky_target.is_some()
                        || depth_writes.is_some_and(|aspects| aspects.contains(&true))
                        || depth_access.has_shadow_reads() || !depth_access.writes().is_empty();
                    if let Some(order) = event_order {
                        order.batch_barrier(&mut passes);
                    }
                    // VICTORY_METAL_STAGE_FENCE_FRAGMENT: off, nothing is built or counted.
                    let (fence_wait, outcome) = stage_fence::choose(fence_mode, cb.has_intra_fences(),
                        || stage_fence::wire::draw_facts(&ops[start..i], &encoded_draws),
                        || stage_fence::wire::graph(data_buf, &steps, &encoded_draws));
                    if let Some(outcome) = outcome {
                        stage_fence::count(outcome, fence_wait);
                    }
                    let wait = if fence_wait == stage_fence::NARROW_WAIT {
                        victory_metal::RenderWait::AfterPreFragment
                    } else {
                        victory_metal::RenderWait::AllStages
                    };
                    // SAFETY: ops own the attachments, resolve, pipelines
                    // and guest buffers. The locked ring and indirect arena own
                    // all generated buffers until after this fragment flushes.
                    let mut encode = || unsafe { passes.render_waiting_with_live_objects(&pass, resolves.as_slice(), &steps, label.as_deref(), wait) };
                    if known_attachments {
                        cb.title_encoder(first_draw.targets.iter().flatten().chain(first_draw.depth.iter())
                            .map(|t| (t.resource, t.texture.texture.handle()))
                            .chain(depth_access.native_targets().map(|t| (t.resource_key, t.texture.handle()))), encode)
                    } else { encode() };
                    cb.set_fence_wait_prev(true);
                    let encoded_pass = !eager || passes.finish_last();
                    if let Some(trace) = light_trace.as_deref_mut()
                        && let Some(target) = &first_draw.depth
                    {
                        if let Some((id, _)) = mesh_trace {
                            trace.mesh_after(self, &mut passes, &mut readbacks, id, target, &pass, encoded_pass);
                        }
                        if encoded_pass && clear_depth.is_some()
                            && let Some(offset) = folded_clears.iter().rposition(|op|
                                matches!(op, MetalOp::ClearDsv { clear_depth: Some(_), .. }))
                        {
                            trace.depth_clear(target, &pass, clear_start + offset);
                        }
                    }
                    if encoded_pass {
                        barrier_tally.draw(clear_start, draw_index);
                        if pass_sync_saved != 0 {
                            INDIRECT_SYNC_CUTS_SAVED.fetch_add(pass_sync_saved, Ordering::Relaxed);
                        }
                        if matches!(render_break, EncoderBreak::Reason(Split::RenderWriterTranslate))
                            && tracing::enabled!(target: "metal_indirect_splits", tracing::Level::DEBUG)
                            && let Some(MetalOp::Draw(next)) = ops.get(i).copied()
                        {
                            trace_indirect_split(cur_frame, start, &ops[start..i], next);
                        }
                        if frame_profile::breaks_enabled() {
                            if previous_render.is_some_and(|previous| same_targets(previous, first_draw, true)) {
                                encoder_break(EncoderBreak::Reason(Split::SameAttachments), 1);
                            }
                            previous_render = Some(first_draw);
                            encoder_break(render_break, 1);
                        }
                        if independent {
                            group_attachments.extend(attachments);
                        }
                        frame_profile::note_pass(&cb, 'r', &first_draw.pso.primary_shader.hash);
                        if census_on {
                            let barriers = steps.iter().filter(|step| matches!(step, Render::Barrier)).count() as u64;
                            dispatch_census::record(|census| {
                                for draw in &encoded_draws {
                                    census.draw(&draw.pso.primary_shader.hash, draw.call.reads_indirect_args());
                                }
                                census.render_barriers(barriers);
                            });
                        }
                        if mark.is_some() || super::metal_deps_census::enabled() {
                            let class = if attachmentless { EncoderClass::Attachmentless } else { EncoderClass::Title };
                            // Stamped by the draws it encoded, not the planned first.
                            let stamp = gpu_profile::pass_stamp(encoded_draws.iter().map(|draw| {
                                (draw.pso.primary_shader.hash.as_str(), draw.pso.pixel_shader.as_ref().map(|shader| shader.hash.as_str()))
                            }));
                            if mark.is_some() {
                                gpu_profile::note_title(&cb, mark, class, stamp, encoded_draws.len(), 0);
                                let textures: Vec<&MetalTexture> = first_draw.targets.iter().flatten().map(|t| &*t.texture)
                                    .chain(first_draw.depth.iter().map(|d| &*d.texture)).collect();
                                gpu_profile::note_render(&cb, mark, &pass, &textures);
                            }
                            if super::metal_deps_census::enabled() {
                                let d_reads: Vec<u64> = depth_access.native_targets()
                                    .map(|t| super::metal_deps_census::texture_key(t.resource_key, t.texture.handle())).collect();
                                let d_writes: Vec<u64> = depth_access.writes().values()
                                    .map(|tex| super::metal_deps_census::texture_key(tex.resource_key, tex.texture.handle())).collect();
                                deps_census::note_render_pass(&cb, mark, first_draw, &encoded_draws, &pass, folded_clears, stamp.0, &d_reads, &d_writes);
                            }
                        }
                        if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()).filter(|_| writer_traced) {
                            probe.after(self, &mut passes, info, true);
                        }
                        super::metal_fx::xray_draw(cur_frame, first_draw, i - start);
                        if let Some(probe) = bink_probe.as_deref_mut() {
                            probe.draw(self, &mut passes, &mut readbacks, cur_frame, &encoded_draws, &pass);
                        }
                        if let Some(trace) = trace.as_deref_mut() {
                            if !folded_clears.is_empty() {
                                trace.clear(folded_clears);
                            }
                            trace.render(first_draw, &ops[start..i]);
                        }
                        if let Some(trace) = light_trace.as_deref_mut() {
                            let mut encoded = encoded_draws.iter().copied().peekable();
                            let draws = ops[start..i].iter().enumerate().map(|(index, op)| {
                                let MetalOp::Draw(draw) = op else { unreachable!() };
                                let recorded = encoded.next_if(|&next| Arc::ptr_eq(next, draw)).is_some();
                                (index, recorded, draw.as_ref(), translated.get(index).and_then(Option::as_ref))
                            });
                            trace.render(self, &mut passes, &mut readbacks, draws,
                                encoded_draws.first().map(|draw| draw.as_ref()), &pass);
                        }
                        if let Some(target) = sky_target {
                            for op in &ops[start..i] {
                                let MetalOp::Draw(draw) = op else { unreachable!() };
                                if let Some(pixel) = &draw.pso.pixel_shader {
                                    // This is the only draw that can establish a sky source.
                                    if !pixel.is_ambient_sky() {
                                        continue;
                                    }
                                    ambient.get_or_init(|| new_ambient(&self.device));
                                    if let Some(Some(ambient)) = ambient.get_mut() {
                                        ambient.retain_sky(&target.texture, target.level, target.slice);
                                    }
                                }
                            }
                        }
                        PASS_COUNT.fetch_add(1, Ordering::Relaxed);
                        DRAW_OK.fetch_add((i - start - dropped) as u64, Ordering::Relaxed);
                        if attachmentless {
                            ATTACHMENTLESS_DRAWS.fetch_add(encoded_draws.len() as u64, Ordering::Relaxed);
                        }
                        let profile_draws = frame_profile::enabled();
                        let track_sky_cut = sky_selection.is_some_and(|(selection, _)| selection.cuts());
                        if profile_draws || track_sky_cut {
                            let kinds = |f: fn(&MetalDrawCmd) -> bool| encoded_draws.iter().filter(|d| f(d)).count() as u64;
                            let meshes = kinds(|d| d.pso.mesh);
                            if profile_draws {
                                frame_profile::count(FrameCounter::Draws, encoded_draws.len() as u64);
                                frame_profile::count(FrameCounter::RectDraws, kinds(|d| d.pso.geometry.is_some() && !d.pso.triangle_list_only));
                                frame_profile::count(FrameCounter::MeshDraws, meshes);
                            }
                            if track_sky_cut {
                                sky_probe.note_mesh_draws(meshes);
                            }
                        }
                        DRAW_SKIP.fetch_add(dropped as u64, Ordering::Relaxed);
                        all_ok.require(dropped == 0);
                        if crate::queue::live_stats() {
                            let indexed_indirect = ops[start..i].iter().filter(|op| {
                                matches!(op, MetalOp::Draw(draw) if matches!(draw.call, MetalDrawCall::DrawIndexedIndirect { .. }))
                            }).count();
                            INDEXED_INDIRECT_DRAWS.fetch_add(indexed_indirect as u64, Ordering::Relaxed);
                        }
                        if let Some((target, aspects)) = first_draw.depth.as_ref().zip(depth_writes) {
                            if blit_diet != super::metal_depth_blit_diet::Mode::Off {
                                super::metal_depth_blit_diet::check(cur_frame, diet_planes, aspects);
                            }
                            target.native_depth_written(aspects);
                        }
                        if dropped > 0 {
                            let executed: Vec<_> = encoded_draws.iter().enumerate().map(|(k, draw)| {
                                let slots = exact_draw_slots
                                    .active_depth_slots(draw)
                                    .or_else(|| encoded_draw_ops.get(k).and_then(|&op_idx| depth_uav_scope.active_slots(op_idx)));
                                let binding = draw.depth_binding_with(slots);
                                (resolve_depth(&mut depth_resolver, &depth_heaps, binding), binding.attachment)
                            }).collect();
                            depth_access.replace_pass(executed_shadow(
                                executed.into_iter().map(|(id, attached)| depth_resolver.access(id, attached, None)),
                            ));
                        }
                        trace_depth_shadow_marks(depth_trace, "draw", &mut depth_resolver, &depth_heaps, depth_access.writes(),
                            encoded_draws.iter().enumerate().map(|(k, draw)| {
                                let slots = exact_draw_slots
                                    .active_depth_slots(draw)
                                    .or_else(|| encoded_draw_ops.get(k).and_then(|&op_idx| depth_uav_scope.active_slots(op_idx)));
                                draw.depth_binding_with(slots)
                            }));
                        depth_encoding.shadow_accessed_view(&depth_access.view());
                        if let Some((color, dst_resource)) = resolved {
                            // The hint and the resolve ran in this pass's store.
                            i += 2;
                            note_inline_resolve();
                            if let Some(trace) = trace.as_deref_mut() {
                                trace.writes.insert(WriteKey::Resource(dst_resource));
                                trace.passes.push((
                                    "resolve",
                                    format!("resource={dst_resource:#x} mip={} slice={} inline", color.level, color.slice),
                                ));
                            }
                        }
                    } else {
                        if fold_count != 0 {
                            no_fold_before = draw_index;
                            i = clear_start;
                            continue;
                        }
                        all_ok.fail();
                        DRAW_SKIP.fetch_add((i - start) as u64, Ordering::Relaxed);
                        report_draw_drops(&ops[start..i], "render encoder failed");
                    }
                    if let Some(order) = event_order {
                        order.batch_barrier(&mut passes);
                    }
                    scratch.render_steps = recycle(steps);
                    scratch.rectangle_steps = recycle(rectangle_steps);
                    scratch.encoded_draws = recycle(encoded_draws);
                    scratch.staged = staged;
                }
                MetalOp::SkinFill(fill) => {
                    let _stage = frame_profile::nested(FrameStage::EncodeCompute);
                    let _class = gpu_profile::scope(&cb, EncoderClass::SkinFill);
                    let _census = deps_census::unexact_compute(&cb);
                    let helper = ambient.get_or_init(|| new_ambient(&self.device));
                    let mut steps = Vec::new();
                    if let Some(helper) = helper
                        && helper.append_skin_fill(&mut steps, fill)
                    {
                        let label = gpu_fault_info().then_some("ambient skin fill");
                        if cb.compute_labeled(&steps, label).is_ok() {
                            encoder_break(EncoderBreak::Helper(OpTag::SkinFill), 1);
                            compute_passes += 1;
                            if census_on {
                                let barriers = steps.iter().filter(|step| matches!(step, Compute::Barrier)).count() as u64;
                                dispatch_census::record(|census| census.helper_encoder(dispatch_census::Helper::SkinFill, native_dispatches(&steps), barriers));
                            }
                        } else {
                            static SAID: std::sync::Once = std::sync::Once::new();
                            SAID.call_once(|| tracing::warn!("Metal ambient: the skin fill could not encode"));
                        }
                    }
                    i += 1;
                }
                MetalOp::Rt(run) => {
                    let _stage = frame_profile::nested(FrameStage::EncodeRt);
                    let _class = gpu_profile::scope(&cb, EncoderClass::Rt);
                    let _census = deps_census::unexact_blit(&cb);
                    if let Some(native) = super::metal_rt_bridge::active() {
                        async_queue::rt_build();
                        let order = memory_order(&self.device);
                        // Outside the fence chain (AS encoders): an event, as
                        // for MetalFX; the blit: the chain's barrier.
                        let barrier = |cb: &CommandBuffer, outside: bool| {
                            if let Some(order) = order {
                                if outside { order.event_barrier(cb) } else { order.barrier(cb) }
                            }
                        };
                        native.execute(&cb, run, cur_frame, &barrier);
                    }
                    i += 1;
                }
                MetalOp::Upscale(op) => {
                    let _stage = frame_profile::nested(FrameStage::MetalFx);
                    let (dispatch, textures) = op.as_ref();
                    let mut reads = DepthPassTargets::default();
                    if let Some(depth) = &textures.depth_texture {
                        depth.add_native_depth(&mut reads, 0, 0, [true, false]);
                    }
                    if sync_depth(depth_encoding, &mut passes, &reads, None, &|_| "upscale_read").is_err() {
                        all_ok.fail();
                        i += 1;
                        continue;
                    }
                    let mut fx = self.fx.lock().unwrap_or_else(|e| e.into_inner());
                    fx.frame_input = None;
                    let start = profile_start.map(|_| Instant::now());
                    let writer_pass = scene_writers.as_deref().and_then(|probe| probe.operation(ops[i])).map(|mut info| {
                        info.upscale_input(self, dispatch.color.id, textures.color.handle());
                        info
                    });
                    if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                        probe.note_scene_work(1, 0);
                        probe.before(self, &mut passes, info);
                    }
                    // MetalFX creates opaque encoders outside the fence chain.
                    if cb.has_intra_fences() {
                        memory_order(&self.device).unwrap().event_barrier(&cb);
                    }
                    let _census = deps_census::unexact_compute(&cb);
                    let result = {
                        let _class = gpu_profile::scope(&cb, EncoderClass::MetalFx);
                        let barrier = |cb: &CommandBuffer| {
                            if cb.has_intra_fences() {
                                memory_order(&self.device).unwrap().event_barrier(cb);
                            }
                        };
                        fx.process_upscale(&self.device, &cb, cur_frame, dispatch, textures, &barrier)
                    };
                    if cb.has_intra_fences() {
                        memory_order(&self.device).unwrap().event_barrier(&cb);
                    }
                    if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                        probe.after(self, &mut passes, info, matches!(&result, Ok(Some(_))));
                    }
                    metalfx_us += elapsed_us(start);
                    match result {
                        Ok(Some(method)) => {
                            // MetalFX manages its own encoders; charge the scale as one unit.
                            cb.record_encoder();
                            encoder_break(EncoderBreak::Helper(OpTag::Upscale), 1);
                            if let Some(trace) = trace.as_deref_mut() {
                                trace.writes.insert(WriteKey::Resource(dispatch.output.id));
                                trace.passes.push(("upscale", format!("output={:#x}", dispatch.output.id)));
                            }
                            fx.frame_input = FrameGenInput::from_upscale(*dispatch, textures)
                                .map(|input| (textures.output.handle(), input));
                            crate::ffx::note_upscale(crate::ffx::UpscaleSeen {
                                render_size: dispatch.render_size,
                                color_size: [textures.color.width() as u32, textures.color.height() as u32],
                                output_size: [textures.output.width() as u32, textures.output.height() as u32],
                                method: match method {
                                    super::metal_fx::ScaleMethod::Temporal => "temporal",
                                    super::metal_fx::ScaleMethod::Spatial => "spatial",
                                },
                            });
                            let scales = METALFX_UPSCALES.fetch_add(1, Ordering::Relaxed) + 1;
                            if scales.is_power_of_two() {
                                tracing::info!(frame = cur_frame, scales, ?method, "MetalFX upscale encoded");
                            }
                        }
                        Ok(None) => all_ok.fail(),
                        Err(error) => {
                            tracing::warn!(%error, "validated MetalFX upscale failed to encode");
                            all_ok.fail();
                        }
                    }
                    i += 1;
                }
                MetalOp::CopyTexture { .. } | MetalOp::CopyBufferToTexture { .. } | MetalOp::CopyTextureToBuffer { .. } => {
                    let _stage = frame_profile::nested(FrameStage::EncodeCopy);
                    let writer_pass = scene_writers.as_deref().and_then(|probe| probe.operation(ops[i]));
                    let run = if writer_pass.is_none() {
                        let copies = ops[i..].iter().take_while(|op| {
                            scene_writers.as_deref().is_none_or(|probe| probe.operation(op).is_none())
                        });
                        texture_copy_run(copies.copied().map_while(MetalOp::copy_access))
                    } else { 1 };
                    let first = i;
                    let copies = &ops[i..i + run];
                    i += run;
                    let mut reads = DepthTargets::new();
                    let mut depth_writes = DepthTargets::new();
                    for op in copies { op.copy_depth(&mut reads, &mut depth_writes); }
                    let sources: Option<std::collections::BTreeSet<_>> = depth_reasons.then(|| reads.keys().copied().collect());
                    let preserve = depth_writes.len();
                    let compute_lane = async_queue::current() == QueueLane::Compute;
                    if super::metal_depth_elide::run_elides(super::metal_depth_elide::mode(), compute_lane, writer_pass.is_some()) {
                        // E1: a destination one copy of the run overwrites whole needs no preserve.
                        let whole: Vec<_> = (first..).zip(copies)
                            .filter_map(|(at, op)| op.depth_overwrite(unready_copies.encodes(at))).collect();
                        let kept: Vec<_> = depth_writes.iter().filter(|&(&key, &texture)| {
                            let at = super::metal_depth_elide::Overwritten { texture: key.texture, level: key.level, slice: key.slice };
                            let keep = super::metal_depth_elide::preserve_needed(at, reads.contains_key(&key), &whole);
                            if !keep && depth_census {
                                super::metal_depth_elide::note_copy_elided(
                                    texture.depth_native_sync_bytes(key, depth_encoding.last_exit(texture.resource_key)));
                            }
                            keep
                        }).map(|(&key, &texture)| (key, texture)).collect();
                        reads.extend(kept);
                    } else {
                        reads.extend(depth_writes.iter().map(|(&key, &texture)| (key, texture)));
                    }
                    // The sync drains the open passes for any depth it is asked; elided, it still does.
                    if reads.is_empty() && preserve != 0 { passes.drain(); }
                    let reason = |key| copy_depth_reason(
                        sources.as_ref().is_some_and(|keys| keys.contains(&key)),
                        depth_writes.contains_key(&key),
                    );
                    if sync_depth(depth_encoding, &mut passes, &DepthPassTargets::from(reads), None, &reason).is_err() {
                        all_ok.fail();
                        continue;
                    }
                    if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                        probe.before(self, &mut passes, info);
                    }
                    let mark = gpu_profile::mark(&cb);
                    {
                        let mut blit = passes.blit();
                        for (at, op) in (first..).zip(copies) {
                            match op {
                                MetalOp::CopyTexture { src, src_slice, src_mip, src_origin, size, dst, dst_slice, dst_mip, dst_origin, cast } => {
                                    let (Some(sm), Some(dm)) = (src.metal_mip(*src_mip), dst.metal_mip(*dst_mip)) else {
                                        super::metal_texture_trim::note_missing_hit(
                                            "copy_texture",
                                            src.alloc_first_mip.max(dst.alloc_first_mip),
                                            (*src_mip).min(*dst_mip),
                                        );
                                        continue;
                                    };
                                    if !unready_copies.encodes(at) {
                                        super::metal_remap_keep::note_unverified_copy("copy_texture_unverified");
                                        continue;
                                    }
                                    cast.encode(&mut blit, (&src.texture, *src_slice, sm, *src_origin), *size, (&dst.texture, *dst_slice, dm, *dst_origin));
                                }
                                MetalOp::CopyBufferToTexture { src, src_offset, bytes_per_row, bytes_per_image, size, dst, dst_slice, dst_mip, dst_origin } => {
                                    let Some(dm) = dst.metal_mip(*dst_mip) else {
                                        super::metal_texture_trim::note_missing_hit("copy_buf_to_tex", dst.alloc_first_mip, *dst_mip);
                                        continue;
                                    };
                                    blit.copy_from_buffer_to_texture(src, *src_offset, *bytes_per_row, *bytes_per_image, *size, &dst.texture, *dst_slice, dm, *dst_origin);
                                }
                                MetalOp::CopyTextureToBuffer { src, src_slice, src_mip, src_origin, size, dst, dst_offset, bytes_per_row, bytes_per_image } => {
                                    let Some(sm) = src.metal_mip(*src_mip) else {
                                        super::metal_texture_trim::note_missing_hit("copy_tex_to_buf", src.alloc_first_mip, *src_mip);
                                        // Its buffer bytes stay unwritten.
                                        direct_indirect::note_drop(direct_indirect::DropSite::Encode);
                                        continue;
                                    };
                                    // A kept remap's level its staging could not check (mapping busy),
                                    // or a withdrawn one: old pixels, never copied out.
                                    if !unready_copies.encodes(at) {
                                        super::metal_remap_keep::note_unverified_copy("copy_tex_to_buf_unverified");
                                        direct_indirect::note_drop(direct_indirect::DropSite::Encode);
                                        continue;
                                    }
                                    blit.copy_from_texture_to_buffer(&src.texture, *src_slice, sm, *src_origin, *size, dst, *dst_offset, *bytes_per_row, *bytes_per_image);
                                }
                                _ => unreachable!("planned a texture copy"),
                            }
                        }
                    }
                    let encoded = (writer_pass.is_none() && depth_writes.is_empty() && passes.is_batching()) || passes.finish_last();
                    if encoded {
                        gpu_profile::note_copy(&cb, mark, EncoderClass::Copy, || {
                            copies.iter().map(|op| {
                                let (size, pixel) = match op {
                                    MetalOp::CopyTexture { size, src, .. } | MetalOp::CopyTextureToBuffer { size, src, .. } => (size, src.pixel),
                                    MetalOp::CopyBufferToTexture { size, dst, .. } => (size, dst.pixel),
                                    _ => unreachable!("planned a texture copy"),
                                };
                                size.iter().product::<u64>() * u64::from(gpu_profile::plane_bytes(pixel.0, gpu_profile::COLOR))
                            }).sum()
                        });
                        deps_census::note_texture_copy_blit(&cb, mark, copies);
                        if let Some((probe, info)) = scene_writers.as_deref_mut().zip(writer_pass.as_ref()) {
                            probe.after(self, &mut passes, info, true);
                        }
                        encoder_break(EncoderBreak::Helper(copies[0].tag()), 1);
                        mark_depth_written(&depth_writes, DepthFreshness::Native);
                        if super::metal_invalid_writes::enabled() {
                            // What this copy writes into guest memory, should its buffer never be committed.
                            writes.extend(copies.iter().filter_map(|op| match op {
                                MetalOp::CopyTextureToBuffer { dst, dst_offset, bytes_per_image, size, .. } => Some(MemoryWrite::lost(
                                    super::metal_invalid_writes::Lost::CopyTextureToBuffer,
                                    dst.cpu_address.unwrap_or(dst.gpu_address).saturating_add(*dst_offset), u64::from(*bytes_per_image) * size[2])),
                                _ => None,
                            }));
                        }
                    }
                    else { all_ok.fail(); }
                }
                MetalOp::CopyBuffer { src, src_offset, dst, dst_offset, len, ranges, byte_copy: true } => {
                    let _stage = frame_profile::nested(FrameStage::EncodeCopy);
                    i += 1;
                    if self.encode_byte_copy(&mut passes, &mut indirect, (src, *src_offset), (dst, *dst_offset), *len, ranges) {
                        byte_copied.push((ranges.dst.0 as usize, *len as usize));
                    } else {
                        all_ok.fail();
                        unencoded_copies.push(*ranges);
                    }
                }
                MetalOp::CopyBuffer { .. } | MetalOp::WriteBuffer { .. } => {
                    let _stage = frame_profile::nested(FrameStage::EncodeCopy);
                    let run = memory_blit_run(&ops[i..], cb.has_intra_fences());
                    let copies = &ops[i..i + run];
                    note_blit_fallbacks(&ops[compute_fold::in_gap(&blit_fallback, i..i + run)],
                        write_in_cs_pipeline().is_some(), copy_in_cs_pipeline().is_some());
                    i += run;
                    // Made before any buffer that encodes copies (a lane's
                    // order exists before the lane turns on).
                    let Some(order) = memory_order(&self.device) else {
                        tracing::warn!("Metal memory ordering event unavailable: buffer copies not encoded");
                        all_ok.fail();
                        continue;
                    };
                    order.batch_barrier(&mut passes);
                    let mark = gpu_profile::mark(&cb);
                    let first_write = writes.len();
                    let mut bytes_copied = 0;
                    {
                        let mut blit = passes.blit();
                        for op in copies {
                            match op {
                                MetalOp::CopyBuffer { src, src_offset, dst, dst_offset, len, .. } => {
                                    blit.copy_buffer(src, *src_offset, dst, *dst_offset, *len);
                                    bytes_copied += len;
                                }
                                MetalOp::WriteBuffer { dst, offset, address, value, bytes } => {
                                    if let Some(data) = data_guard.as_ref()
                                        && let Some(src_offset) = push_bytes(&value.to_le_bytes()[..*bytes]) {
                                        blit.copy_buffer(&data.buffer, src_offset, dst, *offset, *bytes as u64);
                                        writes.push(MemoryWrite::value(*address as usize, *bytes, *value));
                                    } else {
                                        all_ok.fail();
                                        tracing::warn!(address, bytes, "Metal bottom-of-pipe write exceeded staging");
                                    }
                                }
                                MetalOp::UavBarrier(_) => {}
                                _ => unreachable!("planned buffer blit"),
                            }
                        }
                    }
                    // Publish CPU-visible writes only after the bridge accepted
                    // this encoder. Plain copies can stay in the batch.
                    if (first_write == writes.len() && passes.is_batching()) || passes.finish_last() {
                        let class = if first_write == writes.len() { EncoderClass::Copy } else { EncoderClass::WriteBuffer };
                        gpu_profile::note_copy(&cb, mark, class, || bytes_copied);
                        deps_census::note_buffer_copy_blit(&cb, mark, copies);
                        encoder_break(EncoderBreak::Helper(copies[0].tag()), 1);
                        for write in &writes[first_write..] { crate::note_write(write.address, write.bytes, 1); }
                        if super::metal_invalid_writes::enabled() {
                            // What the copies write into guest memory, should this buffer never be committed.
                            writes.extend(copies.iter().filter_map(|op| match op {
                                MetalOp::CopyBuffer { ranges, .. } => Some(MemoryWrite::lost(
                                    super::metal_invalid_writes::Lost::CopyBuffer, ranges.dst.0, ranges.dst.1 - ranges.dst.0)),
                                _ => None,
                            }));
                        }
                    } else {
                        writes.truncate(first_write);
                        all_ok.fail();
                    }
                    order.batch_barrier(&mut passes);
                }
                // The transition ends any grouped pass. Its native consumer
                // copies the subresources it actually uses.
                MetalOp::DepthToNative { resource } => {
                    depth_encoding.uav_exit(*resource);
                    i += 1;
                }
                // Only the passes around them read these (`TilePlan`).
                MetalOp::Discard { resource, texture, subresource } => {
                    deps_census::note_discard(*resource, texture, *subresource);
                    i += 1;
                }
                MetalOp::ResolveUnread { .. } => i += 1,
                MetalOp::UavBarrier(_) => {
                    if let Some(order) = memory_order(&self.device) {
                        order.batch_barrier(&mut passes);
                    } else {
                        cb.hazard_boundary();
                    }
                    i += 1;
                }
                MetalOp::Wait(_) | MetalOp::Write { .. } | MetalOp::CopyMemory { .. } => {
                    unreachable!("the guest queue handles CPU-side memory synchronization");
                }
            }
        }
        if !deps_barriers.is_empty() {
            deps_census::drain_barriers(deps_barriers, &mut deps_barrier_cursor, ops.len());
        }
        encode_phases::end();
        // `VICTORY_METAL_FGRAPH_PROBE`: the direct buffer again.
        if let Some((direct, at, scope)) = probe_side.take() {
            all_ok.require(passes.flush() == 0);
            drop(passes);
            drop(scope);
            // Its next pass, from a later op, follows every pass in it.
            cb.hazard_boundary();
            let side = std::mem::replace(&mut cb, direct);
            fgraph_probe::add(fgraph_probe::Count::MovedEncoders, side.encoder_count().saturating_sub(at) as u64);
            fgraph_probe::park_side(side);
            passes = PassBatch::for_submission(&cb, coalesce);
        }
        if let Some(tbdr) = tbdr {
            note_tbdr_merges(tbdr);
        }

        all_ok.require(passes.flush() == 0);
        drop(passes);
        scratch.e5_sub_compute.clear();
        native.scratch = scratch;
        // Attachment tracking is submission-local. Join every outstanding
        // sibling before the command buffer can leave this submission, even
        // when a later caller keeps the buffer open for coalescing.
        encoder_break(EncoderBreak::Reason(Split::SubmissionEnd), 1);
        cb.hazard_boundary();
        if cb.in_independent_fence_group() {
            memory_order(&self.device).unwrap().finish_group(&cb);
        }
        let recorded = cb.encoder_count() != 0
            || depth_encoding.barrier_count() != fragment_depth_barriers
            || !writes.is_empty()
            // `VICTORY_METAL_FGRAPH_PROBE`: its side buffer commits with it.
            || fgraph_probe::side_pending();
        let flush = cb.recording_failed() || should_flush_open(false, cb.encoder_count(), started.elapsed())
            || cb_coalesce::take_flush_request();
        // Nothing is kept open past a shutdown request: the commit refuses
        // it (`commit_native`) instead of leaving a buffer uncommitted.
        // Nor is a compute-lane buffer, unless `VICTORY_METAL_ASYNC_CB_KEEP=1`:
        // direct-lane work ordered after the compute lane's committed work
        // must find this submission in it, and a direct-lane submission
        // closes an open compute-lane buffer first (`must_close`).
        let planned = buffer_end(coalesce, resumed, recorded, flush);
        let end = cb_keep::end_now(lane, super::metal_shutdown::requested(), planned);
        cb_keep::end(lane, planned, end, cb.encoder_count());
        let mut defer_taint_seal: Option<u64> = None;
        match end {
            BufferEnd::Keep => {
                // Native submissions are serialized, so this is the serial
                // the open buffer receives when committed. Reserve its ring
                // and indirect ranges now, even across subsequent batches.
                let serial = latest_submission() + 1;
                indirect.submitted(serial);
                native.keep_open(OpenBuffer { lane, cb, writes, clamps, targets: writeback_targets, readbacks, started, rt_proof });
                super::metal_depth_uav_scope::note_submission_parked_open();
                if !unencoded_copies.is_empty() {
                    for ranges in &unencoded_copies {
                        let len = ranges.dst.1.saturating_sub(ranges.dst.0);
                        super::metal_depth_uav_scope::note_submission_gpu_write_range(ranges.dst.0, Some(len));
                    }
                    defer_taint_seal = Some(serial);
                }
                last_serial = Some(serial);
            }
            BufferEnd::Commit => {
                let start = profile_clock();
                note_commit(if coalesce && !cb.recording_failed() {
                    CommitReason::Open(open_commit_reason(cb.encoder_count(), started.elapsed()))
                } else {
                    CommitReason::Other
                }, cb.encoder_count());
                rt_track::vouch(rt_proof);
                let serial = self.commit_native(cb, None, None, writes, clamps, writeback_targets, readbacks);
                super::metal_rt_bridge::seal(serial.unwrap_or_else(latest_submission));
                let seal_serial = serial.or(last_serial).unwrap_or_else(latest_submission);
                if unencoded_copies.is_empty() {
                    super::metal_depth_uav_scope::note_submission_sealed(seal_serial);
                } else {
                    defer_taint_seal = Some(seal_serial);
                }
                if let Some(serial) = serial {
                    indirect.submitted(serial);
                    last_serial = Some(serial);
                } else {
                    all_ok.fail();
                }
                NATIVE.set_uncommitted(false);
                commit_wait_us += elapsed_us(start);
            }
            // Nothing in it: a fresh buffer that recorded nothing.
            BufferEnd::Discard => {
                cb_coalesce_v3::clear_open_writes();
                super::metal_rt_bridge::seal(latest_submission());
                let seal_serial = last_serial.unwrap_or_else(latest_submission);
                if unencoded_copies.is_empty() {
                    super::metal_depth_uav_scope::note_submission_sealed(seal_serial);
                } else {
                    // Keep submission taint active until CPU-fallback byte copies finish below.
                    defer_taint_seal = Some(seal_serial);
                }
                NATIVE.set_uncommitted(false);
            },
        }
        if let Some(serial) = last_serial {
            native.staging[slot] = StagingFrame {
                tables: next_table.get() - base_table,
                bytes: (next_byte.get() - base_byte).next_multiple_of(16),
                last: serial,
            };
        }
        if profile_start.is_some() {
            let cpu_encode_us = elapsed_us(encode_start)
                .saturating_sub(commit_wait_us.saturating_sub(staging_wait_us) + depth_sync_us + metalfx_us);
            tracing::info!(
                frame = cur_frame, ops = ops.len(), setup_us, cpu_encode_us, depth_sync_us,
                metalfx_us, commit_wait_us, waits, compute_passes, budget_splits, particle_batch_elided, ok = all_ok.0,
                "Metal submission timing"
            );
        }
        if !byte_copied.is_empty() {
            byte_copies_written(last_serial, byte_copied);
        }
        if !unencoded_copies.is_empty() {
            // Waiting may commit the open buffer: only without the state.
            drop(state);
            copy_after_submission(&unencoded_copies, last_serial.unwrap_or_else(latest_submission));
            if let Some(seal_serial) = defer_taint_seal {
                super::metal_depth_uav_scope::note_submission_sealed(seal_serial);
            }
        }
        last_serial
    }
}

/// Whether everything of a submission was encoded. Work left out may be
/// a producer of indirect arguments: each failure notes a drop at once, so
/// no encoder planned after it in this or a later submission dispatches
/// from what it left unwritten.
struct EncodeOk(bool);

impl EncodeOk {
    fn fail(&mut self) {
        self.0 = false;
        direct_indirect::note_drop(direct_indirect::DropSite::Encode);
    }

    fn require(&mut self, ok: bool) {
        if !ok {
            self.fail();
        }
    }
}

fn report_draw_drops(ops: &[&MetalOp], reason: &'static str) {
    for &op in ops {
        let MetalOp::Draw(draw) = op else { unreachable!() };
        let kind = if draw.pso.mesh { DropKind::Mesh } else { DropKind::Draw };
        metal_telemetry::record(kind, Some(&draw.pso.primary_shader.hash), reason, 1);
    }
}

fn new_ambient(device: &Device) -> Option<super::metal_ambient::Ambient> {
    super::metal_ambient::Ambient::new(device)
        .inspect_err(|error| tracing::warn!(%error, "Metal ambient lighting unavailable"))
        .ok().flatten()
}

/// Ensures shader emitter targets Apple Silicon Wave32 / no-fp64 in render mode.
pub(crate) fn configure_shader_target() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        tracing::info!("Metal native mode: shaders lowered for Apple Silicon Wave32 (no D3D12 host)");
        crate::pipeline::dxil_warm::set_metal_shader_target();
    });
}
