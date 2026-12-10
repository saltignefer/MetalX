//! `VICTORY_METAL_BARRIER_ACCESS_CENSUS=1` (E12 Part A; off by default; `1`, `on` or `true`):
//! census of the title's D3D12 enhanced barriers (`barrier_groups`) and whether indirect compute
//! dispatch argument buffers were write-protected for the entire interval `[batch_start..=record]`
//! within their own command list.
//!
//! Observation only: never alters plans, encoders, barriers, or submission order.
//! When off, [`enabled`] is a single `Relaxed` atomic load with zero heap allocations and zero
//! behavioral or timing changes.
//!
//! # Command-list boundary rule
//!
//! Command-list close order is not execution order. Write-protection established by an enhanced
//! buffer barrier NEVER carries across command-list boundaries: protection ends at the end of the
//! command list that recorded the barrier.
//!
//! # CPU-written vs GPU-written indirect argument buffers
//!
//! On Xbox Series UMA, title buffers live in shared memory (`guest` buffers). GPU-written indirect
//! argument buffers are transitioned by enhanced buffer barriers (e.g. `UNORDERED_ACCESS ->
//! INDIRECT_ARGUMENT`), whereas CPU-written indirect argument buffers (e.g. upload-heap buffers or
//! CPU-filled ring buffers) are not transitioned by GPU buffer barriers and therefore classify as
//! `NoInfo` (and stay on their own path in Part B).
//!
//! # Periodic summary (`[vm-barrier-access]`)
//!
//! One line every [`WINDOW_FRAMES`] recording frames (and on [`flush`] at shutdown):
//!
//! ```text
//! [vm-barrier-access] frame=F frames=N buf_barriers=B tex_barriers=T global_barriers=G unknown_barriers=U
//!   w_to_ind=WI w_to_read=WR read_to_w=RW other=O null_res=NR partial_range=PR
//!   break_protected=BP break_writable=BW break_no_info=BN
//!   nonhoist_protected=NP nonhoist_writable=NW nonhoist_no_info=NN
//!   heads=<hash16:p/w/n,...|-> empty_by_head=<hash16:count,...|->
//! ```

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::metal_submit_plan::{ComputeStep, DispatchGrid};
use crate::resource::BufferMemoryKind;

/// Recording frames per `[vm-barrier-access]` summary line.
pub(crate) const WINDOW_FRAMES: u64 = 60;

/// Maximum number of shader heads listed in `heads=` and `empty_by_head=`.
const TOP_HEADS: usize = 10;

// ---------------------------------------------------------------------------
// D3D12_BARRIER_ACCESS bitmask constants (d3d12.h)
// ---------------------------------------------------------------------------

/// `D3D12_BARRIER_ACCESS_COMMON` (0x0): general / potentially writable access.
pub(crate) const BARRIER_ACCESS_COMMON: u32 = 0x0;
/// `D3D12_BARRIER_ACCESS_VERTEX_BUFFER` (0x1): read-only.
pub(crate) const BARRIER_ACCESS_VERTEX_BUFFER: u32 = 0x1;
/// `D3D12_BARRIER_ACCESS_CONSTANT_BUFFER` (0x2): read-only.
pub(crate) const BARRIER_ACCESS_CONSTANT_BUFFER: u32 = 0x2;
/// `D3D12_BARRIER_ACCESS_INDEX_BUFFER` (0x4): read-only.
pub(crate) const BARRIER_ACCESS_INDEX_BUFFER: u32 = 0x4;
/// `D3D12_BARRIER_ACCESS_RENDER_TARGET` (0x8): writable.
pub(crate) const BARRIER_ACCESS_RENDER_TARGET: u32 = 0x8;
/// `D3D12_BARRIER_ACCESS_UNORDERED_ACCESS` (0x10): writable.
pub(crate) const BARRIER_ACCESS_UNORDERED_ACCESS: u32 = 0x10;
/// `D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE` (0x20): writable.
pub(crate) const BARRIER_ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
/// `D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ` (0x40): read-only.
pub(crate) const BARRIER_ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
/// `D3D12_BARRIER_ACCESS_SHADER_RESOURCE` (0x80): read-only.
pub(crate) const BARRIER_ACCESS_SHADER_RESOURCE: u32 = 0x80;
/// `D3D12_BARRIER_ACCESS_STREAM_OUTPUT` (0x100): writable.
pub(crate) const BARRIER_ACCESS_STREAM_OUTPUT: u32 = 0x100;
/// `D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT` / `PREDICATION` (0x200): read-only.
pub(crate) const BARRIER_ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
/// `D3D12_BARRIER_ACCESS_COPY_DEST` (0x400): writable.
pub(crate) const BARRIER_ACCESS_COPY_DEST: u32 = 0x400;
/// `D3D12_BARRIER_ACCESS_COPY_SOURCE` (0x800): read-only.
pub(crate) const BARRIER_ACCESS_COPY_SOURCE: u32 = 0x800;
/// `D3D12_BARRIER_ACCESS_RESOLVE_DEST` (0x1000): writable.
pub(crate) const BARRIER_ACCESS_RESOLVE_DEST: u32 = 0x1000;
/// `D3D12_BARRIER_ACCESS_RESOLVE_SOURCE` (0x2000): read-only.
pub(crate) const BARRIER_ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
/// `D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ` (0x4000): read-only.
pub(crate) const BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ: u32 = 0x4000;
/// `D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE` (0x8000): writable.
pub(crate) const BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE: u32 = 0x8000;
/// `D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE` (0x10000): read-only.
pub(crate) const BARRIER_ACCESS_SHADING_RATE_SOURCE: u32 = 0x10000;
/// `D3D12_BARRIER_ACCESS_VIDEO_DECODE_READ` (0x20000): read-only.
pub(crate) const BARRIER_ACCESS_VIDEO_DECODE_READ: u32 = 0x20000;
/// `D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE` (0x40000): writable.
pub(crate) const BARRIER_ACCESS_VIDEO_DECODE_WRITE: u32 = 0x40000;
/// `D3D12_BARRIER_ACCESS_VIDEO_PROCESS_READ` (0x80000): read-only.
pub(crate) const BARRIER_ACCESS_VIDEO_PROCESS_READ: u32 = 0x80000;
/// `D3D12_BARRIER_ACCESS_VIDEO_PROCESS_WRITE` (0x100000): writable.
pub(crate) const BARRIER_ACCESS_VIDEO_PROCESS_WRITE: u32 = 0x100000;
/// `D3D12_BARRIER_ACCESS_VIDEO_ENCODE_READ` (0x200000): read-only.
pub(crate) const BARRIER_ACCESS_VIDEO_ENCODE_READ: u32 = 0x200000;
/// `D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE` (0x400000): writable.
pub(crate) const BARRIER_ACCESS_VIDEO_ENCODE_WRITE: u32 = 0x400000;
/// `D3D12_BARRIER_ACCESS_NO_ACCESS` (0x8000_0000): non-writable (no GPU access).
pub(crate) const BARRIER_ACCESS_NO_ACCESS: u32 = 0x8000_0000;

/// All D3D12 enhanced barrier access bits that permit GPU writes.
/// (`COMMON` is 0 and is also treated as writable by [`is_writable`].)
pub(crate) const WRITABLE_ACCESS_MASK: u32 = BARRIER_ACCESS_RENDER_TARGET
    | BARRIER_ACCESS_UNORDERED_ACCESS
    | BARRIER_ACCESS_DEPTH_STENCIL_WRITE
    | BARRIER_ACCESS_STREAM_OUTPUT
    | BARRIER_ACCESS_COPY_DEST
    | BARRIER_ACCESS_RESOLVE_DEST
    | BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
    | BARRIER_ACCESS_VIDEO_DECODE_WRITE
    | BARRIER_ACCESS_VIDEO_PROCESS_WRITE
    | BARRIER_ACCESS_VIDEO_ENCODE_WRITE;

/// All known non-writable D3D12 enhanced barrier access bits.
pub(crate) const NON_WRITABLE_ACCESS_MASK: u32 = BARRIER_ACCESS_VERTEX_BUFFER
    | BARRIER_ACCESS_CONSTANT_BUFFER
    | BARRIER_ACCESS_INDEX_BUFFER
    | BARRIER_ACCESS_DEPTH_STENCIL_READ
    | BARRIER_ACCESS_SHADER_RESOURCE
    | BARRIER_ACCESS_INDIRECT_ARGUMENT
    | BARRIER_ACCESS_COPY_SOURCE
    | BARRIER_ACCESS_RESOLVE_SOURCE
    | BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
    | BARRIER_ACCESS_SHADING_RATE_SOURCE
    | BARRIER_ACCESS_VIDEO_DECODE_READ
    | BARRIER_ACCESS_VIDEO_PROCESS_READ
    | BARRIER_ACCESS_VIDEO_ENCODE_READ
    | BARRIER_ACCESS_NO_ACCESS;

#[cfg(windows)]
const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(BARRIER_ACCESS_COMMON == D3D12_BARRIER_ACCESS_COMMON.0 as u32);
    assert!(BARRIER_ACCESS_VERTEX_BUFFER == D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32);
    assert!(BARRIER_ACCESS_CONSTANT_BUFFER == D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32);
    assert!(BARRIER_ACCESS_INDEX_BUFFER == D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32);
    assert!(BARRIER_ACCESS_RENDER_TARGET == D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32);
    assert!(BARRIER_ACCESS_UNORDERED_ACCESS == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32);
    assert!(BARRIER_ACCESS_DEPTH_STENCIL_WRITE == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32);
    assert!(BARRIER_ACCESS_DEPTH_STENCIL_READ == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32);
    assert!(BARRIER_ACCESS_SHADER_RESOURCE == D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32);
    assert!(BARRIER_ACCESS_STREAM_OUTPUT == D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0 as u32);
    assert!(BARRIER_ACCESS_INDIRECT_ARGUMENT == D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32);
    assert!(BARRIER_ACCESS_COPY_DEST == D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32);
    assert!(BARRIER_ACCESS_COPY_SOURCE == D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32);
    assert!(BARRIER_ACCESS_RESOLVE_DEST == D3D12_BARRIER_ACCESS_RESOLVE_DEST.0 as u32);
    assert!(BARRIER_ACCESS_RESOLVE_SOURCE == D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32);
    assert!(
        BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
            == D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32
    );
    assert!(
        BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
            == D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32
    );
    assert!(BARRIER_ACCESS_SHADING_RATE_SOURCE == D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0 as u32);
    assert!(BARRIER_ACCESS_VIDEO_DECODE_READ == D3D12_BARRIER_ACCESS_VIDEO_DECODE_READ.0 as u32);
    assert!(BARRIER_ACCESS_VIDEO_DECODE_WRITE == D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE.0 as u32);
    assert!(BARRIER_ACCESS_VIDEO_PROCESS_READ == D3D12_BARRIER_ACCESS_VIDEO_PROCESS_READ.0 as u32);
    assert!(BARRIER_ACCESS_VIDEO_PROCESS_WRITE == D3D12_BARRIER_ACCESS_VIDEO_PROCESS_WRITE.0 as u32);
    assert!(BARRIER_ACCESS_VIDEO_ENCODE_READ == D3D12_BARRIER_ACCESS_VIDEO_ENCODE_READ.0 as u32);
    assert!(BARRIER_ACCESS_VIDEO_ENCODE_WRITE == D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE.0 as u32);
    assert!(BARRIER_ACCESS_NO_ACCESS == D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32);
};

/// Whether `access` permits GPU writes (`COMMON`, any bit in [`WRITABLE_ACCESS_MASK`],
/// or any unknown/extension bit outside the known non-writable bits).
#[inline]
pub(crate) const fn is_writable(access: u32) -> bool {
    access == BARRIER_ACCESS_COMMON
        || (access & WRITABLE_ACCESS_MASK) != 0
        || (access & !(WRITABLE_ACCESS_MASK | NON_WRITABLE_ACCESS_MASK)) != 0
}

/// Buffer barrier transition class for `[vm-barrier-access]` reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferTransition {
    /// Writable -> non-writable including `INDIRECT_ARGUMENT`.
    WriteToIndirect,
    /// Writable -> non-writable read access (without `INDIRECT_ARGUMENT`, not `NO_ACCESS`).
    WriteToRead,
    /// Non-writable read access (not `NO_ACCESS`) -> writable.
    ReadToWrite,
    /// Write -> write, read -> read, or transitions involving `NO_ACCESS`.
    Other,
}

/// Classifies a buffer barrier's `(access_before, access_after)` pair.
#[inline]
pub(crate) const fn classify_buffer_transition(access_before: u32, access_after: u32) -> BufferTransition {
    let before_w = is_writable(access_before);
    let after_w = is_writable(access_after);
    if before_w && !after_w {
        if (access_after & BARRIER_ACCESS_INDIRECT_ARGUMENT) != 0 {
            BufferTransition::WriteToIndirect
        } else if access_after != BARRIER_ACCESS_NO_ACCESS {
            BufferTransition::WriteToRead
        } else {
            BufferTransition::Other
        }
    } else if !before_w && after_w {
        if access_before != BARRIER_ACCESS_NO_ACCESS {
            BufferTransition::ReadToWrite
        } else {
            BufferTransition::Other
        }
    } else {
        BufferTransition::Other
    }
}

// ---------------------------------------------------------------------------
// Flag gate (single Relaxed atomic load when off)
// ---------------------------------------------------------------------------

/// `1`, `on` or `true` (case-insensitive, trimmed): on; anything else: off.
pub(crate) fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

static ENABLED_CACHE: AtomicU8 = AtomicU8::new(0);

#[cold]
fn enabled_slow() -> bool {
    static INIT: OnceLock<bool> = OnceLock::new();
    let on = *INIT.get_or_init(|| {
        let on = parse(victory_flags::flag_var!("VICTORY_METAL_BARRIER_ACCESS_CENSUS").as_deref());
        if on {
            tracing::info!(
                window_frames = WINDOW_FRAMES,
                "Metal enhanced barrier access census on (VICTORY_METAL_BARRIER_ACCESS_CENSUS=1)"
            );
        }
        on
    });
    ENABLED_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// `VICTORY_METAL_BARRIER_ACCESS_CENSUS`: single `Relaxed` atomic load on the hot path.
#[inline]
pub(crate) fn enabled() -> bool {
    match ENABLED_CACHE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => enabled_slow(),
    }
}

// ---------------------------------------------------------------------------
// E12 Part B flag gate (`VICTORY_METAL_INDIRECT_ACCESS_HOIST=0|shadow|1`)
// ---------------------------------------------------------------------------

/// `VICTORY_METAL_INDIRECT_ACCESS_HOIST` mode (E12 Part B; default `Off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HoistMode {
    Off,
    Shadow,
    On,
}

/// Parses `VICTORY_METAL_INDIRECT_ACCESS_HOIST`: `1` -> `On`, `shadow` -> `Shadow`,
/// anything else -> `Off`.
pub(crate) fn parse_hoist(value: Option<&str>) -> HoistMode {
    match value.map(str::trim) {
        Some("1") => HoistMode::On,
        Some(v) if v.eq_ignore_ascii_case("shadow") => HoistMode::Shadow,
        _ => HoistMode::Off,
    }
}

static HOIST_MODE_CACHE: AtomicU8 = AtomicU8::new(0);

#[cold]
fn hoist_mode_slow() -> HoistMode {
    static INIT: OnceLock<HoistMode> = OnceLock::new();
    let mode = *INIT.get_or_init(|| {
        let mode = parse_hoist(victory_flags::flag_var!("VICTORY_METAL_INDIRECT_ACCESS_HOIST").as_deref());
        if mode != HoistMode::Off {
            tracing::info!(
                ?mode,
                window_frames = WINDOW_FRAMES,
                "Metal indirect access hoist active (VICTORY_METAL_INDIRECT_ACCESS_HOIST)"
            );
        }
        mode
    });
    let encoded = match mode {
        HoistMode::Off => 1,
        HoistMode::Shadow => 2,
        HoistMode::On => 3,
    };
    HOIST_MODE_CACHE.store(encoded, Ordering::Relaxed);
    mode
}

/// Cached env value of `VICTORY_METAL_INDIRECT_ACCESS_HOIST` (single `Relaxed` atomic load).
#[inline]
fn hoist_mode_env() -> HoistMode {
    match HOIST_MODE_CACHE.load(Ordering::Relaxed) {
        1 => HoistMode::Off,
        2 => HoistMode::Shadow,
        3 => HoistMode::On,
        _ => hoist_mode_slow(),
    }
}

/// `VICTORY_METAL_INDIRECT_ACCESS_HOIST`: active `VICTORY_AB` side when AB
/// switches this lever, else the cached environment variable.
#[inline]
pub(crate) fn hoist_mode() -> HoistMode {
    if let Some(value) = crate::ab::value(crate::ab::Lever::IndirectAccessHoist) {
        return parse_hoist(Some(value));
    }
    hoist_mode_env()
}

/// Whether any side of this run can be `HoistMode::Shadow`: the active mode, or a
/// `shadow` value of a `VICTORY_AB` that switches this lever (whatever side is current).
pub(crate) fn shadow_possible() -> bool {
    hoist_mode() == HoistMode::Shadow
        || (crate::ab::switches(crate::ab::Lever::IndirectAccessHoist)
            && crate::ab::values()
                .is_some_and(|vs| vs.iter().any(|v| parse_hoist(Some(v)) == HoistMode::Shadow)))
}

/// Whether command-list enhanced barrier recording and op tagging must run
/// (`VICTORY_METAL_BARRIER_ACCESS_CENSUS=1`, `VICTORY_METAL_INDIRECT_ACCESS_HOIST!=0`,
/// or `VICTORY_AB` targeting `VICTORY_METAL_INDIRECT_ACCESS_HOIST` on either side).
#[inline]
pub(crate) fn tracking_enabled() -> bool {
    enabled() || hoist_mode_env() != HoistMode::Off || crate::ab::switches(crate::ab::Lever::IndirectAccessHoist)
}

/// Parses a 16-hex shader hash string into `u64` (0 if unparseable).
#[inline]
pub(crate) fn parse_head_hash(hash: &str) -> u64 {
    let prefix = hash.get(..16).unwrap_or(hash);
    u64::from_str_radix(prefix, 16).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Per-command-list barrier event recording
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferBarrierEvent {
    pub(crate) op_index: u32,
    /// Raw resource pointer identity (`0` when `pResource` is null).
    pub(crate) resource: usize,
    /// Resolved title GPU VA range `[va_start, va_end)` when `resource != 0` and resolvable.
    pub(crate) va_range: Option<(u64, u64)>,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureSubresourceRange {
    pub(crate) index_or_first_mip: u32,
    pub(crate) num_mips: u32,
    pub(crate) first_array_slice: u32,
    pub(crate) num_array_slices: u32,
    pub(crate) first_plane: u32,
    pub(crate) num_planes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureBarrierEvent {
    pub(crate) op_index: u32,
    /// Raw resource pointer identity (`0` when `pResource` is null).
    pub(crate) resource: usize,
    pub(crate) layout_before: u32,
    pub(crate) layout_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) subresources: TextureSubresourceRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BarrierEvent {
    Buffer(BufferBarrierEvent),
    Texture(TextureBarrierEvent),
    Global {
        op_index: u32,
        access_before: u32,
        access_after: u32,
        sync_before: u32,
        sync_after: u32,
    },
    Unknown {
        op_index: u32,
        group_type: i32,
    },
}

impl BarrierEvent {
    #[inline]
    pub(crate) const fn op_index(&self) -> u32 {
        match *self {
            Self::Buffer(b) => b.op_index,
            Self::Texture(t) => t.op_index,
            Self::Global { op_index, .. } | Self::Unknown { op_index, .. } => op_index,
        }
    }
}

/// Immutable enhanced barrier log of one closed command list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ListLog {
    pub(crate) events: Vec<BarrierEvent>,
}

/// Shared handle linking all `MetalCmd` ops recorded into the same command list
/// to that list's immutable [`ListLog`] after `Close`.
#[derive(Debug)]
pub(crate) struct ListHandle {
    pub(crate) id: u64,
    log: OnceLock<ListLog>,
}

impl ListHandle {
    fn new(id: u64) -> Self {
        Self { id, log: OnceLock::new() }
    }

    pub(crate) fn log(&self) -> Option<&ListLog> {
        self.log.get()
    }
}

static NEXT_LIST_ID: AtomicU64 = AtomicU64::new(1);

/// Per-command-list recorder stored in `draw::State`.
/// Zero allocations when `VICTORY_METAL_BARRIER_ACCESS_CENSUS=0`.
#[derive(Default)]
pub(crate) struct ListRecorder {
    handle: Option<Arc<ListHandle>>,
    events: Vec<BarrierEvent>,
}

impl ListRecorder {
    fn ensure_handle(&mut self) -> &Arc<ListHandle> {
        self.handle.get_or_insert_with(|| {
            let id = NEXT_LIST_ID.fetch_add(1, Ordering::Relaxed);
            Arc::new(ListHandle::new(id))
        })
    }

    /// Tags a compute op recorded into this command list with `(handle, op_index)`.
    pub(crate) fn tag_op(&mut self, op_index: u32) -> (Arc<ListHandle>, u32) {
        (Arc::clone(self.ensure_handle()), op_index)
    }

    pub(crate) fn record_buffer(&mut self, ev: BufferBarrierEvent) {
        self.ensure_handle();
        self.events.push(BarrierEvent::Buffer(ev));
    }

    pub(crate) fn record_texture(&mut self, ev: TextureBarrierEvent) {
        self.ensure_handle();
        self.events.push(BarrierEvent::Texture(ev));
    }

    pub(crate) fn record_global(
        &mut self,
        op_index: u32,
        access_before: u32,
        access_after: u32,
        sync_before: u32,
        sync_after: u32,
    ) {
        self.ensure_handle();
        self.events.push(BarrierEvent::Global {
            op_index,
            access_before,
            access_after,
            sync_before,
            sync_after,
        });
    }

    pub(crate) fn record_unknown(&mut self, op_index: u32, group_type: i32) {
        self.ensure_handle();
        self.events.push(BarrierEvent::Unknown { op_index, group_type });
    }

    /// Freezes this command list's barrier log at `Close` and records its barrier
    /// counts into the global census.
    pub(crate) fn close(&mut self, frame: u64) {
        let Some(handle) = self.handle.as_ref() else {
            return;
        };
        let events = std::mem::take(&mut self.events);
        if !events.is_empty() {
            note_list_barriers(frame, &events);
        }
        let _ = handle.log.set(ListLog { events });
    }
}

// ---------------------------------------------------------------------------
// Interval write-protection state machine
// ---------------------------------------------------------------------------

/// Classification of an indirect argument range over `[batch_start_op..=record_op]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Protection {
    /// Every byte of every argument/count range was continuously write-protected
    /// for the entire interval `[batch_start_op..=record_op]` within the same command list.
    Protected,
    /// At least one argument/count range was named by an enhanced buffer barrier on this
    /// command list, but was writable or lost protection before/during `[batch_start_op..=record_op]`
    /// (or only partially covered, or crossed a command-list boundary).
    Writable,
    /// None of the argument/count ranges were named by any enhanced buffer barrier on this
    /// command list (or no barriers were recorded / VA ranges unavailable).
    NoInfo,
}

fn add_clipped_interval(intervals: &mut Vec<(u64, u64)>, clip: (u64, u64), range: (u64, u64)) {
    let start = range.0.max(clip.0);
    let end = range.1.min(clip.1);
    if start >= end {
        return;
    }
    let mut new_start = start;
    let mut new_end = end;
    let mut i = 0;
    while i < intervals.len() {
        let (a, b) = intervals[i];
        if b < new_start {
            i += 1;
        } else if a > new_end {
            break;
        } else {
            new_start = new_start.min(a);
            new_end = new_end.max(b);
            intervals.remove(i);
        }
    }
    intervals.insert(i, (new_start, new_end));
}

fn remove_clipped_interval(intervals: &mut Vec<(u64, u64)>, clip: (u64, u64), range: (u64, u64)) {
    let start = range.0.max(clip.0);
    let end = range.1.min(clip.1);
    if start >= end {
        return;
    }
    let mut i = 0;
    while i < intervals.len() {
        let (a, b) = intervals[i];
        if b <= start {
            i += 1;
        } else if a >= end {
            break;
        } else if a >= start && b <= end {
            intervals.remove(i);
        } else if a < start && b > end {
            intervals[i] = (a, start);
            intervals.insert(i + 1, (end, b));
            break;
        } else if a < start {
            intervals[i] = (a, start);
            i += 1;
        } else {
            intervals[i] = (end, b);
            i += 1;
        }
    }
}

#[inline]
fn is_fully_covered(intervals: &[(u64, u64)], target: (u64, u64)) -> bool {
    intervals.len() == 1 && intervals[0] == target
}

fn any_buffer_barrier_overlaps(events: &[BarrierEvent], target: (u64, u64)) -> bool {
    events.iter().any(|ev| match *ev {
        BarrierEvent::Buffer(b) => b.va_range.is_some_and(|(s, e)| s < target.1 && target.0 < e),
        _ => false,
    })
}

/// Enhanced buffer barrier that established write-protection for a byte range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProtectingBarrier {
    pub(crate) resource: u64,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
}

fn apply_event_to_target(
    ev: &BarrierEvent,
    target: (u64, u64),
    protected: &mut Vec<(u64, u64)>,
    last_protecting: &mut Option<ProtectingBarrier>,
) {
    match *ev {
        BarrierEvent::Global { .. } | BarrierEvent::Unknown { .. } => {
            protected.clear();
            *last_protecting = None;
        }
        BarrierEvent::Texture(_) => {}
        BarrierEvent::Buffer(b) => {
            if b.resource == 0 {
                protected.clear();
                *last_protecting = None;
            } else if let Some((b_start, b_end)) = b.va_range
                && b_start < target.1
                && target.0 < b_end
            {
                if is_writable(b.access_after) {
                    remove_clipped_interval(protected, target, (b_start, b_end));
                    if protected.is_empty() {
                        *last_protecting = None;
                    }
                } else {
                    add_clipped_interval(protected, target, (b_start, b_end));
                    *last_protecting = Some(ProtectingBarrier {
                        resource: b.resource as u64,
                        access_before: b.access_before,
                        access_after: b.access_after,
                    });
                }
            }
        }
    }
}

fn classify_single_range_detail(
    log: &ListLog,
    batch_start_op: u32,
    record_op: u32,
    target: (u64, u64),
) -> (Protection, Option<ProtectingBarrier>) {
    if target.0 >= target.1 || log.events.is_empty() {
        return (Protection::NoInfo, None);
    }
    if !any_buffer_barrier_overlaps(&log.events, target) {
        return (Protection::NoInfo, None);
    }
    if batch_start_op > record_op {
        return (Protection::Writable, None);
    }

    let mut protected: Vec<(u64, u64)> = Vec::new();
    let mut last_protecting: Option<ProtectingBarrier> = None;
    let mut idx = 0;

    // Phase 1: apply all barriers at or before `batch_start_op`.
    while idx < log.events.len() && log.events[idx].op_index() <= batch_start_op {
        apply_event_to_target(&log.events[idx], target, &mut protected, &mut last_protecting);
        idx += 1;
    }
    if !is_fully_covered(&protected, target) {
        return (Protection::Writable, None);
    }
    // The barrier that left the range protected at the snapshot point; phase 2 can only
    // take protection away, so a later read-only barrier does not replace it.
    let granted = last_protecting;

    // Phase 2: apply barriers strictly after `batch_start_op` and up to `record_op`.
    // Any loss of coverage anywhere inside `(batch_start_op..=record_op]` invalidates protection.
    while idx < log.events.len() && log.events[idx].op_index() <= record_op {
        apply_event_to_target(&log.events[idx], target, &mut protected, &mut last_protecting);
        if !is_fully_covered(&protected, target) {
            return (Protection::Writable, None);
        }
        idx += 1;
    }

    (Protection::Protected, granted)
}

/// Classifies whether every byte range in `ranges` (argument buffer + optional count buffer)
/// was continuously write-protected throughout `[batch_start_op..=record_op]` on `log`,
/// returning the protecting barrier details for the argument range and optional count range
/// when `Protection::Protected`.
pub(crate) fn classify_interval_detail(
    log: &ListLog,
    batch_start_op: u32,
    record_op: u32,
    ranges: &[(u64, u64)],
) -> (Protection, Option<ProtectingBarrier>, Option<ProtectingBarrier>) {
    if ranges.is_empty() {
        return (Protection::NoInfo, None, None);
    }
    let mut all_protected = true;
    let mut any_writable = false;
    let mut args_barrier = None;
    let mut count_barrier = None;
    for (i, &target) in ranges.iter().enumerate() {
        let (prot, barrier) = classify_single_range_detail(log, batch_start_op, record_op, target);
        match prot {
            Protection::Protected => {
                if i == 0 {
                    args_barrier = barrier;
                } else if i == 1 {
                    count_barrier = barrier;
                }
            }
            Protection::Writable => {
                all_protected = false;
                any_writable = true;
            }
            Protection::NoInfo => {
                all_protected = false;
            }
        }
    }
    if all_protected {
        (Protection::Protected, args_barrier, count_barrier)
    } else if any_writable {
        (Protection::Writable, None, None)
    } else {
        (Protection::NoInfo, None, None)
    }
}

/// Classifies whether every byte range in `ranges` (argument buffer + optional count buffer)
/// was continuously write-protected throughout `[batch_start_op..=record_op]` on `log`.
#[cfg(test)]
pub(crate) fn classify_interval(
    log: &ListLog,
    batch_start_op: u32,
    record_op: u32,
    ranges: &[(u64, u64)],
) -> Protection {
    classify_interval_detail(log, batch_start_op, record_op, ranges).0
}

/// Classifies an indirect interval using the `(ListHandle, op_index)` tags from
/// `batch_start` and `record`, returning protecting barrier details when `Protection::Protected`.
/// Never derives protection across command-list boundaries.
pub(crate) fn classify_handles_detail(
    batch_start: Option<&(Arc<ListHandle>, u32)>,
    record: Option<&(Arc<ListHandle>, u32)>,
    ranges: &[(u64, u64)],
) -> (Protection, Option<ProtectingBarrier>, Option<ProtectingBarrier>) {
    if ranges.is_empty() {
        return (Protection::NoInfo, None, None);
    }
    let Some((rec_handle, rec_op)) = record else {
        return (Protection::NoInfo, None, None);
    };
    let Some((start_handle, start_op)) = batch_start else {
        return (Protection::NoInfo, None, None);
    };
    if start_handle.id != rec_handle.id {
        // Crossed a command-list boundary: protection NEVER carries across lists.
        let named = [start_handle.log(), rec_handle.log()]
            .into_iter()
            .flatten()
            .any(|log| ranges.iter().any(|&t| any_buffer_barrier_overlaps(&log.events, t)));
        let prot = if named { Protection::Writable } else { Protection::NoInfo };
        return (prot, None, None);
    }
    let Some(log) = rec_handle.log() else {
        return (Protection::NoInfo, None, None);
    };
    classify_interval_detail(log, *start_op, *rec_op, ranges)
}

/// Classifies an indirect interval using the `(ListHandle, op_index)` tags from
/// `batch_start` and `record`. Never derives protection across command-list boundaries.
pub(crate) fn classify_handles(
    batch_start: Option<&(Arc<ListHandle>, u32)>,
    record: Option<&(Arc<ListHandle>, u32)>,
    ranges: &[(u64, u64)],
) -> Protection {
    classify_handles_detail(batch_start, record, ranges).0
}

/// For each dispatch of an encoder's ops (`true` in `is_dispatch`, in op order), the dispatch
/// index of the first dispatch of its title barrier interval: any other op (a title barrier, a
/// skin fill, a value write or copy kept in the pass) starts a new interval. The interval head is
/// where the interval's translation site sits, also on a serial encoder, whose plan has no step
/// for a title barrier.
pub(crate) fn interval_heads(is_dispatch: impl IntoIterator<Item = bool>) -> Vec<usize> {
    let mut heads = Vec::new();
    let mut head = None;
    for dispatch in is_dispatch {
        if dispatch {
            let n = heads.len();
            heads.push(*head.get_or_insert(n));
        } else {
            head = None;
        }
    }
    heads
}

// ---------------------------------------------------------------------------
// E12 Part B: Access-protected indirect hoisting planner
// ---------------------------------------------------------------------------

/// Per-dispatch inputs to [`plan_access_hoist`].
pub(crate) struct IndirectHoistInfo<'a> {
    pub(crate) barrier_access: Option<&'a (Arc<ListHandle>, u32)>,
    pub(crate) ranges: Option<&'a [(u64, u64)]>,
    /// True when either the argument or count buffer lives in a CPU-written heap
    /// (`Upload` / `Readback`): Part B leaves CPU-written indirect args on their own path.
    pub(crate) cpu_written: bool,
    /// True when the guest mapping was stale at submission.
    pub(crate) stale: bool,
}

/// Nearest intervening op in `[snapshot_before..dispatch_index)` that may write
/// to a shadow-checked indirect argument/count range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NearestWriter {
    /// Exact overlapping write from a known op in `[snapshot_before..dispatch_index)`.
    Exact {
        kind: &'static str,
        op_index: usize,
        head: u64,
    },
    /// No exact overlap found, but at least one op in `[snapshot_before..dispatch_index)`
    /// had an unexact/unknown write set (or arg GPU range was unavailable).
    UnknownInInterval,
}

/// Compact per-slot diagnostic metadata retained only in `HoistMode::Shadow`
/// for reporting the first 64 GPU arg-hash mismatches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowSlotMeta {
    pub(crate) head: u64,
    pub(crate) resource: u64,
    pub(crate) args_start: u64,
    pub(crate) args_end: u64,
    pub(crate) count_resource: Option<u64>,
    pub(crate) count_range: Option<(u64, u64)>,
    pub(crate) barrier_access_before: Option<u32>,
    pub(crate) barrier_access_after: Option<u32>,
    pub(crate) nearest_writer: Option<NearestWriter>,
    pub(crate) snapshot_before: usize,
    pub(crate) dispatch_idx: usize,
}

/// One record that Part B would hoist in `Shadow` mode: snapshot its argument/count
/// GPU bytes before `snapshot_before`, then verify them right before `dispatch_index`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowPlanEntry {
    pub(crate) dispatch_index: usize,
    pub(crate) snapshot_before: usize,
    pub(crate) resource: u64,
    pub(crate) args_range: (u64, u64),
    pub(crate) count_resource: Option<u64>,
    pub(crate) count_range: Option<(u64, u64)>,
    pub(crate) barrier_access_before: Option<u32>,
    pub(crate) barrier_access_after: Option<u32>,
}

impl ShadowPlanEntry {
    pub(crate) fn into_slot_meta(
        self,
        head: u64,
        nearest_writer: Option<NearestWriter>,
    ) -> ShadowSlotMeta {
        ShadowSlotMeta {
            head,
            resource: self.resource,
            args_start: self.args_range.0,
            args_end: self.args_range.1,
            count_resource: self.count_resource,
            count_range: self.count_range,
            barrier_access_before: self.barrier_access_before,
            barrier_access_after: self.barrier_access_after,
            nearest_writer,
            snapshot_before: self.snapshot_before,
            dispatch_idx: self.dispatch_index,
        }
    }
}

/// Outcome of [`plan_access_hoist`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AccessHoistPlan {
    /// Dispatches promoted from `Indirect` to `IndirectEarly` (nonzero only in `HoistMode::On`).
    pub(crate) hoisted: u64,
    /// Records to GPU-verify in `HoistMode::Shadow` (empty in `Off` and `On`).
    pub(crate) shadow: Vec<ShadowPlanEntry>,
}

/// Tracks E12 Part B (`shadow`) snapshot and verify points across a compute
/// encoder's `ComputeStep` plan.
///
/// Snapshots fire before the first `Translate(k)` or `Dispatch(k)` matching
/// `snapshot_before`. Verifies fire before `Translate(n)` when present, and
/// otherwise before `Dispatch(n)` (covering `grouped_grids` batch members and
/// `TranslateSite` / G2 members that have no standalone `Translate(n)` step),
/// so every snapped live dispatch is verified (`unverified() == 0`).
#[derive(Clone, Debug, Default)]
pub(super) struct ShadowPlanTracker {
    entries: Vec<ShadowPlanEntry>,
    snapped: Vec<bool>,
    verified: Vec<bool>,
}

impl ShadowPlanTracker {
    pub(super) fn new(entries: Vec<ShadowPlanEntry>) -> Self {
        let len = entries.len();
        Self {
            entries,
            snapped: vec![false; len],
            verified: vec![false; len],
        }
    }

    #[inline]
    fn step_dispatch(step: ComputeStep) -> Option<usize> {
        match step {
            ComputeStep::Translate(k) | ComputeStep::Dispatch(k) => Some(k),
            _ => None,
        }
    }

    pub(super) fn has_snapshots(&self, step: ComputeStep) -> bool {
        let Some(k) = Self::step_dispatch(step) else {
            return false;
        };
        self.entries
            .iter()
            .enumerate()
            .any(|(idx, e)| !self.snapped[idx] && e.snapshot_before == k)
    }

    pub(super) fn take_snapshots(&mut self, step: ComputeStep, mut f: impl FnMut(usize, ShadowPlanEntry)) {
        let Some(k) = Self::step_dispatch(step) else {
            return;
        };
        for (idx, &entry) in self.entries.iter().enumerate() {
            if !self.snapped[idx] && entry.snapshot_before == k {
                self.snapped[idx] = true;
                f(idx, entry);
            }
        }
    }

    pub(super) fn has_verifies(&self, step: ComputeStep) -> bool {
        let Some(n) = Self::step_dispatch(step) else {
            return false;
        };
        self.entries
            .iter()
            .enumerate()
            .any(|(idx, e)| e.dispatch_index == n && self.snapped[idx] && !self.verified[idx])
    }

    pub(super) fn take_verifies(&mut self, step: ComputeStep, mut f: impl FnMut(usize, ShadowPlanEntry)) {
        let Some(n) = Self::step_dispatch(step) else {
            return;
        };
        for (idx, &entry) in self.entries.iter().enumerate() {
            if entry.dispatch_index == n && self.snapped[idx] && !self.verified[idx] {
                self.verified[idx] = true;
                f(idx, entry);
            }
        }
    }

    pub(super) fn unverified(&self) -> u64 {
        self.snapped
            .iter()
            .zip(&self.verified)
            .filter(|&(&snapped, &verified)| snapped && !verified)
            .count() as u64
    }
}

/// Plans E12 Part B hoisting for one compute encoder's ops (`ops_is_dispatch[k] == true`
/// for `MetalOp::Compute(_)`, `false` for title barriers / skin fills / kept writes or copies).
///
/// - `HoistMode::Off`: no-op.
/// - `HoistMode::On`: mutates `grids` (`Indirect` -> `IndirectEarly`, plus tentative
///   `IndirectSite` when a later protected dispatch joins an unhoisted `Indirect` in the
///   same interval, reverting any lone `IndirectSite` back to `Indirect`).
/// - `HoistMode::Shadow`: leaves `grids` untouched and returns the exact entries `On`
///   would hoist, each paired with the first live dispatch of its target hoist site.
pub(super) fn plan_access_hoist(
    mode: HoistMode,
    ops_is_dispatch: &[bool],
    grids: &mut [DispatchGrid],
    info: &[IndirectHoistInfo<'_>],
) -> AccessHoistPlan {
    let mut plan = AccessHoistPlan::default();
    if mode == HoistMode::Off {
        return plan;
    }

    let mut dispatch_idx = 0usize;
    let mut interval_head: Option<usize> = None;
    let mut first_live: Option<usize> = None;
    let mut site_open = false;
    let mut site_snapshot_at: Option<usize> = None;
    let mut rolled: Option<(usize, bool)> = None;

    let revert_lone = |grids: &mut [DispatchGrid], rolled: Option<(usize, bool)>| {
        if mode == HoistMode::On
            && let Some((at, false)) = rolled
        {
            grids[at] = DispatchGrid::Indirect;
        }
    };

    for &is_dispatch in ops_is_dispatch {
        if !is_dispatch {
            revert_lone(grids, rolled.take());
            interval_head = None;
            first_live = None;
            site_open = false;
            site_snapshot_at = None;
            continue;
        }
        let idx = dispatch_idx;
        dispatch_idx += 1;
        let head = *interval_head.get_or_insert(idx);
        if grids[idx] != DispatchGrid::Dropped {
            first_live.get_or_insert(idx);
        }
        match grids[idx] {
            DispatchGrid::Dropped | DispatchGrid::Direct => {}
            DispatchGrid::IndirectEarly => {
                site_open = true;
            }
            DispatchGrid::IndirectSite => {
                site_open = true;
                site_snapshot_at = Some(idx);
            }
            DispatchGrid::Indirect => {
                let d = &info[idx];
                let detail = (!d.stale && !d.cpu_written)
                    .then(|| {
                        d.ranges.map(|ranges| {
                            (
                                ranges,
                                classify_handles_detail(info[head].barrier_access, d.barrier_access, ranges),
                            )
                        })
                    })
                    .flatten();
                if let Some((ranges, (Protection::Protected, args_barrier, count_barrier))) = detail {
                    match mode {
                        HoistMode::On => {
                            grids[idx] = DispatchGrid::IndirectEarly;
                            plan.hoisted += 1;
                            site_open = true;
                            if let Some((_, joined)) = &mut rolled {
                                *joined = true;
                            }
                        }
                        HoistMode::Shadow => {
                            let snapshot_before = site_snapshot_at.or(first_live).unwrap_or(idx);
                            plan.shadow.push(ShadowPlanEntry {
                                dispatch_index: idx,
                                snapshot_before,
                                resource: args_barrier.map_or(0, |b| b.resource),
                                args_range: ranges[0],
                                count_resource: count_barrier.map(|b| b.resource),
                                count_range: ranges.get(1).copied(),
                                barrier_access_before: args_barrier.map(|b| b.access_before),
                                barrier_access_after: args_barrier.map(|b| b.access_after),
                            });
                            site_open = true;
                            if let Some((_, joined)) = &mut rolled {
                                *joined = true;
                            }
                        }
                        HoistMode::Off => {}
                    }
                } else if site_open {
                    // An unhoisted indirect dispatch after an already-open site in the same
                    // interval starts a rolling site in place so later protected dispatches
                    // can still batch into it without including this dispatch in the earlier site.
                    revert_lone(grids, rolled.replace((idx, false)));
                    if mode == HoistMode::On {
                        grids[idx] = DispatchGrid::IndirectSite;
                    }
                    site_snapshot_at = Some(idx);
                }
            }
            DispatchGrid::Barrier | DispatchGrid::SkinFill(_) | DispatchGrid::WriteBuffer(_) => {}
        }
    }
    revert_lone(grids, rolled);
    plan
}

// ---------------------------------------------------------------------------
// Shadow 64-bit FNV-1a hash (matches GPU `vm_indirect_shadow_hash` bit-for-bit)
// ---------------------------------------------------------------------------

#[cfg(test)]
const FNV1A_OFFSET_BASIS: u64 = 14_695_981_039_346_656_037;
#[cfg(test)]
const FNV1A_PRIME: u64 = 1_099_511_628_211;

#[cfg(test)]
#[inline]
const fn fnv1a_word(mut h: u64, w: u32) -> u64 {
    h ^= w as u64;
    h.wrapping_mul(FNV1A_PRIME)
}

/// Computes the exact 64-bit FNV-1a hash over `max_count` 3-word dispatch argument records
/// (at `stride_words` u32 stride) and optional `count` word. Bit-identical to
/// `shadow_gpu::MSL`'s `vm_indirect_shadow_hash`.
#[cfg(test)]
pub(crate) fn fnv1a_indirect_hash(
    args_words: &[u32],
    stride_words: usize,
    max_count: usize,
    count_word: Option<u32>,
) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    if let Some(c) = count_word {
        h = fnv1a_word(h, c);
    }
    for r in 0..max_count {
        let base = r * stride_words;
        h = fnv1a_word(h, args_words[base]);
        h = fnv1a_word(h, args_words[base + 1]);
        h = fnv1a_word(h, args_words[base + 2]);
    }
    h
}

/// CPU-side shadow verifier model (used by unit tests to validate the exact
/// snapshot/verify state machine and `hoist_would` / `hoist_mismatch` accounting).
#[cfg(test)]
#[derive(Default)]
struct ShadowVerifier {
    snapshots: HashMap<u32, u64>,
    hoist_would: u64,
    hoist_mismatch: u64,
}

#[cfg(test)]
impl ShadowVerifier {
    fn snapshot(&mut self, slot: u32, hash: u64) {
        self.snapshots.insert(slot, hash);
    }

    fn verify(&mut self, slot: u32, hash: u64) {
        self.hoist_would += 1;
        if self.snapshots.get(&slot).copied() != Some(hash) {
            self.hoist_mismatch += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// `[vm-indirect-access-hoist]` periodic shadow reporting
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct ShadowWindow {
    first_frame: Option<u64>,
    last_frame: u64,
    frames_seen: u64,
    hoist_would: u64,
    hoist_mismatch: u64,
    /// Snapshots whose in-place verify was never encoded (no `Translate` step
    /// for the record, e.g. a batch member or a direct route): blind spots.
    hoist_unverified: u64,
}

impl ShadowWindow {
    fn has_data(&self) -> bool {
        self.hoist_would != 0 || self.hoist_mismatch != 0 || self.hoist_unverified != 0
    }

    fn advance_frame(&mut self, frame: u64) -> Option<String> {
        let first = *self.first_frame.get_or_insert(frame);
        if frame > self.last_frame {
            self.last_frame = frame;
            self.frames_seen = self.last_frame.saturating_sub(first) + 1;
        }
        if frame.saturating_sub(first) >= WINDOW_FRAMES {
            let line = self.format_line(frame);
            *self = Self {
                first_frame: Some(frame),
                last_frame: frame,
                frames_seen: 1,
                ..Self::default()
            };
            Some(line)
        } else {
            None
        }
    }

    fn record(&mut self, would: u64, mismatch: u64, unverified: u64) {
        self.hoist_would += would;
        self.hoist_mismatch += mismatch;
        self.hoist_unverified += unverified;
    }

    fn format_line(&self, frame: u64) -> String {
        let frames = self.frames_seen.max(1);
        format!(
            "mode=shadow frame={frame} frames={frames} hoist_would={} hoist_mismatch={} hoist_unverified={}",
            self.hoist_would, self.hoist_mismatch, self.hoist_unverified,
        )
    }

    fn flush(&mut self) -> Option<String> {
        if !self.has_data() {
            return None;
        }
        let frame = self.last_frame;
        let line = self.format_line(frame);
        *self = Self::default();
        Some(line)
    }
}

const MAX_SHADOW_MISMATCH_DETAIL_LOGS: u64 = 64;

static SHADOW_STATS: OnceLock<Mutex<ShadowWindow>> = OnceLock::new();
static SHADOW_MISMATCH_WARNS: AtomicU64 = AtomicU64::new(0);
static SHADOW_MISMATCH_DETAIL_LOGS: AtomicU64 = AtomicU64::new(0);

/// Whether `[vm-indirect-access-hoist-mismatch]` lines are still within the first-64 budget,
/// so shadow encoding can skip per-slot writer searches once it is spent.
pub(crate) fn shadow_mismatch_detail_open() -> bool {
    SHADOW_MISMATCH_DETAIL_LOGS.load(Ordering::Relaxed) < MAX_SHADOW_MISMATCH_DETAIL_LOGS
}

#[inline]
fn try_take_mismatch_detail_slot(counter: &AtomicU64) -> bool {
    counter.fetch_add(1, Ordering::Relaxed) < MAX_SHADOW_MISMATCH_DETAIL_LOGS
}

/// Formats one detailed shadow GPU arg-hash mismatch diagnostic line.
pub(crate) fn format_shadow_mismatch(
    frame: u64,
    meta: &ShadowSlotMeta,
    snap: u64,
    verify: u64,
) -> String {
    use std::fmt::Write as _;
    let mut out = format!(
        "frame={frame} head={:016x} resource={:#x} range={:#x}..{:#x}",
        meta.head, meta.resource, meta.args_start, meta.args_end,
    );
    if let Some((cs, ce)) = meta.count_range {
        if let Some(cr) = meta.count_resource {
            let _ = write!(out, " count_resource={cr:#x}");
        }
        let _ = write!(out, " count_range={cs:#x}..{ce:#x}");
    }
    out.push_str(" barrier_before=");
    match meta.barrier_access_before {
        Some(v) => {
            let _ = write!(out, "{v:#x}");
        }
        None => out.push_str("none"),
    }
    out.push_str(" barrier_after=");
    match meta.barrier_access_after {
        Some(v) => {
            let _ = write!(out, "{v:#x}");
        }
        None => out.push_str("none"),
    }
    let _ = write!(out, " snap={snap:016x} verify={verify:016x} writer=");
    match meta.nearest_writer {
        Some(NearestWriter::Exact { kind, op_index, head }) => {
            let _ = write!(out, "{kind}@{op_index}:{head:016x}");
        }
        Some(NearestWriter::UnknownInInterval) => out.push_str("unknown_in_interval"),
        None => out.push_str("none"),
    }
    let _ = write!(
        out,
        " snapshot_before={} dispatch_idx={}",
        meta.snapshot_before, meta.dispatch_idx,
    );
    out
}

/// Emits a detailed `[vm-indirect-access-hoist-mismatch]` warning for the first 64
/// shadow GPU arg-hash mismatch slots in the process.
pub(crate) fn note_shadow_mismatch_detail(
    frame: u64,
    meta: &ShadowSlotMeta,
    snap: u64,
    verify: u64,
) {
    if try_take_mismatch_detail_slot(&SHADOW_MISMATCH_DETAIL_LOGS) {
        let line = format_shadow_mismatch(frame, meta, snap, verify);
        tracing::warn!("[vm-indirect-access-hoist-mismatch] {line}");
    }
}

fn shadow_stats() -> std::sync::MutexGuard<'static, ShadowWindow> {
    SHADOW_STATS
        .get_or_init(|| Mutex::new(ShadowWindow::default()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn emit_shadow(line: Option<String>) {
    if let Some(line) = line {
        tracing::info!("[vm-indirect-access-hoist] {line}");
    }
}

/// Records GPU-verified shadow counts (`hoist_would`, `hoist_mismatch`) from a completed
/// command buffer.
pub(crate) fn note_shadow_results(frame: u64, would: u64, mismatch: u64, unverified: u64) {
    if would == 0 && mismatch == 0 && unverified == 0 {
        return;
    }
    if mismatch != 0 && SHADOW_MISMATCH_WARNS.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(
            frame,
            would,
            mismatch,
            "[vm-indirect-access-hoist] shadow GPU arg-hash mismatch detected"
        );
    }
    let line = {
        let mut guard = shadow_stats();
        let line = guard.advance_frame(frame);
        guard.record(would, mismatch, unverified);
        line
    };
    emit_shadow(line);
}

// ---------------------------------------------------------------------------
// GPU shadow verification kernel & per-CB readback (Windows/Metal only)
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub(crate) mod shadow_gpu {
    use std::sync::OnceLock;
    use victory_metal::{Buffer, Compute, ComputePipeline, Device};

    /// Inline MSL kernel that hashes dispatch argument records (+ optional count word)
    /// with 64-bit FNV-1a at the hoisted point (`flags & 1 == 0`) and verifies the hash
    /// at the original in-place point (`flags & 1 != 0`), incrementing `[would, mismatch]`.
    pub(crate) const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct ShadowParams {
    uint slot;
    uint stride_words;
    uint max_count;
    uint flags;
};

static inline ulong fnv1a_word(ulong h, uint w) {
    h ^= ulong(w);
    h *= 1099511628211ul;
    return h;
}

kernel void vm_indirect_shadow_hash(
    device const uint *args [[buffer(0)]],
    device const uint *count_buf [[buffer(1)]],
    device uint *hashes [[buffer(2)]],
    device atomic_uint *counters [[buffer(3)]],
    constant ShadowParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) {
        return;
    }
    ulong h = 14695981039346656037ul;
    if ((p.flags & 2u) != 0u) {
        h = fnv1a_word(h, count_buf[0]);
    }
    for (uint r = 0u; r < p.max_count; ++r) {
        uint base = r * p.stride_words;
        h = fnv1a_word(h, args[base]);
        h = fnv1a_word(h, args[base + 1u]);
        h = fnv1a_word(h, args[base + 2u]);
    }
    uint lo = uint(h & 0xfffffffful);
    uint hi = uint(h >> 32u);
    uint idx = p.slot * 4u;
    if ((p.flags & 1u) == 0u) {
        hashes[idx] = lo;
        hashes[idx + 1u] = hi;
        hashes[idx + 2u] = lo;
        hashes[idx + 3u] = hi;
    } else {
        hashes[idx + 2u] = lo;
        hashes[idx + 3u] = hi;
        atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
        if (hashes[idx] != lo || hashes[idx + 1u] != hi) {
            atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
        }
    }
}
"#;

    pub(crate) const FUNCTION: &str = "vm_indirect_shadow_hash";
    pub(crate) const ARGS_INDEX: u8 = 0;
    pub(crate) const COUNT_INDEX: u8 = 1;
    pub(crate) const HASHES_INDEX: u8 = 2;
    pub(crate) const COUNTERS_INDEX: u8 = 3;
    pub(crate) const PARAMS_INDEX: u8 = 4;

    /// Header bytes reserved for `[would: u32, mismatch: u32]` (16-byte aligned).
    pub(crate) const HASHES_OFFSET: u64 = 16;
    /// Slots per shared chunk (4096 * 16 + 16 = 65552 bytes; 4 u32s per slot:
    /// `[snap_lo, snap_hi, verify_lo, verify_hi]`).
    const SLOTS_PER_CHUNK: u32 = 4096;
    const CHUNK_BYTES: u64 = HASHES_OFFSET + (SLOTS_PER_CHUNK as u64) * 16;

    static PIPELINE: OnceLock<Option<ComputePipeline>> = OnceLock::new();

    /// Compiles the shadow hash kernel once (only in `HoistMode::Shadow` or when
    /// `VICTORY_AB` switches `VICTORY_METAL_INDIRECT_ACCESS_HOIST` with a `shadow` side).
    /// Call outside the submission locks.
    pub(crate) fn build_pipeline(device: &Device) {
        if !super::shadow_possible() {
            return;
        }
        PIPELINE.get_or_init(|| {
            device
                .compute_pipeline_msl(MSL, FUNCTION)
                .inspect_err(|error| {
                    tracing::warn!(
                        %error,
                        "[vm-indirect-access-hoist] shadow hash kernel unavailable"
                    );
                })
                .ok()
        });
    }

    pub(crate) fn pipeline() -> Option<&'static ComputePipeline> {
        PIPELINE.get().and_then(Option::as_ref)
    }

    /// Encodes the 16-byte `ShadowParams` struct for `Compute::Bytes`.
    pub(crate) fn encode_params(
        slot: u32,
        stride_bytes: u32,
        max_count: u32,
        verify: bool,
        has_count: bool,
    ) -> [u8; 16] {
        let flags = u32::from(verify) | (u32::from(has_count) << 1);
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&slot.to_le_bytes());
        out[4..8].copy_from_slice(&(stride_bytes / 4).to_le_bytes());
        out[8..12].copy_from_slice(&max_count.to_le_bytes());
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out
    }

    /// Appends one shadow snapshot or verify dispatch to `steps`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_dispatch<'a>(
        pipeline: &'a ComputePipeline,
        args_buf: &'a Buffer,
        args_offset: u64,
        count: Option<(&'a Buffer, u64)>,
        chunk_buf: &'a Buffer,
        params: &'a [u8; 16],
        steps: &mut Vec<Compute<'a>>,
    ) {
        let (count_buf, count_offset) = count.unwrap_or((args_buf, args_offset));
        steps.push(Compute::Pipeline { pipeline, threads_per_group: [1, 1, 1] });
        steps.push(Compute::Buffer { buffer: args_buf, offset: args_offset, index: ARGS_INDEX });
        steps.push(Compute::Buffer { buffer: count_buf, offset: count_offset, index: COUNT_INDEX });
        steps.push(Compute::Buffer { buffer: chunk_buf, offset: HASHES_OFFSET, index: HASHES_INDEX });
        steps.push(Compute::Buffer { buffer: chunk_buf, offset: 0, index: COUNTERS_INDEX });
        steps.push(Compute::Bytes { bytes: params, index: PARAMS_INDEX });
        steps.push(Compute::Dispatch { groups: [1, 1, 1] });
    }

    /// Per-command-buffer shared buffers holding GPU shadow hashes and `[would, mismatch]` counters.
    /// Zero allocations when `Shadow` is off or no candidates were planned in the command buffer.
    #[derive(Default)]
    pub(crate) struct ShadowFlight {
        chunks: Vec<Buffer>,
        metas: Vec<super::ShadowSlotMeta>,
        next_slot: u32,
        /// Snapshots encoded without a matching verify (CPU-side count).
        pub(crate) unverified: u64,
    }

    impl ShadowFlight {
        pub(crate) fn is_empty(&self) -> bool {
            self.chunks.is_empty()
        }

        /// Reserves `(chunk_index, slot_in_chunk)` for one shadow check and stores its metadata.
        pub(crate) fn alloc_slot(
            &mut self,
            device: &Device,
            meta: super::ShadowSlotMeta,
        ) -> Option<(usize, u32)> {
            if self.chunks.is_empty() || self.next_slot >= SLOTS_PER_CHUNK {
                let buf = device.shared_untracked_buffer(CHUNK_BYTES).ok()?;
                self.chunks.push(buf);
                self.next_slot = 0;
            }
            let chunk = self.chunks.len() - 1;
            let slot = self.next_slot;
            self.next_slot += 1;
            self.metas.push(meta);
            Some((chunk, slot))
        }

        pub(crate) fn chunk(&self, idx: usize) -> &Buffer {
            &self.chunks[idx]
        }

        /// Reads back `[would, mismatch]` (and per-slot mismatch diagnostics for the first
        /// 64 mismatches) after the command buffer has completed on the GPU.
        ///
        /// # Safety
        /// Caller must ensure the GPU has finished executing the command buffer that wrote
        /// to `self.chunks`.
        pub(crate) unsafe fn publish(&self, frame: u64) {
            if self.chunks.is_empty() {
                return;
            }
            let (mut would, mut mismatch) = (0u64, 0u64);
            let hashes_u32_offset = (HASHES_OFFSET / 4) as usize;
            for (chunk_idx, buf) in self.chunks.iter().enumerate() {
                if let Some(addr) = buf.cpu_address {
                    let ptr = addr as *const u32;
                    // SAFETY: GPU finished; `shared_untracked_buffer` mapped `CHUNK_BYTES`.
                    let (chunk_would, chunk_mismatch) = unsafe {
                        (u64::from(*ptr), u64::from(*ptr.add(1)))
                    };
                    would += chunk_would;
                    mismatch += chunk_mismatch;
                    if chunk_mismatch != 0 && super::shadow_mismatch_detail_open() {
                        let start = chunk_idx * SLOTS_PER_CHUNK as usize;
                        let end = (start + SLOTS_PER_CHUNK as usize).min(self.metas.len());
                        for (slot_idx, meta) in self.metas[start..end].iter().enumerate() {
                            let base = hashes_u32_offset + slot_idx * 4;
                            // SAFETY: `slot_idx < SLOTS_PER_CHUNK`, within `CHUNK_BYTES`.
                            let (snap, verify) = unsafe {
                                let s = u64::from(*ptr.add(base))
                                    | (u64::from(*ptr.add(base + 1)) << 32);
                                let v = u64::from(*ptr.add(base + 2))
                                    | (u64::from(*ptr.add(base + 3)) << 32);
                                (s, v)
                            };
                            if snap != verify {
                                super::note_shadow_mismatch_detail(frame, meta, snap, verify);
                            }
                        }
                    }
                }
            }
            super::note_shadow_results(frame, would, mismatch, self.unverified);
        }
    }
}

// ---------------------------------------------------------------------------
// Global census aggregator and `[vm-barrier-access]` periodic reporting
// ---------------------------------------------------------------------------

/// Whether any compute dispatch between interval start and a `NoInfo` indirect dispatch
/// writes to its argument/count buffer (via UAV/root/heap write).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoInfoWrite {
    /// Proven UAV/root/heap write overlap in `[interval_start..dispatch)`.
    Written,
    /// All intervening dispatches had known write sets and none overlapped.
    Clean,
    /// At least one intervening dispatch had unlisted/unknown stores (or arg ranges unavailable).
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NoInfoMemTally {
    written: u64,
    clean: u64,
    unknown: u64,
}

impl NoInfoMemTally {
    #[inline]
    fn total(self) -> u64 {
        self.written + self.clean + self.unknown
    }

    #[inline]
    fn add(&mut self, write: NoInfoWrite) {
        match write {
            NoInfoWrite::Written => self.written += 1,
            NoInfoWrite::Clean => self.clean += 1,
            NoInfoWrite::Unknown => self.unknown += 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HeadBreaks {
    protected: u64,
    writable: u64,
    no_info: u64,
}

impl HeadBreaks {
    #[inline]
    fn total(self) -> u64 {
        self.protected + self.writable + self.no_info
    }

    #[inline]
    fn add(&mut self, prot: Protection) {
        match prot {
            Protection::Protected => self.protected += 1,
            Protection::Writable => self.writable += 1,
            Protection::NoInfo => self.no_info += 1,
        }
    }
}

#[derive(Debug, Default)]
struct CensusWindow {
    first_frame: Option<u64>,
    last_frame: u64,
    frames_seen: u64,
    buf_barriers: u64,
    tex_barriers: u64,
    global_barriers: u64,
    unknown_barriers: u64,
    w_to_ind: u64,
    w_to_read: u64,
    read_to_w: u64,
    other: u64,
    null_res: u64,
    partial_range: u64,
    break_protected: u64,
    break_writable: u64,
    break_no_info: u64,
    nonhoist_protected: u64,
    nonhoist_writable: u64,
    nonhoist_no_info: u64,
    break_heads: HashMap<u64, HeadBreaks>,
    empty_heads: HashMap<u64, u64>,
    no_info_break_mem: HashMap<BufferMemoryKind, NoInfoMemTally>,
    no_info_nonhoist_mem: HashMap<BufferMemoryKind, NoInfoMemTally>,
}

impl CensusWindow {
    fn has_data(&self) -> bool {
        self.buf_barriers != 0
            || self.tex_barriers != 0
            || self.global_barriers != 0
            || self.unknown_barriers != 0
            || self.break_protected != 0
            || self.break_writable != 0
            || self.break_no_info != 0
            || self.nonhoist_protected != 0
            || self.nonhoist_writable != 0
            || self.nonhoist_no_info != 0
            || !self.empty_heads.is_empty()
    }

    /// Advances the frame watermark and returns a formatted summary line if a
    /// `WINDOW_FRAMES`-frame window has elapsed.
    fn advance_frame(&mut self, frame: u64) -> Option<String> {
        let first = *self.first_frame.get_or_insert(frame);
        if frame > self.last_frame {
            self.last_frame = frame;
            self.frames_seen = self.last_frame.saturating_sub(first) + 1;
        }
        if frame.saturating_sub(first) >= WINDOW_FRAMES {
            let line = self.format_line(frame);
            *self = Self {
                first_frame: Some(frame),
                last_frame: frame,
                frames_seen: 1,
                ..Self::default()
            };
            Some(line)
        } else {
            None
        }
    }

    fn record_barriers(&mut self, events: &[BarrierEvent]) {
        for ev in events {
            match *ev {
                BarrierEvent::Buffer(b) => {
                    self.buf_barriers += 1;
                    if b.resource == 0 {
                        self.null_res += 1;
                    }
                    if b.size != u64::MAX || b.offset != 0 {
                        self.partial_range += 1;
                    }
                    match classify_buffer_transition(b.access_before, b.access_after) {
                        BufferTransition::WriteToIndirect => self.w_to_ind += 1,
                        BufferTransition::WriteToRead => self.w_to_read += 1,
                        BufferTransition::ReadToWrite => self.read_to_w += 1,
                        BufferTransition::Other => self.other += 1,
                    }
                }
                BarrierEvent::Texture(t) => {
                    self.tex_barriers += 1;
                    if t.resource == 0 {
                        self.null_res += 1;
                    }
                }
                BarrierEvent::Global { .. } => {
                    self.global_barriers += 1;
                }
                BarrierEvent::Unknown { .. } => {
                    self.unknown_barriers += 1;
                }
            }
        }
    }

    fn record_break(
        &mut self,
        head_hash: u64,
        prot: Protection,
        no_info: Option<(BufferMemoryKind, NoInfoWrite)>,
    ) {
        match prot {
            Protection::Protected => self.break_protected += 1,
            Protection::Writable => self.break_writable += 1,
            Protection::NoInfo => {
                self.break_no_info += 1;
                if let Some((mem, write)) = no_info {
                    self.no_info_break_mem.entry(mem).or_default().add(write);
                }
            }
        }
        self.break_heads.entry(head_hash).or_default().add(prot);
    }

    fn record_nonhoist(
        &mut self,
        prot: Protection,
        no_info: Option<(BufferMemoryKind, NoInfoWrite)>,
    ) {
        match prot {
            Protection::Protected => self.nonhoist_protected += 1,
            Protection::Writable => self.nonhoist_writable += 1,
            Protection::NoInfo => {
                self.nonhoist_no_info += 1;
                if let Some((mem, write)) = no_info {
                    self.no_info_nonhoist_mem.entry(mem).or_default().add(write);
                }
            }
        }
    }

    fn record_empty_heads(&mut self, entries: &[(u64, u32)]) {
        for &(head_hash, count) in entries {
            if count != 0 {
                *self.empty_heads.entry(head_hash).or_insert(0) += u64::from(count);
            }
        }
    }

    fn format_no_info_mem(map: &HashMap<BufferMemoryKind, NoInfoMemTally>) -> String {
        if map.is_empty() {
            return "-".to_string();
        }
        let mut items: Vec<(BufferMemoryKind, NoInfoMemTally)> =
            map.iter().map(|(&k, &v)| (k, v)).collect();
        items.sort_by(|a, b| b.1.total().cmp(&a.1.total()).then_with(|| a.0.label().cmp(b.0.label())));
        items
            .into_iter()
            .map(|(k, v)| format!("{}:{}/{}/{}", k.label(), v.written, v.clean, v.unknown))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn format_top_break_heads(&self) -> String {
        if self.break_heads.is_empty() {
            return "-".to_string();
        }
        let mut items: Vec<(u64, HeadBreaks)> =
            self.break_heads.iter().map(|(&h, &b)| (h, b)).collect();
        items.sort_by(|a, b| b.1.total().cmp(&a.1.total()).then_with(|| a.0.cmp(&b.0)));
        items.truncate(TOP_HEADS);
        items
            .into_iter()
            .map(|(h, b)| format!("{h:016x}:{}/{}/{}", b.protected, b.writable, b.no_info))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn format_top_empty_heads(&self) -> String {
        if self.empty_heads.is_empty() {
            return "-".to_string();
        }
        let mut items: Vec<(u64, u64)> =
            self.empty_heads.iter().map(|(&h, &c)| (h, c)).collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(TOP_HEADS);
        items
            .into_iter()
            .map(|(h, c)| format!("{h:016x}:{c}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn format_line(&self, frame: u64) -> String {
        let frames = self.frames_seen.max(1);
        let heads = self.format_top_break_heads();
        let empty = self.format_top_empty_heads();
        let no_info_break = Self::format_no_info_mem(&self.no_info_break_mem);
        let no_info_nonhoist = Self::format_no_info_mem(&self.no_info_nonhoist_mem);
        format!(
            "frame={frame} frames={frames} \
             buf_barriers={} tex_barriers={} global_barriers={} unknown_barriers={} \
             w_to_ind={} w_to_read={} read_to_w={} other={} \
             null_res={} partial_range={} \
             break_protected={} break_writable={} break_no_info={} \
             nonhoist_protected={} nonhoist_writable={} nonhoist_no_info={} \
             no_info_break_mem={no_info_break} no_info_nonhoist_mem={no_info_nonhoist} \
             heads={heads} empty_by_head={empty}",
            self.buf_barriers,
            self.tex_barriers,
            self.global_barriers,
            self.unknown_barriers,
            self.w_to_ind,
            self.w_to_read,
            self.read_to_w,
            self.other,
            self.null_res,
            self.partial_range,
            self.break_protected,
            self.break_writable,
            self.break_no_info,
            self.nonhoist_protected,
            self.nonhoist_writable,
            self.nonhoist_no_info,
        )
    }

    fn flush(&mut self) -> Option<String> {
        if !self.has_data() {
            return None;
        }
        let frame = self.last_frame;
        let line = self.format_line(frame);
        *self = Self::default();
        Some(line)
    }
}

static CENSUS: OnceLock<Mutex<CensusWindow>> = OnceLock::new();

fn census() -> std::sync::MutexGuard<'static, CensusWindow> {
    CENSUS
        .get_or_init(|| Mutex::new(CensusWindow::default()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn emit(line: Option<String>) {
    if let Some(line) = line {
        tracing::info!("[vm-barrier-access] {line}");
    }
}

/// Records the enhanced barrier events of one closed command list.
pub(crate) fn note_list_barriers(frame: u64, events: &[BarrierEvent]) {
    if !enabled() || events.is_empty() {
        return;
    }
    let line = {
        let mut guard = census();
        let line = guard.advance_frame(frame);
        guard.record_barriers(events);
        line
    };
    emit(line);
}

/// Records one `indirect_break_dispatch` site.
pub(crate) fn note_break_dispatch(
    frame: u64,
    head_hash: u64,
    batch_start: Option<&(Arc<ListHandle>, u32)>,
    record: Option<&(Arc<ListHandle>, u32)>,
    ranges: &[(u64, u64)],
    no_info_detail: impl FnOnce() -> (BufferMemoryKind, NoInfoWrite),
) {
    if !enabled() {
        return;
    }
    let prot = classify_handles(batch_start, record, ranges);
    let detail = (prot == Protection::NoInfo).then(no_info_detail);
    let line = {
        let mut guard = census();
        let line = guard.advance_frame(frame);
        guard.record_break(head_hash, prot, detail);
        line
    };
    emit(line);
}

/// Records one non-hoisted indirect dispatch translation (still `DispatchGrid::Indirect`
/// after `mark_interval_early` / `plan_access_hoist`).
pub(crate) fn note_nonhoisted_indirect(
    frame: u64,
    batch_start: Option<&(Arc<ListHandle>, u32)>,
    record: Option<&(Arc<ListHandle>, u32)>,
    ranges: &[(u64, u64)],
    no_info_detail: impl FnOnce() -> (BufferMemoryKind, NoInfoWrite),
) {
    if !enabled() {
        return;
    }
    let prot = classify_handles(batch_start, record, ranges);
    let detail = (prot == Protection::NoInfo).then(no_info_detail);
    let line = {
        let mut guard = census();
        let line = guard.advance_frame(frame);
        guard.record_nonhoist(prot, detail);
        line
    };
    emit(line);
}

/// Records GPU-counted empty indirect dispatches per head from a completed command buffer.
pub(crate) fn note_empty_heads(frame: u64, entries: &[(u64, u32)]) {
    if !enabled() || entries.is_empty() {
        return;
    }
    let line = {
        let mut guard = census();
        let line = guard.advance_frame(frame);
        guard.record_empty_heads(entries);
        line
    };
    emit(line);
}

/// Flushes any accumulated E12a census and E12b shadow window counts on shutdown.
pub(crate) fn flush() {
    if enabled() {
        let line = census().flush();
        emit(line);
    }
    if shadow_possible() {
        let line = shadow_stats().flush();
        emit_shadow(line);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn buf_barrier(
        op_index: u32,
        resource: usize,
        va_range: Option<(u64, u64)>,
        offset: u64,
        size: u64,
        access_before: u32,
        access_after: u32,
    ) -> BarrierEvent {
        BarrierEvent::Buffer(BufferBarrierEvent {
            op_index,
            resource,
            va_range,
            offset,
            size,
            access_before,
            access_after,
            sync_before: 0,
            sync_after: 0,
        })
    }

    /// 1. `write -> indirect_args -> write`: protected inside the middle interval,
    /// writable before the first barrier and after the second barrier.
    #[test]
    fn write_indirect_write_interval_protection() {
        let log = ListLog {
            events: vec![
                buf_barrier(
                    2,
                    0x1,
                    Some((0x1000, 0x2000)),
                    0,
                    u64::MAX,
                    BARRIER_ACCESS_UNORDERED_ACCESS,
                    BARRIER_ACCESS_INDIRECT_ARGUMENT,
                ),
                buf_barrier(
                    6,
                    0x1,
                    Some((0x1000, 0x2000)),
                    0,
                    u64::MAX,
                    BARRIER_ACCESS_INDIRECT_ARGUMENT,
                    BARRIER_ACCESS_UNORDERED_ACCESS,
                ),
            ],
        };
        let arg = [(0x1100, 0x110c)];

        // Before first barrier: named on this list, not yet protected -> Writable.
        assert_eq!(classify_interval(&log, 0, 1, &arg), Protection::Writable);
        // Crossing first barrier from unprotected start -> Writable.
        assert_eq!(classify_interval(&log, 1, 3, &arg), Protection::Writable);
        // Inside middle interval -> Protected.
        assert_eq!(classify_interval(&log, 2, 2, &arg), Protection::Protected);
        assert_eq!(classify_interval(&log, 2, 5, &arg), Protection::Protected);
        assert_eq!(classify_interval(&log, 3, 5, &arg), Protection::Protected);
        // Crossing second barrier that restores writable access -> Writable.
        assert_eq!(classify_interval(&log, 3, 6, &arg), Protection::Writable);
        // After second barrier -> Writable.
        assert_eq!(classify_interval(&log, 6, 8, &arg), Protection::Writable);
        assert_eq!(classify_interval(&log, 7, 9, &arg), Protection::Writable);
        // Unrelated buffer never named on this list -> NoInfo.
        assert_eq!(classify_interval(&log, 2, 5, &[(0x9000, 0x900c)]), Protection::NoInfo);
    }

    /// 2. Partial range: protects `[offset, offset + size)` only; non-overlapping or
    /// partially-overlapping argument ranges are NOT protected.
    #[test]
    fn partial_range_protects_only_covered_bytes() {
        let log = ListLog {
            events: vec![buf_barrier(
                1,
                0x1,
                Some((0x1040, 0x1080)),
                0x40,
                0x40,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_INDIRECT_ARGUMENT,
            )],
        };
        // Fully inside [0x1040, 0x1080) -> Protected.
        assert_eq!(classify_interval(&log, 1, 4, &[(0x1040, 0x104c)]), Protection::Protected);
        assert_eq!(classify_interval(&log, 1, 4, &[(0x1040, 0x1080)]), Protection::Protected);
        // Non-overlapping -> NoInfo (never named in that range).
        assert_eq!(classify_interval(&log, 1, 4, &[(0x1000, 0x100c)]), Protection::NoInfo);
        assert_eq!(classify_interval(&log, 1, 4, &[(0x1080, 0x108c)]), Protection::NoInfo);
        // Partially overlapping -> Writable (named, but not fully covered).
        assert_eq!(classify_interval(&log, 1, 4, &[(0x1038, 0x1048)]), Protection::Writable);
        assert_eq!(classify_interval(&log, 1, 4, &[(0x1078, 0x1088)]), Protection::Writable);
        // Arg protected, but count buffer not protected -> NOT Protected.
        assert_eq!(
            classify_interval(&log, 1, 4, &[(0x1040, 0x104c), (0x107c, 0x1084)]),
            Protection::Writable
        );
        assert_eq!(
            classify_interval(&log, 1, 4, &[(0x1040, 0x104c), (0x2000, 0x2004)]),
            Protection::NoInfo
        );
    }

    /// 3. `D3D12_BARRIER_TYPE_GLOBAL` clears protection on all buffers.
    #[test]
    fn global_barrier_clears_all_protection() {
        let log = ListLog {
            events: vec![
                buf_barrier(
                    1,
                    0x1,
                    Some((0x1000, 0x2000)),
                    0,
                    u64::MAX,
                    BARRIER_ACCESS_UNORDERED_ACCESS,
                    BARRIER_ACCESS_INDIRECT_ARGUMENT,
                ),
                BarrierEvent::Global {
                    op_index: 4,
                    access_before: BARRIER_ACCESS_COMMON,
                    access_after: BARRIER_ACCESS_COMMON,
                    sync_before: 0,
                    sync_after: 0,
                },
            ],
        };
        let arg = [(0x1000, 0x100c)];
        assert_eq!(classify_interval(&log, 1, 3, &arg), Protection::Protected);
        assert_eq!(classify_interval(&log, 1, 4, &arg), Protection::Writable);
        assert_eq!(classify_interval(&log, 4, 6, &arg), Protection::Writable);
    }

    /// 4. Unknown barrier type clears protection on all buffers.
    #[test]
    fn unknown_barrier_clears_all_protection() {
        let log = ListLog {
            events: vec![
                buf_barrier(
                    1,
                    0x1,
                    Some((0x1000, 0x2000)),
                    0,
                    u64::MAX,
                    BARRIER_ACCESS_COPY_DEST,
                    BARRIER_ACCESS_INDIRECT_ARGUMENT,
                ),
                BarrierEvent::Unknown { op_index: 3, group_type: 99 },
            ],
        };
        let arg = [(0x1000, 0x100c)];
        assert_eq!(classify_interval(&log, 1, 2, &arg), Protection::Protected);
        assert_eq!(classify_interval(&log, 1, 3, &arg), Protection::Writable);
        assert_eq!(classify_interval(&log, 3, 5, &arg), Protection::Writable);
    }

    /// 5. Buffer barrier with null resource clears protection on all buffers.
    #[test]
    fn null_resource_buffer_barrier_clears_all_protection() {
        let log = ListLog {
            events: vec![
                buf_barrier(
                    1,
                    0x1,
                    Some((0x1000, 0x2000)),
                    0,
                    u64::MAX,
                    BARRIER_ACCESS_UNORDERED_ACCESS,
                    BARRIER_ACCESS_INDIRECT_ARGUMENT,
                ),
                buf_barrier(
                    3,
                    0,
                    None,
                    0,
                    u64::MAX,
                    BARRIER_ACCESS_UNORDERED_ACCESS,
                    BARRIER_ACCESS_INDIRECT_ARGUMENT,
                ),
            ],
        };
        let arg = [(0x1000, 0x100c)];
        assert_eq!(classify_interval(&log, 1, 2, &arg), Protection::Protected);
        assert_eq!(classify_interval(&log, 1, 3, &arg), Protection::Writable);
        assert_eq!(classify_interval(&log, 4, 5, &arg), Protection::Writable);
    }

    /// 6. End of command list clears protection (second list starts with `NoInfo`,
    /// and cross-list intervals are never `Protected`).
    #[test]
    fn command_list_boundary_clears_protection() {
        let mut rec1 = ListRecorder::default();
        rec1.record_buffer(BufferBarrierEvent {
            op_index: 1,
            resource: 0x1,
            va_range: Some((0x1000, 0x2000)),
            offset: 0,
            size: u64::MAX,
            access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            sync_before: 0,
            sync_after: 0,
        });
        let op1_start = rec1.tag_op(1);
        let op1_rec = rec1.tag_op(3);
        rec1.close(1);

        let mut rec2 = ListRecorder::default();
        let op2_start = rec2.tag_op(0);
        let op2_rec = rec2.tag_op(2);
        rec2.close(1);

        let arg = [(0x1000, 0x100c)];
        // Within list 1: Protected.
        assert_eq!(classify_handles(Some(&op1_start), Some(&op1_rec), &arg), Protection::Protected);
        // Within list 2 (no barriers recorded): NoInfo.
        assert_eq!(classify_handles(Some(&op2_start), Some(&op2_rec), &arg), Protection::NoInfo);
        // Across list 1 -> list 2 boundary: NEVER Protected (list 1 named it -> Writable).
        assert_eq!(classify_handles(Some(&op1_start), Some(&op2_rec), &arg), Protection::Writable);
    }

    /// 7. Buffer access transition classification, top-10 head sorting,
    /// `empty_by_head` top-10 sorting, and Off mode = zero work/logs.
    #[test]
    fn transitions_top10_sorting_and_off_mode() {
        assert!(is_writable(BARRIER_ACCESS_COMMON));
        assert!(is_writable(BARRIER_ACCESS_UNORDERED_ACCESS));
        assert!(is_writable(BARRIER_ACCESS_COPY_DEST));
        assert!(is_writable(BARRIER_ACCESS_RENDER_TARGET));
        assert!(is_writable(BARRIER_ACCESS_DEPTH_STENCIL_WRITE));
        assert!(is_writable(BARRIER_ACCESS_STREAM_OUTPUT));
        assert!(is_writable(BARRIER_ACCESS_RESOLVE_DEST));
        assert!(is_writable(BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE));
        assert!(is_writable(BARRIER_ACCESS_UNORDERED_ACCESS | BARRIER_ACCESS_INDIRECT_ARGUMENT));
        assert!(!is_writable(BARRIER_ACCESS_NO_ACCESS));
        assert!(!is_writable(BARRIER_ACCESS_INDIRECT_ARGUMENT));
        assert!(!is_writable(BARRIER_ACCESS_SHADER_RESOURCE));
        assert!(!is_writable(BARRIER_ACCESS_CONSTANT_BUFFER));
        assert!(!is_writable(BARRIER_ACCESS_VERTEX_BUFFER | BARRIER_ACCESS_INDEX_BUFFER));
        assert!(!is_writable(BARRIER_ACCESS_COPY_SOURCE | BARRIER_ACCESS_RESOLVE_SOURCE));
        assert!(!is_writable(BARRIER_ACCESS_DEPTH_STENCIL_READ | BARRIER_ACCESS_SHADING_RATE_SOURCE));

        assert_eq!(
            classify_buffer_transition(BARRIER_ACCESS_UNORDERED_ACCESS, BARRIER_ACCESS_INDIRECT_ARGUMENT),
            BufferTransition::WriteToIndirect
        );
        assert_eq!(
            classify_buffer_transition(BARRIER_ACCESS_COPY_DEST, BARRIER_ACCESS_SHADER_RESOURCE),
            BufferTransition::WriteToRead
        );
        assert_eq!(
            classify_buffer_transition(BARRIER_ACCESS_INDIRECT_ARGUMENT, BARRIER_ACCESS_UNORDERED_ACCESS),
            BufferTransition::ReadToWrite
        );
        assert_eq!(
            classify_buffer_transition(BARRIER_ACCESS_UNORDERED_ACCESS, BARRIER_ACCESS_UNORDERED_ACCESS),
            BufferTransition::Other
        );
        assert_eq!(
            classify_buffer_transition(BARRIER_ACCESS_UNORDERED_ACCESS, BARRIER_ACCESS_NO_ACCESS),
            BufferTransition::Other
        );

        // Flag parsing: off by default, only 1/on/true enable.
        for on in ["1", " on ", "TRUE"] {
            assert!(parse(Some(on)), "{on:?}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("shadow"), Some("2")] {
            assert!(!parse(off), "{off:?}");
        }

        // Top-10 sorting for break heads and empty_by_head.
        let mut w = CensusWindow::default();
        w.record_barriers(&[
            buf_barrier(0, 1, Some((0x1000, 0x2000)), 0, u64::MAX, BARRIER_ACCESS_UNORDERED_ACCESS, BARRIER_ACCESS_INDIRECT_ARGUMENT),
            buf_barrier(1, 1, Some((0x1000, 0x1040)), 0, 0x40, BARRIER_ACCESS_COPY_DEST, BARRIER_ACCESS_SHADER_RESOURCE),
            buf_barrier(2, 0, None, 0, u64::MAX, BARRIER_ACCESS_SHADER_RESOURCE, BARRIER_ACCESS_UNORDERED_ACCESS),
            BarrierEvent::Global { op_index: 3, access_before: 0, access_after: 0, sync_before: 0, sync_after: 0 },
            BarrierEvent::Unknown { op_index: 4, group_type: 7 },
        ]);
        for i in 1u64..=12 {
            for _ in 0..i {
                w.record_break(i, Protection::Protected, None);
            }
            w.record_empty_heads(&[(0x100 + i, i as u32 * 2)]);
        }
        let line = w.format_line(60);
        assert!(line.contains("buf_barriers=3 tex_barriers=0 global_barriers=1 unknown_barriers=1"));
        assert!(line.contains("w_to_ind=1 w_to_read=1 read_to_w=1 other=0"));
        assert!(line.contains("null_res=1 partial_range=1"));
        assert!(line.contains("break_protected=78 break_writable=0 break_no_info=0"));
        let heads_part = line.split("heads=").nth(1).unwrap().split(" empty_by_head=").next().unwrap();
        let head_entries: Vec<&str> = heads_part.split(',').collect();
        assert_eq!(head_entries.len(), 10, "top-10 break heads only");
        assert_eq!(head_entries[0], "000000000000000c:12/0/0");
        assert_eq!(head_entries[9], "0000000000000003:3/0/0");

        let empty_part = line.split("empty_by_head=").nth(1).unwrap();
        let empty_entries: Vec<&str> = empty_part.split(',').collect();
        assert_eq!(empty_entries.len(), 10, "top-10 empty heads only");
        assert_eq!(empty_entries[0], "000000000000010c:24");
        assert_eq!(empty_entries[9], "0000000000000103:6");

        // Flush on empty window produces nothing (Off mode / empty state = zero logs).
        let mut empty_win = CensusWindow::default();
        assert_eq!(empty_win.flush(), None);
        assert_eq!(parse_head_hash("4e7bba07ffbe5625"), 0x4e7b_ba07_ffbe_5625);
    }

    /// A serial encoder plans no step for a title barrier, so the batch of a record after one
    /// starts at that interval's first dispatch, not at the encoder's: `C0` writes the
    /// arguments, the barrier at op 1 makes them `INDIRECT_ARGUMENT`, `C1` runs, `C2` reads them.
    #[test]
    fn serial_encoder_batch_starts_at_the_title_barrier_interval() {
        // Ops: C0, barrier, C1, C2, skin fill, C3.
        assert_eq!(interval_heads([true, false, true, true, false, true]), [0, 1, 1, 3]);
        assert!(interval_heads([false, false]).is_empty());
        let log = ListLog {
            events: vec![buf_barrier(
                1,
                0x1,
                Some((0x1000, 0x2000)),
                0,
                u64::MAX,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_INDIRECT_ARGUMENT,
            )],
        };
        let args = [(0x1000, 0x100c)];
        // Dispatch op indices: C0 = 0, C1 = 2, C2 = 3.
        assert_eq!(classify_interval(&log, 2, 3, &args), Protection::Protected);
        // From the encoder's first dispatch the interval crosses the barrier that protects them.
        assert_eq!(classify_interval(&log, 0, 3, &args), Protection::Writable);
    }

    #[test]
    fn hoist_mode_flag_parsing() {
        assert_eq!(parse_hoist(None), HoistMode::Off);
        assert_eq!(parse_hoist(Some("")), HoistMode::Off);
        assert_eq!(parse_hoist(Some("0")), HoistMode::Off);
        assert_eq!(parse_hoist(Some("off")), HoistMode::Off);
        assert_eq!(parse_hoist(Some("2")), HoistMode::Off);
        assert_eq!(parse_hoist(Some("shadow")), HoistMode::Shadow);
        assert_eq!(parse_hoist(Some(" SHADOW ")), HoistMode::Shadow);
        assert_eq!(parse_hoist(Some("1")), HoistMode::On);
        assert_eq!(parse_hoist(Some(" 1 ")), HoistMode::On);
    }

    #[test]
    fn access_hoist_on_moves_protected_eliminates_break_and_skips_cpu_and_no_info() {
        use super::super::metal_submit_plan::{ComputeStep, fill_compute_pass_plan};

        let mut rec = ListRecorder::default();
        // Barrier at op 0 protects buffer A [0x1000, 0x2000) and partial B [0x3040, 0x3080).
        rec.record_buffer(BufferBarrierEvent {
            op_index: 0,
            resource: 0xA,
            va_range: Some((0x1000, 0x2000)),
            offset: 0,
            size: u64::MAX,
            access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            sync_before: 0,
            sync_after: 0,
        });
        rec.record_buffer(BufferBarrierEvent {
            op_index: 0,
            resource: 0xB,
            va_range: Some((0x3040, 0x3080)),
            offset: 0x40,
            size: 0x40,
            access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            sync_before: 0,
            sync_after: 0,
        });
        // Dispatches in one interval:
        // 0: Direct (op 1)
        // 1: Indirect protected A (op 2) -> hoisted!
        // 2: Indirect CPU-written upload A (op 3) -> NOT hoisted (CPU path)!
        // 3: Indirect protected B inside partial range (op 4) -> hoisted (joins rolling site at 2)!
        // 4: Indirect no_info (e.g. 9146291b, unreferenced buffer 0x9000) (op 5) -> NOT hoisted!
        let t0 = rec.tag_op(1);
        let t1 = rec.tag_op(2);
        let t2 = rec.tag_op(3);
        let t3 = rec.tag_op(4);
        let t4 = rec.tag_op(5);
        rec.close(1);

        let r_a = [(0x1000u64, 0x100cu64)];
        let r_b = [(0x3040u64, 0x304cu64)];
        let r_no_info = [(0x9000u64, 0x900cu64)];

        let ops_is_dispatch = [true, true, true, true, true];
        let info = [
            IndirectHoistInfo { barrier_access: Some(&t0), ranges: None, cpu_written: false, stale: false },
            IndirectHoistInfo { barrier_access: Some(&t1), ranges: Some(&r_a), cpu_written: false, stale: false },
            IndirectHoistInfo {
                barrier_access: Some(&t2),
                ranges: Some(&r_a),
                cpu_written: BufferMemoryKind::Upload.is_cpu_written(),
                stale: false,
            },
            IndirectHoistInfo { barrier_access: Some(&t3), ranges: Some(&r_b), cpu_written: false, stale: false },
            IndirectHoistInfo { barrier_access: Some(&t4), ranges: Some(&r_no_info), cpu_written: false, stale: false },
        ];

        // Shadow mode: grids untouched, exact same 2 dispatches identified with their hoist sites.
        let mut shadow_grids = [
            DispatchGrid::Direct,
            DispatchGrid::Indirect,
            DispatchGrid::Indirect,
            DispatchGrid::Indirect,
            DispatchGrid::Indirect,
        ];
        let shadow_plan = plan_access_hoist(HoistMode::Shadow, &ops_is_dispatch, &mut shadow_grids, &info);
        assert_eq!(shadow_plan.hoisted, 0);
        assert_eq!(
            shadow_grids,
            [
                DispatchGrid::Direct,
                DispatchGrid::Indirect,
                DispatchGrid::Indirect,
                DispatchGrid::Indirect,
                DispatchGrid::Indirect,
            ]
        );
        assert_eq!(
            shadow_plan.shadow,
            vec![
                ShadowPlanEntry {
                    dispatch_index: 1,
                    snapshot_before: 0,
                    resource: 0xA,
                    args_range: (0x1000, 0x100c),
                    count_resource: None,
                    count_range: None,
                    barrier_access_before: Some(BARRIER_ACCESS_UNORDERED_ACCESS),
                    barrier_access_after: Some(BARRIER_ACCESS_INDIRECT_ARGUMENT),
                },
                ShadowPlanEntry {
                    dispatch_index: 3,
                    snapshot_before: 2,
                    resource: 0xB,
                    args_range: (0x3040, 0x304c),
                    count_resource: None,
                    count_range: None,
                    barrier_access_before: Some(BARRIER_ACCESS_UNORDERED_ACCESS),
                    barrier_access_after: Some(BARRIER_ACCESS_INDIRECT_ARGUMENT),
                },
            ]
        );

        // On mode: dispatches 1 and 3 are hoisted; 2 becomes rolling IndirectSite (joined by 3);
        // 4 (no_info) stays plain Indirect (lone rolling site reverted).
        let mut on_grids = shadow_grids;
        let on_plan = plan_access_hoist(HoistMode::On, &ops_is_dispatch, &mut on_grids, &info);
        assert_eq!(on_plan.hoisted, 2);
        assert!(on_plan.shadow.is_empty());
        assert_eq!(
            on_grids,
            [
                DispatchGrid::Direct,
                DispatchGrid::IndirectEarly,
                DispatchGrid::IndirectSite,
                DispatchGrid::IndirectEarly,
                DispatchGrid::Indirect,
            ]
        );

        // Verify fill_compute_pass_plan produces TranslateSite with NO Translate(1) or Translate(3)
        // (i.e. zero indirect_break_dispatch for hoisted dispatches 1 and 3).
        let mut steps = Vec::new();
        fill_compute_pass_plan(on_grids, false, false, &mut steps);
        assert_eq!(
            steps,
            vec![
                ComputeStep::TranslateSite { first: 1, end: 2 },
                ComputeStep::Dispatch(0),
                ComputeStep::Dispatch(1),
                ComputeStep::TranslateSite { first: 2, end: 4 },
                ComputeStep::Dispatch(2),
                ComputeStep::Dispatch(3),
                ComputeStep::Translate(4),
                ComputeStep::Dispatch(4),
            ]
        );
    }

    #[test]
    fn access_hoist_respects_barrier_invalidation_and_list_boundary() {
        let mut rec1 = ListRecorder::default();
        rec1.record_buffer(BufferBarrierEvent {
            op_index: 0,
            resource: 0x1,
            va_range: Some((0x1000, 0x2000)),
            offset: 0,
            size: u64::MAX,
            access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            sync_before: 0,
            sync_after: 0,
        });
        // Global barrier at op 2 clears all protection.
        rec1.record_global(2, BARRIER_ACCESS_COMMON, BARRIER_ACCESS_COMMON, 0, 0);
        let t0 = rec1.tag_op(1);
        let t1 = rec1.tag_op(3);
        rec1.close(1);

        let mut rec2 = ListRecorder::default();
        let t2 = rec2.tag_op(0);
        rec2.close(1);

        let r = [(0x1000u64, 0x100cu64)];
        let ops_is_dispatch = [true, true, true];
        let info = [
            IndirectHoistInfo { barrier_access: Some(&t0), ranges: Some(&r), cpu_written: false, stale: false },
            IndirectHoistInfo { barrier_access: Some(&t1), ranges: Some(&r), cpu_written: false, stale: false },
            IndirectHoistInfo { barrier_access: Some(&t2), ranges: Some(&r), cpu_written: false, stale: false },
        ];
        let mut grids = [DispatchGrid::Indirect, DispatchGrid::Indirect, DispatchGrid::Indirect];
        let plan = plan_access_hoist(HoistMode::On, &ops_is_dispatch, &mut grids, &info);
        // Dispatch 0 is protected [1..=1]; dispatch 1 crosses global barrier at op 2 (Writable);
        // dispatch 2 crosses command-list boundary (Writable). Only dispatch 0 hoists.
        assert_eq!(plan.hoisted, 1);
        assert_eq!(grids, [DispatchGrid::IndirectEarly, DispatchGrid::Indirect, DispatchGrid::Indirect]);
    }

    #[test]
    fn shadow_hash_match_and_intentional_mismatch() {
        let mut verifier = ShadowVerifier::default();

        // Case 1: identical argument bytes + count at hoisted point and in-place point -> match.
        let args_a = [4u32, 1, 1, 8, 2, 1];
        let h_snap = fnv1a_indirect_hash(&args_a, 3, 2, Some(2));
        let h_verify = fnv1a_indirect_hash(&args_a, 3, 2, Some(2));
        verifier.snapshot(0, h_snap);
        verifier.verify(0, h_verify);
        assert_eq!(verifier.hoist_would, 1);
        assert_eq!(verifier.hoist_mismatch, 0);

        // Case 2: intermediate GPU write mutates an argument word -> mismatch!
        let mut args_mut = args_a;
        args_mut[3] = 16;
        verifier.snapshot(1, fnv1a_indirect_hash(&args_a, 3, 2, None));
        verifier.verify(1, fnv1a_indirect_hash(&args_mut, 3, 2, None));
        assert_eq!(verifier.hoist_would, 2);
        assert_eq!(verifier.hoist_mismatch, 1);

        // Case 3: intermediate GPU write mutates count word -> mismatch!
        verifier.snapshot(2, fnv1a_indirect_hash(&args_a, 3, 2, Some(2)));
        verifier.verify(2, fnv1a_indirect_hash(&args_a, 3, 2, Some(1)));
        assert_eq!(verifier.hoist_would, 3);
        assert_eq!(verifier.hoist_mismatch, 2);

        // ShadowWindow formatting and flush.
        let mut sw = ShadowWindow::default();
        assert_eq!(sw.flush(), None);
        sw.advance_frame(10);
        sw.record(verifier.hoist_would, verifier.hoist_mismatch, 1);
        let line = sw.flush().unwrap();
        assert_eq!(line, "mode=shadow frame=10 frames=1 hoist_would=3 hoist_mismatch=2 hoist_unverified=1");
        assert_eq!(sw.flush(), None);
    }

    #[test]
    fn no_info_memory_and_write_classification_in_census() {
        let mut w = CensusWindow::default();
        w.record_break(0x9146_291b_38ea_9ce1, Protection::NoInfo, Some((BufferMemoryKind::Default, NoInfoWrite::Written)));
        w.record_break(0x9146_291b_38ea_9ce1, Protection::NoInfo, Some((BufferMemoryKind::Default, NoInfoWrite::Clean)));
        w.record_break(0x9146_291b_38ea_9ce1, Protection::NoInfo, Some((BufferMemoryKind::Upload, NoInfoWrite::Clean)));
        w.record_nonhoist(Protection::NoInfo, Some((BufferMemoryKind::Address, NoInfoWrite::Unknown)));
        w.record_nonhoist(Protection::NoInfo, Some((BufferMemoryKind::Default, NoInfoWrite::Written)));
        w.record_nonhoist(Protection::Protected, None);

        let line = w.format_line(60);
        assert!(line.contains("break_no_info=3"), "{line}");
        assert!(line.contains("nonhoist_protected=1 nonhoist_writable=0 nonhoist_no_info=2"), "{line}");
        assert!(line.contains("no_info_break_mem=default:1/1/0,upload:0/1/0"), "{line}");
        assert!(line.contains("no_info_nonhoist_mem=address:0/0/1,default:1/0/0"), "{line}");
        assert!(BufferMemoryKind::Upload.is_cpu_written());
        assert!(BufferMemoryKind::Readback.is_cpu_written());
        assert!(!BufferMemoryKind::Default.is_cpu_written());
        assert!(!BufferMemoryKind::Placed.is_cpu_written());
        assert!(!BufferMemoryKind::Address.is_cpu_written());
    }

    #[test]
    fn shadow_plan_tracker_verifies_grouped_and_site_dispatches_with_zero_unverified() {
        // Case 1: grouped_grids batch omits Translate(1) and Translate(2), leaving only Dispatch(1), Dispatch(2).
        let grouped_plan = [
            ComputeStep::Translate(0),
            ComputeStep::Barrier,
            ComputeStep::Dispatch(0),
            ComputeStep::Dispatch(1),
            ComputeStep::Dispatch(2),
        ];
        let entry = |dispatch_index, snapshot_before| ShadowPlanEntry {
            dispatch_index,
            snapshot_before,
            resource: 0,
            args_range: (0, 0),
            count_resource: None,
            count_range: None,
            barrier_access_before: None,
            barrier_access_after: None,
        };
        let grouped_entries = vec![entry(1, 0), entry(2, 0)];
        let mut tracker = ShadowPlanTracker::new(grouped_entries);
        let mut events: Vec<(&'static str, usize, ComputeStep)> = Vec::new();
        for &step in &grouped_plan {
            if tracker.has_snapshots(step) {
                tracker.take_snapshots(step, |idx, _| events.push(("snap", idx, step)));
            }
            if tracker.has_verifies(step) {
                tracker.take_verifies(step, |idx, _| events.push(("verify", idx, step)));
            }
        }
        assert_eq!(tracker.unverified(), 0);
        assert_eq!(
            events,
            vec![
                ("snap", 0, ComputeStep::Translate(0)),
                ("snap", 1, ComputeStep::Translate(0)),
                ("verify", 0, ComputeStep::Dispatch(1)),
                ("verify", 1, ComputeStep::Dispatch(2)),
            ]
        );

        // Case 2: TranslateSite (G2) omits standalone Translate(n) for all members.
        let site_plan = [
            ComputeStep::TranslateSite { first: 0, end: 3 },
            ComputeStep::Barrier,
            ComputeStep::Dispatch(0),
            ComputeStep::Dispatch(1),
            ComputeStep::Dispatch(2),
        ];
        let site_entries = vec![entry(0, 0), entry(1, 0), entry(2, 1)];
        let mut tracker = ShadowPlanTracker::new(site_entries);
        events.clear();
        for &step in &site_plan {
            if tracker.has_snapshots(step) {
                tracker.take_snapshots(step, |idx, _| events.push(("snap", idx, step)));
            }
            if tracker.has_verifies(step) {
                tracker.take_verifies(step, |idx, _| events.push(("verify", idx, step)));
            }
        }
        assert_eq!(tracker.unverified(), 0);
        assert_eq!(
            events,
            vec![
                ("snap", 0, ComputeStep::Dispatch(0)),
                ("snap", 1, ComputeStep::Dispatch(0)),
                ("verify", 0, ComputeStep::Dispatch(0)),
                ("snap", 2, ComputeStep::Dispatch(1)),
                ("verify", 1, ComputeStep::Dispatch(1)),
                ("verify", 2, ComputeStep::Dispatch(2)),
            ]
        );

        // Case 3: standalone Translate(1) + Dispatch(1) verifies once at Translate(1), never twice.
        let standalone_plan = [
            ComputeStep::Dispatch(0),
            ComputeStep::Translate(1),
            ComputeStep::Barrier,
            ComputeStep::Dispatch(1),
        ];
        let mut tracker = ShadowPlanTracker::new(vec![entry(1, 0)]);
        events.clear();
        for &step in &standalone_plan {
            if tracker.has_snapshots(step) {
                tracker.take_snapshots(step, |idx, _| events.push(("snap", idx, step)));
            }
            if tracker.has_verifies(step) {
                tracker.take_verifies(step, |idx, _| events.push(("verify", idx, step)));
            }
        }
        assert_eq!(tracker.unverified(), 0);
        assert_eq!(
            events,
            vec![
                ("snap", 0, ComputeStep::Dispatch(0)),
                ("verify", 0, ComputeStep::Translate(1)),
            ]
        );
    }

    #[test]
    fn ab_lever_switches_hoist_mode_and_keeps_tracking_enabled() {
        const CHILD: &str = "VICTORY_E12B_AB_LEVER_TEST";
        match std::env::var(CHILD).ok().as_deref() {
            None => {
                let exe = std::env::current_exe().unwrap();
                for (mode, ab) in [
                    ("switch", Some("VICTORY_METAL_INDIRECT_ACCESS_HOIST:0:1:every=2:warmup=0:start=1")),
                    ("control", Some("VICTORY_METAL_INDIRECT_ACCESS_HOIST:0:0:every=2:warmup=0:start=1")),
                    ("off", None),
                ] {
                    let mut cmd = std::process::Command::new(&exe);
                    cmd.args([
                        "--exact",
                        "backend::metal_barrier_access::tests::ab_lever_switches_hoist_mode_and_keeps_tracking_enabled",
                    ])
                    .env(CHILD, mode)
                    .env_remove("VICTORY_METAL_INDIRECT_ACCESS_HOIST")
                    .env_remove("VICTORY_METAL_BARRIER_ACCESS_CENSUS")
                    .env_remove("VICTORY_AB");
                    if let Some(ab) = ab {
                        cmd.env("VICTORY_AB", ab);
                    }
                    let status = cmd.status().unwrap();
                    assert!(status.success(), "child mode={mode} failed");
                }
            }
            Some("switch") => {
                assert!(tracking_enabled(), "tracking must stay on during side 0");
                assert_eq!(hoist_mode(), HoistMode::Off);
                crate::ab::presented_3d(1, crate::ab::FrameWork::default());
                assert!(tracking_enabled());
                assert_eq!(hoist_mode(), HoistMode::Off);
                crate::ab::presented_3d(2, crate::ab::FrameWork::default());
                assert!(tracking_enabled(), "tracking must stay on during side 1");
                assert_eq!(hoist_mode(), HoistMode::On);
                crate::ab::presented_3d(4, crate::ab::FrameWork::default());
                assert!(tracking_enabled(), "tracking must stay on after switching back to 0");
                assert_eq!(hoist_mode(), HoistMode::Off);
            }
            Some("control") => {
                assert!(tracking_enabled(), "tracking must stay on during 0:0 control");
                assert_eq!(hoist_mode(), HoistMode::Off);
                crate::ab::presented_3d(2, crate::ab::FrameWork::default());
                assert!(tracking_enabled());
                assert_eq!(hoist_mode(), HoistMode::Off);
            }
            Some("off") => {
                assert!(!tracking_enabled(), "tracking must remain off when AB and env are unset");
                assert_eq!(hoist_mode(), HoistMode::Off);
            }
            Some(other) => panic!("unexpected {CHILD}={other}"),
        }
    }

    #[test]
    fn classify_interval_and_plan_propagate_barrier_access_and_count_range() {
        let mut rec = ListRecorder::default();
        rec.record_buffer(BufferBarrierEvent {
            op_index: 0,
            resource: 0xAA00,
            va_range: Some((0x1000, 0x2000)),
            offset: 0,
            size: u64::MAX,
            access_before: BARRIER_ACCESS_COPY_DEST,
            access_after: BARRIER_ACCESS_SHADER_RESOURCE,
            sync_before: 0,
            sync_after: 0,
        });
        rec.record_buffer(BufferBarrierEvent {
            op_index: 1,
            resource: 0xAA00,
            va_range: Some((0x1000, 0x2000)),
            offset: 0,
            size: u64::MAX,
            access_before: BARRIER_ACCESS_SHADER_RESOURCE,
            access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            sync_before: 0,
            sync_after: 0,
        });
        rec.record_buffer(BufferBarrierEvent {
            op_index: 1,
            resource: 0xBB00,
            va_range: Some((0x5000, 0x5100)),
            offset: 0,
            size: 0x100,
            access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            sync_before: 0,
            sync_after: 0,
        });
        let t0 = rec.tag_op(1);
        let t1 = rec.tag_op(3);
        rec.close(1);

        let ranges = [(0x1080u64, 0x108cu64), (0x5010u64, 0x5014u64)];
        let (prot, args_b, count_b) =
            classify_interval_detail(t1.0.log().unwrap(), 1, 3, &ranges);
        assert_eq!(prot, Protection::Protected);
        assert_eq!(
            args_b,
            Some(ProtectingBarrier {
                resource: 0xAA00,
                access_before: BARRIER_ACCESS_SHADER_RESOURCE,
                access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            })
        );
        assert_eq!(
            count_b,
            Some(ProtectingBarrier {
                resource: 0xBB00,
                access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            })
        );

        let ops_is_dispatch = [true, true];
        let info = [
            IndirectHoistInfo { barrier_access: Some(&t0), ranges: None, cpu_written: false, stale: false },
            IndirectHoistInfo { barrier_access: Some(&t1), ranges: Some(&ranges), cpu_written: false, stale: false },
        ];
        let mut grids = [DispatchGrid::Direct, DispatchGrid::Indirect];
        let plan = plan_access_hoist(HoistMode::Shadow, &ops_is_dispatch, &mut grids, &info);
        assert_eq!(plan.shadow.len(), 1);
        let meta = plan.shadow[0].into_slot_meta(0x4e7b_ba07_ffbe_5625, None);
        assert_eq!(meta.resource, 0xAA00);
        assert_eq!((meta.args_start, meta.args_end), (0x1080, 0x108c));
        assert_eq!(meta.count_resource, Some(0xBB00));
        assert_eq!(meta.count_range, Some((0x5010, 0x5014)));
        assert_eq!(meta.barrier_access_before, Some(BARRIER_ACCESS_SHADER_RESOURCE));
        assert_eq!(meta.barrier_access_after, Some(BARRIER_ACCESS_INDIRECT_ARGUMENT));
    }

    #[test]
    fn protecting_barrier_is_the_one_in_force_at_batch_start() {
        let mut rec = ListRecorder::default();
        rec.record_buffer(BufferBarrierEvent {
            op_index: 0,
            resource: 0xAA00,
            va_range: Some((0x1000, 0x2000)),
            offset: 0,
            size: u64::MAX,
            access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            sync_before: 0,
            sync_after: 0,
        });
        // Read-only re-transition of a sub-range after batch start: keeps protection.
        rec.record_buffer(BufferBarrierEvent {
            op_index: 2,
            resource: 0xCC00,
            va_range: Some((0x1000, 0x1004)),
            offset: 0,
            size: 4,
            access_before: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            access_after: BARRIER_ACCESS_SHADER_RESOURCE,
            sync_before: 0,
            sync_after: 0,
        });
        let t1 = rec.tag_op(3);
        rec.close(1);
        let (prot, args_b, _) = classify_interval_detail(t1.0.log().unwrap(), 1, 3, &[(0x1000, 0x100c)]);
        assert_eq!(prot, Protection::Protected);
        assert_eq!(
            args_b,
            Some(ProtectingBarrier {
                resource: 0xAA00,
                access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            })
        );
    }

    #[test]
    fn shadow_mismatch_format_variants_and_64_log_cap() {
        let exact_meta = ShadowSlotMeta {
            head: 0x4e7b_ba07_ffbe_5625,
            resource: 0x1234_0000,
            args_start: 0x2000,
            args_end: 0x200c,
            count_resource: Some(0x5678_0000),
            count_range: Some((0x3000, 0x3004)),
            barrier_access_before: Some(BARRIER_ACCESS_UNORDERED_ACCESS),
            barrier_access_after: Some(BARRIER_ACCESS_INDIRECT_ARGUMENT),
            nearest_writer: Some(NearestWriter::Exact {
                kind: "compute",
                op_index: 3,
                head: 0xdead_beef_0000_0001,
            }),
            snapshot_before: 1,
            dispatch_idx: 5,
        };
        let exact_line = format_shadow_mismatch(42, &exact_meta, 0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);
        assert_eq!(
            exact_line,
            "frame=42 head=4e7bba07ffbe5625 resource=0x12340000 range=0x2000..0x200c \
             count_resource=0x56780000 count_range=0x3000..0x3004 \
             barrier_before=0x10 barrier_after=0x200 \
             snap=0123456789abcdef verify=fedcba9876543210 \
             writer=compute@3:deadbeef00000001 snapshot_before=1 dispatch_idx=5"
        );

        let unknown_meta = ShadowSlotMeta {
            count_resource: None,
            count_range: None,
            nearest_writer: Some(NearestWriter::UnknownInInterval),
            ..exact_meta
        };
        let unknown_line = format_shadow_mismatch(7, &unknown_meta, 1, 2);
        assert!(!unknown_line.contains("count_range="), "{unknown_line}");
        assert!(unknown_line.contains("writer=unknown_in_interval"), "{unknown_line}");
        assert!(unknown_line.contains("snap=0000000000000001 verify=0000000000000002"), "{unknown_line}");

        let none_meta = ShadowSlotMeta {
            resource: 0,
            count_resource: None,
            count_range: None,
            barrier_access_before: None,
            barrier_access_after: None,
            nearest_writer: None,
            ..exact_meta
        };
        let none_line = format_shadow_mismatch(9, &none_meta, 0, 0xff);
        assert!(none_line.contains("barrier_before=none barrier_after=none"), "{none_line}");
        assert!(none_line.contains("writer=none"), "{none_line}");

        // Atomic 64-entry cap: first 64 mismatches pass, 65th+ are suppressed.
        let counter = AtomicU64::new(0);
        let admitted: u64 = (0..100).filter(|_| try_take_mismatch_detail_slot(&counter)).count() as u64;
        assert_eq!(admitted, 64);
    }

    #[test]
    fn hoist_mode_off_has_zero_allocations_and_no_changes() {
        let mut rec = ListRecorder::default();
        rec.record_buffer(BufferBarrierEvent {
            op_index: 0,
            resource: 0xA,
            va_range: Some((0x1000, 0x2000)),
            offset: 0,
            size: u64::MAX,
            access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
            sync_before: 0,
            sync_after: 0,
        });
        let t0 = rec.tag_op(1);
        let t1 = rec.tag_op(2);
        rec.close(1);

        let r_a = [(0x1000u64, 0x100cu64)];
        let ops_is_dispatch = [true, true];
        let info = [
            IndirectHoistInfo { barrier_access: Some(&t0), ranges: None, cpu_written: false, stale: false },
            IndirectHoistInfo { barrier_access: Some(&t1), ranges: Some(&r_a), cpu_written: false, stale: false },
        ];
        let mut grids = [DispatchGrid::Direct, DispatchGrid::Indirect];
        let plan = plan_access_hoist(HoistMode::Off, &ops_is_dispatch, &mut grids, &info);
        assert_eq!(plan.hoisted, 0);
        assert!(plan.shadow.is_empty());
        assert_eq!(plan.shadow.capacity(), 0);
        assert_eq!(grids, [DispatchGrid::Direct, DispatchGrid::Indirect]);
    }
}
