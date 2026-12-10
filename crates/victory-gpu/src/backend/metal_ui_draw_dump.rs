//! E8 Stage 5a: Plane 1 (UI overlay) draw diagnostic dumper.
//!
//! Controlled by two runtime-only switches (both default Off):
//! - `VICTORY_METAL_UI_DRAW_DUMP=<dir>`: output directory, validated via
//!   `victory_core::ensure_outside_repo` (refused with a warning if inside a
//!   VIctory source tree or unwritable).
//! - `VICTORY_METAL_UI_DRAW_DUMP_FRAME=<present_number>`: 1-based `PresentX`
//!   frame number to capture (matching `crate::queue::FRAMES`,
//!   `VICTORY_METAL_PASS_TRACE`, and `VICTORY_METAL_SNAP_EVERY`).
//!
//! Zero hot-path overhead when unset or after the target frame has been
//! captured: [`active`] is a single `Relaxed` atomic byte load.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

use super::metal_render_map::{InputElement, d3d12_input_class};

pub(crate) const SCHEMA_VERSION: u32 = 1;
pub(crate) const MAX_VERTEX_DUMP_BYTES: usize = 4 * 1024 * 1024;
pub(crate) const MAX_INDEX_DUMP_BYTES: usize = 4 * 1024 * 1024;
pub(crate) const MAX_CBV_DUMP_BYTES: usize = 64 * 1024;
pub(crate) const DEFAULT_ROOT_CBV_BYTES: usize = 4 * 1024;
pub(crate) const MAX_TOTAL_DUMP_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_STAGED_DRAWS: usize = 4096;

const STATE_UNREAD: u8 = 0;
const STATE_OFF: u8 = 1;
const STATE_ARMED: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(STATE_UNREAD);
static TARGET_FRAME: AtomicU64 = AtomicU64::new(0);
static CONFIG: OnceLock<Option<DumpConfig>> = OnceLock::new();
static CAPTURE: OnceLock<Mutex<CaptureState>> = OnceLock::new();

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DumpConfig {
    pub(crate) dir: PathBuf,
    pub(crate) target_frame: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaneIdentity {
    pub(crate) resource_key: usize,
    pub(crate) guest_address: u64,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) dxgi_format: u32,
}

impl PlaneIdentity {
    pub(crate) fn matches_target(&self, target: &TargetInfo) -> bool {
        target.resource_key == self.resource_key
            || (self.guest_address != 0 && target.guest_address == self.guest_address)
    }

    pub(crate) fn matches_shape(&self, target: &TargetInfo) -> bool {
        self.width != 0
            && self.height != 0
            && target.width == self.width
            && target.height == self.height
            && target.dxgi_format == self.dxgi_format
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TargetInfo {
    pub(crate) slot: u32,
    pub(crate) resource_key: usize,
    pub(crate) guest_address: u64,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) dxgi_format: u32,
    pub(crate) level: u16,
    pub(crate) slice: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndirectInfo {
    pub(crate) stride: u64,
    pub(crate) max_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadStatus {
    Ok,
    Capped,
    Partial,
    Empty,
    Unmapped,
    BudgetExceeded,
}

impl ReadStatus {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Capped => "capped",
            Self::Partial => "partial",
            Self::Empty => "empty",
            Self::Unmapped => "unmapped",
            Self::BudgetExceeded => "budget_exceeded",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VertexBufferDump {
    pub(crate) slot: u32,
    pub(crate) guest_address: u64,
    pub(crate) size_bytes: u32,
    pub(crate) stride_bytes: u32,
    pub(crate) slot_class: &'static str,
    pub(crate) dump_offset_bytes: u64,
    pub(crate) requested_bytes: usize,
    pub(crate) read_bytes: usize,
    pub(crate) status: ReadStatus,
    pub(crate) file: Option<String>,
    pub(crate) data: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IndexBufferDump {
    pub(crate) guest_address: u64,
    pub(crate) size_bytes: u32,
    pub(crate) dxgi_format: u32,
    pub(crate) format_name: &'static str,
    pub(crate) element_bytes: u32,
    pub(crate) dump_offset_bytes: u64,
    pub(crate) requested_bytes: usize,
    pub(crate) read_bytes: usize,
    pub(crate) status: ReadStatus,
    pub(crate) file: Option<String>,
    pub(crate) data: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CbvDump {
    pub(crate) stage: &'static str,
    pub(crate) binding_kind: &'static str,
    pub(crate) root_slot: u16,
    pub(crate) register_space: u32,
    pub(crate) register_index: u32,
    pub(crate) table_offset_dwords: Option<u32>,
    pub(crate) guest_address: u64,
    pub(crate) declared_size_bytes: Option<u32>,
    pub(crate) requested_bytes: usize,
    pub(crate) read_bytes: usize,
    pub(crate) status: ReadStatus,
    pub(crate) file: Option<String>,
    pub(crate) data: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DrawDump {
    pub(crate) vs_hash: String,
    pub(crate) ps_hash: Option<String>,
    pub(crate) primary_stage: &'static str,
    pub(crate) d3d_topology: u32,
    pub(crate) draw_kind: &'static str,
    pub(crate) vertex_count: u64,
    pub(crate) index_count: u64,
    pub(crate) instance_count: u32,
    pub(crate) start_vertex: u64,
    pub(crate) start_index: u32,
    pub(crate) start_instance: u32,
    pub(crate) base_vertex_location: i32,
    pub(crate) mesh_grid: Option<[u64; 3]>,
    pub(crate) indirect: Option<IndirectInfo>,
    pub(crate) viewport: Option<[f64; 6]>,
    pub(crate) scissor: Option<[u64; 4]>,
    pub(crate) targets: Vec<TargetInfo>,
    pub(crate) input_layout: Vec<InputElement>,
    pub(crate) vertex_buffers: Vec<VertexBufferDump>,
    pub(crate) index_buffer: Option<IndexBufferDump>,
    pub(crate) cbvs: Vec<CbvDump>,
}

#[derive(Default)]
struct CaptureState {
    known_plane1: Vec<PlaneIdentity>,
    staged: Vec<DrawDump>,
    staged_bytes: usize,
    dropped_draws: usize,
}

impl CaptureState {
    fn note_plane1(&mut self, id: PlaneIdentity) {
        if !self.known_plane1.iter().any(|existing| {
            existing.resource_key == id.resource_key && existing.guest_address == id.guest_address
        }) {
            self.known_plane1.push(id);
        }
    }

    fn stage_draw(&mut self, draw: DrawDump) {
        if self.staged.len() >= MAX_STAGED_DRAWS {
            self.dropped_draws += 1;
            return;
        }
        let bytes = draw.binary_bytes();
        self.staged_bytes = self.staged_bytes.saturating_add(bytes);
        self.staged.push(draw);
    }

    /// Evict staged draws targeting a Plane 1 buffer that was just presented on a
    /// pre-target frame (`frame < target`), keeping only the latest unpresented pass
    /// per Plane 1 swapchain buffer and refunding their staged byte budget.
    fn evict_presented_plane1(&mut self, presented: PlaneIdentity) {
        if self.staged.is_empty() {
            return;
        }
        let mut kept_bytes = 0usize;
        self.staged.retain(|d| {
            let keep = !d.targets.iter().any(|t| presented.matches_target(t));
            if keep {
                kept_bytes = kept_bytes.saturating_add(d.binary_bytes());
            }
            keep
        });
        self.staged_bytes = kept_bytes;
    }

    fn is_candidate(&self, targets: &[TargetInfo]) -> bool {
        if targets.is_empty() {
            return false;
        }
        if self.known_plane1.is_empty() {
            return true;
        }
        targets.iter().any(|t| {
            self.known_plane1
                .iter()
                .any(|p| p.matches_target(t) || p.matches_shape(t))
        })
    }
}

/// Parse `VICTORY_METAL_UI_DRAW_DUMP` and `VICTORY_METAL_UI_DRAW_DUMP_FRAME`
/// without touching the filesystem (pure validation + outside-repo policy).
pub(crate) fn parse_config(
    dir_val: Option<&str>,
    frame_val: Option<&str>,
) -> Result<Option<DumpConfig>, String> {
    let dir_raw = dir_val.map(str::trim).filter(|s| !s.is_empty());
    let frame_raw = frame_val.map(str::trim).filter(|s| !s.is_empty() && *s != "0");

    match (dir_raw, frame_raw) {
        (None, None) => Ok(None),
        (Some(_), None) => Err(
            "VICTORY_METAL_UI_DRAW_DUMP requires VICTORY_METAL_UI_DRAW_DUMP_FRAME=<present_number> (>= 1)"
                .to_owned(),
        ),
        (None, Some(_)) => Err(
            "VICTORY_METAL_UI_DRAW_DUMP_FRAME requires VICTORY_METAL_UI_DRAW_DUMP=<dir>".to_owned(),
        ),
        (Some(dir_str), Some(frame_str)) => {
            let target_frame = frame_str.parse::<u64>().map_err(|_| {
                format!(
                    "VICTORY_METAL_UI_DRAW_DUMP_FRAME must be a positive 1-based present number, got {frame_str:?}"
                )
            })?;
            if target_frame == 0 {
                return Ok(None);
            }
            let dir = PathBuf::from(dir_str);
            super::out_policy::ensure_outside_repo(&dir)
                .map_err(|e| format!("VICTORY_METAL_UI_DRAW_DUMP: {e}"))?;
            Ok(Some(DumpConfig { dir, target_frame }))
        }
    }
}

/// Verify `dir` can be created and written to.
pub(crate) fn verify_writable_dir(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let probe = dir.join(format!(".vm_ui_draw_dump_probe_{}", std::process::id()));
    std::fs::write(&probe, b"ok")
        .map_err(|e| format!("directory {} is not writable: {e}", dir.display()))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

/// Full resolution: parse switches, enforce outside-repo policy, and verify writability.
pub(crate) fn resolve_config(
    dir_val: Option<&str>,
    frame_val: Option<&str>,
) -> Result<Option<DumpConfig>, String> {
    let Some(cfg) = parse_config(dir_val, frame_val)? else {
        return Ok(None);
    };
    verify_writable_dir(&cfg.dir)?;
    Ok(Some(cfg))
}

#[cold]
#[inline(never)]
fn init_state() -> bool {
    let cfg = CONFIG.get_or_init(|| {
        let dir = victory_flags::flag_var!("VICTORY_METAL_UI_DRAW_DUMP");
        let frame = victory_flags::flag_var!("VICTORY_METAL_UI_DRAW_DUMP_FRAME");
        match resolve_config(dir.as_deref(), frame.as_deref()) {
            Ok(Some(c)) => {
                tracing::info!(
                    target_frame = c.target_frame,
                    dir = %c.dir.display(),
                    "[vm-ui-draw-dump] armed Plane 1 UI draw dumper (1-based PresentX frame)"
                );
                Some(c)
            }
            Ok(None) => None,
            Err(err) => {
                tracing::warn!(%err, "[vm-ui-draw-dump] disabled");
                None
            }
        }
    });
    if let Some(c) = cfg {
        TARGET_FRAME.store(c.target_frame, Ordering::Relaxed);
        let _ = STATE.compare_exchange(STATE_UNREAD, STATE_ARMED, Ordering::Relaxed, Ordering::Relaxed);
        true
    } else {
        let _ = STATE.compare_exchange(STATE_UNREAD, STATE_OFF, Ordering::Relaxed, Ordering::Relaxed);
        false
    }
}

/// Fast-path check: single `Relaxed` atomic load once initialized.
#[inline]
pub(crate) fn active() -> bool {
    match STATE.load(Ordering::Relaxed) {
        STATE_OFF => false,
        STATE_ARMED => true,
        _ => init_state(),
    }
}

/// Whether `title_frame` (1-based) falls in the staging window `[target - 2 ..= target]`.
/// Recording 2 frames early captures titles whose render thread records D3D12 command
/// lists 1-2 frames ahead into a paired double/triple-buffered Plane 1 swapchain target.
#[inline]
pub(crate) fn frame_in_capture_window(title_frame: u64, target_frame: u64) -> bool {
    target_frame != 0
        && title_frame >= target_frame.saturating_sub(2)
        && title_frame <= target_frame
}

/// Whether draw recording should capture candidates for `title_frame` (1-based).
#[inline]
pub(crate) fn wants_frame(title_frame: u64) -> bool {
    active() && frame_in_capture_window(title_frame, TARGET_FRAME.load(Ordering::Relaxed))
}

fn capture_lock() -> &'static Mutex<CaptureState> {
    CAPTURE.get_or_init(|| Mutex::new(CaptureState::default()))
}

/// Check whether `targets` could belong to Plane 1 on the target frame.
pub(crate) fn is_plane1_candidate(targets: &[TargetInfo]) -> bool {
    let guard = capture_lock().lock().unwrap_or_else(|e| e.into_inner());
    guard.is_candidate(targets)
}

/// Remaining byte budget for staging binary buffers on the target frame.
pub(crate) fn remaining_budget() -> usize {
    let guard = capture_lock().lock().unwrap_or_else(|e| e.into_inner());
    MAX_TOTAL_DUMP_BYTES.saturating_sub(guard.staged_bytes)
}

/// Stage one candidate draw recorded in the target capture window.
pub(crate) fn stage_draw(draw: DrawDump) {
    let mut guard = capture_lock().lock().unwrap_or_else(|e| e.into_inner());
    guard.stage_draw(draw);
}

/// Called from `PresentX` on the title thread after `frame` is assigned (1-based).
/// Tracks Plane 1 identities and evicts already-presented Plane 1 draws on frames
/// `< target_frame`, and flushes + disarms on `frame >= target_frame`.
pub(crate) fn on_present(
    frame: u64,
    plane0: Option<PlaneIdentity>,
    plane1: Option<PlaneIdentity>,
) {
    if !active() {
        return;
    }
    let target = TARGET_FRAME.load(Ordering::Relaxed);
    if target == 0 {
        return;
    }
    if frame < target {
        if let Some(p1) = plane1 {
            let mut guard = capture_lock().lock().unwrap_or_else(|e| e.into_inner());
            guard.note_plane1(p1);
            guard.evict_presented_plane1(p1);
        }
        return;
    }

    // Disarm immediately so subsequent frames have zero overhead.
    STATE.store(STATE_OFF, Ordering::Relaxed);
    TARGET_FRAME.store(0, Ordering::Relaxed);

    let Some(cfg) = CONFIG.get().and_then(Option::as_ref) else {
        return;
    };

    let (staged, dropped) = {
        let mut guard = capture_lock().lock().unwrap_or_else(|e| e.into_inner());
        (std::mem::take(&mut guard.staged), guard.dropped_draws)
    };

    let matched = filter_draws_for_plane1(staged, plane1);
    let note = if plane1.is_none() {
        Some("PresentX on target frame had no Plane 1")
    } else {
        None
    };

    match write_dump(&cfg.dir, frame, plane0, plane1, matched, dropped, note) {
        Ok(summary) => {
            if plane1.is_none() {
                tracing::warn!(
                    frame,
                    dir = %cfg.dir.display(),
                    "[vm-ui-draw-dump] PresentX on target frame had no Plane 1; wrote empty manifest"
                );
            } else {
                tracing::info!(
                    frame,
                    draws = summary.draw_count,
                    binary_bytes = summary.total_binary_bytes,
                    dropped_draws = dropped,
                    dir = %cfg.dir.display(),
                    "[vm-ui-draw-dump] captured Plane 1 UI draws"
                );
            }
        }
        Err(err) => {
            tracing::warn!(
                frame,
                dir = %cfg.dir.display(),
                %err,
                "[vm-ui-draw-dump] failed to write dump"
            );
        }
    }
}

pub(crate) fn filter_draws_for_plane1(
    staged: Vec<DrawDump>,
    plane1: Option<PlaneIdentity>,
) -> Vec<DrawDump> {
    let Some(p1) = plane1 else {
        return Vec::new();
    };
    staged
        .into_iter()
        .filter(|d| d.targets.iter().any(|t| p1.matches_target(t)))
        .collect()
}

/// Human-readable D3D12 primitive topology name.
pub(crate) fn topology_name(topology: u32) -> &'static str {
    match topology {
        0 => "undefined",
        1 => "point_list",
        2 => "line_list",
        3 => "line_strip",
        4 => "triangle_list",
        5 => "triangle_strip",
        6 => "triangle_fan",
        10 => "line_list_adj",
        11 => "line_strip_adj",
        12 => "triangle_list_adj",
        13 => "triangle_strip_adj",
        // Console topologies, numbered as `crate::primitive::ListExpansion::from_topology`.
        17 => "rectangles",
        18 => "line_loop",
        19 => "quad_list",
        20 => "quad_strip",
        33..=64 => "patch_list",
        _ => "unknown",
    }
}

pub(crate) fn slot_class_name(slot_class: i32) -> &'static str {
    match slot_class {
        d3d12_input_class::PER_VERTEX_DATA => "per_vertex",
        d3d12_input_class::PER_INSTANCE_DATA => "per_instance",
        _ => "unknown",
    }
}

pub(crate) fn index_format_info(dxgi_format: u32) -> (&'static str, u32) {
    match dxgi_format {
        57 => ("R16_UINT", 2),
        42 => ("R32_UINT", 4),
        0 => ("UNKNOWN", 4),
        _ => ("OTHER", 4),
    }
}

/// Safe memory read helper: reads up to `len` bytes from `address` using `read_chunk`.
/// If a full read fails (e.g. buffer straddles an unmapped tail page), falls back to
/// reading 4 KiB pages until the first unreadable page, never panicking.
pub(crate) fn read_bounded_bytes(
    address: u64,
    requested_len: usize,
    cap: usize,
    budget: usize,
    mut read_fn: impl FnMut(u64, &mut [u8]) -> bool,
) -> (Vec<u8>, ReadStatus) {
    if requested_len == 0 {
        return (Vec::new(), ReadStatus::Empty);
    }
    if address == 0 {
        return (Vec::new(), ReadStatus::Unmapped);
    }
    if budget == 0 {
        return (Vec::new(), ReadStatus::BudgetExceeded);
    }
    let effective_cap = cap.min(budget);
    let to_read = requested_len.min(effective_cap);
    let capped = requested_len > effective_cap;
    let mut buf = vec![0u8; to_read];
    if read_fn(address, &mut buf) {
        let status = if capped {
            if cap <= budget {
                ReadStatus::Capped
            } else {
                ReadStatus::BudgetExceeded
            }
        } else {
            ReadStatus::Ok
        };
        return (buf, status);
    }

    // Fallback: read page-by-page (up to 4 KiB chunks aligned to page boundaries)
    // so a buffer whose tail extends past a committed page still captures its valid prefix.
    const PAGE: usize = 4096;
    let mut got = 0usize;
    while got < to_read {
        let Some(cur_addr) = address.checked_add(got as u64) else {
            break;
        };
        let to_page_end = PAGE - (cur_addr as usize & (PAGE - 1));
        let step = (to_read - got).min(to_page_end);
        if !read_fn(cur_addr, &mut buf[got..got + step]) {
            break;
        }
        got += step;
    }
    buf.truncate(got);
    let status = if got == 0 {
        ReadStatus::Unmapped
    } else {
        ReadStatus::Partial
    };
    (buf, status)
}

/// Scan an already-read index buffer slice to determine `(min_index, max_index)`
/// so oversized vertex buffers can be sliced around the actually referenced range.
pub(crate) fn index_min_max(bytes: &[u8], element_bytes: u32) -> Option<(u32, u32)> {
    let mut min_v = u32::MAX;
    let mut max_v = 0u32;
    let mut any = false;
    if element_bytes == 2 {
        for chunk in bytes.chunks_exact(2) {
            let v = u32::from(u16::from_le_bytes([chunk[0], chunk[1]]));
            if v == 0xffff {
                continue; // strip restart
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            any = true;
        }
    } else {
        for chunk in bytes.chunks_exact(4) {
            let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if v == u32::MAX {
                continue; // strip restart
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            any = true;
        }
    }
    any.then_some((min_v, max_v))
}

/// Compute `(dump_offset_bytes, requested_bytes)` for a bound vertex buffer.
/// Small buffers (`<= MAX_VERTEX_DUMP_BYTES`) are dumped in full from offset 0.
/// Large ring buffers (`> MAX_VERTEX_DUMP_BYTES`) are sliced around the drawn range.
#[allow(clippy::too_many_arguments)]
pub(crate) fn vertex_dump_range(
    view_size: u32,
    stride: u32,
    is_instance: bool,
    step_rate: u32,
    start_vertex: u64,
    vertex_count: u64,
    start_instance: u32,
    instance_count: u32,
    base_vertex: i32,
    indexed_bounds: Option<(u32, u32)>,
) -> (u64, usize) {
    let total = view_size as usize;
    if total == 0 {
        return (0, 0);
    }
    if total <= MAX_VERTEX_DUMP_BYTES || stride == 0 {
        return (0, total);
    }
    let stride_u64 = u64::from(stride);
    let (first_elem, elem_count) = if is_instance {
        let div = u64::from(step_rate.max(1));
        let first = u64::from(start_instance) / div;
        let count = u64::from(instance_count).div_ceil(div).max(1);
        (first, count)
    } else if let Some((min_idx, max_idx)) = indexed_bounds {
        let first = (i64::from(min_idx) + i64::from(base_vertex)).max(0) as u64;
        let last = (i64::from(max_idx) + i64::from(base_vertex)).max(first as i64) as u64;
        (first, last.saturating_sub(first).saturating_add(1))
    } else if vertex_count > 0 {
        (start_vertex, vertex_count)
    } else {
        (i64::from(base_vertex).max(0) as u64, 0)
    };

    let offset = first_elem.saturating_mul(stride_u64).min(u64::from(view_size));
    let avail = u64::from(view_size).saturating_sub(offset);
    let wanted = if elem_count > 0 {
        elem_count.saturating_mul(stride_u64).min(avail)
    } else {
        avail
    };
    (offset, wanted.min(usize::MAX as u64) as usize)
}

impl DrawDump {
    pub(crate) fn binary_bytes(&self) -> usize {
        let vb: usize = self.vertex_buffers.iter().map(|v| v.data.len()).sum();
        let ib = self.index_buffer.as_ref().map_or(0, |i| i.data.len());
        let cbv: usize = self.cbvs.iter().map(|c| c.data.len()).sum();
        vb + ib + cbv
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DumpSummary {
    pub(crate) draw_count: usize,
    pub(crate) total_binary_bytes: usize,
}

/// Write `manifest.json` and per-draw `.bin` slices into `dir`.
pub(crate) fn write_dump(
    dir: &Path,
    frame: u64,
    plane0: Option<PlaneIdentity>,
    plane1: Option<PlaneIdentity>,
    mut draws: Vec<DrawDump>,
    dropped_draws: usize,
    note: Option<&str>,
) -> Result<DumpSummary, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;

    let mut total_binary_bytes = 0usize;
    for (draw_idx, draw) in draws.iter_mut().enumerate() {
        for vb in &mut draw.vertex_buffers {
            if !vb.data.is_empty() {
                let filename = format!("draw_{draw_idx:03}_vb{}.bin", vb.slot);
                std::fs::write(dir.join(&filename), &vb.data)
                    .map_err(|e| format!("write {filename}: {e}"))?;
                total_binary_bytes += vb.data.len();
                vb.file = Some(filename);
            }
        }
        if let Some(ib) = &mut draw.index_buffer
            && !ib.data.is_empty()
        {
            let filename = format!("draw_{draw_idx:03}_ib.bin");
            std::fs::write(dir.join(&filename), &ib.data)
                .map_err(|e| format!("write {filename}: {e}"))?;
            total_binary_bytes += ib.data.len();
            ib.file = Some(filename);
        }
        let mut used_names: HashSet<String> = HashSet::new();
        for (cbv_idx, cbv) in draw.cbvs.iter_mut().enumerate() {
            if !cbv.data.is_empty() {
                let base = format!("draw_{draw_idx:03}_{}_b{}.bin", cbv.stage, cbv.register_index);
                let filename = if used_names.insert(base.clone()) {
                    base
                } else {
                    let alt = format!(
                        "draw_{draw_idx:03}_{}_b{}_s{}_i{cbv_idx}.bin",
                        cbv.stage, cbv.register_index, cbv.register_space
                    );
                    used_names.insert(alt.clone());
                    alt
                };
                std::fs::write(dir.join(&filename), &cbv.data)
                    .map_err(|e| format!("write {filename}: {e}"))?;
                total_binary_bytes += cbv.data.len();
                cbv.file = Some(filename);
            }
        }
    }

    let manifest = serialize_manifest(
        frame,
        plane0,
        plane1,
        &draws,
        total_binary_bytes,
        dropped_draws,
        note,
    );
    let manifest_path = dir.join("manifest.json");
    std::fs::write(&manifest_path, manifest.as_bytes())
        .map_err(|e| format!("write {}: {e}", manifest_path.display()))?;

    Ok(DumpSummary {
        draw_count: draws.len(),
        total_binary_bytes,
    })
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_str(out, v),
        None => out.push_str("null"),
    }
}

fn push_plane_json(out: &mut String, plane: Option<PlaneIdentity>) {
    match plane {
        None => out.push_str("null"),
        Some(p) => {
            let _ = write!(
                out,
                "{{\"resource_key\":\"{:#x}\",\"guest_address\":\"{:#x}\",\"width\":{},\"height\":{},\"dxgi_format\":{}}}",
                p.resource_key, p.guest_address, p.width, p.height, p.dxgi_format
            );
        }
    }
}

fn push_f64_json(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

pub(crate) fn serialize_manifest(
    frame: u64,
    plane0: Option<PlaneIdentity>,
    plane1: Option<PlaneIdentity>,
    draws: &[DrawDump],
    total_binary_bytes: usize,
    dropped_draws: usize,
    note: Option<&str>,
) -> String {
    let mut out = String::with_capacity(4096 + draws.len() * 1024);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {SCHEMA_VERSION},");
    let _ = writeln!(out, "  \"frame\": {frame},");
    out.push_str("  \"plane0\": ");
    push_plane_json(&mut out, plane0);
    out.push_str(",\n  \"plane1\": ");
    push_plane_json(&mut out, plane1);
    let _ = writeln!(out, ",\n  \"draw_count\": {},", draws.len());
    let _ = writeln!(out, "  \"total_binary_bytes\": {total_binary_bytes},");
    let _ = writeln!(out, "  \"dropped_draws\": {dropped_draws},");
    out.push_str("  \"note\": ");
    push_opt_str(&mut out, note);
    out.push_str(",\n  \"draws\": [");

    for (idx, d) in draws.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n    {\n");
        let _ = writeln!(out, "      \"draw_index\": {idx},");
        out.push_str("      \"vs_hash\": ");
        push_json_str(&mut out, &d.vs_hash);
        out.push_str(",\n      \"ps_hash\": ");
        push_opt_str(&mut out, d.ps_hash.as_deref());
        out.push_str(",\n      \"primary_stage\": ");
        push_json_str(&mut out, d.primary_stage);
        let _ = writeln!(out, ",\n      \"d3d_topology\": {},", d.d3d_topology);
        out.push_str("      \"topology\": ");
        push_json_str(&mut out, topology_name(d.d3d_topology));
        out.push_str(",\n      \"draw_kind\": ");
        push_json_str(&mut out, d.draw_kind);
        let _ = writeln!(out, ",\n      \"vertex_count\": {},", d.vertex_count);
        let _ = writeln!(out, "      \"index_count\": {},", d.index_count);
        let _ = writeln!(out, "      \"instance_count\": {},", d.instance_count);
        let _ = writeln!(out, "      \"start_vertex\": {},", d.start_vertex);
        let _ = writeln!(out, "      \"start_index\": {},", d.start_index);
        let _ = writeln!(out, "      \"start_instance\": {},", d.start_instance);
        let _ = writeln!(
            out,
            "      \"base_vertex_location\": {},",
            d.base_vertex_location
        );
        match d.mesh_grid {
            Some([x, y, z]) => {
                let _ = writeln!(out, "      \"mesh_grid\": [{x}, {y}, {z}],");
            }
            None => out.push_str("      \"mesh_grid\": null,\n"),
        }
        match d.indirect {
            Some(ind) => {
                let _ = writeln!(
                    out,
                    "      \"indirect\": {{\"stride\": {}, \"max_count\": {}}},",
                    ind.stride, ind.max_count
                );
            }
            None => out.push_str("      \"indirect\": null,\n"),
        }
        out.push_str("      \"viewport\": ");
        match d.viewport {
            Some(vp) => {
                out.push('[');
                for (i, v) in vp.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    push_f64_json(&mut out, *v);
                }
                out.push_str("],\n");
            }
            None => out.push_str("null,\n"),
        }
        match d.scissor {
            Some([x, y, w, h]) => {
                let _ = writeln!(out, "      \"scissor\": [{x}, {y}, {w}, {h}],");
            }
            None => out.push_str("      \"scissor\": null,\n"),
        }

        // targets
        out.push_str("      \"targets\": [");
        for (ti, t) in d.targets.iter().enumerate() {
            if ti > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "\n        {{\"slot\": {}, \"resource_key\": \"{:#x}\", \"guest_address\": \"{:#x}\", \"width\": {}, \"height\": {}, \"dxgi_format\": {}, \"level\": {}, \"slice\": {}}}",
                t.slot, t.resource_key, t.guest_address, t.width, t.height, t.dxgi_format, t.level, t.slice
            );
        }
        if !d.targets.is_empty() {
            out.push_str("\n      ");
        }
        out.push_str("],\n");

        // input_layout
        out.push_str("      \"input_layout\": [");
        for (ei, e) in d.input_layout.iter().enumerate() {
            if ei > 0 {
                out.push(',');
            }
            out.push_str("\n        {\"semantic_name\": ");
            push_json_str(&mut out, &e.semantic_name);
            let _ = write!(
                out,
                ", \"semantic_index\": {}, \"format\": {}, \"input_slot\": {}, \"aligned_byte_offset\": {}, \"input_slot_class\": ",
                e.semantic_index, e.format, e.input_slot, e.aligned_byte_offset
            );
            push_json_str(&mut out, slot_class_name(e.slot_class));
            let _ = write!(
                out,
                ", \"input_slot_class_raw\": {}, \"instance_data_step_rate\": {}}}",
                e.slot_class, e.instance_step_rate
            );
        }
        if !d.input_layout.is_empty() {
            out.push_str("\n      ");
        }
        out.push_str("],\n");

        // vertex_buffers
        out.push_str("      \"vertex_buffers\": [");
        for (vi, vb) in d.vertex_buffers.iter().enumerate() {
            if vi > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "\n        {{\"slot\": {}, \"guest_address\": \"{:#x}\", \"size_bytes\": {}, \"stride_bytes\": {}, \"slot_class\": ",
                vb.slot, vb.guest_address, vb.size_bytes, vb.stride_bytes
            );
            push_json_str(&mut out, vb.slot_class);
            let _ = write!(
                out,
                ", \"dump_offset_bytes\": {}, \"requested_bytes\": {}, \"read_bytes\": {}, \"status\": ",
                vb.dump_offset_bytes, vb.requested_bytes, vb.read_bytes
            );
            push_json_str(&mut out, vb.status.as_str());
            out.push_str(", \"file\": ");
            push_opt_str(&mut out, vb.file.as_deref());
            out.push('}');
        }
        if !d.vertex_buffers.is_empty() {
            out.push_str("\n      ");
        }
        out.push_str("],\n");

        // index_buffer
        out.push_str("      \"index_buffer\": ");
        match &d.index_buffer {
            None => out.push_str("null,\n"),
            Some(ib) => {
                let _ = write!(
                    out,
                    "{{\"guest_address\": \"{:#x}\", \"size_bytes\": {}, \"dxgi_format\": {}, \"format\": ",
                    ib.guest_address, ib.size_bytes, ib.dxgi_format
                );
                push_json_str(&mut out, ib.format_name);
                let _ = write!(
                    out,
                    ", \"element_bytes\": {}, \"dump_offset_bytes\": {}, \"requested_bytes\": {}, \"read_bytes\": {}, \"status\": ",
                    ib.element_bytes, ib.dump_offset_bytes, ib.requested_bytes, ib.read_bytes
                );
                push_json_str(&mut out, ib.status.as_str());
                out.push_str(", \"file\": ");
                push_opt_str(&mut out, ib.file.as_deref());
                out.push_str("},\n");
            }
        }

        // cbvs
        out.push_str("      \"cbvs\": [");
        for (ci, cbv) in d.cbvs.iter().enumerate() {
            if ci > 0 {
                out.push(',');
            }
            out.push_str("\n        {\"stage\": ");
            push_json_str(&mut out, cbv.stage);
            out.push_str(", \"binding_kind\": ");
            push_json_str(&mut out, cbv.binding_kind);
            let _ = write!(
                out,
                ", \"root_slot\": {}, \"register_space\": {}, \"register_index\": {}, \"table_offset_dwords\": ",
                cbv.root_slot, cbv.register_space, cbv.register_index
            );
            match cbv.table_offset_dwords {
                Some(off) => {
                    let _ = write!(out, "{off}");
                }
                None => out.push_str("null"),
            }
            let _ = write!(
                out,
                ", \"guest_address\": \"{:#x}\", \"declared_size_bytes\": ",
                cbv.guest_address
            );
            match cbv.declared_size_bytes {
                Some(sz) => {
                    let _ = write!(out, "{sz}");
                }
                None => out.push_str("null"),
            }
            let _ = write!(
                out,
                ", \"requested_bytes\": {}, \"read_bytes\": {}, \"status\": ",
                cbv.requested_bytes, cbv.read_bytes
            );
            push_json_str(&mut out, cbv.status.as_str());
            out.push_str(", \"file\": ");
            push_opt_str(&mut out, cbv.file.as_deref());
            out.push('}');
        }
        if !d.cbvs.is_empty() {
            out.push_str("\n      ");
        }
        out.push_str("]\n    }");
    }

    if !draws.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn off_by_default_and_switch_parsing() {
        // Both unset -> Off
        assert_eq!(parse_config(None, None), Ok(None));
        assert_eq!(parse_config(Some(""), Some("")), Ok(None));
        assert_eq!(parse_config(Some("  "), Some("0")), Ok(None));

        // Partial switches -> Error (stay Off)
        assert!(parse_config(Some("/tmp/ui-dump"), None).is_err());
        assert!(parse_config(Some("/tmp/ui-dump"), Some("0")).is_err());
        assert!(parse_config(None, Some("160")).is_err());
        assert!(parse_config(Some("/tmp/ui-dump"), Some("abc")).is_err());

        // Valid outside-repo path + positive frame -> Armed
        let tmp = tempfile::tempdir().expect("tempdir outside repo");
        let cfg = resolve_config(Some(tmp.path().to_str().unwrap()), Some("160"))
            .expect("valid config")
            .expect("armed");
        assert_eq!(cfg.dir, tmp.path());
        assert_eq!(cfg.target_frame, 160);
    }

    #[test]
    fn rejects_inside_repo_and_unwritable_paths() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("ui-dump-test");
        let err = parse_config(Some(inside.to_str().unwrap()), Some("10"))
            .expect_err("must reject path inside repo");
        assert!(
            err.contains("inside repo") || err.contains("VICTORY_METAL_UI_DRAW_DUMP"),
            "unexpected error: {err}"
        );

        // Unwritable path: a regular file used as directory
        let tmp = tempfile::tempdir().expect("tempdir");
        let file_path = tmp.path().join("not-a-dir");
        std::fs::write(&file_path, b"x").expect("write file");
        let err = resolve_config(Some(file_path.to_str().unwrap()), Some("10"))
            .expect_err("must reject file as output directory");
        assert!(err.contains("cannot create") || err.contains("not writable"), "{err}");
    }

    #[test]
    fn off_mode_zero_work_and_frame_matching() {
        // Unset env: wants_frame must be false and not panic.
        assert!(!wants_frame(1));
        assert!(!wants_frame(160));

        // Plane 1 candidate & strict filtering logic
        let p1 = PlaneIdentity {
            resource_key: 0x1000,
            guest_address: 0xdead_0000,
            width: 3840,
            height: 2160,
            dxgi_format: 28,
        };
        let p0 = PlaneIdentity {
            resource_key: 0x2000,
            guest_address: 0xbeef_0000,
            width: 1920,
            height: 1080,
            dxgi_format: 24,
        };
        let mut state = CaptureState::default();
        // Before any Plane 1 is known, any non-empty target is a candidate.
        let ui_target = TargetInfo {
            slot: 0,
            resource_key: 0x1000,
            guest_address: 0xdead_0000,
            width: 3840,
            height: 2160,
            dxgi_format: 28,
            level: 0,
            slice: 0,
        };
        let scene_target = TargetInfo {
            slot: 0,
            resource_key: 0x2000,
            guest_address: 0xbeef_0000,
            width: 1920,
            height: 1080,
            dxgi_format: 24,
            level: 0,
            slice: 0,
        };
        assert!(state.is_candidate(std::slice::from_ref(&scene_target)));
        assert!(!state.is_candidate(&[]));

        // Once Plane 1 is noted, scene targets are rejected, while Plane 1 (and another swapchain
        // backbuffer with the same 3840x2160 dxgi28 shape) are accepted.
        state.note_plane1(p1);
        assert!(state.is_candidate(std::slice::from_ref(&ui_target)));
        assert!(!state.is_candidate(std::slice::from_ref(&scene_target)));
        let ui_backbuffer_2 = TargetInfo {
            resource_key: 0x1001,
            guest_address: 0xdead_9000,
            ..ui_target.clone()
        };
        assert!(state.is_candidate(&[ui_backbuffer_2]));
        assert!(!p0.matches_target(&ui_target));
    }

    #[test]
    fn safe_bounded_read_handles_valid_partial_unmapped_and_capped() {
        let mut mem: HashMap<u64, u8> = HashMap::new();
        // Map 1 page at 0x10000..0x11000
        for i in 0..4096u64 {
            mem.insert(0x10000 + i, (i & 0xff) as u8);
        }
        let mut reader = |addr: u64, out: &mut [u8]| -> bool {
            for (i, slot) in out.iter_mut().enumerate() {
                let Some(&b) = mem.get(&(addr + i as u64)) else {
                    return false;
                };
                *slot = b;
            }
            true
        };

        // Full read
        let (bytes, status) = read_bounded_bytes(0x10000, 128, 4096, 8192, &mut reader);
        assert_eq!(status, ReadStatus::Ok);
        assert_eq!(bytes.len(), 128);
        assert_eq!(bytes[17], 17);

        // Capped read
        let (bytes, status) = read_bounded_bytes(0x10000, 1024, 256, 8192, &mut reader);
        assert_eq!(status, ReadStatus::Capped);
        assert_eq!(bytes.len(), 256);

        // Partial read across unmapped tail page
        let (bytes, status) = read_bounded_bytes(0x10800, 4096, 8192, 8192, &mut reader);
        assert_eq!(status, ReadStatus::Partial);
        assert_eq!(bytes.len(), 2048);

        // Unmapped address
        let (bytes, status) = read_bounded_bytes(0x90000, 64, 4096, 8192, &mut reader);
        assert_eq!(status, ReadStatus::Unmapped);
        assert!(bytes.is_empty());

        // Null address / empty request
        let (bytes, status) = read_bounded_bytes(0, 64, 4096, 8192, &mut reader);
        assert_eq!(status, ReadStatus::Unmapped);
        assert!(bytes.is_empty());
        let (bytes, status) = read_bounded_bytes(0x10000, 0, 4096, 8192, &mut reader);
        assert_eq!(status, ReadStatus::Empty);
        assert!(bytes.is_empty());
    }

    #[test]
    fn manifest_and_binary_dump_round_trip() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let p0 = PlaneIdentity {
            resource_key: 0xaaa0,
            guest_address: 0x1000_0000,
            width: 1920,
            height: 1080,
            dxgi_format: 24,
        };
        let p1 = PlaneIdentity {
            resource_key: 0xbbb1,
            guest_address: 0x2000_0000,
            width: 3840,
            height: 2160,
            dxgi_format: 28,
        };

        let vb_vertex_bytes: Vec<u8> = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let vb_instance_bytes: Vec<u8> = [10u32, 20, 30, 40]
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect();
        let ib_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
        let cbv_bytes: Vec<u8> = vec![0xaa; 64];

        let ui_draw = DrawDump {
            vs_hash: "d166c341988178de".to_owned(),
            ps_hash: Some("e370f602fa0db9b2".to_owned()),
            primary_stage: "vertex",
            d3d_topology: 4,
            draw_kind: "draw_indexed",
            vertex_count: 0,
            index_count: 3,
            instance_count: 2,
            start_vertex: 0,
            start_index: 6,
            start_instance: 1,
            base_vertex_location: 4,
            mesh_grid: None,
            indirect: None,
            viewport: Some([0.0, 0.0, 3840.0, 2160.0, 0.0, 1.0]),
            scissor: Some([0, 0, 3840, 2160]),
            targets: vec![TargetInfo {
                slot: 0,
                resource_key: 0xbbb1,
                guest_address: 0x2000_0000,
                width: 3840,
                height: 2160,
                dxgi_format: 28,
                level: 0,
                slice: 0,
            }],
            input_layout: vec![
                InputElement {
                    semantic_name: "POSITION".to_owned(),
                    semantic_index: 0,
                    format: 16, // R32G32_FLOAT
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    slot_class: d3d12_input_class::PER_VERTEX_DATA,
                    instance_step_rate: 0,
                },
                InputElement {
                    semantic_name: "TEXCOORD".to_owned(),
                    semantic_index: 0,
                    format: 2, // R32G32B32A32_FLOAT
                    input_slot: 1,
                    aligned_byte_offset: 0,
                    slot_class: d3d12_input_class::PER_INSTANCE_DATA,
                    instance_step_rate: 1,
                },
            ],
            vertex_buffers: vec![
                VertexBufferDump {
                    slot: 0,
                    guest_address: 0x3000_0000,
                    size_bytes: vb_vertex_bytes.len() as u32,
                    stride_bytes: 8,
                    slot_class: "per_vertex",
                    dump_offset_bytes: 0,
                    requested_bytes: vb_vertex_bytes.len(),
                    read_bytes: vb_vertex_bytes.len(),
                    status: ReadStatus::Ok,
                    file: None,
                    data: vb_vertex_bytes.clone(),
                },
                VertexBufferDump {
                    slot: 1,
                    guest_address: 0x3000_1000,
                    size_bytes: vb_instance_bytes.len() as u32,
                    stride_bytes: 16,
                    slot_class: "per_instance",
                    dump_offset_bytes: 0,
                    requested_bytes: vb_instance_bytes.len(),
                    read_bytes: vb_instance_bytes.len(),
                    status: ReadStatus::Ok,
                    file: None,
                    data: vb_instance_bytes.clone(),
                },
                VertexBufferDump {
                    slot: 2,
                    guest_address: 0x0,
                    size_bytes: 64,
                    stride_bytes: 16,
                    slot_class: "per_vertex",
                    dump_offset_bytes: 0,
                    requested_bytes: 64,
                    read_bytes: 0,
                    status: ReadStatus::Unmapped,
                    file: None,
                    data: Vec::new(),
                },
            ],
            index_buffer: Some(IndexBufferDump {
                guest_address: 0x4000_0000,
                size_bytes: 64,
                dxgi_format: 57,
                format_name: "R16_UINT",
                element_bytes: 2,
                dump_offset_bytes: 12,
                requested_bytes: ib_bytes.len(),
                read_bytes: ib_bytes.len(),
                status: ReadStatus::Ok,
                file: None,
                data: ib_bytes.clone(),
            }),
            cbvs: vec![CbvDump {
                stage: "pixel",
                binding_kind: "table_cbv",
                root_slot: 2,
                register_space: 0,
                register_index: 0,
                table_offset_dwords: Some(8),
                guest_address: 0x5000_0000,
                declared_size_bytes: Some(64),
                requested_bytes: 64,
                read_bytes: 64,
                status: ReadStatus::Ok,
                file: None,
                data: cbv_bytes.clone(),
            }],
        };

        // Also include a Plane 0 draw to verify strict filtering keeps only Plane 1.
        let mut scene_draw = ui_draw.clone();
        scene_draw.targets[0].resource_key = 0xaaa0;
        scene_draw.targets[0].guest_address = 0x1000_0000;
        let filtered = filter_draws_for_plane1(vec![scene_draw, ui_draw], Some(p1));
        assert_eq!(filtered.len(), 1);

        let summary = write_dump(tmp.path(), 160, Some(p0), Some(p1), filtered, 0, None)
            .expect("write dump");
        assert_eq!(summary.draw_count, 1);
        assert_eq!(
            summary.total_binary_bytes,
            vb_vertex_bytes.len() + vb_instance_bytes.len() + ib_bytes.len() + cbv_bytes.len()
        );

        // Verify binary slices round-trip bit-for-bit.
        assert_eq!(std::fs::read(tmp.path().join("draw_000_vb0.bin")).unwrap(), vb_vertex_bytes);
        assert_eq!(std::fs::read(tmp.path().join("draw_000_vb1.bin")).unwrap(), vb_instance_bytes);
        assert!(!tmp.path().join("draw_000_vb2.bin").exists());
        assert_eq!(std::fs::read(tmp.path().join("draw_000_ib.bin")).unwrap(), ib_bytes);
        assert_eq!(std::fs::read(tmp.path().join("draw_000_pixel_b0.bin")).unwrap(), cbv_bytes);

        // Verify manifest JSON contents.
        let manifest = std::fs::read_to_string(tmp.path().join("manifest.json")).unwrap();
        assert!(manifest.contains("\"schema_version\": 1"));
        assert!(manifest.contains("\"frame\": 160"));
        assert!(manifest.contains("\"draw_count\": 1"));
        assert!(manifest.contains("\"vs_hash\": \"d166c341988178de\""));
        assert!(manifest.contains("\"ps_hash\": \"e370f602fa0db9b2\""));
        assert!(manifest.contains("\"topology\": \"triangle_list\""));
        assert!(manifest.contains("\"draw_kind\": \"draw_indexed\""));
        assert!(manifest.contains("\"start_index\": 6"));
        assert!(manifest.contains("\"base_vertex_location\": 4"));
        assert!(manifest.contains("\"start_instance\": 1"));
        assert!(manifest.contains("\"input_slot_class\": \"per_instance\""));
        assert!(manifest.contains("\"status\": \"unmapped\", \"file\": null"));
        assert!(manifest.contains("\"format\": \"R16_UINT\""));
        assert!(manifest.contains("\"file\": \"draw_000_pixel_b0.bin\""));
    }

    #[test]
    fn console_topology_names_follow_list_expansion() {
        use crate::primitive::ListExpansion;
        for (topology, name, expansion) in [
            (6, "triangle_fan", ListExpansion::Fan),
            (18, "line_loop", ListExpansion::Loop),
            (19, "quad_list", ListExpansion::Quads),
            (20, "quad_strip", ListExpansion::QuadStrip),
        ] {
            assert_eq!(topology_name(topology), name);
            assert_eq!(ListExpansion::from_topology(topology), Some(expansion));
        }
    }

    #[test]
    fn vertex_dump_range_slices_large_ring_buffers() {
        // Small buffer -> full dump from 0
        assert_eq!(
            vertex_dump_range(4096, 16, false, 0, 10, 6, 0, 1, 0, None),
            (0, 4096)
        );
        // Oversized ring buffer (16 MiB), indexed draw using indices [100..=105] with base_vertex=50
        let (off, len) = vertex_dump_range(
            16 * 1024 * 1024,
            32,
            false,
            0,
            0,
            0,
            0,
            1,
            50,
            Some((100, 105)),
        );
        assert_eq!(off, 150 * 32);
        assert_eq!(len, 6 * 32);

        // Oversized per-instance buffer with step_rate = 2, start_instance = 4, instance_count = 6
        let (off, len) = vertex_dump_range(
            16 * 1024 * 1024,
            64,
            true,
            2,
            0,
            0,
            4,
            6,
            0,
            None,
        );
        assert_eq!(off, 2 * 64);
        assert_eq!(len, 3 * 64);
    }

    #[test]
    fn double_buffered_render_ahead_captures_paired_plane1_pass() {
        // Capture window covers [target - 2 ..= target] and rejects outside frames.
        assert!(!frame_in_capture_window(6597, 6600));
        assert!(frame_in_capture_window(6598, 6600));
        assert!(frame_in_capture_window(6599, 6600));
        assert!(frame_in_capture_window(6600, 6600));
        assert!(!frame_in_capture_window(6601, 6600));
        assert!(!frame_in_capture_window(1, 0));
        assert!(frame_in_capture_window(1, 1));

        let buf_a = PlaneIdentity {
            resource_key: 0xdb00300,
            guest_address: 0x1_0000_0000,
            width: 3840,
            height: 2160,
            dxgi_format: 28,
        };
        let buf_b = PlaneIdentity {
            resource_key: 0xdb00200,
            guest_address: 0x1_0200_0000,
            width: 3840,
            height: 2160,
            dxgi_format: 28,
        };
        let make_draw = |buf: PlaneIdentity, tag: &str, bytes: usize| DrawDump {
            vs_hash: tag.to_owned(),
            ps_hash: Some("e370f602fa0db9b2".to_owned()),
            primary_stage: "vertex",
            d3d_topology: 4,
            draw_kind: "draw_indexed",
            vertex_count: 0,
            index_count: 6,
            instance_count: 1,
            start_vertex: 0,
            start_index: 0,
            start_instance: 0,
            base_vertex_location: 0,
            mesh_grid: None,
            indirect: None,
            viewport: None,
            scissor: None,
            targets: vec![TargetInfo {
                slot: 0,
                resource_key: buf.resource_key,
                guest_address: buf.guest_address,
                width: buf.width,
                height: buf.height,
                dxgi_format: buf.dxgi_format,
                level: 0,
                slice: 0,
            }],
            input_layout: Vec::new(),
            vertex_buffers: vec![VertexBufferDump {
                slot: 0,
                guest_address: 0x2000,
                size_bytes: bytes as u32,
                stride_bytes: 16,
                slot_class: "per_vertex",
                dump_offset_bytes: 0,
                requested_bytes: bytes,
                read_bytes: bytes,
                status: ReadStatus::Ok,
                file: None,
                data: vec![0xab; bytes],
            }],
            index_buffer: None,
            cbvs: Vec::new(),
        };

        let mut state = CaptureState::default();
        state.note_plane1(buf_a);
        state.note_plane1(buf_b);

        // Frame 6598: render thread records into buf_b, then PresentX(6598) presents buf_a.
        state.stage_draw(make_draw(buf_b, "b_6598", 1024));
        state.evict_presented_plane1(buf_a);
        assert_eq!(state.staged.len(), 1);
        assert_eq!(state.staged_bytes, 1024);

        // Frame 6599: render thread records 25 UI draws into buf_a (1 frame ahead of PresentX(6600)).
        for i in 0..25 {
            state.stage_draw(make_draw(buf_a, &format!("a_6599_{i:02}"), 512));
        }
        // PresentX(6599) presents buf_b -> evicts stale buf_b draw and refunds its 1024 bytes,
        // while keeping all 25 draws recorded for buf_a.
        state.evict_presented_plane1(buf_b);
        assert_eq!(state.staged.len(), 25);
        assert_eq!(state.staged_bytes, 25 * 512);

        // Frame 6600: render thread has already moved on to buf_b before PresentX(6600) presents buf_a.
        for i in 0..25 {
            state.stage_draw(make_draw(buf_b, &format!("b_6600_{i:02}"), 256));
        }
        let matched = filter_draws_for_plane1(std::mem::take(&mut state.staged), Some(buf_a));
        assert_eq!(matched.len(), 25);
        assert_eq!(matched[0].vs_hash, "a_6599_00");
        assert_eq!(matched[24].vs_hash, "a_6599_24");
    }
}
