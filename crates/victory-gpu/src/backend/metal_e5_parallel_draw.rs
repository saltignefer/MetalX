//! W12-311 `VICTORY_METAL_E5_PARALLEL_DRAW` (off by default; `0`/`off`,
//! `shadow`, `1`/`on` [default 4 workers], `2..=8`): lock-free Fork-Join
//! parallel `encode_draw` pre-encode over render passes (`2,000-3,100` draws
//! per frame, including mesh, vertex/indexed, indirect, and rectangle draws).
//!
//! Architecture:
//! 1. **Strictly OFF by default:** when `0`/unset, zero worker threads are
//!    spawned, zero locks/allocs are taken, and behavior is 100% identical.
//! 2. **Persistent low-latency worker pool:** reuses [`ForkJoinPool`] with up
//!    to `DRAW_MAX_WORKERS = 8` total workers (`metal-e5-draw-1..=7` + calling
//!    `metal-submit` thread as worker 0). Clean shutdown via
//!    [`notify_shutdown`] in `metal_shutdown.rs`.
//! 3. **Two-phase lock-free Fork-Join + sub-microsecond prefix sum:**
//!    - **Phase 1 (Parallel, read-only):** workers partition `0..N` draws into
//!      disjoint slices and resolve read-only draw state (`StageDedup` adjacency
//!      equality, `raster_bounds` viewport/scissor math, `RenderStateKey` bit
//!      packing, PSO/depthless variant selection, `RectangleBindings` geometry
//!      draw args, draw parameter packing, and exact byte/table sizing). Any
//!      rare draw requiring mutable fallback marks `PreDrawStatus::Fallback`.
//!    - **Prefix-Sum (Serial on `metal-submit`, O(N) integer ops):** assigns
//!      exact 16-byte aligned staging ring offsets and descriptor table slots
//!      matching serial `push_bytes` + `push_tables` + `StageDedup` byte-for-byte.
//!    - **Phase 2 (Parallel, disjoint ring writes):** workers copy top-level
//!      argument buffers, patch constant windows & descriptor table GPU
//!      addresses, and stage vertex buffers / draw params / rectangle records
//!      into their provably disjoint ring slices with ZERO locks.
//!    - **Serial Join Emission (`0..N` on `metal-submit`):** walks draws in
//!      strict original order, executing any `Fallback` draw sequentially and
//!      emitting redundant-state-filtered `Render` packets identically to serial.
//! 4. **Shadow verification mode (`shadow`):** compares every pre-encoded draw
//!    offset, staged ring byte, table entry, and emitted draw packet bit-for-bit
//!    against serial `encode_draw`, logging `mismatches=N`.
//!
//! `[vm-e5-draw] mode=.. workers=.. passes_forked=.. passes_inline=..
//! draws_parallel=.. draws_fallback=.. mismatches=..`
//! is logged every [`LOG_EVERY`] passes.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use super::metal_e5_parallel_compute::{ForkJoinPool, Mode};

/// Maximum total workers for parallel draw pre-encode (including caller as worker 0).
pub(crate) const DRAW_MAX_WORKERS: usize = 8;

/// Default total workers when `1`/`on`/`true` or `shadow` is set.
pub(crate) const DRAW_DEFAULT_WORKERS: usize = 4;

/// Minimum number of draws in a render pass to fork helpers.
/// Smaller passes stay 100% inline on `metal-submit`.
pub(crate) const MIN_DRAWS_FOR_PARALLEL: usize = 16;

/// Lines of `[vm-e5-draw]`, one per this many render passes.
pub(crate) const LOG_EVERY: u64 = 2048;

/// Parses `VICTORY_METAL_E5_PARALLEL_DRAW`.
///
/// - unset, `0`, `off`, `false`: `Mode::Off`
/// - `shadow`: `Mode::Shadow` (default 4 workers; compares against serial, uses serial)
/// - `1`, `on`, `true`: `Mode::On(4)`
/// - `2..=8` (or higher, capped at `DRAW_MAX_WORKERS`): `Mode::On(n.clamp(2, 8))`
pub(crate) fn parse(value: Option<&str>) -> Mode {
    let Some(raw) = value else {
        return Mode::Off;
    };
    let trimmed = raw.trim().to_ascii_lowercase();
    match trimmed.as_str() {
        "" | "0" | "off" | "false" => Mode::Off,
        "shadow" => Mode::Shadow,
        "1" | "on" | "true" => Mode::On(DRAW_DEFAULT_WORKERS),
        other => match other.parse::<usize>() {
            Ok(0) => Mode::Off,
            Ok(1) => Mode::On(DRAW_DEFAULT_WORKERS),
            Ok(n) => Mode::On(n.clamp(2, DRAW_MAX_WORKERS)),
            Err(_) => Mode::Off,
        },
    }
}

const MODE_UNREAD: u8 = u8::MAX;
const CODE_OFF: u8 = 0;
const CODE_SHADOW: u8 = 1;
static MODE: AtomicU8 = AtomicU8::new(MODE_UNREAD);

#[inline]
fn decode_mode(code: u8) -> Mode {
    match code {
        CODE_OFF => Mode::Off,
        CODE_SHADOW => Mode::Shadow,
        w => Mode::On((w as usize).clamp(2, DRAW_MAX_WORKERS)),
    }
}

#[inline]
fn encode_mode(m: Mode) -> u8 {
    match m {
        Mode::Off => CODE_OFF,
        Mode::Shadow => CODE_SHADOW,
        Mode::On(w) => w.clamp(2, DRAW_MAX_WORKERS) as u8,
    }
}

/// Read once per process; then one relaxed byte load.
#[inline]
pub(crate) fn mode() -> Mode {
    let code = MODE.load(Ordering::Relaxed);
    if code != MODE_UNREAD {
        decode_mode(code)
    } else {
        mode_init()
    }
}

#[cold]
#[inline(never)]
fn mode_init() -> Mode {
    let parsed = parse(std::env::var("VICTORY_METAL_E5_PARALLEL_DRAW").ok().as_deref());
    let code = encode_mode(parsed);
    if MODE.compare_exchange(MODE_UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        && parsed != Mode::Off
    {
        tracing::info!(
            ?parsed,
            workers = workers_for_mode(parsed),
            min_draws = MIN_DRAWS_FOR_PARALLEL,
            "[vm-e5-draw] fork-join parallel draw pre-encode enabled (VICTORY_METAL_E5_PARALLEL_DRAW)"
        );
    }
    parsed
}

#[inline]
pub(crate) const fn workers_for_mode(m: Mode) -> usize {
    match m {
        Mode::Off => 1,
        Mode::Shadow => DRAW_DEFAULT_WORKERS,
        Mode::On(w) => w,
    }
}

/// Total worker count configured for parallel draw pre-encode (`1` when off, `2..=8` when active).
#[inline]
pub(crate) fn workers() -> usize {
    workers_for_mode(mode())
}

/// Returns the process-wide parallel draw Fork-Join pool.
///
/// Shares the unified E5 V2 worker pool ([`super::metal_e5_parallel_compute::global_v2_pool`])
/// so compute and draw pre-encode reuse the exact same warm P-core workers without
/// cross-pool spinner contention between adjacent compute and render passes.
/// MUST only be called when [`enabled`] is true so `OFF` spawns zero threads.
pub(crate) fn global_pool() -> &'static ForkJoinPool {
    super::metal_e5_parallel_compute::global_v2_pool()
}

/// Wakes any parked draw helper threads so they exit promptly on shutdown.
pub(crate) fn notify_shutdown() {
    super::metal_e5_parallel_compute::notify_shutdown();
}

// ---------------------------------------------------------------------------
// Portable, Bit-Exact Parallel Draw Pre-Encode State & Prefix-Sum Allocator
// ---------------------------------------------------------------------------

/// Render stage tag (matches `metal_render::pass_state::RenderStage`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum DrawStage {
    #[default]
    Vertex = 0,
    Mesh = 1,
    Object = 2,
}

/// Resolution status of one draw slot after Phase 1 / Prefix-Sum / Phase 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PreDrawStatus {
    #[default]
    Empty,
    /// Pre-encoded in parallel; ready for deterministic serial emission.
    Ready,
    /// Requires sequential fallback on `metal-submit` (e.g., cold PSO compile,
    /// ring overflow, dynamic texture/depth transition, or dropped draw).
    Fallback,
}

/// Read-only per-draw state resolved in Phase 1 by parallel workers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PreDrawState {
    pub(crate) stage: DrawStage,
    pub(crate) stored: bool,
    pub(crate) pipeline_handle: u64,
    pub(crate) depth_stencil_handle: u64,
    pub(crate) rasterizer_key: [u32; 7],
    pub(crate) viewport: [f64; 6],
    pub(crate) viewport_key: [u64; 6],
    pub(crate) scissor: [u64; 4],
    pub(crate) blend_factor: [f32; 4],
    pub(crate) blend_key: [u32; 4],
    pub(crate) stencil_ref: u8,
}

/// Inline capacity for per-draw staged vertex buffers before spilling to heap.
pub(crate) const INLINE_VBS: usize = 4;

/// Exact staging & binding plan for one draw (Phase 1 -> Prefix-Sum -> Phase 2).
///
/// Uses fixed inline storage for up to [`INLINE_VBS`] staged vertex buffers so
/// steady-state frames perform **ZERO** heap allocations per draw slot.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PreDrawSlot {
    pub(crate) status: PreDrawStatus,
    pub(crate) state: PreDrawState,
    /// Whether this draw is eligible for `StageDedup` (`!is_geometry`).
    pub(crate) dedup_eligible: bool,
    /// True iff `StageDedup::top` for `Primary` hits the immediately preceding draw.
    pub(crate) primary_dedup_hit: bool,
    /// True iff `StageDedup::top` for `Pixel` hits the immediately preceding draw.
    pub(crate) pixel_dedup_hit: bool,
    /// Raw byte length of `primary_top` (`0` if empty).
    pub(crate) primary_len: usize,
    /// Number of descriptor table entries patched into `primary_top`.
    pub(crate) primary_table_count: usize,
    /// Raw byte length of `pixel_top` (`0` if empty).
    pub(crate) pixel_len: usize,
    /// Number of descriptor table entries patched into `pixel_top`.
    pub(crate) pixel_table_count: usize,
    /// Inline staged vertex buffer lengths `(slot_index, len)`.
    pub(crate) vb_lens_inline: [(u8, usize); INLINE_VBS],
    pub(crate) vb_lens_count: u8,
    #[allow(clippy::box_collection)]
    pub(crate) vb_lens_spill: Option<Box<Vec<(u8, usize)>>>,
    /// Rectangle draw staging lengths: `(vertex_table_len, direct_args_len, direct_info_len)`.
    /// `None` when not a rectangle draw or when staging is unavailable.
    pub(crate) rect_lens: Option<(usize, usize, usize)>,
    /// Raw byte length of generated/expanded index buffer (`Some(0)` for an empty
    /// index list, matching serial's unconditional `push_bytes` reservation; `None`
    /// when not a generated/expanded draw).
    pub(crate) generated_index_len: Option<usize>,
    /// Pre-packed 20-byte draw params `[u32; 5]` for direct non-mesh/non-geometry draws.
    /// For `DrawGenerated`, `dp[2]` is filled with `generated_index_off` in prefix-sum.
    pub(crate) draw_params: Option<[u32; 5]>,
    /// Whether `draw_params[2]` should be patched with `generated_index_off`.
    pub(crate) draw_params_needs_gen_off: bool,
    /// IR index type value (`0`, `1`, or `2`) for non-mesh/non-geometry draws.
    pub(crate) index_type_val: Option<u16>,

    // --- Assigned deterministically in serial prefix-sum ---
    /// Assigned byte offset in the staging data ring (`None` if empty or overflow).
    pub(crate) primary_off: Option<u64>,
    /// Whether Phase 2 must actually copy & patch `primary_top` (false on dedup hit).
    pub(crate) primary_stage_here: bool,
    pub(crate) primary_table_base: usize,
    pub(crate) pixel_off: Option<u64>,
    pub(crate) pixel_stage_here: bool,
    pub(crate) pixel_table_base: usize,
    /// Positional staged vertex buffer offsets matching `vb_lens` / `d.staged_vbs` 1:1
    /// (`None` when a VB overflowed the ring so later smaller VBs never misalign).
    pub(crate) vb_offs_inline: [(u8, Option<u64>); INLINE_VBS],
    pub(crate) vb_offs_count: u8,
    #[allow(clippy::box_collection)]
    pub(crate) vb_offs_spill: Option<Box<Vec<(u8, Option<u64>)>>>,
    /// Assigned rectangle staging offsets: `(vertex_table, zero_tlab, Option<(args, info)>)`.
    pub(crate) rect_offs: Option<(u64, u64, Option<(u64, u64)>)>,
    pub(crate) generated_index_off: Option<u32>,
    pub(crate) draw_params_off: Option<u64>,
    pub(crate) index_type_off: Option<u64>,
    /// If `Some((val, offset))`, Phase 2 writes `val.to_le_bytes()` at `offset`.
    pub(crate) index_type_write: Option<(u16, u64)>,
}

impl PreDrawSlot {
    #[inline]
    pub(crate) fn clear_vb_lens(&mut self) {
        self.vb_lens_count = 0;
        if let Some(spill) = &mut self.vb_lens_spill {
            spill.clear();
        }
    }

    #[inline]
    pub(crate) fn push_vb_len(&mut self, bi: u8, len: usize) {
        let idx = self.vb_lens_count as usize;
        if idx < INLINE_VBS {
            self.vb_lens_inline[idx] = (bi, len);
            self.vb_lens_count += 1;
        } else {
            self.vb_lens_spill.get_or_insert_with(|| Box::new(Vec::new())).push((bi, len));
        }
    }

    #[inline]
    pub(crate) fn clear_vb_offs(&mut self) {
        self.vb_offs_count = 0;
        if let Some(spill) = &mut self.vb_offs_spill {
            spill.clear();
        }
    }

    #[inline]
    pub(crate) fn push_vb_off(&mut self, bi: u8, off: Option<u64>) {
        let idx = self.vb_offs_count as usize;
        if idx < INLINE_VBS {
            self.vb_offs_inline[idx] = (bi, off);
            self.vb_offs_count += 1;
        } else {
            self.vb_offs_spill.get_or_insert_with(|| Box::new(Vec::new())).push((bi, off));
        }
    }

    /// Positional iterator matching `d.staged_vbs` 1:1, preserving `None` for any VB
    /// that overflowed the data ring.
    #[inline]
    pub(crate) fn vb_offs_positional_iter(&self) -> impl Iterator<Item = (u8, Option<u64>)> + '_ {
        let head = self.vb_offs_inline[..self.vb_offs_count as usize].iter().copied();
        let tail = self.vb_offs_spill.as_deref().map(Vec::as_slice).unwrap_or(&[]).iter().copied();
        head.chain(tail)
    }

    /// Iterator yielding only staged VBs that fit in the ring (matches `StagedDraw.vb_offs`).
    #[inline]
    pub(crate) fn vb_offs_iter(&self) -> impl Iterator<Item = (u8, u64)> + '_ {
        self.vb_offs_positional_iter().filter_map(|(bi, off)| off.map(|o| (bi, o)))
    }
}

/// Exact mirror of `metal_render.rs`'s `push_bytes` 16-byte aligned ring allocator.
#[inline]
pub(crate) fn reserve_ring_bytes(cursor: &mut usize, limit: usize, len: usize) -> Option<u64> {
    let aligned = cursor.next_multiple_of(16);
    let step = len.max(16);
    if aligned + step > limit {
        return None;
    }
    *cursor = aligned + step;
    Some(aligned as u64)
}

/// Summary of the deterministic prefix-sum offset assignment across `0..N` draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefixSumSummary {
    pub(crate) next_byte: usize,
    pub(crate) next_table: usize,
    pub(crate) ready_draws: u64,
    pub(crate) fallback_draws: u64,
    pub(crate) top_dedup_hits: u64,
    pub(crate) index_type_dedup_hits: u64,
    pub(crate) bytes_saved: u64,
}

/// Deterministic `O(N)` serial prefix-sum that assigns exact, provably disjoint
/// data-ring byte offsets and table-ring slot ranges to `slots[0..N]`, matching
/// serial `StageDedup` + `push_bytes` + `push_tables` byte-for-byte.
///
/// Any draw already marked `PreDrawStatus::Fallback` is skipped here and will
/// run sequentially in its exact original draw order (NOTE: if a pass contains
/// `Fallback` draws interleaved with ring writes, callers that require strict
/// ring-layout identity with serial either defer ring writes after the first
/// fallback OR let the fallback draw reserve its own slice; for draws whose
/// staging is independent, `assign_ring_offsets` tracks exact serial order!).
pub(crate) fn assign_ring_offsets(
    slots: &mut [PreDrawSlot],
    stage_dedup: bool,
    has_data_ring: bool,
    base_byte: usize,
    byte_limit: usize,
    base_table: usize,
    table_limit: usize,
) -> PrefixSumSummary {
    let mut byte_cur = base_byte;
    let mut table_cur = base_table;
    let mut last_primary: Option<u64> = None;
    let mut last_pixel: Option<u64> = None;
    let mut index_types: [Option<u64>; 3] = [None; 3];
    let mut ready_draws = 0u64;
    let mut fallback_draws = 0u64;
    let mut top_dedup_hits = 0u64;
    let mut index_type_dedup_hits = 0u64;
    let mut bytes_saved = 0u64;

    let push = |cur: &mut usize, len: usize| -> Option<u64> {
        if !has_data_ring {
            return None;
        }
        reserve_ring_bytes(cur, byte_limit, len)
    };

    for slot in slots.iter_mut() {
        slot.primary_off = None;
        slot.primary_stage_here = false;
        slot.primary_table_base = 0;
        slot.pixel_off = None;
        slot.pixel_stage_here = false;
        slot.pixel_table_base = 0;
        slot.clear_vb_offs();
        slot.rect_offs = None;
        slot.generated_index_off = None;
        slot.draw_params_off = None;
        slot.index_type_off = None;
        slot.index_type_write = None;

        if slot.status != PreDrawStatus::Ready {
            last_primary = None;
            last_pixel = None;
            fallback_draws += 1;
            continue;
        }

        // 1. Primary top-level argument buffer (exact `StageDedup::top` semantics)
        if !stage_dedup || !slot.dedup_eligible || slot.primary_len == 0 {
            last_primary = None;
            if slot.primary_len > 0
                && let Some(off) = push(&mut byte_cur, slot.primary_len)
            {
                slot.primary_off = Some(off);
                slot.primary_stage_here = true;
                slot.primary_table_base = table_cur;
                let avail = table_limit.saturating_sub(table_cur);
                table_cur += slot.primary_table_count.min(avail);
            }
        } else if slot.primary_dedup_hit
            && let Some(prev_off) = last_primary
        {
            slot.primary_off = Some(prev_off);
            top_dedup_hits += 1;
            bytes_saved += slot.primary_len.max(16).next_multiple_of(16) as u64;
        } else if let Some(off) = push(&mut byte_cur, slot.primary_len) {
            slot.primary_off = Some(off);
            slot.primary_stage_here = true;
            slot.primary_table_base = table_cur;
            let avail = table_limit.saturating_sub(table_cur);
            table_cur += slot.primary_table_count.min(avail);
            last_primary = Some(off);
        } else {
            last_primary = None;
        }

        // 2. Pixel top-level argument buffer (exact `StageDedup::top` semantics)
        if !stage_dedup || !slot.dedup_eligible || slot.pixel_len == 0 {
            last_pixel = None;
            if slot.pixel_len > 0
                && let Some(off) = push(&mut byte_cur, slot.pixel_len)
            {
                slot.pixel_off = Some(off);
                slot.pixel_stage_here = true;
                slot.pixel_table_base = table_cur;
                let avail = table_limit.saturating_sub(table_cur);
                table_cur += slot.pixel_table_count.min(avail);
            }
        } else if slot.pixel_dedup_hit
            && let Some(prev_off) = last_pixel
        {
            slot.pixel_off = Some(prev_off);
            top_dedup_hits += 1;
            bytes_saved += slot.pixel_len.max(16).next_multiple_of(16) as u64;
        } else if let Some(off) = push(&mut byte_cur, slot.pixel_len) {
            slot.pixel_off = Some(off);
            slot.pixel_stage_here = true;
            slot.pixel_table_base = table_cur;
            let avail = table_limit.saturating_sub(table_cur);
            table_cur += slot.pixel_table_count.min(avail);
            last_pixel = Some(off);
        } else {
            last_pixel = None;
        }

        // 3. Staged vertex buffers (positional 1:1 with `vb_lens` / `d.staged_vbs`)
        for k in 0..(slot.vb_lens_count as usize) {
            let (bi, len) = slot.vb_lens_inline[k];
            let off = push(&mut byte_cur, len);
            slot.push_vb_off(bi, off);
        }
        let spill_len = slot.vb_lens_spill.as_deref().map_or(0, Vec::len);
        for idx in 0..spill_len {
            let (bi, len) = slot.vb_lens_spill.as_deref().unwrap()[idx];
            let off = push(&mut byte_cur, len);
            slot.push_vb_off(bi, off);
        }

        // 4. Rectangle bindings (`vertex_table`, `zero_tlab`, optional direct `(args, info)`)
        if let Some((vt_len, args_len, info_len)) = slot.rect_lens
            && let Some(vt_off) = push(&mut byte_cur, vt_len)
            && let Some(zero_off) = push(&mut byte_cur, 16)
        {
            let direct = if args_len > 0 && info_len > 0 {
                push(&mut byte_cur, args_len)
                    .and_then(|a_off| push(&mut byte_cur, info_len).map(|i_off| (a_off, i_off)))
            } else {
                None
            };
            slot.rect_offs = Some((vt_off, zero_off, direct));
        }

        // 5. Generated / expanded index buffer (reserves even when `len == 0`, matching serial `push_bytes`)
        if let Some(len) = slot.generated_index_len {
            slot.generated_index_off = push(&mut byte_cur, len)
                .and_then(|off| u32::try_from(off).ok());
        }

        // 6. Draw params + IR index type (non-mesh, non-geometry)
        if slot.draw_params_needs_gen_off {
            if let Some(gen_off) = slot.generated_index_off {
                if let Some(dp) = &mut slot.draw_params {
                    dp[2] = gen_off;
                }
                slot.draw_params_off = push(&mut byte_cur, 20);
                if let Some(val) = slot.index_type_val {
                    assign_index_type(
                        val,
                        stage_dedup,
                        &mut index_types,
                        &mut |len| push(&mut byte_cur, len),
                        &mut index_type_dedup_hits,
                        slot,
                    );
                }
            }
        } else {
            if slot.draw_params.is_some() {
                slot.draw_params_off = push(&mut byte_cur, 20);
            }
            if let Some(val) = slot.index_type_val {
                assign_index_type(
                    val,
                    stage_dedup,
                    &mut index_types,
                    &mut |len| push(&mut byte_cur, len),
                    &mut index_type_dedup_hits,
                    slot,
                );
            }
        }

        ready_draws += 1;
    }

    bytes_saved += index_type_dedup_hits * 16;

    PrefixSumSummary {
        next_byte: byte_cur,
        next_table: table_cur,
        ready_draws,
        fallback_draws,
        top_dedup_hits,
        index_type_dedup_hits,
        bytes_saved,
    }
}

#[inline]
fn assign_index_type(
    val: u16,
    stage_dedup: bool,
    index_types: &mut [Option<u64>; 3],
    push: &mut impl FnMut(usize) -> Option<u64>,
    dedup_hits: &mut u64,
    slot: &mut PreDrawSlot,
) {
    if stage_dedup && (val as usize) < index_types.len() {
        if let Some(cached) = index_types[val as usize] {
            slot.index_type_off = Some(cached);
            *dedup_hits += 1;
            return;
        }
        if let Some(off) = push(2) {
            index_types[val as usize] = Some(off);
            slot.index_type_off = Some(off);
            slot.index_type_write = Some((val, off));
        }
    } else if let Some(off) = push(2) {
        slot.index_type_off = Some(off);
        slot.index_type_write = Some((val, off));
    }
}

/// Raw sendable pointer wrapper for disjoint ring staging writes in Phase 2.
///
/// # Safety
/// The caller MUST guarantee that `base` remains valid and exclusively owned by
/// the calling thread for the entire duration of the Fork-Join call, and that
/// each draw slot writes ONLY to its own disjoint offset range produced by
/// [`assign_ring_offsets`].
#[derive(Clone, Copy)]
pub(crate) struct DisjointRingPtr<T>(*mut T);

// SAFETY: Synchronized by the ForkJoinPool barrier; each worker writes strictly
// disjoint index ranges computed by `assign_ring_offsets`.
unsafe impl<T> Send for DisjointRingPtr<T> {}
unsafe impl<T> Sync for DisjointRingPtr<T> {}

impl<T> DisjointRingPtr<T> {
    #[inline]
    pub(crate) const fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) const fn ptr(self) -> *mut T {
        self.0
    }
}

/// Portable viewport + scissor clamping math (exact match to `metal_render_map::raster_bounds`).
#[inline]
pub(crate) fn compute_raster_bounds(
    pw: u32,
    ph: u32,
    viewport: Option<[f32; 6]>,
    scissor: Option<[i32; 4]>,
) -> ([f64; 6], [u64; 4]) {
    let vp = viewport.map_or([0.0, 0.0, f64::from(pw), f64::from(ph), 0.0, 1.0], |v| {
        [
            f64::from(v[0]),
            f64::from(v[1]),
            f64::from(v[2]).max(1.0),
            f64::from(v[3]).max(1.0),
            f64::from(v[4]),
            f64::from(v[5]),
        ]
    });
    let sc = scissor.map_or([0, 0, u64::from(pw), u64::from(ph)], |[l, t, r, b]| {
        let x0 = l.clamp(0, pw as i32) as u64;
        let y0 = t.clamp(0, ph as i32) as u64;
        let x1 = r.clamp(x0 as i32, pw as i32) as u64;
        let y1 = b.clamp(y0 as i32, ph as i32) as u64;
        [x0, y0, x1 - x0, y1 - y0]
    });
    (vp, sc)
}

/// Canonical draw command packet emitted after redundant-state filtering
/// (used for bit-exact shadow verification and standalone benchmarking).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) enum EncodedDrawPacket {
    Barrier,
    Pipeline(u64),
    DepthStencil(u64),
    Rasterizer([u32; 7]),
    Viewport([u64; 6]),
    Scissor([u64; 4]),
    BlendFactor([u32; 4]),
    StencilRef(u8),
    BindBuffer {
        stage: u8,
        index: u8,
        handle: u64,
        offset: u64,
    },
    Draw {
        vertex_start: u32,
        vertex_count: u32,
        instance_count: u32,
        base_instance: u32,
    },
    DrawIndexed {
        index_type: u8,
        index_count: u32,
        index_offset: u64,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    },
    DrawMesh {
        grid: [u32; 3],
        mesh_tg: [u32; 3],
    },
    DrawRect {
        vertex_table: u64,
        zero_tlab: u64,
        args_off: u64,
        info_off: u64,
        groups: [u32; 3],
    },
}

/// Portable redundant-state filter mirroring `metal_render::pass_state::RenderPassState`.
pub(crate) struct PortablePassState {
    pipeline: Option<u64>,
    depth_stencil: Option<u64>,
    rasterizer: Option<[u32; 7]>,
    viewport: Option<[u64; 6]>,
    scissor: Option<[u64; 4]>,
    blend_factor: Option<[u32; 4]>,
    stencil_ref: Option<u8>,
    primary_stage: Option<DrawStage>,
    vertex: [Option<(u64, u64)>; 32],
    mesh: [Option<(u64, u64)>; 32],
    object: [Option<(u64, u64)>; 32],
    fragment: [Option<(u64, u64)>; 32],
}

impl Default for PortablePassState {
    fn default() -> Self {
        Self {
            pipeline: None,
            depth_stencil: None,
            rasterizer: None,
            viewport: None,
            scissor: None,
            blend_factor: Some([0.0f32.to_bits(); 4]),
            stencil_ref: Some(0),
            primary_stage: None,
            vertex: [None; 32],
            mesh: [None; 32],
            object: [None; 32],
            fragment: [None; 32],
        }
    }
}

impl PortablePassState {
    #[inline]
    pub(crate) fn begin_draw(&mut self, stage: DrawStage) {
        if self.primary_stage.is_some_and(|prev| prev != stage) {
            self.vertex.fill(None);
            self.mesh.fill(None);
            self.object.fill(None);
        }
        self.primary_stage = Some(stage);
    }

    #[inline]
    pub(crate) fn emit_state(&mut self, st: &PreDrawState, out: &mut Vec<EncodedDrawPacket>) {
        self.begin_draw(st.stage);
        if self.pipeline != Some(st.pipeline_handle) {
            self.pipeline = Some(st.pipeline_handle);
            out.push(EncodedDrawPacket::Pipeline(st.pipeline_handle));
        }
        if self.depth_stencil != Some(st.depth_stencil_handle) {
            self.depth_stencil = Some(st.depth_stencil_handle);
            out.push(EncodedDrawPacket::DepthStencil(st.depth_stencil_handle));
        }
        if self.rasterizer != Some(st.rasterizer_key) {
            self.rasterizer = Some(st.rasterizer_key);
            out.push(EncodedDrawPacket::Rasterizer(st.rasterizer_key));
        }
        if self.viewport != Some(st.viewport_key) {
            self.viewport = Some(st.viewport_key);
            out.push(EncodedDrawPacket::Viewport(st.viewport_key));
        }
        if self.scissor != Some(st.scissor) {
            self.scissor = Some(st.scissor);
            out.push(EncodedDrawPacket::Scissor(st.scissor));
        }
        if self.blend_factor != Some(st.blend_key) {
            self.blend_factor = Some(st.blend_key);
            out.push(EncodedDrawPacket::BlendFactor(st.blend_key));
        }
        if self.stencil_ref != Some(st.stencil_ref) {
            self.stencil_ref = Some(st.stencil_ref);
            out.push(EncodedDrawPacket::StencilRef(st.stencil_ref));
        }
    }

    #[inline]
    pub(crate) fn bind_buffer(
        &mut self,
        stage: u8,
        index: u8,
        handle: u64,
        offset: u64,
        out: &mut Vec<EncodedDrawPacket>,
    ) {
        let table = match stage {
            0 => &mut self.vertex,
            1 => &mut self.mesh,
            2 => &mut self.object,
            _ => &mut self.fragment,
        };
        if let Some(slot) = table.get_mut(index as usize) {
            if *slot == Some((handle, offset)) {
                return;
            }
            *slot = Some((handle, offset));
        }
        out.push(EncodedDrawPacket::BindBuffer {
            stage,
            index,
            handle,
            offset,
        });
    }
}

// ---------------------------------------------------------------------------
// Telemetry (`[vm-e5-draw]`)
// ---------------------------------------------------------------------------

pub(crate) struct DrawCounters {
    passes_forked: AtomicU64,
    passes_inline: AtomicU64,
    draws_parallel: AtomicU64,
    draws_fallback: AtomicU64,
    mismatches: AtomicU64,
    logged_at: AtomicU64,
}

pub(crate) static COUNTERS: DrawCounters = DrawCounters {
    passes_forked: AtomicU64::new(0),
    passes_inline: AtomicU64::new(0),
    draws_parallel: AtomicU64::new(0),
    draws_fallback: AtomicU64::new(0),
    mismatches: AtomicU64::new(0),
    logged_at: AtomicU64::new(0),
};

pub(crate) fn note_pass(forked: bool, parallel: u64, fallback: u64) {
    if forked {
        COUNTERS.passes_forked.fetch_add(1, Ordering::Relaxed);
    } else {
        COUNTERS.passes_inline.fetch_add(1, Ordering::Relaxed);
    }
    if parallel != 0 {
        COUNTERS.draws_parallel.fetch_add(parallel, Ordering::Relaxed);
    }
    if fallback != 0 {
        COUNTERS.draws_fallback.fetch_add(fallback, Ordering::Relaxed);
    }
    maybe_log();
}

pub(crate) fn maybe_log() {
    let total = COUNTERS.passes_forked.load(Ordering::Relaxed)
        + COUNTERS.passes_inline.load(Ordering::Relaxed);
    let logged = COUNTERS.logged_at.load(Ordering::Relaxed);
    if total >= logged + LOG_EVERY
        && COUNTERS
            .logged_at
            .compare_exchange(logged, total, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            "[vm-e5-draw] mode={:?} workers={} passes_forked={} passes_inline={} draws_parallel={} draws_fallback={} mismatches={}",
            mode(),
            workers(),
            COUNTERS.passes_forked.load(Ordering::Relaxed),
            COUNTERS.passes_inline.load(Ordering::Relaxed),
            COUNTERS.draws_parallel.load(Ordering::Relaxed),
            COUNTERS.draws_fallback.load(Ordering::Relaxed),
            COUNTERS.mismatches.load(Ordering::Relaxed),
        );
    }
}

/// Counts a `shadow` comparison; `same`: no difference.
pub(crate) fn mismatch(same: bool, what: &'static str) {
    #[cfg(test)]
    if !same {
        THREAD_MISMATCHES.with(|count| count.set(count.get() + 1));
    }
    if !same && COUNTERS.mismatches.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            what,
            "[vm-e5-draw] shadow mismatch: parallel draw pre-encode differs from serial"
        );
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: [`mismatch`]es counted on this thread.
    pub(crate) static THREAD_MISMATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "metal_e5_parallel_draw_tests.rs"]
mod tests;
