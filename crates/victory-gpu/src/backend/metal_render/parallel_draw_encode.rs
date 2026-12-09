//! W12-311 (`VICTORY_METAL_E5_PARALLEL_DRAW`): `metal_render` wiring for
//! lock-free Fork-Join parallel draw pre-encode (Phase 1 read-only layout +
//! `StageDedup` adjacency + `raster_bounds` -> serial prefix-sum -> Phase 2
//! disjoint staging ring writes -> deterministic serial `Render` emission).

use smallvec::SmallVec;
use victory_metal::ir::DescriptorEntry;
use victory_metal::sys;

use super::super::metal::Ring;
use super::super::metal_const_window::{self, Entries};
use super::super::metal_e5_parallel_draw::{
    self as e5_draw, DisjointRingPtr, DrawStage, PreDrawSlot, PreDrawState, PreDrawStatus,
    assign_ring_offsets,
};
use super::super::metal_render_map;
use super::super::metal_render_merge;
use super::{DataRing, ExpandedIndirect, MetalDrawCall, MetalDrawCmd, MetalOp, RectangleBindings, StagedDraw};

/// Staging ring cursor & bounds for one render pass.
pub(super) struct DrawRingView<'a> {
    pub(super) data: Option<&'a DataRing>,
    pub(super) tables: Option<&'a Ring>,
    pub(super) start_byte: usize,
    pub(super) byte_limit: usize,
    pub(super) start_table: usize,
    pub(super) table_limit: usize,
}

/// Phase 1 (Parallel, read-only): resolves `StageDedup` adjacency, `raster_bounds`,
/// `PreDrawState`, draw parameters, and exact staging byte/table sizes into
/// disjoint `PreDrawSlot` entries.
#[allow(clippy::too_many_arguments)]
fn phase1_layout_parallel(
    draw_ops: &[&MetalOp],
    pw: u32,
    ph: u32,
    omit_depth: bool,
    trim: u8,
    stage_dedup: bool,
    writers: bool,
    pre_draws: &mut Vec<PreDrawSlot>,
) -> bool {
    if pre_draws.len() < draw_ops.len() {
        pre_draws.resize_with(draw_ops.len(), PreDrawSlot::default);
    }
    let slice = &mut pre_draws[..draw_ops.len()];
    let pool = e5_draw::global_pool();
    pool.parallel_fill_slice_min(
        slice,
        e5_draw::MIN_DRAWS_FOR_PARALLEL,
        |_worker_id, start_idx, sub_slice| {
            for (local, slot) in sub_slice.iter_mut().enumerate() {
                let idx = start_idx + local;
                let MetalOp::Draw(d) = draw_ops[idx] else {
                    slot.status = PreDrawStatus::Fallback;
                    continue;
                };
                fill_phase1_slot(draw_ops, idx, d, pw, ph, omit_depth, trim, stage_dedup, writers, slot);
            }
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn fill_phase1_slot(
    draw_ops: &[&MetalOp],
    idx: usize,
    d: &MetalDrawCmd,
    pw: u32,
    ph: u32,
    omit_depth: bool,
    trim: u8,
    stage_dedup: bool,
    writers: bool,
    slot: &mut PreDrawSlot,
) {
    let is_geom = d.pso.geometry.is_some();
    let eligible = !is_geom;
    slot.dedup_eligible = eligible;

    // Exact `StageDedup::top` adjacency check against draw `idx - 1` (100% read-only).
    let (mut primary_dedup, mut pixel_dedup) = (false, false);
    if stage_dedup && eligible && idx > 0
        && let MetalOp::Draw(prev) = draw_ops[idx - 1]
        && prev.pso.geometry.is_none()
    {
        if !d.primary_top.is_empty()
            && !prev.primary_top.is_empty()
            && prev.primary_top == d.primary_top
            && prev.primary_tables == d.primary_tables
            && prev.primary_windows == d.primary_windows
        {
            primary_dedup = true;
        }
        if !d.pixel_top.is_empty()
            && !prev.pixel_top.is_empty()
            && prev.pixel_top == d.pixel_top
            && prev.pixel_tables == d.pixel_tables
            && prev.pixel_windows == d.pixel_windows
        {
            pixel_dedup = true;
        }
    }
    slot.primary_dedup_hit = primary_dedup;
    slot.pixel_dedup_hit = pixel_dedup;

    slot.primary_len = d.primary_top.len();
    slot.primary_table_count = d.primary_tables.len();
    slot.pixel_len = d.pixel_top.len();
    slot.pixel_table_count = d.pixel_tables.len();

    slot.clear_vb_lens();
    for (bi, bytes) in &d.staged_vbs {
        slot.push_vb_len(*bi, bytes.len());
    }

    slot.rect_lens = d.pso.geometry.and_then(|config| {
        let vt = d.geometry_vertices.as_deref()?;
        let (a_len, i_len) = d
            .call
            .geometry_draw(config)
            .map_or((0, 0), |gd| (gd.args.len(), gd.info.len()));
        Some((vt.len(), a_len, i_len))
    });

    slot.generated_index_len = match &d.call {
        MetalDrawCall::DrawGenerated { indices, .. }
        | MetalDrawCall::DrawExpandedIndirect { expanded: ExpandedIndirect { indices, .. }, .. } => {
            Some(size_of_val(&indices[..]))
        }
        _ => None,
    };

    slot.draw_params = None;
    slot.draw_params_needs_gen_off = false;
    slot.index_type_val = None;
    if !d.pso.mesh && !is_geom {
        match &d.call {
            MetalDrawCall::Draw { vertex_start, vertex_count, instance_count, base_instance, .. } => {
                slot.draw_params = Some([
                    *vertex_count as u32,
                    *instance_count,
                    *vertex_start as u32,
                    *base_instance,
                    0,
                ]);
                slot.index_type_val = Some(0);
            }
            MetalDrawCall::DrawIndexed {
                index_type,
                index_count,
                index_buffer_offset,
                instance_count,
                base_vertex,
                base_instance,
                ..
            } => {
                slot.draw_params = Some([
                    *index_count as u32,
                    *instance_count,
                    *index_buffer_offset as u32,
                    *base_vertex as u32,
                    *base_instance,
                ]);
                let ir_idx: u16 = if *index_type == sys::WMTIndexType::WMTIndexTypeUInt16 { 1 } else { 2 };
                slot.index_type_val = Some(ir_idx);
            }
            MetalDrawCall::DrawGenerated { indices, instance_count, base_vertex, base_instance, .. } => {
                slot.draw_params = Some([
                    indices.len() as u32,
                    *instance_count,
                    0, // patched with `generated_index_off` in serial prefix-sum
                    *base_vertex as u32,
                    *base_instance,
                ]);
                slot.draw_params_needs_gen_off = true;
                slot.index_type_val = Some(2);
            }
            MetalDrawCall::DrawIndirect { .. } => {
                slot.index_type_val = Some(0);
            }
            MetalDrawCall::DrawIndexedIndirect { index_type, .. } => {
                let ir_idx: u16 = if *index_type == sys::WMTIndexType::WMTIndexTypeUInt16 { 1 } else { 2 };
                slot.index_type_val = Some(ir_idx);
            }
            MetalDrawCall::DrawExpandedIndirect { .. } => {
                slot.index_type_val = Some(2);
            }
            _ => {}
        }
    }

    // Pre-compute read-only draw state (viewport/scissor math, PSO handle, rasterizer/blend keys).
    let stage = if is_geom {
        DrawStage::Object
    } else if d.pso.mesh {
        DrawStage::Mesh
    } else {
        DrawStage::Vertex
    };
    let stored = metal_render_merge::fenced_store(d.pso.writes_shader_memory, d.pso.read_only_stages, writers);
    let pso = d.pso.in_pass(omit_depth, trim);
    let r = d.pso.raster;
    let rasterizer_key = [
        u32::from(r.fill_mode.0),
        u32::from(r.cull_mode.0),
        u32::from(r.depth_clip_mode.0),
        u32::from(r.winding.0),
        r.depth_bias.to_bits(),
        r.slope_scale.to_bits(),
        r.depth_bias_clamp.to_bits(),
    ];
    let (vp, sc) = metal_render_map::raster_bounds(pw, ph, d.raster.viewport, d.raster.scissor);
    let blend = d.blend_factor.unwrap_or([0.0; 4]);
    slot.state = PreDrawState {
        stage,
        stored,
        pipeline_handle: pso.pso.handle(),
        depth_stencil_handle: pso.depth_stencil.handle(),
        rasterizer_key,
        viewport: vp,
        viewport_key: vp.map(f64::to_bits),
        scissor: sc,
        blend_factor: blend,
        blend_key: blend.map(f32::to_bits),
        stencil_ref: d.stencil_ref.unwrap_or(0),
    };
    slot.status = PreDrawStatus::Ready;
}

/// Writes one draw's disjoint staging ranges into `(data_base, table_base)`.
///
/// # Safety
/// `data_base` (when non-null) and `table_base` (when non-null) must point to
/// valid buffers covering all offsets assigned to `slot` by `assign_ring_offsets`,
/// and no other thread may access those disjoint ranges concurrently.
#[allow(clippy::too_many_arguments)]
unsafe fn write_draw_staging(
    d: &MetalDrawCmd,
    slot: &PreDrawSlot,
    window_entries: &Entries,
    count_telemetry: bool,
    data_base: *mut u8,
    data_off_sub: usize,
    table_base: *mut DescriptorEntry,
    table_off_sub: usize,
    table_gpu_base: u64,
    table_limit: usize,
) {
    if data_base.is_null() {
        return;
    }
    let stage_top = |off: u64,
                     top_src: &[u8],
                     tables: &[(u32, DescriptorEntry)],
                     windows: &metal_const_window::StageWindows,
                     t_base: usize| {
        let dst_off = (off as usize) - data_off_sub;
        // SAFETY: disjoint range `[dst_off .. dst_off + top_src.len()]`.
        let dst = unsafe { std::slice::from_raw_parts_mut(data_base.add(dst_off), top_src.len()) };
        dst.copy_from_slice(top_src);
        if !windows.is_empty() {
            if count_telemetry {
                metal_const_window::patch(dst, windows, window_entries);
            } else {
                metal_const_window::patch_uncounted(dst, windows, window_entries);
            }
        }
        if !table_base.is_null() {
            let mut table = t_base;
            for &(at, entry) in tables {
                if table < table_limit {
                    let local_t = table - table_off_sub;
                    // SAFETY: disjoint table index `local_t`.
                    unsafe { table_base.add(local_t).write(entry) };
                    let gpu = table_gpu_base + (table * size_of::<DescriptorEntry>()) as u64;
                    let at = at as usize;
                    if at + 8 <= dst.len() {
                        dst[at..at + 8].copy_from_slice(&gpu.to_le_bytes());
                    }
                    table += 1;
                }
            }
        }
    };

    if slot.primary_stage_here
        && let Some(off) = slot.primary_off
    {
        stage_top(
            off,
            &d.primary_top,
            &d.primary_tables,
            &d.primary_windows,
            slot.primary_table_base,
        );
    }
    if slot.pixel_stage_here
        && let Some(off) = slot.pixel_off
    {
        stage_top(
            off,
            &d.pixel_top,
            &d.pixel_tables,
            &d.pixel_windows,
            slot.pixel_table_base,
        );
    }
    for ((bi, bytes), (off_bi, off)) in d.staged_vbs.iter().zip(slot.vb_offs_positional_iter()) {
        debug_assert_eq!(*bi, off_bi);
        if let Some(off) = off
            && !bytes.is_empty()
        {
            let dst_off = (off as usize) - data_off_sub;
            // SAFETY: disjoint range for this exact staged vertex buffer.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data_base.add(dst_off), bytes.len()) };
        }
    }
    if let Some((vt_off, zero_off, direct)) = slot.rect_offs
        && let Some(vt) = d.geometry_vertices.as_deref()
    {
        let vt_dst = (vt_off as usize) - data_off_sub;
        let zero_dst = (zero_off as usize) - data_off_sub;
        // SAFETY: disjoint ranges for rectangle vertex table and zero TLAB.
        unsafe {
            std::ptr::copy_nonoverlapping(vt.as_ptr(), data_base.add(vt_dst), vt.len());
            std::ptr::write_bytes(data_base.add(zero_dst), 0, 16);
        }
        if let (Some((args_off, info_off)), Some(cfg)) = (direct, d.pso.geometry)
            && let Some(gd) = d.call.geometry_draw(cfg)
        {
            let a_dst = (args_off as usize) - data_off_sub;
            let i_dst = (info_off as usize) - data_off_sub;
            // SAFETY: disjoint ranges for rectangle direct args & info.
            unsafe {
                std::ptr::copy_nonoverlapping(gd.args.as_ptr(), data_base.add(a_dst), gd.args.len());
                std::ptr::copy_nonoverlapping(gd.info.as_ptr(), data_base.add(i_dst), gd.info.len());
            }
        }
    }
    if let Some(gen_off) = slot.generated_index_off
        && let MetalDrawCall::DrawGenerated { indices, .. }
        | MetalDrawCall::DrawExpandedIndirect { expanded: ExpandedIndirect { indices, .. }, .. } = &d.call
    {
        let len = size_of_val(&indices[..]);
        if len > 0 {
            let dst_off = (gen_off as usize) - data_off_sub;
            // SAFETY: `indices` is contiguous initialized u32 slice; disjoint range.
            unsafe {
                std::ptr::copy_nonoverlapping(indices.as_ptr().cast::<u8>(), data_base.add(dst_off), len);
            }
        }
    }
    if let (Some(dp), Some(dp_off)) = (slot.draw_params, slot.draw_params_off) {
        let dst_off = (dp_off as usize) - data_off_sub;
        // SAFETY: plain `[u32; 5]` (20 bytes), disjoint range.
        unsafe {
            std::ptr::copy_nonoverlapping(dp.as_ptr().cast::<u8>(), data_base.add(dst_off), 20);
        }
    }
    if let Some((val, it_off)) = slot.index_type_write {
        let bytes = val.to_le_bytes();
        let dst_off = (it_off as usize) - data_off_sub;
        // SAFETY: 2-byte index type, disjoint range.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data_base.add(dst_off), 2);
        }
    }
}

/// Builds `StagedDraw` from a completed `PreDrawSlot`.
fn slot_to_staged(d: &MetalDrawCmd, slot: &PreDrawSlot) -> StagedDraw {
    let mut vb_offs = SmallVec::new();
    for pair in slot.vb_offs_iter() {
        vb_offs.push(pair);
    }
    let rects = slot.rect_offs.and_then(|(vt_off, zero_off, direct)| {
        let cfg = d.pso.geometry?;
        let direct_gd = direct.and_then(|(a_off, i_off)| {
            d.call.geometry_draw(cfg).map(|gd| (gd, a_off, i_off))
        });
        Some(RectangleBindings::from_staged(vt_off, zero_off, direct_gd))
    });
    StagedDraw {
        primary_off: slot.primary_off,
        pixel_off: slot.pixel_off,
        draw_params_off: slot.draw_params_off,
        index_type_off: slot.index_type_off,
        generated_index_off: slot.generated_index_off,
        vb_offs,
        rects,
    }
}

/// Runs active (`Mode::On`) parallel draw pre-encode (Phase 1 -> Prefix-Sum ->
/// Phase 2) directly into the staging rings and fills `staged`.
///
/// Returns `(next_byte, next_table)` after staging.
#[allow(clippy::too_many_arguments)]
pub(super) fn preencode_draw_pass_on(
    draw_ops: &[&MetalOp],
    pw: u32,
    ph: u32,
    omit_depth: bool,
    trim: u8,
    stage_dedup: bool,
    writers: bool,
    window_entries: &Entries,
    ring: &DrawRingView<'_>,
    pre_draws: &mut Vec<PreDrawSlot>,
    staged: &mut Vec<StagedDraw>,
) -> (usize, usize) {
    let forked = phase1_layout_parallel(draw_ops, pw, ph, omit_depth, trim, stage_dedup, writers, pre_draws);
    let active_len = draw_ops.len();
    let summary = assign_ring_offsets(
        &mut pre_draws[..active_len],
        stage_dedup,
        ring.data.is_some(),
        ring.start_byte,
        ring.byte_limit,
        ring.start_table,
        ring.table_limit,
    );

    if let Some(data_ring) = ring.data {
        let data_ptr = DisjointRingPtr::new(data_ring.ptr);
        let (table_ptr, table_gpu_base) = match ring.tables {
            Some(tr) => (DisjointRingPtr::new(tr.entries), tr.buffer.gpu_address),
            None => (DisjointRingPtr::new(std::ptr::null_mut()), 0),
        };
        let table_limit = ring.table_limit;
        let pool = e5_draw::global_pool();
        pool.parallel_fill_slice_min(
            &mut pre_draws[..active_len],
            e5_draw::MIN_DRAWS_FOR_PARALLEL,
            |_worker_id, start_idx, sub_slice| {
                for (local, slot) in sub_slice.iter().enumerate() {
                    if slot.status != PreDrawStatus::Ready {
                        continue;
                    }
                    let MetalOp::Draw(d) = draw_ops[start_idx + local] else {
                        continue;
                    };
                    // SAFETY: `data_ptr` and `table_ptr` are exclusively held by
                    // `metal-submit` across this Fork-Join call, and every `slot`
                    // writes strictly disjoint offsets assigned by `assign_ring_offsets`.
                    unsafe {
                        write_draw_staging(
                            d,
                            slot,
                            window_entries,
                            true,
                            data_ptr.ptr(),
                            0,
                            table_ptr.ptr(),
                            0,
                            table_gpu_base,
                            table_limit,
                        );
                    }
                }
            },
        );
    }

    staged.clear();
    staged.reserve(draw_ops.len());
    for (op, slot) in draw_ops.iter().zip(pre_draws.iter()) {
        if let MetalOp::Draw(d) = op {
            staged.push(slot_to_staged(d, slot));
        }
    }

    super::super::metal_stage_dedup::note_hits(
        summary.index_type_dedup_hits,
        summary.top_dedup_hits,
        summary.bytes_saved,
    );
    e5_draw::note_pass(forked, summary.ready_draws, summary.fallback_draws);
    (summary.next_byte, summary.next_table)
}

/// Runs `Mode::Shadow` parallel draw pre-encode into scratch shadow buffers and
/// verifies 100% bit-for-bit equality of offsets, staged bytes, descriptor table
/// entries, and `PreDrawState` against the already-completed serial staging.
#[allow(clippy::too_many_arguments)]
pub(super) fn shadow_verify_draw_pass(
    draw_ops: &[&MetalOp],
    pw: u32,
    ph: u32,
    omit_depth: bool,
    trim: u8,
    stage_dedup: bool,
    writers: bool,
    window_entries: &Entries,
    ring: &DrawRingView<'_>,
    serial_end_byte: usize,
    serial_end_table: usize,
    serial_staged: &[StagedDraw],
    pre_draws: &mut Vec<PreDrawSlot>,
) {
    let forked = phase1_layout_parallel(draw_ops, pw, ph, omit_depth, trim, stage_dedup, writers, pre_draws);
    let active_len = draw_ops.len();
    let summary = assign_ring_offsets(
        &mut pre_draws[..active_len],
        stage_dedup,
        ring.data.is_some(),
        ring.start_byte,
        ring.byte_limit,
        ring.start_table,
        ring.table_limit,
    );

    let mut same = summary.next_byte == serial_end_byte && summary.next_table == serial_end_table;

    let used_bytes = summary.next_byte.saturating_sub(ring.start_byte);
    let used_tables = summary.next_table.saturating_sub(ring.start_table);
    let mut shadow_bytes = vec![0u8; used_bytes];
    let mut shadow_tables = vec![DescriptorEntry::NULL; used_tables];

    if same && let Some(real_data) = ring.data {
        let data_ptr = DisjointRingPtr::new(shadow_bytes.as_mut_ptr());
        let table_ptr = DisjointRingPtr::new(if used_tables > 0 {
            shadow_tables.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        });
        let table_gpu_base = ring.tables.map_or(0, |tr| tr.buffer.gpu_address);
        let start_byte = ring.start_byte;
        let start_table = ring.start_table;
        let table_limit = ring.table_limit;
        let pool = e5_draw::global_pool();
        pool.parallel_fill_slice_min(
            &mut pre_draws[..active_len],
            e5_draw::MIN_DRAWS_FOR_PARALLEL,
            |_worker_id, start_idx, sub_slice| {
                for (local, slot) in sub_slice.iter().enumerate() {
                    if slot.status != PreDrawStatus::Ready {
                        continue;
                    }
                    let MetalOp::Draw(d) = draw_ops[start_idx + local] else {
                        continue;
                    };
                    // SAFETY: shadow scratch buffers cover `[start_byte..next_byte]`
                    // and `[start_table..next_table]`; each slot writes disjoint ranges.
                    unsafe {
                        write_draw_staging(
                            d,
                            slot,
                            window_entries,
                            false,
                            data_ptr.ptr(),
                            start_byte,
                            table_ptr.ptr(),
                            start_table,
                            table_gpu_base,
                            table_limit,
                        );
                    }
                }
            },
        );

        // Compare every offset and every written byte range + table entry bit-for-bit.
        let check_slice = |off: u64, len: usize| -> bool {
            if len == 0 {
                return true;
            }
            let s_off = (off as usize) - start_byte;
            // SAFETY: real_data covers `[off .. off + len]` written by serial staging.
            let real = unsafe { std::slice::from_raw_parts(real_data.ptr.add(off as usize), len) };
            shadow_bytes[s_off..s_off + len] == *real
        };

        let mut draw_idx = 0usize;
        for (op, slot) in draw_ops.iter().zip(pre_draws.iter()) {
            let MetalOp::Draw(d) = op else { continue };
            let Some(ser) = serial_staged.get(draw_idx) else {
                same = false;
                break;
            };
            draw_idx += 1;
            let par = slot_to_staged(d, slot);
            let rect_match = match (&ser.rects, &par.rects) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.vertex_table == b.vertex_table
                        && a.zero_tlab == b.zero_tlab
                        && a.direct.as_ref().map(|(_, x, y)| (*x, *y))
                            == b.direct.as_ref().map(|(_, x, y)| (*x, *y))
                }
                _ => false,
            };
            if ser.primary_off != par.primary_off
                || ser.pixel_off != par.pixel_off
                || ser.draw_params_off != par.draw_params_off
                || ser.index_type_off != par.index_type_off
                || ser.generated_index_off != par.generated_index_off
                || ser.vb_offs != par.vb_offs
                || !rect_match
            {
                same = false;
                break;
            }
            if slot.primary_stage_here
                && let Some(off) = slot.primary_off
                && !check_slice(off, d.primary_top.len())
            {
                same = false;
                break;
            }
            if slot.pixel_stage_here
                && let Some(off) = slot.pixel_off
                && !check_slice(off, d.pixel_top.len())
            {
                same = false;
                break;
            }
            for ((bi, bytes), (off_bi, off)) in d.staged_vbs.iter().zip(slot.vb_offs_positional_iter()) {
                debug_assert_eq!(*bi, off_bi);
                if let Some(off) = off
                    && !check_slice(off, bytes.len())
                {
                    same = false;
                    break;
                }
            }
            if !same {
                break;
            }
            if let Some((vt_off, zero_off, direct)) = slot.rect_offs
                && let Some(vt) = d.geometry_vertices.as_deref()
            {
                if !check_slice(vt_off, vt.len()) || !check_slice(zero_off, 16) {
                    same = false;
                    break;
                }
                if let (Some((a_off, i_off)), Some(cfg)) = (direct, d.pso.geometry)
                    && let Some(gd) = d.call.geometry_draw(cfg)
                    && (!check_slice(a_off, gd.args.len()) || !check_slice(i_off, gd.info.len()))
                {
                    same = false;
                    break;
                }
            }
            if let (Some(gen_off), Some(len)) = (slot.generated_index_off, slot.generated_index_len)
                && !check_slice(u64::from(gen_off), len)
            {
                same = false;
                break;
            }
            if let Some(dp_off) = slot.draw_params_off
                && !check_slice(dp_off, 20)
            {
                same = false;
                break;
            }
            if let Some((_, it_off)) = slot.index_type_write
                && !check_slice(it_off, 2)
            {
                same = false;
                break;
            }
            // Verify pre-computed viewport/scissor math matches serial `raster_bounds`.
            let (vp, sc) = metal_render_map::raster_bounds(pw, ph, d.raster.viewport, d.raster.scissor);
            if slot.state.viewport_key != vp.map(f64::to_bits) || slot.state.scissor != sc {
                same = false;
                break;
            }
        }
        if same && used_tables > 0 && let Some(tr) = ring.tables {
            // SAFETY: real table ring covers `[start_table .. start_table + used_tables]`.
            let real_tables = unsafe {
                std::slice::from_raw_parts(tr.entries.add(start_table), used_tables)
            };
            if shadow_tables != real_tables {
                same = false;
            }
        }
    }

    e5_draw::mismatch(same, "draw pre-encode");
    e5_draw::note_pass(forked, summary.ready_draws, summary.fallback_draws);
}
