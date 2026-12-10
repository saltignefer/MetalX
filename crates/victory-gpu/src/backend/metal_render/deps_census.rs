//! `metal_render` glue for E13 (`VICTORY_METAL_DEPS_CENSUS=1`,
//! [`super::super::metal_deps_census`]). Kept in its own submodule to hold
//! `metal_render.rs` under the asset-policy size cap.

use super::*;
use super::super::metal_deps_census::{
    self as census, AttAspect, BarrierEvent, BarrierKind, BufRange, PassAccess, PassKind,
    RecordedPass, UnexactClass,
};
use super::super::metal_state_contract::{SubresourceRange, texture_identity};

#[inline]
pub(super) fn cb_token(cb: &CommandBuffer) -> u64 {
    cb.handle()
}

#[inline]
pub(super) fn pass_ord(cb: &CommandBuffer, mark: Option<usize>) -> u32 {
    mark.unwrap_or_else(|| cb.encoder_count().saturating_sub(1)) as u32
}

/// RAII guard for opaque / helper encoder passes (`Rt`, `Upscale`, `Resolve`,
/// `ClearRects`, `SkinFill`, `DepthSync`) that records any Metal encoder(s)
/// created within its scope as `exact = false` in E13, so their writes bound
/// adjacent passes' `lo`/`hi` windows.
pub(super) struct UnexactScope<'a> {
    cb: &'a CommandBuffer,
    start: Option<(Option<usize>, usize)>,
    kind: PassKind,
}

#[inline]
fn unexact_scope(cb: &CommandBuffer, kind: PassKind) -> UnexactScope<'_> {
    let start = census::enabled().then(|| (cb.gpu_profile_mark(), cb.encoder_count()));
    UnexactScope { cb, start, kind }
}

#[inline]
pub(super) fn unexact_render(cb: &CommandBuffer) -> UnexactScope<'_> {
    unexact_scope(cb, PassKind::Render)
}

#[inline]
pub(super) fn unexact_compute(cb: &CommandBuffer) -> UnexactScope<'_> {
    unexact_scope(cb, PassKind::Compute)
}

#[inline]
pub(super) fn unexact_blit(cb: &CommandBuffer) -> UnexactScope<'_> {
    unexact_scope(cb, PassKind::Blit)
}

impl Drop for UnexactScope<'_> {
    fn drop(&mut self) {
        let Some((start_mark, start_enc)) = self.start else { return };
        let encoded = self.cb.encoder_count() > start_enc
            || self.cb.gpu_profile_mark().is_some_and(|end| end > start_mark.unwrap_or(end));
        if !encoded {
            return;
        }
        // When GPU profiling is active, read the true encoder kind(s) (`r`/`c`/`b`/`a`)
        // recorded inside this scope so `Resolve`, `Rt`, `Upscale`, etc. match `[vm-gpuprof-enc]`.
        if let Some(m) = start_mark {
            let mut kinds: SmallVec<[victory_metal::gpu_profile::Kind; 4]> = SmallVec::new();
            self.cb.gpu_profile_annotate(Some(m), |meta| kinds.push(meta.kind));
            if !kinds.is_empty() {
                for (offset, gpu_kind) in kinds.into_iter().enumerate() {
                    census::push_pass(RecordedPass {
                        cb_token: cb_token(self.cb),
                        cb: 0,
                        ord: (m + offset) as u32,
                        kind: PassKind::from(gpu_kind),
                        head: 0,
                        access: PassAccess { class: UnexactClass::W, ..PassAccess::default() },
                    });
                }
                return;
            }
        }
        let ord = start_mark.unwrap_or(start_enc) as u32;
        census::push_pass(RecordedPass {
            cb_token: cb_token(self.cb),
            cb: 0,
            ord,
            kind: self.kind,
            head: 0,
            access: PassAccess { class: UnexactClass::W, ..PassAccess::default() },
        });
    }
}

/// Applies the barriers before op `up_to`. Called at the top of each encode step, so the
/// barriers with `op_index < up_to` sit between the ops the previous step encoded, after the
/// passes it pushed snapshotted their state ([`census::apply_barriers_in_span`]).
#[inline]
pub(super) fn drain_barriers(barriers: &[BarrierEvent], cursor: &mut usize, up_to: usize) {
    let start = *cursor;
    let end = start + barriers[start..].iter().take_while(|ev| ev.op_index <= up_to).count();
    *cursor = end;
    census::apply_barriers_in_span(barriers[start..end].iter().map(|&ev| (ev, ev.op_index < up_to)));
}

pub(super) fn note_discard(resource: usize, texture: &MetalTexture, subresource: Option<(u16, u16)>) {
    if !census::enabled() {
        return;
    }
    let tex = census::texture_key(resource, texture.texture.handle());
    let range = match subresource {
        None => SubresourceRange::All,
        Some((mip, slice)) => SubresourceRange::Region {
            first_mip: mip,
            mip_count: 1,
            first_slice: slice,
            slice_count: 1,
            first_plane: 0,
            plane_count: 2,
        },
    };
    census::apply_barrier(BarrierEvent {
        op_index: 0,
        texture: tex,
        kind: BarrierKind::Discard,
        range,
        simultaneous: false,
    });
}

/// The wave's named textures before its decision (a barrier resets the
/// wave), for [`note_compute_hop`]; `None` with the census off.
pub(super) fn wave_textures(wave: &HazardWave) -> Option<Vec<(u64, bool)>> {
    census::enabled().then(|| wave.census_wave_textures().collect())
}

/// Records a live compute-encoder wave break / barrier hop (Part C.2).
/// `wave`: the wave's textures before the decision ([`wave_textures`]).
pub(super) fn note_compute_hop(conflict: &metal_ccs_hazards::Conflict, wave: Option<&[(u64, bool)]>, access: &DispatchAccess) {
    if !census::enabled() {
        return;
    }
    use metal_ccs_hazards::Conflict;
    match conflict {
        Conflict::UnknownWave | Conflict::UnknownNext => census::note_hop(true, false, &[]),
        Conflict::Texture => {
            let next: Vec<(u64, bool)> = access.census_textures().collect();
            // Only the textures the conflict is about must be read-only.
            let textures: Vec<u64> = census::conflicting_textures(wave.unwrap_or_default(), &next)
                .into_iter()
                .map(|res| texture_identity(res as usize))
                .collect();
            if textures.contains(&0) {
                census::note_hop(false, true, &[]);
            } else {
                census::note_hop(false, true, &textures);
            }
        }
        Conflict::AnyRead | Conflict::Buffer { .. } => census::note_hop(false, false, &[]),
    }
}

/// Records a title compute encoder pass for Part A.
#[allow(clippy::too_many_arguments)]
pub(super) fn note_compute_pass(
    backend: &MetalBackend,
    cb: &CommandBuffer,
    mark: Option<usize>,
    cmds: &[&MetalCmd],
    head: u64,
    window_entries: &super::super::metal_const_window::Entries,
    backed: bool,
    rt_wave: bool,
) {
    if !census::enabled() {
        return;
    }
    let mut access = PassAccess { class: UnexactClass::Exact, ..PassAccess::default() };
    for &cmd in cmds {
        if let ComputeGrid::Indirect(args) = &cmd.grid {
            let (arg_r, cnt_r) = args.ranges(12);
            if let Some(r) = arg_r
                && r.start < r.end
            {
                access.args_reads.push(BufRange { start: r.start, end: r.end });
            }
            if let Some(r) = cnt_r
                && r.start < r.end
            {
                access.args_reads.push(BufRange { start: r.start, end: r.end });
            }
        }
        let planned = metal_ccs_hazards::collect_planned(backend, cmd, window_entries, backed, rt_wave);
        let cmd_class = if cmd.heap_slots.is_none() {
            cmd.census_info.as_deref().map_or(UnexactClass::W, |info| info.class)
        } else if planned.unknown() {
            UnexactClass::W
        } else {
            UnexactClass::Exact
        };
        if cmd_class == UnexactClass::T && planned.unknown() {
            let slots = cmd.census_info.as_deref().map_or(&[][..], |info| info.slots.as_slice());
            if metal_ccs_hazards::collect_census_class_t(backend, cmd, slots, &mut access) {
                access.class = access.class.max(UnexactClass::T);
            } else {
                access.class = access.class.max(UnexactClass::W);
            }
        } else {
            access.class = access.class.max(cmd_class);
            for acc in planned.accesses_slice() {
                let (start, end) = acc.gpu_range();
                let range = (start < end).then_some(BufRange { start, end }).or_else(|| {
                    let (ts, te) = acc.title_range();
                    (ts < te).then_some(BufRange { start: ts, end: te })
                });
                let Some(range) = range else { continue };
                if acc.is_write() {
                    access.buf_writes.push(range);
                } else if acc.is_indirect() {
                    access.args_reads.push(range);
                } else {
                    access.buf_reads.push(range);
                }
            }
            for (res, is_write) in planned.census_textures() {
                let tex = census::texture_key(res as usize, 0);
                if tex != 0 {
                    if is_write {
                        access.tex_writes.push(tex);
                    } else {
                        access.tex_reads.push(tex);
                    }
                }
            }
        }
        for key in &cmd.trace_uavs {
            if let super::super::metal_render_trace::WriteKey::Resource(res) = *key {
                let tex = census::texture_key(res, 0);
                if tex != 0 {
                    access.tex_writes.push(tex);
                }
            }
        }
    }
    census::push_pass(RecordedPass {
        cb_token: cb_token(cb),
        cb: 0,
        ord: pass_ord(cb, mark),
        kind: PassKind::Compute,
        head,
        access,
    });
}

fn is_store(action: sys::WMTStoreAction) -> bool {
    matches!(
        action,
        sys::WMTStoreAction::WMTStoreActionStore | sys::WMTStoreAction::WMTStoreActionStoreAndMultisampleResolve
    )
}

/// Records a title render pass for Part A (pass freedom window) and Part B (attachment load/store census).
#[allow(clippy::too_many_arguments)]
pub(super) fn note_render_pass(
    cb: &CommandBuffer,
    mark: Option<usize>,
    first_draw: &MetalDrawCmd,
    encoded_draws: &[&Arc<MetalDrawCmd>],
    pass: &RenderPassDesc,
    folded_clears: &[&MetalOp],
    head: u64,
    depth_reads: &[u64],
    depth_writes: &[u64],
) {
    if !census::enabled() {
        return;
    }
    let mut access = PassAccess { class: UnexactClass::Exact, ..PassAccess::default() };
    let mut stores: SmallVec<[(u64, usize, u16, u16, u8, u64, u32, u32, u32); 10]> = SmallVec::new();

    // Part B + Part A for color attachments (loads at pass start; stores deferred until after draws).
    for (slot, target_opt) in first_draw.targets.iter().enumerate() {
        let Some(t) = target_opt else { continue };
        let Some(Some(color_desc)) = pass.colors.get(slot) else { continue };
        let tex = census::texture_key(t.resource, t.texture.texture.handle());
        let bytes = store_elide_bytes(t, 0);
        let (w, h, _) = t.raster_extent();
        let fmt = t.format_view.map_or(t.texture.pixel, |(_, f)| f).0;
        let cleared_by_fold = folded_clears.iter().any(|op| {
            matches!(op, MetalOp::ClearRtv { target, .. } if target.plane(0) == t.plane(0))
        });
        if cleared_by_fold {
            census::note_attachment_non_load(tex, t.level, t.slice, 0);
        } else if color_desc.load_action == sys::WMTLoadAction::WMTLoadActionLoad {
            census::note_attachment_load(tex, t.resource, t.level, t.slice, 0, AttAspect::Color, bytes, head, w, h, fmt, false);
            access.tex_reads.push(tex);
        } else {
            // DontCare (from discard / store_elide) or Clear (from metal_clear_forward / tbdr_load_elide).
            census::note_attachment_load(tex, t.resource, t.level, t.slice, 0, AttAspect::Color, bytes, head, w, h, fmt, true);
        }
        access.tex_writes.push(tex);
        if is_store(color_desc.store_action) {
            stores.push((tex, t.resource, t.level, t.slice, 0, bytes, w, h, fmt));
        }
    }

    // Part B + Part A for depth & stencil attachments.
    if let Some(t) = &first_draw.depth {
        let tex = census::texture_key(t.resource, t.texture.texture.handle());
        let (w, h, _) = t.raster_extent();
        let fmt = t.texture.pixel.0;
        if let Some(d) = &pass.depth {
            let bytes = store_elide_bytes(t, 0);
            let cleared_by_fold = folded_clears.iter().any(|op| {
                matches!(op, MetalOp::ClearDsv { target, clear_depth: Some(_), .. } if target.plane(0) == t.plane(0))
            });
            if cleared_by_fold {
                census::note_attachment_non_load(tex, t.level, t.slice, 0);
            } else if d.load_action == sys::WMTLoadAction::WMTLoadActionLoad {
                census::note_attachment_load(tex, t.resource, t.level, t.slice, 0, AttAspect::Depth, bytes, head, w, h, fmt, false);
                access.depth_reads.push(tex);
            } else {
                census::note_attachment_load(tex, t.resource, t.level, t.slice, 0, AttAspect::Depth, bytes, head, w, h, fmt, true);
            }
            if !first_draw.dsv_read_only.depth || cleared_by_fold || encoded_draws.iter().any(|dr| dr.pso.depth_write) {
                access.depth_writes.push(tex);
            } else {
                access.depth_reads.push(tex);
            }
            if is_store(d.store_action) {
                stores.push((tex, t.resource, t.level, t.slice, 0, bytes, w, h, fmt));
            }
        }
        if let Some(s) = &pass.stencil {
            let bytes = store_elide_bytes(t, 1);
            let cleared_by_fold = folded_clears.iter().any(|op| {
                matches!(op, MetalOp::ClearDsv { target, clear_stencil: Some(_), .. } if target.plane(1) == t.plane(1))
            });
            if cleared_by_fold {
                census::note_attachment_non_load(tex, t.level, t.slice, 1);
            } else if s.load_action == sys::WMTLoadAction::WMTLoadActionLoad {
                census::note_attachment_load(tex, t.resource, t.level, t.slice, 1, AttAspect::Stencil, bytes, head, w, h, fmt, false);
                access.depth_reads.push(tex);
            } else {
                census::note_attachment_load(tex, t.resource, t.level, t.slice, 1, AttAspect::Stencil, bytes, head, w, h, fmt, true);
            }
            if !first_draw.dsv_read_only.stencil || cleared_by_fold || encoded_draws.iter().any(|dr| dr.pso.stencil_write) {
                access.depth_writes.push(tex);
            } else {
                access.depth_reads.push(tex);
            }
            if is_store(s.store_action) {
                stores.push((tex, t.resource, t.level, t.slice, 1, bytes, w, h, fmt));
            }
        }
    }

    for &tex in depth_reads {
        if tex != 0 {
            access.depth_reads.push(tex);
            census::note_texture_access(tex);
        }
    }
    for &tex in depth_writes {
        if tex != 0 {
            access.depth_writes.push(tex);
            census::note_texture_access(tex);
        }
    }

    // Per-draw vertex, index, indirect-args, shader textures (SRV/UAV), and heap exactness.
    for &draw in encoded_draws {
        if let Some(ct) = &draw.census_textures {
            ct.apply_to_pass(&mut access, census::note_texture_access);
        } else if draw.heap_slots.is_none() && draw.heap.is_some() {
            access.class = access.class.max(UnexactClass::W);
        }
        for (_, buf, offset) in &draw.vertex_buffers {
            let len = buf.len.saturating_sub(*offset);
            if let Some(br) = BufRange::new(buf.gpu_address.saturating_add(*offset), len) {
                access.buf_reads.push(br);
            }
        }
        match &draw.call {
            MetalDrawCall::DrawIndexed { index_buffer, index_buffer_offset, .. }
            | MetalDrawCall::DrawIndexedIndirect { index_buffer, index_buffer_offset, .. } => {
                let len = index_buffer.len.saturating_sub(*index_buffer_offset);
                if let Some(br) = BufRange::new(index_buffer.gpu_address.saturating_add(*index_buffer_offset), len) {
                    access.buf_reads.push(br);
                }
            }
            _ => {}
        }
        let (arg_r, cnt_r) = draw.call.indirect_arg_ranges();
        if let Some(r) = arg_r
            && r.start < r.end
        {
            access.args_reads.push(BufRange { start: r.start, end: r.end });
        }
        if let Some(r) = cnt_r
            && r.start < r.end
        {
            access.args_reads.push(BufRange { start: r.start, end: r.end });
        }
        for key in &draw.trace_uavs {
            if let super::super::metal_render_trace::WriteKey::Resource(res) = *key {
                let tex = census::texture_key(res, 0);
                if tex != 0 {
                    access.tex_writes.push(tex);
                    census::note_texture_access(tex);
                }
            }
        }
    }

    // Attachment stores occur at the end of the render pass, after all draw shader accesses.
    for (tex, resource, level, slice, plane, bytes, w, h, fmt) in stores {
        census::note_attachment_store(tex, resource, level, slice, plane, bytes, head, w, h, fmt);
    }

    census::push_pass(RecordedPass {
        cb_token: cb_token(cb),
        cb: 0,
        ord: pass_ord(cb, mark),
        kind: PassKind::Render,
        head,
        access,
    });
}

/// Records a standalone clear render pass (`ClearRtv` / `ClearDsv`).
pub(super) fn note_clear_pass(
    cb: &CommandBuffer,
    mark: Option<usize>,
    targets: &[&MetalTargetRef],
    depth: Option<&MetalTargetRef>,
    pass: &RenderPassDesc,
) {
    if !census::enabled() {
        return;
    }
    let mut access = PassAccess { class: UnexactClass::Exact, ..PassAccess::default() };
    for (slot, &t) in targets.iter().enumerate() {
        let tex = census::texture_key(t.resource, t.texture.texture.handle());
        let (w, h, _) = t.raster_extent();
        let fmt = t.format_view.map_or(t.texture.pixel, |(_, f)| f).0;
        access.tex_writes.push(tex);
        census::note_attachment_non_load(tex, t.level, t.slice, 0);
        if pass.colors.get(slot).and_then(Option::as_ref).is_some_and(|c| is_store(c.store_action)) {
            census::note_attachment_store(tex, t.resource, t.level, t.slice, 0, store_elide_bytes(t, 0), 0, w, h, fmt);
        }
    }
    if let Some(t) = depth {
        let tex = census::texture_key(t.resource, t.texture.texture.handle());
        let (w, h, _) = t.raster_extent();
        let fmt = t.texture.pixel.0;
        access.depth_writes.push(tex);
        if let Some(d) = &pass.depth {
            census::note_attachment_non_load(tex, t.level, t.slice, 0);
            if is_store(d.store_action) {
                census::note_attachment_store(tex, t.resource, t.level, t.slice, 0, store_elide_bytes(t, 0), 0, w, h, fmt);
            }
        }
        if let Some(s) = &pass.stencil {
            census::note_attachment_non_load(tex, t.level, t.slice, 1);
            if is_store(s.store_action) {
                census::note_attachment_store(tex, t.resource, t.level, t.slice, 1, store_elide_bytes(t, 1), 0, w, h, fmt);
            }
        }
    }
    census::push_pass(RecordedPass {
        cb_token: cb_token(cb),
        cb: 0,
        ord: pass_ord(cb, mark),
        kind: PassKind::Render,
        head: 0,
        access,
    });
}

/// Records a texture-copy blit encoder pass (`CopyTexture`, `CopyBufferToTexture`, `CopyTextureToBuffer`).
pub(super) fn note_texture_copy_blit(cb: &CommandBuffer, mark: Option<usize>, copies: &[&MetalOp]) {
    if !census::enabled() {
        return;
    }
    let mut access = PassAccess { class: UnexactClass::Exact, ..PassAccess::default() };
    for &op in copies {
        match op {
            MetalOp::CopyTexture { src, dst, .. } => {
                access.tex_reads.push(census::texture_key(src.resource_key, src.texture.handle()));
                access.tex_writes.push(census::texture_key(dst.resource_key, dst.texture.handle()));
            }
            MetalOp::CopyBufferToTexture { src, src_offset, bytes_per_image, size, dst, .. } => {
                let len = u64::from(*bytes_per_image).saturating_mul(size[2].max(1));
                if let Some(br) = BufRange::new(src.gpu_address.saturating_add(*src_offset), len) {
                    access.buf_reads.push(br);
                }
                access.tex_writes.push(census::texture_key(dst.resource_key, dst.texture.handle()));
            }
            MetalOp::CopyTextureToBuffer { src, dst, dst_offset, bytes_per_image, size, .. } => {
                access.tex_reads.push(census::texture_key(src.resource_key, src.texture.handle()));
                let len = u64::from(*bytes_per_image).saturating_mul(size[2].max(1));
                if let Some(br) = BufRange::new(dst.gpu_address.saturating_add(*dst_offset), len) {
                    access.buf_writes.push(br);
                }
            }
            _ => {}
        }
    }
    census::push_pass(RecordedPass {
        cb_token: cb_token(cb),
        cb: 0,
        ord: pass_ord(cb, mark),
        kind: PassKind::Blit,
        head: 0,
        access,
    });
}

/// Records a buffer-copy / write-buffer blit encoder pass (`CopyBuffer`, `WriteBuffer`).
pub(super) fn note_buffer_copy_blit(cb: &CommandBuffer, mark: Option<usize>, copies: &[&MetalOp]) {
    if !census::enabled() {
        return;
    }
    let mut access = PassAccess { class: UnexactClass::Exact, ..PassAccess::default() };
    for &op in copies {
        match op {
            MetalOp::CopyBuffer { src, src_offset, dst, dst_offset, len, .. } => {
                if let Some(br) = BufRange::new(src.gpu_address.saturating_add(*src_offset), *len) {
                    access.buf_reads.push(br);
                }
                if let Some(br) = BufRange::new(dst.gpu_address.saturating_add(*dst_offset), *len) {
                    access.buf_writes.push(br);
                }
            }
            MetalOp::WriteBuffer { dst, offset, bytes, .. } => {
                if let Some(br) = BufRange::new(dst.gpu_address.saturating_add(*offset), *bytes as u64) {
                    access.buf_writes.push(br);
                }
            }
            _ => {}
        }
    }
    census::push_pass(RecordedPass {
        cb_token: cb_token(cb),
        cb: 0,
        ord: pass_ord(cb, mark),
        kind: PassKind::Blit,
        head: 0,
        access,
    });
}
