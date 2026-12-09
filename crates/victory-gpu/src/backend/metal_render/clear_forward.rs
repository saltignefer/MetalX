//! What the ops of a draw submission do to color planes, for
//! `VICTORY_METAL_TBDR_LOAD_ELIDE` ([`super::super::metal_clear_forward`]).

use victory_metal::sys;

use super::super::metal_clear_forward::ForwardOp;
use super::super::metal_submit_plan::DiscardScope;
use super::{MetalOp, MetalTargetRef, gpu_profile};

/// What `op` may do to color planes ([`ForwardOp`]).
pub(super) fn forward_op(op: &MetalOp) -> ForwardOp {
    match op {
        // A trimmed texture's levels are not the guest's: no forward.
        MetalOp::ClearRtv { target, color } if target.texture.alloc_first_mip == 0 => {
            ForwardOp::Clear { plane: target.plane(0), view: view(target), color: *color }
        }
        MetalOp::ClearRtv { target, .. } | MetalOp::ClearRects { target, .. } => {
            ForwardOp::Touches(vec![target.plane(0), target.plane(1)])
        }
        MetalOp::ClearDsv { target, .. } => ForwardOp::Touches(target.depth_planes().collect()),
        MetalOp::Discard { resource, texture, subresource } => {
            ForwardOp::Discard(DiscardScope { texture: texture.texture.handle(), resource: *resource, sub: *subresource })
        }
        MetalOp::Draw(draw) if !draw.pso.writes_shader_memory && !draw.writes_image() => ForwardOp::Touches(
            draw.targets.iter().flatten().map(|target| target.plane(0))
                .chain(draw.depth.iter().flat_map(MetalTargetRef::depth_planes))
                .collect(),
        ),
        MetalOp::Compute(cmd) if !cmd.pso.image_stores
            && cmd.shader.access_summary.get().and_then(Option::as_ref).is_some_and(|s| !s.writes_texture) => ForwardOp::Passive,
        MetalOp::UavBarrier(_)
        | MetalOp::ResolveUnread { .. }
        | MetalOp::Write { .. }
        | MetalOp::WriteBuffer { .. }
        | MetalOp::CopyBuffer { .. }
        | MetalOp::CopyTextureToBuffer { .. } => ForwardOp::Passive,
        _ => ForwardOp::Opaque,
    }
}

/// The attachment view of a color target (0: its texture).
pub(super) fn view(target: &MetalTargetRef) -> sys::obj_handle_t {
    target.format_view.map_or(0, |(view, _)| view)
}

/// The modelled load bytes of color target `target` (its raster extent).
pub(super) fn load_bytes(target: &MetalTargetRef) -> u64 {
    let (width, height, samples) = target.raster_extent();
    u64::from(width) * u64::from(height) * u64::from(samples)
        * u64::from(gpu_profile::plane_bytes(target.attachment_pixel().0, gpu_profile::COLOR))
}
