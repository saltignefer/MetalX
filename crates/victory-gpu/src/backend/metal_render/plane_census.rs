//! The planes of one draw pass for `VICTORY_METAL_TBDR_PLANE_CENSUS`
//! ([`super::super::metal_tbdr_plane_census`]).

use victory_metal::render::{RenderPassColor, RenderPassDesc};
use victory_metal::sys;

use super::super::metal_tbdr_plane_census::{Plane, PlaneKind, note_pass};
use super::{MetalDrawCmd, MetalOp, MetalTargetRef, gpu_profile};

fn loads(action: sys::WMTLoadAction) -> bool {
    action == sys::WMTLoadAction::WMTLoadActionLoad
}

fn clears(action: sys::WMTLoadAction) -> bool {
    action == sys::WMTLoadAction::WMTLoadActionClear
}

fn stores(action: sys::WMTStoreAction) -> bool {
    action == sys::WMTStoreAction::WMTStoreActionStore || action == sys::WMTStoreAction::WMTStoreActionStoreAndMultisampleResolve
}

/// The bytes the `mask` slots of a pass (`colors`, attachments of
/// `targets`) load and store: what binding nothing for them saves
/// (`VICTORY_METAL_TBDR_TRIM_COLOR`).
pub(super) fn slot_bytes(colors: &[Option<RenderPassColor>], targets: &[Option<MetalTargetRef>], mask: u8) -> u64 {
    colors.iter().zip(targets).enumerate().take(8)
        .filter(|&(slot, _)| mask & 1 << slot != 0)
        .map(|(_, pair)| match pair {
            (Some(color), Some(target)) => {
                let bytes = super::clear_forward::load_bytes(target);
                u64::from(loads(color.load_action)) * bytes + u64::from(stores(color.store_action)) * bytes
            }
            _ => 0,
        })
        .sum()
}

/// Counts the planes `pass` (the attachments of `first`, the pass's first
/// draw) loads or stores, and whether a draw of `ops` writes each.
pub(super) fn note(pass: &RenderPassDesc, first: &MetalDrawCmd, ops: &[&MetalOp]) {
    let draws = || ops.iter().filter_map(|op| match op {
        MetalOp::Draw(draw) => Some(draw),
        _ => None,
    });
    let mut planes = Vec::with_capacity(pass.colors.len() + 2);
    for (slot, (color, target)) in pass.colors.iter().zip(&first.targets).enumerate() {
        let (Some(color), Some(target)) = (color, target) else { continue };
        planes.push(Plane {
            kind: PlaneKind::Color,
            bytes: super::clear_forward::load_bytes(target),
            load: loads(color.load_action),
            cleared: clears(color.load_action),
            store: stores(color.store_action),
            written: draws().any(|draw| draw.pso.color_writes.checked_shr(slot as u32).is_some_and(|bits| bits & 1 != 0)),
        });
    }
    if let Some(target) = &first.depth {
        let bytes = |aspect| {
            let (width, height, samples) = target.raster_extent();
            u64::from(width) * u64::from(height) * u64::from(samples)
                * u64::from(gpu_profile::plane_bytes(target.texture.pixel.0, aspect))
        };
        if let Some(depth) = &pass.depth {
            planes.push(Plane {
                kind: PlaneKind::Depth,
                bytes: bytes(gpu_profile::DEPTH),
                load: loads(depth.load_action),
                cleared: clears(depth.load_action),
                store: stores(depth.store_action),
                written: draws().any(|draw| draw.pso.depth_write),
            });
        }
        if let Some(stencil) = &pass.stencil {
            planes.push(Plane {
                kind: PlaneKind::Stencil,
                bytes: bytes(gpu_profile::STENCIL),
                load: loads(stencil.load_action),
                cleared: clears(stencil.load_action),
                store: stores(stencil.store_action),
                written: draws().any(|draw| draw.pso.stencil_write),
            });
        }
    }
    note_pass(&planes);
}
