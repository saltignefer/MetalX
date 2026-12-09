//! `VICTORY_METAL_TBDR_LOAD_ELIDE=1` (off by default): a draw pass that
//! would load a color attachment whose whole contents a full clear set, with
//! no op since that may have written it, clears it to that value instead
//! (`MTLLoadActionClear`). The tiles start with the bits the load would
//! read, without reading them. The clear itself still runs and stores, so
//! every op in between reads what it read before.
//!
//! What may write the plane, scanning back from the pass
//! ([`forwarded_clear`]): a clear of it through another view, a partial
//! clear, a draw into it or one that writes shader memory, a dispatch that
//! may store to a texture, a discard, and every op this does not classify
//! (copies to textures, resolves, waits on other queues, ray tracing
//! builds). Buffer writes pass: under D3D12 a buffer aliasing a render
//! target leaves it undefined until it is cleared, discarded or copied
//! again, the rule `metal_ccs_hazards` also takes for `writes_no_texture`.
//!
//! Z3 model, mutations and verdicts:
//! `ergo-wave/d-veha12-wave12/formal/tbdr-load-elision/` (`MAP.md`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_submit_plan::{DiscardScope, Plane, TILE_LOOKBACK};

/// A Metal object handle (`victory_metal::sys::obj_handle_t`).
type Handle = u64;

/// What an op of a submission may do to the contents of a color plane.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum ForwardOp {
    /// A clear of all of `plane` through the attachment `view` (0: the
    /// texture itself) to `color`.
    Clear { plane: Plane, view: Handle, color: [f64; 4] },
    /// May write these planes and no other texture.
    Touches(Vec<Plane>),
    /// Leaves the planes it covers undefined.
    Discard(DiscardScope),
    /// May write any texture.
    Opaque,
    /// Writes no texture.
    Passive,
}

/// The value the pass after the ops `earlier` may clear `plane`, bound
/// through `view`, to instead of loading it: the color of the last full
/// clear of it through the same view, when no op since may have written
/// it. Only the last [`TILE_LOOKBACK`] ops are looked at.
pub(super) fn forwarded_clear(earlier: &[ForwardOp], plane: &Plane, view: Handle) -> Option<[f64; 4]> {
    for op in earlier.iter().rev().take(TILE_LOOKBACK) {
        match op {
            // Through another view the stored bits are another format's.
            ForwardOp::Clear { plane: cleared, view: through, color } if cleared == plane => {
                return (*through == view).then_some(*color);
            }
            ForwardOp::Clear { plane: other, .. } if other.touches(plane) => return None,
            ForwardOp::Touches(planes) if planes.iter().any(|other| other.touches(plane)) => return None,
            // The scope of a discard is not narrowed by `Plane::touches`: any
            // discard of its texture or resource stops the scan.
            ForwardOp::Discard(scope) if scope.texture == plane.texture || scope.resource == plane.resource => return None,
            ForwardOp::Opaque => return None,
            ForwardOp::Clear { .. } | ForwardOp::Touches(_) | ForwardOp::Discard(_) | ForwardOp::Passive => {}
        }
    }
    None
}

fn parse(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `VICTORY_METAL_TBDR_LOAD_ELIDE=1`: see the module docs.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_TBDR_LOAD_ELIDE").ok().as_deref());
        tracing::info!(on, "Metal draw passes clear color attachments a full clear left unchanged instead of loading them (VICTORY_METAL_TBDR_LOAD_ELIDE)");
        on
    })
}

static FOLDED: AtomicU64 = AtomicU64::new(0);
static BYTES_SAVED: AtomicU64 = AtomicU64::new(0);

/// A load of `bytes` turned into a clear; the totals are logged at powers of
/// two of the loads folded.
pub(super) fn note_folded(bytes: u64) {
    let folded = FOLDED.fetch_add(1, Ordering::Relaxed) + 1;
    let saved = BYTES_SAVED.fetch_add(bytes, Ordering::Relaxed) + bytes;
    if folded.is_power_of_two() {
        tracing::info!("[vm-tbdr-load-elide] tbdr_load_folded={folded} tbdr_load_bytes_saved={saved}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: Plane = Plane { texture: 10, resource: 1, level: 0, slice: 0, plane: 0 };
    const RED: [f64; 4] = [1.0, 0.0, 0.0, 1.0];
    const BLUE: [f64; 4] = [0.0, 0.0, 1.0, 1.0];

    fn clear(plane: Plane, view: Handle, color: [f64; 4]) -> ForwardOp {
        ForwardOp::Clear { plane, view, color }
    }

    fn with(texture: u64, resource: usize, level: u16) -> Plane {
        Plane { texture, resource, level, ..T }
    }

    #[test]
    fn full_attachment_clear_folds() {
        assert_eq!(forwarded_clear(&[clear(T, 0, RED)], &T, 0), Some(RED));
        // The last clear decides (Z3 M7_oldest_clear).
        assert_eq!(forwarded_clear(&[clear(T, 0, RED), clear(T, 0, BLUE)], &T, 0), Some(BLUE));
    }

    #[test]
    fn passive_ops_and_other_subresources_pass() {
        // A read of the plane (a read-only dispatch, a buffer write, a
        // barrier) and a clear of another level of its texture leave it
        // as cleared (Z3 W2_forward_across_ops).
        let ops = [clear(T, 0, RED), ForwardOp::Passive, clear(with(10, 1, 1), 0, BLUE),
            ForwardOp::Touches(vec![with(11, 2, 0)])];
        assert_eq!(forwarded_clear(&ops, &T, 0), Some(RED));
    }

    #[test]
    fn partial_clear_does_not_fold() {
        // `ClearRects` (a scissored, sub-rect clear) keeps the pixels outside (Z3 M1).
        assert_eq!(forwarded_clear(&[ForwardOp::Touches(vec![T])], &T, 0), None);
        assert_eq!(forwarded_clear(&[clear(T, 0, RED), ForwardOp::Touches(vec![T])], &T, 0), None);
    }

    #[test]
    fn draw_into_the_plane_or_writing_memory_stops_the_fold() {
        // Any draw into it, scissored, blended or masked alike (Z3 M2).
        assert_eq!(forwarded_clear(&[clear(T, 0, RED), ForwardOp::Touches(vec![with(20, 3, 0), T])], &T, 0), None);
        // A draw whose shaders write memory, or a dispatch with image stores (Z3 M3).
        assert_eq!(forwarded_clear(&[clear(T, 0, RED), ForwardOp::Opaque], &T, 0), None);
    }

    #[test]
    fn another_view_or_an_alias_stops_the_fold() {
        // Cleared through its sRGB twin, loaded through the texture (Z3 M4).
        assert_eq!(forwarded_clear(&[clear(T, 7, RED)], &T, 0), None);
        assert_eq!(forwarded_clear(&[clear(T, 7, RED)], &T, 7), Some(RED));
        // Another texture of the same resource shares its memory (Z3 M5).
        assert_eq!(forwarded_clear(&[clear(T, 0, RED), clear(with(12, 1, 0), 0, BLUE)], &T, 0), None);
        assert_eq!(forwarded_clear(&[clear(T, 0, RED), ForwardOp::Touches(vec![with(10, 9, 0)])], &T, 0), None);
    }

    #[test]
    fn discards_stop_the_fold() {
        let discard = |texture, resource| ForwardOp::Discard(DiscardScope { texture, resource, sub: Some((1, 0)) });
        assert_eq!(forwarded_clear(&[clear(T, 0, RED), discard(10, 1)], &T, 0), None);
        assert_eq!(forwarded_clear(&[clear(T, 0, RED), discard(11, 2)], &T, 0), Some(RED));
    }

    #[test]
    fn depth_planes_and_unknown_history_load() {
        // A depth-read-only pass: the depth plane of a target is never a
        // color clear, and only `ClearRtv` makes a `Clear`.
        let depth = Plane { plane: 0, ..with(30, 4, 0) };
        assert_eq!(forwarded_clear(&[ForwardOp::Touches(vec![depth, Plane { plane: 1, ..depth }])], &depth, 0), None);
        assert_eq!(forwarded_clear(&[], &T, 0), None);
        assert_eq!(forwarded_clear(&[ForwardOp::Passive], &T, 0), None);
    }

    #[test]
    fn lookback_is_bounded() {
        let mut ops = vec![clear(T, 0, RED)];
        ops.extend(std::iter::repeat_n(ForwardOp::Passive, TILE_LOOKBACK));
        assert_eq!(forwarded_clear(&ops, &T, 0), None);
        ops.remove(1);
        assert_eq!(forwarded_clear(&ops, &T, 0), Some(RED));
    }

    #[test]
    fn switch_is_opt_in() {
        assert!(parse(Some("1")));
        for value in [None, Some("0"), Some(""), Some("true")] {
            assert!(!parse(value), "{value:?}");
        }
    }
}
