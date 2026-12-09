//! `VICTORY_METAL_TBDR_PASS_DIET=1|shadow` (off by default): the TBDR
//! store plan ([`super::metal_render`]'s `TilePlan`) looks past draws that
//! provably never read a depth or stencil plane, so a pass's depth store
//! that a later full clear or discard overwrites stays on tile.
//!
//! The base plan and `VICTORY_METAL_TBDR_STORE_ELIDE`
//! ([`super::metal_tbdr_store_elide`]) stop at any draw: its shaders "may
//! sample any texture" ([`Blocker::Draw`]). For a depth texture the backend
//! already knows more. Depth synchronization must refresh every depth
//! texture a draw samples, so it resolves each draw's reachable views from
//! the submission's heap snapshot: the view heap's tracked depth views, the
//! shader's resolved image slots (`DepthImageSlots`) and the exact view-heap
//! slots (`heap_slots`). When those prove no view of the plane's texture or
//! of its guest resource is reachable ([`slots_blind`]), the draw cannot
//! observe the plane's bytes. A draw is looked past only when also:
//! - it binds no attachment that touches the plane (`Plane::touches`), and
//! - its shaders write no memory and no image (`TileOp::Draw::writes`).
//!
//! Every other op stops the scan as under `TBDR_STORE_ELIDE` (dispatches,
//! copies, resolves, upscales, ray tracing builds, partial clears, clears
//! of an alias, the end of the submission). Color planes are out of scope:
//! no view map bounds what a draw samples of a color texture. A texture the
//! guest reads back keeps its store before any of this runs, and no
//! submission with a light, depth-index or scene-writer trace plans with it
//! (their readbacks read attachments after a pass).
//!
//! `shadow` keeps every store and counts what `1` would skip. Both check
//! each skip against [`reference_dead`], written from per-op effects apart
//! from the scan; a disagreement counts as `mismatch` and keeps the store.
//!
//! TLA+ model, mutations and verdicts: `scripts/formal/tbdr_pass_diet/`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_submit_plan::{Plane, TileOp};
use super::metal_tbdr_store_elide::{Aspect, Blocker};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    /// Counts what `On` would skip; every store stays.
    Shadow,
    On,
}

fn parse(value: Option<&str>) -> Mode {
    match value {
        Some("1") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_TBDR_PASS_DIET").ok().as_deref());
        tracing::info!(?mode, "Metal TBDR depth stores look past draws that never read the plane (VICTORY_METAL_TBDR_PASS_DIET)");
        mode
    })
}

/// Whether a draw's reachable views provably include no view `names`
/// matches. `no_images`: the draw binds no view heap, or its shaders
/// provably use no image slot at all. Otherwise the heap's view map must be
/// known (`views_known`) and at least one complete slot list must exist:
/// the exact view-heap slots (`exact`), or both resolved image lists
/// (`reads`, `writes`). Every slot of every list that exists is checked.
pub(super) fn slots_blind(no_images: bool, views_known: bool, reads: Option<&[u32]>, writes: Option<&[u32]>,
    exact: Option<&[u32]>, mut names: impl FnMut(u32) -> bool) -> bool {
    if no_images {
        return true;
    }
    let complete = exact.is_some() || (reads.is_some() && writes.is_some());
    views_known && complete
        && !exact.into_iter().chain(reads).chain(writes).flatten().copied().any(&mut names)
}

/// Whether what a pass followed by `later` stores to `plane` is never read:
/// `Ok` when a full clear or a discard of it comes first, else the op that
/// may read it. `blind(i)` answers whether draw `later[i]` provably samples
/// no view of the plane's texture; it is asked only for draws that bind no
/// touching attachment and write no memory, in order, each at most once.
pub(super) fn store_verdict(later: &[TileOp], plane: &Plane, mut blind: impl FnMut(usize) -> bool) -> Result<(), Blocker> {
    for (i, op) in later.iter().enumerate() {
        match op {
            TileOp::Discard(scope) if scope.covers(plane) => return Ok(()),
            TileOp::Discard(_) | TileOp::Inert | TileOp::Order => {}
            TileOp::Clear { cleared, kept } => {
                if cleared.contains(plane) {
                    return Ok(());
                }
                if cleared.iter().chain(kept).any(|other| other.touches(plane)) {
                    return Err(Blocker::Clear);
                }
            }
            TileOp::AttachmentDraw { attachments } => {
                if attachments.iter().any(|other| other.touches(plane)) {
                    return Err(Blocker::Draw);
                }
            }
            TileOp::Draw { attachments, writes } => {
                if *writes || attachments.iter().any(|other| other.touches(plane)) || !blind(i) {
                    return Err(Blocker::Draw);
                }
            }
            TileOp::Other => return Err(Blocker::Other),
        }
    }
    Err(Blocker::End)
}

/// The store side by per-op effects: `sight[i]` is `Some(true)` only for a
/// draw proven blind to the plane's texture. A draw that writes memory may
/// write the plane, one that binds a touching attachment loads it, and one
/// not proven blind may sample it: each reads it. Only an exact full clear
/// or a covering discard ends its life, before the submission ends.
pub(super) fn reference_dead(later: &[TileOp], plane: &Plane, sight: &[Option<bool>]) -> bool {
    let touches = |planes: &[Plane]| planes.iter().any(|other| other.touches(plane));
    for (i, op) in later.iter().enumerate() {
        let reads = match op {
            TileOp::Inert | TileOp::Order => false,
            TileOp::Discard(scope) if scope.covers(plane) => return true,
            TileOp::Discard(_) => false,
            TileOp::Clear { cleared, kept } => {
                if touches(kept) {
                    true
                } else if cleared.contains(plane) {
                    return true;
                } else {
                    // A clear of a view or an alias writes some of it: strict.
                    touches(cleared)
                }
            }
            TileOp::AttachmentDraw { attachments } => touches(attachments),
            TileOp::Draw { attachments, writes } => {
                let proven = sight.get(i).copied().flatten() == Some(true);
                *writes || touches(attachments) || !proven
            }
            TileOp::Other => true,
        };
        if reads {
            return false;
        }
    }
    false
}

static STORE_DEPTH: AtomicU64 = AtomicU64::new(0);
static STORE_STENCIL: AtomicU64 = AtomicU64::new(0);
/// Skips that looked past at least one draw (the rest only past barriers,
/// which `TBDR_STORE_ELIDE` would also take).
static VIA_DRAWS: AtomicU64 = AtomicU64::new(0);
static DRAWS_PAST: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);
/// Draws asked about that were not proven blind.
static SEEN: AtomicU64 = AtomicU64::new(0);
static KEPT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static KEPT_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EVENTS: AtomicU64 = AtomicU64::new(0);

/// A depth or stencil store the base plan keeps: whether this lever skips
/// it (`true` only in [`Mode::On`]), with the counts. `bytes` is the
/// plane's store; `blind` as in [`store_verdict`].
pub(super) fn decide_store(mode: Mode, later: &[TileOp], plane: &Plane, aspect: Aspect, bytes: u64,
    mut blind: impl FnMut(usize) -> bool) -> bool {
    if mode == Mode::Off || aspect == Aspect::Color {
        return false;
    }
    let mut sight: Vec<Option<bool>> = Vec::new();
    let verdict = store_verdict(later, plane, |i| {
        let answer = blind(i);
        if sight.len() <= i {
            sight.resize(i + 1, None);
        }
        sight[i] = Some(answer);
        answer
    });
    match verdict {
        Ok(()) => {
            if !reference_dead(later, plane, &sight) {
                MISMATCH.fetch_add(1, Ordering::Relaxed);
                note();
                return false;
            }
            let past = sight.iter().filter(|s| **s == Some(true)).count() as u64;
            if aspect == Aspect::Stencil { &STORE_STENCIL } else { &STORE_DEPTH }.fetch_add(1, Ordering::Relaxed);
            if past != 0 {
                VIA_DRAWS.fetch_add(1, Ordering::Relaxed);
                DRAWS_PAST.fetch_add(past, Ordering::Relaxed);
            }
            BYTES.fetch_add(bytes, Ordering::Relaxed);
            note();
            mode == Mode::On
        }
        Err(blocker) => {
            if blocker == Blocker::Draw && sight.iter().any(|s| *s == Some(false)) {
                SEEN.fetch_add(1, Ordering::Relaxed);
            }
            KEPT[blocker as usize].fetch_add(1, Ordering::Relaxed);
            KEPT_BYTES[blocker as usize].fetch_add(bytes, Ordering::Relaxed);
            false
        }
    }
}

/// Logs the counts at powers of two of the skips counted.
fn note() {
    let events = EVENTS.fetch_add(1, Ordering::Relaxed) + 1;
    if events.is_power_of_two() {
        tracing::info!("{}", line());
    }
}

pub(super) fn line() -> String {
    let get = |n: &AtomicU64| n.load(Ordering::Relaxed);
    let kept = |b: Blocker| (get(&KEPT[b as usize]), get(&KEPT_BYTES[b as usize]) >> 20);
    let (draw, draw_mb) = kept(Blocker::Draw);
    let (other, other_mb) = kept(Blocker::Other);
    let (clear, clear_mb) = kept(Blocker::Clear);
    let (end, end_mb) = kept(Blocker::End);
    format!(
        "[vm-tbdr-pass-diet] mode={:?} store_elided_depth={} store_elided_stencil={} elided_via_draws={} draws_looked_past={} \
         bytes_saved={} saved_mb={} mismatch={} kept_draw={draw}/{draw_mb}MB kept_draw_sampling={} kept_other={other}/{other_mb}MB \
         kept_clear={clear}/{clear_mb}MB kept_end={end}/{end_mb}MB",
        mode(), get(&STORE_DEPTH), get(&STORE_STENCIL), get(&VIA_DRAWS), get(&DRAWS_PAST), get(&BYTES), get(&BYTES) >> 20,
        get(&MISMATCH), get(&SEEN),
    )
}

#[cfg(test)]
mod tests {
    use super::super::metal_submit_plan::{DiscardScope, overwritten_after};
    use super::super::metal_tbdr_store_elide as store_elide;
    use super::*;

    const Z: Plane = Plane { texture: 10, resource: 1, level: 0, slice: 0, plane: 0 };
    const S: Plane = Plane { texture: 10, resource: 1, level: 0, slice: 0, plane: 1 };
    const VIEW: Plane = Plane { texture: 11, resource: 1, level: 0, slice: 0, plane: 0 };
    const OTHER: Plane = Plane { texture: 20, resource: 2, level: 0, slice: 0, plane: 0 };

    fn full(planes: &[Plane]) -> TileOp {
        TileOp::Clear { cleared: planes.to_vec(), kept: Vec::new() }
    }
    fn draw(planes: &[Plane], writes: bool) -> TileOp {
        TileOp::Draw { attachments: planes.to_vec(), writes }
    }
    fn yes(_: usize) -> bool {
        true
    }
    fn no(_: usize) -> bool {
        false
    }

    #[test]
    fn switch_is_one_or_shadow() {
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some("shadow")), Mode::Shadow);
        for value in [None, Some("0"), Some(""), Some("true"), Some("Shadow"), Some(" 1")] {
            assert_eq!(parse(value), Mode::Off, "{value:?}");
        }
    }

    #[test]
    fn looks_past_blind_draws_into_other_attachments() {
        let ops = [TileOp::Order, draw(&[OTHER], false), TileOp::Order, draw(&[OTHER], false), full(&[Z])];
        // The base plan and TBDR_STORE_ELIDE stop at the first draw.
        assert!(!overwritten_after(&ops, &Z));
        assert_eq!(store_elide::store_verdict(&ops, &Z), Err(Blocker::Draw));
        assert_eq!(store_verdict(&ops, &Z, yes), Ok(()));
        let sight = [None, Some(true), None, Some(true), None];
        assert!(reference_dead(&ops, &Z, &sight));
        // A discard of the resource ends it too.
        let ops = [draw(&[OTHER], false), TileOp::Discard(DiscardScope { texture: 10, resource: 1, sub: None })];
        assert_eq!(store_verdict(&ops, &Z, yes), Ok(()));
    }

    #[test]
    fn a_draw_that_may_sample_writes_or_binds_the_plane_keeps_it() {
        let tail = full(&[Z]);
        assert_eq!(store_verdict(&[draw(&[OTHER], false), tail.clone()], &Z, no), Err(Blocker::Draw));
        assert_eq!(store_verdict(&[draw(&[OTHER], true), tail.clone()], &Z, yes), Err(Blocker::Draw));
        assert_eq!(store_verdict(&[draw(&[OTHER, Z], false), tail.clone()], &Z, yes), Err(Blocker::Draw));
        // A view of the same resource and the stencil of the subresource touch it.
        assert_eq!(store_verdict(&[draw(&[VIEW], false), tail.clone()], &Z, yes), Err(Blocker::Draw));
        assert_eq!(store_verdict(&[draw(&[S], false), full(&[S])], &S, yes), Err(Blocker::Draw));
        // Only draws reach `blind`, and only those that could pass.
        let mut asked = Vec::new();
        let ops = [TileOp::Order, draw(&[OTHER], true), tail];
        let _ = store_verdict(&ops, &Z, |i| { asked.push(i); true });
        assert!(asked.is_empty());
    }

    #[test]
    fn other_ops_partial_clears_and_the_end_keep_it() {
        assert_eq!(store_verdict(&[draw(&[OTHER], false), TileOp::Other, full(&[Z])], &Z, yes), Err(Blocker::Other));
        let partial = TileOp::Clear { cleared: Vec::new(), kept: vec![Z] };
        assert_eq!(store_verdict(&[partial, full(&[Z])], &Z, yes), Err(Blocker::Clear));
        // A depth-only clear does not end the stencil plane.
        assert_eq!(store_verdict(&[TileOp::Clear { cleared: vec![Z], kept: vec![S] }], &S, yes), Err(Blocker::Clear));
        assert_eq!(store_verdict(&[draw(&[OTHER], false)], &Z, yes), Err(Blocker::End));
        assert_eq!(store_verdict(&[], &Z, yes), Err(Blocker::End));
    }

    #[test]
    fn reference_disagrees_with_a_wrong_sight() {
        let ops = [draw(&[OTHER], false), full(&[Z])];
        assert!(!reference_dead(&ops, &Z, &[None, None]));
        assert!(!reference_dead(&ops, &Z, &[Some(false), None]));
        assert!(reference_dead(&ops, &Z, &[Some(true), None]));
        assert!(!reference_dead(&[draw(&[OTHER], true), full(&[Z])], &Z, &[Some(true), None]));
    }

    #[test]
    fn decide_counts_and_only_on_skips() {
        let ops = [draw(&[OTHER], false), full(&[Z])];
        assert!(!decide_store(Mode::Off, &ops, &Z, Aspect::Depth, 64, yes));
        assert!(!decide_store(Mode::On, &ops, &Z, Aspect::Color, 64, yes));
        assert!(!decide_store(Mode::Shadow, &ops, &Z, Aspect::Depth, 64, yes));
        assert!(decide_store(Mode::On, &ops, &Z, Aspect::Depth, 64, yes));
        assert!(!decide_store(Mode::On, &ops, &Z, Aspect::Depth, 64, no));
        let line = line();
        assert!(line.contains("mismatch=0"), "{line}");
        assert!(line.starts_with("[vm-tbdr-pass-diet] "), "{line}");
    }

    #[test]
    fn slots_prove_blindness_only_with_a_complete_list() {
        let names_7 = |slot: u32| slot == 7;
        assert!(slots_blind(true, false, None, None, None, names_7));
        // Views unknown: no proof.
        assert!(!slots_blind(false, false, Some(&[1]), Some(&[]), Some(&[1]), names_7));
        // No complete list: no proof.
        assert!(!slots_blind(false, true, None, None, None, names_7));
        assert!(!slots_blind(false, true, Some(&[1]), None, None, names_7));
        assert!(!slots_blind(false, true, None, Some(&[1]), None, names_7));
        // Complete and clean.
        assert!(slots_blind(false, true, Some(&[1, 2]), Some(&[3]), None, names_7));
        assert!(slots_blind(false, true, None, None, Some(&[1, 2]), names_7));
        assert!(slots_blind(false, true, None, Some(&[3]), Some(&[1, 2]), names_7));
        // Any list naming the texture: not blind.
        assert!(!slots_blind(false, true, Some(&[7]), Some(&[]), None, names_7));
        assert!(!slots_blind(false, true, Some(&[]), Some(&[7]), None, names_7));
        assert!(!slots_blind(false, true, None, None, Some(&[1, 7]), names_7));
        assert!(!slots_blind(false, true, Some(&[7]), None, Some(&[1]), names_7));
    }
}
