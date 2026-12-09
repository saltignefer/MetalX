//! `VICTORY_METAL_TBDR_STORE_ELIDE=1|shadow` (off by default): the TBDR
//! store and load plan of a submission ([`super::metal_render`]'s
//! `TilePlan`) looks past the ops that read and write no texture contents,
//! the guest's barriers and depth transitions ([`TileOp::Order`]).
//!
//! The plan already skips the store of a plane a full clear or a discard
//! overwrites before anything may read it, and the load of a plane a
//! discard left undefined. Both scans stopped at every barrier, and a
//! barrier sits between nearly every two passes. A barrier encodes a memory
//! barrier or a hazard boundary; a `DepthToNative` only notes the resource
//! for the next native depth user (`uav_exit`). Neither reads the plane, so
//! a store found dead past them is still dead, and neither writes it, so a
//! plane a discard left undefined is still undefined past them.
//!
//! What still keeps a store ([`Blocker`]): any draw that binds the plane
//! or may sample any texture, any other op (dispatches, copies, resolves,
//! upscales, ray tracing builds), a partial clear or a clear of an alias,
//! and the end of the submission (present, readback and the next
//! submission are past it). `Wait` and `Write` never reach a plan: the
//! queue splits submissions at them.
//!
//! `shadow` keeps every action as it was and counts what `1` would skip.
//! Both check each skip against [`reference_dead`] and
//! [`reference_undefined`], written apart from the scans; a disagreement
//! counts as `mismatch` and keeps the store or load.
//!
//! TLA+ model, mutations and verdicts: `scripts/formal/tbdr_store_elide/`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_submit_plan::{Plane, TILE_LOOKBACK, TileOp};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    /// Counts what `On` would skip; every action stays.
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
        let mode = parse(std::env::var("VICTORY_METAL_TBDR_STORE_ELIDE").ok().as_deref());
        tracing::info!(?mode, "Metal TBDR stores and loads look past barriers and depth transitions (VICTORY_METAL_TBDR_STORE_ELIDE)");
        mode
    })
}

/// The first op after a pass that may observe what it stores to a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Blocker {
    /// A draw binding the plane or one that may sample any texture.
    Draw,
    /// A dispatch, copy, resolve, upscale or ray tracing build.
    Other,
    /// A partial clear of the plane, or a clear of a view or alias of it.
    Clear,
    /// The end of the submission.
    End,
}

/// Whether what a pass followed by `later` stores to `plane` is never read,
/// looking past [`TileOp::Order`]: `Ok` when a full clear or a discard of
/// it comes first, else the op that may read it.
pub(super) fn store_verdict(later: &[TileOp], plane: &Plane) -> Result<(), Blocker> {
    for op in later {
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
            // Planned only with VICTORY_METAL_DONTCARE_SKIP_DRAW: it binds no resource.
            TileOp::AttachmentDraw { attachments } => {
                if attachments.iter().any(|other| other.touches(plane)) {
                    return Err(Blocker::Draw);
                }
            }
            TileOp::Draw { .. } => return Err(Blocker::Draw),
            TileOp::Other => return Err(Blocker::Other),
        }
    }
    Err(Blocker::End)
}

/// Whether `plane` is undefined when a pass after `earlier` loads it,
/// looking past [`TileOp::Order`]: a discard covers it and no op since may
/// have written it. Only the last [`TILE_LOOKBACK`] ops are looked at.
pub(super) fn load_undefined(earlier: &[TileOp], plane: &Plane) -> bool {
    for op in earlier.iter().rev().take(TILE_LOOKBACK) {
        match op {
            TileOp::Discard(scope) if scope.covers(plane) => return true,
            TileOp::Discard(_) | TileOp::Inert | TileOp::Order => {}
            TileOp::Clear { cleared, kept } => {
                if cleared.iter().chain(kept).any(|other| other.touches(plane)) {
                    return false;
                }
            }
            TileOp::Draw { attachments, writes } => {
                if *writes || attachments.iter().any(|other| other.touches(plane)) {
                    return false;
                }
            }
            TileOp::AttachmentDraw { attachments } => {
                if attachments.iter().any(|other| other.touches(plane)) {
                    return false;
                }
            }
            TileOp::Other => return false,
        }
    }
    false
}

/// What `op` may do to the bytes of `plane`, from the op's own definition.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Effect {
    /// Neither reads nor writes them.
    None,
    /// May read them (and write them).
    Read,
    /// Writes every byte without reading any.
    Overwrite,
    /// Leaves them undefined.
    Undefine,
    /// May write some of them without reading them.
    Write,
}

fn effect(op: &TileOp, plane: &Plane) -> Effect {
    let any = |planes: &[Plane]| planes.iter().any(|other| other.touches(plane));
    match op {
        TileOp::Inert | TileOp::Order => Effect::None,
        TileOp::Discard(scope) => if scope.covers(plane) { Effect::Undefine } else { Effect::None },
        // Only an exact full clear writes every byte; one of a view or an
        // alias writes some, and a kept plane is loaded.
        TileOp::Clear { cleared, kept } => {
            if any(kept) {
                Effect::Read
            } else if cleared.contains(plane) {
                Effect::Overwrite
            } else if any(cleared) {
                Effect::Write
            } else {
                Effect::None
            }
        }
        TileOp::AttachmentDraw { attachments } => if any(attachments) { Effect::Read } else { Effect::None },
        // A draw's shaders may sample any texture; one that writes memory
        // may write it too.
        TileOp::Draw { .. } | TileOp::Other => Effect::Read,
    }
}

/// The store side by effects: no op may read `plane` before one overwrites
/// or undefines all of it, and that happens before the submission ends.
pub(super) fn reference_dead(later: &[TileOp], plane: &Plane) -> bool {
    for op in later {
        match effect(op, plane) {
            Effect::Overwrite | Effect::Undefine => return true,
            Effect::Read => return false,
            // A partial write before an overwrite: the store still lands
            // first, but no reader sees either. Stay strict and keep it.
            Effect::Write => return false,
            Effect::None => {}
        }
    }
    false
}

/// The load side by effects: the newest op that may define any byte of
/// `plane` (within the lookback) is a discard of it. Reading does not
/// define it; a draw whose shaders write memory may write any texture.
pub(super) fn reference_undefined(earlier: &[TileOp], plane: &Plane) -> bool {
    for op in earlier.iter().rev().take(TILE_LOOKBACK) {
        let any = |planes: &[Plane]| planes.iter().any(|other| other.touches(plane));
        let defines = match op {
            TileOp::Discard(scope) if scope.covers(plane) => return true,
            TileOp::Discard(_) | TileOp::Inert | TileOp::Order => false,
            TileOp::Clear { cleared, kept } => any(cleared) || any(kept),
            TileOp::Draw { attachments, writes } => *writes || any(attachments),
            TileOp::AttachmentDraw { attachments } => any(attachments),
            TileOp::Other => true,
        };
        if defines {
            return false;
        }
    }
    false
}

/// Which plane of an attachment a decision is about, for the counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Aspect {
    Color,
    Depth,
    Stencil,
}

static STORE_COLOR: AtomicU64 = AtomicU64::new(0);
static STORE_DEPTH: AtomicU64 = AtomicU64::new(0);
static STORE_STENCIL: AtomicU64 = AtomicU64::new(0);
static LOAD: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);
static KEPT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static KEPT_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EVENTS: AtomicU64 = AtomicU64::new(0);

/// A store the base plan keeps: whether this lever skips it (`true` only
/// in [`Mode::On`]), with the counts. `bytes` is the plane's store.
pub(super) fn decide_store(mode: Mode, later: &[TileOp], plane: &Plane, aspect: Aspect, bytes: u64) -> bool {
    match store_verdict(later, plane) {
        Ok(()) => {
            if !reference_dead(later, plane) {
                MISMATCH.fetch_add(1, Ordering::Relaxed);
                note();
                return false;
            }
            match aspect {
                Aspect::Color => &STORE_COLOR,
                Aspect::Depth => &STORE_DEPTH,
                Aspect::Stencil => &STORE_STENCIL,
            }.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(bytes, Ordering::Relaxed);
            note();
            mode == Mode::On
        }
        Err(blocker) => {
            KEPT[blocker as usize].fetch_add(1, Ordering::Relaxed);
            KEPT_BYTES[blocker as usize].fetch_add(bytes, Ordering::Relaxed);
            false
        }
    }
}

/// A load the base plan keeps: whether this lever skips it (`true` only in
/// [`Mode::On`]). `earlier` starts at a discard.
pub(super) fn decide_load(mode: Mode, earlier: &[TileOp], plane: &Plane, bytes: u64) -> bool {
    if !load_undefined(earlier, plane) {
        return false;
    }
    if !reference_undefined(earlier, plane) {
        MISMATCH.fetch_add(1, Ordering::Relaxed);
        note();
        return false;
    }
    LOAD.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(bytes, Ordering::Relaxed);
    note();
    mode == Mode::On
}

/// Logs the counts at powers of two of the decisions counted.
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
        "[vm-tbdr-store-elide] mode={:?} store_elided_color={} store_elided_depth={} store_elided_stencil={} load_elided={} \
         bytes_saved={} mismatch={} kept_draw={draw}/{draw_mb}MB kept_other={other}/{other_mb}MB \
         kept_clear={clear}/{clear_mb}MB kept_end={end}/{end_mb}MB",
        mode(), get(&STORE_COLOR), get(&STORE_DEPTH), get(&STORE_STENCIL), get(&LOAD), get(&BYTES), get(&MISMATCH),
    )
}

#[cfg(test)]
mod tests {
    use super::super::metal_submit_plan::{DiscardScope, discarded_before, overwritten_after};
    use super::*;

    const RT: Plane = Plane { texture: 10, resource: 1, level: 0, slice: 0, plane: 0 };

    fn plane(texture: u64, resource: usize, level: u16, slice: u16, plane: u8) -> Plane {
        Plane { texture, resource, level, slice, plane }
    }
    fn full(planes: &[Plane]) -> TileOp {
        TileOp::Clear { cleared: planes.to_vec(), kept: Vec::new() }
    }
    fn partial(planes: &[Plane]) -> TileOp {
        TileOp::Clear { cleared: Vec::new(), kept: planes.to_vec() }
    }
    fn draw(planes: &[Plane], writes: bool) -> TileOp {
        TileOp::Draw { attachments: planes.to_vec(), writes }
    }
    fn discard(texture: u64, resource: usize, sub: Option<(u16, u16)>) -> TileOp {
        TileOp::Discard(DiscardScope { texture, resource, sub })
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
    fn stores_look_past_barriers_and_depth_transitions() {
        // The base plan stops at them; this one reaches the clear or discard.
        let ops = [TileOp::Order, TileOp::Inert, TileOp::Order, full(&[RT])];
        assert!(!overwritten_after(&ops, &RT));
        assert_eq!(store_verdict(&ops, &RT), Ok(()));
        assert_eq!(store_verdict(&[TileOp::Order, discard(10, 1, Some((0, 0)))], &RT), Ok(()));
        // A discard of another mip passes; one of the whole resource ends it.
        assert_eq!(store_verdict(&[discard(10, 1, Some((1, 0))), TileOp::Order, discard(10, 1, None)], &RT), Ok(()));
    }

    #[test]
    fn every_possible_reader_keeps_the_store() {
        let other = plane(20, 2, 0, 0, 0);
        // A draw into another target may sample it, writing memory or not.
        for reader in [draw(&[other], false), draw(&[other], true), draw(&[RT], false)] {
            assert_eq!(store_verdict(&[TileOp::Order, reader, full(&[RT])], &RT), Err(Blocker::Draw));
        }
        assert_eq!(store_verdict(&[TileOp::Order, TileOp::Other, full(&[RT])], &RT), Err(Blocker::Other));
        // A partial (scissored) clear loads it.
        assert_eq!(store_verdict(&[TileOp::Order, partial(&[RT]), full(&[RT])], &RT), Err(Blocker::Clear));
        // A clear through another texture of the resource, or another resource of the texture.
        for alias in [plane(11, 1, 0, 0, 0), plane(10, 9, 0, 0, 0)] {
            assert_eq!(store_verdict(&[full(&[alias]), full(&[RT])], &RT), Err(Blocker::Clear));
        }
        // Nothing overwrites it before the submission ends.
        assert_eq!(store_verdict(&[TileOp::Order], &RT), Err(Blocker::End));
        assert_eq!(store_verdict(&[], &RT), Err(Blocker::End));
    }

    #[test]
    fn depth_and_stencil_planes_are_apart() {
        let depth = plane(30, 3, 0, 0, 0);
        let stencil = plane(30, 3, 0, 0, 1);
        // A depth-only clear keeps (loads) the stencil plane.
        let clear_depth = TileOp::Clear { cleared: vec![depth], kept: vec![stencil] };
        assert_eq!(store_verdict(&[TileOp::Order, clear_depth.clone()], &depth), Ok(()));
        assert_eq!(store_verdict(&[TileOp::Order, clear_depth], &stencil), Err(Blocker::Clear));
        // Another slice of the same texture is another subresource.
        assert_eq!(store_verdict(&[full(&[plane(30, 3, 0, 1, 0)]), TileOp::Order, full(&[depth])], &depth), Ok(()));
    }

    #[test]
    fn loads_look_past_barriers_only_after_a_covering_discard() {
        let ops = [discard(10, 1, None), TileOp::Order, TileOp::Inert];
        assert!(!discarded_before(&ops, &RT));
        assert!(load_undefined(&ops, &RT));
        // A write of the plane or of memory since defines it.
        for writer in [draw(&[RT], false), draw(&[plane(20, 2, 0, 0, 0)], true), TileOp::Other, partial(&[RT]), full(&[RT])] {
            assert!(!load_undefined(&[discard(10, 1, None), TileOp::Order, writer], &RT));
        }
        // A discard of another subresource or a barrier alone defines nothing.
        assert!(!load_undefined(&[discard(10, 1, Some((1, 0))), TileOp::Order], &RT));
        assert!(!load_undefined(&[TileOp::Order], &RT));
    }

    #[test]
    fn load_lookback_is_bounded() {
        let mut ops = vec![discard(10, 1, None)];
        ops.extend(std::iter::repeat_n(TileOp::Order, TILE_LOOKBACK));
        assert!(!load_undefined(&ops, &RT));
        ops.pop();
        assert!(load_undefined(&ops, &RT));
    }

    /// A small deterministic generator for the agreement checks.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
        fn plane(&mut self) -> Plane {
            // Two textures, two resources (aliases), two mips, two planes.
            plane(10 + self.next(2), 1 + self.next(2) as usize, self.next(2) as u16, 0, self.next(2) as u8)
        }
        fn op(&mut self) -> TileOp {
            match self.next(9) {
                0 => TileOp::Order,
                1 => TileOp::Inert,
                2 => TileOp::Other,
                3 => draw(&[self.plane()], self.next(2) == 0),
                4 => TileOp::AttachmentDraw { attachments: vec![self.plane()] },
                5 => full(&[self.plane()]),
                // A depth-only or stencil-only clear: the other plane of the subresource is kept.
                6 => {
                    let p = self.plane();
                    let (cleared, kept) = (Plane { plane: 0, ..p }, Plane { plane: 1, ..p });
                    if self.next(2) == 0 {
                        TileOp::Clear { cleared: vec![cleared], kept: vec![kept] }
                    } else {
                        TileOp::Clear { cleared: vec![kept], kept: vec![cleared] }
                    }
                }
                7 => partial(&[self.plane()]),
                _ => {
                    let p = self.plane();
                    discard(p.texture, p.resource, (self.next(2) == 0).then_some((p.level, 0)))
                }
            }
        }
    }

    #[test]
    fn scans_agree_with_the_effect_reference_and_extend_the_base_plan() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..200_000 {
            let len = rng.next(7) as usize;
            let ops: Vec<TileOp> = (0..len).map(|_| rng.op()).collect();
            let target = rng.plane();
            let dead = store_verdict(&ops, &target).is_ok();
            assert_eq!(dead, reference_dead(&ops, &target), "{ops:?} {target:?}");
            // Monotone: what the base plan skips, this one skips.
            if overwritten_after(&ops, &target) {
                assert!(dead, "{ops:?} {target:?}");
            }
            // Without barriers it is the base plan.
            if !ops.contains(&TileOp::Order) {
                assert_eq!(dead, overwritten_after(&ops, &target), "{ops:?} {target:?}");
                assert_eq!(load_undefined(&ops, &target), discarded_before(&ops, &target), "{ops:?} {target:?}");
            }
            assert_eq!(load_undefined(&ops, &target), reference_undefined(&ops, &target), "{ops:?} {target:?}");
            if discarded_before(&ops, &target) {
                assert!(load_undefined(&ops, &target), "{ops:?} {target:?}");
            }
        }
    }

    #[test]
    fn shadow_counts_but_keeps_and_on_skips() {
        let ops = [TileOp::Order, full(&[RT])];
        assert!(!decide_store(Mode::Shadow, &ops, &RT, Aspect::Color, 64));
        assert!(decide_store(Mode::On, &ops, &RT, Aspect::Color, 64));
        assert!(!decide_store(Mode::On, &[TileOp::Order], &RT, Aspect::Depth, 64));
        let loads = [discard(10, 1, None), TileOp::Order];
        assert!(!decide_load(Mode::Shadow, &loads, &RT, 64));
        assert!(decide_load(Mode::On, &loads, &RT, 64));
        assert!(!decide_load(Mode::On, &[discard(10, 1, None), TileOp::Other], &RT, 64));
        assert_eq!(MISMATCH.load(Ordering::Relaxed), 0);
        assert!(line().starts_with("[vm-tbdr-store-elide] "));
    }
}
