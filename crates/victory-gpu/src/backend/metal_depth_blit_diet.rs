//! `VICTORY_METAL_DEPTH_BLIT_DIET` (W12-171, off by default): render passes
//! leave out the to-native depth copy of an attachment plane that none of
//! their ops reads or writes.
//!
//! A render pass loads every attachment plane it does not clear, so a plane
//! whose shadow (the UAV copy) is the fresh side gets a shadow-to-native
//! copy before the pass (`draw_attachment`). When no draw of the pass tests
//! or writes that plane (depth: compare `Always` and no depth write;
//! stencil: no face compares or writes) and no other op runs in it, the
//! loaded bytes reach nothing: no test reads them, the store writes back
//! what was loaded, and the pass leaves the plane's freshness as it was
//! (`depth_writes` marks only the planes it clears or writes). The next
//! native reader of the plane still sees it shadow-fresh and copies, so a
//! skip saves the copy or defers it, never adds one. A shader that samples
//! the plane natively keeps its own request.
//!
//! - `off`: nothing changes.
//! - `shadow`: every copy still runs; the planes it would skip and their
//!   bytes are counted, and each one is checked against what the pass then
//!   wrote (a written candidate is a mismatch and logs a warning).
//! - `1`: the candidates are left out, with the same check.
//!
//! Both log a `MetalDepthBlitDiet` line per frame while
//! `VICTORY_METAL_FRAME_PROFILE` is on. The formal model and its mutations:
//! `scripts/formal/depth_blit_diet/check.py`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Off,
    /// Count and check the candidates; every copy still runs.
    Shadow,
    On,
}

impl Mode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("" | "0" | "off" | "false") => Self::Off,
            Some("shadow" | "count") => Self::Shadow,
            Some(_) => Self::On,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var("VICTORY_METAL_DEPTH_BLIT_DIET").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(mode = mode.name(), "VICTORY_METAL_DEPTH_BLIT_DIET");
        }
        mode
    })
}

/// Which attachment planes (depth, stencil) some op of a pass reads or
/// writes, from each op's use of them.
pub(crate) fn planes_used(ops: impl IntoIterator<Item = [bool; 2]>) -> [bool; 2] {
    ops.into_iter().fold([false; 2], |used, op| [used[0] || op[0], used[1] || op[1]])
}

/// The attachment a pass loads, as far as a skip depends on it.
#[derive(Clone, Copy)]
pub(crate) struct Attachment {
    pub(crate) single_sample: bool,
    /// The format has a stencil plane; plane 1 of a depth-only format is not one.
    pub(crate) has_stencil: bool,
    /// A diagnostic capture of the frame (the local-light trace's
    /// `material-depth` and `material-stencil` regions) may read the native
    /// planes before the pass: they keep their copies.
    pub(crate) native_capture: bool,
}

/// The planes a pass loads (`loads`) that no op uses, of a single-sample
/// attachment no capture reads: their to-native copy reaches nothing.
pub(crate) fn unused_loads(loads: [bool; 2], used: [bool; 2], target: Attachment) -> [bool; 2] {
    let present = [true, target.has_stencil];
    [0, 1].map(|plane| {
        target.single_sample && !target.native_capture && present[plane] && loads[plane] && !used[plane]
    })
}

/// The planes whose request a pass drops: the candidates when on.
pub(crate) fn dropped(mode: Mode, candidates: [bool; 2]) -> [bool; 2] {
    candidates.map(|candidate| candidate && mode == Mode::On)
}

/// Candidates the pass then wrote (`written`, its `depth_writes`): each one
/// breaks the claim the skip rests on.
pub(crate) fn mismatches(candidates: [bool; 2], written: [bool; 2]) -> u64 {
    (0..2).filter(|&plane| candidates[plane] && written[plane]).count() as u64
}

#[derive(Clone, Copy)]
enum Count {
    Passes,
    DepthPlanes,
    StencilPlanes,
    CandidateCopies,
    CandidateBytes,
    ElidedCopies,
    ElidedBytes,
    Mismatch,
}

const COUNTS: usize = 8;
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static MISMATCH_TOTAL: AtomicU64 = AtomicU64::new(0);

fn add(count: Count, n: u64) {
    COUNTERS[count as usize].fetch_add(n, Ordering::Relaxed);
}

/// One pass that left at least one plane unused.
pub(crate) fn note_pass() {
    add(Count::Passes, 1);
}

/// One candidate plane; `bytes` the copy its request would move now (0: in
/// sync already, or a native shader read keeps the request).
pub(crate) fn note_candidate(plane: usize, bytes: u64, elided: bool) {
    add(if plane == 0 { Count::DepthPlanes } else { Count::StencilPlanes }, 1);
    if bytes == 0 {
        return;
    }
    add(Count::CandidateCopies, 1);
    add(Count::CandidateBytes, bytes);
    if elided {
        add(Count::ElidedCopies, 1);
        add(Count::ElidedBytes, bytes);
    }
}

/// Checks the candidates of a pass against what it wrote; warns on a mismatch.
pub(crate) fn check(frame: u64, candidates: [bool; 2], written: [bool; 2]) {
    let mismatch = mismatches(candidates, written);
    if mismatch == 0 {
        return;
    }
    add(Count::Mismatch, mismatch);
    let total = MISMATCH_TOTAL.fetch_add(mismatch, Ordering::Relaxed) + mismatch;
    if total <= 8 || total.is_power_of_two() {
        tracing::warn!(frame, ?candidates, ?written, total, "VICTORY_METAL_DEPTH_BLIT_DIET: a pass wrote a plane counted unused");
    }
}

/// The frame's line, counters reset; `None` while the switch is off.
pub(crate) fn take_line(frame: u64) -> Option<String> {
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let [passes, depth, stencil, copies, bytes, elided, elided_bytes, mismatch] =
        std::array::from_fn::<u64, COUNTS, _>(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    Some(format!(
        "MetalDepthBlitDiet frame={frame} mode={} passes={passes} depth_planes={depth} stencil_planes={stencil} \
         candidate_copies={copies} candidate_bytes={bytes} elided_copies={elided} elided_bytes={elided_bytes} mismatch={mismatch}",
        mode.name(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_set() {
        for off in [None, Some(""), Some("0"), Some(" off "), Some("FALSE")] {
            assert_eq!(Mode::parse(off), Mode::Off, "{off:?}");
        }
        assert_eq!(Mode::parse(Some("shadow")), Mode::Shadow);
        assert_eq!(Mode::parse(Some(" Count ")), Mode::Shadow);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some("on")), Mode::On);
    }

    #[test]
    fn a_plane_is_used_by_any_op() {
        assert_eq!(planes_used([]), [false; 2]);
        assert_eq!(planes_used([[false, false], [true, false]]), [true, false]);
        assert_eq!(planes_used([[false, true], [false, false]]), [false, true]);
        // An op other than a draw counts as using both.
        assert_eq!(planes_used([[false, false], [true, true]]), [true, true]);
    }

    const D32S8: Attachment = Attachment { single_sample: true, has_stencil: true, native_capture: false };

    #[test]
    fn only_loaded_unused_single_sample_planes_are_candidates() {
        assert_eq!(unused_loads([true, true], [true, false], D32S8), [false, true]);
        assert_eq!(unused_loads([true, true], [false, true], D32S8), [true, false]);
        // A cleared or L2-skipped plane loads nothing: no request to drop.
        assert_eq!(unused_loads([false, true], [false, false], D32S8), [false, true]);
        let multisample = Attachment { single_sample: false, ..D32S8 };
        assert_eq!(unused_loads([true, true], [false, false], multisample), [false, false], "multisample");
        assert_eq!(unused_loads([true, true], [true, true], D32S8), [false, false]);
    }

    #[test]
    fn a_depth_only_format_has_no_stencil_candidate() {
        let d32 = Attachment { has_stencil: false, ..D32S8 };
        assert_eq!(unused_loads([true, true], [true, false], d32), [false, false]);
        assert_eq!(unused_loads([true, true], [false, false], d32), [true, false]);
    }

    #[test]
    fn a_native_capture_keeps_every_copy() {
        // The light trace reads `material-stencil` natively before the pass.
        let captured = Attachment { native_capture: true, ..D32S8 };
        let candidates = unused_loads([true, true], [true, false], captured);
        assert_eq!(candidates, [false, false]);
        assert_eq!(dropped(Mode::On, candidates), [false, false], "the stencil copy stays");
        assert_eq!(unused_loads([true, true], [false, false], captured), [false, false]);
    }

    #[test]
    fn only_on_drops_requests() {
        let candidates = [true, false];
        assert_eq!(dropped(Mode::Off, candidates), [false; 2]);
        assert_eq!(dropped(Mode::Shadow, candidates), [false; 2]);
        assert_eq!(dropped(Mode::On, candidates), candidates);
    }

    #[test]
    fn a_written_candidate_is_a_mismatch() {
        assert_eq!(mismatches([true, true], [false, false]), 0);
        assert_eq!(mismatches([true, false], [false, true]), 0);
        assert_eq!(mismatches([true, true], [true, false]), 1);
        assert_eq!(mismatches([true, true], [true, true]), 2);
    }
}
