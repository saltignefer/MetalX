//! `VICTORY_METAL_DEPTH_SYNC_ELIDE` (W12-97, off by default): depth
//! native/shadow synchronizations (`DepthSyncBlit`) whose result nothing can
//! observe, left out; and a census of the ones that run, by the use that
//! asked for them.
//!
//! `1` elides two kinds of "preserve" ask, each only where the command
//! overwrites every texel of the subresource before anything reads it:
//! - E1, `copy_destination_preserve`: a texture copy run asks each copy's
//!   destination native-fresh before it. A destination that one copy of the
//!   run covers whole, that copy encodes (both mips present, source ready)
//!   as a plain Metal blit of its own format ([`CopyWrite`]), no copy of the
//!   run reads, and that has no stencil plane, takes nothing from the
//!   preserve. A texture copy also needs equal sample counts: a rectangular
//!   Metal blit copies only between textures of one sample count. The run marks it Native afterwards, as before. Not on the
//!   async compute lane, whose depth copies order the direct lane
//!   (`metal_async_queue::depth_copies`), nor in a run the scene-writers
//!   probe watches.
//! - E2, `rect_clear_preserve`: a depth-stencil rectangle clear asks both
//!   planes native-fresh. A plane it clears with a rectangle that covers the
//!   subresource takes nothing from the preserve. A plane it keeps is still
//!   asked. Not on the async compute lane either: the preserve records the
//!   clear's cross-lane depth dependency.
//!
//! `count` keeps every sync and adds only the census line. Both log a
//! `MetalDepthSyncElide` line per frame while `VICTORY_METAL_FRAME_PROFILE`
//! is on. The formal model and its mutations:
//! `ergo-wave/d-veha12-wave12/formal/depth-sync-elision/` (W12-97).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Off,
    /// The census only: every sync still runs.
    Count,
    On,
}

impl Mode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("" | "0" | "off" | "false") => Self::Off,
            Some("count" | "census") => Self::Count,
            Some(_) => Self::On,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Count => "count",
            Self::On => "on",
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var("VICTORY_METAL_DEPTH_SYNC_ELIDE").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(mode = mode.name(), "VICTORY_METAL_DEPTH_SYNC_ELIDE");
        }
        mode
    })
}

/// E1 and E2 apply.
pub(crate) fn eliding() -> bool {
    mode() == Mode::On
}

/// Whether a copy of `size` texels at `origin` writes every texel of a
/// subresource of `extent` (width, height, depth).
pub(crate) fn copy_covers(origin: [u64; 3], size: [u64; 3], extent: [u64; 3]) -> bool {
    origin == [0; 3] && size.iter().zip(extent).all(|(&size, extent)| size >= extent)
}

/// The (texture, level, slice) a copy run may leave out of its preserve
/// (E1), for one copy destination.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct Overwritten {
    pub(crate) texture: u64,
    pub(crate) level: u16,
    pub(crate) slice: u16,
}

/// E1 for a copy run: `compute_lane`, it encodes on the async compute lane;
/// `probed`, the scene-writers probe watches it.
pub(crate) fn run_elides(mode: Mode, compute_lane: bool, probed: bool) -> bool {
    mode == Mode::On && !compute_lane && !probed
}

/// How a copy writes its destination.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CopyWrite {
    /// Texture to texture: the Metal pixel formats (raw `MTLPixelFormat`),
    /// the sample counts (at least 1), and `direct`, no cast.
    Texture { src: u32, dst: u32, src_samples: u32, dst_samples: u32, direct: bool },
    /// Buffer to texture, with its bytes per image.
    Buffer { bytes_per_image: u32 },
}

impl CopyWrite {
    /// A plain blit of the destination's own bits: identical formats and
    /// sample counts and no cast, or a buffer copy without an image stride (a 2D destination
    /// takes `sourceBytesPerImage` 0).
    fn exact(self) -> bool {
        match self {
            Self::Texture { src, dst, src_samples, dst_samples, direct } =>
                direct && src == dst && src_samples == dst_samples,
            Self::Buffer { bytes_per_image } => bytes_per_image == 0,
        }
    }
}

/// E1 for one copy of a run: the destination it overwrites whole, if every
/// guard of the module docs holds (the run's reads are checked per key by
/// [`preserve_needed`]).
pub(crate) fn overwritten(
    destination: Overwritten,
    write: CopyWrite,
    covers: bool,
    encodes: bool,
    has_stencil: bool,
) -> Option<Overwritten> {
    (write.exact() && covers && encodes && !has_stencil).then_some(destination)
}

/// E1: whether the run still asks the destination subresource `at` native
/// fresh. `read_by_run`: a copy of the run reads it.
pub(crate) fn preserve_needed(at: Overwritten, read_by_run: bool, overwritten: &[Overwritten]) -> bool {
    read_by_run || !overwritten.contains(&at)
}

/// E2: the planes (depth, stencil) a rectangle clear asks native-fresh.
/// The baseline asks the depth plane and, if the format has one, the stencil
/// plane; `cleared` the planes the clear writes, `covers` whether one of
/// its rectangles covers the subresource. `compute_lane`: the clear encodes
/// on the async compute lane, where the preserve records the cross-lane
/// depth dependency, so every plane stays asked.
pub(crate) fn rect_preserve(cleared: [bool; 2], covers: bool, has_stencil: bool, elide: bool, compute_lane: bool) -> [bool; 2] {
    let keep = |plane: usize| !(elide && !compute_lane && covers && cleared[plane]);
    [keep(0), has_stencil && keep(1)]
}

/// The uses that ask for a sync (the `reason` of `VICTORY_METAL_DEPTH_TRACE`).
const REASONS: [&str; 14] = [
    "draw_attachment",
    "draw_attachment_and_shader",
    "draw_shader",
    "compute_read",
    "clear_preserve",
    "rect_clear_preserve",
    "resolve_source",
    "resolve_destination_preserve",
    "copy_source",
    "copy_destination_preserve",
    "copy_source_and_destination",
    "upscale_read",
    "present_read",
    "other",
];

/// Per reason: to-native copies, their bytes, to-shadow copies, their bytes.
static CENSUS: [[AtomicU64; 4]; REASONS.len()] = [const { [const { AtomicU64::new(0) }; 4] }; REASONS.len()];

#[derive(Clone, Copy)]
enum Elided {
    CopyDestinations,
    CopyBytes,
    RectPlanes,
    RectBytes,
}

static ELIDED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn reason_index(reason: &str) -> usize {
    REASONS.iter().position(|&known| known == reason).unwrap_or(REASONS.len() - 1)
}

/// One sync copy that ran: `bytes` both planes moved through scratch.
pub(crate) fn note_copy(reason: &str, to_native: bool, bytes: u64) {
    let counts = &CENSUS[reason_index(reason)];
    let at = if to_native { 0 } else { 2 };
    counts[at].fetch_add(1, Ordering::Relaxed);
    counts[at + 1].fetch_add(bytes, Ordering::Relaxed);
}

/// An E1 elision; `bytes` the sync it saved (0 when the subresource was
/// already native-fresh and nothing would have run).
pub(crate) fn note_copy_elided(bytes: u64) {
    ELIDED[Elided::CopyDestinations as usize].fetch_add(u64::from(bytes != 0), Ordering::Relaxed);
    ELIDED[Elided::CopyBytes as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// An E2 elision of one plane; `bytes` as for [`note_copy_elided`].
pub(crate) fn note_rect_elided(bytes: u64) {
    ELIDED[Elided::RectPlanes as usize].fetch_add(u64::from(bytes != 0), Ordering::Relaxed);
    ELIDED[Elided::RectBytes as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// The census is kept: the switch is on (`1` or `count`) and the frame
/// profile logs.
pub(crate) fn census(frame_profile: bool) -> bool {
    frame_profile && mode() != Mode::Off
}

/// The frame's line, counters reset; `None` while the switch is off.
pub(crate) fn take_line(frame: u64) -> Option<String> {
    use std::fmt::Write;
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let take = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed);
    let elided: [u64; 4] = std::array::from_fn(|i| take(&ELIDED[i]));
    let mut line = format!(
        "MetalDepthSyncElide frame={frame} mode={} copy_dst_elided={} copy_dst_elided_bytes={} rect_planes_elided={} rect_elided_bytes={}",
        mode.name(), elided[0], elided[1], elided[2], elided[3],
    );
    let (mut native, mut shadow) = ([0u64; 2], [0u64; 2]);
    for (reason, counts) in REASONS.iter().zip(&CENSUS) {
        let [n, nb, s, sb] = std::array::from_fn::<u64, 4, _>(|i| take(&counts[i]));
        native = [native[0] + n, native[1] + nb];
        shadow = [shadow[0] + s, shadow[1] + sb];
        if n + s != 0 {
            let _ = write!(line, " {reason}=n{n}/{nb}B:s{s}/{sb}B");
        }
    }
    let _ = write!(
        line,
        " to_native={} to_native_bytes={} to_shadow={} to_shadow_bytes={}",
        native[0], native[1], shadow[0], shadow[1],
    );
    Some(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: Overwritten = Overwritten { texture: 7, level: 0, slice: 0 };
    /// `MTLPixelFormatDepth32Float`.
    const D32: u32 = 252;
    const SAME: CopyWrite = CopyWrite::Texture { src: D32, dst: D32, src_samples: 1, dst_samples: 1, direct: true };

    #[test]
    fn the_switch_is_off_unless_set() {
        for off in [None, Some(""), Some("0"), Some(" off "), Some("FALSE")] {
            assert_eq!(Mode::parse(off), Mode::Off, "{off:?}");
        }
        assert_eq!(Mode::parse(Some("count")), Mode::Count);
        assert_eq!(Mode::parse(Some("census")), Mode::Count);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
    }

    #[test]
    fn a_copy_covers_only_from_the_origin_over_the_whole_extent() {
        let extent = [1706, 960, 1];
        assert!(copy_covers([0; 3], extent, extent));
        assert!(copy_covers([0; 3], [u64::MAX; 3], extent), "a clamped whole copy");
        assert!(!copy_covers([1, 0, 0], extent, extent), "offset");
        assert!(!copy_covers([0; 3], [1706, 959, 1], extent), "one row short");
        assert!(!copy_covers([0; 3], [1706, 960, 0], extent), "no depth");
    }

    /// Overwrite: a whole copy that encodes onto a depth-only texture,
    /// nothing in its run reading the destination, leaves out the preserve.
    #[test]
    fn a_whole_encoded_overwrite_elides_the_destination_preserve() {
        let overwritten: Vec<_> = overwritten(AT, SAME, true, true, false).into_iter().collect();
        assert!(!preserve_needed(AT, false, &overwritten));
        // Another mip or slice of the same texture keeps its preserve.
        assert!(preserve_needed(Overwritten { level: 1, ..AT }, false, &overwritten));
        assert!(preserve_needed(Overwritten { slice: 1, ..AT }, false, &overwritten));
    }

    /// The model's mutations: partial copy, skipped copy, a stencil plane,
    /// and a run that reads the destination (`MutElidePartialCopy`,
    /// `MutElideSkippedCopy`, `MutElideCopyReadsDst`) all keep it.
    #[test]
    fn partial_skipped_stencil_and_read_destinations_keep_the_preserve() {
        assert_eq!(overwritten(AT, SAME, false, true, false), None, "partial copy");
        assert_eq!(overwritten(AT, SAME, true, false, false), None, "copy the encoder leaves out");
        assert_eq!(overwritten(AT, SAME, true, true, true), None, "depth-stencil destination");
        let whole = [AT];
        assert!(preserve_needed(AT, true, &whole), "the run also reads it (SRV-like source)");
    }

    /// Only a plain blit of the destination's own format overwrites it: a
    /// cross-format copy (`R32Float` into `Depth32Float`), a cast copy, and a
    /// buffer copy with an image stride keep the preserve.
    #[test]
    fn cross_format_cast_and_strided_buffer_copies_keep_the_preserve() {
        let r32 = 55; // MTLPixelFormatR32Float
        let cross = CopyWrite::Texture { src: r32, dst: D32, src_samples: 1, dst_samples: 1, direct: true };
        assert_eq!(overwritten(AT, cross, true, true, false), None, "R32Float -> Depth32Float");
        let cast = CopyWrite::Texture { src: D32, dst: D32, src_samples: 1, dst_samples: 1, direct: false };
        assert_eq!(overwritten(AT, cast, true, true, false), None, "through a view or staging");
        let strided = CopyWrite::Buffer { bytes_per_image: 4096 };
        assert_eq!(overwritten(AT, strided, true, true, false), None, "2D buffer copy, bytes_per_image > 0");
        let plain = CopyWrite::Buffer { bytes_per_image: 0 };
        assert_eq!(overwritten(AT, plain, true, true, false), Some(AT));
    }

    /// A rectangular Metal blit needs equal sample counts: a whole
    /// `Depth32Float` 4x -> 1x copy keeps the preserve; 4x -> 4x elides it.
    #[test]
    fn unequal_sample_counts_keep_the_preserve() {
        let msaa_to_single = CopyWrite::Texture { src: D32, dst: D32, src_samples: 4, dst_samples: 1, direct: true };
        assert_eq!(overwritten(AT, msaa_to_single, true, true, false), None, "4x -> 1x");
        let single_to_msaa = CopyWrite::Texture { src: D32, dst: D32, src_samples: 1, dst_samples: 4, direct: true };
        assert_eq!(overwritten(AT, single_to_msaa, true, true, false), None, "1x -> 4x");
        let msaa = CopyWrite::Texture { src: D32, dst: D32, src_samples: 4, dst_samples: 4, direct: true };
        assert_eq!(overwritten(AT, msaa, true, true, false), Some(AT), "4x -> 4x");
    }

    /// The async compute lane and a probed run keep every preserve; only `1` elides.
    #[test]
    fn the_compute_lane_and_a_probed_run_keep_the_preserve() {
        assert!(run_elides(Mode::On, false, false));
        assert!(!run_elides(Mode::On, true, false), "ASYNC_COMPUTE_QUEUE compute lane");
        assert!(!run_elides(Mode::On, false, true), "scene-writers probe");
        assert!(!run_elides(Mode::Count, false, false));
        assert!(!run_elides(Mode::Off, false, false));
    }

    /// Clear: only a cleared plane under a covering rectangle drops its ask.
    #[test]
    fn a_covering_clear_elides_only_the_planes_it_clears() {
        // Off: exactly the baseline ask.
        assert_eq!(rect_preserve([true, true], true, true, false, false), [true, true]);
        assert_eq!(rect_preserve([true, false], true, false, false, false), [true, false]);
        // Depth cleared whole, stencil kept (`MutElideUnclearedPlane`).
        assert_eq!(rect_preserve([true, false], true, true, true, false), [false, true]);
        assert_eq!(rect_preserve([true, true], true, true, true, false), [false, false]);
        // A partial rectangle keeps both (`MutElidePartialRect`).
        assert_eq!(rect_preserve([true, true], false, true, true, false), [true, true]);
        // No stencil plane: never asked.
        assert_eq!(rect_preserve([false, false], true, false, true, false), [true, false]);
    }

    /// E2 on the async compute lane: a covering clear of both planes keeps
    /// both preserves, so the clear still records its cross-lane depth
    /// dependency (`metal_async_queue::depth_copies`).
    #[test]
    fn a_compute_lane_clear_keeps_the_preserve() {
        assert_eq!(rect_preserve([true, true], true, true, true, true), [true, true]);
        assert_eq!(rect_preserve([true, false], true, false, true, true), [true, false]);
        // The direct lane still elides.
        assert_eq!(rect_preserve([true, true], true, true, true, false), [false, false]);
    }

    /// The TLC counterexample of `mut_elide_skipped_copy`, replayed through
    /// the decision: render writes d0 natively, a shadow store makes the
    /// shadow fresh, then a whole copy onto d0 that the encoder leaves out.
    /// Eliding its preserve would leave native stale and marked fresh.
    /// (formal/depth-sync-elision/out/mut_elide_skipped_copy.log)
    #[test]
    fn tlc_mut_elide_skipped_copy_keeps_the_preserve() {
        let candidates: Vec<_> = overwritten(AT, SAME, true, false, false).into_iter().collect();
        assert!(preserve_needed(AT, false, &candidates));
    }

    /// The census counts each direction under its reason; an unknown
    /// reason is counted as `other`.
    #[test]
    fn the_census_counts_by_reason() {
        // Other tests may count too; only this test uses `upscale_read`.
        note_copy("upscale_read", true, 100);
        note_copy("upscale_read", false, 40);
        assert_eq!(CENSUS[reason_index("upscale_read")][0].load(Ordering::Relaxed), 1);
        assert_eq!(reason_index("no such reason"), REASONS.len() - 1);
    }
}
