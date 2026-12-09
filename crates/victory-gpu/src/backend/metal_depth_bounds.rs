//! D3D12 depth bounds on Metal without shader or PSO changes (DB-0).
//!
//! Metal has no depth bounds test. D3D12 rejects a pixel when the depth
//! *already stored* in the DSV lies outside `[min, max]`, so neither the
//! fragment's own depth nor a VS clip can emulate it (that is DB-1: a pixel
//! variant reading the depth shadow copy). This module handles the exact
//! cases and measures the rest:
//!
//! - full bounds (`min <= 0 && max >= 1`): every stored depth passes, no-op;
//! - empty bounds (`min > max`): no pixel passes, so the draw is skipped;
//! - partial bounds: drawn as before (`pass`), or dropped with
//!   `VICTORY_METAL_DEPTH_BOUNDS=skip`, an A/B switch to see whether an
//!   unbounded darkening pass is what turns night scenes black.
//! D3D12 converts NaN bounds to `0.0` before testing them.
//!
//! The PSO flag travels in `MetalPipelineSpec`, never in
//! `PipelineStateInput`: that type keys the manifest, warm recipes and
//! precompiled pipelines, so the shader and PSO caches stay as they are.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashSet;
use std::fmt::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::backend::metal_render_map::PipelineStateInput;

/// Environment switch for partial bounds: `pass` (default) or `skip`.
#[cfg(windows)]
const ENV: &str = "VICTORY_METAL_DEPTH_BOUNDS";
/// Frames between summaries.
const REPORT_INTERVAL: u64 = 120;
/// Distinct (pixel shader, bounds class) pairs logged on first sight.
const FIRST_SEEN_LIMIT: usize = 64;

/// What to do with draws whose bounds cut part of the depth range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Draw them unbounded, as before DB-0.
    Pass,
    /// Drop them (A/B experiment, not D3D12 semantics).
    Skip,
}

impl Mode {
    /// The mode for a value of [`ENV`]; unknown values keep the default.
    fn parse(value: Option<&str>) -> Mode {
        match value.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("skip") => Mode::Skip,
            _ => Mode::Pass,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Mode::Pass => "pass",
            Mode::Skip => "skip",
        }
    }

    /// The process's mode, read from [`ENV`] once.
    #[cfg(windows)]
    pub(crate) fn current() -> Mode {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = std::env::var(ENV).ok();
            let mode = Mode::parse(value.as_deref());
            if let Some(v) = value.as_deref()
                && !matches!(v.trim().to_ascii_lowercase().as_str(), "pass" | "off" | "skip" | "")
            {
                tracing::warn!(env = ENV, value = v, "unknown value, using pass");
            }
            tracing::info!(env = ENV, mode = mode.label(), "Metal depth bounds mode");
            mode
        })
    }
}

/// How the bounds relate to the stored depth range `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Class {
    /// Every stored depth passes.
    Full,
    /// No stored depth passes.
    Empty,
    /// Some stored depths pass: needs emulation (DB-1).
    Partial,
}

impl Class {
    #[cfg(windows)]
    fn label(self) -> &'static str {
        match self {
            Class::Full => "full",
            Class::Empty => "empty",
            Class::Partial => "partial",
        }
    }
}

fn normalize_bound(value: f32) -> f32 {
    if value.is_nan() { 0.0 } else { value }
}

/// Classifies `OMSetDepthBounds` values; `None` (never set, or a reset
/// list) is D3D12's `0..1` default.
pub(crate) fn classify(bounds: Option<[f32; 2]>) -> Class {
    let Some([min, max]) = bounds else { return Class::Full };
    let min = normalize_bound(min);
    let max = normalize_bound(max);
    if min > max {
        Class::Empty
    } else if min <= 0.0 && max >= 1.0 {
        Class::Full
    } else {
        Class::Partial
    }
}

/// A draw as the depth bounds test sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Draw {
    /// The PSO's `DepthBoundsTestEnable`.
    pub(crate) enabled: bool,
    /// The list's current `OMSetDepthBounds` values.
    pub(crate) bounds: Option<[f32; 2]>,
    /// Whether a depth target is bound: without one the test does nothing.
    pub(crate) has_depth: bool,
    /// Whether a stage may store to memory. Such a draw is never skipped:
    /// its shaders may still run for pixels that fail the test.
    pub(crate) stores: bool,
}

/// The decision for one draw, with the reason (counted in [`Counters`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// The PSO does not enable the test.
    Disabled,
    /// No depth target: the test does nothing.
    NoDepth,
    /// The bounds cover `[0, 1]`.
    Full,
    /// The bounds reject everything: skipped.
    EmptySkipped,
    /// The bounds reject everything, but the shaders store: drawn.
    EmptyKept,
    /// Partial bounds, drawn unbounded ([`Mode::Pass`] or storing shaders).
    PartialPassed,
    /// Partial bounds, dropped by [`Mode::Skip`].
    PartialSkipped,
}

impl Outcome {
    /// Whether the draw must not be recorded.
    pub(crate) fn skips(self) -> bool {
        matches!(self, Outcome::EmptySkipped | Outcome::PartialSkipped)
    }

    fn class(self) -> Option<Class> {
        match self {
            Outcome::Disabled | Outcome::NoDepth => None,
            Outcome::Full => Some(Class::Full),
            Outcome::EmptySkipped | Outcome::EmptyKept => Some(Class::Empty),
            Outcome::PartialPassed | Outcome::PartialSkipped => Some(Class::Partial),
        }
    }
}

/// Decides one draw.
pub(crate) fn decide(draw: Draw, mode: Mode) -> Outcome {
    if !draw.enabled {
        return Outcome::Disabled;
    }
    if !draw.has_depth {
        return Outcome::NoDepth;
    }
    match classify(draw.bounds) {
        Class::Full => Outcome::Full,
        Class::Empty if draw.stores => Outcome::EmptyKept,
        Class::Empty => Outcome::EmptySkipped,
        Class::Partial if mode == Mode::Skip && !draw.stores => Outcome::PartialSkipped,
        Class::Partial => Outcome::PartialPassed,
    }
}

/// Counter slots, in report order.
const TOTAL: usize = 0;
const NO_DEPTH: usize = 1;
const FULL: usize = 2;
const EMPTY_SKIPPED: usize = 3;
const EMPTY_KEPT: usize = 4;
const PARTIAL: usize = 5;
const PARTIAL_SKIPPED: usize = 6;
const SLOTS: usize = 7;
const NAMES: [&str; SLOTS] = [
    "depth_bounds_total",
    "depth_bounds_no_depth",
    "depth_bounds_full",
    "depth_bounds_empty_skipped",
    "depth_bounds_empty_kept",
    "depth_bounds_partial",
    "depth_bounds_partial_skipped",
];

/// Cumulative counts of draws whose PSO enables the test.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts([u64; SLOTS]);

impl Counts {
    pub(crate) fn total(&self) -> u64 {
        self.0[TOTAL]
    }
    pub(crate) fn partial(&self) -> u64 {
        self.0[PARTIAL]
    }
}

/// Bits of `0.0`/`1.0` for the partial-range trackers. Values are clamped
/// to `[0, 1]`, where `f32` bit order matches numeric order.
const ZERO_BITS: u32 = 0;
const ONE_BITS: u32 = 0x3f80_0000;

/// Atomic counters plus a periodic summary.
pub(crate) struct Counters {
    counts: [AtomicU64; SLOTS],
    /// Range of partial `min` and `max` values since the last summary
    /// (`[min_lo, min_hi, max_lo, max_hi]`, `f32` bits).
    range: [AtomicU32; 4],
    /// First frame at which the next summary is due (0: the first one).
    next_report: AtomicU64,
    report: Mutex<ReportState>,
    seen: Mutex<Option<HashSet<(Box<str>, Class)>>>,
    seen_saturated: AtomicBool,
}

#[derive(Default)]
struct ReportState {
    /// Counts and frame at the last summary.
    last: Counts,
    last_frame: u64,
}

impl Counters {
    pub(crate) const fn new() -> Self {
        Counters {
            counts: [const { AtomicU64::new(0) }; SLOTS],
            range: [
                AtomicU32::new(ONE_BITS),
                AtomicU32::new(ZERO_BITS),
                AtomicU32::new(ONE_BITS),
                AtomicU32::new(ZERO_BITS),
            ],
            next_report: AtomicU64::new(0),
            report: Mutex::new(ReportState { last: Counts([0; SLOTS]), last_frame: 0 }),
            seen: Mutex::new(None),
            seen_saturated: AtomicBool::new(false),
        }
    }

    fn bump(&self, slot: usize) {
        self.counts[slot].fetch_add(1, Ordering::Relaxed);
    }

    /// Counts one decided draw.
    pub(crate) fn record(&self, outcome: Outcome, bounds: Option<[f32; 2]>) {
        let slot = match outcome {
            Outcome::Disabled => return,
            Outcome::NoDepth => NO_DEPTH,
            Outcome::Full => FULL,
            Outcome::EmptySkipped => EMPTY_SKIPPED,
            Outcome::EmptyKept => EMPTY_KEPT,
            Outcome::PartialPassed => PARTIAL,
            Outcome::PartialSkipped => PARTIAL_SKIPPED,
        };
        self.bump(TOTAL);
        self.bump(slot);
        if outcome == Outcome::PartialSkipped {
            // A skipped partial draw is still a partial draw.
            self.bump(PARTIAL);
        }
        if outcome.class() == Some(Class::Partial)
            && let Some([min, max]) = bounds
        {
            let bits = |v: f32| normalize_bound(v).clamp(0.0, 1.0).to_bits();
            self.range[0].fetch_min(bits(min), Ordering::Relaxed);
            self.range[1].fetch_max(bits(min), Ordering::Relaxed);
            self.range[2].fetch_min(bits(max), Ordering::Relaxed);
            self.range[3].fetch_max(bits(max), Ordering::Relaxed);
        }
    }

    pub(crate) fn snapshot(&self) -> Counts {
        Counts(std::array::from_fn(|i| self.counts[i].load(Ordering::Relaxed)))
    }

    /// Whether `(pixel, class)` is new (and still under the log limit).
    pub(crate) fn first_seen(&self, pixel: &str, class: Class) -> bool {
        if self.seen_saturated.load(Ordering::Relaxed) {
            return false;
        }
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(HashSet::new);
        if seen.len() >= FIRST_SEEN_LIMIT
            || seen.iter().any(|(name, seen_class)| name.as_ref() == pixel && *seen_class == class)
        {
            return false;
        }
        seen.insert((pixel.into(), class));
        if seen.len() == FIRST_SEEN_LIMIT {
            self.seen_saturated.store(true, Ordering::Relaxed);
        }
        true
    }

    /// The summary due at `frame`: the first call reports, then one every
    /// [`REPORT_INTERVAL`] frames that saw draws. One caller wins a race.
    pub(crate) fn report(&self, frame: u64, mode: Mode) -> Option<String> {
        if frame < self.next_report.load(Ordering::Relaxed) {
            return None;
        }
        let mut state = self.report.try_lock().ok()?;
        if frame < self.next_report.load(Ordering::Relaxed) {
            return None;
        }
        let now = self.snapshot();
        if now.total() == state.last.total() {
            return None;
        }
        self.next_report.store(frame.saturating_add(REPORT_INTERVAL), Ordering::Relaxed);
        let range: [f32; 4] = std::array::from_fn(|i| {
            let reset = if i % 2 == 0 { ONE_BITS } else { ZERO_BITS };
            f32::from_bits(self.range[i].swap(reset, Ordering::Relaxed))
        });
        let mut summary = format!("mode={} frames={}..{}", mode.label(), state.last_frame, frame);
        for (i, name) in NAMES.iter().enumerate() {
            let _ = write!(summary, " {name}={}/{}", now.0[i] - state.last.0[i], now.0[i]);
        }
        if now.partial() != state.last.partial() {
            let _ = write!(
                summary,
                " partial_min={:.4}..{:.4} partial_max={:.4}..{:.4}",
                range[0], range[1], range[2], range[3]
            );
        }
        state.last = now;
        state.last_frame = frame;
        Some(summary)
    }
}

/// The PSO state that tells a bounded light (additive) from a darkening
/// pass (multiply/min): RT0 blend and depth/stencil.
pub(crate) fn describe_pso(input: &PipelineStateInput) -> String {
    let rt = &input.blend.render_targets[0];
    let ds = &input.depth_stencil;
    format!(
        "rt0_blend={} src={} dst={} op={} src_a={} dst_a={} op_a={} mask={:#x} \
         depth={} write={} func={} stencil={}",
        rt.blend_enable,
        rt.src_blend,
        rt.dest_blend,
        rt.blend_op,
        rt.src_blend_alpha,
        rt.dest_blend_alpha,
        rt.blend_op_alpha,
        rt.render_target_write_mask,
        ds.depth_enable,
        ds.depth_write_mask,
        ds.depth_func,
        ds.stencil_enable,
    )
}

#[cfg(windows)]
static COUNTERS: Counters = Counters::new();

/// Decides, counts and logs one draw; returns whether to skip it.
#[cfg(windows)]
pub(crate) fn filter(draw: Draw, pixel: Option<&str>, input: &PipelineStateInput) -> bool {
    if !draw.enabled {
        return false;
    }
    let mode = Mode::current();
    let outcome = decide(draw, mode);
    COUNTERS.record(outcome, draw.bounds);
    if let Some(class) = outcome.class()
        && class != Class::Full
        && COUNTERS.first_seen(pixel.unwrap_or("-"), class)
    {
        let [min, max] = draw.bounds.unwrap_or([0.0, 1.0]);
        tracing::info!(
            pixel = pixel.unwrap_or("-"),
            class = class.label(),
            min,
            max,
            outcome = ?outcome,
            stores = draw.stores,
            pso = %describe_pso(input),
            "Metal depth bounds first seen"
        );
    }
    let frame = crate::backend::metal_render::recording_frame();
    if let Some(summary) = COUNTERS.report(frame, mode) {
        tracing::info!(frame, %summary, "Metal depth bounds (window/total)");
    }
    outcome.skips()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(bounds: Option<[f32; 2]>) -> Draw {
        Draw { enabled: true, bounds, has_depth: true, stores: false }
    }

    #[test]
    fn unset_and_covering_bounds_are_full() {
        assert_eq!(classify(None), Class::Full);
        assert_eq!(classify(Some([0.0, 1.0])), Class::Full);
        assert_eq!(classify(Some([-1.0, 2.0])), Class::Full);
        assert_eq!(classify(Some([-0.0, 1.0])), Class::Full);
        assert_eq!(classify(Some([f32::NEG_INFINITY, f32::INFINITY])), Class::Full);
        for mode in [Mode::Pass, Mode::Skip] {
            assert_eq!(decide(draw(None), mode), Outcome::Full);
            assert_eq!(decide(draw(Some([0.0, 1.0])), mode), Outcome::Full);
            assert!(!decide(draw(Some([-1.0, 2.0])), mode).skips());
        }
    }

    #[test]
    fn inverted_bounds_are_empty_and_skipped() {
        assert_eq!(classify(Some([0.6, 0.4])), Class::Empty);
        assert_eq!(classify(Some([1.0, 0.0])), Class::Empty);
        assert_eq!(classify(Some([0.5, 0.49999997])), Class::Empty);
        for mode in [Mode::Pass, Mode::Skip] {
            let outcome = decide(draw(Some([0.6, 0.4])), mode);
            assert_eq!(outcome, Outcome::EmptySkipped);
            assert!(outcome.skips());
        }
    }

    #[test]
    fn nan_bounds_are_converted_to_zero() {
        let cases = [
            ([f32::NAN, 1.0], [0.0, 1.0], Class::Full),
            ([f32::NAN, f32::NAN], [0.0, 0.0], Class::Partial),
            ([0.0, f32::NAN], [0.0, 0.0], Class::Partial),
            ([0.5, f32::NAN], [0.5, 0.0], Class::Empty),
        ];
        for (bounds, normalized, class) in cases {
            assert_eq!(classify(Some(bounds)), class, "{bounds:?}");
            for mode in [Mode::Pass, Mode::Skip] {
                assert_eq!(decide(draw(Some(bounds)), mode), decide(draw(Some(normalized)), mode), "{bounds:?}");
            }
        }
    }

    #[test]
    fn partial_bounds_pass_by_default_and_skip_on_request() {
        let partial = [[0.25, 0.75], [0.0, 0.5], [0.5, 1.0], [0.5, 0.5], [-1.0, 0.999], [0.001, 3.0]];
        for bounds in partial {
            assert_eq!(classify(Some(bounds)), Class::Partial, "{bounds:?}");
            assert_eq!(decide(draw(Some(bounds)), Mode::Pass), Outcome::PartialPassed, "{bounds:?}");
            assert_eq!(decide(draw(Some(bounds)), Mode::Skip), Outcome::PartialSkipped, "{bounds:?}");
        }
    }

    #[test]
    fn disabled_pso_and_missing_depth_never_skip() {
        let empty = Some([0.6, 0.4]);
        let off = Draw { enabled: false, ..draw(empty) };
        let no_depth = Draw { has_depth: false, ..draw(empty) };
        for mode in [Mode::Pass, Mode::Skip] {
            assert_eq!(decide(off, mode), Outcome::Disabled);
            assert_eq!(decide(no_depth, mode), Outcome::NoDepth);
            assert_eq!(decide(Draw { has_depth: false, ..draw(Some([0.2, 0.3])) }, mode), Outcome::NoDepth);
        }
    }

    #[test]
    fn storing_shaders_are_never_skipped() {
        let stores = |bounds| Draw { stores: true, ..draw(Some(bounds)) };
        for mode in [Mode::Pass, Mode::Skip] {
            assert_eq!(decide(stores([0.6, 0.4]), mode), Outcome::EmptyKept);
            assert_eq!(decide(stores([f32::NAN, 1.0]), mode), Outcome::Full);
            assert_eq!(decide(stores([0.5, f32::NAN]), mode), Outcome::EmptyKept);
            assert_eq!(decide(stores([0.0, f32::NAN]), mode), Outcome::PartialPassed);
            assert_eq!(decide(stores([0.2, 0.3]), mode), Outcome::PartialPassed);
        }
    }

    #[test]
    fn env_value_selects_skip_and_defaults_to_pass() {
        assert_eq!(Mode::parse(None), Mode::Pass);
        assert_eq!(Mode::parse(Some("")), Mode::Pass);
        assert_eq!(Mode::parse(Some("pass")), Mode::Pass);
        assert_eq!(Mode::parse(Some("off")), Mode::Pass);
        assert_eq!(Mode::parse(Some("emulate")), Mode::Pass);
        assert_eq!(Mode::parse(Some("skip")), Mode::Skip);
        assert_eq!(Mode::parse(Some(" SKIP\n")), Mode::Skip);
    }

    #[test]
    fn counters_track_each_outcome() {
        let c = Counters::new();
        let cases: [(Option<[f32; 2]>, bool, Mode); 7] = [
            (None, true, Mode::Pass),
            (Some([0.6, 0.4]), true, Mode::Pass),
            (Some([0.5, f32::NAN]), true, Mode::Skip),
            (Some([0.2, 0.3]), true, Mode::Pass),
            (Some([0.1, 0.9]), true, Mode::Skip),
            (Some([0.1, 0.9]), false, Mode::Skip),
            (Some([0.1, 0.9]), true, Mode::Pass),
        ];
        for (bounds, has_depth, mode) in cases {
            let d = Draw { has_depth, ..draw(bounds) };
            c.record(decide(d, mode), bounds);
        }
        c.record(decide(Draw { enabled: false, ..draw(None) }, Mode::Skip), None);
        let n = c.snapshot();
        assert_eq!(n.total(), 7);
        assert_eq!(n.0[EMPTY_SKIPPED], 2);
        assert_eq!(n.partial(), 3);
        assert_eq!(n.0[PARTIAL_SKIPPED], 1);
        assert_eq!(n.0[FULL], 1);
        assert_eq!(n.0[NO_DEPTH], 1);
        assert_eq!(n.0[EMPTY_KEPT], 0);
    }

    #[test]
    fn report_is_first_then_every_interval_with_new_draws() {
        let c = Counters::new();
        assert_eq!(c.report(5, Mode::Pass), None, "nothing counted yet");
        c.record(Outcome::PartialPassed, Some([0.25, 0.75]));
        c.record(Outcome::PartialPassed, Some([-0.5, 0.5]));
        c.record(Outcome::EmptySkipped, Some([0.6, 0.4]));
        let first = c.report(5, Mode::Pass).expect("first report");
        assert!(first.starts_with("mode=pass frames=0..5"), "{first}");
        assert!(first.contains(" depth_bounds_total=3/3"), "{first}");
        assert!(first.contains(" depth_bounds_partial=2/2"), "{first}");
        assert!(first.contains(" depth_bounds_empty_skipped=1/1"), "{first}");
        assert!(first.contains(" partial_min=0.0000..0.2500 partial_max=0.5000..0.7500"), "{first}");

        c.record(Outcome::Full, None);
        assert_eq!(c.report(5 + REPORT_INTERVAL - 1, Mode::Skip), None, "interval not elapsed");
        let second = c.report(5 + REPORT_INTERVAL, Mode::Skip).expect("second report");
        assert!(second.starts_with("mode=skip frames=5..125"), "{second}");
        assert!(second.contains(" depth_bounds_total=1/4"), "{second}");
        assert!(second.contains(" depth_bounds_full=1/1"), "{second}");
        assert!(!second.contains("partial_min"), "no partial draws in window: {second}");

        assert_eq!(c.report(10 * REPORT_INTERVAL, Mode::Pass), None, "no new draws");

        let bounds = Some([f32::NAN, f32::NAN]);
        c.record(decide(draw(bounds), Mode::Pass), bounds);
        let third = c.report(10 * REPORT_INTERVAL, Mode::Pass).expect("NaN bounds report");
        assert!(third.contains(" partial_min=0.0000..0.0000 partial_max=0.0000..0.0000"), "{third}");
    }

    #[test]
    fn first_seen_dedups_and_caps() {
        let c = Counters::new();
        assert!(c.first_seen("abc", Class::Partial));
        assert!(!c.first_seen("abc", Class::Partial));
        assert!(c.first_seen("abc", Class::Empty));
        for i in 0..FIRST_SEEN_LIMIT - 2 {
            assert!(c.first_seen(&format!("ps{i}"), Class::Partial));
        }
        assert!(c.seen_saturated.load(Ordering::Relaxed));
        assert!(!c.first_seen("late", Class::Partial), "capped");
    }

    #[test]
    fn pso_description_shows_rt0_blend_and_depth_state() {
        use crate::backend::metal_render_map::*;
        let rt = RtBlend {
            blend_enable: true,
            logic_op_enable: false,
            src_blend: 9,
            dest_blend: 1,
            blend_op: 1,
            src_blend_alpha: 2,
            dest_blend_alpha: 1,
            blend_op_alpha: 1,
            logic_op: 0,
            render_target_write_mask: 0xf,
        };
        let face = StencilFaceDesc { fail_op: 1, depth_fail_op: 1, pass_op: 1, func: 8 };
        let input = PipelineStateInput {
            blend: BlendDesc { alpha_to_coverage: false, independent_blend_enable: false, render_targets: [rt; 8] },
            rasterizer: RasterizerDesc {
                fill_mode: 3,
                cull_mode: 1,
                front_counter_clockwise: false,
                depth_bias: 0,
                depth_bias_clamp: 0.0,
                slope_scaled_depth_bias: 0.0,
                depth_clip_enable: true,
                multisample_enable: false,
                antialiased_line_enable: false,
                forced_sample_count: 0,
                conservative_raster_enable: false,
            },
            depth_stencil: DepthStencilDesc {
                depth_enable: true,
                depth_write_mask: false,
                depth_func: 4,
                stencil_enable: false,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front: face,
                back: face,
            },
            rtv_formats: [0; 8],
            num_render_targets: 1,
            dsv_format: 0,
            sample_count: 1,
            primitive_topology_type: 3,
            strip_cut: 0,
            elements: Vec::new(),
        };
        assert_eq!(
            describe_pso(&input),
            "rt0_blend=true src=9 dst=1 op=1 src_a=2 dst_a=1 op_a=1 mask=0xf \
             depth=true write=false func=4 stencil=false"
        );
    }
}
