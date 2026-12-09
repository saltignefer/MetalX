//! `VICTORY_METAL_CONCURRENT_INDIRECT_CLASSES` (W12-60): the two serial
//! chains of 32 classified indirect dispatches go to the exact hazard
//! planner ([`super::metal_submit_plan::ConcurrentCs::Hazards`]).
//!
//! - `4e65e4280be47b4b`: `DownsampleFarDistanceTargetDepth`, then (merged by
//!   `VICTORY_METAL_COPY_BUFFER_IN_CS`) `b7953a05b189dfc1` and
//!   `a1bf269d5b19f025` (`SortRayTiles`, then 32 indirect
//!   `Gather_Classified`): 55 title dispatches and 38 helpers, ~93 hops.
//! - `914e86141fa3b37f`: `ProcessTransmittanceVolume`, then 32 indirect
//!   classes: 33 title dispatches and 32 helpers.
//!
//! While `VICTORY_METAL_COPY_BUFFER_IN_CS` merges `4e65e428` with its
//! single-dispatch part `b7953a05`, that encoder stays serial
//! (`SerialCs::WriteParts`: a one-dispatch part keeps its own order); the
//! `a1bf269d` encoder it heads when not merged is hazard-ordered.
//!
//! Most of the 32 classes are empty grids each frame, and every one still
//! pays its own hop: a serial encoder runs `Translate, Dispatch` per class.
//!
//! The title's UAV barriers do NOT order these chains. This title records
//! almost no UAV barrier between dependent dispatches of one encoder; with
//! every encoder concurrent and ordered by the title's barriers alone
//! (`VICTORY_METAL_CONCURRENT_CS_ONLY=all`) the exposure chain read its
//! reduction before it was written and the picture went white (12-02). A
//! missing `UAVBarrier` is therefore no proof of independence here, and this
//! switch never trusts one. It uses the hazard planner the particle and cull
//! encoders already run by default (`VICTORY_METAL_PARTICLE_CONCURRENT`):
//! - every title barrier, helper (skin fill, kept value write or copy) and
//!   list boundary stays a Metal barrier;
//! - two title dispatches overlap only when their listed accesses cannot
//!   conflict (exact buffer ranges, R1 for textures: any two writes of one
//!   texture conflict, so classes writing disjoint tiles of one texture
//!   stay ordered, since their tiles are data the CPU cannot see); a
//!   dispatch whose accesses cannot all be listed is fenced on both sides;
//! - an interval's indirect argument translations move to one site at its
//!   start only when the exact guard ([`super::metal_ccs_hazards::HoistGuard`])
//!   proves no earlier dispatch of the interval writes their argument or
//!   count bytes.
//!
//! Modes (any other value logs a warning and is `Off`):
//! - `Off` (unset, blank, `0`): as before the switch.
//! - `Shadow` (`shadow`): encoders as `Off`; with the frame profile on, the
//!   planner counts what `1` would do per head (`[vm-ccs-hazards]`), and
//!   every covered encoder adds its indirect run census and plan
//!   (`[vm-indirect-classes]`, [`RunCensus`], [`PlanTally`]).
//! - `On` (`1`): the covered encoders are hazard-ordered, unless
//!   `VICTORY_METAL_CONCURRENT_CS` is `0` or `2` or `_SKIP` names them; the
//!   run census and plan are kept as in `Shadow`.
//!
//! Under either, the covered encoders' planner and hoist guard name each
//! buffer access by its backing too
//! (`metal_ccs_hazards::DispatchAccess::prove_backing`): the bytes of a
//! section view by the section, private title memory by its title range,
//! anything else unknown. Two title views of one writable section put the
//! same bytes at disjoint title and Metal addresses; without the backing
//! the planner would let a writer through one and a reader through the
//! other overlap, or hoist arguments past their producer.
//!
//! `VICTORY_METAL_SKIP_EMPTY_INDIRECT` (W12-106, [`SkipEmptyIndirect`];
//! `1` on, anything else off): a SERIAL encoder headed by one of
//! [`CLASS_HEADS`] (the merged `4e65e428` encoder stays serial) batches its
//! class translations by the serial rule `VICTORY_METAL_RT_XLATE_BATCH`
//! uses ([`super::metal_submit_plan::compute_xlate_batch_rule`],
//! [`super::metal_submit_plan::compute_indirect_batches`]): the classes of
//! one barrier-free run share one translation dispatch after their argument
//! writer (`SortRayTiles`) instead of one `Translate, Dispatch` pair each.
//! The CPU cannot skip an empty class itself: its grid is written on the
//! GPU earlier in the same encoder, and an ExecuteIndirect of no commands
//! never reaches the encoder (`list.rs` returns on `max == 0`). Skipping
//! the empty class dispatches needs a GPU-built indirect command buffer,
//! which the split bridge refuses (SB_SEL 143); the bridge side and its Z3
//! contract are in `ergo-wave/d-veha12-wave12/formal/empty-indirect-skip`.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The first pipelines of the encoders the switch covers: each chain's head
/// and every head of a part a kept write or copy split it into (the merged
/// encoder is hazard-ordered only when each part would be on its own).
pub(super) const CLASS_HEADS: [&str; 4] = ["4e65e4280be47b4b", "b7953a05b189dfc1", "a1bf269d5b19f025", "914e86141fa3b37f"];

/// Whether the encoder headed by `first_hash` is one of [`CLASS_HEADS`].
pub(super) fn covers(first_hash: &str) -> bool {
    CLASS_HEADS.iter().any(|head| head.eq_ignore_ascii_case(first_hash))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndirectClasses {
    Off,
    Shadow,
    On,
}

impl IndirectClasses {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    /// Whether `value` is set to something [`Self::parse`] does not know.
    fn unrecognized(value: Option<&str>) -> bool {
        value.map(str::trim).is_some_and(|v| !matches!(v, "" | "0")) && Self::parse(value) == Self::Off
    }

    /// `self` as the live chooser of a shadow run sees it: `Shadow` plans
    /// what `On` would.
    pub(super) fn live(self) -> Self {
        if self == Self::Shadow { Self::On } else { self }
    }

    /// Whether this mode orders the encoder headed by `first_hash` by hazards.
    pub(super) fn takes(self, first_hash: &str) -> bool {
        self == Self::On && covers(first_hash)
    }

    /// Whether this mode only counts the encoder headed by `first_hash`.
    pub(super) fn shadows(self, first_hash: &str) -> bool {
        self == Self::Shadow && covers(first_hash)
    }

    /// Whether the encoder headed by `first_hash` adds its run census.
    pub(super) fn census(self, first_hash: &str) -> bool {
        self != Self::Off && covers(first_hash)
    }

    #[cfg(windows)]
    pub(crate) fn get() -> Self {
        static MODE: std::sync::OnceLock<IndirectClasses> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = std::env::var("VICTORY_METAL_CONCURRENT_INDIRECT_CLASSES").ok();
            if Self::unrecognized(value.as_deref()) {
                tracing::warn!(value = ?value, "VICTORY_METAL_CONCURRENT_INDIRECT_CLASSES not recognized (0, 1, shadow): off");
            }
            let mode = Self::parse(value.as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, heads = ?CLASS_HEADS,
                    "Metal classified indirect chains ordered by exact data hazards (VICTORY_METAL_CONCURRENT_INDIRECT_CLASSES)");
            }
            mode
        })
    }
}

/// `VICTORY_METAL_SKIP_EMPTY_INDIRECT` (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SkipEmptyIndirect {
    Off,
    On,
}

impl SkipEmptyIndirect {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        if value.map(str::trim) == Some("1") { Self::On } else { Self::Off }
    }

    /// Whether the serial encoder headed by `first_hash` batches its class
    /// translations.
    pub(super) fn batches(self, first_hash: &str) -> bool {
        self == Self::On && covers(first_hash)
    }

    #[cfg(windows)]
    pub(crate) fn get() -> Self {
        static MODE: std::sync::OnceLock<SkipEmptyIndirect> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = std::env::var("VICTORY_METAL_SKIP_EMPTY_INDIRECT").ok();
            if value.as_deref().map(str::trim).is_some_and(|v| !matches!(v, "" | "0" | "1")) {
                tracing::warn!(value = ?value, "VICTORY_METAL_SKIP_EMPTY_INDIRECT not recognized (0, 1): off");
            }
            let mode = Self::parse(value.as_deref());
            if mode == Self::On {
                tracing::info!(heads = ?CLASS_HEADS,
                    "Metal classified indirect chains batch their translations in serial encoders (VICTORY_METAL_SKIP_EMPTY_INDIRECT)");
            }
            mode
        })
    }
}

/// One entry of a title compute run, in order, as the census reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RunItem<'a> {
    /// An encoded title dispatch (a dropped one is not an item).
    Dispatch { indirect: bool, pipeline: &'a str },
    /// A title UAV barrier batch inside the run.
    TitleBarrier,
    /// A skin fill or a kept value write or buffer copy: fenced on both sides.
    Helper,
}

/// The shortest run of consecutive indirect dispatches the census names.
pub(super) const MIN_RUN: u64 = 4;

/// What separates the indirect dispatches of one title compute run: whether
/// the title put a barrier between its classes, and how long the
/// barrier-free indirect runs are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RunCensus {
    pub(super) encoders: u64,
    pub(super) dispatches: u64,
    pub(super) indirect: u64,
    pub(super) title_barriers: u64,
    pub(super) helpers: u64,
    /// Indirect dispatches right after an indirect one, nothing between.
    pub(super) open_pairs: u64,
    /// Indirect dispatches after an indirect one with a title barrier (and
    /// no helper) between.
    pub(super) barrier_pairs: u64,
    /// Indirect dispatches after an indirect one with a helper between.
    pub(super) helper_pairs: u64,
    /// Runs of at least [`MIN_RUN`] indirect dispatches with nothing between.
    pub(super) runs: u64,
    pub(super) run_dispatches: u64,
    /// Of [`Self::runs`], those of one pipeline.
    pub(super) same_pipeline_runs: u64,
    pub(super) longest: u64,
}

impl RunCensus {
    /// The census of one encoder's items.
    pub(super) fn of<'a>(items: impl IntoIterator<Item = RunItem<'a>>) -> Self {
        let mut census = Self { encoders: 1, ..Self::default() };
        // Since the last indirect dispatch: what came between (None: a
        // direct dispatch, or no indirect dispatch yet).
        let mut gap: Option<(bool, bool)> = None;
        let mut run: (u64, Option<&str>, bool) = (0, None, true);
        for item in items {
            match item {
                RunItem::TitleBarrier => {
                    census.title_barriers += 1;
                    if let Some((barrier, _)) = &mut gap { *barrier = true; }
                    census.close(&mut run);
                }
                RunItem::Helper => {
                    census.helpers += 1;
                    if let Some((_, helper)) = &mut gap { *helper = true; }
                    census.close(&mut run);
                }
                RunItem::Dispatch { indirect: false, .. } => {
                    census.dispatches += 1;
                    gap = None;
                    census.close(&mut run);
                }
                RunItem::Dispatch { indirect: true, pipeline } => {
                    census.dispatches += 1;
                    census.indirect += 1;
                    match gap {
                        Some((_, true)) => census.helper_pairs += 1,
                        Some((true, false)) => census.barrier_pairs += 1,
                        Some((false, false)) => census.open_pairs += 1,
                        None => {}
                    }
                    gap = Some((false, false));
                    let (len, first, same) = &mut run;
                    *same &= first.is_none_or(|first| first == pipeline);
                    first.get_or_insert(pipeline);
                    *len += 1;
                }
            }
        }
        census.close(&mut run);
        census
    }

    fn close(&mut self, run: &mut (u64, Option<&str>, bool)) {
        let (len, _, same) = *run;
        if len >= MIN_RUN {
            self.runs += 1;
            self.run_dispatches += len;
            self.same_pipeline_runs += u64::from(same);
        }
        self.longest = self.longest.max(len);
        *run = (0, None, true);
    }

    fn add(&mut self, other: &Self) {
        self.encoders += other.encoders;
        self.dispatches += other.dispatches;
        self.indirect += other.indirect;
        self.title_barriers += other.title_barriers;
        self.helpers += other.helpers;
        self.open_pairs += other.open_pairs;
        self.barrier_pairs += other.barrier_pairs;
        self.helper_pairs += other.helper_pairs;
        self.runs += other.runs;
        self.run_dispatches += other.run_dispatches;
        self.same_pipeline_runs += other.same_pipeline_runs;
        self.longest = self.longest.max(other.longest);
    }

    fn line(&self, head: &str) -> String {
        format!(
            "{head}:encoders={} dispatches={} indirect={} title_barriers={} helpers={} open_pairs={} barrier_pairs={} \
             helper_pairs={} runs{MIN_RUN}={} run_dispatches={} same_pipeline_runs={} longest={}",
            self.encoders, self.dispatches, self.indirect, self.title_barriers, self.helpers, self.open_pairs,
            self.barrier_pairs, self.helper_pairs, self.runs, self.run_dispatches, self.same_pipeline_runs, self.longest,
        )
    }
}

/// What the hazard planner and hoist guard did over one covered encoder,
/// live (an encoder the switch orders) or shadow (what `1` would do).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PlanTally {
    /// Encoders planned.
    pub(super) planned: u64,
    /// Interval translations hoisted, their sites, and those kept in place
    /// by an overlapping or an unknown earlier writer.
    pub(super) hoisted: u64,
    pub(super) sites: u64,
    pub(super) overlap: u64,
    pub(super) unknown: u64,
    /// Native dispatches run concurrently, barriers put in, and dispatches
    /// unknown (of those, for an unproven backing).
    pub(super) concurrent: u64,
    pub(super) barriers: u64,
    pub(super) hazard_unknown: u64,
    pub(super) backing_unknown: u64,
}

impl PlanTally {
    /// The interval hoist's counts.
    pub(super) fn interval(&mut self, hoisted: u64, sites: u64, overlap: u64, unknown: u64) {
        self.hoisted += hoisted;
        self.sites += sites;
        self.overlap += overlap;
        self.unknown += unknown;
    }

    /// The hazard planner's counts; the encoder counts as planned.
    pub(super) fn hazards(&mut self, tally: &super::metal_ccs_hazards::EncoderHazards) {
        self.planned += 1;
        self.concurrent += tally.concurrent;
        self.barriers += tally.barriers;
        self.hazard_unknown += tally.unknown;
        self.backing_unknown += tally.backing_unknown;
    }

    fn add(&mut self, other: &Self) {
        self.planned += other.planned;
        self.interval(other.hoisted, other.sites, other.overlap, other.unknown);
        self.concurrent += other.concurrent;
        self.barriers += other.barriers;
        self.hazard_unknown += other.hazard_unknown;
        self.backing_unknown += other.backing_unknown;
    }

    fn line(&self) -> String {
        format!(
            "planned={} hoisted={} sites={} overlap={} unknown={} concurrent={} barriers={} hazard_unknown={} backing_unknown={}",
            self.planned, self.hoisted, self.sites, self.overlap, self.unknown, self.concurrent, self.barriers,
            self.hazard_unknown, self.backing_unknown,
        )
    }
}

/// The items of the title compute run `ops` (one grid per dispatch).
#[cfg(windows)]
pub(super) fn run_items<'a>(
    ops: &'a [&'a super::metal_render::MetalOp], grids: &'a [super::metal_submit_plan::DispatchGrid],
) -> impl Iterator<Item = RunItem<'a>> + 'a {
    use super::metal_render::MetalOp;
    use super::metal_submit_plan::DispatchGrid;
    let mut grids = grids.iter();
    ops.iter().filter_map(move |&op| match op {
        MetalOp::Compute(cmd) => match grids.next().expect("a grid per dispatch") {
            DispatchGrid::Dropped => None,
            grid => Some(RunItem::Dispatch {
                indirect: matches!(grid, DispatchGrid::Indirect | DispatchGrid::IndirectEarly | DispatchGrid::IndirectSite),
                pipeline: cmd.shader.hash.as_str(),
            }),
        },
        MetalOp::UavBarrier(_) => Some(RunItem::TitleBarrier),
        _ => Some(RunItem::Helper),
    })
}

type Heads = HashMap<String, (RunCensus, PlanTally)>;

static HEADS: Mutex<Option<Heads>> = Mutex::new(None);
static ENCODERS: AtomicU64 = AtomicU64::new(0);

fn with_head(head: &str, add: impl FnOnce(&mut (RunCensus, PlanTally))) -> std::sync::MutexGuard<'static, Option<Heads>> {
    let mut heads = HEADS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    add(heads.get_or_insert_with(HashMap::new).entry(head.to_ascii_lowercase()).or_default());
    heads
}

/// Every head's census and plan, by head: each field of both, zero or not.
fn heads_line(heads: &Heads) -> String {
    let mut lines: Vec<String> = heads.iter().map(|(head, (census, plan))| format!("{} {}", census.line(head), plan.line())).collect();
    lines.sort();
    lines.join(" ")
}

/// Adds one encoder's census under `head`, with its live plan when the
/// switch ordered it (`plan`); logs every head's totals at 16, 32, 64, ...
/// encoders and then every 4096.
pub(super) fn note_encoder(head: &str, census: &RunCensus, plan: Option<&PlanTally>) {
    if !tracing::enabled!(tracing::Level::INFO) {
        return;
    }
    let heads = with_head(head, |(total, planned)| {
        total.add(census);
        if let Some(plan) = plan {
            planned.add(plan);
        }
    });
    let encoders = ENCODERS.fetch_add(1, Ordering::Relaxed) + 1;
    if (encoders >= 16 && encoders.is_power_of_two()) || encoders.is_multiple_of(4096) {
        tracing::info!("[vm-indirect-classes] {}", heads_line(heads.as_ref().expect("filled")));
    }
}

/// Adds the shadow plan of one pass headed by `head` (what `1` would do);
/// logged with the next census.
pub(super) fn note_plan(head: &str, plan: &PlanTally) {
    if tracing::enabled!(tracing::Level::INFO) {
        drop(with_head(head, |(_, planned)| planned.add(plan)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GATHER: &str = "a1bf269d5b19f025";

    fn indirect(pipeline: &str) -> RunItem<'_> {
        RunItem::Dispatch { indirect: true, pipeline }
    }

    fn direct(pipeline: &str) -> RunItem<'_> {
        RunItem::Dispatch { indirect: false, pipeline }
    }

    #[test]
    fn switch_parses_and_only_on_takes_the_class_heads() {
        assert_eq!(IndirectClasses::parse(None), IndirectClasses::Off);
        for off in ["", "0", "2", "on", "Shadow"] {
            assert_eq!(IndirectClasses::parse(Some(off)), IndirectClasses::Off, "{off}");
        }
        assert_eq!(IndirectClasses::parse(Some(" 1 ")), IndirectClasses::On);
        assert_eq!(IndirectClasses::parse(Some("shadow")), IndirectClasses::Shadow);
        assert!(!IndirectClasses::unrecognized(None));
        assert!(!IndirectClasses::unrecognized(Some("0")));
        assert!(!IndirectClasses::unrecognized(Some("")));
        assert!(IndirectClasses::unrecognized(Some("on")));
        for head in CLASS_HEADS {
            assert!(IndirectClasses::On.takes(head));
            assert!(IndirectClasses::On.takes(&head.to_ascii_uppercase()));
            assert!(!IndirectClasses::Shadow.takes(head));
            assert!(!IndirectClasses::Off.takes(head));
            assert!(IndirectClasses::Shadow.shadows(head));
            assert!(!IndirectClasses::On.shadows(head));
            assert!(IndirectClasses::Shadow.census(head) && IndirectClasses::On.census(head));
            assert!(!IndirectClasses::Off.census(head));
        }
        for other in ["5e436c09d90ed218", "4e7bba07ffbe5625", "4e65e428", ""] {
            assert!(!IndirectClasses::On.takes(other) && !IndirectClasses::Shadow.shadows(other), "{other}");
        }
        assert_eq!(IndirectClasses::Shadow.live(), IndirectClasses::On);
        assert_eq!(IndirectClasses::Off.live(), IndirectClasses::Off);
    }

    #[test]
    fn skip_empty_switch_is_one_and_takes_the_class_heads_only() {
        assert_eq!(SkipEmptyIndirect::parse(None), SkipEmptyIndirect::Off);
        for off in ["", "0", "2", "on", "shadow", "true"] {
            assert_eq!(SkipEmptyIndirect::parse(Some(off)), SkipEmptyIndirect::Off, "{off}");
        }
        assert_eq!(SkipEmptyIndirect::parse(Some(" 1 ")), SkipEmptyIndirect::On);
        for head in CLASS_HEADS {
            assert!(SkipEmptyIndirect::On.batches(head));
            assert!(SkipEmptyIndirect::On.batches(&head.to_ascii_uppercase()));
            assert!(!SkipEmptyIndirect::Off.batches(head));
        }
        for other in ["5e436c09d90ed218", "11eeb27c00000000", "4e65e428", ""] {
            assert!(!SkipEmptyIndirect::On.batches(other), "{other}");
        }
    }

    /// The `4e65e428` shape: two direct dispatches, then 32 classes with no
    /// title barrier between them.
    #[test]
    fn census_names_a_barrier_free_run_of_classes() {
        let items = [direct("4e65e4280be47b4b"), direct(GATHER)].into_iter().chain([indirect(GATHER); 32]);
        let census = RunCensus::of(items);
        assert_eq!(census, RunCensus {
            encoders: 1, dispatches: 34, indirect: 32, open_pairs: 31, runs: 1, run_dispatches: 32,
            same_pipeline_runs: 1, longest: 32, ..RunCensus::default()
        });
    }

    #[test]
    fn census_splits_runs_at_title_barriers_and_helpers() {
        let items = [
            indirect("a"), indirect("b"), indirect("a"), indirect("a"),
            RunItem::TitleBarrier, RunItem::TitleBarrier,
            indirect("a"), indirect("a"), indirect("a"),
            RunItem::Helper,
            indirect("c"), direct("d"), indirect("c"),
            RunItem::TitleBarrier, RunItem::Helper,
            indirect("c"), indirect("c"), indirect("c"), indirect("c"),
        ];
        let census = RunCensus::of(items);
        assert_eq!(census, RunCensus {
            encoders: 1, dispatches: 14, indirect: 13, title_barriers: 3, helpers: 2,
            open_pairs: 3 + 2 + 3, barrier_pairs: 1, helper_pairs: 1 + 1,
            runs: 2, run_dispatches: 8, same_pipeline_runs: 1, longest: 4,
        });
    }

    #[test]
    fn census_of_nothing_is_one_empty_encoder() {
        let census = RunCensus::of(std::iter::empty());
        assert_eq!(census, RunCensus { encoders: 1, ..RunCensus::default() });
        assert!(census.line("h").ends_with("runs4=0 run_dispatches=0 same_pipeline_runs=0 longest=0"));
    }

    /// A head's line lists every plan field, zero or not: a class head with
    /// no concurrent and no unknown dispatch still shows what it planned.
    #[test]
    fn heads_line_lists_every_plan_field_even_when_zero() {
        let mut plan = PlanTally::default();
        plan.interval(32, 1, 0, 0);
        plan.hazards(&super::super::metal_ccs_hazards::EncoderHazards { dispatches: 34, barriers: 2, ..Default::default() });
        let mut heads = Heads::new();
        heads.insert(GATHER.to_owned(), (RunCensus::of([indirect(GATHER); 4]), plan));
        heads.insert("914e86141fa3b37f".to_owned(), (RunCensus::of(std::iter::empty()), PlanTally::default()));
        let line = heads_line(&heads);
        assert!(line.contains(" planned=1 hoisted=32 sites=1 overlap=0 unknown=0 concurrent=0 barriers=2 hazard_unknown=0 backing_unknown=0"), "{line}");
        assert!(line.starts_with("914e86141fa3b37f:encoders=1 "), "{line}");
        assert!(line.contains("longest=0 planned=0 hoisted=0 sites=0 overlap=0 unknown=0 concurrent=0 barriers=0 hazard_unknown=0 backing_unknown=0 a1bf"), "{line}");
        let mut total = plan;
        total.add(&plan);
        assert_eq!((total.planned, total.hoisted, total.barriers), (2, 64, 4));
    }

    #[test]
    fn census_totals_add_by_head() {
        let one = RunCensus::of([indirect("a"); 5]);
        let mut total = RunCensus::of([indirect("a"); 6]);
        total.add(&one);
        assert_eq!((total.encoders, total.dispatches, total.runs, total.longest, total.open_pairs), (2, 11, 2, 6, 9));
        assert!(total.line("h").starts_with("h:encoders=2 dispatches=11 indirect=11 title_barriers=0"));
    }
}
