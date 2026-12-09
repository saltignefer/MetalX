//! `VICTORY_METAL_DIRECT_INDIRECT_COMPUTE=1|shadow` (default off): a
//! single-record indirect dispatch dispatches from the title's own argument
//! bytes, without its translation (`victory_metal::indirect`) and the fence
//! after it.
//!
//! The translation is not a copy. It bounds every axis to 65,535 (x to
//! `WIDE_X`, 2^20) and the whole grid to 2^24 groups, because a pass we
//! drop or translate wrongly leaves whatever the memory held, and a
//! dispatch of garbage runs until the host resets the display driver
//! (`crate::indirect`; slots of all ones in run 93). Nothing on the CPU
//! can read a record the GPU writes in the same submission, so the direct
//! path is only as safe as its producers. It therefore needs:
//!
//! - an eligible dispatch ([`eligible`]): one record, no count buffer, a
//!   dispatch-only signature (the host drops signatures that change root
//!   arguments), whole and 4-byte aligned inside a buffer with a GPU
//!   address, no replacement kernels after it, no reader of its translation
//!   ([`observed`]), its own translation in a serial
//!   encoder or one ordered by the title's barriers;
//! - an open gate ([`GateState`]): past the first [`QUIET_FRAMES`] frames,
//!   and [`QUIET_FRAMES`] frames from the first encoder planned after any
//!   dropped work or failed submission ([`note_drop`]) or any sampled
//!   eligible record the translation bounded, renewed by each submission
//!   of a list whose recording dropped work ([`ListDrops`]); an event
//!   after the plan sends the dispatch back to its translation, at its
//!   step ([`confirm`]) or, once the steps are built, right before the
//!   bridge takes them ([`handoff`], [`revert`]). Every
//!   [`SAMPLE_EVERY`]th frame, and while the gate is shut, eligible records
//!   are still translated, tagged (`IndirectBatch::tag_direct`), so the GPU
//!   counts the ones a direct dispatch would have run differently
//!   (`direct_indirect_wide_x_seen`).
//!
//! On a concurrent encoder the fence after the translation also ordered the
//! title's argument bytes before any later write to them in the same
//! interval. The direct dispatch keeps the fence before it and moves the one
//! after it behind itself unless a fence or the end of the encoder already
//! follows ([`Route::Direct`]).
//!
//! `shadow` encodes exactly what off does and counts what `1` would leave
//! out. It keeps the same gate and tags exactly the records `1` tags, so
//! the gate sees the same bounded records, and it carries each dispatch
//! `1` would route direct to the same confirm and handoff checks
//! ([`Route::Shadow`]): its `direct_indirect_dispatches_saved` and
//! `_skipped_drop` are what `1` would count (W12-221: a gate-blind shadow
//! counted 80,597 saved where `1` dispatched 295 direct). Both count each
//! gate event of dropped work by where it was noted ([`DropSite`]).
#![cfg_attr(not(windows), allow(dead_code))]

use super::metal_lever_telemetry::{self as lever, Count, Lever};
use super::metal_submit_plan::ComputeStep;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Adds `n` to the lever's `count` (in tests, to this thread's tally too).
fn add(count: Count, n: u64) {
    lever::add(count, n);
    #[cfg(test)]
    tests::TALLY.with(|tally| tally.borrow_mut().push((count, n)));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

impl Mode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some(value) if value.eq_ignore_ascii_case("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var("VICTORY_METAL_DIRECT_INDIRECT_COMPUTE").ok().as_deref());
        #[cfg(windows)]
        if mode != Mode::Off {
            // A pass the bridge refused, a blit's fence stand-in too, is dropped work.
            victory_metal::pass::on_refused(note_refused);
        }
        if mode != Mode::Off {
            lever::activate(Lever::DirectIndirectCompute);
            tracing::info!(?mode, quiet_frames = QUIET_FRAMES, sample_every = SAMPLE_EVERY,
                "Metal direct indirect compute: single-record dispatches without translation");
        }
        mode
    })
}

/// The frames after the start, dropped work or a bounded
/// sampled record in which every eligible record is still translated.
pub(crate) const QUIET_FRAMES: u64 = 240;
/// Every this many frames eligible records are translated and checked.
pub(crate) const SAMPLE_EVERY: u64 = 16;

/// What the encoder knows of one indirect dispatch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Facts {
    pub(crate) max_count: u32,
    pub(crate) counted: bool,
    pub(crate) stride: u32,
    /// Byte offset of its record in `buffer_len` bytes at GPU address `gpu_address`.
    pub(crate) offset: u64,
    pub(crate) buffer_len: u64,
    pub(crate) gpu_address: u64,
    /// The baseline prepared its own translation.
    pub(crate) translated: bool,
    /// Its translation heads a batch of several (`VICTORY_METAL_INDIRECT_XLATE_BATCH=1`).
    pub(crate) batch_head: bool,
    /// Replacement kernels run after it (`MetalCmd::ambient`).
    pub(crate) ambient: bool,
    /// Something reads its translation besides the dispatch ([`observed`]).
    pub(crate) observed: bool,
    /// The encoder is ordered by CCS hazards, whose access sets list no
    /// argument read of the dispatch.
    pub(crate) hazard_ordered: bool,
    /// Its buffer's guest mapping could not be refreshed at submission
    /// (`MetalIndirectArgs::stale`): the recorded allocation may not be
    /// the one the producers wrote.
    pub(crate) stale: bool,
}

/// Whether something reads an encoder's translations besides its
/// dispatches: light tracing captures the translated records, the particle
/// probe counts their workload. The frame profile counts workload too, but
/// timing and shadow runs set it, so it holds nothing back: under `1` a
/// direct dispatch is counted in `direct_indirect_dispatches_saved`, not in
/// the translation's work counters.
pub(crate) fn observed(light_traced: bool, frame_profile: bool, particle_probe: bool) -> bool {
    let _ = frame_profile;
    light_traced || particle_probe
}

/// The first fact that keeps an indirect dispatch translated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    Count,
    Multi,
    /// Not three aligned words inside an addressed, refreshed buffer, or
    /// untranslated.
    Sig,
    /// Its grid or kernels are rewritten after it, or its translation is
    /// read for workload counts or light tracing.
    Xform,
    /// Its translation is hoisted, batched, or the encoder is hazard-ordered.
    Hazard,
    /// Gate shut by a bounded sampled record.
    WideX,
    /// Gate shut by the start or dropped work.
    Drop,
}

impl Skip {
    fn count(self) -> Count {
        match self {
            Self::Count => Count::DiSkippedCount,
            Self::Multi => Count::DiSkippedMulti,
            Self::Sig => Count::DiSkippedSig,
            Self::Xform => Count::DiSkippedXform,
            Self::Hazard => Count::DiSkippedHazard,
            Self::WideX => Count::DiSkippedWideX,
            Self::Drop => Count::DiSkippedDrop,
        }
    }
}

/// Bytes of a dispatch record: the three group counts.
const DISPATCH_BYTES: u64 = 12;

/// Whether the direct path may take the dispatch, `plain`: the plan
/// translates it in its own step.
pub(crate) fn eligible(facts: &Facts, plain: bool) -> Result<(), Skip> {
    if facts.counted {
        return Err(Skip::Count);
    }
    if facts.max_count != 1 {
        return Err(Skip::Multi);
    }
    let whole = facts.offset.checked_add(DISPATCH_BYTES).is_some_and(|end| end <= facts.buffer_len);
    if facts.stride < DISPATCH_BYTES as u32 || !facts.stride.is_multiple_of(4) || !facts.offset.is_multiple_of(4)
        || !whole || facts.gpu_address == 0 || !facts.translated || facts.stale
    {
        return Err(Skip::Sig);
    }
    if facts.ambient || facts.observed {
        return Err(Skip::Xform);
    }
    if !plain || facts.batch_head || facts.hazard_ordered {
        return Err(Skip::Hazard);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gate {
    Direct,
    Sample,
    Shut(Skip),
}

/// The gate at encode frame `frame`; `drop_until`, `bounded_until`: the
/// first frame past the window of the last dropped work and bounded sampled
/// record, 0 for none. A window that saturated at `u64::MAX` never ends.
pub(crate) fn gate_at(frame: u64, drop_until: u64, bounded_until: u64) -> Gate {
    let within = |until: u64| frame < until || until == u64::MAX;
    if within(bounded_until) {
        Gate::Shut(Skip::WideX)
    } else if frame < QUIET_FRAMES || within(drop_until) {
        Gate::Shut(Skip::Drop)
    } else if frame.is_multiple_of(SAMPLE_EVERY) {
        Gate::Sample
    } else {
        Gate::Direct
    }
}

/// The events noted when an encoder planned its routes ([`GateState::plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Epoch {
    drops: u64,
    bounded: u64,
}

std::thread_local! {
    /// Drops noted on this thread, for [`ListDrops`].
    static THREAD_DROPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// One kind of event: how many were noted, how many a plan latched, and
/// the first frame past the window the latest latch opened.
struct Events {
    noted: AtomicU64,
    latched: AtomicU64,
    until: AtomicU64,
}

impl Events {
    const fn new() -> Self {
        Self { noted: AtomicU64::new(0), latched: AtomicU64::new(0), until: AtomicU64::new(0) }
    }

    /// Opens the window at `frame` for events noted up to `noted` that no
    /// plan latched yet. The window is stored before the latch count: a plan
    /// that sees the count sees the window.
    fn latch(&self, noted: u64, frame: u64) -> u64 {
        if self.latched.load(Ordering::SeqCst) < noted {
            self.until.fetch_max(frame.saturating_add(QUIET_FRAMES), Ordering::SeqCst);
            self.latched.fetch_max(noted, Ordering::SeqCst);
        }
        self.until.load(Ordering::SeqCst)
    }
}

/// The gate's state. An event (dropped work, a bounded sampled record) can
/// arrive on any thread at any time; it shuts the gate for the
/// [`QUIET_FRAMES`] frames from the first plan after it, not from whatever
/// frame planned last, and a dispatch planned before it is confirmed
/// against it ([`GateState::changed`]).
pub(crate) struct GateState {
    drops: Events,
    bounded: Events,
}

impl GateState {
    pub(crate) const fn new() -> Self {
        Self { drops: Events::new(), bounded: Events::new() }
    }

    fn note_drop(&self) {
        THREAD_DROPS.with(|drops| drops.set(drops.get().wrapping_add(1)));
        self.drops.noted.fetch_add(1, Ordering::SeqCst);
    }

    fn note_bounded(&self) {
        self.bounded.noted.fetch_add(1, Ordering::SeqCst);
    }

    /// The gate of an encoder planned at `frame`, and the events it saw.
    pub(crate) fn plan(&self, frame: u64) -> (Gate, Epoch) {
        let epoch = Epoch { drops: self.drops.noted.load(Ordering::SeqCst), bounded: self.bounded.noted.load(Ordering::SeqCst) };
        let drop_until = self.drops.latch(epoch.drops, frame);
        let bounded_until = self.bounded.latch(epoch.bounded, frame);
        (gate_at(frame, drop_until, bounded_until), epoch)
    }

    /// Why a dispatch planned at `epoch` may no longer go direct: an event since.
    pub(crate) fn changed(&self, epoch: Epoch) -> Option<Skip> {
        if self.bounded.noted.load(Ordering::SeqCst) != epoch.bounded {
            Some(Skip::WideX)
        } else if self.drops.noted.load(Ordering::SeqCst) != epoch.drops {
            Some(Skip::Drop)
        } else {
            None
        }
    }
}

static GATE: GateState = GateState::new();

/// The gate of an encoder planned at `frame` (`1` and `shadow`).
pub(crate) fn plan(frame: u64) -> (Gate, Epoch) {
    GATE.plan(frame)
}

/// Where a gate event of dropped work was noted. One dropped command may
/// be noted at two sites (a draw the encoder drops is reported to
/// telemetry and fails the submission's encode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DropSite {
    /// `metal_telemetry::record`: a dropped draw, mesh draw or dispatch.
    Telemetry,
    /// While a list recorded: an index window that `draw.rs` could not
    /// resolve, an `ExecuteIndirect` `list.rs` dropped (an argument or count
    /// window that did not resolve among them, noted once).
    Recording,
    /// A submission of a list whose recording dropped work ([`ListDrops`]).
    Replay,
    /// An encode failure of the submission (`EncodeOk::fail`), a copy left
    /// out or left to the CPU, a UAV writeback that could not encode.
    Encode,
    /// A pass the bridge refused (`victory_metal::pass::on_refused`).
    Refused,
    /// A guest argument no mapping resolves at submission (`metal_guest`).
    Guest,
    /// A failed or unavailable command buffer, a failed side upload.
    Gpu,
    /// #5981 `VICTORY_METAL_ASYNC_AS_ENCODE=1`: a top level after a failed
    /// AS op got no stand-in, so its slot named a structure not built in
    /// that command buffer (`metal_as_async`).
    RtStandin,
}

impl DropSite {
    fn count(self) -> Count {
        match self {
            Self::Telemetry => Count::DiDropTelemetry,
            Self::Recording => Count::DiDropRecording,
            Self::Replay => Count::DiDropReplay,
            Self::Encode => Count::DiDropEncode,
            Self::Refused => Count::DiDropRefused,
            Self::Guest => Count::DiDropGuest,
            Self::Gpu => Count::DiDropGpu,
            Self::RtStandin => Count::DiDropRtStandin,
        }
    }
}

/// Work was dropped or a submission failed, noted at `site`: what it would
/// have written, indirect arguments among it, may be left unwritten. Under
/// `shadow` it shuts the same gate, which routes nothing there.
pub(crate) fn note_drop(site: DropSite) {
    note_drop_with(mode(), &GATE, site);
}

fn note_drop_with(mode: Mode, gate: &GateState, site: DropSite) {
    if mode != Mode::Off {
        add(site.count(), 1);
        gate.note_drop();
    }
}

#[cfg(windows)]
fn note_refused() {
    note_drop(DropSite::Refused);
}

/// Whether recording a title list dropped work (a drop noted on its
/// recording thread while it recorded): every run of the list leaves that
/// work out again, so each submission of it notes a drop ([`Self::replay`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ListDrops(bool);

impl ListDrops {
    /// The drops noted on this thread so far, taken before recording.
    pub(crate) fn mark() -> u64 {
        THREAD_DROPS.with(std::cell::Cell::get)
    }

    /// Recording since `mark` dropped work.
    pub(crate) fn since(&mut self, mark: u64) {
        self.0 |= Self::mark() != mark;
    }

    /// The list is submitted.
    pub(crate) fn replay(self) {
        if mode() != Mode::Off && self.replay_with(&GATE) {
            add(DropSite::Replay.count(), 1);
        }
    }

    /// Notes the drop again when the recording dropped work.
    fn replay_with(self, gate: &GateState) -> bool {
        if self.0 {
            gate.note_drop();
        }
        self.0
    }
}

/// A finished command buffer's tagged records the translation bounded.
/// Only records `1` tags too are tagged ([`decide`]), so `shadow` and `1`
/// note the same.
pub(crate) fn note_bounded(records: u32) {
    note_bounded_with(mode(), &GATE, records);
}

fn note_bounded_with(mode: Mode, gate: &GateState, records: u32) {
    if records == 0 || mode == Mode::Off {
        return;
    }
    add(Count::DiWideXSeen, u64::from(records));
    gate.note_bounded();
}

/// How one dispatch of the encoder is encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// As without the switch.
    Translate,
    /// As without the switch, its translation tagged.
    Tag,
    /// From the title's bytes, untranslated; `fence_after`: a fence
    /// follows it (the one after its translation, moved); `saves_fence`:
    /// the encoder ends up with one fence fewer than with its translation.
    Direct { fence_after: bool, saves_fence: bool },
    /// `shadow`: as without the switch, untagged, where `1` routes it
    /// `Direct`. It goes through the same [`confirm`] and [`handoff`]
    /// checks, which count it as `1` would count its direct dispatch.
    Shadow { saves_fence: bool },
}

/// The route of a `Direct` (or `Shadow`) dispatch right before its
/// translation is left out: `Translate` (as planned without the switch;
/// untagged, the batch is already encoded from) when work was dropped or a
/// record bounded since the encoder planned at `epoch`.
pub(crate) fn confirm(route: Route, epoch: Epoch) -> Route {
    confirm_with(&GATE, route, epoch)
}

fn confirm_with(gate: &GateState, route: Route, epoch: Epoch) -> Route {
    if !matches!(route, Route::Direct { .. } | Route::Shadow { .. }) {
        return route;
    }
    if let Some(skip) = gate.changed(epoch) {
        add(skip.count(), 1);
        return Route::Translate;
    }
    route
}

/// Whether the encoder's confirmed `Direct` dispatches (planned at
/// `epoch`) still go direct when its steps are handed to the bridge: not
/// when work was dropped or a record bounded since the plan, then the
/// caller puts their translations back ([`revert`]). An event after the
/// handoff shuts the gate from the next plan on. `Shadow` dispatches are
/// counted the same way and have nothing to put back.
pub(crate) fn handoff(routes: &[Route], epoch: Epoch) -> bool {
    handoff_with(&GATE, routes, epoch)
}

fn handoff_with(gate: &GateState, routes: &[Route], epoch: Epoch) -> bool {
    // `1`'s direct dispatches and those `shadow` predicts: (direct, saves_fence).
    let direct = || routes.iter().filter_map(|route| match route {
        Route::Direct { saves_fence, .. } => Some((true, *saves_fence)),
        Route::Shadow { saves_fence } => Some((false, *saves_fence)),
        _ => None,
    });
    if direct().next().is_none() {
        return true;
    }
    if let Some(skip) = gate.changed(epoch) {
        add(skip.count(), direct().count() as u64);
        return !direct().any(|(direct, _)| direct);
    }
    for (direct, saves_fence) in direct() {
        add(Count::DiDirect, u64::from(direct));
        add(Count::DiDispatchesSaved, 1);
        add(Count::DiBarriersSaved, u64::from(saves_fence));
    }
    true
}

/// Replaces each direct dispatch of `steps` (`direct`: the dispatch it is)
/// with what `fallback` appends: its translation, a fence and the
/// dispatch from the translation, its pipeline and bindings bound again.
pub(crate) fn revert<T: Copy>(steps: &mut Vec<T>, direct: impl Fn(&T) -> Option<usize>, mut fallback: impl FnMut(usize, &mut Vec<T>)) {
    let mut out = Vec::with_capacity(steps.len() + 8);
    for &step in steps.iter() {
        match direct(&step) {
            Some(n) => fallback(n, &mut out),
            None => out.push(step),
        }
    }
    *steps = out;
}

/// How the encoder fences its dispatches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fencing {
    Serial,
    /// The plan's fences only.
    Concurrent,
    /// A fence after every dispatch (`ConcurrentCs::EveryDispatch`).
    EveryDispatch,
}

/// Which hazard fact kept an eligible-but-for-it dispatch translated: the
/// encoder's order (its translations are hoisted too), then a batch head,
/// then a translation hoisted or batched away from it.
fn hazard_cause(facts: &Facts) -> Count {
    if facts.hazard_ordered {
        Count::DiHazardOrdered
    } else if facts.batch_head {
        Count::DiHazardBatchHead
    } else {
        Count::DiHazardHoisted
    }
}

/// How an eligible dispatch is counted under the gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Counted {
    /// Open gate: counted when the bridge takes it ([`handoff_with`]).
    AtHandoff,
    Sampled,
    Skipped(Skip),
}

/// The route and count of an eligible dispatch under `gate`. `shadow`
/// routes as off, tags what `1` tags and counts as `1` would: on an open
/// gate its translation stays untagged, as `1` runs none there, so only
/// records `1` checks can shut the gate.
fn decide(mode: Mode, gate: Gate, fence_after: bool, saves_fence: bool) -> (Route, Counted) {
    match gate {
        Gate::Direct if mode == Mode::On => (Route::Direct { fence_after, saves_fence }, Counted::AtHandoff),
        Gate::Direct => (Route::Shadow { saves_fence }, Counted::AtHandoff),
        Gate::Sample => (Route::Tag, Counted::Sampled),
        Gate::Shut(skip) => (Route::Tag, Counted::Skipped(skip)),
    }
}

/// The route of each of `dispatches` dispatches of `plan` (`Translate`
/// for those `facts` gives none of: direct grids, dropped ones) under
/// `gate`.
pub(super) fn routes(
    mode: Mode, plan: &[ComputeStep], dispatches: usize, fencing: Fencing, gate: Gate,
    facts: impl Fn(usize) -> Option<Facts>,
) -> Vec<Route> {
    let mut routes = vec![Route::Translate; dispatches];
    if mode == Mode::Off {
        return routes;
    }
    let concurrent = fencing != Fencing::Serial;
    let mut plain = vec![false; dispatches];
    for step in plan {
        if let ComputeStep::Translate(n) = *step && n < dispatches {
            plain[n] = true;
        }
    }
    for (at, step) in plan.iter().enumerate() {
        let ComputeStep::Dispatch(n) = *step else { continue };
        let Some(facts) = facts(n) else { continue };
        add(Count::DiLooked, 1);
        if let Err(skip) = eligible(&facts, plain[n]) {
            add(skip.count(), 1);
            if skip == Skip::Hazard {
                add(hazard_cause(&facts), 1);
            }
            continue;
        }
        add(Count::DiEligible, 1);
        // The translation's fence is left out when one already follows.
        let fence_after = concurrent && !matches!(plan.get(at + 1), None | Some(ComputeStep::Barrier));
        // A fence follows every dispatch anyway when each is fenced, so the
        // one after the translation is always saved there.
        let saves_fence = concurrent && (!fence_after || fencing == Fencing::EveryDispatch);
        let (route, counted) = decide(mode, gate, fence_after, saves_fence);
        match counted {
            Counted::AtHandoff => {}
            Counted::Sampled => add(Count::DiSampled, 1),
            Counted::Skipped(skip) => add(skip.count(), 1),
        }
        routes[n] = route;
    }
    routes
}

#[cfg(test)]
mod tests {
    use super::*;
    use ComputeStep::{Barrier, Dispatch, Translate};

    std::thread_local! {
        /// The counts this thread added ([`super::add`]): the lever's totals are shared by every test.
        pub(super) static TALLY: std::cell::RefCell<Vec<(Count, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// What this thread added to `count` since the last [`take_tally`].
    fn tallied(count: Count) -> u64 {
        TALLY.with(|tally| tally.borrow().iter().filter(|(c, _)| *c == count).map(|(_, n)| n).sum())
    }

    fn take_tally() {
        TALLY.with(|tally| tally.borrow_mut().clear());
    }

    fn single() -> Facts {
        Facts {
            max_count: 1, counted: false, stride: 12, offset: 64, buffer_len: 256, gpu_address: 0x1000,
            translated: true, batch_head: false, ambient: false, observed: false, hazard_ordered: false, stale: false,
        }
    }

    #[test]
    fn the_switch_reads_one_and_shadow_and_nothing_else() {
        assert_eq!(Mode::parse(None), Mode::Off);
        for off in ["0", "", "2", "on", "true", "shadowy"] {
            assert_eq!(Mode::parse(Some(off)), Mode::Off, "{off}");
        }
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some(" shadow ")), Mode::Shadow);
        assert_eq!(Mode::parse(Some("SHADOW")), Mode::Shadow);
    }

    #[test]
    fn only_a_lone_uncounted_aligned_plain_record_is_eligible() {
        assert_eq!(eligible(&single(), true), Ok(()));
        let cases: [(fn(&mut Facts), Skip); 14] = [
            (|f| f.counted = true, Skip::Count),
            (|f| f.max_count = 2, Skip::Multi),
            (|f| f.max_count = 0, Skip::Multi),
            (|f| f.stride = 8, Skip::Sig),
            (|f| f.stride = 14, Skip::Sig),
            (|f| f.offset = 66, Skip::Sig),
            (|f| f.offset = 248, Skip::Sig),
            (|f| f.offset = u64::MAX - 3, Skip::Sig),
            (|f| f.gpu_address = 0, Skip::Sig),
            (|f| f.translated = false, Skip::Sig),
            (|f| f.stale = true, Skip::Sig),
            (|f| f.ambient = true, Skip::Xform),
            (|f| f.observed = true, Skip::Xform),
            (|f| f.hazard_ordered = true, Skip::Hazard),
        ];
        for (mutate, skip) in cases {
            let mut facts = single();
            mutate(&mut facts);
            assert_eq!(eligible(&facts, true), Err(skip), "{facts:?}");
        }
        let mut head = single();
        head.batch_head = true;
        assert_eq!(eligible(&head, true), Err(Skip::Hazard));
        assert_eq!(eligible(&single(), false), Err(Skip::Hazard), "a hoisted or batched translation");
        // The last record byte may end the buffer; a 16-byte stride is a dispatch with padding.
        let mut end = single();
        (end.offset, end.stride) = (244, 16);
        assert_eq!(eligible(&end, true), Ok(()));
        // A count buffer is refused before anything else.
        let mut both = single();
        (both.counted, both.max_count, both.gpu_address) = (true, 4, 0);
        assert_eq!(eligible(&both, true), Err(Skip::Count));
    }

    #[test]
    fn the_gate_opens_after_quiet_frames_and_samples() {
        let q = QUIET_FRAMES;
        assert_eq!(gate_at(0, 0, 0), Gate::Shut(Skip::Drop));
        assert_eq!(gate_at(q - 1, 0, 0), Gate::Shut(Skip::Drop));
        assert_eq!(gate_at(q + 1, 0, 0), Gate::Direct);
        assert_eq!(gate_at(q * 4, 0, 0), Gate::Sample, "a multiple of SAMPLE_EVERY");
        assert!(q.is_multiple_of(SAMPLE_EVERY));
        // A drop latched at frame 1000 shuts it for QUIET_FRAMES frames.
        assert_eq!(gate_at(1000, 1000 + q, 0), Gate::Shut(Skip::Drop));
        assert_eq!(gate_at(1000 + q - 1, 1000 + q, 0), Gate::Shut(Skip::Drop));
        assert_eq!(gate_at(1000 + q + 1, 1000 + q, 0), Gate::Direct);
        // A bounded record wins over a drop as the reason.
        assert_eq!(gate_at(1000, 1000 + q, 1000 + q), Gate::Shut(Skip::WideX));
        assert_eq!(gate_at(1000 + q + 1, 0, 1000 + q), Gate::Direct);
        // A window that saturated never ends, even at the last frame.
        assert_eq!(gate_at(u64::MAX, u64::MAX, 0), Gate::Shut(Skip::Drop));
        assert_eq!(gate_at(u64::MAX, 0, u64::MAX), Gate::Shut(Skip::WideX));
    }

    /// An open frame that is no sample frame.
    fn open_after(frame: u64) -> u64 {
        (frame + 1..).find(|f| gate_at(*f, 0, 0) == Gate::Direct).unwrap()
    }

    #[test]
    fn a_drop_after_a_gap_shuts_the_quiet_frames_from_the_next_plan() {
        // Astra Max: plans at frame 10, nothing until frame 501, a drop just before it.
        let gate = GateState::new();
        assert_eq!(gate.plan(10).0, Gate::Shut(Skip::Drop));
        gate.note_drop();
        let next = 501;
        assert_eq!(gate.plan(next).0, Gate::Shut(Skip::Drop), "stamped at 501, not at the last plan (10)");
        assert_eq!(gate.plan(next + QUIET_FRAMES - 1).0, Gate::Shut(Skip::Drop));
        assert_eq!(gate.plan(open_after(next + QUIET_FRAMES - 1)).0, Gate::Direct);
        // A bounded record does the same, with its own reason.
        let later = open_after(next + 10 * QUIET_FRAMES);
        gate.note_bounded();
        assert_eq!(gate.plan(later).0, Gate::Shut(Skip::WideX));
        assert_eq!(gate.plan(open_after(later + QUIET_FRAMES - 1)).0, Gate::Direct);
    }

    #[test]
    fn a_drop_at_the_last_frames_shuts_for_good_without_overflow() {
        let gate = GateState::new();
        gate.note_drop();
        assert_eq!(gate.plan(u64::MAX).0, Gate::Shut(Skip::Drop));
        assert_eq!(gate.plan(u64::MAX).0, Gate::Shut(Skip::Drop));
        let gate = GateState::new();
        gate.note_drop();
        assert_eq!(gate.plan(u64::MAX - 5).0, Gate::Shut(Skip::Drop));
        assert_eq!(gate.plan(u64::MAX).0, Gate::Shut(Skip::Drop), "the window saturates and stays shut");
    }

    #[test]
    fn an_event_after_the_plan_sends_a_direct_dispatch_back_to_its_translation() {
        let gate = GateState::new();
        let frame = open_after(QUIET_FRAMES);
        let (open, epoch) = gate.plan(frame);
        assert_eq!(open, Gate::Direct);
        let direct = Route::Direct { fence_after: true, saves_fence: false };
        assert_eq!(confirm_with(&gate, direct, epoch), direct, "no event since the plan");
        // A clamp from another thread's finished command buffer after the plan.
        gate.note_bounded();
        assert_eq!(confirm_with(&gate, direct, epoch), Route::Translate);
        assert_eq!(gate.changed(epoch), Some(Skip::WideX));
        let (_, epoch) = gate.plan(frame);
        gate.note_drop();
        assert_eq!(confirm_with(&gate, direct, epoch), Route::Translate);
        assert_eq!(gate.changed(epoch), Some(Skip::Drop));
        // Other routes pass through.
        assert_eq!(confirm_with(&gate, Route::Translate, epoch), Route::Translate);
        // The next plan latches it: the gate is shut from that frame.
        assert_eq!(gate.plan(frame + 1).0, Gate::Shut(Skip::WideX));
    }

    /// Astra Max P1 #3: an event after the confirm and before the bridge
    /// takes the steps puts the translation back, as `encode` would have.
    #[test]
    fn an_event_before_the_handoff_puts_the_translation_back() {
        let gate = GateState::new();
        let frame = open_after(QUIET_FRAMES);
        let (open, epoch) = gate.plan(frame);
        assert_eq!(open, Gate::Direct);
        let direct = Route::Direct { fence_after: true, saves_fence: true };
        let routes = [direct, Route::Translate];
        let confirmed = confirm_with(&gate, direct, epoch);
        assert_eq!(confirmed, direct);
        assert!(handoff_with(&gate, &routes, epoch), "nothing since the plan: handed off direct");
        for event in [GateState::note_drop as fn(&GateState), GateState::note_bounded] {
            let (_, epoch) = gate.plan(frame);
            assert_eq!(confirm_with(&gate, direct, epoch), direct);
            event(&gate);
            assert!(!handoff_with(&gate, &routes, epoch), "an event between confirm and handoff");
        }
        // No direct dispatch: nothing to put back, whatever happened.
        assert!(handoff_with(&gate, &[Route::Translate, Route::Tag], Epoch::default()));
        // Steps of a concurrent encoder: bar, title binds, direct dispatch 0, fence, dispatch 1.
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum S { Bar, Bind(usize), Direct(usize), Xlate(usize), Disp(usize, char) }
        let mut steps = vec![S::Bar, S::Bind(0), S::Direct(0), S::Bar, S::Bind(1), S::Disp(1, 'B')];
        revert(&mut steps, |s| match s { S::Direct(n) => Some(*n), _ => None }, |n, out| {
            out.extend([S::Xlate(n), S::Bar, S::Bind(n), S::Disp(n, 'S')]);
        });
        assert_eq!(steps, [S::Bar, S::Bind(0), S::Xlate(0), S::Bar, S::Bind(0), S::Disp(0, 'S'), S::Bar, S::Bind(1), S::Disp(1, 'B')]);
    }

    /// Astra Max P2: a list recorded with a drop renews the window each
    /// time it runs, not only when it was recorded.
    #[test]
    fn a_list_recorded_with_a_drop_shuts_the_gate_on_every_replay() {
        let gate = GateState::new();
        let mut clean = ListDrops::default();
        let mark = ListDrops::mark();
        clean.since(mark);
        assert_eq!(clean, ListDrops(false), "nothing dropped while it recorded");
        let mut list = ListDrops::default();
        let mark = ListDrops::mark();
        gate.note_drop();
        list.since(mark);
        assert_eq!(list, ListDrops(true));
        // Recorded at the start; replayed long after the recording's window closed.
        assert_eq!(gate.plan(10).0, Gate::Shut(Skip::Drop));
        let replay = open_after(10 * QUIET_FRAMES);
        assert!(!matches!(gate.plan(replay - 1).0, Gate::Shut(_)), "the recording's window has closed");
        list.replay_with(&gate);
        assert_eq!(gate.plan(replay).0, Gate::Shut(Skip::Drop), "the replay renews the window");
        assert_eq!(gate.plan(replay + QUIET_FRAMES - 1).0, Gate::Shut(Skip::Drop));
        assert_eq!(gate.plan(open_after(replay + QUIET_FRAMES - 1)).0, Gate::Direct);
        // A list with no drop does not.
        let later = open_after(replay + 4 * QUIET_FRAMES);
        clean.replay_with(&gate);
        assert_eq!(gate.plan(later).0, Gate::Direct);
    }

    #[test]
    fn concurrent_plans_see_a_latched_window() {
        let gate = GateState::new();
        gate.note_drop();
        let frame = open_after(QUIET_FRAMES);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| assert_eq!(gate.plan(frame).0, Gate::Shut(Skip::Drop)));
            }
        });
        assert_eq!(gate.plan(frame + QUIET_FRAMES - 1).0, Gate::Shut(Skip::Drop));
    }

    /// Each producer drop and GPU failure site notes a drop for the gate,
    /// named by its [`DropSite`].
    #[test]
    fn every_drop_site_shuts_the_gate() {
        let sites = [
            ("metal_telemetry.rs::record", include_str!("../metal_telemetry.rs"), "pub(crate) fn record("),
            ("list.rs ExecuteIndirect drop", include_str!("../../list.rs"), "INDIRECT.fetch_add(1"),
            ("metal_render.rs failed submission", include_str!("../metal_render.rs"), "if result.is_err() {"),
            ("metal_render.rs side upload recovery", include_str!("../metal_render.rs"), "fn side_upload_done("),
            ("metal_render.rs skipped texture copy", include_str!("../metal_render.rs"), "\"copy_tex_to_buf_unverified\""),
            ("metal_render.rs staged write", include_str!("../metal_render.rs"), "\"Metal bottom-of-pipe write exceeded staging\""),
            ("draw.rs index window", include_str!("../../draw.rs"), "Some(&self.metal_bind.index_window))) else {"),
            ("metal_render.rs missing source mip", include_str!("../metal_render.rs"), "note_missing_hit(\"copy_tex_to_buf\""),
            ("metal_render.rs byte copy fallback", include_str!("../metal_render.rs"), "unencoded_copies.push(*ranges);"),
            ("metal_render.rs refused buffer blit", include_str!("../metal_render.rs"), "writes.truncate(first_write);"),
            ("metal_render.rs command buffer unavailable", include_str!("../metal_render.rs"), "\"Metal command buffer unavailable\""),
            ("metal_render.rs writeback", include_str!("../metal_render.rs"), "\"Metal UAV writeback could not encode\""),
            ("metal_render.rs any encode failure", include_str!("../metal_render.rs"), "fn fail(&mut self) {"),
            ("metal_guest.rs unresolved refresh", include_str!("../metal_guest.rs"), "note_submit_nulls(nulls);"),
            ("list.rs replay", include_str!("../../list.rs"), "state.metal_drops.replay();"),
            ("direct_indirect.rs refused pass", include_str!("direct_indirect.rs"), "on_refused(note_refused)"),
        ];
        for (name, source, marker) in sites {
            let at = source.find(marker).unwrap_or_else(|| panic!("{name}: marker"));
            let near = &source[at.saturating_sub(200)..(at + 400).min(source.len())];
            assert!(near.contains("note_drop(") && near.contains("DropSite::") || near.contains("all_ok.fail()")
                || near.contains("on_refused(note_refused)") || near.contains("metal_drops.replay()"), "{name} does not note the drop");
        }
        // A failed argument or count lookup of `ExecuteIndirect` is noted
        // once, by its caller (`list.rs` when the execution did not run), not
        // again where the lookup failed.
        let draw = include_str!("../../draw.rs");
        let execute = &draw[draw.find("pub(crate) fn metal_execute_indirect(").expect("metal_execute_indirect")..];
        let execute = &execute[..execute.find("\n    }\n").unwrap()];
        for marker in ["metal_bind.window(m, arguments, bytes)) else {", "metal_bind.window(m, address, 4)) else {"] {
            assert!(execute.contains(marker), "{marker}");
        }
        assert!(!execute.contains("note_drop("), "a failed lookup is noted twice");
        let list = include_str!("../../list.rs");
        let not_ran = &list[list.find("    if ran {\n        return;\n    }\n    INDIRECT.fetch_add(1").expect("ExecuteIndirect drop")..];
        assert_eq!(not_ran[..not_ran.find("static SEEN").unwrap()].matches("note_drop(DropSite::Recording)").count(), 2,
            "one note on each path (a list or none)");
        // The shared paths name their sites.
        let own = include_str!("direct_indirect.rs");
        assert!(own.contains("fn note_refused() {\n    note_drop(DropSite::Refused);"));
        let render = include_str!("../metal_render.rs");
        let fail = &render[render.find("    fn fail(&mut self) {").expect("EncodeOk::fail")..];
        assert!(fail[..fail.find("\n    }\n").unwrap()].contains("note_drop(direct_indirect::DropSite::Encode);"));
        // A stand-in for a refused blit reports the pass refused (`victory_metal::pass::settle`).
        let pass = include_str!("../../../../victory-metal/src/pass.rs");
        let settle = &pass[pass.find("pub(crate) fn settle(").expect("settle")..];
        assert!(settle[..settle.find("\n}\n").unwrap()].contains("note_refused();"));
        // A refresh that keeps the recorded allocation marks the arguments stale.
        let guest = include_str!("../metal_guest.rs");
        assert!(guest.contains("args.stale |= matches!(records, Refresh::Kept | Refresh::Failed);"));
    }

    /// W12-221: drops that keep coming keep the gate shut, however long the
    /// run; it opens QUIET_FRAMES frames after the plan that latched the last.
    #[test]
    fn steady_drops_keep_the_gate_shut_until_they_stop() {
        let gate = GateState::new();
        let start = open_after(QUIET_FRAMES);
        assert_eq!(gate.plan(start).0, Gate::Direct);
        let every = QUIET_FRAMES / 2;
        let end = start + 10 * QUIET_FRAMES;
        let mut last_drop = 0;
        for frame in start + 1..=end {
            if (frame - start) % every == 1 {
                gate.note_drop();
                last_drop = frame;
            }
            assert_eq!(gate.plan(frame).0, Gate::Shut(Skip::Drop), "frame {frame}");
        }
        for frame in end + 1..last_drop + QUIET_FRAMES {
            assert_eq!(gate.plan(frame).0, Gate::Shut(Skip::Drop), "frame {frame} after the drops stopped");
        }
        assert_eq!(gate.plan(open_after(last_drop + QUIET_FRAMES - 1)).0, Gate::Direct);
    }

    /// W12-221: each list keeps its own drops: a clean list recorded on the
    /// same thread, or after a submission of a dropping one, renews nothing,
    /// and a reset list (`State::reset` makes a fresh `ListDrops`) that
    /// records clean stops renewing the window.
    #[test]
    fn only_lists_recorded_with_a_drop_renew_and_a_reset_clears_them() {
        let gate = GateState::new();
        let mut a = ListDrops::default();
        let mark = ListDrops::mark();
        gate.note_drop();
        a.since(mark);
        let mut b = ListDrops::default();
        let mark = ListDrops::mark();
        b.since(mark);
        assert_eq!((a, b), (ListDrops(true), ListDrops(false)));
        // A's submission between two of C's recording calls marks only A.
        let mut c = ListDrops::default();
        let mark = ListDrops::mark();
        c.since(mark);
        assert!(a.replay_with(&gate));
        let mark = ListDrops::mark();
        c.since(mark);
        assert_eq!(c, ListDrops(false));
        // Both submitted every frame for three windows.
        let first = open_after(10 * QUIET_FRAMES);
        for frame in first..first + 3 * QUIET_FRAMES {
            assert!(a.replay_with(&gate));
            assert!(!b.replay_with(&gate));
            assert_eq!(gate.plan(frame).0, Gate::Shut(Skip::Drop), "frame {frame}");
        }
        // A is reset and records clean; the last renewal was latched at reset - 1.
        let reset = first + 3 * QUIET_FRAMES;
        a = ListDrops::default();
        let mark = ListDrops::mark();
        a.since(mark);
        for frame in reset..reset + QUIET_FRAMES - 1 {
            assert!(!a.replay_with(&gate) && !b.replay_with(&gate));
            assert_eq!(gate.plan(frame).0, Gate::Shut(Skip::Drop), "frame {frame}");
        }
        let open = open_after(reset + QUIET_FRAMES - 2);
        assert!(!a.replay_with(&gate));
        assert_eq!(gate.plan(open).0, Gate::Direct);
    }

    /// W12-221: a pass refused on a direct frame puts that encoder's direct
    /// dispatches back and shuts the gate for QUIET_FRAMES frames; with no
    /// further refusal, and only clean lists replayed, it opens again.
    #[test]
    fn a_refusal_on_a_direct_frame_recovers_after_the_quiet_frames() {
        let gate = GateState::new();
        let frame = open_after(QUIET_FRAMES);
        let (open, epoch) = gate.plan(frame);
        assert_eq!(open, Gate::Direct);
        let direct = Route::Direct { fence_after: false, saves_fence: false };
        assert_eq!(confirm_with(&gate, direct, epoch), direct);
        // The bridge refuses an earlier pass of the same submission (`note_refused`).
        gate.note_drop();
        assert!(!handoff_with(&gate, &[direct], epoch), "put back before the bridge takes it");
        let clean = ListDrops::default();
        for f in frame + 1..=frame + QUIET_FRAMES {
            assert!(!clean.replay_with(&gate));
            assert_eq!(gate.plan(f).0, Gate::Shut(Skip::Drop), "frame {f}");
        }
        let (open, epoch) = gate.plan(open_after(frame + QUIET_FRAMES));
        assert_eq!(open, Gate::Direct, "recovered");
        assert!(handoff_with(&gate, &[direct], epoch));
    }

    /// W12-221: `shadow` keeps `1`'s gate. It predicts `Shadow` exactly
    /// where `1` routes `Direct`, tags exactly what `1` tags and counts as
    /// `1` does; it never dispatches direct.
    #[test]
    fn shadow_counts_what_one_would_under_the_same_gate() {
        for gate in [Gate::Direct, Gate::Sample, Gate::Shut(Skip::Drop), Gate::Shut(Skip::WideX)] {
            for saves_fence in [false, true] {
                let (on, on_counted) = decide(Mode::On, gate, true, saves_fence);
                let (shadow, shadow_counted) = decide(Mode::Shadow, gate, true, saves_fence);
                assert_eq!(on_counted, shadow_counted, "{gate:?}");
                match on {
                    Route::Direct { saves_fence: on_saves, .. } => assert_eq!(shadow, Route::Shadow { saves_fence: on_saves }),
                    other => assert_eq!(shadow, other, "{gate:?}: tagged alike"),
                }
            }
        }
        let plan = [Barrier, Translate(0), Barrier, Dispatch(0)];
        assert_eq!(routes(Mode::Shadow, &plan, 1, Fencing::Concurrent, Gate::Direct, |_| Some(single())),
            [Route::Shadow { saves_fence: true }]);
        assert_eq!(routes(Mode::Shadow, &plan, 1, Fencing::Concurrent, Gate::Shut(Skip::Drop), |_| Some(single())), [Route::Tag]);
    }

    /// Where a drop lands relative to the encoder's checks.
    #[derive(Clone, Copy, Debug)]
    enum DropAt {
        Never,
        BeforeConfirm,
        BeforeHandoff,
    }

    /// One concurrent encoder of two eligible dispatches planned on an open
    /// frame under `mode`, a drop noted at `at`: the encoder's
    /// (`dispatches_saved`, `skipped_drop`, `barriers_saved`, `direct`) and
    /// whether the handoff kept its routes.
    fn encoder_with_a_drop(mode: Mode, at: DropAt) -> ((u64, u64, u64, u64), bool) {
        let gate = GateState::new();
        let (open, epoch) = gate.plan(open_after(QUIET_FRAMES));
        assert_eq!(open, Gate::Direct);
        take_tally();
        let plan = [Barrier, Translate(0), Barrier, Dispatch(0), Translate(1), Barrier, Dispatch(1)];
        let mut routes = routes(mode, &plan, 2, Fencing::Concurrent, open, |_| Some(single()));
        if matches!(at, DropAt::BeforeConfirm) {
            note_drop_with(mode, &gate, DropSite::Encode);
        }
        // `confirm` at each translation step, as the encoder loop does.
        for route in &mut routes {
            *route = confirm_with(&gate, *route, epoch);
        }
        if matches!(at, DropAt::BeforeHandoff) {
            // The bridge refuses an earlier pass of the submission.
            note_drop_with(mode, &gate, DropSite::Refused);
        }
        let kept = handoff_with(&gate, &routes, epoch);
        let counts = (tallied(Count::DiDispatchesSaved), tallied(Count::DiSkippedDrop),
            tallied(Count::DiBarriersSaved), tallied(Count::DiDirect));
        (counts, kept)
    }

    /// Astra Max P1 (W12-221b): a drop after the confirm and before the
    /// handoff counts the same under `shadow` as under `1`: no saved
    /// dispatch, one `skipped_drop` each, wherever the drop lands.
    #[test]
    fn a_drop_before_the_handoff_counts_the_same_under_shadow_and_one() {
        for (at, saved, skipped, barriers) in [(DropAt::Never, 2, 0, 1), (DropAt::BeforeConfirm, 0, 2, 0), (DropAt::BeforeHandoff, 0, 2, 0)] {
            let (on, on_kept) = encoder_with_a_drop(Mode::On, at);
            let (shadow, shadow_kept) = encoder_with_a_drop(Mode::Shadow, at);
            assert_eq!((on.0, on.1, on.2), (saved, skipped, barriers), "{at:?}: `1`");
            assert_eq!((shadow.0, shadow.1, shadow.2), (on.0, on.1, on.2), "{at:?}: `shadow` counts as `1`");
            assert_eq!((on.3, shadow.3), (saved, 0), "{at:?}: only `1` dispatches direct");
            // `1` puts its translations back; `shadow` has none to put back.
            assert_eq!(on_kept, !matches!(at, DropAt::BeforeHandoff), "{at:?}");
            assert!(shadow_kept, "{at:?}");
        }
    }

    /// Astra Max P2 (W12-221b): on an open frame that is no sample frame
    /// `1` runs no translation, so `shadow` tags none: a record its
    /// untagged translation bounds leaves the gate to `1`'s events. On a
    /// sample frame both tag it and both shut.
    #[test]
    fn a_bounded_record_on_an_open_frame_shuts_shadow_only_where_one_shuts() {
        let serial = [Translate(0), Dispatch(0)];
        let next_plan = |mode: Mode, frame: u64| {
            let gate = GateState::new();
            let (open, _) = gate.plan(frame);
            let routes = routes(mode, &serial, 1, Fencing::Serial, open, |_| Some(single()));
            // The record clamps: the GPU bumps the counter of each tagged translation of it.
            let bounded = routes.iter().filter(|route| **route == Route::Tag).count() as u32;
            note_bounded_with(mode, &gate, bounded);
            gate.plan(open_after(frame)).0
        };
        let open = open_after(QUIET_FRAMES);
        assert_eq!(next_plan(Mode::On, open), Gate::Direct);
        assert_eq!(next_plan(Mode::Shadow, open), next_plan(Mode::On, open), "an open unsampled frame");
        let sample = 4 * QUIET_FRAMES;
        assert_eq!(gate_at(sample, 0, 0), Gate::Sample);
        assert_eq!(next_plan(Mode::On, sample), Gate::Shut(Skip::WideX));
        assert_eq!(next_plan(Mode::Shadow, sample), next_plan(Mode::On, sample), "a sample frame");
    }

    /// Astra Max P2 (W12-221b): the real `note_drop` path notes a drop to
    /// the gate and the recording list under `shadow` as under `1`, and
    /// none under off; a reset list (the real `State::reset` on Windows)
    /// gets a clean record, so its replays stop renewing the window.
    #[test]
    fn note_drop_shuts_the_gate_under_shadow_and_one_and_a_reset_list_stops_renewing() {
        let mut seen = Vec::new();
        for mode in [Mode::Off, Mode::Shadow, Mode::On] {
            let gate = GateState::new();
            take_tally();
            #[cfg(windows)]
            let mut state = crate::draw::State::default();
            #[cfg(not(windows))]
            let mut state = ListState::default();
            let mark = ListDrops::mark();
            note_drop_with(mode, &gate, DropSite::Recording);
            state.metal_drops.since(mark);
            let open = open_after(QUIET_FRAMES);
            let first = gate.plan(open).0;
            let replay = open_after(open + 2 * QUIET_FRAMES);
            let renewed = state.metal_drops.replay_with(&gate);
            let after_replay = gate.plan(replay).0;
            state.reset(std::ptr::null());
            let reset = open_after(replay + 2 * QUIET_FRAMES);
            let renewed_after_reset = state.metal_drops.replay_with(&gate);
            let after_reset = gate.plan(reset).0;
            seen.push((tallied(Count::DiDropRecording), renewed, first, after_replay, renewed_after_reset, after_reset));
        }
        let noted = (1, true, Gate::Shut(Skip::Drop), Gate::Shut(Skip::Drop), false, Gate::Direct);
        assert_eq!(seen[0], (0, false, Gate::Direct, Gate::Direct, false, Gate::Direct), "off notes nothing");
        assert_eq!(seen[1], noted, "shadow");
        assert_eq!(seen[2], noted, "1");
        // The production wrapper: one line handing the process's mode to
        // `note_drop_with`, so no mode is left out before it, and called
        // here it notes exactly what that mode notes.
        let src = include_str!("direct_indirect.rs");
        let wrapper = &src[src.find("pub(crate) fn note_drop(site: DropSite) {").expect("note_drop")..];
        assert_eq!(&wrapper[..wrapper.find("\n}\n").unwrap() + 2],
            "pub(crate) fn note_drop(site: DropSite) {\n    note_drop_with(mode(), &GATE, site);\n}");
        take_tally();
        note_drop(DropSite::Recording);
        assert_eq!(tallied(Count::DiDropRecording), u64::from(mode() != Mode::Off), "{:?}", mode());
    }

    /// Off Windows (no `draw`): a list state whose reset is `State::reset`'s
    /// for its drops, which the source check below holds it to.
    #[cfg(not(windows))]
    #[derive(Default)]
    struct ListState {
        metal_drops: ListDrops,
    }

    #[cfg(not(windows))]
    impl ListState {
        fn reset(&mut self, _pipeline: *const ()) {
            *self = Self::default();
        }
    }

    /// `State::reset` builds the list's state afresh from `State::default()`
    /// and carries no `metal_drops` over.
    #[test]
    fn state_reset_starts_the_list_with_a_clean_drop_record() {
        let draw = include_str!("../../draw.rs");
        let reset = &draw[draw.find("    pub(crate) fn reset(&mut self, pipeline: This) {").expect("State::reset")..];
        let reset = &reset[..reset.find("\n    }\n").unwrap()];
        assert!(reset.contains("let mut fresh = State::default();") && reset.contains("*self = fresh;"), "{reset}");
        assert!(!reset.contains("metal_drops"), "the reset carries the list's drops over");
        assert!(draw.contains("pub(crate) metal_drops: crate::backend::metal_direct_indirect::ListDrops,"));
    }

    #[test]
    fn a_hazard_skip_names_one_cause() {
        let ordered = Facts { hazard_ordered: true, batch_head: true, ..single() };
        assert_eq!((eligible(&ordered, false), hazard_cause(&ordered)), (Err(Skip::Hazard), Count::DiHazardOrdered));
        let head = Facts { batch_head: true, ..single() };
        assert_eq!((eligible(&head, true), hazard_cause(&head)), (Err(Skip::Hazard), Count::DiHazardBatchHead));
        assert_eq!((eligible(&single(), false), hazard_cause(&single())), (Err(Skip::Hazard), Count::DiHazardHoisted));
    }

    #[test]
    fn the_frame_profile_leaves_a_dispatch_eligible_and_direct() {
        let facts = |light, profile, probe| Facts { observed: observed(light, profile, probe), ..single() };
        assert_eq!(eligible(&facts(false, true, false), true), Ok(()));
        let plan = [Translate(0), Dispatch(0)];
        assert_eq!(routes(Mode::On, &plan, 1, Fencing::Serial, Gate::Direct, |_| Some(facts(false, true, false))),
            [Route::Direct { fence_after: false, saves_fence: false }]);
        assert_eq!(routes(Mode::Shadow, &plan, 1, Fencing::Serial, Gate::Sample, |_| Some(facts(false, true, false))), [Route::Tag]);
        for (light, probe) in [(true, false), (false, true), (true, true)] {
            assert_eq!(eligible(&facts(light, true, probe), true), Err(Skip::Xform));
            assert_eq!(routes(Mode::On, &plan, 1, Fencing::Serial, Gate::Direct, |_| Some(facts(light, false, probe))),
                [Route::Translate]);
        }
    }

    #[test]
    fn off_routes_everything_through_its_translation_and_counts_nothing() {
        let plan = [Barrier, Translate(0), Barrier, Dispatch(0)];
        let routes = routes(Mode::Off, &plan, 1, Fencing::Concurrent, Gate::Direct, |_| panic!("off looks at no dispatch"));
        assert_eq!(routes, [Route::Translate]);
    }

    #[test]
    fn shadow_tags_eligible_records_and_encodes_as_off() {
        let plan = [Barrier, Translate(0), Barrier, Dispatch(0), Dispatch(1), Barrier, Translate(2), Barrier, Dispatch(2)];
        let routes = routes(Mode::Shadow, &plan, 3, Fencing::Concurrent, Gate::Shut(Skip::Drop), |n| match n {
            0 => Some(single()),
            1 => None,
            _ => Some(Facts { counted: true, ..single() }),
        });
        assert_eq!(routes, [Route::Tag, Route::Translate, Route::Translate]);
        assert!(routes.iter().all(|route| !matches!(route, Route::Direct { .. })));
    }

    #[test]
    fn a_direct_dispatch_keeps_a_fence_after_it_unless_one_follows() {
        let plan = [Barrier, Translate(0), Barrier, Dispatch(0), Dispatch(1), Barrier, Translate(2), Barrier, Dispatch(2)];
        let routes = routes(Mode::On, &plan, 3, Fencing::Concurrent, Gate::Direct, |n| (n != 1).then(single));
        assert_eq!(routes, [Route::Direct { fence_after: true, saves_fence: false }, Route::Translate,
            Route::Direct { fence_after: false, saves_fence: true }]);
        // Every dispatch fenced: the fence after the translation is saved either way.
        let every = super::routes(Mode::On, &plan, 3, Fencing::EveryDispatch, Gate::Direct, |n| (n != 1).then(single));
        assert_eq!(every, [Route::Direct { fence_after: true, saves_fence: true }, Route::Translate,
            Route::Direct { fence_after: false, saves_fence: true }]);
        // A serial encoder fences nothing.
        let serial = [Translate(0), Dispatch(0), Dispatch(1)];
        assert_eq!(super::routes(Mode::On, &serial, 2, Fencing::Serial, Gate::Direct, |n| (n == 0).then(single)),
            [Route::Direct { fence_after: false, saves_fence: false }, Route::Translate]);
        // A sample frame translates and tags, a shut gate too.
        for gate in [Gate::Sample, Gate::Shut(Skip::Drop), Gate::Shut(Skip::WideX)] {
            assert_eq!(super::routes(Mode::On, &serial, 2, Fencing::Serial, gate, |n| (n == 0).then(single)), [Route::Tag, Route::Translate]);
        }
    }

    #[test]
    fn a_dispatch_without_its_own_translation_step_stays_translated() {
        // An interval site translates dispatches 0 and 1 together.
        let plan = [Barrier, ComputeStep::TranslateSite { first: 0, end: 2 }, Barrier, Dispatch(0), Dispatch(1)];
        assert_eq!(routes(Mode::On, &plan, 2, Fencing::Concurrent, Gate::Direct, |_| Some(single())), [Route::Translate; 2]);
    }
}
