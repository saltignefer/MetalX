//! `VICTORY_METAL_HAZARD_XLATE_BATCH` (G2, off by default): where a
//! hazard-ordered compute encoder (`ConcurrentCs::Hazards`) translates the
//! arguments of its indirect dispatches.
//!
//! Off, each translation sits right before its dispatch or at the start of
//! its title barrier interval (`VICTORY_METAL_INDIRECT_INTERVAL`), fenced
//! `Barrier, Translate, Barrier`. Every fence clears the hazard wave, so two
//! indirect dispatches never share one.
//!
//! `1` plans the encoder's waves dry first, with no translation fences
//! ([`dry_plan`]): on the live wave's constructor (`HazardWave::for_head` of
//! the R1 scope head, never `dry_for_head`), with the live collects (the
//! encoder's access memo and its `backed`, `rt_wave` and `sole`), and with
//! the title barriers, helpers and ambient fences of the live plan. Each dry
//! wave with a translated dispatch then gets one site of its translations
//! before its first translated dispatch, `Barrier, TranslateSite, Barrier`
//! ([`batched_plan`]). The pre-site barrier is unconditional. A dispatch's
//! access reads its argument and count bytes (`DispatchAccess::indirect`), so
//! no dispatch of a wave writes another's arguments: one site per wave is
//! exact (Resy's design §2, Loopy's `formal/hazard-xlate-batch` SPEC).
//!
//! The live decisions agree by construction, nothing drifted: the live
//! wave clears where the dry one does. A site's fences are full barriers
//! and clear the live wave before the site's first member, where the dry
//! wave starts over too ([`dry_plan`]); a dispatch after a helper the live
//! loop may not have fenced fences both ([`Live::first_record`]). Any other
//! wave start, a narrowed buffer barrier among them, is the same hazard
//! decision in both. A live
//! wave start (a barrier or an empty wave) on a dispatch where the dry plan
//! started none is a mismatch, a drifted collect's ([`Live`]). From there
//! to the end of the encoder every translation goes in place as off, the
//! mismatching dispatch's again, and no site opens. `mismatch` forces one
//! per encoder for the Mac smoke of that path. `shadow` plans dry and
//! counts; the encoder is encoded as off. Each writes `[vm-hazard-xlate]`
//! ([`note`]), one line per [`WINDOW`] encoders: under `shadow` against
//! the plan off encodes, under `1` against the plan with every translation
//! in place (`base=`).
//!
//! The lever takes only hazard-ordered encoders whose plan names bytes by
//! their backing (`backed`, SPEC hole F) and has no direct indirect route
//! (hole C, [`routes_allow`]). Everything here is a pure function the host
//! tests run; `metal_render/hazard_xlate_batch.rs` feeds it.

use super::metal_ccs_hazards::{DispatchAccess, HazardWave, WaveDecision};
use super::metal_submit_plan::{ComputeStep, DispatchGrid};

/// The lever's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// Unset, `0` or any other value: as before the lever.
    Off,
    /// `shadow`: plans dry and counts, encodes as off.
    Shadow,
    /// `1`: encodes the batched plan.
    On,
    /// `mismatch`: `1` with a mismatch forced on each encoder's first
    /// dispatch that joins a wave, so the fallback runs (a debug value
    /// for the Mac smoke; never a default).
    Mismatch,
}

impl Mode {
    /// The mode of `value`, and whether it is a value the lever does not
    /// know (read as off, with a warning).
    pub(super) fn parse(value: Option<&str>) -> (Self, bool) {
        match value.map(str::trim) {
            None | Some("" | "0") => (Self::Off, false),
            Some("1") => (Self::On, false),
            Some("shadow") => (Self::Shadow, false),
            Some("mismatch") => (Self::Mismatch, false),
            Some(_) => (Self::Off, true),
        }
    }

    /// The line [`Self::get`] logs once, under `shadow`, `1` and `mismatch`
    /// (none off). `xlate_batch_active=1` is the lever's own counter (an
    /// integer no other module prints, for an A/B run's `lever_counter`):
    /// a `[vm-hazard-xlate]` window may hold only skips.
    pub(super) fn start_line(self) -> Option<String> {
        let active: u32 = 1;
        (self != Self::Off).then(|| {
            format!("[vm-hazard-xlate] xlate_batch_active={active} mode={self:?} indirect translations by hazard wave (VICTORY_METAL_HAZARD_XLATE_BATCH)")
        })
    }

    /// It encodes the batched plan (`1`, `mismatch`).
    pub(super) fn encodes(self) -> bool {
        matches!(self, Self::On | Self::Mismatch)
    }

    pub(super) fn get() -> Self {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = victory_flags::flag_var!("VICTORY_METAL_HAZARD_XLATE_BATCH");
            let (mode, unknown) = Self::parse(value.as_deref());
            if unknown {
                tracing::warn!(value = value.as_deref().unwrap_or(""),
                    "[vm-hazard-xlate] VICTORY_METAL_HAZARD_XLATE_BATCH takes `0`, `shadow`, `1` or `mismatch`: this value is off");
            }
            if let Some(line) = mode.start_line() {
                tracing::info!("{line}");
            }
            mode
        })
    }
}

/// Why a hazard-ordered encoder with translations keeps the old path
/// (`skip_*` of `[vm-hazard-xlate]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Skip {
    /// Its plan does not name bytes by their backing: an argument write
    /// through another mapping of the same title bytes is invisible to the
    /// collector (SPEC hole F, mutant M9).
    Unbacked,
    /// A dispatch has a direct indirect route (`DIRECT_INDIRECT_COMPUTE`):
    /// its fence skip would eat a site fence (hole C, mutant H3). Hazard
    /// order refuses the route (`Skip::Hazard`), so this never counts.
    Direct,
}

impl Skip {
    const COUNT: usize = 2;
    const KEYS: [&'static str; Self::COUNT] = ["unbacked", "direct"];
}

/// What the encoder loop takes from the lever for one compute encoder
/// ([`gate`]). The loop destructures it with no `..`, so a field it stops
/// using is an unused binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EncoderGate {
    /// `Some`: G2 plans the encoder (`On` encodes its plan, `Shadow`
    /// counts it).
    pub(super) mode: Option<Mode>,
    /// The encoder keeps its interval and rolling sites (R11: `1` plans
    /// every translation itself, and the site iterators are positional).
    pub(super) interval: bool,
    /// The encoder needs an access memo, so its dry plan and its live loop
    /// decide on one collect of each dispatch (SPEC hole E). `shadow` adds
    /// none: it encodes as off, collects and all.
    pub(super) memo: bool,
    /// Why it keeps the old path.
    pub(super) skip: Option<Skip>,
}

/// The [`EncoderGate`] of an encoder: `hazards`, ordered by hazards;
/// `backed`, its plan names bytes by their backing; `translated`, some
/// indirect dispatch of it is translated.
pub(super) fn gate(mode: Mode, hazards: bool, backed: bool, translated: bool) -> EncoderGate {
    let old = EncoderGate { mode: None, interval: true, memo: false, skip: None };
    if mode == Mode::Off || !hazards || !translated {
        return old;
    }
    if !backed {
        return EncoderGate { skip: Some(Skip::Unbacked), ..old };
    }
    EncoderGate { mode: Some(mode), interval: !mode.encodes(), memo: mode.encodes(), skip: None }
}

/// [`gate`] under the switch, a skip counted. Off, one read of the switch.
pub(super) fn gate_env(hazards: bool, backed: bool, translated: impl FnOnce() -> bool) -> EncoderGate {
    let mode = Mode::get();
    if mode == Mode::Off || !hazards {
        return gate(Mode::Off, hazards, backed, false);
    }
    let gate = gate(mode, hazards, backed, translated());
    if let Some(skip) = gate.skip {
        note(|totals| totals.skip(skip));
    }
    gate
}

/// Whether G2 may plan an encoder whose dispatches' direct indirect routes
/// are as `any_direct` says (R3). Hazard order refuses the route, so a
/// direct one is a bug: asserted in debug builds, the old path otherwise.
pub(super) fn routes_allow(any_direct: bool) -> Result<(), Skip> {
    debug_assert!(!any_direct, "a hazard-ordered encoder has a direct indirect route (direct_indirect::eligible refuses it)");
    if any_direct {
        note(|totals| totals.skip(Skip::Direct));
        return Err(Skip::Direct);
    }
    Ok(())
}

/// The grid a dispatch has in the dry plan's steps: its own, with no
/// translation (the dry plan places none).
pub(super) fn stripped(grid: DispatchGrid) -> DispatchGrid {
    match grid {
        DispatchGrid::Indirect | DispatchGrid::IndirectEarly | DispatchGrid::IndirectSite => DispatchGrid::Direct,
        other => other,
    }
}

/// The dispatches of an encoder as the dry plan reads them.
pub(super) trait Dispatches {
    /// Its native records (an indirect dispatch's translated records, one
    /// for a grid).
    fn records(&self, n: usize) -> usize;
    /// Its arguments are translated in this encoder: a member of its wave's
    /// site.
    fn translated(&self, n: usize) -> bool;
    /// Replacement kernels follow it, fenced on both sides
    /// (`MetalCmd::ambient`).
    fn ambient(&self, n: usize) -> bool;
    /// Calls `decide` once with its access as the live loop collects it,
    /// its shader and whether it is an indirect title dispatch.
    fn with_access(&mut self, n: usize, decide: &mut dyn FnMut(&DispatchAccess, &str, bool));
}

/// How the live loop collects an encoder's dispatches, which the dry plan
/// collects the same way (SPEC hole E): its plan names bytes by backing, it
/// is a ray-resolve wave, it is the only encoder of its slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Collects {
    pub(super) backed: bool,
    pub(super) rt: bool,
    pub(super) sole: bool,
}

/// The dispatch began a wave on its first record (both waves start over
/// there when it opens a site).
const START: u8 = 1;
/// A later record of the dispatch began a wave: the next member opens a
/// site of its own (R10).
const SPLIT: u8 = 2;
/// The dispatch is translated: a member of a site.
const MEMBER: u8 = 4;
/// A site translated it (live).
const SITED: u8 = 8;
/// It was translated in place after a mismatch (live).
const IN_PLACE: u8 = 16;
/// It is the first dispatch after a cut the live wave may not have seen
/// (a skin fill, an ambient dispatch): the dry wave starts over before its
/// first record, and the live loop fences there ([`Live::first_record`]).
const FENCE: u8 = 32;

/// One site of the batched plan: before dispatch `at` (its first member,
/// `first`), the translations of the members among dispatches `first..end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Site {
    pub(super) at: usize,
    pub(super) first: usize,
    pub(super) end: usize,
    pub(super) members: u32,
}

/// The dry plan of an encoder's waves ([`dry_plan`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct DryPlan {
    /// Per dispatch index: [`START`], [`SPLIT`], [`MEMBER`], [`FENCE`].
    flags: Vec<u8>,
    /// In plan order: one per wave with a member, from its first member.
    pub(super) sites: Vec<Site>,
    /// Records that began a wave.
    pub(super) waves: u64,
    /// Dry barrier decisions (the barriers the live loop places by hazard;
    /// a site's fences are counted as plan barriers).
    pub(super) hazard_barriers: u64,
    /// [`FENCE`]s with no site there: at most one barrier each (none where
    /// the live loop's last step is a barrier already).
    pub(super) fences: u64,
    /// Translated dispatches.
    pub(super) members: u64,
    /// Planned dispatches.
    pub(super) dispatches: u64,
}

#[cfg(test)]
impl DryPlan {
    /// Whether dispatch `n` begins a wave.
    pub(super) fn starts(&self, n: usize) -> bool {
        self.flags.get(n).is_some_and(|flags| flags & START != 0)
    }
}

/// What came since the last dispatch that decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// A dispatch decided since.
    No,
    /// A barrier: both waves are empty.
    Fresh,
    /// A skin fill or an ambient dispatch with nothing decided since: the
    /// live wave may hold more than the dry one, so the next dispatch fences.
    Fence,
}

/// The dry plan of the encoder whose steps without translations are
/// `stripped` (`dispatches` title dispatches), decided on `wave` (the live
/// wave's constructor). Title barriers and value writes clear the wave as
/// the live loop clears it.
///
/// A site opens before a member with no open site, or before a member
/// whose first record would begin a wave: both waves start over there (the
/// site's fences in the live loop), so the member begins one. Members join
/// the open site until a dispatch begins a wave, a later record does (R10),
/// or a helper or an ambient dispatch comes (no site crosses one, X4). A
/// dispatch after a helper the live loop may not have fenced takes a
/// [`FENCE`]. Nothing drifted, the live wave equals the dry one at every
/// decision: they start over at the same places, and decide the same
/// otherwise (a narrowed barrier keeps the same textures in both).
pub(super) fn dry_plan(stripped: &[ComputeStep], dispatches: usize, wave: &mut HazardWave, feed: &mut impl Dispatches) -> DryPlan {
    let mut plan = DryPlan { flags: vec![0; dispatches], ..DryPlan::default() };
    // The open site: members join it until a wave start, a split or a cut.
    let mut site: Option<Site> = None;
    let mut cut = Cut::Fresh;
    for &step in stripped {
        match step {
            ComputeStep::Barrier | ComputeStep::WriteBuffer { .. } => {
                wave.clear();
                cut = Cut::Fresh;
                plan.sites.extend(site.take());
            }
            ComputeStep::SkinFill(_) => {
                if cut == Cut::No {
                    cut = Cut::Fence;
                }
                plan.sites.extend(site.take());
            }
            ComputeStep::Translate(_) | ComputeStep::TranslateSite { .. } => {
                debug_assert!(false, "the dry plan's steps have no translation");
                wave.clear();
                cut = Cut::Fresh;
                plan.sites.extend(site.take());
            }
            ComputeStep::Dispatch(n) => {
                let records = feed.records(n);
                let member = feed.translated(n);
                let fence = cut == Cut::Fence && records > 0;
                // A member with no open site opens one before itself: its fences
                // are full barriers, so both waves start over there.
                let mut opens = member && site.is_none();
                if fence || opens {
                    wave.clear();
                }
                let (mut starts, mut splits) = (false, false);
                feed.with_access(n, &mut |access, shader, indirect| {
                    for record in 0..records {
                        let (mut decision, _) = wave.decide_record(access, shader, indirect, record > 0, None);
                        if record == 0 && member && !opens && matches!(decision, WaveDecision::First | WaveDecision::Barrier) {
                            // A member that starts a wave takes a site of its own.
                            wave.clear();
                            decision = wave.decide_record(access, shader, indirect, false, None).0;
                            opens = true;
                        }
                        let begins = matches!(decision, WaveDecision::First | WaveDecision::Barrier);
                        plan.waves += u64::from(begins);
                        plan.hazard_barriers += u64::from(decision == WaveDecision::Barrier);
                        if record == 0 {
                            starts = begins;
                        } else {
                            splits |= begins;
                        }
                    }
                });
                plan.dispatches += 1;
                if opens || starts {
                    plan.sites.extend(site.take());
                }
                if opens {
                    site = Some(Site { at: n, first: n, end: n + 1, members: 0 });
                }
                plan.flags[n] = if opens || starts { START } else { 0 }
                    | if splits { SPLIT } else { 0 }
                    | if member { MEMBER } else { 0 }
                    | if fence { FENCE } else { 0 };
                if member {
                    plan.members += 1;
                    let site = site.as_mut().expect("a member has a site");
                    site.end = n + 1;
                    site.members += 1;
                }
                if records > 0 {
                    cut = Cut::No;
                }
                if splits {
                    // The wave began inside this dispatch: the next member takes a new site (R10).
                    plan.sites.extend(site.take());
                }
                if feed.ambient(n) {
                    wave.clear();
                    cut = Cut::Fence;
                    plan.sites.extend(site.take());
                }
            }
        }
    }
    plan.sites.extend(site.take());
    let sited: std::collections::HashSet<usize> = plan.sites.iter().map(|site| site.at).collect();
    plan.fences = plan.flags.iter().enumerate().filter(|&(n, flags)| flags & FENCE != 0 && !sited.contains(&n)).count() as u64;
    plan
}

/// The batched plan: `stripped` with each site of `sites` before its
/// dispatch as `Barrier, TranslateSite, Barrier`. The barrier before is
/// there always (R2, mutant H2): the title's, a helper's or its own.
pub(super) fn batched_plan(stripped: &[ComputeStep], sites: &[Site], plan: &mut Vec<ComputeStep>) {
    plan.clear();
    let mut sites = sites.iter().peekable();
    for &step in stripped {
        if let ComputeStep::Dispatch(n) = step
            && let Some(site) = sites.next_if(|site| site.at == n)
        {
            if plan.last() != Some(&ComputeStep::Barrier) {
                plan.push(ComputeStep::Barrier);
            }
            plan.push(ComputeStep::TranslateSite { first: site.first, end: site.end });
            plan.push(ComputeStep::Barrier);
        }
        plan.push(step);
    }
    debug_assert!(sites.next().is_none(), "every site at a planned dispatch");
}

/// The live encoder loop on one dispatch's first record, as `1` drives it
/// ([`Live::first_record`]). `metal_render` implements it on its steps;
/// the host tests on their simulated loop.
pub(super) trait LiveLoop {
    /// A barrier unless the last step is one (`true`: one was added).
    /// `clear`: the live wave (and its dry twins) start over.
    fn barrier(&mut self, clear: bool) -> bool;
    /// The dispatch's translation in place, as `ComputeStep::Translate`
    /// encodes it, unfenced.
    fn translate(&mut self);
    /// The live decision on its first record, its barrier encoded.
    fn decide(&mut self) -> WaveDecision;
}

/// The live loop's side of `1` (SPEC §4 R1, R9): which sites it encodes and
/// which translations go in place.
///
/// - [`Self::site`]: a `TranslateSite` step is encoded until a mismatch.
/// - [`Self::first_record`]: a dispatch's first record, before its bindings.
/// - [`Self::decided`]: the live decision on a later record. A wave start
///   the dry plan did not make is a mismatch: from there every translation
///   goes in place, fenced on both sides as off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Live {
    flags: Vec<u8>,
    fallback: bool,
    /// `mismatch`: force one on the first dispatch that joins a wave.
    force: bool,
    /// The encoder fell back.
    pub(super) mismatch: bool,
    /// Translations in place of dispatches a site translated already.
    pub(super) retranslated: u64,
    /// Translations in place of dispatches whose site did not run.
    pub(super) in_place: u64,
    /// Dry wave starts the live wave joined: the dry plan was stricter, which
    /// costs concurrency only (R9). Only a drifted collect makes one.
    pub(super) dry_stricter: u64,
    /// Barriers [`FENCE`] added.
    pub(super) fences: u64,
}

impl Live {
    pub(super) fn new(plan: &DryPlan, mode: Mode) -> Self {
        Self {
            flags: plan.flags.clone(),
            fallback: false,
            force: mode == Mode::Mismatch,
            mismatch: false,
            retranslated: 0,
            in_place: 0,
            dry_stricter: 0,
            fences: 0,
        }
    }

    /// The site of members `first..end` is encoded (`false` after a mismatch).
    pub(super) fn site(&mut self, first: usize, end: usize) -> bool {
        if self.fallback {
            return false;
        }
        for flags in &mut self.flags[first..end] {
            if *flags & MEMBER != 0 {
                *flags |= SITED;
            }
        }
        true
    }

    /// Dispatch `n`'s first record: after a mismatch its translation in
    /// place, fenced as off; at a [`FENCE`], a barrier that clears the live
    /// wave as the dry plan cleared its own; the decision; on a mismatch,
    /// its translation in place after the decision's barrier, then a
    /// barrier. Those two order the translation but end no wave: the wave
    /// keeps the dispatch.
    pub(super) fn first_record(&mut self, n: usize, live: &mut impl LiveLoop) -> WaveDecision {
        if self.fallback && self.take_in_place(n) {
            live.barrier(true);
            live.translate();
            live.barrier(true);
        } else if self.flags[n] & FENCE != 0 {
            self.fences += u64::from(live.barrier(true));
        }
        let decision = live.decide();
        if self.decided(n, 0, decision) {
            live.barrier(false);
            live.translate();
            live.barrier(false);
        }
        decision
    }

    /// The live `decision` on record `record` of dispatch `n`: `true` when
    /// `n`'s translation goes in place right after it (a first record only).
    pub(super) fn decided(&mut self, n: usize, record: usize, decision: WaveDecision) -> bool {
        if self.fallback {
            return false;
        }
        let begins = matches!(decision, WaveDecision::First | WaveDecision::Barrier);
        let flags = self.flags[n];
        if record > 0 {
            // `n`'s first record read its translation after every earlier
            // write the live wave orders: only later dispatches fall back.
            if begins && flags & SPLIT == 0 {
                self.fall_back();
            }
            return false;
        }
        if flags & START != 0 {
            // A dry wave start: the live wave starts over here too (a
            // site's fences, or the same decision). Only a drift joins.
            self.dry_stricter += u64::from(!begins);
            return false;
        }
        if !begins && !self.force {
            return false;
        }
        self.fall_back();
        self.take_in_place(n)
    }

    fn fall_back(&mut self) {
        self.fallback = true;
        self.mismatch = true;
    }

    fn take_in_place(&mut self, n: usize) -> bool {
        let flags = &mut self.flags[n];
        if *flags & MEMBER == 0 || *flags & IN_PLACE != 0 {
            return false;
        }
        *flags |= IN_PLACE;
        if *flags & SITED != 0 { self.retranslated += 1 } else { self.in_place += 1 }
        true
    }
}

/// The heads `[vm-hazard-xlate]` names apart (Resy §3.3), then `other`.
pub(super) const HEADS: [&str; 4] = ["914e8614", "9146291b", "4e7bba07", "91b10a73"];

/// Which of [`HEADS`] `head` is, or `HEADS.len()` for any other.
pub(super) fn head_index(head: &str) -> usize {
    HEADS.iter().position(|prefix| head.len() >= prefix.len() && head[..prefix.len()].eq_ignore_ascii_case(prefix)).unwrap_or(HEADS.len())
}

/// One planned encoder's numbers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EncoderNote {
    pub(super) dispatches: u64,
    pub(super) members: u64,
    /// Translation steps of the plan G2 replaces (`base`: under `shadow`
    /// the plan off encodes, interval sites and all; under `1` the plan
    /// with every translation in place, its interval turned off).
    pub(super) sites_now: u64,
    /// Barriers of that plan.
    pub(super) barriers_now: u64,
    /// G2's sites and its plan's barriers.
    pub(super) sites: u64,
    pub(super) barriers: u64,
    /// G2's dry waves, the dry barrier decisions it keeps, and its
    /// fences (under `1` the ones the live loop added).
    pub(super) waves: u64,
    pub(super) hazard_barriers: u64,
    pub(super) fences: u64,
    /// The encoded waves: records not decided concurrent by the live wave.
    pub(super) waves_now: u64,
    /// The encoded hazard barriers (under `shadow` off's).
    pub(super) live_hazard: u64,
    /// `1`: 1 when the encoder fell back.
    pub(super) mismatch: u64,
    pub(super) retranslated: u64,
    pub(super) in_place: u64,
    pub(super) dry_stricter: u64,
}

impl EncoderNote {
    /// The note of a dry `plan` against the plan it replaces (`base`) and
    /// the batched one (`batched`).
    pub(super) fn of(plan: &DryPlan, base: &[ComputeStep], batched: &[ComputeStep]) -> Self {
        let count = |steps: &[ComputeStep], what: fn(&ComputeStep) -> bool| steps.iter().filter(|step| what(step)).count() as u64;
        let barrier = |step: &ComputeStep| *step == ComputeStep::Barrier;
        let site = |step: &ComputeStep| matches!(step, ComputeStep::Translate(_) | ComputeStep::TranslateSite { .. });
        Self {
            dispatches: plan.dispatches,
            members: plan.members,
            sites_now: count(base, site),
            barriers_now: count(base, barrier),
            sites: plan.sites.len() as u64,
            barriers: count(batched, barrier),
            waves: plan.waves,
            hazard_barriers: plan.hazard_barriers,
            fences: plan.fences,
            ..Self::default()
        }
    }

    fn add(&mut self, other: &Self) {
        let Self {
            dispatches, members, sites_now, barriers_now, sites, barriers, waves, hazard_barriers, fences, waves_now, live_hazard,
            mismatch, retranslated, in_place, dry_stricter,
        } = *other;
        for (sum, n) in [
            (&mut self.dispatches, dispatches), (&mut self.members, members), (&mut self.sites_now, sites_now),
            (&mut self.barriers_now, barriers_now), (&mut self.sites, sites), (&mut self.barriers, barriers),
            (&mut self.waves, waves), (&mut self.hazard_barriers, hazard_barriers), (&mut self.fences, fences),
            (&mut self.waves_now, waves_now), (&mut self.live_hazard, live_hazard), (&mut self.mismatch, mismatch),
            (&mut self.retranslated, retranslated), (&mut self.in_place, in_place), (&mut self.dry_stricter, dry_stricter),
        ] {
            *sum += n;
        }
    }

    /// Translations sharing a site with another.
    fn merged(&self) -> u64 {
        self.members.saturating_sub(self.sites)
    }

    /// Under `shadow`, the barriers off encoded (its plan's and its hazard
    /// ones) less the ones G2 would (its plan's, its dry hazard ones and at
    /// most one per fence): net, by what off really encoded. A count, not a
    /// scope: a site's fences are full barriers, while a hazard barrier it
    /// replaces may have fenced buffers alone (`NARROW_CS_BARRIER=1`), so
    /// the saving in GPU time may be smaller than the count says.
    fn barriers_saved(&self) -> i64 {
        (self.barriers_now + self.live_hazard) as i64 - (self.barriers + self.hazard_barriers + self.fences) as i64
    }
}

/// One encoder G2 planned: its note, and under `1` its [`Live`] side.
#[derive(Debug)]
pub(super) struct Encoder {
    head: usize,
    mode: Mode,
    note: EncoderNote,
    live: Option<Live>,
}

impl Encoder {
    pub(super) fn new(mode: Mode, head: &str, plan: &DryPlan, base: &[ComputeStep], batched: &[ComputeStep]) -> Self {
        Self { head: head_index(head), mode, note: EncoderNote::of(plan, base, batched), live: mode.encodes().then(|| Live::new(plan, mode)) }
    }

    /// `1`'s live side.
    pub(super) fn live(&mut self) -> Option<&mut Live> {
        self.live.as_mut()
    }

    /// The encoder ended: `records` native records decided live, of which
    /// `concurrent` joined a wave, behind `hazard_barriers` hazard barriers.
    pub(super) fn finish(self, records: u64, concurrent: u64, hazard_barriers: u64) {
        let Self { head, mode, mut note, live } = self;
        note.waves_now = records.saturating_sub(concurrent);
        note.live_hazard = hazard_barriers;
        if let Some(live) = &live {
            note.mismatch = u64::from(live.mismatch);
            note.retranslated = live.retranslated;
            note.in_place = live.in_place;
            note.dry_stricter = live.dry_stricter;
            note.fences = live.fences;
        }
        note_encoder(head, mode, &note);
    }
}

/// Encoders a `[vm-hazard-xlate]` line covers (planned or skipped). The
/// first line comes at the first.
pub(super) const WINDOW: u64 = 64;

/// One window of `[vm-hazard-xlate]`: reset by each line, so a line reads as
/// the frames it covers, not the run since its start.
#[derive(Debug, Default)]
pub(super) struct Totals {
    lines: u64,
    /// The window's encoders encoded G2's plan (`1`): its base is the plan
    /// with every translation in place, and `barriers_saved` is `n/a`.
    encoded: bool,
    encoders: u64,
    skips: [u64; Skip::COUNT],
    sum: EncoderNote,
    /// Per [`HEADS`] and `other`: encoders and their sum.
    heads: [(u64, EncoderNote); HEADS.len() + 1],
}

static TOTALS: std::sync::Mutex<Option<Totals>> = std::sync::Mutex::new(None);

impl Totals {
    fn add(&mut self, head: usize, mode: Mode, note: &EncoderNote) {
        self.encoded |= mode.encodes();
        self.encoders += 1;
        self.sum.add(note);
        self.heads[head].0 += 1;
        self.heads[head].1.add(note);
    }

    fn skip(&mut self, skip: Skip) {
        self.skips[skip as usize] += 1;
    }

    fn covered(&self) -> u64 {
        self.encoders + self.skips.iter().sum::<u64>()
    }

    fn due(&self) -> bool {
        let covered = self.covered();
        covered != 0 && (self.lines == 0 || covered >= WINDOW)
    }

    fn saved(&self, note: &EncoderNote) -> String {
        if self.encoded { "n/a".into() } else { note.barriers_saved().to_string() }
    }

    pub(super) fn line(&self) -> String {
        let s = &self.sum;
        let skips: Vec<String> = Skip::KEYS.iter().zip(self.skips).map(|(key, n)| format!("skip_{key}={n}")).collect();
        let heads: Vec<String> = HEADS.iter().copied().chain(["other"]).zip(&self.heads)
            .map(|(name, (encoders, n))| format!("{name}:{encoders}/{}/{}/{}/{}", n.sites, n.merged(), self.saved(n), n.mismatch))
            .collect();
        format!(
            "[vm-hazard-xlate] line={} mode={:?} base={} encoders={} {} dispatches={} members={} sites_now={} sites={} merged={} \
             waves_now={} waves={} barriers_now={} barriers={} hazard_now={} hazard_barriers={} fences={} barriers_saved={} \
             mismatch={} retranslated={} in_place={} dry_stricter={} heads={}",
            self.lines + 1, Mode::get(), if self.encoded { "in_place" } else { "off" }, self.encoders, skips.join(" "), s.dispatches,
            s.members, s.sites_now, s.sites, s.merged(), s.waves_now, s.waves, s.barriers_now, s.barriers, s.live_hazard,
            s.hazard_barriers, s.fences, self.saved(s), s.mismatch, s.retranslated, s.in_place, s.dry_stricter, heads.join(","),
        )
    }

    /// The line of this window when one is due, the window then reset.
    pub(super) fn take_line(&mut self) -> Option<String> {
        if !self.due() {
            return None;
        }
        let line = self.line();
        *self = Self { lines: self.lines + 1, ..Self::default() };
        Some(line)
    }
}

/// Updates the window; logs its line when due, the lock released.
fn note(update: impl FnOnce(&mut Totals)) {
    let line = {
        let mut totals = TOTALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let totals = totals.get_or_insert_with(Totals::default);
        update(totals);
        totals.take_line()
    };
    if let Some(line) = line {
        tracing::info!("{line}");
    }
}

fn note_encoder(head: usize, mode: Mode, encoder: &EncoderNote) {
    note(|totals| totals.add(head, mode, encoder));
}

#[cfg(test)]
#[path = "metal_hazard_xlate_batch_tests.rs"]
mod tests;
