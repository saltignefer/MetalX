//! INFO lines for default-off levers whose effect leaves no other trace in
//! an INFO log: one line per lever turned on, every [`EVERY`] at a frame end
//! ([`finish_frame`]), with totals and the change since the last line.
//!
//! A lever counts only on its own on-path, after it turned itself on
//! ([`activate`]); with none on, the frame end reads one atomic and returns.
#![cfg_attr(not(windows), allow(dead_code))]

use std::fmt::Write;
use std::sync::{Mutex, OnceLock, TryLockError};
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How often the lines are given.
pub(crate) const EVERY: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lever {
    ViewCacheV2,
    DontcareSkipDraw,
    WrapUntracked,
    RefreshYield,
    ProvisionalIndex,
    EvictedFast,
    AheadDemandYield,
    HeapsLockDiet,
    DirectIndirectCompute,
    DeferredOrdinaryV3,
    HostPressureRelief,
}

const LEVERS: [Lever; 11] = [Lever::ViewCacheV2, Lever::DontcareSkipDraw, Lever::WrapUntracked, Lever::RefreshYield, Lever::ProvisionalIndex,
    Lever::EvictedFast, Lever::AheadDemandYield, Lever::HeapsLockDiet, Lever::DirectIndirectCompute, Lever::DeferredOrdinaryV3,
    Lever::HostPressureRelief];

// `ACTIVE` holds one bit per lever.
const _: () = assert!(LEVERS.len() <= u16::BITS as usize);

impl Lever {
    fn bit(self) -> u16 {
        1 << self as u16
    }

    fn switch(self) -> &'static str {
        match self {
            Self::ViewCacheV2 => "VICTORY_METAL_VIEW_CACHE_V2",
            Self::DontcareSkipDraw => "VICTORY_METAL_DONTCARE_SKIP_DRAW",
            Self::WrapUntracked => "VICTORY_METAL_WRAP_UNTRACKED",
            Self::RefreshYield => "VICTORY_METAL_REFRESH_YIELD",
            Self::ProvisionalIndex => "VICTORY_METAL_PROVISIONAL_INDEX",
            Self::EvictedFast => "VICTORY_METAL_EVICTED_FAST",
            Self::AheadDemandYield => "VICTORY_METAL_AHEAD_DEMAND_YIELD",
            Self::HeapsLockDiet => "VICTORY_METAL_HEAPS_LOCK_DIET",
            Self::DirectIndirectCompute => "VICTORY_METAL_DIRECT_INDIRECT_COMPUTE",
            Self::DeferredOrdinaryV3 => "VICTORY_METAL_DEFERRED_ORDINARY_V3",
            Self::HostPressureRelief => REGISTERED_SWITCHES[0],
        }
    }
}

/// Switch names of levers registered in `victory_flags::FLAGS` (checked as
/// `flag_var!` checks a read), by [`Lever::switch`].
const REGISTERED_SWITCHES: [&str; 1] = ["VICTORY_METAL_HOST_PRESSURE_RELIEF"];

const _: () = {
    let mut i = 0;
    while i < REGISTERED_SWITCHES.len() {
        assert!(victory_flags::registered(REGISTERED_SWITCHES[i]), "a lever line names a switch not in victory_flags::FLAGS");
        i += 1;
    }
};

/// One counter of one lever ([`Self::lever`]), named in its line ([`Self::name`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// Plain views found cached, made and cached (misses), made uncached
    /// at the per-allocation cap, made uncached (refused), not made.
    ViewHits,
    ViewMade,
    ViewCapped,
    ViewUncached,
    ViewFailed,
    /// Draws planned as resourceless (`TileOp::AttachmentDraw`), and stores
    /// made don't-care only by looking past one ([`super::metal_submit_plan::overwritten_after`]).
    DontcareDraws,
    DontcareStores,
    /// Title-memory wrappers made untracked; open buffers without intra
    /// fences closed at a submission, and encoder joins added for them (the
    /// fallbacks the untracked wrappers need).
    WrapsUntracked,
    WrapUnfencedCloses,
    WrapUnfencedJoins,
    /// Helper holds sized by the switch, of those cut to the quantum (the
    /// submit thread waits or waited), slots they took, and alias drains
    /// left to the submit thread.
    YieldHolds,
    YieldQuantumHolds,
    YieldSlots,
    YieldAliasDrainsLeft,
    /// Slots parked, textures woken, slots put back; a park refused, by
    /// the first fact that refused it (`metal_provisional::Refusal`).
    ProvParked,
    ProvWokenTextures,
    ProvWokenSlots,
    ProvRefusedNoToken,
    ProvRefusedUnobserved,
    ProvRefusedGone,
    ProvRefusedBusy,
    ProvRefusedChanged,
    ProvRefusedEvicted,
    ProvRefusedDirty,
    ProvRefusedDirtyHoled,
    ProvRefusedDirtyWouldStageNothing,
    ProvRefusedRemapKept,
    ProvRefusedFullyUploaded,
    ProvRefusedMipHole,
    ProvRefusedTrimmed,
    ProvRefusedFinerRequested,
    /// `VICTORY_METAL_EVICTED_FAST`: slots parked on a hole, boundaries
    /// that looked at them (something moved) and that did not (O(1)),
    /// slots put back by a hole key that no longer held; a hole park
    /// refused (`metal_evicted_fast::Refusal`); with `shadow`, full checks
    /// of slots `1` would have left parked that kept them, and that did not.
    EfHoleParked,
    EfHoleLooks,
    EfHoleQuiet,
    EfHoleWokenSlots,
    EfRefusedReadable,
    EfRefusedUntracked,
    EfRefusedWouldStage,
    EfShadowSkipped,
    EfShadowMismatch,
    /// `VICTORY_METAL_AHEAD_DEMAND_YIELD`: helper holds cut short for a
    /// waiting submit thread, the slots they gave back, alias drains left.
    DemandCuts,
    DemandSlotsLeft,
    DemandAliasDrainsLeft,
    /// `VICTORY_METAL_HEAPS_LOCK_DIET` (`metal_heaps_lock_diet::Tally`):
    /// helper answers made off the heaps lock, slots without one, answers
    /// taken, refused by a guard, dropped by an epoch move, the time spent
    /// resolving off the lock, and with `shadow` those compared and differing.
    DietResolved,
    DietFallback,
    DietTaken,
    DietRejected,
    DietDropped,
    DietOfflockUs,
    DietCompared,
    DietMismatch,
    /// `VICTORY_METAL_DIRECT_INDIRECT_COMPUTE` (`metal_direct_indirect`):
    /// indirect dispatches looked at, those the direct path may take, those
    /// it took (`1`), those translated as a sample (`1`); the first fact
    /// that kept one translated; bounded records of eligible ones (the
    /// translation changed their grid: a direct dispatch would not have);
    /// translations and fences `1` left out, or `shadow` would; which of
    /// the hazard facts kept one translated (hazard-ordered encoder, batch
    /// head, translation hoisted or batched away from it); gate events of
    /// dropped work by where they were noted (`DropSite`).
    DiLooked,
    DiEligible,
    DiDirect,
    DiSampled,
    DiSkippedCount,
    DiSkippedMulti,
    DiSkippedSig,
    DiSkippedXform,
    DiSkippedHazard,
    DiSkippedWideX,
    DiSkippedDrop,
    DiWideXSeen,
    DiDispatchesSaved,
    DiBarriersSaved,
    DiHazardOrdered,
    DiHazardBatchHead,
    DiHazardHoisted,
    DiDropTelemetry,
    DiDropRecording,
    DiDropReplay,
    DiDropEncode,
    DiDropRefused,
    DiDropGuest,
    DiDropGpu,
    DiDropRtStandin,
    /// `VICTORY_METAL_DEFERRED_ORDINARY_V3` (`metal_deferred_ordinary_v3`):
    /// helper holds the submit intent cut and the slots they gave back;
    /// submit waits the spin ended with the lock, and those that blocked
    /// after it; with `shadow`, helper holds the intent would have cut.
    V3IntentCuts,
    V3IntentSlotsLeft,
    V3SpinTaken,
    V3SpinBlocked,
    V3ShadowWouldCut,
    /// `VICTORY_METAL_HOST_PRESSURE_RELIEF` (`metal_host_relief`): starts of
    /// relief, and of those each trigger was in; MiB the reuse cache and
    /// `REMAP_KEEP` let go under relief, then the same MiB by every trigger
    /// of the episode they were freed in.
    HrEntries,
    HrEntriesWarn,
    HrEntriesSwap,
    HrEntriesAvailable,
    HrReuseMib,
    HrRemapMib,
    HrFreedWarnMib,
    HrFreedSwapMib,
    HrFreedAvailableMib,
}

const COUNTS: usize = Count::HrFreedAvailableMib as usize + 1;

const ALL: [Count; COUNTS] = {
    use Count::*;
    [
        ViewHits, ViewMade, ViewCapped, ViewUncached, ViewFailed,
        DontcareDraws, DontcareStores,
        WrapsUntracked, WrapUnfencedCloses, WrapUnfencedJoins,
        YieldHolds, YieldQuantumHolds, YieldSlots, YieldAliasDrainsLeft,
        ProvParked, ProvWokenTextures, ProvWokenSlots, ProvRefusedNoToken, ProvRefusedUnobserved, ProvRefusedGone,
        ProvRefusedBusy, ProvRefusedChanged, ProvRefusedEvicted, ProvRefusedDirty, ProvRefusedDirtyHoled,
        ProvRefusedDirtyWouldStageNothing, ProvRefusedRemapKept,
        ProvRefusedFullyUploaded, ProvRefusedMipHole, ProvRefusedTrimmed, ProvRefusedFinerRequested,
        EfHoleParked, EfHoleLooks, EfHoleQuiet, EfHoleWokenSlots, EfRefusedReadable, EfRefusedUntracked, EfRefusedWouldStage,
        EfShadowSkipped, EfShadowMismatch,
        DemandCuts, DemandSlotsLeft, DemandAliasDrainsLeft,
        DietResolved, DietFallback, DietTaken, DietRejected, DietDropped, DietOfflockUs, DietCompared, DietMismatch,
        DiLooked, DiEligible, DiDirect, DiSampled, DiSkippedCount, DiSkippedMulti, DiSkippedSig, DiSkippedXform,
        DiSkippedHazard, DiSkippedWideX, DiSkippedDrop, DiWideXSeen, DiDispatchesSaved, DiBarriersSaved,
        DiHazardOrdered, DiHazardBatchHead, DiHazardHoisted,
        DiDropTelemetry, DiDropRecording, DiDropReplay, DiDropEncode, DiDropRefused, DiDropGuest, DiDropGpu,
        DiDropRtStandin,
        V3IntentCuts, V3IntentSlotsLeft, V3SpinTaken, V3SpinBlocked, V3ShadowWouldCut,
        HrEntries, HrEntriesWarn, HrEntriesSwap, HrEntriesAvailable, HrReuseMib, HrRemapMib, HrFreedWarnMib, HrFreedSwapMib,
        HrFreedAvailableMib,
    ]
};

impl Count {
    fn lever(self) -> Lever {
        use Count::*;
        match self {
            ViewHits | ViewMade | ViewCapped | ViewUncached | ViewFailed => Lever::ViewCacheV2,
            DontcareDraws | DontcareStores => Lever::DontcareSkipDraw,
            WrapsUntracked | WrapUnfencedCloses | WrapUnfencedJoins => Lever::WrapUntracked,
            YieldHolds | YieldQuantumHolds | YieldSlots | YieldAliasDrainsLeft => Lever::RefreshYield,
            EfHoleParked | EfHoleLooks | EfHoleQuiet | EfHoleWokenSlots | EfRefusedReadable | EfRefusedUntracked
                | EfRefusedWouldStage | EfShadowSkipped | EfShadowMismatch => Lever::EvictedFast,
            DemandCuts | DemandSlotsLeft | DemandAliasDrainsLeft => Lever::AheadDemandYield,
            DietResolved | DietFallback | DietTaken | DietRejected | DietDropped | DietOfflockUs | DietCompared
                | DietMismatch => Lever::HeapsLockDiet,
            DiLooked | DiEligible | DiDirect | DiSampled | DiSkippedCount | DiSkippedMulti | DiSkippedSig | DiSkippedXform
                | DiSkippedHazard | DiSkippedWideX | DiSkippedDrop | DiWideXSeen | DiDispatchesSaved | DiBarriersSaved
                | DiHazardOrdered | DiHazardBatchHead | DiHazardHoisted | DiDropTelemetry | DiDropRecording | DiDropReplay
                | DiDropEncode | DiDropRefused | DiDropGuest | DiDropGpu | DiDropRtStandin => Lever::DirectIndirectCompute,
            V3IntentCuts | V3IntentSlotsLeft | V3SpinTaken | V3SpinBlocked | V3ShadowWouldCut => Lever::DeferredOrdinaryV3,
            HrEntries | HrEntriesWarn | HrEntriesSwap | HrEntriesAvailable | HrReuseMib | HrRemapMib | HrFreedWarnMib | HrFreedSwapMib
                | HrFreedAvailableMib => Lever::HostPressureRelief,
            _ => Lever::ProvisionalIndex,
        }
    }

    fn name(self) -> &'static str {
        use Count::*;
        match self {
            ViewHits => "hits",
            ViewMade => "made",
            ViewCapped => "capped",
            ViewUncached => "uncached",
            ViewFailed => "failed",
            DontcareDraws => "resourceless_draws",
            DontcareStores => "stores_dontcare",
            WrapsUntracked => "wraps_untracked",
            WrapUnfencedCloses => "unfenced_closes",
            WrapUnfencedJoins => "unfenced_joins",
            YieldHolds => "holds",
            YieldQuantumHolds => "quantum_holds",
            YieldSlots => "slots",
            YieldAliasDrainsLeft => "alias_drains_left",
            ProvParked => "parked",
            ProvWokenTextures => "woken_textures",
            ProvWokenSlots => "woken_slots",
            ProvRefusedNoToken => "refused_no_token",
            ProvRefusedUnobserved => "refused_unobserved",
            ProvRefusedGone => "refused_gone",
            ProvRefusedBusy => "refused_busy",
            ProvRefusedChanged => "refused_changed",
            ProvRefusedEvicted => "refused_evicted",
            ProvRefusedDirty => "refused_dirty",
            ProvRefusedDirtyHoled => "refused_dirty_holed",
            ProvRefusedDirtyWouldStageNothing => "refused_dirty_would_stage_nothing",
            ProvRefusedRemapKept => "refused_remap_kept",
            ProvRefusedFullyUploaded => "refused_fully_uploaded",
            ProvRefusedMipHole => "refused_mip_hole",
            ProvRefusedTrimmed => "refused_trimmed",
            ProvRefusedFinerRequested => "refused_finer_requested",
            EfHoleParked => "hole_parked",
            EfHoleLooks => "hole_looks",
            EfHoleQuiet => "hole_quiet",
            EfHoleWokenSlots => "hole_woken_slots",
            EfRefusedReadable => "refused_readable",
            EfRefusedUntracked => "refused_untracked",
            EfRefusedWouldStage => "refused_would_stage",
            EfShadowSkipped => "shadow_skipped",
            EfShadowMismatch => "mismatch",
            DemandCuts => "cuts",
            DemandSlotsLeft => "slots_left",
            DemandAliasDrainsLeft => "alias_drains_left",
            DietResolved => "resolved",
            DietFallback => "fallback",
            DietTaken => "taken",
            DietRejected => "rejected",
            DietDropped => "dropped",
            DietOfflockUs => "offlock_us",
            DietCompared => "compared",
            DietMismatch => "mismatch",
            DiLooked => "direct_indirect_dispatches",
            DiEligible => "direct_indirect_eligible",
            DiDirect => "direct_indirect_direct",
            DiSampled => "direct_indirect_sampled",
            DiSkippedCount => "direct_indirect_skipped_count",
            DiSkippedMulti => "direct_indirect_skipped_multi",
            DiSkippedSig => "direct_indirect_skipped_sig",
            DiSkippedXform => "direct_indirect_skipped_xform",
            DiSkippedHazard => "direct_indirect_skipped_hazard",
            DiSkippedWideX => "direct_indirect_skipped_wide_x",
            DiSkippedDrop => "direct_indirect_skipped_drop",
            DiWideXSeen => "direct_indirect_wide_x_seen",
            DiDispatchesSaved => "direct_indirect_dispatches_saved",
            DiBarriersSaved => "direct_indirect_barriers_saved",
            DiHazardOrdered => "direct_indirect_skipped_hazard_ordered",
            DiHazardBatchHead => "direct_indirect_skipped_hazard_batch_head",
            DiHazardHoisted => "direct_indirect_skipped_hazard_hoisted",
            DiDropTelemetry => "direct_indirect_drop_telemetry",
            DiDropRecording => "direct_indirect_drop_recording",
            DiDropReplay => "direct_indirect_drop_replay",
            DiDropEncode => "direct_indirect_drop_encode",
            DiDropRefused => "direct_indirect_drop_refused",
            DiDropGuest => "direct_indirect_drop_guest",
            DiDropGpu => "direct_indirect_drop_gpu",
            DiDropRtStandin => "direct_indirect_drop_rt_standin",
            V3IntentCuts => "intent_cuts",
            V3IntentSlotsLeft => "intent_slots_left",
            V3SpinTaken => "spin_taken",
            V3SpinBlocked => "spin_blocked",
            V3ShadowWouldCut => "shadow_would_cut",
            HrEntries => "entries",
            HrEntriesWarn => "entries_warn",
            HrEntriesSwap => "entries_swap",
            HrEntriesAvailable => "entries_available",
            HrReuseMib => "reuse_released_mib",
            HrRemapMib => "remap_evicted_mib",
            HrFreedWarnMib => "freed_warn_mib",
            HrFreedSwapMib => "freed_swap_mib",
            HrFreedAvailableMib => "freed_available_mib",
        }
    }
}

static ACTIVE: AtomicU16 = AtomicU16::new(0);
static TOTALS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// `lever` is on: its line is given from now on. Called once, where the
/// lever reads its switch.
pub(crate) fn activate(lever: Lever) {
    ACTIVE.fetch_or(lever.bit(), Ordering::Relaxed);
}

/// Adds `n` to `count`; only on the path of a lever that is on.
pub(crate) fn add(count: Count, n: u64) {
    if n != 0 { TOTALS[count as usize].fetch_add(n, Ordering::Relaxed); }
}

/// Adds one to `count` and is true, to count inside a condition.
pub(crate) fn counted(count: Count) -> bool {
    add(count, 1);
    true
}

/// The deadline claimed when lines are due at `now` (nanoseconds on any
/// clock that does not go back), with `next` when the next are (`0`: no
/// frame end seen yet; the first only starts the clock). Lock-free: of
/// frame ends racing past the same due time, one wins it; the deadlines
/// claimed only grow.
fn claim_due(next: &AtomicU64, now: u64) -> Option<u64> {
    let every = EVERY.as_nanos() as u64;
    let due = next.load(Ordering::Relaxed);
    if due == 0 {
        let _ = next.compare_exchange(0, now.saturating_add(every).max(1), Ordering::Relaxed, Ordering::Relaxed);
        return None;
    }
    (now >= due && next.compare_exchange(due, now.saturating_add(every), Ordering::Relaxed, Ordering::Relaxed).is_ok())
        .then_some(due)
}

/// The totals the last lines showed, and the deadline they were claimed at.
struct Shown {
    totals: [u64; COUNTS],
    due: u64,
}

/// Each count's total and change since the last lines.
type Changes = [(u64, u64); COUNTS];

/// For the lines claimed at `due`: the totals `sample` reads, with the
/// change since `shown`, which they then become. Sampled under `shown`'s
/// lock, so the lines given follow one another. Never waits: with `shown`
/// held elsewhere, or lines claimed after `due` already given (a claim
/// paused past the next), none. The lock is gone when this returns.
fn take_changes(due: u64, shown: &Mutex<Shown>, sample: impl FnOnce() -> [u64; COUNTS]) -> Option<Changes> {
    let mut shown = match shown.try_lock() {
        Ok(shown) => shown,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return None,
    };
    if due <= shown.due { return None; }
    let totals = sample();
    let changes = std::array::from_fn(|i| (totals[i], totals[i].wrapping_sub(shown.totals[i])));
    *shown = Shown { totals, due };
    Some(changes)
}

/// One line per lever of `active`.
fn lines(active: u16, changes: &Changes) -> Vec<(Lever, String)> {
    LEVERS.iter().filter(|lever| active & lever.bit() != 0).map(|&lever| (lever, line(lever, changes))).collect()
}

/// `name=total(+since)` for each count of `lever`.
fn line(lever: Lever, changes: &Changes) -> String {
    let mut out = String::new();
    for count in ALL.iter().filter(|count| count.lever() == lever) {
        let (total, since) = changes[*count as usize];
        if !out.is_empty() { out.push(' '); }
        let _ = write!(out, "{}={total}(+{since})", count.name());
    }
    out
}

/// The MiB host pressure relief freed ([`super::metal_host_relief::freed_mib`]:
/// by source, then by trigger) into their counts.
fn store_relief_mib(totals: &[AtomicU64; COUNTS], mib: [u64; 5]) {
    let counts = [Count::HrReuseMib, Count::HrRemapMib, Count::HrFreedWarnMib, Count::HrFreedSwapMib, Count::HrFreedAvailableMib];
    for (count, mib) in counts.into_iter().zip(mib) {
        totals[count as usize].store(mib, Ordering::Relaxed);
    }
}

/// When the next lines are due, in nanoseconds since [`START`].
static NEXT_DUE: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<Instant> = OnceLock::new();
static SHOWN: Mutex<Shown> = Mutex::new(Shown { totals: [0; COUNTS], due: 0 });

/// At every frame end: the lines, when due. Never blocks; the lines are
/// made and written with no lock held.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn finish_frame(frame: u64) {
    let active = ACTIVE.load(Ordering::Relaxed);
    if active == 0 { return; }
    let now = u64::try_from(START.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX);
    let Some(due) = claim_due(&NEXT_DUE, now) else { return };
    let Some(changes) = take_changes(due, &SHOWN, || {
        #[cfg(windows)]
        if active & Lever::WrapUntracked.bit() != 0 {
            TOTALS[Count::WrapsUntracked as usize].store(victory_metal::title_wraps_made_untracked(), Ordering::Relaxed);
        }
        if active & Lever::HostPressureRelief.bit() != 0 {
            store_relief_mib(&TOTALS, super::metal_host_relief::freed_mib());
        }
        std::array::from_fn(|i| TOTALS[i].load(Ordering::Relaxed))
    }) else { return };
    for (lever, counts) in lines(active, &changes) {
        tracing::info!(frame, switch = lever.switch(), "Metal lever {counts}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_count_is_listed_once_in_order() {
        for (i, count) in ALL.iter().enumerate() {
            assert_eq!(*count as usize, i, "{count:?}");
        }
    }

    fn shown() -> Mutex<Shown> {
        Mutex::new(Shown { totals: [0; COUNTS], due: 0 })
    }

    #[test]
    fn lines_are_due_every_interval_after_the_first_frame() {
        let next = AtomicU64::new(0);
        let every = EVERY.as_nanos() as u64;
        assert_eq!(claim_due(&next, 0), None, "the first frame only starts the clock");
        assert_eq!(claim_due(&next, every / 2), None);
        assert_eq!(claim_due(&next, every), Some(every));
        assert_eq!(claim_due(&next, every), None, "a frame end at the same time gets nothing");
        assert_eq!(claim_due(&next, every + every / 2), None);
        assert_eq!(claim_due(&next, every * 2), Some(every * 2));
    }

    #[test]
    fn one_of_racing_frame_ends_gives_the_lines() {
        let next = AtomicU64::new(0);
        let every = EVERY.as_nanos() as u64;
        assert_eq!(claim_due(&next, 1), None);
        let won = std::thread::scope(|scope| {
            let racers: Vec<_> = (0..8).map(|_| scope.spawn(|| claim_due(&next, every * 3))).collect();
            racers.into_iter().map(|racer| racer.join().unwrap()).filter(Option::is_some).count()
        });
        assert_eq!(won, 1);
    }

    #[test]
    fn a_frame_end_never_waits_for_the_last_totals() {
        let shown = shown();
        let held = shown.lock().unwrap();
        assert_eq!(take_changes(1, &shown, || [1; COUNTS]), None, "busy: skipped, not waited for");
        drop(held);
        assert!(take_changes(1, &shown, || [1; COUNTS]).is_some());
        assert!(shown.try_lock().is_ok(), "no lock held once the changes are taken");
    }

    #[test]
    fn a_paused_older_claim_never_overwrites_newer_lines() {
        let next = AtomicU64::new(0);
        let every = EVERY.as_nanos() as u64;
        let shown = shown();
        assert_eq!(claim_due(&next, 1), None);
        let older = claim_due(&next, every + 1).unwrap();
        // The older claimant pauses; the next interval's claimant gives its lines first.
        let newer = claim_due(&next, every * 3).unwrap();
        assert!(take_changes(newer, &shown, || [5; COUNTS]).is_some());
        assert_eq!(take_changes(older, &shown, || panic!("a stale claim samples nothing")), None);
        let shown = shown.into_inner().unwrap();
        assert_eq!((shown.totals, shown.due), ([5; COUNTS], newer), "the newer lines stand");
    }

    #[test]
    fn only_active_levers_get_a_line_with_totals_and_change() {
        let shown = shown();
        let mut totals = [0; COUNTS];
        totals[Count::ViewHits as usize] = 5;
        totals[Count::ViewMade as usize] = 2;
        totals[Count::ProvParked as usize] = 9;
        let lines1 = lines(Lever::ViewCacheV2.bit(), &take_changes(1, &shown, || totals).unwrap());
        assert_eq!(lines1.len(), 1);
        assert_eq!(lines1[0], (Lever::ViewCacheV2, "hits=5(+5) made=2(+2) capped=0(+0) uncached=0(+0) failed=0(+0)".to_owned()));
        totals[Count::ViewHits as usize] = 8;
        let lines2 = lines(Lever::ViewCacheV2.bit() | Lever::ProvisionalIndex.bit(), &take_changes(2, &shown, || totals).unwrap());
        assert_eq!(lines2.len(), 2);
        assert!(lines2[0].1.starts_with("hits=8(+3) made=2(+0)"), "{}", lines2[0].1);
        assert_eq!(lines2[1].0, Lever::ProvisionalIndex);
        // The change is since the last line given, whichever levers it showed.
        assert!(lines2[1].1.starts_with("parked=9(+0) woken_textures=0(+0)"), "{}", lines2[1].1);
        assert!(lines2[1].1.ends_with("refused_finer_requested=0(+0)"), "{}", lines2[1].1);
    }

    #[test]
    fn the_change_survives_a_counter_wrapping() {
        let mut before = [0; COUNTS];
        before[Count::ViewHits as usize] = u64::MAX - 1;
        let shown = Mutex::new(Shown { totals: before, due: 0 });
        let mut totals = [0; COUNTS];
        totals[Count::ViewHits as usize] = 3;
        let changes = take_changes(1, &shown, || totals).unwrap();
        assert!(line(Lever::ViewCacheV2, &changes).starts_with("hits=3(+5)"));
    }

    #[test]
    fn the_host_relief_line_gives_starts_and_mib_by_source_and_trigger() {
        let totals: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
        totals[Count::HrEntries as usize].store(3, Ordering::Relaxed);
        totals[Count::HrEntriesSwap as usize].store(2, Ordering::Relaxed);
        store_relief_mib(&totals, [512, 64, 0, 576, 12]);
        let changes = std::array::from_fn(|i| (totals[i].load(Ordering::Relaxed), 0));
        let lines = lines(Lever::HostPressureRelief.bit(), &changes);
        assert_eq!(lines, [(Lever::HostPressureRelief, "entries=3(+0) entries_warn=0(+0) entries_swap=2(+0) entries_available=0(+0) \
            reuse_released_mib=512(+0) remap_evicted_mib=64(+0) freed_warn_mib=0(+0) freed_swap_mib=576(+0) \
            freed_available_mib=12(+0)".to_owned())]);
        assert_eq!(Lever::HostPressureRelief.switch(), "VICTORY_METAL_HOST_PRESSURE_RELIEF");
    }

    #[test]
    fn nothing_active_gives_no_line() {
        assert!(lines(0, &[(7, 7); COUNTS]).is_empty());
    }
}
