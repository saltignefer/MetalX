//! `VICTORY_METAL_4E7B_SPLIT_READS` (W12-93, off by default): accesses the
//! hazard planner cannot name but that only read stop making a dispatch
//! unknown ([`super::Unknown`]), which fences it from its whole wave on
//! both sides. Each takes the narrowest sound form:
//! - a constant window's root CBV of a dispatch listed through its binding
//!   slots (`const_window` with no exact list): the window's own heap slot,
//!   probed as a read like the exact list probes it
//!   ([`window_probe`]);
//! - a heap whose reads do not resolve (`heap_unresolved`): its binding
//!   slots, when the summary proves every store goes through a listed
//!   binding, an unsigned twin or a root view
//!   ([`writes_named`], [`split_list`]). With no unnamed buffer access too
//!   that is E2 of `VICTORY_METAL_CCS_EXTENDED` (image reads alone, taken as
//!   reads of any texture); otherwise the unnamed accesses are reads of any
//!   bytes;
//! - title memory by address (`root_memory`, `SLOT_MEMORY`: ray node tests
//!   over `BvhNodes::Memory` and global loads by address) under the same
//!   proof: reads of any bytes;
//! - a constant window whose bound entry is not the live one, or whose slot
//!   no list names: a CBV only reads, so reads of any bytes.
//!
//! "Reads of any bytes" is [`super::DispatchAccess::read_any`]: it conflicts
//! with every buffer write, atomic and UAV counter of the other side, and
//! (as a read of any texture) every texture write; only two reads meet
//! without a barrier. The planner's other rules do not change.
//!
//! `shadow` plans the split beside the live decisions, which stay the
//! switch-off ones, and counts both waves' barriers (`[vm-ccs-split]`).
//! Every decision that lets a dispatch with reads of any bytes join a wave
//! is re-checked by [`any_read_hazard`], a separate statement of the rule;
//! `split_violations` counts the ones it refuses and must stay 0.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::metal_ccs_summary::AccessSummary;
use super::super::metal_const_window::StageWindows;
use super::{DispatchAccess, Kind, Scope, SlotList, Unknown};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) enum SplitReads {
    Off,
    /// Planned beside the live decisions, counted only.
    Shadow,
    On,
}

impl SplitReads {
    /// `1`, `on` or `true`: on; `shadow`; anything else off.
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(in crate::backend) fn get() -> Self {
        static MODE: OnceLock<SplitReads> = OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = Self::parse(std::env::var("VICTORY_METAL_4E7B_SPLIT_READS").ok().as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, "Metal compute hazards: read-only unknown accesses split from unknown (VICTORY_METAL_4E7B_SPLIT_READS)");
            }
            mode
        })
    }
}

/// Whether recording makes binding slots for the split (either mode).
pub(in crate::backend) fn split_reads_records() -> bool {
    SplitReads::get() != SplitReads::Off
}

/// Every store or atomic of the program goes through a listed binding, an
/// unsigned twin or a root view: no [`AccessSummary::unnamed_write`] and no
/// [`AccessSummary::raw_write`] (a store by address, a descriptor built from
/// title memory). `None` (no summary) proves nothing.
pub(super) fn writes_named(summary: Option<&AccessSummary>) -> bool {
    summary.is_some_and(|s| !s.unnamed_write && !s.raw_write)
}

/// The slot list of a full collect under the split, from `list`, what
/// [`super::slot_list`] made: a dispatch whose heap reads do not resolve
/// takes its binding slots (which name every store whenever recording made
/// them, [`super::super::metal_ccs_summary::write_binding_slots`]) when
/// [`writes_named`], its unnamed accesses then reads of any bytes (`true`).
/// Anything else as it is.
pub(super) fn split_list<'a>(
    list: Result<SlotList<'a>, Unknown>, scope: Scope, binding_slots: Option<&'a [u32]>, summary: Option<&AccessSummary>,
) -> (Result<SlotList<'a>, Unknown>, bool) {
    match (list, binding_slots) {
        (Err(Unknown::HeapUnresolved), Some(slots)) if scope == Scope::All && writes_named(summary) => (Ok(SlotList::Bindings(slots)), true),
        (list, _) => (list, false),
    }
}

/// The heap slot to probe as a read for the constant window at top-level
/// offset `at` that [`super::window_root`] left unknown: only for a
/// dispatch without an exact list (`exact` false) whose window recorded a
/// slot of its view heap. `None`: the window reads bytes no probe names.
pub(super) fn window_probe(windows: &StageWindows, at: u32, view_heap: Option<usize>, exact: bool) -> Option<u32> {
    if exact {
        return None;
    }
    let (heap, index) = windows.windows.iter().find(|w| w.at == at)?.slot?;
    (view_heap == Some(heap)).then_some(index)
}

/// The rule for reads of any bytes, stated apart from
/// [`DispatchAccess::find_conflict`]: whether `next` may not run beside the
/// wave `wave`. Unknown on either side; reads of any bytes against a buffer
/// write, atomic or counter, or a texture write, of the other.
pub(super) fn any_read_hazard(wave: &DispatchAccess, next: &DispatchAccess) -> bool {
    let writes = |x: &DispatchAccess| {
        x.accesses.iter().any(|a| !matches!(a.kind, Kind::Read)) || x.texture_write || x.textures.iter().any(|t| t.write)
    };
    wave.unknown || next.unknown || (wave.any_read && writes(next)) || (next.any_read && writes(wave))
}

#[cfg(test)]
thread_local! {
    /// `(any_read_barriers, violations)` counted on this thread: a test
    /// reads its own counts while other tests count beside it.
    static THREAD_COUNTS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// `(any_read_barriers, violations)` [`COUNTERS`] counted on this thread.
#[cfg(test)]
pub(super) fn thread_counts() -> (u64, u64) {
    THREAD_COUNTS.with(std::cell::Cell::get)
}

/// `[vm-ccs-split]` counters.
pub(super) struct Counters {
    /// Dispatches the split planned (live, or the shadow plan).
    planned: AtomicU64,
    /// Of those, known only through the split.
    rescued: AtomicU64,
    /// Of those, reading any bytes.
    any_read: AtomicU64,
    /// Constant window slots probed as reads.
    windows: AtomicU64,
    /// Barriers whose first reason is reads of any bytes.
    any_read_barriers: AtomicU64,
    /// `shadow`: barriers of the live plan and of the split plan.
    shadow_live_barriers: AtomicU64,
    shadow_split_barriers: AtomicU64,
    /// Joins [`any_read_hazard`] refuses (must stay 0).
    violations: AtomicU64,
}

pub(super) static COUNTERS: Counters = Counters {
    planned: AtomicU64::new(0),
    rescued: AtomicU64::new(0),
    any_read: AtomicU64::new(0),
    windows: AtomicU64::new(0),
    any_read_barriers: AtomicU64::new(0),
    shadow_live_barriers: AtomicU64::new(0),
    shadow_split_barriers: AtomicU64::new(0),
    violations: AtomicU64::new(0),
};

impl Counters {
    /// One dispatch the split planned; logs the line when the planned ones
    /// cross a power of two.
    pub(super) fn planned(&self, access: &DispatchAccess) {
        let planned = self.planned.fetch_add(1, Ordering::Relaxed) + 1;
        if access.split_rescued && !access.unknown {
            self.rescued.fetch_add(1, Ordering::Relaxed);
        }
        self.any_read.fetch_add(u64::from(access.any_read && !access.unknown), Ordering::Relaxed);
        self.windows.fetch_add(u64::from(access.split_windows), Ordering::Relaxed);
        if planned.is_power_of_two() && tracing::enabled!(tracing::Level::INFO) {
            tracing::info!("[vm-ccs-split] {}", self.line());
        }
    }

    pub(super) fn any_read_barrier(&self) {
        self.any_read_barriers.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        THREAD_COUNTS.with(|counts| counts.set((counts.get().0 + 1, counts.get().1)));
    }

    pub(super) fn shadow_barriers(&self, live: bool, split: bool) {
        self.shadow_live_barriers.fetch_add(u64::from(live), Ordering::Relaxed);
        self.shadow_split_barriers.fetch_add(u64::from(split), Ordering::Relaxed);
    }

    pub(super) fn violation(&self) {
        let n = self.violations.fetch_add(1, Ordering::Relaxed) + 1;
        #[cfg(test)]
        THREAD_COUNTS.with(|counts| counts.set((counts.get().0, counts.get().1 + 1)));
        tracing::warn!("[vm-ccs-split] split_violations={n}: a dispatch reading any bytes joined a wave that writes");
    }

    pub(super) fn line(&self) -> String {
        let load = |n: &AtomicU64| n.load(Ordering::Relaxed);
        format!(
            "split_planned={} split_rescued={} split_any_read={} split_windows={} split_any_read_barriers={} split_shadow_live_barriers={} split_shadow_split_barriers={} split_violations={}",
            load(&self.planned), load(&self.rescued), load(&self.any_read), load(&self.windows), load(&self.any_read_barriers),
            load(&self.shadow_live_barriers), load(&self.shadow_split_barriers), load(&self.violations),
        )
    }
}

#[cfg(test)]
mod tests {

    use super::super::super::metal_ccs_summary::{AccessSummary, AtomicOp, CommutativeMap, MapRef};
    use super::super::super::metal_const_window::WindowBinding;
    use super::super::{Conflict, HazardWave, WaveDecision};
    use super::*;
    use WaveDecision::{Barrier, Concurrent, First};

    const HEAP: usize = 0x7000_1000;

    fn read(address: u64, bytes: u64) -> DispatchAccess {
        let mut access = DispatchAccess::default();
        access.read((address, bytes), (address, bytes));
        access
    }

    fn write(address: u64, bytes: u64) -> DispatchAccess {
        let mut access = DispatchAccess::default();
        access.write((address, bytes), (address, bytes));
        access
    }

    fn any(mut access: DispatchAccess) -> DispatchAccess {
        access.read_any();
        access
    }

    fn decisions(dispatches: &[DispatchAccess]) -> Vec<(WaveDecision, Option<Conflict>)> {
        let mut wave = HazardWave::default();
        let tag = super::super::ShaderTag::of("0123456789abcdef");
        dispatches.iter().map(|access| wave.decide(access, Some(tag))).collect()
    }

    #[test]
    fn the_switch_is_off_unless_named() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("2"), Some("all")] {
            assert_eq!(SplitReads::parse(value), SplitReads::Off, "{value:?}");
        }
        for value in ["1", "on", "TRUE", " true "] {
            assert_eq!(SplitReads::parse(Some(value)), SplitReads::On, "{value}");
        }
        assert_eq!(SplitReads::parse(Some("shadow")), SplitReads::Shadow);
    }

    /// Z3 `MutRootMemoryUnchecked` (`formal/4e7b-p2-p4-hazards`, a refit by
    /// address beside title memory read by address): the RootMemory arm
    /// and [`split_list`] take reads only under this proof.
    #[test]
    fn only_a_summary_without_unnamed_or_raw_stores_names_every_write() {
        assert!(!writes_named(None));
        assert!(writes_named(Some(&AccessSummary::default())));
        // An unnamed buffer access alone still names every store.
        assert!(writes_named(Some(&AccessSummary { unnamed_buffer: true, unnamed_image_read: true, ..AccessSummary::default() })));
        assert!(!writes_named(Some(&AccessSummary { unnamed_write: true, ..AccessSummary::default() })));
        assert!(!writes_named(Some(&AccessSummary { raw_write: true, ..AccessSummary::default() })));
    }

    /// Z3 `MutSplitUnnamedWrite`: an unnamed store keeps the dispatch unknown.
    #[test]
    fn the_split_lists_binding_slots_only_for_an_unresolved_heap_whose_stores_are_named() {
        let slots = [3, 7];
        let named = AccessSummary { unnamed_buffer: true, ..AccessSummary::default() };
        let unresolved = || Err(Unknown::HeapUnresolved);
        assert_eq!(split_list(unresolved(), Scope::All, Some(&slots), Some(&named)), (Ok(SlotList::Bindings(&slots)), true));
        for summary in [
            None,
            Some(AccessSummary { unnamed_write: true, ..named.clone() }),
            Some(AccessSummary { raw_write: true, ..named.clone() }),
        ] {
            assert_eq!(split_list(unresolved(), Scope::All, Some(&slots), summary.as_ref()), (unresolved(), false), "{summary:?}");
        }
        // No binding slots, another reason, the write set's scope: as they are.
        assert_eq!(split_list(unresolved(), Scope::All, None, Some(&named)), (unresolved(), false));
        for why in [Unknown::HeapIndexed, Unknown::NoHeapSlots] {
            assert_eq!(split_list(Err(why), Scope::All, Some(&slots), Some(&named)), (Err(why), false));
        }
        assert_eq!(split_list(unresolved(), Scope::Writes, Some(&slots), Some(&named)), (unresolved(), false));
        assert_eq!(split_list(Ok(SlotList::Exact(&slots)), Scope::All, None, Some(&named)), (Ok(SlotList::Exact(&slots)), false));
    }

    /// Z3 `MutWindowLiveMismatch` is the probe's `window_entry` check (a
    /// bound entry that is not the live one reads any bytes); this is which
    /// slot the probe names.
    #[test]
    fn a_window_slot_is_probed_only_without_an_exact_list_and_in_the_view_heap() {
        let window = |at, slot: Option<(usize, u32)>| WindowBinding { at, bit: 0, bytes: 256, slot };
        let stage = StageWindows { word_at: Some(0), windows: vec![window(8, Some((HEAP, 41))), window(16, None), window(24, Some((HEAP + 1, 5)))], rows_at: Vec::new() };
        assert_eq!(window_probe(&stage, 8, Some(HEAP), false), Some(41));
        assert_eq!(window_probe(&stage, 8, Some(HEAP), true), None);
        assert_eq!(window_probe(&stage, 8, None, false), None);
        assert_eq!(window_probe(&stage, 16, Some(HEAP), false), None);
        assert_eq!(window_probe(&stage, 24, Some(HEAP), false), None);
        assert_eq!(window_probe(&stage, 32, Some(HEAP), false), None);
    }

    /// Z3 `MutNoWriteCheck` / `MutAtomicNotWrite` / `MutCounterNotWrite`
    /// (`formal/4e7b-p2-p4-hazards`): reads of any bytes meet every buffer
    /// store of the other side, whichever side comes first, and no read.
    #[test]
    fn reads_of_any_bytes_meet_every_store_and_no_read() {
        let map = MapRef::new(CommutativeMap::Uniform(AtomicOp::Add));
        let mut atomic = DispatchAccess::default();
        atomic.atomic((0x9000, 4), (0x9000, 4), map);
        let mut counter = DispatchAccess::default();
        counter.push_from(super::super::Origin::Counter, (0xa000, 4), (0xa000, 4), Kind::Write);
        for store in [write(0x5000, 64), atomic, counter] {
            assert_eq!(decisions(&[any(DispatchAccess::default()), store.clone()])[1], (Barrier, Some(Conflict::AnyRead)));
            assert_eq!(decisions(&[store, any(DispatchAccess::default())])[1], (Barrier, Some(Conflict::AnyRead)));
        }
        assert_eq!(decisions(&[any(read(0x1000, 16)), read(0x1000, 16), any(DispatchAccess::default())]),
            [(First, None), (Concurrent, None), (Concurrent, None)]);
    }

    /// Z3 `MutNoTextureRead`: reads of any bytes are reads of any texture.
    #[test]
    fn reads_of_any_bytes_meet_a_texture_write() {
        let texture_write = DispatchAccess { texture_write: true, ..DispatchAccess::default() };
        assert_eq!(decisions(&[any(DispatchAccess::default()), texture_write.clone()])[1], (Barrier, Some(Conflict::Texture)));
        assert_eq!(decisions(&[texture_write, any(DispatchAccess::default())])[1], (Barrier, Some(Conflict::Texture)));
    }

    /// Z3 `MutJoinDrops`: the wave keeps reads of any bytes until its
    /// barrier, and loses them there.
    #[test]
    fn the_wave_keeps_reads_of_any_bytes_until_its_barrier() {
        let got = decisions(&[any(DispatchAccess::default()), read(0x1000, 16), write(0x8000, 16), read(0x8000, 16)]);
        assert_eq!(got[2], (Barrier, Some(Conflict::AnyRead)));
        // After the barrier the wave is the write alone: its read waits for
        // it by bytes, not for reads of any bytes.
        assert!(matches!(got[3], (Barrier, Some(Conflict::Buffer { .. }))));
        let mut wave = HazardWave::default();
        wave.record(&any(DispatchAccess::default()));
        wave.clear();
        assert_eq!(wave.record(&write(0x8000, 16)), First);
        assert_eq!(wave.record(&read(0x1000, 16)), Concurrent);
    }

    /// Z3 `MutE2WithUnnamedBuffer`: the binding slots stand for every buffer
    /// access (E2, no reads of any bytes) only without an unnamed buffer access.
    #[test]
    fn e2_never_takes_a_program_with_an_unnamed_buffer_access() {
        let heap_buffer = AccessSummary { unnamed_buffer: true, ..AccessSummary::default() };
        assert!(!super::super::reads_listed(true, false, Some(&heap_buffer)));
        assert!(super::super::reads_listed(true, false, Some(&AccessSummary { unnamed_image_read: true, ..AccessSummary::default() })));
        // The split then lists the stores' slots and reads any bytes.
        let (list, any_read) = split_list(Err(Unknown::HeapUnresolved), Scope::All, Some(&[1]), Some(&heap_buffer));
        assert!(matches!(list, Ok(SlotList::Bindings(_))) && any_read);
    }

    /// An unknown dispatch stays fenced on both sides beside reads of any bytes.
    #[test]
    fn unknown_still_fences_beside_reads_of_any_bytes() {
        let mut unknown = DispatchAccess::default();
        unknown.mark(Unknown::RootMemory);
        assert_eq!(decisions(&[any(DispatchAccess::default()), unknown.clone()])[1], (Barrier, Some(Conflict::UnknownNext)));
        assert_eq!(decisions(&[unknown, any(DispatchAccess::default())])[1], (Barrier, Some(Conflict::UnknownWave)));
    }

    /// The separate statement of the rule never allows what the planner
    /// fences, and never fences reads alone, over every pair of a small set.
    #[test]
    fn the_recheck_agrees_with_the_planner() {
        let map = MapRef::new(CommutativeMap::Uniform(AtomicOp::Add));
        let mut atomic = DispatchAccess::default();
        atomic.atomic((0x5000, 4), (0x5000, 4), map);
        let mut unknown = DispatchAccess::default();
        unknown.mark(Unknown::ConstWindow);
        let texture_write = DispatchAccess { texture_write: true, ..DispatchAccess::default() };
        let base = [DispatchAccess::default(), read(0x5000, 4), write(0x5000, 4), atomic, unknown, texture_write, write(0x7000, 4)];
        let all: Vec<DispatchAccess> = base.iter().cloned().chain(base.iter().cloned().map(any)).collect();
        for wave in &all {
            for next in &all {
                let fenced = wave.find_conflict(next).is_some();
                if any_read_hazard(wave, next) {
                    assert!(fenced, "{wave:?} {next:?}");
                }
                if (wave.any_read || next.any_read) && !wave.unknown && !next.unknown && !wave.writes_buffer() && !next.writes_buffer()
                    && !wave.texture_write && !next.texture_write
                {
                    assert!(!fenced, "reads alone: {wave:?} {next:?}");
                }
            }
        }
    }

    /// `shadow`: the split's plan runs on a wave of its own; the live
    /// decision is the one without the split, and a title barrier ends both.
    #[test]
    fn the_shadow_plan_leaves_the_live_decisions_alone() {
        let mut unknown = DispatchAccess::default();
        unknown.mark(Unknown::RootMemory);
        let mut live = unknown.clone();
        live.shadow = Some(Box::new(any(DispatchAccess::default())));
        let mut wave = HazardWave::default();
        assert_eq!(wave.decide_shader(&read(0x1000, 4), "0123456789abcdef", false, None).0, First);
        assert_eq!(wave.decide_shader(&live, "0123456789abcdef", false, None).0, Barrier);
        let shadow = wave.shadow.as_ref().expect("a shadow wave");
        assert!(shadow.pending && shadow.accesses.any_read && !shadow.accesses.unknown);
        wave.clear();
        assert!(!wave.shadow.as_ref().unwrap().pending);
    }
}
