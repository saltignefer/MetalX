//! `VICTORY_METAL_CCS_CONST_WINDOW` (W12-165; `1` or `shadow`, off by
//! default): a dispatch unknown only for `heap_unresolved` and
//! `const_window` stops being unknown when every access it makes can still
//! be named without the exact slot list.
//!
//! The programs behind those two reasons (the `4e7bba07`, `9146291b`,
//! `91b10a73` and `1f32b230` heads) load a descriptor out of the resource
//! heap at an index read from a constant buffer (`ResourceDescriptorHeap[
//! cb.index]`, often inside a loop over the buffer). The CPU cannot name
//! that slot: the index is title memory the GPU may have written, and no
//! snapshot of it proves what the shader reads. `const_window` follows from
//! it: with no exact list, [`super::window_root`] cannot find the window's
//! slot in one.
//!
//! The rule never reads the constant buffer. It takes the dispatch's
//! binding slots (E2 of `VICTORY_METAL_CCS_EXTENDED`,
//! [`super::super::metal_ccs_summary::binding_slots`]) where the summary
//! proves every buffer access and every store goes through a listed binding
//! ([`super::reads_listed`]): what the heap analysis could not name is then
//! image reads alone, taken as reads of any texture (R1). Each constant
//! window's root reads its own recorded heap slot, probed as a read like
//! the exact list probes it, and the entry the submission bound must be the
//! live one ([`super::window_entry`]). Anything short of that (an unnamed
//! buffer access, a window with no slot in the view heap, a bound entry
//! that is not the live one, a missing binding slot) keeps the reason it
//! had: no rule of `VICTORY_METAL_4E7B_SPLIT_READS` (reads of any bytes)
//! is taken.
//!
//! A buffer access it lists meets another mapping of its bytes only where
//! the wave compares section bytes (`backed`) or the access's Metal address
//! is proven the sole GPU name of its bytes ([`require_named_aliases`],
//! W12-165b P1): on the `4e7bba07` particle head, which is neither backed
//! nor a sole-backing head, a store through mapping A and the rescued CBV
//! read through mapping B of one section otherwise share a wave.
//!
//! `shadow` collects each dispatch both ways and plans the live one;
//! `[vm-ccs-const-window]` counts the dispatches the rule would know. The
//! binding slots recording makes for it are seen by its own collect alone
//! ([`live_binding_slots`], W12-165b P2).
//! Every dispatch the rule knows is checked again by [`rescue_holds`], a
//! separate statement of its conditions; `violations` must stay 0.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::metal_ccs_summary::AccessSummary;
use super::{DispatchAccess, GpuRange, Unknown};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) enum ConstWindowRule {
    Off,
    /// Collected beside the live decisions, counted only.
    Shadow,
    On,
}

impl ConstWindowRule {
    /// `1`, `on` or `true`: on; `shadow`; anything else off.
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(in crate::backend) fn get() -> Self {
        static MODE: OnceLock<ConstWindowRule> = OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = Self::parse(victory_flags::flag_var!("VICTORY_METAL_CCS_CONST_WINDOW").as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, "Metal compute hazards: binding slots and constant window slots without an exact list (VICTORY_METAL_CCS_CONST_WINDOW)");
            }
            mode
        })
    }
}

/// Whether recording makes binding slots for the rule (either mode).
pub(in crate::backend) fn const_window_records() -> bool {
    ConstWindowRule::get() != ConstWindowRule::Off
}

/// W12-165b P2: the binding slots (`MetalCmd::binding_slots`) a collect
/// with the rule at `rule` may take. Under `shadow` recording makes them for
/// the rule's own collect (`cw`); a live one takes them only where
/// recording would have made them without the rule (`others`: E2, the
/// split, a ray-resolve program), so `shadow` leaves every live decision as
/// `off` (the write set collect of `VICTORY_METAL_HOIST_WRITES_ONLY` and of
/// indirect planning included). Under `1` the live collect is the rule's.
pub(super) fn live_binding_slots(slots: Option<&[u32]>, rule: ConstWindowRule, others: bool, cw: bool) -> Option<&[u32]> {
    if cw || others || rule != ConstWindowRule::Shadow { slots } else { None }
}

/// W12-165b P1: whether the buffer accesses of a dispatch the rule knows
/// (`const_window_rescued`) meet every other mapping of their bytes in the
/// wave. [`super::Access::overlaps`] compares Metal and title addresses,
/// and section bytes only when the wave is `backed`
/// ([`DispatchAccess::prove_backing`]); two mappings of one section put the
/// same bytes at disjoint addresses under both. Without `backed`, each
/// access must be proven the sole GPU name of its bytes (`unique`,
/// `MetalBackend::sole_gpu_name`, the invariant of
/// [`DispatchAccess::require_sole_backing`]), reads included: else the
/// dispatch is unknown ([`Unknown::UnprovenBacking`]), fenced from its
/// wave. Returns whether it holds (`backed`, or every access proven).
pub(super) fn require_named_aliases(access: &mut DispatchAccess, backed: bool, mut unique: impl FnMut(GpuRange, GpuRange) -> bool) -> bool {
    if backed {
        return true;
    }
    if !access.const_window_rescued || access.unknown {
        return false;
    }
    let sole = access.accesses.iter().all(|a| unique(a.gpu, a.title));
    if !sole {
        access.mark(Unknown::UnprovenBacking);
    }
    sole
}

/// What a full collect does with a constant window root that
/// [`super::window_root`] left unknown for `why`, given `probe`, the slot
/// [`super::split::window_probe`] names for it (only without an exact
/// list).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WindowRoot {
    /// Unknown for `why`: neither rule, or the rule with no slot to probe.
    Mark(super::Unknown),
    /// Probe the slot as a read with the binding slots.
    Probe(u32),
    /// The split with no slot: reads of any bytes.
    ReadAny,
}

pub(super) fn window_root_step(why: super::Unknown, probe: Option<u32>, split: bool, cw: bool) -> WindowRoot {
    match probe {
        _ if !split && !cw => WindowRoot::Mark(why),
        Some(index) => WindowRoot::Probe(index),
        None if split => WindowRoot::ReadAny,
        None => WindowRoot::Mark(why),
    }
}

/// What a full collect does with a probed window slot whose bound entry
/// [`super::window_entry`] found `why` with (`None`: the live one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WindowProbe {
    Agreed,
    /// The split: the CBV reads bytes the probe does not list.
    ReadAny,
    /// The rule: what the CBV reads is not named.
    Mark(super::Unknown),
}

pub(super) fn window_probe_step(why: Option<super::Unknown>, split: bool) -> WindowProbe {
    match why {
        None => WindowProbe::Agreed,
        Some(_) if split => WindowProbe::ReadAny,
        Some(why) => WindowProbe::Mark(why),
    }
}

/// What a collect under the rule saw of one dispatch, for [`rescue_holds`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Rescue {
    /// The dispatch had no exact slot list.
    pub(super) no_exact: bool,
    /// Its slots were its binding slots.
    pub(super) bindings: bool,
    /// Constant window roots of its translation.
    pub(super) windows: u32,
    /// Of those, the ones whose slot was probed in the view heap with the
    /// bound entry the live one.
    pub(super) windows_agreed: u32,
    /// [`require_named_aliases`] held: the wave compares section bytes, or
    /// every buffer access is the sole GPU name of its bytes.
    pub(super) aliases_named: bool,
    /// [`require_named_aliases`] made the dispatch unknown.
    pub(super) alias_refused: bool,
}

/// The rule's conditions, stated apart from the collect: a dispatch the
/// rule knows had no exact list, was listed through its binding slots, its
/// summary names every buffer access and store, every constant window
/// root agreed with its probed slot, and every other mapping of its buffer
/// bytes meets it in the wave (`aliases_named`). Nothing read any bytes
/// unnamed, and an image read the summary does not name is taken as a read
/// of any texture (`texture_read`, so an earlier texture writer of the wave
/// keeps its barrier).
pub(super) fn rescue_holds(rescue: &Rescue, summary: Option<&AccessSummary>, access: &DispatchAccess) -> bool {
    rescue.no_exact
        && rescue.bindings
        && rescue.windows_agreed == rescue.windows
        && rescue.aliases_named
        && !access.any_read
        && summary.is_some_and(|s| {
            !s.unnamed_buffer && !s.unnamed_write && !s.raw_write && (!s.unnamed_image_read || access.texture_read)
        })
}

/// `[vm-ccs-const-window]` counters.
pub(super) struct Counters {
    /// Dispatches collected under the rule (live, or beside it).
    planned: AtomicU64,
    /// Of those, known only through the rule.
    rescued: AtomicU64,
    /// Constant window slots probed as reads for them.
    windows: AtomicU64,
    /// Dispatches with no exact list the rule left unknown.
    unknown: AtomicU64,
    /// Of those, the ones [`require_named_aliases`] refused.
    aliased: AtomicU64,
    /// Rescues [`rescue_holds`] refuses (must stay 0).
    violations: AtomicU64,
}

pub(super) static COUNTERS: Counters = Counters {
    planned: AtomicU64::new(0),
    rescued: AtomicU64::new(0),
    windows: AtomicU64::new(0),
    unknown: AtomicU64::new(0),
    aliased: AtomicU64::new(0),
    violations: AtomicU64::new(0),
};

impl Counters {
    /// One dispatch collected under the rule; logs the line when the
    /// planned ones cross a power of two.
    pub(super) fn planned(&self, access: &DispatchAccess, rescue: &Rescue, summary: Option<&AccessSummary>) {
        let planned = self.planned.fetch_add(1, Ordering::Relaxed) + 1;
        if access.const_window_rescued && !access.unknown {
            self.rescued.fetch_add(1, Ordering::Relaxed);
            self.windows.fetch_add(u64::from(rescue.windows_agreed), Ordering::Relaxed);
            if !rescue_holds(rescue, summary, access) {
                let n = self.violations.fetch_add(1, Ordering::Relaxed) + 1;
                tracing::warn!("[vm-ccs-const-window] const_window_violations={n}: a dispatch the rule knows fails its conditions");
            }
        } else if rescue.no_exact && access.unknown {
            self.unknown.fetch_add(1, Ordering::Relaxed);
            if rescue.alias_refused {
                self.aliased.fetch_add(1, Ordering::Relaxed);
            }
        }
        if planned.is_power_of_two() && tracing::enabled!(tracing::Level::INFO) {
            tracing::info!("[vm-ccs-const-window] {}", self.line());
        }
    }

    pub(super) fn line(&self) -> String {
        let load = |n: &AtomicU64| n.load(Ordering::Relaxed);
        format!(
            "const_window_mode={:?} const_window_planned={} const_window_rescued={} const_window_windows={} const_window_unknown={} const_window_aliased={} const_window_violations={}",
            ConstWindowRule::get(), load(&self.planned), load(&self.rescued), load(&self.windows), load(&self.unknown), load(&self.aliased),
            load(&self.violations),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_on_shadow_and_off() {
        for on in ["1", "on", "TRUE", " 1 "] {
            assert_eq!(ConstWindowRule::parse(Some(on)), ConstWindowRule::On, "{on}");
        }
        assert_eq!(ConstWindowRule::parse(Some("shadow")), ConstWindowRule::Shadow);
        for off in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert_eq!(ConstWindowRule::parse(off), ConstWindowRule::Off, "{off:?}");
        }
    }

    #[test]
    fn window_roots_probe_only_a_named_slot() {
        use super::super::Unknown::ConstWindow as W;
        // Off: as before the rule.
        assert_eq!(window_root_step(W, Some(7), false, false), WindowRoot::Mark(W));
        assert_eq!(window_root_step(W, None, false, false), WindowRoot::Mark(W));
        // The rule: a named slot is probed, none stays unknown (never any bytes).
        assert_eq!(window_root_step(W, Some(7), false, true), WindowRoot::Probe(7));
        assert_eq!(window_root_step(W, None, false, true), WindowRoot::Mark(W));
        // The split as before, with or without the rule.
        for cw in [false, true] {
            assert_eq!(window_root_step(W, Some(7), true, cw), WindowRoot::Probe(7));
            assert_eq!(window_root_step(W, None, true, cw), WindowRoot::ReadAny);
        }
    }

    #[test]
    fn a_window_bound_apart_from_its_live_slot_stays_unknown() {
        use super::super::Unknown::ConstWindow as W;
        assert_eq!(window_probe_step(None, false), WindowProbe::Agreed);
        assert_eq!(window_probe_step(Some(W), false), WindowProbe::Mark(W));
        assert_eq!(window_probe_step(None, true), WindowProbe::Agreed);
        assert_eq!(window_probe_step(Some(W), true), WindowProbe::ReadAny);
    }

    #[test]
    fn rescue_needs_every_condition() {
        let summary = AccessSummary::default();
        let full = Rescue { no_exact: true, bindings: true, windows: 2, windows_agreed: 2, aliases_named: true, alias_refused: false };
        let known = DispatchAccess { texture_read: true, ..DispatchAccess::default() };
        assert!(rescue_holds(&full, Some(&summary), &known));
        assert!(!rescue_holds(&Rescue { no_exact: false, ..full }, Some(&summary), &known));
        assert!(!rescue_holds(&Rescue { bindings: false, ..full }, Some(&summary), &known));
        assert!(!rescue_holds(&Rescue { windows_agreed: 1, ..full }, Some(&summary), &known));
        assert!(!rescue_holds(&Rescue { aliases_named: false, ..full }, Some(&summary), &known));
        assert!(!rescue_holds(&full, Some(&summary), &DispatchAccess { any_read: true, ..known.clone() }));
        assert!(!rescue_holds(&full, None, &known));
        // An unnamed image read must be taken as a read of any texture.
        let image = AccessSummary { unnamed_image_read: true, ..AccessSummary::default() };
        assert!(rescue_holds(&full, Some(&image), &known));
        assert!(!rescue_holds(&full, Some(&image), &DispatchAccess::default()));
        assert!(rescue_holds(&full, Some(&summary), &DispatchAccess::default()));
        for flag in 0..3 {
            let mut s = AccessSummary::default();
            match flag {
                0 => s.unnamed_buffer = true,
                1 => s.unnamed_write = true,
                _ => s.raw_write = true,
            }
            assert!(!rescue_holds(&full, Some(&s), &known), "{flag}");
        }
    }

    /// W12-165b P2: `shadow` hides the binding slots recording made for it
    /// from every live collect, so the write set collect of
    /// `VICTORY_METAL_HOIST_WRITES_ONLY` (and indirect planning) and the full
    /// one decide as `off`, where recording made none.
    #[test]
    fn shadow_binding_slots_leave_live_collects_as_off() {
        use super::super::{Scope, SlotList, slot_list};
        use super::super::Unknown::HeapUnresolved;
        let slots: &[u32] = &[3, 4];
        for scope in [Scope::Writes, Scope::All] {
            let off = slot_list(scope, None, live_binding_slots(None, ConstWindowRule::Off, false, false), false, || HeapUnresolved);
            let shadow = slot_list(scope, None, live_binding_slots(Some(slots), ConstWindowRule::Shadow, false, false), false, || HeapUnresolved);
            assert_eq!(off, Err(HeapUnresolved), "{scope:?}");
            assert_eq!(shadow, off, "{scope:?}");
        }
        // Without the hiding the live write set collect would list them.
        assert_eq!(slot_list(Scope::Writes, None, Some(slots), false, || HeapUnresolved), Ok(SlotList::Bindings(slots)));
        // The rule's own collect, `1`, and slots another rule recorded keep them.
        assert_eq!(live_binding_slots(Some(slots), ConstWindowRule::Shadow, false, true), Some(slots));
        assert_eq!(live_binding_slots(Some(slots), ConstWindowRule::On, false, false), Some(slots));
        assert_eq!(live_binding_slots(Some(slots), ConstWindowRule::Shadow, true, false), Some(slots));
        assert_eq!(live_binding_slots(Some(slots), ConstWindowRule::Off, true, false), Some(slots));
    }

    /// W12-165b P1: one section mapped twice, A (Metal `0x1000`, title
    /// `0x40_0000`) and B (Metal `0x5000`, title `0x80_0000`). An earlier
    /// dispatch stores through A; the rescued dispatch reads the CBV through
    /// B. The addresses are disjoint, so only `backed` or a sole-name proof
    /// keeps the barrier.
    #[test]
    fn a_rescued_cbv_read_through_another_mapping_of_a_written_section_keeps_its_barrier() {
        use super::super::{Backing, HazardWave, WaveDecision::*};
        let mut writer = DispatchAccess::default();
        writer.write((0x1000, 16), (0x40_0000, 16));
        let reader = || {
            let mut reader = DispatchAccess { const_window_rescued: true, ..DispatchAccess::default() };
            reader.read((0x5000, 16), (0x80_0000, 16));
            reader
        };
        let pair = |w: &DispatchAccess, r: &DispatchAccess| {
            let mut wave = HazardWave::default();
            [wave.record(w), wave.record(r)]
        };
        // Taken as is, the planner sees disjoint bytes: the race.
        assert_eq!(pair(&writer, &reader()), [First, Concurrent]);
        // The `4e7bba07` wave (not backed): B is not the sole name of its bytes.
        let mut unproven = reader();
        let mut asked = 0;
        assert!(!require_named_aliases(&mut unproven, false, |gpu, title| {
            asked += 1;
            assert_eq!((gpu.start, title.start), (0x5000, 0x80_0000));
            false
        }));
        assert_eq!(asked, 1);
        assert!(unproven.unknown && unproven.marked(Unknown::UnprovenBacking));
        assert_eq!(pair(&writer, &unproven), [First, Barrier]);
        // A backed wave names both by their section bytes.
        let section = |_: GpuRange| Backing::Section(GpuRange::new(0x9_0000, 16).unwrap());
        let (mut backed_writer, mut backed_reader) = (writer.clone(), reader());
        backed_writer.prove_backing(section);
        backed_reader.prove_backing(section);
        assert!(require_named_aliases(&mut backed_reader, true, |_, _| unreachable!()));
        assert!(!backed_reader.unknown);
        assert_eq!(pair(&backed_writer, &backed_reader), [First, Barrier]);
        // Proven the sole name of its bytes, B is not the written section.
        let mut sole = reader();
        assert!(require_named_aliases(&mut sole, false, |_, _| true));
        assert!(!sole.unknown);
        assert_eq!(pair(&writer, &sole), [First, Concurrent]);
        // Not rescued: untouched (the rule changes nothing it did not know).
        let mut other = reader();
        other.const_window_rescued = false;
        assert!(!require_named_aliases(&mut other, false, |_, _| unreachable!()));
        assert!(!other.unknown);
    }
}
