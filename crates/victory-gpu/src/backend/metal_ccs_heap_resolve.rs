//! `VICTORY_METAL_CCS_HEAP_RESOLVE` (W12-180; `1` or `shadow`, off by
//! default): a compute dispatch whose heap access does not resolve from root
//! state only because of image reads through the resource heap stops being
//! unknown, in an encoder that names every buffer access by its backing.
//!
//! `660814153af43185` (CS_UpdateParticles, in the `4e7bba07` particle
//! encoder) is the corpus shape. Every buffer access and store goes through
//! a listed table binding; one `image_sample_l` loads its texture descriptor
//! as `ResourceDescriptorHeap[cb[k] << 5]`, with `cb` the constant buffer at
//! table 0 `+0xa60` and `k` a scalar the code computes.
//! `HeapAccess::resolve` stops there (`Unresolved::ResourceHeapLoad`), so
//! the dispatch has no exact slot list and every one of them is unknown
//! (`heap_unresolved`).
//!
//! The rule never reads the constant buffer for the index: it is title
//! memory a GPU store or a late CPU write can change before the dispatch
//! runs. Naming the slot would gain nothing either, since R1 takes every
//! texture as one location. The rule needs four things, all true:
//! - H1, residue. `HeapAccess::residue` (metal_heap_access) runs the
//!   resolve walk again and leaves out only the resource-heap descriptors
//!   whose instruction only reads an image (no store, atomic or `image_bvh`
//!   node test). Any other failure of the walk keeps the dispatch unknown
//!   (`AccessSummary::heap_residue`).
//! - H2, named buffers. The summary names every buffer access and store
//!   (E2's proof, [`super::reads_listed`]). What the walk left out is then
//!   image reads, taken as reads of any texture (R1, `texture_read`), so a
//!   texture writer earlier in the wave keeps its barrier.
//! - H3, listing. The dispatch is listed through its binding slots and each
//!   constant window through its own probed slot, as the constant window
//!   rule (`const_window`) does. A missing binding slot, a window with no
//!   slot, or a bound entry that is not the live one keeps the reason.
//! - H4, aliases. W12-165b P1 found that two title mappings of one section
//!   put the same bytes at disjoint Metal and title addresses. Under `1`
//!   every hazard-ordered encoder plans `backed`
//!   ([`super::DispatchAccess::prove_backing`]): each buffer access of every
//!   dispatch is named by its section bytes too, and an access with an
//!   unproven backing makes its dispatch unknown. This applies to every
//!   dispatch, not only to the rescued ones, because an alias goes unseen
//!   when either side lacks a backing name.
//!
//! `shadow` leaves every live decision as `off`. Beside the live plan, it
//! plans each hazard-ordered encoder a second time as `1` would
//! ([`super::collect_planned_heap_resolve`] in a dry wave) and counts both
//! plans in `[vm-ccs-heap-resolve]`.
//! [`holds`] states the four conditions again apart from the collect; the
//! `violations` counter must stay 0.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::metal_ccs_summary::AccessSummary;
use super::DispatchAccess;
use super::const_window::Rescue;

/// The full digest of the corpus head the rule was made for, counted apart.
pub(super) const UPDATE_PARTICLES: u64 = 0x6608_1415_3af4_3185;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) enum HeapResolve {
    Off,
    /// Planned beside the live decisions and counted only.
    Shadow,
    On,
}

impl HeapResolve {
    /// `1`, `on` or `true` turn the rule on. `shadow` selects shadow mode.
    /// Any other value leaves it off.
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(in crate::backend) fn get() -> Self {
        static MODE: OnceLock<HeapResolve> = OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = Self::parse(std::env::var("VICTORY_METAL_CCS_HEAP_RESOLVE").ok().as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, "Metal compute hazards: heap image reads as any texture, backed hazard encoders (VICTORY_METAL_CCS_HEAP_RESOLVE)");
            }
            mode
        })
    }
}

/// Whether recording makes binding slots for the rule (either mode).
pub(in crate::backend) fn heap_resolve_records() -> bool {
    HeapResolve::get() != HeapResolve::Off
}

/// Whether the live plan of a hazard-ordered encoder is `backed` for the
/// rule (H4): under `1` only.
pub(in crate::backend) fn backs_live() -> bool {
    HeapResolve::get() == HeapResolve::On
}

/// The mode [`super::const_window::live_binding_slots`] hides binding slots
/// by. Slots recording made for the heap rule alone, in either mode, are
/// seen only by a collect that lists through them (`cw` there): the heap
/// rule's own, or the constant window rule's. A live collect of any other
/// dispatch, and the write set collect, decide as `off`. With the constant
/// window rule on, every collect sees them, as before.
pub(super) fn binding_slot_rule(cw: super::const_window::ConstWindowRule, heap: HeapResolve) -> super::const_window::ConstWindowRule {
    use super::const_window::ConstWindowRule;
    match (cw, heap) {
        (ConstWindowRule::On, _) => ConstWindowRule::On,
        (rule, HeapResolve::Off) => rule,
        _ => ConstWindowRule::Shadow,
    }
}

/// H1 and H2: whether the rule takes a dispatch of a program with this
/// summary that has no exact slot list. A ray-resolve program's binding
/// slots list its stores alone, so it is never taken.
pub(super) fn admits(summary: Option<&AccessSummary>, ray_resolve: bool) -> bool {
    !ray_resolve && summary.is_some_and(|s| s.heap_residue.is_some_and(|n| n > 0) && !s.unnamed_buffer && !s.unnamed_write && !s.raw_write)
}

/// The rule's conditions, stated apart from the collect. A dispatch the rule
/// knows was admitted (H1, H2) and listed through its binding slots with
/// every constant window agreed (H3), in a `backed` plan (H4). It reads no
/// unnamed bytes, and the image reads the walk left out are reads of any
/// texture.
pub(super) fn holds(rescue: &Rescue, summary: Option<&AccessSummary>, access: &DispatchAccess, backed: bool) -> bool {
    backed
        && admits(summary, false)
        && super::const_window::rescue_holds(rescue, summary, access)
        && access.texture_read
        && !access.unknown
}

/// `[vm-ccs-heap-resolve]` counters.
pub(super) struct Counters {
    /// Dispatches collected as `1` collects them (live, or in the dry plan).
    planned: AtomicU64,
    /// Of those, known only through the rule.
    rescued: AtomicU64,
    /// Of the rescued, the ones of [`UPDATE_PARTICLES`].
    rescued_update_particles: AtomicU64,
    /// Constant window slots probed and agreed for the rescued.
    windows: AtomicU64,
    /// Dispatches with no exact list that the rule does not admit (H1 or H2
    /// fails).
    refused: AtomicU64,
    /// Admitted dispatches that stay unknown (H3, or H4's backing).
    unknown: AtomicU64,
    /// Dispatches the live plan knows that `1`'s backing (H4) makes
    /// unknown. Counted in `shadow` alone.
    backing_lost: AtomicU64,
    /// Barriers of the live plans and of `1`'s dry plans of the same
    /// encoders, in `shadow` alone.
    barriers_live: AtomicU64,
    barriers_rule: AtomicU64,
    /// Encoders planned both ways (`shadow`).
    encoders: AtomicU64,
    /// Rescues [`holds`] refuses (must stay 0).
    violations: AtomicU64,
}

pub(super) static COUNTERS: Counters = Counters {
    planned: AtomicU64::new(0),
    rescued: AtomicU64::new(0),
    rescued_update_particles: AtomicU64::new(0),
    windows: AtomicU64::new(0),
    refused: AtomicU64::new(0),
    unknown: AtomicU64::new(0),
    backing_lost: AtomicU64::new(0),
    barriers_live: AtomicU64::new(0),
    barriers_rule: AtomicU64::new(0),
    encoders: AtomicU64::new(0),
    violations: AtomicU64::new(0),
};

impl Counters {
    /// One dispatch with no exact list collected as `1` collects it
    /// (`admitted`: H1 and H2 held), of the shader with digest `shader`.
    /// Logs the line when the planned ones cross a power of two.
    pub(super) fn planned(
        &self, access: &DispatchAccess, rescue: &Rescue, summary: Option<&AccessSummary>, admitted: bool, backed: bool, shader: Option<u64>,
    ) {
        let planned = self.planned.fetch_add(1, Ordering::Relaxed) + 1;
        if !admitted {
            self.refused.fetch_add(1, Ordering::Relaxed);
        } else if access.const_window_rescued && !access.unknown {
            self.rescued.fetch_add(1, Ordering::Relaxed);
            self.windows.fetch_add(u64::from(rescue.windows_agreed), Ordering::Relaxed);
            if shader == Some(UPDATE_PARTICLES) {
                self.rescued_update_particles.fetch_add(1, Ordering::Relaxed);
            }
            if !holds(rescue, summary, access, backed) {
                let n = self.violations.fetch_add(1, Ordering::Relaxed) + 1;
                tracing::warn!("[vm-ccs-heap-resolve] heap_resolve_violations={n}: a dispatch the rule knows fails its conditions");
            }
        } else {
            self.unknown.fetch_add(1, Ordering::Relaxed);
        }
        if planned.is_power_of_two() && tracing::enabled!(tracing::Level::INFO) {
            tracing::info!("[vm-ccs-heap-resolve] {}", self.line());
        }
    }

    /// `shadow`: one encoder's live plan and `1`'s dry plan of it, by
    /// barriers, and the dispatches the dry plan's backing made unknown.
    /// Logs the line when the encoders cross a power of two.
    pub(super) fn encoder(&self, barriers_live: u64, barriers_rule: u64, backing_lost: u64) {
        let encoders = self.encoders.fetch_add(1, Ordering::Relaxed) + 1;
        self.barriers_live.fetch_add(barriers_live, Ordering::Relaxed);
        self.barriers_rule.fetch_add(barriers_rule, Ordering::Relaxed);
        self.backing_lost.fetch_add(backing_lost, Ordering::Relaxed);
        if encoders.is_power_of_two() && tracing::enabled!(tracing::Level::INFO) {
            tracing::info!("[vm-ccs-heap-resolve] {}", self.line());
        }
    }

    pub(super) fn line(&self) -> String {
        let load = |n: &AtomicU64| n.load(Ordering::Relaxed);
        format!(
            "heap_resolve_mode={:?} heap_resolve_planned={} heap_resolve_rescued={} heap_resolve_rescued_660814={} heap_resolve_windows={} \
             heap_resolve_refused={} heap_resolve_unknown={} heap_resolve_backing_lost={} heap_resolve_encoders={} \
             heap_resolve_barriers_live={} heap_resolve_barriers_rule={} heap_resolve_violations={}",
            HeapResolve::get(), load(&self.planned), load(&self.rescued), load(&self.rescued_update_particles), load(&self.windows),
            load(&self.refused), load(&self.unknown), load(&self.backing_lost), load(&self.encoders), load(&self.barriers_live), load(&self.barriers_rule),
            load(&self.violations),
        )
    }
}

/// Whether a dispatch the live plan knew is unknown in `1`'s plan, counted
/// as [`Counters::encoder`]'s `backing_lost`.
pub(super) fn lost(live: &DispatchAccess, rule: &DispatchAccess) -> bool {
    !live.unknown && rule.unknown
}

/// `shadow`: `1`'s dry plan of a hazard-ordered encoder, made beside the
/// live one record by record. The encoder loop clears it wherever it clears
/// the live wave. It decides nothing that is encoded.
pub(in crate::backend) struct DryPlan {
    wave: super::HazardWave,
    barriers: u64,
    lost: u64,
}

impl DryPlan {
    /// The dry plan of the encoder headed by `head` under `shadow`; `None`
    /// in any other mode.
    pub(in crate::backend) fn for_head(head: &str) -> Option<Self> {
        (HeapResolve::get() == HeapResolve::Shadow).then(|| Self { wave: super::HazardWave::for_head(head), barriers: 0, lost: 0 })
    }

    pub(in crate::backend) fn clear(&mut self) {
        self.wave.clear();
    }

    /// One native record. `live` is the dispatch as the live plan collected
    /// it, and `rule` is the dispatch as `1` collects it. `repeat` marks a
    /// later record of the same title dispatch.
    pub(in crate::backend) fn record(&mut self, live: &DispatchAccess, rule: &DispatchAccess, shader: &str, indirect: bool, repeat: bool) {
        let (decision, _) = self.wave.decide_record(rule, shader, indirect, repeat, None);
        self.barriers += u64::from(decision == super::WaveDecision::Barrier);
        self.lost += u64::from(!repeat && lost(live, rule));
    }

    /// Counts the encoder, given the live plan's barriers.
    pub(in crate::backend) fn finish(self, barriers_live: u64) {
        COUNTERS.encoder(barriers_live, self.barriers, self.lost);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn residue(n: Option<u32>) -> AccessSummary {
        AccessSummary { heap_residue: n, unnamed_image_read: true, ..AccessSummary::default() }
    }

    #[test]
    fn parses_on_shadow_and_off() {
        for on in ["1", "on", "TRUE", " 1 "] {
            assert_eq!(HeapResolve::parse(Some(on)), HeapResolve::On, "{on}");
        }
        assert_eq!(HeapResolve::parse(Some("shadow")), HeapResolve::Shadow);
        for off in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert_eq!(HeapResolve::parse(off), HeapResolve::Off, "{off:?}");
        }
    }

    #[test]
    fn admits_only_a_proven_image_residue_with_named_buffers() {
        assert!(admits(Some(&residue(Some(1))), false));
        assert!(!admits(Some(&residue(Some(1))), true), "ray-resolve");
        assert!(!admits(Some(&residue(None)), false), "no residue proof");
        assert!(!admits(Some(&residue(Some(0))), false), "nothing left out");
        assert!(!admits(None, false), "no summary");
        for flag in 0..3 {
            let mut s = residue(Some(1));
            match flag {
                0 => s.unnamed_buffer = true,
                1 => s.unnamed_write = true,
                _ => s.raw_write = true,
            }
            assert!(!admits(Some(&s), false), "{flag}");
        }
    }

    /// Off, shadow and on: slots recorded for the heap rule alone reach
    /// only its own collect, so every other live collect (and the write set
    /// collect) decides as with the rule off.
    #[test]
    fn heap_rule_binding_slots_reach_only_its_own_collect() {
        use super::super::const_window::{ConstWindowRule, live_binding_slots};
        use super::super::{Scope, SlotList, slot_list};
        use super::super::Unknown::HeapUnresolved;
        let slots: &[u32] = &[3, 4];
        for heap in [HeapResolve::Shadow, HeapResolve::On] {
            let rule = binding_slot_rule(ConstWindowRule::Off, heap);
            // Another live collect: hidden, so `off`'s reason stays.
            for scope in [Scope::Writes, Scope::All] {
                let seen = live_binding_slots(Some(slots), rule, false, false);
                assert_eq!(slot_list(scope, None, seen, true, || HeapUnresolved), Err(HeapUnresolved), "{heap:?} {scope:?}");
            }
            // Its own collect lists through them.
            assert_eq!(live_binding_slots(Some(slots), rule, false, true), Some(slots));
            assert_eq!(slot_list(Scope::All, None, Some(slots), true, || HeapUnresolved), Ok(SlotList::Bindings(slots)));
            // Slots another live rule records stay seen.
            assert_eq!(live_binding_slots(Some(slots), rule, true, false), Some(slots));
        }
        // The rule off leaves the constant window rule's modes as they were.
        for cw in [ConstWindowRule::Off, ConstWindowRule::Shadow, ConstWindowRule::On] {
            assert_eq!(binding_slot_rule(cw, HeapResolve::Off), cw);
        }
        assert_eq!(binding_slot_rule(ConstWindowRule::On, HeapResolve::Shadow), ConstWindowRule::On);
        assert_eq!(binding_slot_rule(ConstWindowRule::Shadow, HeapResolve::On), ConstWindowRule::Shadow);
    }

    /// The `660814153af43185` wave. W stores particle bytes through mapping
    /// A of a section and writes a texture. The rescued dispatch R reads the
    /// same bytes through mapping B and samples a heap texture whose slot it
    /// cannot name. R1 fences the texture. Only a backed plan (H4) fences the
    /// alias.
    #[test]
    fn a_rescued_update_particles_dispatch_keeps_texture_and_alias_barriers() {
        use super::super::{Backing, GpuRange, HazardWave, WaveDecision::*};
        let pair = |w: &DispatchAccess, r: &DispatchAccess| {
            let mut wave = HazardWave::default();
            [wave.record(w), wave.record(r)]
        };
        let rescued = || {
            let mut r = DispatchAccess { const_window_rescued: true, texture_read: true, ..DispatchAccess::default() };
            r.read((0x5000, 16), (0x80_0000, 16));
            r
        };
        // A texture writer and the heap sample: the barrier stays.
        let painter = DispatchAccess { texture_write: true, ..DispatchAccess::default() };
        assert_eq!(pair(&painter, &rescued()), [First, Barrier]);
        // Without the any-texture read (mutant drop_texture_read) they would race.
        assert_eq!(pair(&painter, &DispatchAccess { texture_read: false, ..rescued() }), [First, Concurrent]);
        // The alias: disjoint names, one section.
        let mut writer = DispatchAccess::default();
        writer.write((0x1000, 16), (0x40_0000, 16));
        assert_eq!(pair(&writer, &rescued()), [First, Concurrent], "unbacked: the race W12-165b P1 found");
        let section = |_: GpuRange| Backing::Section(GpuRange::new(0x9_0000, 16).unwrap());
        let (mut w, mut r) = (writer.clone(), rescued());
        w.prove_backing(section);
        r.prove_backing(section);
        assert_eq!(pair(&w, &r), [First, Barrier], "backed (H4)");
        // Mixed backing (only the rescued side named by its section) misses it.
        let mut r_only = rescued();
        r_only.prove_backing(section);
        assert_eq!(pair(&writer, &r_only), [First, Concurrent], "mutant backed_rescued_only");
        // An unproven backing fails closed.
        let mut unproven = rescued();
        unproven.prove_backing(|_| Backing::Unproven);
        assert!(unproven.unknown);
        assert_eq!(pair(&DispatchAccess::default(), &unproven), [First, Barrier]);
        // Two rescued readers of the same bytes and the same heap textures run together.
        let (mut a, mut b) = (rescued(), rescued());
        a.prove_backing(section);
        b.prove_backing(section);
        assert_eq!(pair(&a, &b), [First, Concurrent]);
    }

    #[test]
    fn holds_needs_every_condition() {
        let summary = residue(Some(1));
        let full = Rescue { no_exact: true, bindings: true, windows: 2, windows_agreed: 2, aliases_named: true, alias_refused: false };
        let known = DispatchAccess { texture_read: true, const_window_rescued: true, ..DispatchAccess::default() };
        assert!(holds(&full, Some(&summary), &known, true));
        assert!(!holds(&full, Some(&summary), &known, false), "unbacked plan");
        assert!(!holds(&full, Some(&residue(None)), &known, true), "no residue");
        assert!(!holds(&Rescue { bindings: false, ..full }, Some(&summary), &known, true));
        assert!(!holds(&Rescue { windows_agreed: 1, ..full }, Some(&summary), &known, true));
        assert!(!holds(&Rescue { no_exact: false, ..full }, Some(&summary), &known, true));
        assert!(!holds(&full, Some(&summary), &DispatchAccess { texture_read: false, ..known.clone() }, true), "texture read dropped");
        assert!(!holds(&full, Some(&summary), &DispatchAccess { any_read: true, ..known.clone() }, true));
        let mut unknown = known.clone();
        unknown.mark(super::super::Unknown::Backing);
        assert!(!holds(&full, Some(&summary), &unknown, true));
    }
}
