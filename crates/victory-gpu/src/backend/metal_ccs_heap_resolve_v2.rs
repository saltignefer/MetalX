//! `VICTORY_METAL_CCS_HEAP_RESOLVE_V2` (W12-193; `1` or `shadow`, off by
//! default): a compute dispatch with no exact slot list
//! (`heap_unresolved`) whose stores and atomics all go through listed
//! bindings stops being unknown, with no change to how any other dispatch
//! of its encoder is planned.
//!
//! `VICTORY_METAL_CCS_HEAP_RESOLVE` (W12-180, module `heap_resolve`) left
//! two gaps. It refuses every program with a buffer access its summary
//! cannot name (104 of the 180 `resource_heap_load` programs of the
//! corpus), and it plans every hazard-ordered encoder `backed`, so a
//! dispatch with an unproven backing becomes unknown even in an encoder
//! with nothing rescued (`backing_lost`).
//!
//! V2 takes a different alias rule. The rescued dispatch reads through a
//! wildcard: [`super::DispatchAccess::read_any`], which meets every buffer
//! write, atomic and UAV counter of the other side (and, as a read of any
//! texture, every texture write) whatever name either side uses. Another
//! mapping of the bytes it reads cannot hide a write from it, so its reads
//! need no backing name. Its own stores still could be met through another
//! mapping, so each must be the sole GPU name of its bytes. The rule needs
//! four things, all true:
//! - V1, writes named. The summary has no `unnamed_write` and no
//!   `raw_write` (`split::writes_named`): every store and atomic, image
//!   ones included, goes through a listed binding, its unsigned twin or a
//!   root view. Whatever the planner cannot name is then a read: an
//!   unnamed buffer load, a resource-heap image read, a ray node test.
//! - V2, listing. Recording made the program's binding slots
//!   (`split_binding_slots`: every store's slots when a buffer access is
//!   unnamed, every binding's otherwise) and the collect lists the dispatch
//!   through them as `VICTORY_METAL_4E7B_SPLIT_READS` does: what no slot
//!   names is [`super::DispatchAccess::read_any`], a constant window that
//!   does not agree is a read of any bytes.
//! - V3, wildcard. The dispatch has `texture_read`, and `any_read` when
//!   the program has an unnamed buffer read. A program whose only unnamed
//!   accesses are heap image reads (W12-180's 75) lists every buffer access
//!   by its binding (E2) and has no `any_read`.
//! - V4, scoped aliases. In a plan that is not `backed`, every access the
//!   wildcard does not cover is proven the sole GPU name of its bytes
//!   (`MetalBackend::sole_gpu_name`), else the dispatch stays unknown
//!   ([`super::Unknown::UnprovenBacking`]): its stores and atomics with
//!   `any_read`, every access without (W12-165b P1). A `backed` plan (chosen
//!   for the encoder without the rule) already compares section bytes.
//!
//! V4 is checked on the rescued dispatch alone. No encoder is planned
//! `backed` for the rule, so no dispatch that the plan without the rule
//! knows becomes unknown: `backing_lost` is 0 by construction.
//! `backing_lost_avoided` counts the dispatches W12-180's forced backing
//! would have made unknown. It and the [`holds`] re-check (`violations`)
//! are `shadow` only: `1` pays for neither on the encode path.
//!
//! `shadow` leaves every live decision as `off` (the binding slots
//! recording makes for the rule alone are hidden from other collects) and
//! plans each hazard-ordered encoder a second time as `1` would, in a dry
//! wave, logging `[vm-ccs-heap-resolve-v2]`. [`holds`] states the rule
//! again apart from the collect; `violations` must stay 0.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::metal_ccs_summary::AccessSummary;
use super::super::metal_submit_plan::GpuRange;
use super::{DispatchAccess, Kind, Unknown};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) enum HeapResolveV2 {
    Off,
    /// Planned beside the live decisions and counted only.
    Shadow,
    On,
}

impl HeapResolveV2 {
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
        static MODE: OnceLock<HeapResolveV2> = OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = Self::parse(std::env::var("VICTORY_METAL_CCS_HEAP_RESOLVE_V2").ok().as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, "Metal compute hazards: heap-unresolved reads as any bytes, sole-name stores (VICTORY_METAL_CCS_HEAP_RESOLVE_V2)");
            }
            mode
        })
    }
}

/// Whether the rule runs as `shadow`, the mode that pays for its checks.
pub(super) fn shadow() -> bool {
    HeapResolveV2::get() == HeapResolveV2::Shadow
}

/// Whether recording makes binding slots for the rule (either mode).
pub(in crate::backend) fn records() -> bool {
    HeapResolveV2::get() != HeapResolveV2::Off
}

/// V1: whether the rule takes a dispatch of a program with this summary
/// that has no exact slot list. A ray-resolve program's binding slots list
/// its stores alone and its wave rules are its own, so it is never taken.
pub(super) fn admits(summary: Option<&AccessSummary>, ray_resolve: bool) -> bool {
    !ray_resolve && super::split::writes_named(summary)
}

/// Whether an admitted program reads buffer bytes no binding names (the
/// 104 W12-180 refused), as opposed to heap image reads alone.
pub(super) fn unnamed_buffer_reads(summary: Option<&AccessSummary>) -> bool {
    summary.is_some_and(|s| s.unnamed_buffer)
}

/// Whether an access of `access` needs a sole GPU name in a plan that is
/// not `backed` (V4): every store and atomic, and every read too when no
/// wildcard (`any_read`) covers the reads.
fn needs_sole(access: &DispatchAccess, kind: &Kind) -> bool {
    !access.any_read || *kind != Kind::Read
}

/// V4: in a plan that is not `backed`, every access of a known `access`
/// that the wildcard does not cover must be the sole GPU name of its bytes
/// (`unique`); else it is unknown ([`Unknown::UnprovenBacking`]). Returns
/// whether the dispatch is still known.
pub(super) fn guard_aliases(access: &mut DispatchAccess, backed: bool, mut unique: impl FnMut(GpuRange, GpuRange) -> bool) -> bool {
    if access.unknown {
        return false;
    }
    if backed {
        return true;
    }
    let sole = access.accesses.iter().filter(|a| needs_sole(access, &a.kind)).all(|a| unique(a.gpu, a.title));
    if !sole {
        access.mark(Unknown::UnprovenBacking);
    }
    sole
}

/// The rule, stated apart from the collect: a dispatch it knows was
/// admitted (V1), reads any texture (V3, R1), reads any bytes when the
/// program has an unnamed buffer read, and in a plan that is not `backed`
/// names each access the wildcard does not cover by its sole GPU name (V4).
pub(super) fn holds(
    summary: Option<&AccessSummary>, access: &DispatchAccess, backed: bool, mut unique: impl FnMut(GpuRange, GpuRange) -> bool,
) -> bool {
    let mut sole = || access.accesses.iter().all(|a| (a.kind == Kind::Read && access.any_read) || unique(a.gpu, a.title));
    admits(summary, false)
        && !access.unknown
        && access.texture_read
        && (access.any_read || !unnamed_buffer_reads(summary))
        && (backed || sole())
}

/// The binding slots (`MetalCmd::binding_slots`) a collect other than the
/// rule's own may take: with the rule recording, only those recording
/// would have made without it (`same`: the split, a ray-resolve program,
/// or E2's rules for a program with no unnamed buffer access, whose slots
/// [`super::super::metal_ccs_summary::split_binding_slots`] makes alike).
/// So `shadow` leaves every other live collect (and the write set collect)
/// as `off`, and `1` changes no dispatch the rule does not admit.
/// `records`: the rule records slots (either mode, [`records`]).
pub(super) fn visible(slots: Option<&[u32]>, same: bool, records: bool) -> Option<&[u32]> {
    if same || !records { slots } else { None }
}

/// `[vm-ccs-heap-resolve-v2]` counters.
pub(super) struct Counters {
    /// Dispatches with no exact list collected as `1` collects them.
    planned: AtomicU64,
    /// Of those, known through the rule.
    rescued: AtomicU64,
    /// Of the rescued, those with an unnamed buffer read.
    rescued_ro_buf: AtomicU64,
    /// Of the rescued, the ones of `660814153af43185`.
    rescued_update_particles: AtomicU64,
    /// Not admitted (V1 fails).
    refused: AtomicU64,
    /// Admitted and still unknown (listing, or V4).
    unknown: AtomicU64,
    /// Of those, made unknown by V4 alone.
    alias_refused: AtomicU64,
    /// Dispatches the live plan knows that `1`'s plan does not (must stay 0).
    backing_lost: AtomicU64,
    /// Dispatches known in an unbacked plan that W12-180's forced backing
    /// (`VICTORY_METAL_CCS_HEAP_RESOLVE=1`) would make unknown (`shadow`).
    backing_lost_avoided: AtomicU64,
    /// Encoders counted, and in `shadow` the barriers of the live plans and
    /// of `1`'s dry plans of them.
    encoders: AtomicU64,
    barriers_live: AtomicU64,
    barriers_rule: AtomicU64,
    /// Rescues [`holds`] refuses (must stay 0; checked in `shadow`).
    violations: AtomicU64,
}

pub(super) static COUNTERS: Counters = Counters {
    planned: AtomicU64::new(0),
    rescued: AtomicU64::new(0),
    rescued_ro_buf: AtomicU64::new(0),
    rescued_update_particles: AtomicU64::new(0),
    refused: AtomicU64::new(0),
    unknown: AtomicU64::new(0),
    alias_refused: AtomicU64::new(0),
    backing_lost: AtomicU64::new(0),
    backing_lost_avoided: AtomicU64::new(0),
    encoders: AtomicU64::new(0),
    barriers_live: AtomicU64::new(0),
    barriers_rule: AtomicU64::new(0),
    violations: AtomicU64::new(0),
};

/// What the rule's collect of one dispatch with no exact list did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Refused,
    Rescued { ro_buf: bool, holds: bool },
    Unknown { alias: bool },
}

impl Counters {
    /// One dispatch with no exact list, of the shader with digest `shader`.
    pub(super) fn planned(&self, outcome: Outcome, shader: Option<u64>) {
        let planned = self.planned.fetch_add(1, Ordering::Relaxed) + 1;
        match outcome {
            Outcome::Refused => {
                self.refused.fetch_add(1, Ordering::Relaxed);
            }
            Outcome::Rescued { ro_buf, holds } => {
                self.rescued.fetch_add(1, Ordering::Relaxed);
                self.rescued_ro_buf.fetch_add(u64::from(ro_buf), Ordering::Relaxed);
                if shader == Some(super::heap_resolve::UPDATE_PARTICLES) {
                    self.rescued_update_particles.fetch_add(1, Ordering::Relaxed);
                }
                if !holds {
                    let n = self.violations.fetch_add(1, Ordering::Relaxed) + 1;
                    tracing::warn!("[vm-ccs-heap-resolve-v2] heap_resolve_v2_violations={n}: a dispatch the rule knows fails its conditions");
                }
            }
            Outcome::Unknown { alias } => {
                self.unknown.fetch_add(1, Ordering::Relaxed);
                self.alias_refused.fetch_add(u64::from(alias), Ordering::Relaxed);
            }
        }
        if planned.is_power_of_two() && tracing::enabled!(tracing::Level::INFO) {
            tracing::info!("[vm-ccs-heap-resolve-v2] {}", self.line());
        }
    }

    /// One hazard-ordered encoder: the live plan's barriers and, in
    /// `shadow`, the dry plan's; dispatches lost and avoided.
    fn encoder(&self, barriers_live: u64, barriers_rule: u64, lost: u64, avoided: u64) {
        let encoders = self.encoders.fetch_add(1, Ordering::Relaxed) + 1;
        self.barriers_live.fetch_add(barriers_live, Ordering::Relaxed);
        self.barriers_rule.fetch_add(barriers_rule, Ordering::Relaxed);
        self.backing_lost.fetch_add(lost, Ordering::Relaxed);
        self.backing_lost_avoided.fetch_add(avoided, Ordering::Relaxed);
        if encoders.is_power_of_two() && tracing::enabled!(tracing::Level::INFO) {
            tracing::info!("[vm-ccs-heap-resolve-v2] {}", self.line());
        }
    }

    pub(super) fn line(&self) -> String {
        let load = |n: &AtomicU64| n.load(Ordering::Relaxed);
        format!(
            "heap_resolve_v2_mode={:?} planned={} rescued={} rescued_ro_buf={} rescued_660814={} refused={} unknown={} alias_refused={} \
             backing_lost={} backing_lost_avoided={} encoders={} barriers_live={} barriers_rule={} violations={}",
            HeapResolveV2::get(), load(&self.planned), load(&self.rescued), load(&self.rescued_ro_buf), load(&self.rescued_update_particles),
            load(&self.refused), load(&self.unknown), load(&self.alias_refused), load(&self.backing_lost), load(&self.backing_lost_avoided),
            load(&self.encoders), load(&self.barriers_live), load(&self.barriers_rule), load(&self.violations),
        )
    }
}

/// The rule's tally of one hazard-ordered encoder, made beside the live
/// plan record by record in either mode: under `shadow` with `1`'s dry
/// wave of the encoder, which decides nothing that is encoded.
pub(in crate::backend) struct Plan {
    dry: Option<super::HazardWave>,
    backed: bool,
    barriers: u64,
    lost: u64,
    avoided: u64,
}

impl Plan {
    /// The tally of the encoder headed by `head`, planned `backed` without
    /// the rule; `None` with the rule off.
    pub(in crate::backend) fn for_head(head: &str, backed: bool) -> Option<Self> {
        let mode = HeapResolveV2::get();
        (mode != HeapResolveV2::Off).then(|| Self {
            dry: (mode == HeapResolveV2::Shadow).then(|| super::HazardWave::for_head(head)),
            backed,
            barriers: 0,
            lost: 0,
            avoided: 0,
        })
    }

    /// Whether the encoder is planned a second time (`shadow`): the caller
    /// then passes the rule's collect to [`Self::record`].
    pub(in crate::backend) fn dry(&self) -> bool {
        self.dry.is_some()
    }

    pub(in crate::backend) fn clear(&mut self) {
        if let Some(wave) = &mut self.dry {
            wave.clear();
        }
    }

    /// One native record. `live` is the dispatch as the live plan collected
    /// it; `rule` as `1` collects it (`shadow`), else `None`. `lost_by_v1`:
    /// whether W12-180's backing would make `live` unknown, asked in
    /// `shadow` only. `repeat` marks a
    /// later record of the same title dispatch.
    pub(in crate::backend) fn record(
        &mut self, live: &DispatchAccess, rule: Option<&DispatchAccess>, lost_by_v1: impl FnOnce() -> bool, shader: &str, indirect: bool, repeat: bool,
    ) {
        if let (Some(wave), Some(rule)) = (&mut self.dry, rule) {
            let (decision, _) = wave.decide_record(rule, shader, indirect, repeat, None);
            self.barriers += u64::from(decision == super::WaveDecision::Barrier);
            self.lost += u64::from(!repeat && !live.unknown && rule.unknown);
        }
        if self.dry.is_some() && !repeat && !self.backed && !live.unknown && lost_by_v1() {
            self.avoided += 1;
        }
    }

    /// Counts the encoder, given the live plan's barriers.
    pub(in crate::backend) fn finish(self, barriers_live: u64) {
        COUNTERS.encoder(barriers_live, self.barriers, self.lost, self.avoided);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Backing, HazardWave, WaveDecision::*};
    use super::*;

    fn ro_buf() -> AccessSummary {
        AccessSummary { unnamed_buffer: true, unnamed_image_read: true, ..AccessSummary::default() }
    }

    /// A dispatch the rule rescued: reads any bytes and texture, plus a
    /// named store at `(gpu, title)` when given.
    fn rescued(store: Option<((u64, u64), (u64, u64))>) -> DispatchAccess {
        let mut r = DispatchAccess::default();
        r.read_any();
        r.read((0x5000, 16), (0x80_0000, 16));
        if let Some((gpu, title)) = store {
            r.write(gpu, title);
        }
        r
    }

    fn pair(w: &DispatchAccess, r: &DispatchAccess) -> [super::super::WaveDecision; 2] {
        let mut wave = HazardWave::default();
        [wave.record(w), wave.record(r)]
    }

    #[test]
    fn parses_on_shadow_and_off() {
        for on in ["1", "on", "TRUE", " 1 "] {
            assert_eq!(HeapResolveV2::parse(Some(on)), HeapResolveV2::On, "{on}");
        }
        assert_eq!(HeapResolveV2::parse(Some("shadow")), HeapResolveV2::Shadow);
        for off in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert_eq!(HeapResolveV2::parse(off), HeapResolveV2::Off, "{off:?}");
        }
    }

    #[test]
    fn admits_named_writes_only() {
        assert!(admits(Some(&ro_buf()), false));
        assert!(unnamed_buffer_reads(Some(&ro_buf())));
        assert!(admits(Some(&AccessSummary { unnamed_image_read: true, heap_residue: Some(1), ..AccessSummary::default() }), false));
        assert!(!admits(Some(&ro_buf()), true), "ray-resolve");
        assert!(!admits(None, false), "no summary");
        assert!(!admits(Some(&AccessSummary { unnamed_write: true, ..ro_buf() }), false));
        assert!(!admits(Some(&AccessSummary { raw_write: true, ..ro_buf() }), false));
    }

    /// The wildcard: a write by any name, a texture write, an atomic each
    /// fence the rescued dispatch; another reader does not.
    #[test]
    fn wildcard_reads_meet_every_write_and_no_read() {
        let r = rescued(None);
        let mut aliased = DispatchAccess::default();
        aliased.write((0x1000, 16), (0x40_0000, 16));
        assert_eq!(pair(&aliased, &r), [First, Barrier], "a store through another mapping");
        assert_eq!(pair(&r, &aliased), [First, Barrier], "WAR");
        let painter = DispatchAccess { texture_write: true, ..DispatchAccess::default() };
        assert_eq!(pair(&painter, &r), [First, Barrier], "R1");
        let mut reader = DispatchAccess::default();
        reader.read((0x5000, 16), (0x80_0000, 16));
        assert_eq!(pair(&reader, &r), [First, Concurrent]);
        assert_eq!(pair(&rescued(None), &rescued(None)), [First, Concurrent], "two wildcard readers");
        // Mutant drop_any_read: the same store through another mapping races.
        let mut named_only = r.clone();
        named_only.any_read = false;
        named_only.texture_read = false;
        assert_eq!(pair(&aliased, &named_only), [First, Concurrent]);
    }

    /// V4: a rescued store through a mapping another reader may name apart
    /// is refused unless sole; in a backed plan it stands.
    #[test]
    fn stores_need_a_sole_name_unless_backed() {
        let store = Some(((0x2000, 16), (0x60_0000, 16)));
        let mut r = rescued(store);
        assert!(!guard_aliases(&mut r, false, |_, _| false));
        assert!(r.unknown && r.marked(Unknown::UnprovenBacking));
        let mut r = rescued(store);
        assert!(guard_aliases(&mut r, false, |_, _| true));
        assert!(!r.unknown);
        assert!(holds(Some(&ro_buf()), &r, false, |_, _| true));
        assert!(!holds(Some(&ro_buf()), &r, false, |_, _| false), "mutant stores_unguarded");
        // Reads are not asked: an unproven read name does not refuse.
        let mut reads_only = rescued(None);
        let mut asked = 0;
        assert!(guard_aliases(&mut reads_only, false, |_, _| { asked += 1; false }));
        assert_eq!(asked, 0);
        // Backed: section bytes compare, nothing asked.
        let mut r = rescued(store);
        r.prove_backing(|_| Backing::Section(GpuRange::new(0x9_0000, 16).unwrap()));
        assert!(guard_aliases(&mut r, true, |_, _| false));
        // No wildcard (heap image reads alone, E2): every read needs a sole name.
        let mut no_wild = DispatchAccess { texture_read: true, ..DispatchAccess::default() };
        no_wild.read((0x5000, 16), (0x80_0000, 16));
        assert!(!guard_aliases(&mut no_wild.clone(), false, |_, _| false), "W12-165b P1");
        assert!(guard_aliases(&mut no_wild, false, |_, _| true));
        let image_only = AccessSummary { unnamed_image_read: true, ..AccessSummary::default() };
        assert!(holds(Some(&image_only), &no_wild, false, |_, _| true));
        assert!(!holds(Some(&image_only), &no_wild, false, |_, _| false), "mutant reads_unguarded");
        assert!(!holds(Some(&ro_buf()), &no_wild, false, |_, _| true), "an unnamed buffer read without the wildcard");
    }

    #[test]
    fn holds_needs_every_condition() {
        let r = rescued(None);
        let s = ro_buf();
        assert!(holds(Some(&s), &r, false, |_, _| true));
        assert!(!holds(None, &r, false, |_, _| true));
        assert!(!holds(Some(&AccessSummary { unnamed_write: true, ..s.clone() }), &r, false, |_, _| true));
        assert!(!holds(Some(&s), &DispatchAccess { any_read: false, ..r.clone() }, false, |_, _| true));
        assert!(!holds(Some(&s), &DispatchAccess { any_read: false, ..r.clone() }, false, |_, _| false));
        assert!(!holds(Some(&s), &DispatchAccess { texture_read: false, ..r.clone() }, false, |_, _| true));
        let mut unknown = r.clone();
        unknown.mark(Unknown::Backing);
        assert!(!holds(Some(&s), &unknown, true, |_, _| true));
    }

    /// No encoder is planned backed for the rule: an unproven-backing
    /// dispatch the live plan knows stays known (`backing_lost` 0), and
    /// W12-180's forced backing is what `backing_lost_avoided` counts.
    #[test]
    fn plan_counts_avoided_not_lost() {
        let mut plan = Plan { dry: Some(HazardWave::default()), backed: false, barriers: 0, lost: 0, avoided: 0 };
        let mut live = DispatchAccess::default();
        live.write((0x1000, 16), (0x40_0000, 16));
        let mut v1 = live.clone();
        v1.prove_backing(|_| Backing::Unproven);
        assert!(v1.unknown, "W12-180 loses it");
        plan.record(&live, Some(&live), || v1.unknown, "0000000000000001", false, false);
        plan.record(&live, Some(&live), || v1.unknown, "0000000000000001", false, true);
        assert_eq!((plan.lost, plan.avoided), (0, 1));
        // A backed encoder is backed without either rule: nothing avoided.
        let mut backed = Plan { dry: None, backed: true, barriers: 0, lost: 0, avoided: 0 };
        backed.record(&live, None, || true, "0000000000000001", false, false);
        assert_eq!(backed.avoided, 0);
    }
}
