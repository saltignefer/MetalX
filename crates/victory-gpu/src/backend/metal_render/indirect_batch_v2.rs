//! `VICTORY_METAL_INDIRECT_BATCH_V2` (W12-198; `1`, `shadow`; off by
//! default): batch the indirect translations of every serial title compute
//! encoder, not only the ray-resolve and classified ones.
//!
//! Before it, [`compute_xlate_batch_rule`] gave a plain serial encoder no
//! rule: each indirect dispatch ran its own `translate_indirect` right
//! before it (`indirect_break_dispatch`, ~660 a heavy M3 Max frame, most of
//! the ~800 `indirect_helpers`). The serial rule's soundness does not depend
//! on what the encoder runs. A serial encoder runs every dispatch after the
//! one before it, so a translation moved to its batch head still follows
//! every title dispatch before the head; it skips only the batch's own
//! earlier dispatches, which [`compute_indirect_batches`] proves store
//! nowhere in its argument or count bytes. A dispatch with no write list, a
//! title barrier, a helper (skin fill, kept write) or a dispatch whose
//! arguments are not named ends the batch. With `prove_backing` (taken here,
//! as by the `classes` rule) every listed store must be the sole GPU name of
//! title bytes, so a store through another mapping of the argument bytes is
//! an unknown writer too. A translation writes only its own arena records
//! and the clamp counter, which no title dispatch reads.
//!
//! [`verified`] checks every planned group again, apart from the planner:
//! a group one of whose moved translations crosses a store it cannot prove
//! disjoint is dropped (its translations stay in place) and counted as a
//! mismatch. `shadow` plans and counts what `1` would save; the encoder is
//! unchanged.
//!
//! `VICTORY_METAL_INDIRECT_BATCH_RESCUED` (L8-1; `1`, `shadow`; off by
//! default, [`rescued_mode`]): in an encoder this switch plans, a dispatch
//! whose store operands are unknown takes the exact collector's write list
//! while `VICTORY_METAL_CCS_CONST_WINDOW` is live (`1`) and names its
//! binding-slot writes ([`super::metal_submit_plan::write_list`]).
//! `VICTORY_METAL_CCS_HEAP_RESOLVE_V2` alone feeds no list: the slots it
//! records are its own collect's. `shadow` collects and counts
//! ([`note_rescued`]); the groups are those without it.
//!
//! [`compute_xlate_batch_rule`]: super::metal_submit_plan::compute_xlate_batch_rule
//! [`compute_indirect_batches`]: super::metal_submit_plan::compute_indirect_batches

#![cfg_attr(not(windows), allow(dead_code))]

use super::metal_ccs_hazards::WriteFence;
use super::metal_submit_plan::{ComputeBatchAccess, GpuRange, IndirectMemoryRange, IndirectXlateBatch, RescuedMode, WriteList};
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) fn parse(value: Option<&str>) -> IndirectXlateBatch {
    match value.map(str::trim) {
        Some("1") => IndirectXlateBatch::On,
        Some("shadow") => IndirectXlateBatch::Shadow,
        _ => IndirectXlateBatch::Off,
    }
}

/// `VICTORY_METAL_INDIRECT_BATCH_V2`.
pub(super) fn mode() -> IndirectXlateBatch {
    static MODE: OnceLock<IndirectXlateBatch> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_INDIRECT_BATCH_V2").ok().as_deref());
        if mode != IndirectXlateBatch::Off {
            tracing::info!(?mode, "Metal indirect translations batched in every serial compute encoder (VICTORY_METAL_INDIRECT_BATCH_V2)");
        }
        mode
    })
}

/// `VICTORY_METAL_INDIRECT_BATCH_RESCUED`: `1`, `shadow` (trimmed), else
/// off (`None`). Set, the startup line says whether a rescuer is live and
/// the rules' modes, so a census of zeros tells a dead rescuer apart.
pub(super) fn rescued_mode() -> Option<RescuedMode> {
    static MODE: OnceLock<Option<RescuedMode>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = RescuedMode::parse(victory_flags::flag_var!("VICTORY_METAL_INDIRECT_BATCH_RESCUED").as_deref());
        if let Some(mode) = mode {
            tracing::info!(
                ?mode,
                rescuer_live = super::metal_ccs_hazards::rescuer_live(),
                rules = ?super::metal_ccs_hazards::RuleModes::get(),
                batch_v2 = ?self::mode(),
                "Metal indirect batches take rescued write lists (VICTORY_METAL_INDIRECT_BATCH_RESCUED)",
            );
        }
        mode
    })
}

/// The rescued collects since the last [`take_rescued`], in
/// [`RESCUED_KEYS`] order: listed, then kept out by an unknown access, a
/// UAV counter, a write not proven the sole GPU name of its bytes.
static RESCUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The frame profile's columns for [`RESCUED`], printed with the switch set.
pub(crate) const RESCUED_KEYS: [&str; 4] = [
    "indirect_rescued_listed",
    "indirect_rescued_fence_unknown",
    "indirect_rescued_fence_counter",
    "indirect_rescued_fence_backing",
];

/// Counts one rescued collect: `fence` what kept its list out (`None`: listed).
pub(super) fn note_rescued(fence: Option<WriteFence>) {
    let column = match fence {
        None => 0,
        Some(WriteFence::Unknown | WriteFence::Shadow) => 1,
        Some(WriteFence::Counter) => 2,
        Some(WriteFence::Backing) => 3,
    };
    RESCUED[column].fetch_add(1, Relaxed);
}

/// Counts one collect of `list`'s write set: `fence` what kept its list out
/// (`None`: listed). A rescued one goes to [`note_rescued`], any other to
/// the ray-resolve census (`ray`).
pub(super) fn note_listed(list: WriteList, fence: Option<WriteFence>, ray: impl FnOnce(Option<WriteFence>)) {
    match list {
        WriteList::Rescued(_) => note_rescued(fence),
        _ => ray(fence),
    }
}

/// The rescued collects since the last take ([`RESCUED_KEYS`]).
pub(crate) fn take_rescued() -> [u64; 4] {
    std::array::from_fn(|i| RESCUED[i].swap(0, Relaxed))
}

/// The encoder's batching rule: `base` ([`super::metal_submit_plan::compute_xlate_batch_rule`])
/// when it has one; else, for a serial encoder (`ordered_elsewhere` false:
/// not concurrent, not ordered by markers, no interval or rolling site), the
/// serial rule in `v2`'s mode. The second value says the rule is this switch's.
pub(super) fn rule(
    base: Option<(IndirectXlateBatch, bool)>, v2: IndirectXlateBatch, ordered_elsewhere: bool,
) -> (Option<(IndirectXlateBatch, bool)>, bool) {
    match base {
        Some(rule) => (Some(rule), false),
        None if v2 != IndirectXlateBatch::Off && !ordered_elsewhere => (Some((v2, false)), true),
        None => (None, false),
    }
}

fn overlaps(a: IndirectMemoryRange, b: IndirectMemoryRange) -> bool {
    let hit = |x: GpuRange, y: GpuRange| x.start < y.end && y.start < x.end;
    hit(a.gpu, b.gpu) || a.title.zip(b.title).is_some_and(|(x, y)| hit(x, y))
}

/// Whether moving the translation of `accesses[n]` up to the head of
/// `range` reads the same bytes: every dispatch it crosses lists its
/// stores, each by title, none over the argument or count bytes by either
/// name, and no boundary lies between.
fn moved_fresh(accesses: &[ComputeBatchAccess], range: &Range<usize>, n: usize) -> bool {
    let Some(args) = &accesses[n].args else { return true };
    if args.iter().any(|arg| arg.title.is_none()) {
        return false;
    }
    let crossed_ok = accesses[range.start..n].iter().all(|a| {
        !a.boundary_after && !a.unproven_backing && a.writes.as_ref().is_some_and(|writes| {
            writes.iter().all(|&write| write.title.is_some() && !args.iter().any(|&arg| overlaps(arg, write)))
        })
    });
    crossed_ok && !accesses[range.start + 1..=n].iter().any(|a| a.boundary_before)
}

/// `groups` with every group whose moved translations are not all fresh
/// ([`moved_fresh`]) dropped; each dropped group counts as a mismatch.
pub(super) fn verified(accesses: &[ComputeBatchAccess], groups: Vec<Range<usize>>) -> Vec<Range<usize>> {
    groups.into_iter().filter(|range| {
        let ok = range.end <= accesses.len()
            && range.clone().skip(1).all(|n| moved_fresh(accesses, range, n));
        if !ok {
            MISMATCH.fetch_add(1, Relaxed);
            let count = MISMATCH.load(Relaxed);
            if count <= 8 || count.is_power_of_two() {
                tracing::warn!(?range, mismatches = count, "[vm-indirect-v2] planned translation batch failed its check: kept in place");
            }
        }
        ok
    }).collect()
}

static ENCODERS: AtomicU64 = AtomicU64::new(0);
static GROUPS: AtomicU64 = AtomicU64::new(0);
static BREAKS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static HELPERS_SAVED: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);

/// One encoder the switch planned: its groups, the translations they move
/// to a head (`breaks_avoided`, each an `indirect_break_dispatch` with `1`),
/// and the helper dispatches they save.
pub(super) fn note(mode: IndirectXlateBatch, groups: u64, breaks_avoided: u64, helpers_saved: u64) {
    let encoders = ENCODERS.fetch_add(1, Relaxed) + 1;
    GROUPS.fetch_add(groups, Relaxed);
    BREAKS_AVOIDED.fetch_add(breaks_avoided, Relaxed);
    HELPERS_SAVED.fetch_add(helpers_saved, Relaxed);
    if encoders.is_power_of_two() || encoders.is_multiple_of(4096) {
        tracing::info!(
            ?mode, encoders,
            groups = GROUPS.load(Relaxed),
            breaks_avoided = BREAKS_AVOIDED.load(Relaxed),
            helpers_saved = HELPERS_SAVED.load(Relaxed),
            mismatch = MISMATCH.load(Relaxed),
            "[vm-indirect-v2] serial encoder translation batches",
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::metal_submit_plan::compute_indirect_batches;
    use super::*;

    fn range(start: u64, len: u64) -> IndirectMemoryRange {
        IndirectMemoryRange { gpu: GpuRange::new(0x1000 + start, len).unwrap(), title: GpuRange::new(0x9000 + start, len) }
    }

    fn dispatch(args: Option<u64>, writes: Option<&[u64]>) -> ComputeBatchAccess {
        ComputeBatchAccess {
            args: args.map(|at| vec![range(at, 12)]),
            writes: writes.map(|at| at.iter().map(|&at| range(at, 4)).collect()),
            ..Default::default()
        }
    }

    /// L8-1 F3: each fence goes to its census column, and only a rescued
    /// collect is counted there (a ray-resolve one goes to its own line).
    #[test]
    fn census_counts_each_fence_in_its_column() {
        let _ = take_rescued();
        note_rescued(None);
        for _ in 0..2 {
            note_rescued(Some(WriteFence::Unknown));
        }
        note_rescued(Some(WriteFence::Shadow));
        for _ in 0..4 {
            note_rescued(Some(WriteFence::Counter));
        }
        for _ in 0..5 {
            note_rescued(Some(WriteFence::Backing));
        }
        let mut ray = Vec::new();
        note_listed(WriteList::Rescued(RescuedMode::On), Some(WriteFence::Backing), |_| unreachable!());
        note_listed(WriteList::Rescued(RescuedMode::Shadow), None, |_| unreachable!());
        note_listed(WriteList::Ray(super::super::metal_submit_plan::RtResolveExact::On), Some(WriteFence::Counter), |fence| ray.push(fence));
        assert_eq!(ray, [Some(WriteFence::Counter)]);
        assert_eq!(RESCUED_KEYS.into_iter().zip(take_rescued()).collect::<Vec<_>>(), [
            ("indirect_rescued_listed", 2),
            ("indirect_rescued_fence_unknown", 3),
            ("indirect_rescued_fence_counter", 4),
            ("indirect_rescued_fence_backing", 6),
        ]);
        assert_eq!(take_rescued(), [0; 4]);
    }

    #[test]
    fn parses_off_by_default() {
        assert_eq!(parse(None), IndirectXlateBatch::Off);
        assert_eq!(parse(Some("0")), IndirectXlateBatch::Off);
        assert_eq!(parse(Some(" 1")), IndirectXlateBatch::On);
        assert_eq!(parse(Some("shadow")), IndirectXlateBatch::Shadow);
    }

    #[test]
    fn takes_only_serial_encoders_without_a_rule() {
        use IndirectXlateBatch::*;
        assert_eq!(rule(None, Off, false), (None, false));
        assert_eq!(rule(None, On, false), (Some((On, false)), true));
        assert_eq!(rule(None, Shadow, false), (Some((Shadow, false)), true));
        assert_eq!(rule(None, On, true), (None, false));
        assert_eq!(rule(Some((Shadow, true)), On, false), (Some((Shadow, true)), false));
    }

    #[test]
    fn disjoint_dispatches_share_one_head_and_pass_the_check() {
        let accesses = [dispatch(Some(0), Some(&[64])), dispatch(Some(16), Some(&[80])), dispatch(Some(32), Some(&[]))];
        let (groups, _) = compute_indirect_batches(&accesses);
        assert_eq!(groups, vec![0..3]);
        assert_eq!(verified(&accesses, groups), vec![0..3]);
    }

    #[test]
    fn the_check_drops_a_group_crossing_a_writer_of_its_arguments() {
        // The planner never forms these; the check refuses them by itself.
        let count_writer = [dispatch(Some(0), Some(&[20])), dispatch(Some(16), Some(&[]))];
        assert!(verified(&count_writer, vec![0..2]).is_empty());
        let unknown = [dispatch(Some(0), None), dispatch(Some(16), Some(&[]))];
        assert!(verified(&unknown, vec![0..2]).is_empty());
        let mut alias = [dispatch(Some(0), Some(&[])), dispatch(Some(16), Some(&[]))];
        // Another GPU name of the second dispatch's title bytes.
        alias[0].writes = Some(vec![IndirectMemoryRange { gpu: GpuRange::new(0x7_0000, 4).unwrap(), title: GpuRange::new(0x9010, 4) }]);
        assert!(verified(&alias, vec![0..2]).is_empty());
        let mut untitled = [dispatch(Some(0), Some(&[])), dispatch(Some(16), Some(&[]))];
        untitled[0].writes = Some(vec![IndirectMemoryRange { gpu: GpuRange::new(0x7_0000, 4).unwrap(), title: None }]);
        assert!(verified(&untitled, vec![0..2]).is_empty());
        let mut barrier = [dispatch(Some(0), Some(&[])), dispatch(Some(16), Some(&[]))];
        barrier[1].boundary_before = true;
        assert!(verified(&barrier, vec![0..2]).is_empty());
        let mut helper = [dispatch(Some(0), Some(&[])), dispatch(Some(16), Some(&[]))];
        helper[0].boundary_after = true;
        assert!(verified(&helper, vec![0..2]).is_empty());
    }

    #[test]
    fn the_planner_splits_where_the_check_would_refuse() {
        let accesses = [dispatch(Some(0), Some(&[20])), dispatch(Some(16), Some(&[])), dispatch(Some(32), Some(&[]))];
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, vec![1..3]);
        assert_eq!(stats.split_writer, 1);
        assert_eq!(verified(&accesses, groups.clone()), groups);
    }
}
