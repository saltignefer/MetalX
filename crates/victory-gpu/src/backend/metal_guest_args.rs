//! Submission-time substitutes for recorded guest arguments that cannot be
//! resolved again after a remap ([`super::metal_guest`]). Only the failed
//! argument changes, the way recording treats an unavailable one: a root
//! or geometry vertex entry becomes null. The command itself always runs.

use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_guest_fallback::GuestMiss;

/// Point a recorded root at `gpu` (0 for null). A table root is replaced by
/// `entry`, a root descriptor by the address in the top-level bytes.
pub(crate) fn patch_root<E>(top: &mut [u8], tables: &mut [(u32, E)], at: u32, table: bool, gpu: u64, entry: E) -> bool {
    if table {
        let Some((_, slot)) = tables.iter_mut().find(|(i, _)| *i == at) else { return false };
        *slot = entry;
    } else {
        let at = at as usize;
        let Some(dst) = at.checked_add(8).and_then(|end| top.get_mut(at..end)) else { return false };
        dst.copy_from_slice(&gpu.to_le_bytes());
    }
    true
}

/// Rewrite the address of geometry vertex table entry `slot`.
pub(crate) fn set_vertex_address(table: &mut [u8], slot: usize, gpu: u64) -> bool {
    let Some(dst) = slot.checked_mul(16).and_then(|at| table.get_mut(at..at + 8)) else { return false };
    dst.copy_from_slice(&gpu.to_le_bytes());
    true
}

/// Clear the address and length of geometry vertex table entry `slot`,
/// as recording leaves a slot it has no buffer for.
pub(crate) fn null_vertex_entry(table: &mut [u8], slot: usize) -> bool {
    let Some(dst) = slot.checked_mul(16).and_then(|at| table.get_mut(at..at + 12)) else { return false };
    dst.fill(0);
    true
}

/// What submission does with a stale recorded root it re-resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootRefresh {
    Patched,
    /// Its mapping lock was busy: keep the recorded guest snapshot. The op
    /// holds that wrapper and it is still resident, and a snapshot of the
    /// pages it was recorded over stays valid (hardware probe T5).
    Keep,
    Null,
}

/// A transient refusal never nulls a writable guest root it can keep: the
/// GPU writes would be lost. Stable (alias or direct) wrappers can be
/// retired with their memory, so only resident guest snapshots are kept.
pub(crate) fn root_refresh(patched: bool, contended: bool, guest: bool, resident: bool) -> RootRefresh {
    if patched {
        RootRefresh::Patched
    } else if contended && guest && resident {
        RootRefresh::Keep
    } else {
        RootRefresh::Null
    }
}

/// Why a stale recorded root went [`RootRefresh::Null`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NullReason {
    /// A wrapper was found, but its address did not fit the root.
    Unpatched,
    /// Every resolve met a busy mapping lock, but the root was a stable
    /// (alias or direct) wrapper, which [`root_refresh`] never keeps.
    ContendedStable,
    /// Every resolve met a busy mapping lock, but the recorded guest
    /// snapshot is no longer resident.
    NotResident,
    /// A hole or a scatter past the wrap cap: only a remap of the range
    /// changes it ([`GuestMiss::awaits_remap`]).
    AwaitsRemap,
    /// Admission refused the wrapper ([`GuestMiss::denied`]).
    Denied,
    /// Nothing maps the range.
    Unmapped,
}

pub(crate) const NULL_REASONS: usize = 6;
const NULL_REASON_KEYS: [&str; NULL_REASONS] =
    ["b_unpatched", "b_contended_stable", "b_not_resident", "b_awaits_remap", "b_denied", "b_unmapped"];

/// Why [`root_refresh`] gave `Null`. `resolved`: the resolver found a
/// wrapper; `contended`: every attempt met a busy lock; `miss`: the last
/// attempt's refusal.
pub(crate) fn null_reason(resolved: bool, contended: bool, guest: bool, miss: GuestMiss) -> NullReason {
    if resolved {
        NullReason::Unpatched
    } else if contended {
        if guest { NullReason::NotResident } else { NullReason::ContendedStable }
    } else if miss.awaits_remap {
        NullReason::AwaitsRemap
    } else if miss.denied {
        NullReason::Denied
    } else {
        NullReason::Unmapped
    }
}

/// A mapping change can invalidate the provenance observed by the resolver
/// before it publishes a new wrapper. Retry the same recorded range once
/// against fresh provenance; a persistent hole still binds null.
pub(crate) fn resolve_root_after_change<T, G: PartialEq>(mut generation: impl FnMut() -> G,
    mut resolve: impl FnMut() -> Option<T>) -> Option<T> {
    let before = generation();
    let result = resolve();
    if result.is_none() && generation() != before {
        return resolve();
    }
    result
}

static SUBMIT_NULLS: AtomicU64 = AtomicU64::new(0);
/// Of [`SUBMIT_NULLS`], root descriptors and tables bound null (shader reads
/// of zero); the rest keep a stale resident buffer bound.
static SUBMIT_NULL_ROOTS: AtomicU64 = AtomicU64::new(0);
static SUBMIT_KEPT: AtomicU64 = AtomicU64::new(0);

/// Count `n` stale guest arguments that kept their recorded snapshot.
pub(crate) fn note_submit_kept(n: u64) {
    if n == 0 { return; }
    #[cfg(windows)]
    super::metal_frame_profile::count(super::metal_frame_profile::Counter::GuestSubmitKept, n);
    let before = SUBMIT_KEPT.fetch_add(n, Ordering::Relaxed);
    if crosses_power_of_two(before, before.saturating_add(n)) {
        tracing::debug!(total = before.saturating_add(n), "Metal: recorded guest snapshots kept at submission on a busy mapping lock");
    }
}

/// Whether a running total passed a power of two going from `before` to `after`.
fn crosses_power_of_two(before: u64, after: u64) -> bool {
    after > before && (before == 0 || after.ilog2() > before.ilog2())
}

/// Count a recorded root bound null at submission.
pub(crate) fn note_submit_null_root() {
    SUBMIT_NULL_ROOTS.fetch_add(1, Ordering::Relaxed);
}

/// Count `n` substituted arguments. Warns when the process total passes a
/// power of two, so a persistent failure stays visible but rate limited.
pub(crate) fn note_submit_nulls(n: u64) {
    if n == 0 { return; }
    #[cfg(windows)]
    super::metal_frame_profile::count(super::metal_frame_profile::Counter::GuestSubmitNulls, n);
    let before = SUBMIT_NULLS.fetch_add(n, Ordering::Relaxed);
    let total = before.saturating_add(n);
    if crosses_power_of_two(before, total) {
        let roots = SUBMIT_NULL_ROOTS.load(Ordering::Relaxed);
        tracing::warn!(total, roots, "Metal: recorded guest arguments no longer resolvable at submission; substituted null");
    }
}

/// What a stale guest argument nothing maps does in its op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NullRole {
    /// SRV, CBV, vertex or index buffer, copy source.
    Read,
    /// UAV root, copy or write destination.
    Write,
    /// Indirect arguments or count.
    Args,
    /// A raytracing run's window.
    Rt,
}

/// The `[vm-guest-null]` census classes.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NullClass {
    /// A read in an op that writes no buffer memory.
    A_NoWrite,
    /// A read in an op that writes memory.
    B_ReadInWriter,
    C_Write,
    D_Args,
    E_Rt,
}

/// `op_writes_memory`: compute, a copy into a buffer, or a draw with
/// `pso.writes_shader_memory || writes_image()` (`TileOp::Draw { writes }`).
pub(crate) fn null_class(role: NullRole, op_writes_memory: bool) -> NullClass {
    match role {
        NullRole::Read if op_writes_memory => NullClass::B_ReadInWriter,
        NullRole::Read => NullClass::A_NoWrite,
        NullRole::Write => NullClass::C_Write,
        NullRole::Args => NullClass::D_Args,
        NullRole::Rt => NullClass::E_Rt,
    }
}

/// One submission's unresolved arguments per [`NullClass`], and the class
/// B roots per [`NullReason`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NullTally([u64; 5], [u64; NULL_REASONS]);

impl NullTally {
    /// Counts `n` nulls of `role`; returns `n`.
    pub(crate) fn add(&mut self, role: NullRole, op_writes_memory: bool, n: u64) -> u64 {
        self.0[null_class(role, op_writes_memory) as usize] += n;
        n
    }

    /// Counts the reasons of read roots made null, in an op that writes
    /// memory (class B); in one that does not (class A) they are dropped.
    pub(crate) fn add_read_reasons(&mut self, op_writes_memory: bool, reasons: &[u64; NULL_REASONS]) {
        if op_writes_memory {
            for (sum, n) in self.1.iter_mut().zip(reasons) { *sum += n; }
        }
    }

    fn total(&self) -> u64 { self.0.iter().sum() }

    /// Every null is class A.
    pub(crate) fn only_a(&self) -> bool {
        self.0[0] != 0 && self.0[1..].iter().all(|&n| n == 0)
    }
}

/// a..e, then submits with a null and those with only class A ones, then
/// the class B roots by [`NullReason`].
static NULL_CENSUS: [AtomicU64; 7 + NULL_REASONS] = [const { AtomicU64::new(0) }; 7 + NULL_REASONS];

/// Counts one submission's nulls; one without any is not counted.
pub(crate) fn note_null_submit(tally: &NullTally) {
    if tally.total() == 0 { return; }
    for (counter, &n) in NULL_CENSUS.iter().zip(&tally.0) {
        if n != 0 { counter.fetch_add(n, Ordering::Relaxed); }
    }
    NULL_CENSUS[5].fetch_add(1, Ordering::Relaxed);
    if tally.only_a() { NULL_CENSUS[6].fetch_add(1, Ordering::Relaxed); }
    for (counter, &n) in NULL_CENSUS[7..].iter().zip(&tally.1) {
        if n != 0 { counter.fetch_add(n, Ordering::Relaxed); }
    }
}

/// The `[vm-guest-null]` line since the last one, reset.
pub(crate) fn take_null_line(frame: u64) -> String {
    use std::fmt::Write;
    let [a, b, c, d, e, submits, only_a] = std::array::from_fn(|i| NULL_CENSUS[i].swap(0, Ordering::Relaxed));
    let mut line = format!("[vm-guest-null] frame={frame} a={a} b={b} c={c} d={d} e={e} submits={submits} submits_only_a={only_a}");
    for (key, counter) in NULL_REASON_KEYS.iter().zip(&NULL_CENSUS[7..]) {
        let _ = write!(line, " {key}={}", counter.swap(0, Ordering::Relaxed));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_roots_become_null_in_place() {
        let mut top = [0xaa_u8; 24];
        let mut tables = vec![(8, (0x1000_u64, 64_u64)), (16, (0x2000, 64))];
        assert!(patch_root(&mut top, &mut tables, 8, false, 0, (0, 0)));
        assert_eq!(&top[8..16], &[0; 8]);
        assert_eq!(&top[..8], &[0xaa; 8]);
        assert!(patch_root(&mut top, &mut tables, 16, true, 0, (0, 0)));
        assert_eq!(tables, vec![(8, (0x1000, 64)), (16, (0, 0))]);
        assert_eq!(&top[16..], &[0xaa; 8], "a table root keeps its top-level bytes");
        assert!(patch_root(&mut top, &mut tables, 0, false, 0x1234, (0, 0)));
        assert_eq!(u64::from_le_bytes(top[..8].try_into().unwrap()), 0x1234);
        assert!(!patch_root(&mut top, &mut tables, 20, false, 0, (0, 0)));
        assert!(!patch_root(&mut top, &mut tables, 4, true, 0, (0, 0)));
    }

    #[test]
    fn failed_vertex_entries_are_cleared_but_keep_their_stride() {
        let mut table = [0xff_u8; 32];
        assert!(set_vertex_address(&mut table, 1, 0x55));
        assert_eq!(u64::from_le_bytes(table[16..24].try_into().unwrap()), 0x55);
        assert!(null_vertex_entry(&mut table, 1));
        assert_eq!(&table[16..28], &[0; 12]);
        assert_eq!(&table[28..], &[0xff; 4]);
        assert_eq!(&table[..16], &[0xff; 16]);
        assert!(!null_vertex_entry(&mut table, 2));
        assert!(!set_vertex_address(&mut table, usize::MAX, 0));
    }

    #[test]
    fn contended_guest_roots_keep_their_snapshot_instead_of_null() {
        assert_eq!(root_refresh(true, true, true, true), RootRefresh::Patched);
        assert_eq!(root_refresh(false, true, true, true), RootRefresh::Keep);
        assert_eq!(root_refresh(false, false, true, true), RootRefresh::Null, "unmapped: nothing to keep");
        assert_eq!(root_refresh(false, true, false, true), RootRefresh::Null, "a stable wrapper may be retired with its memory");
        assert_eq!(root_refresh(false, true, true, false), RootRefresh::Null, "no longer resident");
        let before = SUBMIT_KEPT.load(Ordering::Relaxed);
        note_submit_kept(0);
        note_submit_kept(2);
        assert!(SUBMIT_KEPT.load(Ordering::Relaxed) >= before + 2);
    }

    #[test]
    fn root_resolution_rechecks_generation_churn_without_reusing_a_wrapper() {
        let generation = std::cell::Cell::new(0);
        let fresh = resolve_root_after_change(|| generation.get(), || {
            if generation.get() == 0 {
                generation.set(1);
                None
            } else {
                Some(0x2000_u64)
            }
        });
        assert_eq!(fresh, Some(0x2000));

        let mut attempts = 0;
        let unmapped = resolve_root_after_change(|| generation.get(), || {
            attempts += 1;
            None::<u64>
        });
        assert_eq!(unmapped, None);
        assert_eq!(attempts, 1);
    }

    #[test]
    fn submit_null_warnings_are_rate_limited() {
        assert!(crosses_power_of_two(0, 1));
        assert!(crosses_power_of_two(1, 2));
        assert!(!crosses_power_of_two(2, 3));
        assert!(crosses_power_of_two(3, 4));
        assert!(!crosses_power_of_two(4, 7));
        assert!(crosses_power_of_two(5, 9));
        assert!(!crosses_power_of_two(9, 9));
        let warned = (0..1024_u64).filter(|&n| crosses_power_of_two(n, n + 1)).count();
        assert_eq!(warned, 11);
        let before = SUBMIT_NULLS.load(Ordering::Relaxed);
        note_submit_nulls(0);
        note_submit_nulls(3);
        assert!(SUBMIT_NULLS.load(Ordering::Relaxed) >= before + 3);
    }

    #[test]
    fn null_classes_split_reads_by_whether_the_op_writes() {
        use NullClass::*;
        assert_eq!(null_class(NullRole::Read, false), A_NoWrite);
        assert_eq!(null_class(NullRole::Read, true), B_ReadInWriter);
        for writes in [false, true] {
            assert_eq!(null_class(NullRole::Write, writes), C_Write);
            assert_eq!(null_class(NullRole::Args, writes), D_Args);
            assert_eq!(null_class(NullRole::Rt, writes), E_Rt);
        }
        let mut only_reads = NullTally::default();
        assert!(!only_reads.only_a(), "no null at all");
        assert_eq!(only_reads.add(NullRole::Read, false, 2), 2);
        assert!(only_reads.only_a());
        for (role, writes) in [(NullRole::Read, true), (NullRole::Write, false), (NullRole::Args, false), (NullRole::Rt, false)] {
            let mut mixed = only_reads;
            mixed.add(role, writes, 1);
            assert!(!mixed.only_a(), "{role:?} writes={writes}");
        }
    }

    #[test]
    fn the_null_line_counts_submits_and_resets() {
        let _ = take_null_line(0);
        let mut a = NullTally::default();
        a.add(NullRole::Read, false, 2);
        let mut cde = NullTally::default();
        cde.add(NullRole::Read, true, 1);
        cde.add(NullRole::Write, true, 1);
        cde.add(NullRole::Args, true, 3);
        cde.add(NullRole::Rt, true, 4);
        note_null_submit(&a);
        note_null_submit(&cde);
        note_null_submit(&NullTally::default());
        let mut reasons = [0; NULL_REASONS];
        reasons[NullReason::AwaitsRemap as usize] = 2;
        reasons[NullReason::Unmapped as usize] = 1;
        let mut b = NullTally::default();
        b.add(NullRole::Read, true, 3);
        b.add_read_reasons(true, &reasons);
        b.add_read_reasons(false, &reasons);
        note_null_submit(&b);
        assert_eq!(take_null_line(9), "[vm-guest-null] frame=9 a=2 b=4 c=1 d=3 e=4 submits=3 submits_only_a=1 \
            b_unpatched=0 b_contended_stable=0 b_not_resident=0 b_awaits_remap=2 b_denied=0 b_unmapped=1");
        assert_eq!(take_null_line(10), "[vm-guest-null] frame=10 a=0 b=0 c=0 d=0 e=0 submits=0 submits_only_a=0 \
            b_unpatched=0 b_contended_stable=0 b_not_resident=0 b_awaits_remap=0 b_denied=0 b_unmapped=0");
    }

    #[test]
    fn null_reasons_follow_root_refresh() {
        use NullReason::*;
        let miss = |awaits_remap, denied| GuestMiss { contended: false, denied, awaits_remap };
        assert_eq!(null_reason(true, false, true, miss(false, false)), Unpatched);
        assert_eq!(null_reason(true, true, true, miss(true, true)), Unpatched, "a found wrapper wins");
        assert_eq!(null_reason(false, true, true, miss(true, false)), NotResident);
        assert_eq!(null_reason(false, true, false, miss(true, false)), ContendedStable);
        assert_eq!(null_reason(false, false, true, miss(true, true)), AwaitsRemap, "a hole outranks a refusal");
        assert_eq!(null_reason(false, false, true, miss(false, true)), Denied);
        assert_eq!(null_reason(false, false, true, miss(false, false)), Unmapped);
        // Every contended reason is one `root_refresh` did not keep.
        for (guest, resident) in [(true, false), (false, true), (false, false)] {
            assert_eq!(root_refresh(false, true, guest, resident), RootRefresh::Null);
        }
        for (i, key) in NULL_REASON_KEYS.iter().enumerate() {
            let reason = [Unpatched, ContendedStable, NotResident, AwaitsRemap, Denied, Unmapped][i];
            assert_eq!(reason as usize, i, "{key}");
        }
    }
}
