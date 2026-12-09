//! `v_cmp_class_f32` / `v_cmpx_class_f32` with a constant class mask as interval tests
//! (`VICTORY_SHADER_SPILL_DIET_V2=1`, `bitcode::opt::SPILL_DIET_V2`; off by default).
//!
//! The general lowering ([`super::compare`]) builds the class number of the operand (ten
//! classes: signalling NaN, quiet NaN, -inf, -normal, -denormal, -0, +0, +denormal, +normal,
//! +inf) out of its exponent, mantissa, quiet bit and sign, about twenty integer operations
//! and selects, and then shifts the mask by it. With the mask a constant `M` (the title's
//! `isnan`, `isinf` and `isfinite` are `v_cmp_class` with literal masks), the answer is a union
//! of intervals of the operand's bits: every class is an interval of the magnitude
//! `a = x & 0x7fffffff`, in this order:
//!
//! | class | magnitude `a` |
//! |---|---|
//! | ±0 | `0` |
//! | ±denormal | `1 ..= 0x007f_ffff` |
//! | ±normal | `0x0080_0000 ..= 0x7f7f_ffff` |
//! | ±inf | `0x7f80_0000` |
//! | signalling NaN | `0x7f80_0001 ..= 0x7fbf_ffff` |
//! | quiet NaN | `0x7fc0_0000 ..= 0x7fff_ffff` |
//!
//! (the NaN classes for either sign). A positive `x` is its magnitude and a negative one its
//! magnitude with bit 31 set, so the classes `M` names are a set of intervals of `x` itself; or,
//! where `M` names a class for both signs alike, of `a`. Adjacent intervals merge (the quiet
//! NaNs of `+` end at `0x7fffffff`, the zero of `-` starts at `0x80000000`). [`plan`] picks
//! the cheaper of the two forms; each interval is one compare, or a subtraction and one
//! compare. The result is the same boolean as the general lowering for every `x` and every
//! `M` (only its low ten bits are read, as the shift by a class number below ten reads them):
//! proven with Z3 for all 2^32 `x` and all 1024 masks
//! (`ergo-wave/d-veha12-wave12/formal/spill-diet-v2/class_mask.py`) and tested here at every
//! interval end and its neighbours, where alone the answer can change.
//!
//! Only the f32 form: the f16 form's operand is a dword whose upper half the general lowering
//! reads too (its sign test is `x >> 15`), so it keeps that lowering.

use super::{Bin, Lower, V, pred};

/// The magnitude intervals of the classes, in increasing order, with the mask bits of the
/// positive and the negative class (the NaN classes are both signs').
const CLASSES: [(u32, u32, u32, u32); 6] = [
    (0, 0, 6, 5),
    (1, 0x007f_ffff, 7, 4),
    (0x0080_0000, 0x7f7f_ffff, 8, 3),
    (0x7f80_0000, 0x7f80_0000, 9, 2),
    (0x7f80_0001, 0x7fbf_ffff, 0, 0),
    (0x7fc0_0000, 0x7fff_ffff, 1, 1),
];

/// What tests the class of `x` against a constant mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Plan {
    /// The intervals are of `a = x & 0x7fffffff` (else of `x`).
    pub magnitude: bool,
    /// Inclusive intervals, disjoint, increasing and not adjacent; empty: never.
    pub runs: Vec<(u32, u32)>,
}

/// Inclusive intervals of `x` (or of the magnitude, `sign` none) of the classes `mask` names:
/// for `sign` `Some(false)` the positive classes, `Some(true)` the negative ones (bit 31 set),
/// `None` the classes named for both signs.
fn runs(mask: u32, sign: Option<bool>) -> Vec<(u32, u32)> {
    let named = |pos: u32, neg: u32| match sign {
        Some(false) => mask >> pos & 1 != 0,
        Some(true) => mask >> neg & 1 != 0,
        None => mask >> pos & 1 != 0 && mask >> neg & 1 != 0,
    };
    let high = if sign == Some(true) { 0x8000_0000 } else { 0 };
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &(lo, hi, pos, neg) in &CLASSES {
        if !named(pos, neg) {
            continue;
        }
        let (lo, hi) = (lo | high, hi | high);
        match out.last_mut() {
            Some(last) if last.1.checked_add(1) == Some(lo) => last.1 = hi,
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// Appends `more` to `runs`, merging an interval adjacent to the last one.
fn chain(mut runs: Vec<(u32, u32)>, more: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    for (lo, hi) in more {
        match runs.last_mut() {
            Some(last) if last.1.checked_add(1) == Some(lo) => last.1 = hi,
            _ => runs.push((lo, hi)),
        }
    }
    runs
}

/// Instructions an interval test of `x` costs.
fn cost(lo: u32, hi: u32) -> u32 {
    match (lo, hi) {
        (0, u32::MAX) => 0,
        (0, _) | (_, u32::MAX) => 1,
        _ if lo == hi => 1,
        _ => 2,
    }
}

fn total(runs: &[(u32, u32)]) -> u32 {
    runs.iter().map(|&(lo, hi)| cost(lo, hi)).sum::<u32>() + runs.len().saturating_sub(1) as u32
}

/// The cheaper test of `x`'s class against the constant `mask` (its low ten bits).
pub(super) fn plan(mask: u32) -> Plan {
    let mask = mask & 0x3ff;
    let signed = chain(runs(mask, Some(false)), runs(mask, Some(true)));
    let both = runs(mask, None);
    // The magnitude form fits only where each class is named for both signs or for neither.
    let symmetric = runs(mask, Some(false)) == both
        && runs(mask, Some(true)).iter().map(|&(lo, hi)| (lo & 0x7fff_ffff, hi & 0x7fff_ffff)).eq(both.iter().copied());
    // (the `and` that makes the magnitude counts too)
    if symmetric && !both.is_empty() && total(&both) + 1 < total(&signed) {
        Plan { magnitude: true, runs: both }
    } else {
        Plan { magnitude: false, runs: signed }
    }
}

/// What the general lowering answers for `x` and `mask`: bit `class(x)` of `mask`.
#[cfg(test)]
pub(super) fn reference(x: u32, mask: u32) -> bool {
    let (e, m) = (x >> 23 & 0xff, x & 0x7f_ffff);
    let class = if e == 0xff && m != 0 {
        u32::from(x & 0x40_0000 != 0)
    } else {
        let t = match (e, m) {
            (0xff, _) => 9,
            (0, 0) => 6,
            (0, _) => 7,
            _ => 8,
        };
        if x >> 31 != 0 { 11 - t } else { t }
    };
    mask >> class & 1 != 0
}

/// Whether `plan` holds for `x`.
#[cfg(test)]
pub(super) fn holds(plan: &Plan, x: u32) -> bool {
    let v = if plan.magnitude { x & 0x7fff_ffff } else { x };
    plan.runs.iter().any(|&(lo, hi)| (lo..=hi).contains(&v))
}

impl Lower<'_> {
    /// The class test of the f32 bits `x` (its modifiers applied) against the constant `mask`
    /// ([`plan`]).
    pub(super) fn class_const(&mut self, x: V, mask: u32) -> V {
        let c = self.cur;
        let plan = plan(mask);
        let v = if plan.magnitude {
            let k = self.s.m.i32(0x7fff_ffff);
            self.s.m.bin(c, Bin::And, x, k)
        } else {
            x
        };
        let mut out: Option<V> = None;
        for &(lo, hi) in &plan.runs {
            let test = match (lo, hi) {
                (0, u32::MAX) => self.s.m.bool(true),
                (0, _) => {
                    let k = self.s.m.i32(hi);
                    self.s.m.cmp(c, pred::IULE, v, k)
                }
                (_, u32::MAX) => {
                    let k = self.s.m.i32(lo);
                    self.s.m.cmp(c, pred::IUGE, v, k)
                }
                _ if lo == hi => {
                    let k = self.s.m.i32(lo);
                    self.s.m.cmp(c, pred::EQ, v, k)
                }
                _ => {
                    // `lo <= v <= hi` as one unsigned compare of the offset.
                    let k = self.s.m.i32(lo);
                    let off = self.s.m.bin(c, Bin::Sub, v, k);
                    let span = self.s.m.i32(hi - lo);
                    self.s.m.cmp(c, pred::IULE, off, span)
                }
            };
            out = Some(match out {
                Some(o) => self.s.m.bin(c, Bin::Or, o, test),
                None => test,
            });
        }
        out.unwrap_or_else(|| self.s.m.bool(false))
    }
}

#[cfg(test)]
mod tests {
    use super::{CLASSES, holds, plan, reference};

    /// Every interval end of every class and its neighbours, both signs: the only points where
    /// the reference or a plan (unions of those intervals) can change its answer.
    fn edges() -> Vec<u32> {
        let mut out = Vec::new();
        for &(lo, hi, _, _) in &CLASSES {
            for b in [lo, hi] {
                for high in [0, 0x8000_0000u32] {
                    let x = b | high;
                    out.extend([x.wrapping_sub(1), x, x.wrapping_add(1)]);
                }
            }
        }
        out.extend([0, 1, u32::MAX, u32::MAX - 1, 0x7fff_ffff, 0x8000_0000]);
        out.sort_unstable();
        out.dedup();
        out
    }

    #[test]
    fn every_mask_answers_as_the_class_number_does() {
        let edges = edges();
        for mask in 0..1024u32 {
            let p = plan(mask);
            for &x in &edges {
                assert_eq!(holds(&p, x), reference(x, mask), "mask {mask:#x} x {x:#010x} plan {p:?}");
            }
            // Bits above the ten classes are never read.
            assert_eq!(plan(mask | 0xffff_fc00), p);
        }
    }

    #[test]
    fn every_mask_answers_alike_on_random_bits() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let (x, mask) = (s as u32, (s >> 32) as u32 & 0x3ff);
            assert_eq!(holds(&plan(mask), x), reference(x, mask), "mask {mask:#x} x {x:#010x}");
        }
    }

    #[test]
    fn plans_are_disjoint_increasing_and_merged() {
        for mask in 0..1024u32 {
            let p = plan(mask);
            for w in p.runs.windows(2) {
                assert!(w[0].0 <= w[0].1 && w[0].1.checked_add(1).is_some_and(|n| n < w[1].0), "{mask:#x} {p:?}");
            }
        }
    }

    #[test]
    fn the_titles_masks_are_a_compare_or_two() {
        // isnan: the magnitude above +inf
        assert_eq!(plan(0x003), super::Plan { magnitude: true, runs: vec![(0x7f80_0001, 0x7fff_ffff)] });
        // isinf: the magnitude equal to +inf
        assert_eq!(plan(0x204), super::Plan { magnitude: true, runs: vec![(0x7f80_0000, 0x7f80_0000)] });
        // finite: the magnitude below +inf
        assert_eq!(plan(0x1f8), super::Plan { magnitude: true, runs: vec![(0, 0x7f7f_ffff)] });
        // never, always
        assert!(plan(0).runs.is_empty());
        assert_eq!(plan(0x3ff), super::Plan { magnitude: false, runs: vec![(0, u32::MAX)] });
        // +0 alone: one equality
        assert_eq!(plan(1 << 6), super::Plan { magnitude: false, runs: vec![(0, 0)] });
    }
}
