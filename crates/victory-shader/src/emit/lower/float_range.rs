//! `VICTORY_FLOAT_LEAN=3`: the interval each float value lies in, through loop phis
//! ([`ranges`]), added to what [`super::Defs`] proves from a value's own definition.
//!
//! A [`Range`] is a set of f32 values: the reals in `[lo, hi]` (none when `lo > hi`), NaN when
//! `nan`, -0 only when `negz`. Every range is closed under a host's subnormal flush
//! ([`Range::norm`]): a positive subnormal lower bound reads 0, a negative subnormal upper bound
//! reads 0 with -0, and a negative lower bound brings -0 (a negative subnormal may flush to it).
//! So the operands a host sees after flushing them lie in the range too.
//!
//! The analysis is a standard abstract interpretation over the SSA form: every value starts
//! empty (bottom), phis join their arguments, instructions apply their transfer function; a
//! value that changed [`WIDEN_AFTER`] times widens a moving bound to infinity, so each value
//! changes a bounded number of times and the fixpoint ends. A result is joined with what it
//! was (an ascending chain whatever a transfer does). Past [`MAX_PASSES`] nothing is claimed.
//!
//! What a value may be, beside its instruction's result:
//! - a phi: any argument, or +0 (`Lower::fill_phis` gives a missing argument as 0);
//! - a VGPR write under a narrowed EXEC: the register's old value, or +0 (`Lower::write_placed`);
//! - a write inside a whole-wave section (`wave::sections`, between an `s_or_saveexec -1` and its
//!   EXEC restore): anything. The emitter does not lower those instructions one by one: a value
//!   leaving the section is rebuilt from the section's wave shape (`Lower::section_inst`), which
//!   forwards the other operand of an identity (`v_add_f32(+0, -0)` gives -0, `v_min_f32(+inf,
//!   NaN)` gives the NaN), so the float rules below do not hold there.
//!
//! Transfer rules (Z3: `ergo-wave/d-veha5-gpu/z3_float_lean_v3.py`):
//! - integers converted (`v_cvt_f32_ubyte0..3`, `u32`, `i32`): their integer range, finite, never
//!   NaN; unsigned ones never negative and never -0;
//! - `v_add_f32`, `v_sub_f32`, `v_subrev_f32`, `v_mul_f32`, `v_mul_legacy_f32`, multiply-adds
//!   fused or not, legacy ones: the corner sums and products rounded outward; NaN only from a NaN
//!   operand, `inf - inf` or (not legacy) `0 × inf`;
//! - `v_max_f32`, `v_min_f32`, `v_max3_f32`, `v_min3_f32`, `v_med3_f32`: the result is one of the
//!   operands. A host may flush subnormals for the comparison only, so where two operands may be
//!   subnormal or zero a tie can return either: the range then reaches into `[-2^-126, 2^-126]`
//!   as far as the operands do;
//! - `v_exp_f32`: within a relative 2^-21 of 2^x (DXIL Exp), never negative: `x ≤ 127` is finite,
//!   `x ≤ 0` lies in `[0, 1 + 2^-21]` (not `[0, 1]`: a product of such values in a loop widens);
//! - `v_rcp_f32` (a division by the emitter) and `v_rsq_f32` of a value at least 2^-126, or at
//!   most -2^-126 for the reciprocal: finite, never NaN unless the source is;
//! - `v_sqrt_f32`, `v_floor_f32`, `v_ceil_f32`, `v_trunc_f32`, `v_rndne_f32`: monotone;
//! - a clamped result (DXIL Saturate): `min(1, max(+0, x))` with the comparison flush and tie of
//!   a maximum and a minimum, so a negative subnormal or -0 may stay; NaN gives +0.
//!
//! Host transcendentals and the division get a relative error margin of 2^-20 ([`REL`]), more
//! than DXIL allows any of them. Memory, image and cross-lane results, DPP, SDWA and output
//! modifiers: nothing is claimed.

use crate::fxhash::{FxHashMap, FxHashSet};

use super::{CONVERTED, Num, operand_reg};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::structure::Bool;

const INF: f32 = f32::INFINITY;
const NEG_INF: f32 = f32::NEG_INFINITY;
/// The smallest normal f32, 2^-126.
const MIN_NORMAL: f32 = f32::MIN_POSITIVE;
/// The relative error allowed to a host's exp2, rsqrt, sqrt and division: 2^-20, above DXIL's
/// 2^-21 for Exp and the 2.5 ULP (≈ 2^-21.7) of a division.
pub(super) const REL: f64 = 1.0 / 1_048_576.0;
/// Changes a value may make before a moving bound widens to infinity.
pub(super) const WIDEN_AFTER: u8 = 3;
/// Passes over the program before the analysis gives up (claims nothing).
pub(super) const MAX_PASSES: usize = 256;

/// A set of f32 values (module notes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Range {
    pub(super) lo: f32,
    pub(super) hi: f32,
    pub(super) nan: bool,
    pub(super) negz: bool,
}

/// No real value, no NaN.
pub(super) const EMPTY: Range = Range { lo: INF, hi: NEG_INF, nan: false, negz: false };

impl Range {
    /// Anything.
    pub(super) const TOP: Range = Range { lo: NEG_INF, hi: INF, nan: true, negz: true };

    /// The reals in `[lo, hi]`, never NaN, -0 only where [`Range::norm`] brings it.
    pub(super) fn new(lo: f32, hi: f32) -> Range {
        Range { lo, hi, nan: false, negz: false }.norm()
    }

    /// The one value `bits` (a NaN: NaN only).
    pub(super) fn of_bits(bits: u32) -> Range {
        let x = f32::from_bits(bits);
        if x.is_nan() {
            return Range { nan: true, ..EMPTY };
        }
        Range { lo: x, hi: x, nan: false, negz: bits == 0x8000_0000 }.norm()
    }

    /// A constant operand; `None` for registers. Inline integers other than 0 read as subnormal
    /// or NaN floats: nothing is claimed for them (as [`Num::of_constant`]).
    pub(super) fn of_constant(op: &Operand) -> Option<Range> {
        let bits = match *op {
            Operand::Literal(bits) => bits,
            Operand::Const(128) => 0,
            Operand::Const(240) => 0x3F00_0000,
            Operand::Const(241) => 0xBF00_0000,
            Operand::Const(242) => 0x3F80_0000,
            Operand::Const(243) => 0xBF80_0000,
            Operand::Const(244) => 0x4000_0000,
            Operand::Const(245) => 0xC000_0000,
            Operand::Const(246) => 0x4080_0000,
            Operand::Const(247) => 0xC080_0000,
            // 1/(2π).
            Operand::Const(248) => 0x3E22_F983,
            Operand::Const(_) => return Some(Range::TOP),
            _ => return None,
        };
        Some(Self::of_bits(bits))
    }

    pub(super) fn empty(self) -> bool {
        self.lo > self.hi
    }

    /// Closed under a subnormal flush (module notes); an empty range has one form.
    pub(super) fn norm(mut self) -> Range {
        if self.empty() {
            return Range { nan: self.nan, ..EMPTY };
        }
        if self.lo > 0.0 && self.lo < MIN_NORMAL {
            self.lo = 0.0;
        }
        if self.hi < 0.0 && self.hi > -MIN_NORMAL {
            self.hi = 0.0;
            self.negz = true;
        }
        if self.lo < 0.0 {
            self.negz = true;
        }
        self
    }

    pub(super) fn join(self, o: Range) -> Range {
        Range { lo: self.lo.min(o.lo), hi: self.hi.max(o.hi), nan: self.nan || o.nan, negz: self.negz || o.negz }
    }

    /// `self` joined with `new`, a bound that moved going to infinity.
    pub(super) fn widen(self, new: Range) -> Range {
        let j = self.join(new);
        if self.empty() {
            return j.norm();
        }
        let lo = if j.lo < self.lo { NEG_INF } else { j.lo };
        let hi = if j.hi > self.hi { INF } else { j.hi };
        Range { lo, hi, ..j }.norm()
    }

    /// Whether `self` holds every value of `o`.
    #[cfg(test)]
    pub(super) fn contains(self, o: Range) -> bool {
        (o.empty() || (self.lo <= o.lo && o.hi <= self.hi)) && (self.nan || !o.nan) && (self.negz || !o.negz)
    }

    fn has_zero(self) -> bool {
        !self.empty() && self.lo <= 0.0 && self.hi >= 0.0
    }

    fn unbounded(self) -> bool {
        !self.empty() && (self.lo == NEG_INF || self.hi == INF)
    }

    /// Whether some value has bit 31 set (-0 or below zero), NaN aside.
    pub(super) fn may_neg(self) -> bool {
        self.lo < 0.0 || self.negz
    }

    /// Never NaN, never infinite.
    #[cfg(test)]
    pub(super) fn finite(self) -> bool {
        !self.nan && !self.empty() && self.lo > NEG_INF && self.hi < INF
    }

    /// Whether some real value is subnormal or zero.
    fn meets_band(self) -> bool {
        !self.empty() && self.lo < MIN_NORMAL && self.hi > -MIN_NORMAL
    }

    /// What [`Num`] holds of every value. An empty range with no NaN (a value never reached)
    /// claims nothing.
    pub(super) fn num(self) -> Num {
        if self.empty() {
            return Num(if self.nan { Num::NS | Num::NZ } else { 0 });
        }
        let mut bits = 0;
        let only_zero = self.lo == 0.0 && self.hi == 0.0;
        if !self.meets_band() {
            bits |= Num::NS | Num::NZ;
        } else if only_zero {
            bits |= Num::NS;
        }
        if !self.nan && self.hi < INF {
            bits |= Num::UB;
        }
        if !self.nan && self.lo > NEG_INF {
            bits |= Num::LB;
        }
        // Never NaN, though it may reach an infinity (`VICTORY_SHADER_NAN_LATTICE=1`).
        if !self.nan {
            bits |= super::nn();
        }
        Num(bits)
    }

    /// Bit 31 clear unless a NaN ([`super::Facts`]'s never negative).
    pub(super) fn nonneg(self) -> bool {
        if self.empty() {
            return self.nan;
        }
        self.lo >= 0.0 && !self.negz
    }

    /// `|x|` (with `abs`), then its negation (with `neg`): the order the hardware applies the
    /// source modifiers in. The bitwise forms of a move and a select give the same sets.
    pub(super) fn with_modifiers(self, abs: bool, neg: bool) -> Range {
        let mut r = self;
        if abs && !r.empty() {
            r = if r.lo >= 0.0 {
                Range { negz: false, ..r }
            } else if r.hi <= 0.0 {
                Range { lo: -r.hi, hi: -r.lo, nan: r.nan, negz: false }
            } else {
                Range { lo: 0.0, hi: (-r.lo).max(r.hi), nan: r.nan, negz: false }
            };
        } else if abs {
            r.negz = false;
        }
        if neg {
            r = r.negated();
        }
        r.norm()
    }

    /// `-x`: -0 where `x` may be +0.
    pub(super) fn negated(self) -> Range {
        if self.empty() {
            return self;
        }
        Range { lo: -self.hi, hi: -self.lo, nan: self.nan, negz: self.has_zero() }.norm()
    }

    /// Where two or more of `ops` may be subnormal or zero, a host that flushes them for a
    /// comparison only may return either of a tie: the result reaches into the subnormal band as
    /// far as they do.
    fn ties(self, ops: &[Range]) -> Range {
        if ops.iter().filter(|r| r.meets_band()).count() < 2 {
            return self;
        }
        let hull = ops.iter().fold(EMPTY, |h, r| h.join(*r));
        Range { lo: self.lo.min(hull.lo.max(-MIN_NORMAL)), hi: self.hi.max(hull.hi.min(MIN_NORMAL)), ..self }
    }
}

/// The f32 rounding of the exact value `x + err` toward +inf, where `x` is an f64 and `err` the
/// remainder an f64 operation left (far below `x`'s ulp; 0 where `x` is exact). Any f32
/// rounding of the exact value, and any flush of it, is at most this. NaN (`inf - inf`): +inf.
pub(super) fn round_up(x: f64, err: f64) -> f32 {
    if x.is_nan() {
        return INF;
    }
    let f = x as f32;
    let f = if f64::from(f) < x { f.next_up() } else { f };
    if f64::from(f) == x && err > 0.0 { f.next_up() } else { f }
}

/// As [`round_up`], toward -inf.
pub(super) fn round_down(x: f64, err: f64) -> f32 {
    -round_up(-x, -err)
}

/// `a + b` in f64 and its exact remainder (Knuth's two-sum); none past an infinity.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    if !s.is_finite() {
        return (s, 0.0);
    }
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// A corner product, `0 × inf` read as 0 (that NaN is accounted for apart).
fn corner(x: f32, y: f32) -> f64 {
    if x == 0.0 || y == 0.0 { 0.0 } else { f64::from(x) * f64::from(y) }
}

/// `a × b`; `legacy`: `v_mul_legacy_f32`, +0 where a factor is zero or subnormal.
pub(super) fn mul(a: Range, b: Range, legacy: bool) -> Range {
    let zero_times_inf = (a.has_zero() && b.unbounded()) || (b.has_zero() && a.unbounded());
    let nan = a.nan || b.nan || (!legacy && zero_times_inf);
    // A zero or a product rounded to zero takes the sign of the factors'.
    let negz = a.may_neg() || b.may_neg();
    let plus_zero = Range::of_bits(0);
    if a.empty() || b.empty() {
        // A NaN factor: NaN, or +0 beside a zero partner of a legacy multiply.
        let r = Range { nan, ..EMPTY };
        return if legacy && (a.has_zero() || b.has_zero()) { r.join(plus_zero) } else { r };
    }
    let p = [corner(a.lo, b.lo), corner(a.lo, b.hi), corner(a.hi, b.lo), corner(a.hi, b.hi)];
    let min = p.iter().copied().fold(f64::INFINITY, f64::min);
    let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Products of two f32 are exact in f64.
    let mut lo = round_down(min, 0.0);
    let mut hi = round_up(max, 0.0);
    if min >= 0.0 {
        lo = lo.max(0.0);
    }
    if max <= 0.0 {
        hi = hi.min(0.0);
    }
    let r = Range { lo, hi, nan, negz }.norm();
    if legacy && (a.has_zero() || b.has_zero()) { r.join(plus_zero) } else { r }
}

/// `a + b`: -0 only from two -0 (or a flush, which a negative lower bound brings).
pub(super) fn add(a: Range, b: Range) -> Range {
    let nan = a.nan || b.nan || (a.hi == INF && b.lo == NEG_INF) || (a.lo == NEG_INF && b.hi == INF);
    if a.empty() || b.empty() {
        return Range { nan, ..EMPTY };
    }
    let (min, min_err) = two_sum(f64::from(a.lo), f64::from(b.lo));
    let (max, max_err) = two_sum(f64::from(a.hi), f64::from(b.hi));
    let mut lo = round_down(min, min_err);
    let mut hi = round_up(max, max_err);
    if a.lo >= 0.0 && b.lo >= 0.0 {
        lo = lo.max(0.0);
    }
    if a.hi <= 0.0 && b.hi <= 0.0 {
        hi = hi.min(0.0);
    }
    Range { lo, hi, nan, negz: a.negz && b.negz }.norm()
}

/// `a × b + c`, fused or not: the exact product lies in the outward-rounded product's range, so
/// both the fused result and the rounded product's sum lie in the sum's.
pub(super) fn fma(a: Range, b: Range, c: Range) -> Range {
    add(mul(a, b, false), c)
}

/// `v_mad_legacy_f32`: a zero or subnormal factor gives `+0 + acc` (-0 made +0), else the fused
/// multiply-add.
pub(super) fn legacy_fma(a: Range, b: Range, acc: Range) -> Range {
    let fused = add(mul(a, b, true), acc);
    fused.join(add(Range::of_bits(0), acc))
}

/// `v_max_f32` (`max`) or `v_min_f32`, with or without the zero fixup.
pub(super) fn max_min(max: bool, a: Range, b: Range) -> Range {
    let negz = a.negz || b.negz;
    if (a.empty() && !a.nan) || (b.empty() && !b.nan) {
        // An operand with no value: no result either.
        return EMPTY;
    }
    if a.nan || b.nan {
        // A NaN operand is skipped: the result is the other one.
        return Range { nan: a.nan && b.nan, negz, ..a.join(b) }.norm();
    }
    let (lo, hi) = if max { (a.lo.max(b.lo), a.hi.max(b.hi)) } else { (a.lo.min(b.lo), a.hi.min(b.hi)) };
    Range { lo, hi, nan: false, negz }.ties(&[a, b]).norm()
}

/// `v_med3_f32` (`Lower::med3`): the median, or with a NaN operand the least of the others.
pub(super) fn med3(a: Range, b: Range, c: Range) -> Range {
    let ops = [a, b, c];
    let negz = ops.iter().any(|r| r.negz);
    if ops.iter().any(|r| r.empty() && !r.nan) {
        return EMPTY;
    }
    if ops.iter().any(|r| r.nan) {
        let hull = a.join(b).join(c);
        return Range { nan: ops.iter().all(|r| r.nan), negz, ..hull }.norm();
    }
    let med = |x: f32, y: f32, z: f32| x.min(y).max(x.max(y).min(z));
    Range { lo: med(a.lo, b.lo, c.lo), hi: med(a.hi, b.hi, c.hi), nan: false, negz }.ties(&ops).norm()
}

/// `v_exp_f32`: 2^x within [`REL`], never negative; `exp2(-inf) = +0`.
pub(super) fn exp2(x: Range) -> Range {
    if x.empty() {
        return Range { nan: x.nan, ..EMPTY };
    }
    let lo = if x.lo == NEG_INF { 0.0 } else { round_down(f64::from(x.lo).exp2() * (1.0 - REL), 0.0).max(0.0) };
    let hi = if x.hi == INF { INF } else { round_up(f64::from(x.hi).exp2() * (1.0 + REL), 0.0) };
    Range { lo, hi, nan: x.nan, negz: false }.norm()
}

/// `f` (1/x or 1/√x, decreasing) of a source at least 2^-126: `f(+inf)` is +0.
fn decreasing(x: Range, f: fn(f64) -> f64) -> Range {
    let lo = if x.hi == INF { 0.0 } else { round_down(f(f64::from(x.hi)) * (1.0 - REL), 0.0).max(0.0) };
    let hi = round_up(f(f64::from(x.lo)) * (1.0 + REL), 0.0);
    Range { lo, hi, nan: x.nan, negz: false }.norm()
}

/// `v_rcp_f32` (`1.0 / x` in the emitter): finite where `|x| ≥ 2^-126`; a zero or a subnormal
/// (which a host may flush) gives an infinity.
pub(super) fn rcp(x: Range) -> Range {
    if x.empty() {
        return Range { nan: x.nan, ..EMPTY };
    }
    if x.lo >= MIN_NORMAL {
        decreasing(x, |v| 1.0 / v)
    } else if x.hi <= -MIN_NORMAL {
        decreasing(x.negated(), |v| 1.0 / v).negated()
    } else {
        Range { nan: x.nan, ..Range::TOP }
    }
}

/// `v_rsq_f32`: finite where `x ≥ 2^-126` (at most 2^63).
pub(super) fn rsq(x: Range) -> Range {
    if x.empty() {
        return Range { nan: x.nan, ..EMPTY };
    }
    if x.lo >= MIN_NORMAL { decreasing(x, |v| 1.0 / v.sqrt()) } else { Range::TOP }
}

/// `v_sqrt_f32`: NaN below zero, `sqrt(-0) = -0`.
pub(super) fn sqrt(x: Range) -> Range {
    if x.empty() {
        return Range { nan: x.nan, ..EMPTY };
    }
    let nan = x.nan || x.lo < 0.0;
    if x.hi < 0.0 {
        return Range { nan: true, ..EMPTY };
    }
    let lo = round_down(f64::from(x.lo.max(0.0)).sqrt() * (1.0 - REL), 0.0).max(0.0);
    let hi = if x.hi == INF { INF } else { round_up(f64::from(x.hi).sqrt() * (1.0 + REL), 0.0) };
    Range { lo, hi, nan, negz: x.negz }.norm()
}

/// An integer rounding (monotone, exact): -0 from -0 or from a value below zero.
pub(super) fn rounded(x: Range, f: fn(f32) -> f32) -> Range {
    if x.empty() {
        return x;
    }
    Range { lo: f(x.lo), hi: f(x.hi), nan: x.nan, negz: x.negz || x.lo < 0.0 }.norm()
}

/// DXIL Saturate of a value in `x`: `min(1, max(+0, x))` of its reals, each a host maximum or
/// minimum ([`max_min`]: a host that flushes only for the comparison may return `x` itself where
/// it ties with +0, so a negative subnormal or -0 may stay); NaN gives +0.
pub(super) fn saturate(x: Range) -> Range {
    let real = max_min(false, Range::of_bits(0x3F80_0000), max_min(true, Range::of_bits(0), Range { nan: false, ..x }));
    if x.nan { real.join(Range::of_bits(0)).norm() } else { real }
}

struct Analysis<'p> {
    p: &'p Program,
    guards: &'p [Vec<Option<Bool>>],
    masks: &'p FxHashMap<Value, Bool>,
    highs: &'p FxHashMap<Value, Value>,
    /// The range so far and how many times it changed.
    state: FxHashMap<Value, (Range, u8)>,
    /// Values a phi or an instruction defines: bottom until first computed.
    defined: FxHashSet<Value>,
    /// The instructions (block, index) inside a whole-wave section (module notes).
    sectioned: FxHashSet<(usize, usize)>,
}

/// The ranges of `p`'s values; `st` is its structured control-flow analysis
/// ([`crate::structure::Structured`]). Ballot-derived lane masks (`st.masks` / `st.highs`) and
/// `EXEC` reads are treated as unknown (`Range::TOP`) because a partial wave's ballot can differ
/// from a literal written to `EXEC`. A value missing has nothing proven.
pub(super) fn ranges(p: &Program, st: &crate::structure::Structured) -> FxHashMap<Value, Range> {
    let mut defined = FxHashSet::default();
    let mut sectioned = FxHashSet::default();
    for (b, block) in p.blocks.iter().enumerate() {
        defined.extend(block.phis.iter().map(|phi| phi.value));
        for inst in &block.insts {
            defined.extend(inst.writes.iter().map(|w| w.1));
        }
        // As `Lower` runs them: the instructions after a section's start, before its restore.
        for (&start, section) in &crate::emit::wave::sections(p, b) {
            sectioned.extend((start + 1..section.end).map(|i| (b, i)));
        }
    }
    let mut a = Analysis {
        p,
        guards: &st.guards,
        masks: &st.masks,
        highs: &st.highs,
        state: FxHashMap::default(),
        defined,
        sectioned,
    };
    for _ in 0..MAX_PASSES {
        crate::budget::tick();
        if !a.pass() {
            return a.state.into_iter().map(|(v, (r, _))| (v, r)).collect();
        }
    }
    FxHashMap::default()
}

impl Analysis<'_> {
    fn is_mask(&self, v: Value) -> bool {
        self.masks.contains_key(&v) || self.highs.contains_key(&v)
    }

    /// One pass in block order; whether anything changed.
    fn pass(&mut self) -> bool {
        let p = self.p;
        let mut changed = false;
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                if self.is_mask(phi.value) {
                    changed |= self.update(phi.value, Range::TOP);
                    continue;
                }
                // A missing argument comes in as 0 (`Lower::fill_phis`).
                let mut r: Option<Range> = None;
                for &arg in &phi.args {
                    if let Some(x) = self.get(arg) {
                        r = Some(r.map_or(x, |r| r.join(x)));
                    }
                }
                if let Some(r) = r {
                    changed |= self.update(phi.value, r.join(Range::of_bits(0)).norm());
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                crate::budget::tick();
                for &(reg, v) in &inst.writes {
                    if let Some(r) = self.write(b, i, inst, reg, v) {
                        changed |= self.update(v, r);
                    }
                }
            }
        }
        changed
    }

    /// The range of `v`: `None` while it is bottom; an input's or lane mask's is anything.
    fn get(&self, v: Value) -> Option<Range> {
        if self.is_mask(v) {
            return Some(Range::TOP);
        }
        match self.state.get(&v) {
            Some(&(r, _)) => Some(r),
            None if self.defined.contains(&v) => None,
            None => Some(Range::TOP),
        }
    }

    fn update(&mut self, v: Value, new: Range) -> bool {
        if let Some((old, n)) = self.state.get_mut(&v) {
            let joined = old.join(new).norm();
            if joined == *old {
                return false;
            }
            *n = n.saturating_add(1);
            *old = if *n > WIDEN_AFTER { old.widen(joined) } else { joined };
            return true;
        }
        self.state.insert(v, (new, 0));
        true
    }

    /// What the write of `v` to `reg` by `inst` (instruction `i` of block `b`) holds.
    fn write(&self, b: usize, i: usize, inst: &Inst, reg: Reg, v: Value) -> Option<Range> {
        if self.sectioned.contains(&(b, i)) || self.is_mask(v) {
            return Some(Range::TOP);
        }
        let new = self.transfer(inst, v)?;
        let guarded = self.guards.get(b).and_then(|g| g.get(i)).is_none_or(Option::is_some);
        if guarded && matches!(reg, Reg::V(_)) {
            // Lanes outside EXEC keep the old value, or +0 where the emitter cannot build it.
            let old = match inst.read(reg) {
                Some(o) => self.get(o)?,
                None => Range::TOP,
            };
            return Some(new.join(old).join(Range::of_bits(0)).norm());
        }
        Some(new)
    }

    /// Source `k` of `inst`, after its modifiers; `None` while its value is bottom.
    fn operand(&self, inst: &Inst, src: &[Operand], k: usize) -> Option<Range> {
        let Some(op) = src.get(k) else { return Some(Range::TOP) };
        let r = match Range::of_constant(op) {
            Some(r) => r,
            None => match operand_reg(op) {
                Some(Reg::S(126 | 127)) => Range::TOP,
                Some(reg) => match inst.read(reg) {
                    Some(x) => self.get(x)?,
                    None => Range::TOP,
                },
                None => Range::TOP,
            },
        };
        Some(match &inst.fields {
            Fields::Valu(valu) if k < 8 => r.with_modifiers(valu.abs >> k & 1 != 0, valu.neg >> k & 1 != 0),
            _ => r,
        })
    }

    /// The accumulator of `v_mac_f32`, `v_fmac_f32` or `v_mac_legacy_f32`: the destination's old
    /// value, with the modifiers of source 2.
    fn accumulator(&self, inst: &Inst) -> Option<Range> {
        let Fields::Valu(valu) = &inst.fields else { return Some(Range::TOP) };
        let Some(Operand::Vector { reg, .. }) = valu.dst else { return Some(Range::TOP) };
        let r = match inst.read(Reg::V(reg)) {
            Some(x) => self.get(x)?,
            None => Range::TOP,
        };
        Some(r.with_modifiers(valu.abs >> 2 & 1 != 0, valu.neg >> 2 & 1 != 0))
    }

    /// What `inst` makes of `v`, one of its writes (its float VGPR result only, as
    /// [`super::Defs::num_of_inst`]).
    fn transfer(&self, inst: &Inst, v: Value) -> Option<Range> {
        let name = inst.name();
        let (src, clamp): (&[Operand], bool) = match &inst.fields {
            Fields::Sop { src, .. } if name == "s_mov_b32" => (src.as_slice(), false),
            Fields::Valu(valu) if valu.dpp.is_none() && valu.sdwa.is_none() => {
                let primary = matches!(valu.dst, Some(Operand::Vector { reg, .. }) if inst.write(Reg::V(reg)) == Some(v));
                if !primary {
                    return Some(Range::TOP);
                }
                if valu.clamp {
                    // Saturated after any output modifier (a NaN made +0). A converted integer
                    // is +0 or 1.
                    let float = (name.ends_with("_f32") && !name.contains("cvt") && !name.contains("mix") && !name.starts_with("v_cmp"))
                        || name == "v_mov_b32";
                    if CONVERTED.contains(&name) {
                        return Some(Range::new(0.0, 1.0));
                    }
                    if !float {
                        return Some(Range::TOP);
                    }
                    if valu.omod != 0 {
                        return Some(saturate(Range::TOP));
                    }
                } else if valu.omod != 0 {
                    return Some(Range::TOP);
                }
                (valu.src.as_slice(), valu.clamp)
            }
            _ => return Some(Range::TOP),
        };
        let op = |k: usize| self.operand(inst, src, k);
        let r = match name {
            "s_mov_b32" | "v_mov_b32" => op(0)?,
            "v_cndmask_b32" => op(0)?.join(op(1)?),
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => Range::new(0.0, 255.0),
            "v_cvt_f32_u32" => Range::new(0.0, 4_294_967_296.0),
            "v_cvt_f32_i32" => Range::new(-2_147_483_648.0, 2_147_483_648.0),
            "v_add_f32" => add(op(0)?, op(1)?),
            "v_sub_f32" => add(op(0)?, op(1)?.negated()),
            "v_subrev_f32" => add(op(1)?, op(0)?.negated()),
            "v_mul_f32" => mul(op(0)?, op(1)?, false),
            "v_mul_legacy_f32" => mul(op(0)?, op(1)?, true),
            "v_fma_f32" | "v_mad_f32" => fma(op(0)?, op(1)?, op(2)?),
            "v_fmac_f32" | "v_mac_f32" => fma(op(0)?, op(1)?, self.accumulator(inst)?),
            "v_mad_legacy_f32" => legacy_fma(op(0)?, op(1)?, op(2)?),
            "v_mac_legacy_f32" => legacy_fma(op(0)?, op(1)?, self.accumulator(inst)?),
            "v_max_f32" | "v_min_f32" => max_min(name == "v_max_f32", op(0)?, op(1)?),
            "v_max3_f32" | "v_min3_f32" => {
                let max = name == "v_max3_f32";
                max_min(max, max_min(max, op(0)?, op(1)?), op(2)?)
            }
            "v_med3_f32" => med3(op(0)?, op(1)?, op(2)?),
            "v_exp_f32" => exp2(op(0)?),
            "v_rcp_f32" | "v_rcp_iflag_f32" => rcp(op(0)?),
            "v_rsq_f32" => rsq(op(0)?),
            "v_sqrt_f32" => sqrt(op(0)?),
            "v_floor_f32" => rounded(op(0)?, f32::floor),
            "v_ceil_f32" => rounded(op(0)?, f32::ceil),
            "v_trunc_f32" => rounded(op(0)?, f32::trunc),
            "v_rndne_f32" => rounded(op(0)?, f32::round_ties_even),
            _ => Range::TOP,
        };
        Some(if clamp { saturate(r) } else { r })
    }
}
