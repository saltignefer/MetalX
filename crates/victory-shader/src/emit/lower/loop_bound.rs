//! Static trip-bound proofs for pixel shader loops (`VICTORY_SHADER_PS_OPT_V1`, Part 3A).
//!
//! Before [`super::Lower`] injects a per-loop iteration counter `phi` and a
//! `diet_budget_alloca` load/add/store + abort diamond on a pixel loop header, this module
//! proves whether the loop strictly terminates within `limit` iterations (`<= 128` under the
//! default pixel `LOOP_LIMIT`) on every execution path:
//!
//! - **Case 1 (Bit-clearing loop):** a 32-bit (`<= 32` trips) or 64-bit (`<= 64` trips)
//!   induction mask `m` updated unconditionally by `m & (m - 1)`, `m ^ (1 << firstbitlow(m))`,
//!   `m & ~(1 << firstbitlow(m))`, or `m >> k` (`k >= 1`), exiting when `m_next == 0` (or
//!   equivalently `m == (1 << firstbitlow(m))`), with no other mutation or reset of `m`.
//! - **Case 2 (Monotone induction variable):** `i = phi(init, i + k)` (constant `1 <= k <= 128`)
//!   with non-wrapping unsigned/non-negative signed exit `i < B` / `i <= B` (where `B <= limit`
//!   or `B = init + delta` with `ceil(max(delta) / k) <= limit`, or constant `i != C` hitting
//!   `C` exactly), or decreasing `i = phi(init, i - k)` exiting at `0` within `limit` trips.
//!
//! **Soundness invariants:**
//! - Single-entry natural loop (`h` dominates every block in `L(h)`).
//! - Processed inner-to-outer: a loop header `h` is elided ONLY when every inner loop header
//!   inside `L(h)` is ALSO proven bounded, so no unprovable nested loop can ever rely on `h`'s
//!   budget decrement.
//! - Every vector instruction in the induction update or copy chain MUST be unguarded
//!   (`st.guards[b][i].is_none()`) with no SDWA/DPP/clamp/neg/abs/opsel/omod modifiers.
//! - Every back-edge into `h` must advance the same induction variable monotonically (no early
//!   back-edge resetting the induction variable), and its forced branch condition must imply
//!   the bounded continuation predicate.

use crate::fxhash::{FxHashMap, FxHashSet};

use crate::gfx10::{Fields, Operand, Valu};
use crate::ir::{Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// Pixel shader-wide back-edge budget in [`super::Lower::count_iteration`] (`1 << 10`).
const PIXEL_BACK_EDGE_BUDGET: u32 = 1 << 10;

/// Returns the set of pixel loop headers in `headers` that are statically proven to terminate
/// within `max_limit` iterations (and whose cumulative nested trip bound fits within
/// [`PIXEL_BACK_EDGE_BUDGET`], with no unprovable nested loops).
pub(super) fn proven_bounded_headers(
    p: &Program,
    st: &Structured,
    rpo: &[usize],
    reachable: &[bool],
    headers: &[usize],
    max_limit: u32,
) -> FxHashSet<usize> {
    if headers.is_empty() || max_limit == 0 {
        return FxHashSet::default();
    }
    let ctx = Ctx::new(p, st, rpo, reachable, max_limit);
    // Compute natural loop body for each header and sort inner-to-outer (smallest body first).
    let mut loops: Vec<(usize, Vec<bool>, usize)> = headers
        .iter()
        .map(|&h| {
            let in_loop = super::super::exact_loop::loop_blocks(p, h, |l| {
                reachable[l] && rpo[l] >= rpo[h]
            });
            let size = in_loop.iter().filter(|&&b| b).count();
            (h, in_loop, size)
        })
        .collect();
    loops.sort_by_key(|&(h, _, size)| (size, std::cmp::Reverse(rpo[h])));

    let header_set: FxHashSet<usize> = headers.iter().copied().collect();
    let loop_bodies: FxHashMap<usize, Vec<bool>> =
        loops.iter().map(|(h, body, _)| (*h, body.clone())).collect();
    let mut proven: FxHashMap<usize, u32> = FxHashMap::default();
    for (h, in_loop, _) in loops {
        crate::budget::tick();
        if let Some(cum_trips) = ctx.prove_header(h, &in_loop, &header_set, &loop_bodies, &proven) {
            proven.insert(h, cum_trips);
        }
    }
    proven.into_keys().collect()
}

struct Ctx<'a> {
    p: &'a Program,
    st: &'a Structured,
    rpo: &'a [usize],
    reachable: &'a [bool],
    max_limit: u32,
    def_inst: FxHashMap<Value, (usize, usize)>,
    def_phi: FxHashMap<Value, (usize, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

impl CmpOp {
    fn flip(self) -> Self {
        match self {
            CmpOp::Eq => CmpOp::Eq,
            CmpOp::Ne => CmpOp::Ne,
            CmpOp::Ult => CmpOp::Ugt,
            CmpOp::Ule => CmpOp::Uge,
            CmpOp::Ugt => CmpOp::Ult,
            CmpOp::Uge => CmpOp::Ule,
            CmpOp::Slt => CmpOp::Sgt,
            CmpOp::Sle => CmpOp::Sge,
            CmpOp::Sgt => CmpOp::Slt,
            CmpOp::Sge => CmpOp::Sle,
        }
    }

    fn invert(self) -> Self {
        match self {
            CmpOp::Eq => CmpOp::Ne,
            CmpOp::Ne => CmpOp::Eq,
            CmpOp::Ult => CmpOp::Uge,
            CmpOp::Ule => CmpOp::Ugt,
            CmpOp::Ugt => CmpOp::Ule,
            CmpOp::Uge => CmpOp::Ult,
            CmpOp::Slt => CmpOp::Sge,
            CmpOp::Sle => CmpOp::Sgt,
            CmpOp::Sgt => CmpOp::Sle,
            CmpOp::Sge => CmpOp::Slt,
        }
    }
}

/// An operand value in an RDNA2 instruction: either a 32-bit constant or an SSA `Value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    Const(u32),
    Val(Value),
    /// Unsigned byte extract (`0..=255`) from an SDWA operand.
    UByte,
}

#[derive(Clone, Copy, Debug)]
struct Cmp {
    op: CmpOp,
    lhs: Src,
    rhs: Src,
}

#[derive(Clone, Copy, Debug)]
enum Cmp64 {
    /// 64-bit pair `(lo, hi) != 0`.
    NeZero(Value, Value),
    /// 64-bit pair `(a_lo, a_hi) != (b_lo, b_hi)`.
    NePair((Value, Value), (Value, Value)),
}

#[derive(Clone, Copy, Debug)]
enum CondKind {
    /// Condition holds on the back-edge (after loop body / latch).
    PostTest,
    /// Condition holds on the header's entry into the loop body (before step).
    PreTest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BitClearKind {
    /// Popcount-decreasing (`m & (m - 1)`, `m ^ (1 << ff1(m))`, `m & ~(1 << ff1(m))`).
    Pop,
    /// Bit-length-decreasing (`m >> k` with `1 <= k <= 31`).
    Shift,
}

#[derive(Clone, Copy, Debug)]
struct IncEdgeBound {
    k: u32,
    signed: bool,
    b_hi: u32,
    inclusive: bool,
    extra: u32,
}

#[derive(Clone, Copy, Debug)]
struct DecEdgeBound {
    k: u32,
    inclusive: bool,
    extra: u32,
}

impl<'a> Ctx<'a> {
    fn new(
        p: &'a Program,
        st: &'a Structured,
        rpo: &'a [usize],
        reachable: &'a [bool],
        max_limit: u32,
    ) -> Self {
        let mut def_inst = FxHashMap::default();
        let mut def_phi = FxHashMap::default();
        for (b, blk) in p.blocks.iter().enumerate() {
            if !reachable[b] {
                continue;
            }
            for (pi, phi) in blk.phis.iter().enumerate() {
                def_phi.insert(phi.value, (b, pi));
            }
            for (ii, inst) in blk.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    def_inst.insert(v, (b, ii));
                }
            }
        }
        Self {
            p,
            st,
            rpo,
            reachable,
            max_limit,
            def_inst,
            def_phi,
        }
    }

    fn is_unguarded(&self, b: usize, i: usize) -> bool {
        self.st.guards[b][i].is_none()
    }

    fn is_plain_valu(v: &Valu) -> bool {
        v.neg == 0
            && v.abs == 0
            && v.neg_hi == 0
            && v.opsel == 0
            && !v.clamp
            && v.omod == 0
            && v.sdwa.is_none()
            && v.dpp.is_none()
    }

    fn decode_inline_const(op: Operand) -> Option<u32> {
        match op {
            Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
            Operand::Const(c @ 193..=208) => Some((-(i32::from(c - 192))) as u32),
            Operand::Literal(lit) => Some(lit),
            _ => None,
        }
    }

    fn read_operand(&self, inst: &Inst, op: Operand) -> Option<Src> {
        if let Some(c) = Self::decode_inline_const(op) {
            return Some(Src::Const(c));
        }
        match op {
            Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)).map(Src::Val),
            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)).map(Src::Val),
            _ => None,
        }
    }

    fn read_pair(&self, inst: &Inst, op: Operand) -> Option<(Value, Value)> {
        match op {
            Operand::Scalar { code, dwords: 2 } => {
                Some((inst.read(Reg::S(code))?, inst.read(Reg::S(code + 1))?))
            }
            _ => None,
        }
    }

    fn is_defined_in_loop(&self, v: Value, in_loop: &[bool]) -> bool {
        if let Some(&(b, _)) = self.def_inst.get(&v) {
            return in_loop[b];
        }
        if let Some(&(b, _)) = self.def_phi.get(&v) {
            return in_loop[b];
        }
        false
    }

    /// Strips pure unguarded copies (`s_mov_b32`, `s_movk_i32`, plain unguarded `v_mov_b32`)
    /// to resolve constants or the underlying SSA `Value`.
    fn peel(&self, mut v: Value, depth: u8) -> Src {
        for _ in 0..depth {
            let Some(&(b, i)) = self.def_inst.get(&v) else {
                return Src::Val(v);
            };
            let inst = &self.p.blocks[b].insts[i];
            match (inst.name(), &inst.fields) {
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                    match self.read_operand(inst, src[0]) {
                        Some(Src::Const(c)) => return Src::Const(c),
                        Some(Src::Val(next)) => v = next,
                        _ => return Src::Val(v),
                    }
                }
                ("s_mov_b64", Fields::Sop { dst: Some(Operand::Scalar { code: d, dwords: 2 }), src, .. })
                    if src.len() == 1 =>
                {
                    if let Some((s_lo, s_hi)) = self.read_pair(inst, src[0]) {
                        if inst.write(Reg::S(*d)) == Some(v) {
                            v = s_lo;
                        } else if inst.write(Reg::S(*d + 1)) == Some(v) {
                            v = s_hi;
                        } else {
                            return Src::Val(v);
                        }
                    } else {
                        return Src::Val(v);
                    }
                }
                ("s_movk_i32", Fields::Sop { imm: Some(imm), .. }) => {
                    return Src::Const(i32::from(*imm as i16) as u32);
                }
                ("v_mov_b32", Fields::Valu(val))
                    if self.is_unguarded(b, i) && Self::is_plain_valu(val) && val.src.len() == 1 =>
                {
                    match self.read_operand(inst, val.src[0]) {
                        Some(Src::Const(c)) => return Src::Const(c),
                        Some(Src::Val(next)) => v = next,
                        _ => return Src::Val(v),
                    }
                }
                _ => return Src::Val(v),
            }
        }
        Src::Val(v)
    }

    fn peel_src(&self, s: Src) -> Src {
        match s {
            Src::Val(v) => self.peel(v, 6),
            other => other,
        }
    }

    /// Sound unsigned `u32` interval `[lo, hi]` for `s` (guaranteed `lo <= s <= hi` for every
    /// dynamic execution). Never narrows on potential 32-bit wraparound.
    fn range_src(&self, s: Src, depth: u8) -> (u32, u32) {
        match s {
            Src::Const(c) => (c, c),
            Src::UByte => (0, 255),
            Src::Val(v) => self.range_val(v, depth),
        }
    }

    fn range_val(&self, v: Value, depth: u8) -> (u32, u32) {
        if depth == 0 {
            return (0, u32::MAX);
        }
        let s = self.peel(v, 4);
        let Src::Val(v) = s else {
            return self.range_src(s, depth - 1);
        };
        let Some(&(b, i)) = self.def_inst.get(&v) else {
            return (0, u32::MAX);
        };
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, imm, .. } => match name {
                "s_and_b32" if src.len() == 2 => {
                    let Some(a) = self.read_operand(inst, src[0]) else { return (0, u32::MAX) };
                    let Some(c) = self.read_operand(inst, src[1]) else { return (0, u32::MAX) };
                    let (_, ha) = self.range_src(a, depth - 1);
                    let (_, hc) = self.range_src(c, depth - 1);
                    (0, ha.min(hc))
                }
                "s_lshr_b32" if src.len() == 2 => {
                    let Some(a) = self.read_operand(inst, src[0]) else { return (0, u32::MAX) };
                    let Some(Src::Const(sh)) = self.read_operand(inst, src[1]).map(|x| self.peel_src(x)) else {
                        return (0, u32::MAX);
                    };
                    let sh = sh & 31;
                    let (la, ha) = self.range_src(a, depth - 1);
                    (la >> sh, ha >> sh)
                }
                "s_bfe_u32" if src.len() == 2 => {
                    let Some(Src::Const(spec)) = self.read_operand(inst, src[1]).map(|x| self.peel_src(x)) else {
                        return (0, u32::MAX);
                    };
                    let width = (spec >> 16) & 0x7f;
                    if width == 0 {
                        (0, 0)
                    } else if width < 32 {
                        (0, (1u32 << width) - 1)
                    } else {
                        (0, u32::MAX)
                    }
                }
                "s_min_u32" if src.len() == 2 => {
                    let Some(a) = self.read_operand(inst, src[0]) else { return (0, u32::MAX) };
                    let Some(c) = self.read_operand(inst, src[1]) else { return (0, u32::MAX) };
                    let (la, ha) = self.range_src(a, depth - 1);
                    let (lc, hc) = self.range_src(c, depth - 1);
                    (la.min(lc), ha.min(hc))
                }
                "s_max_u32" if src.len() == 2 => {
                    let Some(a) = self.read_operand(inst, src[0]) else { return (0, u32::MAX) };
                    let Some(c) = self.read_operand(inst, src[1]) else { return (0, u32::MAX) };
                    let (la, ha) = self.range_src(a, depth - 1);
                    let (lc, hc) = self.range_src(c, depth - 1);
                    (la.max(lc), ha.max(hc))
                }
                "s_add_i32" | "s_add_u32" if src.len() == 2 => {
                    let Some(a) = self.read_operand(inst, src[0]) else { return (0, u32::MAX) };
                    let Some(c) = self.read_operand(inst, src[1]) else { return (0, u32::MAX) };
                    let (la, ha) = self.range_src(a, depth - 1);
                    let (lc, hc) = self.range_src(c, depth - 1);
                    if u64::from(ha) + u64::from(hc) <= u64::from(u32::MAX) {
                        (la + lc, ha + hc)
                    } else {
                        (0, u32::MAX)
                    }
                }
                "s_addk_i32" if src.len() == 1 => {
                    let Some(imm_u16) = imm else { return (0, u32::MAX) };
                    let k = i32::from(*imm_u16 as i16);
                    let Some(a) = self.read_operand(inst, src[0]) else { return (0, u32::MAX) };
                    let (la, ha) = self.range_src(a, depth - 1);
                    if k >= 0 {
                        let ku = k as u32;
                        if u64::from(ha) + u64::from(ku) <= u64::from(u32::MAX) {
                            (la + ku, ha + ku)
                        } else {
                            (0, u32::MAX)
                        }
                    } else {
                        (0, u32::MAX)
                    }
                }
                "s_mul_i32" if src.len() == 2 => {
                    let Some(a) = self.read_operand(inst, src[0]) else { return (0, u32::MAX) };
                    let Some(c) = self.read_operand(inst, src[1]) else { return (0, u32::MAX) };
                    let (la, ha) = self.range_src(a, depth - 1);
                    let (lc, hc) = self.range_src(c, depth - 1);
                    if u64::from(ha) * u64::from(hc) <= u64::from(u32::MAX) {
                        (la * lc, ha * hc)
                    } else {
                        (0, u32::MAX)
                    }
                }
                "s_lshl_b32" if src.len() == 2 => {
                    let Some(a) = self.read_operand(inst, src[0]) else { return (0, u32::MAX) };
                    let Some(Src::Const(sh)) = self.read_operand(inst, src[1]).map(|x| self.peel_src(x)) else {
                        return (0, u32::MAX);
                    };
                    let sh = sh & 31;
                    let (la, ha) = self.range_src(a, depth - 1);
                    if (u64::from(ha) << sh) <= u64::from(u32::MAX) {
                        (la << sh, ha << sh)
                    } else {
                        (0, u32::MAX)
                    }
                }
                "s_cselect_b32" if src.len() == 2 => {
                    let Some(a) = self.read_operand(inst, src[0]) else { return (0, u32::MAX) };
                    let Some(c) = self.read_operand(inst, src[1]) else { return (0, u32::MAX) };
                    let (la, ha) = self.range_src(a, depth - 1);
                    let (lc, hc) = self.range_src(c, depth - 1);
                    (la.min(lc), ha.max(hc))
                }
                _ => (0, u32::MAX),
            },
            Fields::Valu(val) if Self::is_plain_valu(val) => {
                // `v_readfirstlane_b32` reads one active lane's value, so it lies in the same range.
                if name == "v_readfirstlane_b32" && val.src.len() == 1 {
                    return self
                        .read_operand(inst, val.src[0])
                        .map_or((0, u32::MAX), |a| self.range_src(a, depth - 1));
                }
                if !self.is_unguarded(b, i) {
                    return (0, u32::MAX);
                }
                match name {
                    "v_and_b32" if val.src.len() == 2 => {
                        let Some(a) = self.read_operand(inst, val.src[0]) else { return (0, u32::MAX) };
                        let Some(c) = self.read_operand(inst, val.src[1]) else { return (0, u32::MAX) };
                        let (_, ha) = self.range_src(a, depth - 1);
                        let (_, hc) = self.range_src(c, depth - 1);
                        (0, ha.min(hc))
                    }
                    "v_lshrrev_b32" if val.src.len() == 2 => {
                        let Some(Src::Const(sh)) = self.read_operand(inst, val.src[0]).map(|x| self.peel_src(x)) else {
                            return (0, u32::MAX);
                        };
                        let Some(a) = self.read_operand(inst, val.src[1]) else { return (0, u32::MAX) };
                        let sh = sh & 31;
                        let (la, ha) = self.range_src(a, depth - 1);
                        (la >> sh, ha >> sh)
                    }
                    "v_bfe_u32" if val.src.len() == 3 => {
                        let Some(Src::Const(w)) = self.read_operand(inst, val.src[2]).map(|x| self.peel_src(x)) else {
                            return (0, u32::MAX);
                        };
                        let width = w & 31;
                        if width == 0 {
                            (0, 0)
                        } else {
                            (0, (1u32 << width) - 1)
                        }
                    }
                    "v_min_u32" if val.src.len() == 2 => {
                        let Some(a) = self.read_operand(inst, val.src[0]) else { return (0, u32::MAX) };
                        let Some(c) = self.read_operand(inst, val.src[1]) else { return (0, u32::MAX) };
                        let (la, ha) = self.range_src(a, depth - 1);
                        let (lc, hc) = self.range_src(c, depth - 1);
                        (la.min(lc), ha.min(hc))
                    }
                    "v_max_u32" if val.src.len() == 2 => {
                        let Some(a) = self.read_operand(inst, val.src[0]) else { return (0, u32::MAX) };
                        let Some(c) = self.read_operand(inst, val.src[1]) else { return (0, u32::MAX) };
                        let (la, ha) = self.range_src(a, depth - 1);
                        let (lc, hc) = self.range_src(c, depth - 1);
                        (la.max(lc), ha.max(hc))
                    }
                    "v_add_nc_u32" if val.src.len() == 2 => {
                        let Some(a) = self.read_operand(inst, val.src[0]) else { return (0, u32::MAX) };
                        let Some(c) = self.read_operand(inst, val.src[1]) else { return (0, u32::MAX) };
                        let (la, ha) = self.range_src(a, depth - 1);
                        let (lc, hc) = self.range_src(c, depth - 1);
                        if u64::from(ha) + u64::from(hc) <= u64::from(u32::MAX) {
                            (la + lc, ha + hc)
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    "v_mul_u32_u24" if val.src.len() == 2 => {
                        let Some(a) = self.read_operand(inst, val.src[0]) else { return (0, u32::MAX) };
                        let Some(c) = self.read_operand(inst, val.src[1]) else { return (0, u32::MAX) };
                        let (la, ha) = self.range_src(a, depth - 1);
                        let (lc, hc) = self.range_src(c, depth - 1);
                        let (la, ha) = if ha <= 0x00ff_ffff { (la, ha) } else { (0, 0x00ff_ffff) };
                        let (lc, hc) = if hc <= 0x00ff_ffff { (lc, hc) } else { (0, 0x00ff_ffff) };
                        if u64::from(ha) * u64::from(hc) <= u64::from(u32::MAX) {
                            (la * lc, ha * hc)
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    "v_mul_lo_u32" if val.src.len() == 2 => {
                        let Some(a) = self.read_operand(inst, val.src[0]) else { return (0, u32::MAX) };
                        let Some(c) = self.read_operand(inst, val.src[1]) else { return (0, u32::MAX) };
                        let (la, ha) = self.range_src(a, depth - 1);
                        let (lc, hc) = self.range_src(c, depth - 1);
                        if u64::from(ha) * u64::from(hc) <= u64::from(u32::MAX) {
                            (la * lc, ha * hc)
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    "v_lshlrev_b32" if val.src.len() == 2 => {
                        let Some(Src::Const(sh)) = self.read_operand(inst, val.src[0]).map(|x| self.peel_src(x)) else {
                            return (0, u32::MAX);
                        };
                        let Some(a) = self.read_operand(inst, val.src[1]) else { return (0, u32::MAX) };
                        let sh = sh & 31;
                        let (la, ha) = self.range_src(a, depth - 1);
                        if (u64::from(ha) << sh) <= u64::from(u32::MAX) {
                            (la << sh, ha << sh)
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    "v_cndmask_b32" if val.src.len() >= 2 => {
                        let Some(a) = self.read_operand(inst, val.src[0]) else { return (0, u32::MAX) };
                        let Some(c) = self.read_operand(inst, val.src[1]) else { return (0, u32::MAX) };
                        let (la, ha) = self.range_src(a, depth - 1);
                        let (lc, hc) = self.range_src(c, depth - 1);
                        (la.min(lc), ha.max(hc))
                    }
                    _ => (0, u32::MAX),
                }
            }
            _ => (0, u32::MAX),
        }
    }

    /// Collects all `(Atom, bool)` literals that MUST hold whenever `(b == holds)` is true.
    fn forced_atoms(&self, mut b: Bool, holds: bool) -> Vec<(Atom, bool)> {
        let mut out = Vec::new();
        let target_dead = if holds { Bool::FALSE } else { Bool::TRUE };
        let mut steps = 0usize;
        while let Some((atom, low, high)) = self.st.bools.node(b) {
            steps += 1;
            if steps > 64 {
                break;
            }
            if low == target_dead {
                out.push((atom, true));
                b = high;
            } else if high == target_dead {
                out.push((atom, false));
                b = low;
            } else {
                break;
            }
        }
        out
    }

    /// Decodes a forced `(Atom, want)` into a 32-bit comparison or 64-bit zero/equality test.
    fn decode_atom(&self, atom: Atom, want: bool) -> (Option<Cmp>, Option<Cmp64>) {
        let v = match atom {
            Atom::Uniform(v) | Atom::Lane(v) => v,
            _ => return (None, None),
        };
        let Some(&(b, i)) = self.def_inst.get(&v) else {
            return (None, None);
        };
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } => {
                // Direct 32-bit scalar comparisons setting SCC.
                let cmp_op = match name {
                    "s_cmp_eq_u32" | "s_cmp_eq_i32" => Some(CmpOp::Eq),
                    "s_cmp_lg_u32" | "s_cmp_lg_i32" => Some(CmpOp::Ne),
                    "s_cmp_lt_u32" => Some(CmpOp::Ult),
                    "s_cmp_le_u32" => Some(CmpOp::Ule),
                    "s_cmp_gt_u32" => Some(CmpOp::Ugt),
                    "s_cmp_ge_u32" => Some(CmpOp::Uge),
                    "s_cmp_lt_i32" => Some(CmpOp::Slt),
                    "s_cmp_le_i32" => Some(CmpOp::Sle),
                    "s_cmp_gt_i32" => Some(CmpOp::Sgt),
                    "s_cmp_ge_i32" => Some(CmpOp::Sge),
                    _ => None,
                };
                if let Some(op) = cmp_op
                    && src.len() == 2
                    && inst.write(Reg::Scc) == Some(v)
                {
                    let op = if want { op } else { op.invert() };
                    if let (Some(lhs), Some(rhs)) = (self.read_operand(inst, src[0]), self.read_operand(inst, src[1])) {
                        return (Some(Cmp { op, lhs, rhs }), None);
                    }
                }
                // `s_cmpk_*` compares dst/src[0] against sign-extended 16-bit imm.
                let cmpk_op = match name {
                    "s_cmpk_eq_u32" | "s_cmpk_eq_i32" => Some(CmpOp::Eq),
                    "s_cmpk_lg_u32" | "s_cmpk_lg_i32" => Some(CmpOp::Ne),
                    "s_cmpk_lt_u32" => Some(CmpOp::Ult),
                    "s_cmpk_le_u32" => Some(CmpOp::Ule),
                    "s_cmpk_gt_u32" => Some(CmpOp::Ugt),
                    "s_cmpk_ge_u32" => Some(CmpOp::Uge),
                    "s_cmpk_lt_i32" => Some(CmpOp::Slt),
                    "s_cmpk_le_i32" => Some(CmpOp::Sle),
                    "s_cmpk_gt_i32" => Some(CmpOp::Sgt),
                    "s_cmpk_ge_i32" => Some(CmpOp::Sge),
                    _ => None,
                };
                if let Some(op) = cmpk_op
                    && let Fields::Sop { imm: Some(imm), .. } = inst.fields
                    && src.len() == 1
                    && inst.write(Reg::Scc) == Some(v)
                {
                    let op = if want { op } else { op.invert() };
                    let imm_val = if name.ends_with("_u32") {
                        u32::from(imm)
                    } else {
                        i32::from(imm as i16) as u32
                    };
                    if let Some(lhs) = self.read_operand(inst, src[0]) {
                        return (Some(Cmp { op, lhs, rhs: Src::Const(imm_val) }), None);
                    }
                }
                // 32-bit bitwise/shift ops set SCC = (result != 0).
                if matches!(
                    name,
                    "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_lshr_b32"
                ) && inst.write(Reg::Scc) == Some(v)
                {
                    let res = inst.writes.iter().find(|(r, _)| matches!(r, Reg::S(_))).map(|&(_, rv)| rv);
                    if let Some(rv) = res {
                        let op = if want { CmpOp::Ne } else { CmpOp::Eq };
                        return (Some(Cmp { op, lhs: Src::Val(rv), rhs: Src::Const(0) }), None);
                    }
                }
                // 64-bit bitwise ops set SCC = (result64 != 0).
                if matches!(name, "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64")
                    && inst.write(Reg::Scc) == Some(v)
                    && want
                    && let Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 2 }), .. } =
                        inst.fields
                    && let (Some(lo), Some(hi)) =
                        (inst.write(Reg::S(code)), inst.write(Reg::S(code + 1)))
                {
                    return (None, Some(Cmp64::NeZero(lo, hi)));
                }
                // 64-bit equality compare `s_cmp_eq_u64` / `s_cmp_lg_u64`.
                if matches!(name, "s_cmp_eq_u64" | "s_cmp_lg_u64")
                    && src.len() == 2
                    && inst.write(Reg::Scc) == Some(v)
                {
                    let is_ne = (name == "s_cmp_lg_u64") == want;
                    if is_ne {
                        if let (Some(a), Some(b_pair)) =
                            (self.read_pair(inst, src[0]), self.read_pair(inst, src[1]))
                        {
                            return (None, Some(Cmp64::NePair(a, b_pair)));
                        }
                        if let (Some(a), Some(0)) =
                            (self.read_pair(inst, src[0]), Self::decode_inline_const(src[1]))
                        {
                            return (None, Some(Cmp64::NeZero(a.0, a.1)));
                        }
                        if let (Some(0), Some(b_pair)) =
                            (Self::decode_inline_const(src[0]), self.read_pair(inst, src[1]))
                        {
                            return (None, Some(Cmp64::NeZero(b_pair.0, b_pair.1)));
                        }
                    }
                }
            }
            Fields::Valu(val)
                if val.neg == 0
                    && val.abs == 0
                    && val.neg_hi == 0
                    && val.opsel == 0
                    && !val.clamp
                    && val.omod == 0
                    && val.dpp.is_none()
                    && val.src.len() == 2 =>
            {
                let base_op = match name {
                    "v_cmp_eq_u32" | "v_cmpx_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_i32" => {
                        Some(CmpOp::Eq)
                    }
                    "v_cmp_ne_u32" | "v_cmpx_ne_u32" | "v_cmp_ne_i32" | "v_cmpx_ne_i32" => {
                        Some(CmpOp::Ne)
                    }
                    "v_cmp_lt_u32" | "v_cmpx_lt_u32" => Some(CmpOp::Ult),
                    "v_cmp_le_u32" | "v_cmpx_le_u32" => Some(CmpOp::Ule),
                    "v_cmp_gt_u32" | "v_cmpx_gt_u32" => Some(CmpOp::Ugt),
                    "v_cmp_ge_u32" | "v_cmpx_ge_u32" => Some(CmpOp::Uge),
                    "v_cmp_lt_i32" | "v_cmpx_lt_i32" => Some(CmpOp::Slt),
                    "v_cmp_le_i32" | "v_cmpx_le_i32" => Some(CmpOp::Sle),
                    "v_cmp_gt_i32" | "v_cmpx_gt_i32" => Some(CmpOp::Sgt),
                    "v_cmp_ge_i32" | "v_cmpx_ge_i32" => Some(CmpOp::Sge),
                    _ => None,
                };
                if let Some(op) = base_op {
                    let read_cmp_src = |idx: usize| -> Option<Src> {
                        if let Some(sdwa) = val.sdwa {
                            let sel = sdwa.src_sel[idx];
                            if sel == 6 {
                                self.read_operand(inst, val.src[idx])
                            } else if sel <= 3 && (sdwa.sext & (1 << idx)) == 0 {
                                Some(Src::UByte)
                            } else {
                                None
                            }
                        } else {
                            self.read_operand(inst, val.src[idx])
                        }
                    };
                    if let (Some(lhs), Some(rhs)) = (read_cmp_src(0), read_cmp_src(1)) {
                        let op = if want { op } else { op.invert() };
                        return (Some(Cmp { op, lhs, rhs }), None);
                    }
                }
            }
            _ => {}
        }
        (None, None)
    }

    fn prove_header(
        &self,
        h: usize,
        in_loop: &[bool],
        all_headers: &FxHashSet<usize>,
        loop_bodies: &FxHashMap<usize, Vec<bool>>,
        proven: &FxHashMap<usize, u32>,
    ) -> Option<u32> {
        // 1. Single-entry natural loop: every predecessor of a body block b != h must lie in L(h).
        for (b, &inside) in in_loop.iter().enumerate() {
            if !inside || b == h {
                continue;
            }
            for &q in &self.p.blocks[b].preds {
                if self.reachable[q] && !in_loop[q] {
                    return None;
                }
            }
        }
        // 2. Strict nested-loop soundness: every inner loop header inside L(h) must ALREADY be
        //    proven bounded so no unprovable inner loop relies on h's budget decrement.
        //    Accumulate cumulative trip bounds of direct child loops to enforce the shader-wide
        //    pixel `back_edge_budget = 1024`.
        let mut inner_headers = Vec::new();
        for &h2 in all_headers {
            if h2 != h && in_loop[h2] {
                if !proven.contains_key(&h2) {
                    return None;
                }
                inner_headers.push(h2);
            }
        }
        let mut child_trips_sum = 0u32;
        for &h2 in &inner_headers {
            let is_direct_child = !inner_headers
                .iter()
                .any(|&h3| h3 != h2 && loop_bodies[&h3][h2]);
            if is_direct_child {
                child_trips_sum = child_trips_sum.saturating_add(proven[&h2]);
            }
        }
        let within_budget = |local_trips: u32| -> Option<u32> {
            let cum = local_trips
                .max(1)
                .saturating_mul(1u32.saturating_add(child_trips_sum));
            (cum <= PIXEL_BACK_EDGE_BUDGET).then_some(cum)
        };
        // 3. Partition reachable predecessors of h into forward entries and back-edges.
        let mut entry_indices = Vec::new();
        let mut back_edges: Vec<(usize, usize)> = Vec::new(); // (pred_idx_in_h_preds, pred_block)
        for (idx, &q) in self.p.blocks[h].preds.iter().enumerate() {
            if !self.reachable[q] {
                continue;
            }
            if self.rpo[h] <= self.rpo[q] {
                if !in_loop[q] {
                    return None;
                }
                back_edges.push((idx, q));
            } else {
                if in_loop[q] {
                    return None;
                }
                entry_indices.push(idx);
            }
        }
        if entry_indices.is_empty() || back_edges.is_empty() {
            return None;
        }
        // 4. Extract continuation condition for every back-edge.
        let mut live_back_edges: Vec<(usize, usize, Bool, bool, CondKind)> = Vec::new();
        for &(pred_idx, q) in &back_edges {
            let (when, holds, kind) = self.back_edge_condition(h, q, in_loop)?;
            // Statically dead back-edge (0 iterations).
            if (when == Bool::FALSE && holds) || (when == Bool::TRUE && !holds) {
                continue;
            }
            live_back_edges.push((pred_idx, q, when, holds, kind));
        }
        if live_back_edges.is_empty() {
            // Every back-edge is statically dead (0 back-edges, 1 header pass).
            return within_budget(1);
        }
        // Keep the tightest proven local trip bound across all induction phis at `h` so enclosing
        // outer loops see the most accurate nested trip product.
        let mut best_local: Option<u32> = None;
        // Try 32-bit induction variable phis at h.
        for phi in &self.p.blocks[h].phis {
            if !matches!(phi.reg, Reg::S(_) | Reg::V(_)) {
                continue;
            }
            if let Some(trips) = self.prove_phi_32(h, phi, &entry_indices, &live_back_edges, in_loop) {
                best_local = Some(best_local.map_or(trips, |cur| cur.min(trips)));
            }
        }
        // Try 64-bit SGPR pair bit-clearing loops at h (Case 1d).
        if self.max_limit >= 64 {
            for (i, phi_lo) in self.p.blocks[h].phis.iter().enumerate() {
                let Reg::S(r) = phi_lo.reg else { continue };
                let Some(phi_hi) = self.p.blocks[h]
                    .phis
                    .iter()
                    .enumerate()
                    .find(|&(j, p)| j != i && p.reg == Reg::S(r + 1))
                    .map(|(_, p)| p)
                else {
                    continue;
                };
                if let Some(trips) =
                    self.prove_phi_64_bitclear(phi_lo, phi_hi, &entry_indices, &live_back_edges, in_loop)
                {
                    best_local = Some(best_local.map_or(trips, |cur| cur.min(trips)));
                }
            }
        }
        best_local.and_then(within_budget)
    }

    /// Finds the branch condition `(when, holds, CondKind)` that must hold for back-edge `q -> h`.
    fn back_edge_condition(
        &self,
        h: usize,
        q: usize,
        in_loop: &[bool],
    ) -> Option<(Bool, bool, CondKind)> {
        // Case I: Direct branching latch `q -> (h, outside)`.
        if let LaneExit::Branch { taken, not_taken, .. } = self.st.exits[q]
            && ((taken == h && !in_loop[not_taken]) || (not_taken == h && !in_loop[taken]))
        {
            let (when, holds) = self.st.edge_condition(q, h)?;
            return Some((when, holds, CondKind::PostTest));
        }
        // Case II: 1-hop latch trampoline `branch_blk -> (q, outside)`, `q -> Jump(h)`.
        if let LaneExit::Jump(t) = self.st.exits[q]
            && t == h
        {
            let q_preds: Vec<usize> = self.p.blocks[q]
                .preds
                .iter()
                .copied()
                .filter(|&p| self.reachable[p])
                .collect();
            if let [p_blk] = q_preds[..]
                && p_blk != h
                && in_loop[p_blk]
                && let LaneExit::Branch { taken, not_taken, .. } = self.st.exits[p_blk]
                && ((taken == q && !in_loop[not_taken]) || (not_taken == q && !in_loop[taken]))
            {
                let (when, holds) = self.st.edge_condition(p_blk, q)?;
                return Some((when, holds, CondKind::PostTest));
            }
            // Case III: Header pre-test `h -> (body, outside)` with unconditional latch `q -> Jump(h)`.
            if let LaneExit::Branch { taken, not_taken, .. } = self.st.exits[h] {
                if in_loop[taken] && !in_loop[not_taken] {
                    let (when, holds) = self.st.edge_condition(h, taken)?;
                    return Some((when, holds, CondKind::PreTest));
                }
                if in_loop[not_taken] && !in_loop[taken] {
                    let (when, holds) = self.st.edge_condition(h, not_taken)?;
                    return Some((when, holds, CondKind::PreTest));
                }
            }
        }
        None
    }

    fn prove_phi_32(
        &self,
        h: usize,
        phi: &crate::ir::Phi,
        entry_indices: &[usize],
        live_back_edges: &[(usize, usize, Bool, bool, CondKind)],
        in_loop: &[bool],
    ) -> Option<u32> {
        // Compute init range and optional common peeled init value across all entry edges.
        let mut init_lo = u32::MAX;
        let mut init_hi = 0u32;
        let mut common_init: Option<Src> = None;
        let mut init_consistent = true;
        for &ei in entry_indices {
            let ev = phi.args[ei];
            if self.is_defined_in_loop(ev, in_loop) {
                return None;
            }
            let peeled = self.peel(ev, 6);
            let (lo, hi) = self.range_src(peeled, 8);
            init_lo = init_lo.min(lo);
            init_hi = init_hi.max(hi);
            match common_init {
                None => common_init = Some(peeled),
                Some(prev) if prev == peeled => {}
                Some(_) => init_consistent = false,
            }
        }
        let common_init = if init_consistent { common_init } else { None };
        let iv = phi.value;

        // Every live back-edge must prove the SAME strictly-decreasing measure on `phi` with no
        // reset (never mixing popcount-decreasing bit-clearing with shift-decreasing bit-clearing,
        // and bounding multi-backedge Inc/Dec globally across all edges).
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Mode {
            BitPop,
            BitShift,
            Inc,
            Dec,
        }
        let mut agreed_mode: Option<Mode> = None;
        let mut bitclear_trips = 0u32;
        let mut inc_edges: Vec<IncEdgeBound> = Vec::new();
        let mut dec_edges: Vec<DecEdgeBound> = Vec::new();
        let mut single_trips: Option<u32> = None;

        let single_back_edge = live_back_edges.len() == 1;
        for &(back_idx, _q, when, holds, kind) in live_back_edges {
            let back_raw = phi.args[back_idx];
            // Peel copies on the back-edge value (requiring unguarded copies inside loop).
            let Src::Val(back_v) = self.peel(back_raw, 6) else {
                return None;
            };
            // Decode forced comparisons from `(when, holds)`.
            let forced = self.forced_atoms(when, holds);
            if forced.is_empty() {
                return None;
            }
            let cmps: Vec<Cmp> = forced
                .iter()
                .filter_map(|&(a, w)| self.decode_atom(a, w).0)
                .collect();
            if cmps.is_empty() {
                return None;
            }

            // Try Case 1 (32-bit bit-clearing: <= 32 PostTest trips, <= 33 PreTest trips).
            let bc_trips = 32u32 + u32::from(matches!(kind, CondKind::PreTest));
            if self.max_limit >= bc_trips
                && let Some(bc_kind) = self.match_bitclear_32(h, iv, back_v, &cmps, kind)
            {
                let mode = match bc_kind {
                    BitClearKind::Pop => Mode::BitPop,
                    BitClearKind::Shift => Mode::BitShift,
                };
                if agreed_mode.is_some_and(|m| m != mode) {
                    return None;
                }
                agreed_mode = Some(mode);
                bitclear_trips = bitclear_trips.max(bc_trips);
                continue;
            }

            // Try Case 2a (Increasing `i_next = i + k`, 1 <= k <= 128).
            if let Some(k) = self.match_step_inc(iv, back_v) {
                if single_back_edge {
                    if let Some(trips) = self.prove_inc_bound(
                        iv,
                        back_v,
                        k,
                        init_lo,
                        init_hi,
                        common_init,
                        &cmps,
                        kind,
                        in_loop,
                        true,
                    ) {
                        agreed_mode = Some(Mode::Inc);
                        single_trips = Some(trips);
                        continue;
                    }
                } else if let Some(edge) =
                    self.extract_inc_multi_bound(iv, back_v, k, &cmps, kind, in_loop)
                {
                    if agreed_mode.is_some_and(|m| m != Mode::Inc) {
                        return None;
                    }
                    agreed_mode = Some(Mode::Inc);
                    inc_edges.push(edge);
                    continue;
                }
            }

            // Try Case 2b (Decreasing `i_next = i - k`, 1 <= k <= 128).
            if let Some(k) = self.match_step_dec(iv, back_v) {
                if single_back_edge {
                    if let Some(trips) =
                        self.prove_dec_bound(iv, back_v, k, init_lo, init_hi, &cmps, kind, true)
                    {
                        agreed_mode = Some(Mode::Dec);
                        single_trips = Some(trips);
                        continue;
                    }
                } else if let Some(edge) =
                    self.extract_dec_multi_bound(iv, back_v, k, init_hi, &cmps, kind)
                {
                    if agreed_mode.is_some_and(|m| m != Mode::Dec) {
                        return None;
                    }
                    agreed_mode = Some(Mode::Dec);
                    dec_edges.push(edge);
                    continue;
                }
            }

            return None;
        }
        match agreed_mode? {
            Mode::BitPop | Mode::BitShift => Some(bitclear_trips),
            Mode::Inc => {
                if single_back_edge {
                    single_trips
                } else {
                    self.combine_inc_multi_bounds(init_lo, init_hi, &inc_edges)
                }
            }
            Mode::Dec => {
                if single_back_edge {
                    single_trips
                } else {
                    self.combine_dec_multi_bounds(init_hi, &dec_edges)
                }
            }
        }
    }

    /// Checks whether `v` equals `iv` after peeling pure unguarded copies (and optionally one
    /// `v_readfirstlane_b32(iv)` when `iv` is a VGPR written uniformly from scalar on back-edge).
    fn matches_iv(&self, v: Value, iv: Value, allow_readfirstlane: bool) -> bool {
        let Src::Val(p) = self.peel(v, 6) else {
            return false;
        };
        if p == iv {
            return true;
        }
        if allow_readfirstlane
            && let Some(&(b, i)) = self.def_inst.get(&p)
            && self.p.blocks[b].insts[i].name() == "v_readfirstlane_b32"
            && let Fields::Valu(val) = &self.p.blocks[b].insts[i].fields
            && Self::is_plain_valu(val)
            && val.src.len() == 1
            && let Some(Src::Val(s)) = self.read_operand(&self.p.blocks[b].insts[i], val.src[0])
        {
            return self.peel(s, 4) == Src::Val(iv);
        }
        false
    }

    /// Case 1 (32-bit): `m & (m - 1)`, `m ^ (1 << ff1(m))`, `m & ~(1 << ff1(m))`, or `m >> k`.
    fn match_bitclear_32(
        &self,
        _h: usize,
        iv: Value,
        back_v: Value,
        cmps: &[Cmp],
        kind: CondKind,
    ) -> Option<BitClearKind> {
        let &(b, i) = self.def_inst.get(&back_v)?;
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        let (is_scalar, operands): (bool, Option<(Src, Src)>) = match &inst.fields {
            Fields::Sop { src, .. } if src.len() == 2 => {
                (true, self.read_operand(inst, src[0]).zip(self.read_operand(inst, src[1])))
            }
            Fields::Valu(val) if self.is_unguarded(b, i) && Self::is_plain_valu(val) && val.src.len() == 2 => {
                (false, self.read_operand(inst, val.src[0]).zip(self.read_operand(inst, val.src[1])))
            }
            _ => return None,
        };
        let (op0, op1) = operands?;

        let check_nonzero_exit = |m_val: Value, extra_eq_bit: Option<Value>| -> bool {
            cmps.iter().any(|c| {
                let lhs = self.peel_src(c.lhs);
                let rhs = self.peel_src(c.rhs);
                // Post-test: `back_v != 0` or `back_v > 0`
                let test_ne_zero = |target: Value| {
                    (c.op == CmpOp::Ne && ((lhs == Src::Val(target) && rhs == Src::Const(0)) || (rhs == Src::Val(target) && lhs == Src::Const(0))))
                        || (c.op == CmpOp::Ugt && lhs == Src::Val(target) && rhs == Src::Const(0))
                        || (c.op == CmpOp::Ult && lhs == Src::Const(0) && rhs == Src::Val(target))
                };
                if test_ne_zero(back_v) {
                    return true;
                }
                if matches!(kind, CondKind::PreTest) && (test_ne_zero(iv) || test_ne_zero(m_val)) {
                    return true;
                }
                // `m != bit` (1cd9bc63 idiom: `s_cmp_eq_u32 s58, s59; s_cbranch_scc0`):
                // equivalent to `(m ^ bit) != 0` for XOR only! For `andn2` with `m == 0`,
                // `bit = 1 << 31 != 0`, `m & ~bit = 0`, so `m != bit` loops forever!
                if let Some(bit_v) = extra_eq_bit
                    && c.op == CmpOp::Ne
                    && ((lhs == Src::Val(m_val) && rhs == Src::Val(bit_v))
                        || (rhs == Src::Val(m_val) && lhs == Src::Val(bit_v)))
                {
                    return true;
                }
                false
            })
        };

        // 1a. `m & (m - 1)`
        if matches!(name, "s_and_b32" | "v_and_b32") {
            for (cand_m, cand_sub) in [(op0, op1), (op1, op0)] {
                let Src::Val(mv) = self.peel_src(cand_m) else { continue };
                if !self.matches_iv(mv, iv, is_scalar) {
                    continue;
                }
                let Src::Val(sv) = self.peel_src(cand_sub) else { continue };
                if self.is_minus_one_of(sv, mv) && check_nonzero_exit(mv, None) {
                    return Some(BitClearKind::Pop);
                }
            }
        }

        // 1b. `m ^ (1 << ff1(m))` or `m & ~(1 << ff1(m))` (`s_andn2_b32`)
        if matches!(name, "s_xor_b32" | "v_xor_b32" | "s_andn2_b32") {
            let pairs: &[(Src, Src)] = if name == "s_andn2_b32" {
                // `s_andn2_b32 dst, src0, src1` computes `src0 & ~src1`.
                &[(op0, op1)]
            } else {
                &[(op0, op1), (op1, op0)]
            };
            for &(cand_m, cand_bit) in pairs {
                let Src::Val(mv) = self.peel_src(cand_m) else { continue };
                if !self.matches_iv(mv, iv, is_scalar) {
                    continue;
                }
                let Src::Val(bv) = self.peel_src(cand_bit) else { continue };
                let extra_eq_bit = (name != "s_andn2_b32").then_some(bv);
                if self.is_lowest_bit_of(bv, mv) && check_nonzero_exit(mv, extra_eq_bit) {
                    return Some(BitClearKind::Pop);
                }
            }
        }

        // 1c. `m >> k` (`1 <= k <= 31`)
        if matches!(name, "s_lshr_b32" | "v_lshrrev_b32") {
            let (m_src, k_src) = if name == "v_lshrrev_b32" { (op1, op0) } else { (op0, op1) };
            if let (Src::Val(mv), Src::Const(k)) = (self.peel_src(m_src), self.peel_src(k_src))
                && (1..=31).contains(&k)
                && self.matches_iv(mv, iv, is_scalar)
                && check_nonzero_exit(mv, None)
            {
                return Some(BitClearKind::Shift);
            }
        }

        None
    }

    /// Checks whether `v` computes `m - 1` (`m + (-1)` or `m - 1`).
    fn is_minus_one_of(&self, v: Value, m: Value) -> bool {
        let Some(&(b, i)) = self.def_inst.get(&v) else {
            return false;
        };
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, imm, .. } => match name {
                "s_add_i32" | "s_add_u32" if src.len() == 2 => {
                    let Some(a) = self.read_operand(inst, src[0]).map(|x| self.peel_src(x)) else { return false };
                    let Some(c) = self.read_operand(inst, src[1]).map(|x| self.peel_src(x)) else { return false };
                    (a == Src::Val(m) && c == Src::Const(u32::MAX))
                        || (c == Src::Val(m) && a == Src::Const(u32::MAX))
                }
                "s_addk_i32" if src.len() == 1 => {
                    *imm == Some(0xffff)
                        && self.read_operand(inst, src[0]).map(|x| self.peel_src(x)) == Some(Src::Val(m))
                }
                "s_sub_i32" | "s_sub_u32" if src.len() == 2 => {
                    self.read_operand(inst, src[0]).map(|x| self.peel_src(x)) == Some(Src::Val(m))
                        && self.read_operand(inst, src[1]).map(|x| self.peel_src(x)) == Some(Src::Const(1))
                }
                _ => false,
            },
            Fields::Valu(val) if self.is_unguarded(b, i) && Self::is_plain_valu(val) && val.src.len() == 2 => {
                let Some(a) = self.read_operand(inst, val.src[0]).map(|x| self.peel_src(x)) else { return false };
                let Some(c) = self.read_operand(inst, val.src[1]).map(|x| self.peel_src(x)) else { return false };
                match name {
                    "v_add_nc_u32" => {
                        (a == Src::Val(m) && c == Src::Const(u32::MAX))
                            || (c == Src::Val(m) && a == Src::Const(u32::MAX))
                    }
                    "v_sub_nc_u32" => a == Src::Val(m) && c == Src::Const(1),
                    "v_subrev_nc_u32" => c == Src::Val(m) && a == Src::Const(1),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Checks whether `v` computes `1 << (ff1(m) [& 31])`.
    fn is_lowest_bit_of(&self, v: Value, m: Value) -> bool {
        let Some(&(b, i)) = self.def_inst.get(&v) else {
            return false;
        };
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        let shift_src = match &inst.fields {
            Fields::Sop { src, .. } if name == "s_lshl_b32" && src.len() == 2 => {
                if self.read_operand(inst, src[0]).map(|x| self.peel_src(x)) != Some(Src::Const(1)) {
                    return false;
                }
                self.read_operand(inst, src[1])
            }
            Fields::Valu(val)
                if name == "v_lshlrev_b32"
                    && self.is_unguarded(b, i)
                    && Self::is_plain_valu(val)
                    && val.src.len() == 2 =>
            {
                if self.read_operand(inst, val.src[1]).map(|x| self.peel_src(x)) != Some(Src::Const(1)) {
                    return false;
                }
                self.read_operand(inst, val.src[0])
            }
            _ => return false,
        };
        let Some(Src::Val(mut sh_v)) = shift_src.map(|x| self.peel_src(x)) else {
            return false;
        };
        // Optionally peel `and(ff1(m), 31)`.
        if let Some(&(sb, si)) = self.def_inst.get(&sh_v) {
            let sinst = &self.p.blocks[sb].insts[si];
            let and_ops = match (sinst.name(), &sinst.fields) {
                ("s_and_b32", Fields::Sop { src, .. }) if src.len() == 2 => {
                    self.read_operand(sinst, src[0]).zip(self.read_operand(sinst, src[1]))
                }
                ("v_and_b32", Fields::Valu(val))
                    if self.is_unguarded(sb, si) && Self::is_plain_valu(val) && val.src.len() == 2 =>
                {
                    self.read_operand(sinst, val.src[0]).zip(self.read_operand(sinst, val.src[1]))
                }
                _ => None,
            };
            if let Some((a, c)) = and_ops {
                match (self.peel_src(a), self.peel_src(c)) {
                    (Src::Val(x), Src::Const(31)) | (Src::Const(31), Src::Val(x)) => sh_v = x,
                    _ => {}
                }
            }
        }
        let Some(&(fb, fi)) = self.def_inst.get(&sh_v) else {
            return false;
        };
        let finst = &self.p.blocks[fb].insts[fi];
        match (finst.name(), &finst.fields) {
            ("s_ff1_i32_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                self.read_operand(finst, src[0]).map(|x| self.peel_src(x)) == Some(Src::Val(m))
            }
            ("v_ffbl_b32", Fields::Valu(val))
                if self.is_unguarded(fb, fi) && Self::is_plain_valu(val) && val.src.len() == 1 =>
            {
                self.read_operand(finst, val.src[0]).map(|x| self.peel_src(x)) == Some(Src::Val(m))
            }
            _ => false,
        }
    }

    /// Case 1d: 64-bit SGPR pair bit-clearing loop (`s_xor_b64` / `s_andn2_b64` with `1 << ff1_b64`),
    /// provably `<= 64` PostTest iterations (`<= 65` PreTest header visits).
    fn prove_phi_64_bitclear(
        &self,
        phi_lo: &crate::ir::Phi,
        phi_hi: &crate::ir::Phi,
        entry_indices: &[usize],
        live_back_edges: &[(usize, usize, Bool, bool, CondKind)],
        in_loop: &[bool],
    ) -> Option<u32> {
        for &ei in entry_indices {
            if self.is_defined_in_loop(phi_lo.args[ei], in_loop)
                || self.is_defined_in_loop(phi_hi.args[ei], in_loop)
            {
                return None;
            }
        }
        let iv = (phi_lo.value, phi_hi.value);
        let mut max_trips = 0u32;
        for &(back_idx, _q, when, holds, kind) in live_back_edges {
            let edge_trips = 64u32 + u32::from(matches!(kind, CondKind::PreTest));
            if self.max_limit < edge_trips {
                return None;
            }
            let (Src::Val(bl), Src::Val(bh)) =
                (self.peel(phi_lo.args[back_idx], 4), self.peel(phi_hi.args[back_idx], 4))
            else {
                return None;
            };
            let (Some(&(b, i)), Some(&(b2, i2))) = (self.def_inst.get(&bl), self.def_inst.get(&bh))
            else {
                return None;
            };
            if (b, i) != (b2, i2) {
                return None;
            }
            let inst = &self.p.blocks[b].insts[i];
            let Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 2 }), src, .. } =
                &inst.fields
            else {
                return None;
            };
            if src.len() != 2
                || (Some(bl), Some(bh)) != (inst.write(Reg::S(*code)), inst.write(Reg::S(*code + 1)))
            {
                return None;
            }
            let (Some(p0), Some(p1)) = (self.read_pair(inst, src[0]), self.read_pair(inst, src[1]))
            else {
                return None;
            };
            let peel_pair = |(l, h): (Value, Value)| -> Option<(Value, Value)> {
                match (self.peel(l, 4), self.peel(h, 4)) {
                    (Src::Val(l), Src::Val(h)) => Some((l, h)),
                    _ => None,
                }
            };
            let (Some(p0), Some(p1)) = (peel_pair(p0), peel_pair(p1)) else {
                return None;
            };
            let forced = self.forced_atoms(when, holds);
            let cmps64: Vec<Cmp64> = forced
                .iter()
                .filter_map(|&(a, w)| self.decode_atom(a, w).1)
                .collect();
            let mut matched = false;
            // `s_xor_b64` / `s_andn2_b64` with `1 << ff1_b64(m)`
            if matches!(inst.name(), "s_xor_b64" | "s_andn2_b64") {
                let pairs: &[((Value, Value), (Value, Value))] = if inst.name() == "s_andn2_b64" {
                    &[(p0, p1)]
                } else {
                    &[(p0, p1), (p1, p0)]
                };
                for &(m_pair, bit_pair) in pairs {
                    if m_pair == iv
                        && self.is_lowest_bit_64(bit_pair, iv)
                        && cmps64.iter().any(|c| match *c {
                            Cmp64::NeZero(l, h) => {
                                (l, h) == (bl, bh)
                                    || (matches!(kind, CondKind::PreTest) && (l, h) == iv)
                            }
                            Cmp64::NePair(a, bp) => {
                                inst.name() != "s_andn2_b64"
                                    && ((peel_pair(a) == Some(iv) && peel_pair(bp) == Some(bit_pair))
                                        || (peel_pair(bp) == Some(iv) && peel_pair(a) == Some(bit_pair)))
                            }
                        })
                    {
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                return None;
            }
            max_trips = max_trips.max(edge_trips);
        }
        (max_trips > 0).then_some(max_trips)
    }

    fn is_lowest_bit_64(&self, bit_pair: (Value, Value), m: (Value, Value)) -> bool {
        let (Some(&(b, i)), Some(&(b2, i2))) =
            (self.def_inst.get(&bit_pair.0), self.def_inst.get(&bit_pair.1))
        else {
            return false;
        };
        if (b, i) != (b2, i2) {
            return false;
        }
        let inst = &self.p.blocks[b].insts[i];
        let Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 2 }), src, .. } = &inst.fields
        else {
            return false;
        };
        if inst.name() != "s_lshl_b64"
            || src.len() != 2
            || Self::decode_inline_const(src[0]) != Some(1)
            || (Some(bit_pair.0), Some(bit_pair.1))
                != (inst.write(Reg::S(*code)), inst.write(Reg::S(*code + 1)))
        {
            return false;
        }
        let Some(Src::Val(mut sh_v)) = self.read_operand(inst, src[1]).map(|x| self.peel_src(x)) else {
            return false;
        };
        if let Some(&(sb, si)) = self.def_inst.get(&sh_v) {
            let sinst = &self.p.blocks[sb].insts[si];
            if sinst.name() == "s_and_b32"
                && let Fields::Sop { src: asrc, .. } = &sinst.fields
                && asrc.len() == 2
                && let (Some(a), Some(c)) = (self.read_operand(sinst, asrc[0]), self.read_operand(sinst, asrc[1]))
            {
                match (self.peel_src(a), self.peel_src(c)) {
                    (Src::Val(x), Src::Const(63)) | (Src::Const(63), Src::Val(x)) => sh_v = x,
                    _ => {}
                }
            }
        }
        let Some(&(fb, fi)) = self.def_inst.get(&sh_v) else {
            return false;
        };
        let finst = &self.p.blocks[fb].insts[fi];
        if finst.name() != "s_ff1_i32_b64" {
            return false;
        }
        let Fields::Sop { src: fsrc, .. } = &finst.fields else { return false };
        if fsrc.len() != 1 {
            return false;
        }
        let Some((fl, fh)) = self.read_pair(finst, fsrc[0]) else {
            return false;
        };
        self.peel(fl, 4) == Src::Val(m.0) && self.peel(fh, 4) == Src::Val(m.1)
    }

    /// Checks whether `back_v` computes `iv + k` for constant `1 <= k <= 128`.
    fn match_step_inc(&self, iv: Value, back_v: Value) -> Option<u32> {
        let &(b, i) = self.def_inst.get(&back_v)?;
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, imm, .. } => match name {
                "s_add_i32" | "s_add_u32" if src.len() == 2 => {
                    let a = self.peel_src(self.read_operand(inst, src[0])?);
                    let c = self.peel_src(self.read_operand(inst, src[1])?);
                    match (a, c) {
                        (Src::Val(x), Src::Const(k)) | (Src::Const(k), Src::Val(x))
                            if x == iv && (1..=128).contains(&k) =>
                        {
                            Some(k)
                        }
                        _ => None,
                    }
                }
                "s_addk_i32" if src.len() == 1 => {
                    let k = i32::from((*imm)? as i16);
                    if (1..=128).contains(&k) && self.peel_src(self.read_operand(inst, src[0])?) == Src::Val(iv) {
                        Some(k as u32)
                    } else {
                        None
                    }
                }
                _ => None,
            },
            Fields::Valu(val)
                if name == "v_add_nc_u32"
                    && self.is_unguarded(b, i)
                    && Self::is_plain_valu(val)
                    && val.src.len() == 2 =>
            {
                let a = self.peel_src(self.read_operand(inst, val.src[0])?);
                let c = self.peel_src(self.read_operand(inst, val.src[1])?);
                match (a, c) {
                    (Src::Val(x), Src::Const(k)) | (Src::Const(k), Src::Val(x))
                        if x == iv && (1..=128).contains(&k) =>
                    {
                        Some(k)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Checks whether `back_v` computes `iv - k` for constant `1 <= k <= 128`.
    fn match_step_dec(&self, iv: Value, back_v: Value) -> Option<u32> {
        let &(b, i) = self.def_inst.get(&back_v)?;
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        let neg_k = |c: u32| -> Option<u32> {
            let k = c.wrapping_neg();
            (1..=128).contains(&k).then_some(k)
        };
        match &inst.fields {
            Fields::Sop { src, imm, .. } => match name {
                "s_sub_i32" | "s_sub_u32" if src.len() == 2 => {
                    let a = self.peel_src(self.read_operand(inst, src[0])?);
                    let c = self.peel_src(self.read_operand(inst, src[1])?);
                    if a == Src::Val(iv)
                        && let Src::Const(k) = c
                        && (1..=128).contains(&k)
                    {
                        Some(k)
                    } else {
                        None
                    }
                }
                "s_add_i32" | "s_add_u32" if src.len() == 2 => {
                    let a = self.peel_src(self.read_operand(inst, src[0])?);
                    let c = self.peel_src(self.read_operand(inst, src[1])?);
                    match (a, c) {
                        (Src::Val(x), Src::Const(cc)) | (Src::Const(cc), Src::Val(x)) if x == iv => {
                            neg_k(cc)
                        }
                        _ => None,
                    }
                }
                "s_addk_i32" if src.len() == 1 => {
                    let k = -(i32::from((*imm)? as i16));
                    if (1..=128).contains(&k) && self.peel_src(self.read_operand(inst, src[0])?) == Src::Val(iv) {
                        Some(k as u32)
                    } else {
                        None
                    }
                }
                _ => None,
            },
            Fields::Valu(val) if self.is_unguarded(b, i) && Self::is_plain_valu(val) && val.src.len() == 2 => {
                let a = self.peel_src(self.read_operand(inst, val.src[0])?);
                let c = self.peel_src(self.read_operand(inst, val.src[1])?);
                match name {
                    "v_sub_nc_u32" => {
                        if a == Src::Val(iv)
                            && let Src::Const(k) = c
                            && (1..=128).contains(&k)
                        {
                            Some(k)
                        } else {
                            None
                        }
                    }
                    "v_subrev_nc_u32" => {
                        if c == Src::Val(iv)
                            && let Src::Const(k) = a
                            && (1..=128).contains(&k)
                        {
                            Some(k)
                        } else {
                            None
                        }
                    }
                    "v_add_nc_u32" => match (a, c) {
                        (Src::Val(x), Src::Const(cc)) | (Src::Const(cc), Src::Val(x)) if x == iv => {
                            neg_k(cc)
                        }
                        _ => None,
                    },
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Checks whether `bound` is `init_src + delta` (with loop-invariant `delta`), returning `delta`.
    fn match_symbolic_offset(&self, bound: Src, init_src: Src, in_loop: &[bool]) -> Option<Src> {
        let Src::Val(bv) = self.peel_src(bound) else {
            return None;
        };
        let &(b, i) = self.def_inst.get(&bv)?;
        if in_loop[b] {
            return None;
        }
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        let (a, c) = match &inst.fields {
            Fields::Sop { src, .. } if matches!(name, "s_add_i32" | "s_add_u32") && src.len() == 2 => {
                (self.peel_src(self.read_operand(inst, src[0])?), self.peel_src(self.read_operand(inst, src[1])?))
            }
            Fields::Valu(val)
                if name == "v_add_nc_u32"
                    && self.is_unguarded(b, i)
                    && Self::is_plain_valu(val)
                    && val.src.len() == 2 =>
            {
                (self.peel_src(self.read_operand(inst, val.src[0])?), self.peel_src(self.read_operand(inst, val.src[1])?))
            }
            _ => return None,
        };
        let is_inv = |s: Src| match s {
            Src::Val(v) => !self.is_defined_in_loop(v, in_loop),
            _ => true,
        };
        if a == init_src && is_inv(c) {
            Some(c)
        } else if c == init_src && is_inv(a) {
            Some(a)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prove_inc_bound(
        &self,
        iv: Value,
        back_v: Value,
        k: u32,
        init_lo: u32,
        init_hi: u32,
        common_init: Option<Src>,
        cmps: &[Cmp],
        kind: CondKind,
        in_loop: &[bool],
        single_back_edge: bool,
    ) -> Option<u32> {
        let limit = self.max_limit.min(128);
        let mut best: Option<u32> = None;
        let mut record = |trips: u64| {
            if trips <= u64::from(limit) {
                let t = (trips as u32).max(1);
                best = Some(best.map_or(t, |cur| cur.min(t)));
            }
        };
        for c in cmps {
            let lhs = self.peel_src(c.lhs);
            let rhs = self.peel_src(c.rhs);
            // Identify which side is `back_v` (post-test, extra=0) or `iv` (pre-test, extra=1).
            let matched = if lhs == Src::Val(back_v) {
                Some((c.op, rhs, 0u32))
            } else if rhs == Src::Val(back_v) {
                Some((c.op.flip(), lhs, 0u32))
            } else if matches!(kind, CondKind::PreTest) && lhs == Src::Val(iv) {
                Some((c.op, rhs, 1u32))
            } else if matches!(kind, CondKind::PreTest) && rhs == Src::Val(iv) {
                Some((c.op.flip(), lhs, 1u32))
            } else {
                None
            };
            let Some((op, bound, extra)) = matched else {
                continue;
            };
            // Bound must be loop-invariant!
            if let Src::Val(bv) = bound
                && self.is_defined_in_loop(bv, in_loop)
            {
                continue;
            }
            let (b_lo, b_hi) = self.range_src(bound, 8);
            match op {
                CmpOp::Ult | CmpOp::Ule => {
                    // Subcase 2a-i: Static upper bound (non-wrapping).
                    if u64::from(init_hi) + u64::from(k) <= u64::from(u32::MAX)
                        && u64::from(b_hi) + u64::from(k) <= u64::from(u32::MAX)
                    {
                        let span = u64::from(b_hi.saturating_sub(init_lo));
                        let trips = if op == CmpOp::Ult {
                            span.div_ceil(u64::from(k)) + u64::from(extra)
                        } else {
                            span / u64::from(k) + 1 + u64::from(extra)
                        };
                        record(trips);
                    }
                    // Subcase 2a-ii: Symbolic offset bound `bound = init + delta` (5ad3a82b!).
                    if let Some(init_src) = common_init
                        && let Some(delta) = self.match_symbolic_offset(bound, init_src, in_loop)
                    {
                        let (_, delta_hi) = self.range_src(delta, 8);
                        if u64::from(init_hi) + u64::from(delta_hi) + u64::from(k)
                            <= u64::from(u32::MAX)
                        {
                            let trips = if op == CmpOp::Ult {
                                u64::from(delta_hi).div_ceil(u64::from(k)) + u64::from(extra)
                            } else {
                                u64::from(delta_hi) / u64::from(k) + 1 + u64::from(extra)
                            };
                            record(trips);
                        }
                    }
                }
                CmpOp::Slt | CmpOp::Sle => {
                    let smax = i32::MAX as u32;
                    if init_hi <= smax.saturating_sub(k) && b_hi <= smax.saturating_sub(k) {
                        let span = u64::from(b_hi.saturating_sub(init_lo));
                        let trips = if op == CmpOp::Slt {
                            span.div_ceil(u64::from(k)) + u64::from(extra)
                        } else {
                            span / u64::from(k) + 1 + u64::from(extra)
                        };
                        record(trips);
                    }
                    if let Some(init_src) = common_init
                        && let Some(delta) = self.match_symbolic_offset(bound, init_src, in_loop)
                    {
                        let (_, delta_hi) = self.range_src(delta, 8);
                        if u64::from(init_hi) + u64::from(delta_hi) + u64::from(k) <= u64::from(smax)
                        {
                            let trips = if op == CmpOp::Slt {
                                u64::from(delta_hi).div_ceil(u64::from(k)) + u64::from(extra)
                            } else {
                                u64::from(delta_hi) / u64::from(k) + 1 + u64::from(extra)
                            };
                            record(trips);
                        }
                    }
                }
                CmpOp::Ne => {
                    // Constant init & constant bound with exact divisibility (e.g. `i = 0; i += 1; i != 2`).
                    if single_back_edge && init_lo == init_hi && b_lo == b_hi {
                        let (ci, cb) = (init_lo, b_lo);
                        let valid_start = if extra == 0 { ci < cb } else { ci <= cb };
                        if valid_start
                            && (cb - ci).is_multiple_of(k)
                            && (cb - ci) / k + extra <= limit
                        {
                            record(u64::from((cb - ci) / k + extra));
                        }
                    }
                }
                _ => {}
            }
        }
        best
    }

    /// Extracts the tightest static upper-bound witness for one back-edge of a multi-backedge
    /// increasing loop (`Mode::Inc`). Combined globally by [`Self::combine_inc_multi_bounds`].
    fn extract_inc_multi_bound(
        &self,
        iv: Value,
        back_v: Value,
        k: u32,
        cmps: &[Cmp],
        kind: CondKind,
        in_loop: &[bool],
    ) -> Option<IncEdgeBound> {
        let mut best: Option<IncEdgeBound> = None;
        for c in cmps {
            let lhs = self.peel_src(c.lhs);
            let rhs = self.peel_src(c.rhs);
            let matched = if lhs == Src::Val(back_v) {
                Some((c.op, rhs, 0u32))
            } else if rhs == Src::Val(back_v) {
                Some((c.op.flip(), lhs, 0u32))
            } else if matches!(kind, CondKind::PreTest) && lhs == Src::Val(iv) {
                Some((c.op, rhs, 1u32))
            } else if matches!(kind, CondKind::PreTest) && rhs == Src::Val(iv) {
                Some((c.op.flip(), lhs, 1u32))
            } else {
                None
            };
            let Some((op, bound, extra)) = matched else {
                continue;
            };
            if let Src::Val(bv) = bound
                && self.is_defined_in_loop(bv, in_loop)
            {
                continue;
            }
            let (signed, inclusive) = match op {
                CmpOp::Ult => (false, false),
                CmpOp::Ule => (false, true),
                CmpOp::Slt => (true, false),
                CmpOp::Sle => (true, true),
                _ => continue,
            };
            let (_, b_hi) = self.range_src(bound, 8);
            let cand = IncEdgeBound { k, signed, b_hi, inclusive, extra };
            let cand_key = (u64::from(b_hi) + u64::from(inclusive), extra);
            if best.is_none_or(|b| cand_key < (u64::from(b.b_hi) + u64::from(b.inclusive), b.extra)) {
                best = Some(cand);
            }
        }
        best
    }

    /// Sound global trip bound for multi-backedge `Mode::Inc`: bounds total trips by
    /// `ceil((max_strict_bound - init_lo) / min_k) + max_extra <= limit` with non-wrapping
    /// checked against `max_k`, so alternating small-step and large-step edges can never exceed
    /// `limit` or wrap 32-bit arithmetic.
    fn combine_inc_multi_bounds(
        &self,
        init_lo: u32,
        init_hi: u32,
        edges: &[IncEdgeBound],
    ) -> Option<u32> {
        if edges.is_empty() {
            return None;
        }
        let limit = self.max_limit.min(128);
        let min_k = edges.iter().map(|e| e.k).min()?;
        let max_k = edges.iter().map(|e| e.k).max()?;
        let any_signed = edges.iter().any(|e| e.signed);
        let domain_max = if any_signed { i32::MAX as u32 } else { u32::MAX };
        let max_b_hi = edges.iter().map(|e| e.b_hi).max()?;
        let max_strict_b = edges
            .iter()
            .map(|e| u64::from(e.b_hi) + u64::from(e.inclusive))
            .max()?;
        let max_extra = edges.iter().map(|e| e.extra).max()?;
        if u64::from(init_hi) + u64::from(max_k) > u64::from(domain_max)
            || u64::from(max_b_hi) + u64::from(max_k) > u64::from(domain_max)
        {
            return None;
        }
        let span = max_strict_b.saturating_sub(u64::from(init_lo));
        let trips = span.div_ceil(u64::from(min_k)) + u64::from(max_extra);
        (trips <= u64::from(limit)).then_some((trips as u32).max(1))
    }

    #[allow(clippy::too_many_arguments)]
    fn prove_dec_bound(
        &self,
        iv: Value,
        back_v: Value,
        k: u32,
        init_lo: u32,
        init_hi: u32,
        cmps: &[Cmp],
        kind: CondKind,
        single_back_edge: bool,
    ) -> Option<u32> {
        let limit = self.max_limit.min(128);
        let smax = i32::MAX as u32;
        let mut best: Option<u32> = None;
        let mut record = |trips: u64| {
            if trips <= u64::from(limit) {
                let t = (trips as u32).max(1);
                best = Some(best.map_or(t, |cur| cur.min(t)));
            }
        };
        for c in cmps {
            let lhs = self.peel_src(c.lhs);
            let rhs = self.peel_src(c.rhs);
            let matched = if lhs == Src::Val(back_v) {
                Some((c.op, rhs, 0u32))
            } else if rhs == Src::Val(back_v) {
                Some((c.op.flip(), lhs, 0u32))
            } else if matches!(kind, CondKind::PreTest) && lhs == Src::Val(iv) {
                Some((c.op, rhs, 1u32))
            } else if matches!(kind, CondKind::PreTest) && rhs == Src::Val(iv) {
                Some((c.op.flip(), lhs, 1u32))
            } else {
                None
            };
            let Some((op, Src::Const(0), extra)) = matched else {
                continue;
            };
            match op {
                CmpOp::Sgt => {
                    // Non-negative `init <= i32::MAX`: `0 - k` is negative so exits immediately.
                    if init_hi <= smax {
                        let trips = u64::from(init_hi).div_ceil(u64::from(k)) + u64::from(extra);
                        record(trips);
                    }
                }
                CmpOp::Sge => {
                    if init_hi <= smax {
                        let trips = u64::from(init_hi) / u64::from(k) + 1 + u64::from(extra);
                        record(trips);
                    }
                }
                CmpOp::Ugt | CmpOp::Ne => {
                    // Unsigned `> 0` and `!= 0` require a single back-edge so distinct step sizes
                    // (e.g. `k=1` and `k=2`) can never underflow past 0 into `u32::MAX`.
                    if !single_back_edge {
                        continue;
                    }
                    if extra == 1 && k == 1 && u64::from(init_hi) < u64::from(limit) {
                        record(u64::from(init_hi) + 1);
                    }
                    if extra == 0 {
                        if k == 1 && init_lo >= 1 && init_hi <= limit {
                            record(u64::from(init_hi));
                        }
                        if init_lo == init_hi
                            && init_lo >= k
                            && init_lo.is_multiple_of(k)
                            && init_lo / k <= limit
                        {
                            record(u64::from(init_lo / k));
                        }
                    }
                }
                _ => {}
            }
        }
        best
    }

    /// Extracts a signed non-negative decreasing witness (`Sgt` or `Sge` against `0`) for one
    /// back-edge of a multi-backedge `Mode::Dec` loop. Unsigned `Ugt`/`Ne` are rejected for
    /// multi-backedge loops to prevent unsigned underflow.
    fn extract_dec_multi_bound(
        &self,
        iv: Value,
        back_v: Value,
        k: u32,
        init_hi: u32,
        cmps: &[Cmp],
        kind: CondKind,
    ) -> Option<DecEdgeBound> {
        if init_hi > i32::MAX as u32 {
            return None;
        }
        let mut best: Option<DecEdgeBound> = None;
        for c in cmps {
            let lhs = self.peel_src(c.lhs);
            let rhs = self.peel_src(c.rhs);
            let matched = if lhs == Src::Val(back_v) {
                Some((c.op, rhs, 0u32))
            } else if rhs == Src::Val(back_v) {
                Some((c.op.flip(), lhs, 0u32))
            } else if matches!(kind, CondKind::PreTest) && lhs == Src::Val(iv) {
                Some((c.op, rhs, 1u32))
            } else if matches!(kind, CondKind::PreTest) && rhs == Src::Val(iv) {
                Some((c.op.flip(), lhs, 1u32))
            } else {
                None
            };
            let Some((op, Src::Const(0), extra)) = matched else {
                continue;
            };
            let inclusive = match op {
                CmpOp::Sgt => false,
                CmpOp::Sge => true,
                _ => continue,
            };
            let cand = DecEdgeBound { k, inclusive, extra };
            if best.is_none_or(|b| (cand.inclusive, cand.extra) < (b.inclusive, b.extra)) {
                best = Some(cand);
            }
        }
        best
    }

    fn combine_dec_multi_bounds(&self, init_hi: u32, edges: &[DecEdgeBound]) -> Option<u32> {
        if edges.is_empty() || init_hi > i32::MAX as u32 {
            return None;
        }
        let limit = self.max_limit.min(128);
        let min_k = edges.iter().map(|e| e.k).min()?;
        let any_inclusive = edges.iter().any(|e| e.inclusive);
        let max_extra = edges.iter().map(|e| e.extra).max()?;
        let trips = if any_inclusive {
            u64::from(init_hi) / u64::from(min_k) + 1 + u64::from(max_extra)
        } else {
            u64::from(init_hi).div_ceil(u64::from(min_k)) + u64::from(max_extra)
        };
        (trips <= u64::from(limit)).then_some((trips as u32).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ir, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn run_proof(words: &[u32], limit: u32) -> (usize, FxHashSet<usize>) {
        let code: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        let p = ir::build(&code, false, 8).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let order = ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        let mut reachable = vec![false; p.blocks.len()];
        for (n, &b) in order.iter().enumerate() {
            rpo[b] = n;
            reachable[b] = true;
        }
        let mut headers = Vec::new();
        for &b in &order {
            if p.blocks[b]
                .preds
                .iter()
                .any(|&q| reachable[q] && rpo[b] <= rpo[q])
            {
                headers.push(b);
            }
        }
        let proven = proven_bounded_headers(&p, &st, &rpo, &reachable, &headers, limit);
        (headers.len(), proven)
    }

    #[test]
    fn ps_opt_3a_bitclear_m_and_m_minus_1_elides_guard() {
        // s10 = s0 (arbitrary initial mask); loop: s11 = s10 - 1; s10 = s10 & s11; if s10 != 0 goto loop
        // Encoding (GFX10 SOP1/SOP2/SOPP):
        // s_mov_b32 s10, s0:        0xBE8A_0300
        // s_add_i32 s11, s10, -1:   0x810B_C10A  (inline -1 = 193 = 0xC1)
        // s_and_b32 s10, s10, s11:  0x870A_0B0A  (sets SCC = (s10 != 0))
        // s_cbranch_scc1 -3:        0xBF85_FFFD
        let words = [
            0xBE8A_0300, // s_mov_b32 s10, s0
            0x810B_C10A, // loop: s_add_i32 s11, s10, -1
            0x870A_0B0A, // s_and_b32 s10, s10, s11
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&words, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "m & (m - 1) must be proven bounded <= 32");
        // Respects explicit smaller limit (< 32): must NOT elide if limit = 16!
        let (_, proven_small) = run_proof(&words, 16);
        assert_eq!(proven_small.len(), 0, "limit 16 < 32 must stay guarded");
    }

    #[test]
    fn ps_opt_3a_bitclear_xor_ff1_elides_guard() {
        // s10 = s0; loop: s11 = ff1(s10); s12 = 1 << s11; s13 = s10 ^ s12; cmp_eq s10, s12;
        // s10 = s13; s_cbranch_scc0 loop
        // s_ff1_i32_b32 s11, s10:   0xBE8B_0A0A (SOP1 op 0x0A = s_ff1_i32_b32? Let's verify via s_xor + s_and_b32)
        // Actually use exact words from 1cd9bc63's verified disassembly:
        // s_mov_b32 s10, s0:        0xBE8A_0300
        // s_ff1_i32_b32 s11, s10:   0xBE8B_130A (SOP1 op 0x13)
        // s_and_b32 s11, s11, 31:   0x870B_9F0B (31 = 128+31 = 0x9F)
        // s_lshl_b32 s12, 1, s11:   0x8F0C_0B81 (1 = 0x81)
        // s_xor_b32 s10, s10, s12:  0x890A_0C0A (sets SCC = (s10 != 0))
        // s_cbranch_scc1 -5:        0xBF85_FFFB
        let words = [
            0xBE8A_0300, // s_mov_b32 s10, s0
            0xBE8B_130A, // loop: s_ff1_i32_b32 s11, s10
            0x870B_9F0B, // s_and_b32 s11, s11, 31
            0x8F0C_0B81, // s_lshl_b32 s12, 1, s11
            0x890A_0C0A, // s_xor_b32 s10, s10, s12
            0xBF85_FFFB, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&words, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "m ^ (1 << (ff1(m) & 31)) must be proven bounded <= 32");
    }

    #[test]
    fn ps_opt_3a_monotone_inc_and_dec_elide_guard() {
        // Increasing: s20 = 0; loop: s20 += 1; s_cmp_lt_u32 s20, 64; s_cbranch_scc1 loop
        // 64 = 128 + 64 = 0xC0
        let inc = [
            0xBE94_0380, // s_mov_b32 s20, 0
            0x8014_8114, // loop: s_add_u32 s20, s20, 1
            0xBF0A_C014, // s_cmp_lt_u32 s20, 64
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&inc, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "i = 0; i += 1; i < 64 must be proven bounded");

        // Constant `i != 4` with `i = 0; i += 1`:
        let neq = [
            0xBE94_0380, // s_mov_b32 s20, 0
            0x8014_8114, // loop: s_add_u32 s20, s20, 1
            0xBF06_8414, // s_cmp_eq_u32 s20, 4
            0xBF84_FFFD, // s_cbranch_scc0 loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&neq, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "i = 0; i += 1; i != 4 must be proven bounded");

        // Decreasing: s20 = 16; loop: s20 = s20 - 1; s_cmp_gt_i32 s20, 0; s_cbranch_scc1 loop
        // 16 = 0x90; s_sub_i32 s20, s20, 1 = 0x8194_8114; s_cmp_gt_i32 s20, 0 = 0xBF02_8014
        let dec = [
            0xBE94_0390, // s_mov_b32 s20, 16
            0x8194_8114, // loop: s_sub_i32 s20, s20, 1
            0xBF02_8014, // s_cmp_gt_i32 s20, 0
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&dec, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "i = 16; i -= 1; i > 0 must be proven bounded");

        // Dynamic bound clamped by min_u32(s0, 32):
        // s_min_u32 s21, s0, 32: SOP2 op 0x07 -> (2 << 30) | (0x07 << 23) | (21 << 16) | (0xA0 << 8) | 0 = 0x8395_A000
        let clamped = [
            0xBE94_0380, // s_mov_b32 s20, 0
            0x8395_A000, // s_min_u32 s21, s0, 32
            0x8014_8114, // loop: s_add_u32 s20, s20, 1
            0xBF0A_1514, // s_cmp_lt_u32 s20, s21
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&clamped, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "i < min_u32(s0, 32) must be proven bounded");
    }

    #[test]
    fn ps_opt_3a_unbounded_and_nested_unprovable_stay_guarded() {
        // 1. Dynamic unbounded `i < s0`: must NOT be proven bounded!
        let dyn_bound = [
            0xBE94_0380, // s_mov_b32 s20, 0
            0x8014_8114, // loop: s_add_u32 s20, s20, 1
            0xBF0A_0014, // s_cmp_lt_u32 s20, s0
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&dyn_bound, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "unbounded dynamic loop must stay guarded");

        // 2. Exceeds pixel limit (`i < 200` with literal 200): must NOT be proven bounded!
        let over_limit = [
            0xBE94_0380, // s_mov_b32 s20, 0
            0x8014_8114, // loop: s_add_u32 s20, s20, 1
            0xBF0A_FF14, 200, // s_cmp_lt_u32 s20, lit(200)
            0xBF85_FFFC, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&over_limit, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "bound 200 > 128 must stay guarded");

        // 3. Non-divisible `!=` (`i = 0; i += 2; i != 5` wraps around 2^32!): must NOT be proven!
        let bad_neq = [
            0xBE94_0380, // s_mov_b32 s20, 0
            0x8014_8214, // loop: s_add_u32 s20, s20, 2
            0xBF06_8514, // s_cmp_eq_u32 s20, 5
            0xBF84_FFFD, // s_cbranch_scc0 loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&bad_neq, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "non-divisible != 5 wraps and must stay guarded");

        // 4. Bounded outer loop (4 trips) wrapping an UNPROVABLE inner loop (`s21 < s0`):
        //    STRICT SOUNDNESS: neither inner NOR outer may be elided!
        let nested = [
            0xBE94_0380, // s_mov_b32 s20, 0
            0xBE95_0380, // outer: s_mov_b32 s21, 0
            0x8015_8115, // inner: s_add_u32 s21, s21, 1
            0xBF0A_0015, // s_cmp_lt_u32 s21, s0  (unbounded!)
            0xBF85_FFFD, // s_cbranch_scc1 inner
            0x8014_8114, // s_add_u32 s20, s20, 1
            0xBF0A_8414, // s_cmp_lt_u32 s20, 4   (bounded outer!)
            0xBF85_FFF9, // s_cbranch_scc1 outer
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&nested, 128);
        assert_eq!(n_hdr, 2);
        assert_eq!(
            proven.len(),
            0,
            "outer loop containing unprovable inner loop MUST keep its guard"
        );
    }

    const fn sop1(op: u32, dst: u32, src0: u32) -> u32 {
        0xBE80_0000 | (dst << 16) | (op << 8) | src0
    }

    const fn sop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
        (0b10 << 30) | (op << 23) | (dst << 16) | (src1 << 8) | src0
    }

    const fn sopc(op: u32, src0: u32, src1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (src1 << 8) | src0
    }

    const fn sopp(op: u32, simm16: i16) -> u32 {
        0xBF80_0000 | (op << 16) | (simm16 as u16 as u32)
    }

    const OP_S_ADD_U32: u32 = 0x00;
    const OP_S_SUB_U32: u32 = 0x01;
    const OP_S_AND_B32: u32 = 0x0e;
    const OP_S_XOR_B32: u32 = 0x12;
    const OP_S_XOR_B64: u32 = 0x13;
    const OP_S_ANDN2_B32: u32 = 0x14;
    const OP_S_ANDN2_B64: u32 = 0x15;
    const OP_S_LSHL_B32: u32 = 0x1e;
    const OP_S_LSHL_B64: u32 = 0x1f;
    const OP_S_LSHR_B32: u32 = 0x20;
    const OP_S_MOV_B32: u32 = 0x03;
    const OP_S_MOV_B64: u32 = 0x04;
    const OP_S_FF1_B32: u32 = 0x13;
    const OP_S_FF1_B64: u32 = 0x14;
    const OP_S_CMP_EQ_U32: u32 = 0x06;
    const OP_S_CMP_GT_U32: u32 = 0x08;
    const OP_S_CMP_LT_U32: u32 = 0x0a;
    const OP_S_CMP_EQ_U64: u32 = 0x12;
    const OP_S_BRANCH: u32 = 0x02;
    const OP_S_CBRANCH_SCC0: u32 = 0x04;
    const OP_S_CBRANCH_SCC1: u32 = 0x05;

    #[test]
    fn ps_opt_3a_p0_1_andn2_ne_bit_stays_guarded_32_and_64() {
        // 32-bit `s_andn2_b32` + `m != bit`: when m == 0, bit = 1<<31, m & ~bit = 0, m != bit
        // stays TRUE forever -> infinite loop! MUST NOT elide guard.
        let andn2_32_ne_bit = [
            sop1(OP_S_MOV_B32, 10, 0),            // s10 = s0
            sop1(OP_S_FF1_B32, 11, 10),           // loop: s11 = ff1(s10)
            sop2(OP_S_LSHL_B32, 12, 0x81, 11),    // s12 = 1 << s11
            sop2(OP_S_ANDN2_B32, 13, 10, 12),     // s13 = s10 & ~s12
            sopc(OP_S_CMP_EQ_U32, 10, 12),        // scc = (s10 == s12)
            sop1(OP_S_MOV_B32, 10, 13),           // s10 = s13
            sopp(OP_S_CBRANCH_SCC0, -6),          // if s10 != s12 goto loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&andn2_32_ne_bit, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "32-bit s_andn2_b32 + m != bit loops forever at m==0");

        // Contrast: 32-bit `s_xor_b32` + `m != bit` terminates at m==0 in 2 steps -> MUST elide!
        let xor_32_ne_bit = [
            sop1(OP_S_MOV_B32, 10, 0),
            sop1(OP_S_FF1_B32, 11, 10),
            sop2(OP_S_LSHL_B32, 12, 0x81, 11),
            sop2(OP_S_XOR_B32, 13, 10, 12),
            sopc(OP_S_CMP_EQ_U32, 10, 12),
            sop1(OP_S_MOV_B32, 10, 13),
            sopp(OP_S_CBRANCH_SCC0, -6),
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&xor_32_ne_bit, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "32-bit s_xor_b32 + m != bit must remain proven");

        // Contrast: 32-bit `s_andn2_b32` + `back_v != 0` exits immediately at m==0 -> MUST elide!
        let andn2_32_ne_zero = [
            sop1(OP_S_MOV_B32, 10, 0),
            sop1(OP_S_FF1_B32, 11, 10),
            sop2(OP_S_LSHL_B32, 12, 0x81, 11),
            sop2(OP_S_ANDN2_B32, 10, 10, 12), // sets SCC = (s10 != 0)
            sopp(OP_S_CBRANCH_SCC1, -4),
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&andn2_32_ne_zero, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "32-bit s_andn2_b32 + m_next != 0 must be proven");

        // 64-bit `s_andn2_b64` + `m != bit`: infinite loop at m == 0! MUST NOT elide guard.
        let andn2_64_ne_bit = [
            sop1(OP_S_MOV_B64, 10, 0),            // s[10:11] = s[0:1]
            sop1(OP_S_FF1_B64, 14, 10),           // loop: s14 = ff1_b64(s[10:11])
            sop2(OP_S_LSHL_B64, 12, 0x81, 14),    // s[12:13] = 1 << s14
            sop2(OP_S_ANDN2_B64, 16, 10, 12),     // s[16:17] = s[10:11] & ~s[12:13]
            sopc(OP_S_CMP_EQ_U64, 10, 12),        // scc = (s[10:11] == s[12:13])
            sop1(OP_S_MOV_B64, 10, 16),           // s[10:11] = s[16:17]
            sopp(OP_S_CBRANCH_SCC0, -6),          // if m != bit goto loop
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&andn2_64_ne_bit, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "64-bit s_andn2_b64 + m != bit loops forever at m==0");

        // Contrast: 64-bit `s_xor_b64` + `m != bit` terminates at m==0 -> MUST elide!
        let xor_64_ne_bit = [
            sop1(OP_S_MOV_B64, 10, 0),
            sop1(OP_S_FF1_B64, 14, 10),
            sop2(OP_S_LSHL_B64, 12, 0x81, 14),
            sop2(OP_S_XOR_B64, 16, 10, 12),
            sopc(OP_S_CMP_EQ_U64, 10, 12),
            sop1(OP_S_MOV_B64, 10, 16),
            sopp(OP_S_CBRANCH_SCC0, -6),
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&xor_64_ne_bit, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "64-bit s_xor_b64 + m != bit must remain proven");
    }

    #[test]
    fn ps_opt_3a_p0_2_multi_backedge_dec_ugt_stays_guarded() {
        // Multi-backedge `Mode::Dec` with `CmpOp::Ugt`:
        // init = 4; branch on s0 == 0:
        //   edge A: s20 -= 1; if s20 >u 0 goto loop (individually valid for init=4, k=1)
        //   edge B: s20 -= 2; if s20 >u 0 goto loop (individually valid for init=4, 4 % 2 == 0)
        // Together: 4 - 1 = 3, 3 - 2 = 1, 1 - 2 = 0xFFFF_FFFF (>u 0!) -> infinite loop!
        let words = [
            sop1(OP_S_MOV_B32, 20, 0x84),        // 0: s20 = 4
            sopc(OP_S_CMP_EQ_U32, 0, 0x80),      // 1 (loop): scc = (s0 == 0)
            sopp(OP_S_CBRANCH_SCC1, 4),          // 2: if s0 == 0 goto edge_b (idx 7)
            sop2(OP_S_SUB_U32, 20, 20, 0x81),    // 3 (edge_a): s20 -= 1
            sopc(OP_S_CMP_GT_U32, 20, 0x80),     // 4: scc = (s20 >u 0)
            sopp(OP_S_CBRANCH_SCC1, -5),         // 5: if s20 >u 0 goto loop (idx 1)
            S_ENDPGM,                            // 6: exit A
            sop2(OP_S_SUB_U32, 20, 20, 0x82),    // 7 (edge_b): s20 -= 2
            sopc(OP_S_CMP_GT_U32, 20, 0x80),     // 8: scc = (s20 >u 0)
            sopp(OP_S_CBRANCH_SCC1, -9),         // 9: if s20 >u 0 goto loop (idx 1)
            S_ENDPGM,                            // 10: exit B
        ];
        let (n_hdr, proven) = run_proof(&words, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(
            proven.len(),
            0,
            "multi-backedge dec Ugt (k=1 + k=2) can underflow and MUST stay guarded"
        );
    }

    #[test]
    fn ps_opt_3a_p0_3_64bit_swapped_and_duplicated_halves_stay_guarded() {
        // 1. Swapped halves on `s_xor_b64` result: s10 <- s17 (hi), s11 <- s16 (lo)!
        let swapped_xor = [
            sop1(OP_S_MOV_B64, 10, 0),
            sop1(OP_S_FF1_B64, 14, 10),
            sop2(OP_S_LSHL_B64, 12, 0x81, 14),
            sop2(OP_S_XOR_B64, 16, 10, 12), // sets SCC = (s[16:17] != 0)
            sop1(OP_S_MOV_B32, 10, 17),     // SWAPPED: lo <- hi!
            sop1(OP_S_MOV_B32, 11, 16),     // SWAPPED: hi <- lo!
            sopp(OP_S_CBRANCH_SCC1, -6),
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&swapped_xor, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "swapped 64-bit xor halves MUST stay guarded");

        // 2. Duplicated low half on `s_xor_b64` result: s10 <- s16 (lo), s11 <- s16 (lo)!
        let dup_xor = [
            sop1(OP_S_MOV_B64, 10, 0),
            sop1(OP_S_FF1_B64, 14, 10),
            sop2(OP_S_LSHL_B64, 12, 0x81, 14),
            sop2(OP_S_XOR_B64, 16, 10, 12),
            sop1(OP_S_MOV_B32, 10, 16),
            sop1(OP_S_MOV_B32, 11, 16), // DUPLICATED lo into hi!
            sopp(OP_S_CBRANCH_SCC1, -6),
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&dup_xor, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "duplicated 64-bit xor halves MUST stay guarded");

        // 2b. Duplicated low half + swapped halves on `s_xor_b64` with `Cmp64::NePair` (`m != bit`),
        //     where the exit condition compares `(iv, bit_pair)` rather than `(bl, bh)` so ONLY the
        //     64-bit SOP destination `(S(code), S(code + 1))` role check rejects it!
        let swapped_xor_ne_pair = [
            sop1(OP_S_MOV_B64, 10, 0),
            sop1(OP_S_FF1_B64, 14, 10),
            sop2(OP_S_LSHL_B64, 12, 0x81, 14),
            sop2(OP_S_XOR_B64, 16, 10, 12),
            sopc(OP_S_CMP_EQ_U64, 10, 12),
            sop1(OP_S_MOV_B32, 10, 17), // SWAPPED: lo <- hi!
            sop1(OP_S_MOV_B32, 11, 16), // SWAPPED: hi <- lo!
            sopp(OP_S_CBRANCH_SCC0, -7),
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&swapped_xor_ne_pair, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "swapped 64-bit xor halves with m != bit MUST stay guarded");

        let dup_xor_ne_pair = [
            sop1(OP_S_MOV_B64, 10, 0),
            sop1(OP_S_FF1_B64, 14, 10),
            sop2(OP_S_LSHL_B64, 12, 0x81, 14),
            sop2(OP_S_XOR_B64, 16, 10, 12),
            sopc(OP_S_CMP_EQ_U64, 10, 12),
            sop1(OP_S_MOV_B32, 10, 16),
            sop1(OP_S_MOV_B32, 11, 16), // DUPLICATED lo into hi!
            sopp(OP_S_CBRANCH_SCC0, -7),
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&dup_xor_ne_pair, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "duplicated 64-bit xor halves with m != bit MUST stay guarded");

        // 3. Swapped halves on `s_lshl_b64` bitmask: s12 <- s17 (hi), s13 <- s16 (lo)!
        let swapped_lshl = [
            sop1(OP_S_MOV_B64, 10, 0),
            sop1(OP_S_FF1_B64, 14, 10),
            sop2(OP_S_LSHL_B64, 16, 0x81, 14),
            sop1(OP_S_MOV_B32, 12, 17), // SWAPPED: bit.lo <- lshl.hi!
            sop1(OP_S_MOV_B32, 13, 16), // SWAPPED: bit.hi <- lshl.lo!
            sop2(OP_S_XOR_B64, 10, 10, 12),
            sopp(OP_S_CBRANCH_SCC1, -6),
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&swapped_lshl, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "swapped 64-bit lshl halves MUST stay guarded");

        // 4. Duplicated half on `s_lshl_b64` bitmask: s12 <- s16 (lo), s13 <- s16 (lo)!
        let dup_lshl = [
            sop1(OP_S_MOV_B64, 10, 0),
            sop1(OP_S_FF1_B64, 14, 10),
            sop2(OP_S_LSHL_B64, 16, 0x81, 14),
            sop1(OP_S_MOV_B32, 12, 16),
            sop1(OP_S_MOV_B32, 13, 16), // DUPLICATED!
            sop2(OP_S_XOR_B64, 10, 10, 12),
            sopp(OP_S_CBRANCH_SCC1, -6),
            S_ENDPGM,
        ];
        let (n_hdr, proven) = run_proof(&dup_lshl, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 0, "duplicated 64-bit lshl halves MUST stay guarded");
    }

    #[test]
    fn ps_opt_3a_p1_1_multi_backedge_inc_and_bitclear_and_pretest_and_budget() {
        // 1. Multi-backedge Inc with alternating k=1 (< 128) and k=128 (< 16384):
        //    Can take k=1 127 times then k=128 127 times = 254 trips > 128! MUST stay guarded.
        let bad_multi_inc = [
            sop1(OP_S_MOV_B32, 20, 0x80),           // 0: s20 = 0
            sopc(OP_S_CMP_EQ_U32, 0, 0x80),         // 1 (loop): scc = (s0 == 0)
            sopp(OP_S_CBRANCH_SCC1, 5),             // 2: goto edge_b (idx 8)
            sop2(OP_S_ADD_U32, 20, 20, 0x81),       // 3 (edge_a): s20 += 1
            sopc(OP_S_CMP_LT_U32, 20, 0xFF), 128,   // 4-5: s20 < 128
            sopp(OP_S_CBRANCH_SCC1, -6),            // 6: goto loop (idx 1)
            S_ENDPGM,                               // 7
            sop2(OP_S_ADD_U32, 20, 20, 0xFF), 128,  // 8-9 (edge_b): s20 += 128
            sopc(OP_S_CMP_LT_U32, 20, 0xFF), 16384, // 10-11: s20 < 16384
            sopp(OP_S_CBRANCH_SCC1, -12),           // 12: goto loop (idx 1)
            S_ENDPGM,                               // 13
        ];
        let (n_hdr, proven) = run_proof(&bad_multi_inc, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(
            proven.len(),
            0,
            "multi-backedge inc with mismatched bounds (k=1 <128, k=128 <16384) MUST stay guarded"
        );

        // Valid multi-backedge Inc with shared bound `< 64` (k=1 and k=2): total <= 64 <= 128!
        let good_multi_inc = [
            sop1(OP_S_MOV_B32, 20, 0x80),      // 0: s20 = 0
            sopc(OP_S_CMP_EQ_U32, 0, 0x80),    // 1 (loop)
            sopp(OP_S_CBRANCH_SCC1, 4),        // 2: goto edge_b (idx 7)
            sop2(OP_S_ADD_U32, 20, 20, 0x81),  // 3: s20 += 1
            sopc(OP_S_CMP_LT_U32, 20, 0xC0),   // 4: s20 < 64
            sopp(OP_S_CBRANCH_SCC1, -5),       // 5: goto loop (idx 1)
            S_ENDPGM,                          // 6
            sop2(OP_S_ADD_U32, 20, 20, 0x82),  // 7: s20 += 2
            sopc(OP_S_CMP_LT_U32, 20, 0xC0),   // 8: s20 < 64
            sopp(OP_S_CBRANCH_SCC1, -9),       // 9: goto loop (idx 1)
            S_ENDPGM,                          // 10
        ];
        let (n_hdr, proven) = run_proof(&good_multi_inc, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(proven.len(), 1, "shared-bound multi-backedge inc <= 64 should be proven");

        // 2. Multi-backedge BitClear mixing BitPop (`m & (m - 1)`) and BitShift (`m >> 1`):
        //    Can take 31 popcount clears + 32 shifts = 63 trips > 32! MUST stay guarded.
        let mixed_bitclear = [
            sop1(OP_S_MOV_B32, 10, 0),          // 0: s10 = s0
            sopc(OP_S_CMP_EQ_U32, 1, 0x80),     // 1 (loop): scc = (s1 == 0)
            sopp(OP_S_CBRANCH_SCC1, 4),         // 2: goto edge_shift (idx 7)
            sop2(OP_S_SUB_U32, 11, 10, 0x81),   // 3 (edge_pop): s11 = s10 - 1
            sop2(OP_S_AND_B32, 10, 10, 11),     // 4: s10 = s10 & s11; scc = (s10 != 0)
            sopp(OP_S_CBRANCH_SCC1, -5),        // 5: goto loop (idx 1)
            S_ENDPGM,                           // 6
            sop2(OP_S_LSHR_B32, 10, 10, 0x81),  // 7 (edge_shift): s10 >>= 1; scc = (s10 != 0)
            sopp(OP_S_CBRANCH_SCC1, -8),        // 8: goto loop (idx 1)
            S_ENDPGM,                           // 9
        ];
        let (n_hdr, proven) = run_proof(&mixed_bitclear, 128);
        assert_eq!(n_hdr, 1);
        assert_eq!(
            proven.len(),
            0,
            "mixing BitPop and BitShift across back-edges MUST stay guarded"
        );

        // 3. PreTest bit-clear off-by-1 (32-bit and 64-bit):
        //    32-bit PreTest takes up to 32 back-edges (33 header visits) -> NOT elided at limit=32,
        //    elided at limit=33!
        let pretest_32 = [
            sop1(OP_S_MOV_B32, 10, 0),        // 0: s10 = s0
            sopc(OP_S_CMP_EQ_U32, 10, 0x80),  // 1 (header): scc = (s10 == 0)
            sopp(OP_S_CBRANCH_SCC1, 3),       // 2: if s10 == 0 goto exit (idx 6)
            sop2(OP_S_SUB_U32, 11, 10, 0x81), // 3 (body): s11 = s10 - 1
            sop2(OP_S_AND_B32, 10, 10, 11),   // 4: s10 = s10 & s11
            sopp(OP_S_BRANCH, -5),            // 5: goto header (idx 1)
            S_ENDPGM,                         // 6: exit
        ];
        let (n_hdr, p32) = run_proof(&pretest_32, 32);
        assert_eq!(n_hdr, 1);
        assert_eq!(p32.len(), 0, "32-bit PreTest bit-clear takes 32 back-edges -> blocked at limit=32");
        let (_, p33) = run_proof(&pretest_32, 33);
        assert_eq!(p33.len(), 1, "32-bit PreTest bit-clear must be proven at limit=33");

        //    64-bit PreTest takes up to 64 back-edges (65 header visits) -> NOT elided at limit=64,
        //    elided at limit=65!
        let pretest_64 = [
            sop1(OP_S_MOV_B64, 10, 0),         // 0: s[10:11] = s[0:1]
            sopc(OP_S_CMP_EQ_U64, 10, 0x80),   // 1 (header): scc = (s[10:11] == 0)
            sopp(OP_S_CBRANCH_SCC1, 4),        // 2: if 0 goto exit (idx 7)
            sop1(OP_S_FF1_B64, 14, 10),        // 3 (body): s14 = ff1_b64(s[10:11])
            sop2(OP_S_LSHL_B64, 12, 0x81, 14), // 4: s[12:13] = 1 << s14
            sop2(OP_S_XOR_B64, 10, 10, 12),    // 5: s[10:11] ^= s[12:13]
            sopp(OP_S_BRANCH, -6),             // 6: goto header (idx 1)
            S_ENDPGM,                          // 7: exit
        ];
        let (n_hdr, p64) = run_proof(&pretest_64, 64);
        assert_eq!(n_hdr, 1);
        assert_eq!(p64.len(), 0, "64-bit PreTest bit-clear takes 64 back-edges -> blocked at limit=64");
        let (_, p65) = run_proof(&pretest_64, 65);
        assert_eq!(p65.len(), 1, "64-bit PreTest bit-clear must be proven at limit=65");

        // 4. Nested bounded loops respecting pixel `PIXEL_BACK_EDGE_BUDGET = 1024`:
        //    outer=64, inner=32 -> cumulative 64 * (1 + 32) = 2112 > 1024:
        //    inner IS elided, outer MUST keep its guard!
        let nested_over_budget = [
            sop1(OP_S_MOV_B32, 20, 0x80),     // 0: s20 = 0
            sop1(OP_S_MOV_B32, 21, 0x80),     // 1 (outer): s21 = 0
            sop2(OP_S_ADD_U32, 21, 21, 0x81), // 2 (inner): s21 += 1
            sopc(OP_S_CMP_LT_U32, 21, 0xA0),  // 3: s21 < 32
            sopp(OP_S_CBRANCH_SCC1, -3),      // 4: goto inner (idx 2)
            sop2(OP_S_ADD_U32, 20, 20, 0x81), // 5: s20 += 1
            sopc(OP_S_CMP_LT_U32, 20, 0xC0),  // 6: s20 < 64
            sopp(OP_S_CBRANCH_SCC1, -7),      // 7: goto outer (idx 1)
            S_ENDPGM,                         // 8
        ];
        let (n_hdr, proven_over) = run_proof(&nested_over_budget, 128);
        assert_eq!(n_hdr, 2);
        assert_eq!(
            proven_over.len(),
            1,
            "outer=64 * (1 + inner=32) = 2112 > 1024: only inner may be elided, outer stays guarded"
        );

        //    outer=16, inner=32 -> cumulative 16 * (1 + 32) = 528 <= 1024:
        //    BOTH inner and outer are safely elided!
        let nested_within_budget = [
            sop1(OP_S_MOV_B32, 20, 0x80),     // 0: s20 = 0
            sop1(OP_S_MOV_B32, 21, 0x80),     // 1 (outer): s21 = 0
            sop2(OP_S_ADD_U32, 21, 21, 0x81), // 2 (inner): s21 += 1
            sopc(OP_S_CMP_LT_U32, 21, 0xA0),  // 3: s21 < 32
            sopp(OP_S_CBRANCH_SCC1, -3),      // 4: goto inner (idx 2)
            sop2(OP_S_ADD_U32, 20, 20, 0x81), // 5: s20 += 1
            sopc(OP_S_CMP_LT_U32, 20, 0x90),  // 6: s20 < 16
            sopp(OP_S_CBRANCH_SCC1, -7),      // 7: goto outer (idx 1)
            S_ENDPGM,                         // 8
        ];
        let (n_hdr, proven_ok) = run_proof(&nested_within_budget, 128);
        assert_eq!(n_hdr, 2);
        assert_eq!(
            proven_ok.len(),
            2,
            "outer=16 * (1 + inner=32) = 528 <= 1024: both inner and outer should be elided"
        );
    }
}
