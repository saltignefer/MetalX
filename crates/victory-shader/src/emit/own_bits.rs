//! Wave ORs that only steer a loop over each lane's own bits.
//!
//! The title's light loops are "scalarised": the lanes' light masks are ORed over the wave and
//! the wave walks the set bits of the result together, each lane working only where its own
//! mask has the bit:
//!
//! ```text
//! merged = WaveActiveBitOr(mask);            // over the lanes that run
//! while (merged != 0) {
//!     bit = firstbitlow(merged);
//!     if (mask & (1 << bit)) { ... }         // the body
//!     merged ^= 1 << bit;
//! }
//! ```
//!
//! A console wave64 program in two host waves of 32 cannot exchange the halves' ORs where not
//! every lane runs (a group barrier must be reached by every thread). It does not have to: as
//! one thread runs it, the loop visits the bits of `merged` in rising order and does something
//! only at the bits of the thread's own mask, so any `merged` that holds the thread's own bits
//! gives that thread the same run. The host wave's own OR is such a value.
//!
//! That holds only if the OR is used for nothing else, and if a round of the loop at a bit the
//! thread does not have leaves nothing behind. [`find`] proves both for each wave OR, with no
//! instruction sequence taken on trust:
//!
//! - the OR and what derives from it as "the bits still to visit" (copies, the loop's join, the
//!   first-lane read of it, the set less the visited bit) are read only by the loop's own
//!   steps: the test for an empty set, the lowest set bit, the removal of that bit, the test
//!   that ends the loop;
//! - the lane's test is its own bit of the very value that was ORed, and "the body" is what a
//!   lane only reaches with that test true in the same round;
//! - outside the body the loop has no side effect and no cross-lane step, writes nothing that
//!   is read after the loop or carried into a later round, and is left only by the test for
//!   "no bits left";
//! - no lane mask that depends on the test is used outside the round that made it.
//!
//! Anything else is refused there as before ("a wave reduction where not every lane runs") and
//! left to the forms of the program in which every lane runs that code (`emit`'s retries: the
//! skips left out, the branches around it taken wave-wide), where the halves do exchange.
//! `VICTORY_WAVE_OWN_BITS=0` turns this off.

use crate::fxhash::{FxHashMap, FxHashSet};

use super::wave::{self, Op, Shape};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};

type Why = &'static str;

const USED: Why = "a wave OR used as data";
const NO_LOOP: Why = "a wave OR that steers no loop over its bits";
const SHAPE: Why = "a loop over a wave OR's bits of another shape";
const TEST: Why = "a loop over a wave OR's bits whose lanes do not test their own bit";
const LEAVES: Why = "a value of a round over a wave OR's bits that outlives the round";
const EFFECT: Why = "an effect in a loop over a wave OR's bits outside the lanes' own bits";
const CROSS: Why = "a cross-lane step in a loop over a wave OR's bits outside the lanes' own bits";
const EXIT: Why = "a loop over a wave OR's bits left another way";
const STALE: Why = "a lane's own-bit test used outside its round";
const MASK: Why = "a wave OR over a mask a running lane may be outside";

/// What [`find`] proved.
#[derive(Debug, Default)]
pub(super) struct OwnBits {
    /// Wave ORs (the values their sections leave) a host wave may take over its own lanes.
    pub totals: FxHashSet<Value>,
    /// VGPR values of those loops that every lane of a host wave holds alike (the bits still
    /// to visit): a first-lane read of one is the lane's own value.
    pub alike: FxHashSet<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum User {
    Inst(usize, usize),
    Phi(usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arg {
    Val(Value),
    K(u32),
    Other,
}

struct Ctx<'a> {
    p: &'a Program,
    st: &'a Structured,
    users: FxHashMap<Value, Vec<User>>,
    /// The instruction writing each value.
    def: FxHashMap<Value, (usize, usize)>,
    /// Values an instruction reads, directly or through joins.
    live: FxHashSet<Value>,
    idom: Vec<usize>,
    sections: Vec<FxHashMap<usize, wave::Section>>,
}

/// The values instruction `i` of block `b` uses: what its operands read, without EXEC (lane
/// masks are followed as booleans) and without the old value of a VGPR it writes, which only
/// lanes outside a guard keep.
fn used(p: &Program, st: &Structured, b: usize, i: usize) -> Vec<Value> {
    let inst = &p.blocks[b].insts[i];
    let ops = crate::ir::operand_reads(p, inst);
    let guarded = st.guards[b][i].is_some();
    inst.reads
        .iter()
        .filter(|&&(r, _)| match r {
            Reg::S(c) if c == EXEC || c == EXEC + 1 => false,
            Reg::V(_) => ops.contains(&r) || guarded,
            _ => true,
        })
        .map(|r| r.1)
        .collect()
}

fn value(inst: &Inst, op: &Operand) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

/// The sources of a scalar or unmodified vector operation.
fn args(inst: &Inst) -> Vec<Arg> {
    let src: &[Operand] = match &inst.fields {
        Fields::Sop { src, .. } => src,
        Fields::Valu(v)
            if v.dpp.is_none()
                && v.sdwa.is_none()
                && v.abs == 0
                && v.neg == 0
                && !v.clamp
                && v.omod == 0 =>
        {
            &v.src
        }
        _ => &[],
    };
    src.iter()
        .map(|o| match (value(inst, o), o) {
            (Some(v), _) => Arg::Val(v),
            (None, &Operand::Const(c)) => crate::resource::inline(c).map_or(Arg::Other, Arg::K),
            (None, &Operand::Literal(x)) => Arg::K(x),
            _ => Arg::Other,
        })
        .collect()
}

/// The other source of a two-source operation that reads `a`.
fn other(inst: &Inst, a: Value) -> Option<Arg> {
    match args(inst)[..] {
        [Arg::Val(x), o] if x == a => Some(o),
        [o, Arg::Val(x)] if x == a => Some(o),
        _ => None,
    }
}

/// The scalar (not SCC) or vector dword an instruction writes, if it writes one.
fn result(inst: &Inst) -> Option<Value> {
    let mut w = inst.writes.iter().filter(|w| w.0 != Reg::Scc);
    match (w.next(), w.next()) {
        (Some(&(_, v)), None) => Some(v),
        _ => None,
    }
}

/// Whether `inst` writes all 32 bits of VGPR `reg` in every active lane without reading `reg`
/// as a source operand (plain 32/64-bit VALU or whole-dword buffer/image load).
fn vgpr_overwrites(inst: &Inst, reg: Reg) -> bool {
    let Reg::V(r) = reg else { return false };
    if inst.write(reg).is_none() {
        return false;
    }
    let holds = |op: &Operand| {
        matches!(*op, Operand::Vector { reg, dwords } if (reg..reg.saturating_add(dwords.max(1))).contains(&r))
    };
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(valu) => {
            const WHOLE: [&str; 8] = ["_f32", "_u32", "_i32", "_b32", "_f64", "_u64", "_i64", "_b64"];
            const READS_DST: [&str; 12] = [
                "mac", "madak", "madmk", "fmaak", "fmamk", "dot", "swap", "lane", "movrel",
                "interp", "pk", "16",
            ];
            valu.sdwa.is_none()
                && valu.dpp.is_none()
                && valu.opsel == 0
                && WHOLE.iter().any(|t| name.ends_with(t))
                && !READS_DST.iter().any(|x| name.contains(x))
                && valu.dst.as_ref().is_some_and(holds)
                && !valu.src.iter().any(holds)
        }
        Fields::Buffer { data: Some(data), addr, rsrc, soffset, format: None, lds: false, tfe: false, .. } => {
            matches!(name, "buffer_load_dword" | "buffer_load_dwordx2" | "buffer_load_dwordx3" | "buffer_load_dwordx4")
                && holds(data)
                && ![addr, rsrc, soffset].into_iter().any(holds)
        }
        Fields::Image { data, addr, rsrc, sampler, d16: false, tfe: false, lwe: false, .. } => {
            ["image_load", "image_sample", "image_gather4"].iter().any(|x| name.starts_with(x))
                && !name.contains("pck")
                && holds(data)
                && !addr.iter().chain([rsrc]).chain(sampler).any(holds)
        }
        _ => false,
    }
}

/// The same test as `wave_local`'s and `Lower::inst`'s `effect`, and the messages a program
/// sends.
fn effect(inst: &Inst) -> bool {
    let name = inst.name();
    matches!(inst.fields, Fields::Exp { .. })
        || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
        || name.contains("store")
        || name.contains("atomic")
        || matches!(inst.fields, Fields::Ds { .. })
            && !(name.starts_with("ds_read") || name.starts_with("ds_swizzle") || name.contains("permute"))
        || matches!(name, "s_barrier" | "s_sendmsg" | "s_sendmsghalt")
}

impl Ctx<'_> {
    fn new<'a>(p: &'a Program, st: &'a Structured) -> Ctx<'a> {
        let mut users: FxHashMap<Value, Vec<User>> = FxHashMap::default();
        let mut def = FxHashMap::default();
        let mut live: FxHashSet<Value> = FxHashSet::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (k, phi) in block.phis.iter().enumerate() {
                for &a in &phi.args {
                    users.entry(a).or_default().push(User::Phi(b, k));
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for v in used(p, st, b, i) {
                    users.entry(v).or_default().push(User::Inst(b, i));
                    live.insert(v);
                }
                for &(_, w) in &inst.writes {
                    def.insert(w, (b, i));
                }
            }
        }
        // through joins
        let mut changed = true;
        while changed {
            changed = false;
            for block in &p.blocks {
                for phi in &block.phis {
                    if live.contains(&phi.value) {
                        for &a in &phi.args {
                            changed |= live.insert(a);
                        }
                    }
                }
            }
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (n, &b) in order.iter().enumerate() {
            index[b] = n;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &index);
        let sections = (0..p.blocks.len()).map(|b| wave::sections(p, b)).collect();
        Ctx {
            p,
            st,
            users,
            def,
            live,
            idom,
            sections,
        }
    }

    fn inst(&self, u: (usize, usize)) -> &Inst {
        &self.p.blocks[u.0].insts[u.1]
    }

    fn at(&self, u: (usize, usize)) -> usize {
        self.inst(u).machine.offset
    }

    /// Whether block `a` dominates block `b`.
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            let d = self.idom.get(b).copied().unwrap_or(usize::MAX);
            if d == b || d == usize::MAX {
                return false;
            }
            b = d;
        }
    }

    fn readers(&self, v: Value) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self
            .users
            .get(&v)
            .into_iter()
            .flatten()
            .filter_map(|u| match *u {
                User::Inst(b, i) => Some((b, i)),
                User::Phi(..) => None,
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The joins reading `v` whose value something reads.
    fn joins(&self, v: Value) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self
            .users
            .get(&v)
            .into_iter()
            .flatten()
            .filter_map(|u| match *u {
                User::Phi(b, k) if self.live.contains(&self.p.blocks[b].phis[k].value) => Some((b, k)),
                _ => None,
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The loop of header `h`: the blocks that reach one of its back edges without passing it.
    fn natural_loop(&self, h: usize) -> Vec<bool> {
        let mut inside = vec![false; self.p.blocks.len()];
        let mut work: Vec<usize> = self.p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| self.dominates(h, q))
            .collect();
        if work.is_empty() {
            return inside;
        }
        inside[h] = true;
        while let Some(b) = work.pop() {
            if inside[b] {
                continue;
            }
            inside[b] = true;
            work.extend(self.p.blocks[b].preds.iter().copied());
        }
        inside
    }

    /// Whether `b` holds only in lanes where `a` does.
    fn implied(&self, b: Bool, a: Atom, memo: &mut FxHashMap<Bool, bool>) -> bool {
        if b == Bool::FALSE {
            return true;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let r = match self.st.bools.node(b) {
            None => false,
            Some((x, lo, _)) if x == a => lo == Bool::FALSE,
            Some((_, lo, hi)) => self.implied(lo, a, memo) && self.implied(hi, a, memo),
        };
        memo.insert(b, r);
        r
    }

    /// The conditional branch reading `scc`, as (its place, the block it goes to when SCC is
    /// set, the other one).
    fn branch(&self, scc: Value) -> Option<((usize, usize), usize, usize)> {
        let [u] = self.readers(scc)[..] else {
            return None;
        };
        let Exit::Branch { taken, not_taken } = self.p.blocks[u.0].exit else {
            return None;
        };
        if u.1 + 1 != self.p.blocks[u.0].insts.len() {
            return None;
        }
        match self.inst(u).name() {
            "s_cbranch_scc1" => Some((u, taken, not_taken)),
            "s_cbranch_scc0" => Some((u, not_taken, taken)),
            _ => None,
        }
    }

    /// Proves that a VGPR value `w` written outside the own-bit body is never actually read as an
    /// operand past the same round (it only survives into phis as the dead lane-passthrough of
    /// later guarded whole-dword overwrites).
    fn vgpr_dead_past_round(&self, w: Value, lp: &[bool], pre: &[bool]) -> bool {
        let p = self.p;
        let st = self.st;
        if p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            let n = i.name();
            n.starts_with("v_movrel") || n.starts_with("v_swaprel")
        }) {
            return false;
        }
        // `overwritten[v]` holds guards `G` such that every lane where ANY `g in G` is true has
        // already overwritten `w` along every tainted path reaching `v`.
        let mut overwritten: FxHashMap<Value, Vec<Bool>> = FxHashMap::from_iter([(w, Vec::new())]);
        let mut work: Vec<Value> = vec![w];
        let mut steps = 0usize;
        let limit = 64 * (p.blocks.len() + 16);
        while let Some(v) = work.pop() {
            steps += 1;
            if steps > limit {
                return false;
            }
            let guards_v = overwritten[&v].clone();
            for user in self.users.get(&v).into_iter().flatten() {
                match *user {
                    User::Phi(b2, k2) => {
                        let phi = &p.blocks[b2].phis[k2];
                        let pv = phi.value;
                        if !self.live.contains(&pv) {
                            continue;
                        }
                        // Across a back-edge (phi block dominates the incoming predecessor),
                        // a guard formula `Lane(c)` from iteration `k` cannot cover a recomputed
                        // `Lane(c)` in iteration `k+1`, so merge an empty guard set.
                        let via_back_edge = p.blocks[b2]
                            .preds
                            .iter()
                            .zip(&phi.args)
                            .any(|(&pred, &arg)| arg == v && self.dominates(b2, pred));
                        let incoming: &[Bool] = if via_back_edge { &[] } else { &guards_v };
                        let merged = match overwritten.get(&pv) {
                            None => Some(incoming.to_vec()),
                            Some(old) => {
                                let inter: Vec<Bool> =
                                    old.iter().copied().filter(|g| incoming.contains(g)).collect();
                                (inter.len() != old.len()).then_some(inter)
                            }
                        };
                        if let Some(next_g) = merged {
                            overwritten.insert(pv, next_g);
                            work.push(pv);
                        }
                    }
                    User::Inst(b2, i2) => {
                        let inst2 = self.inst((b2, i2));
                        let ops = crate::ir::operand_reads(p, inst2);
                        let name2 = inst2.name();
                        let is_cross = name2.starts_with("ds_swizzle")
                            || name2.contains("permute")
                            || name2.starts_with("v_mbcnt")
                            || name2.contains("lane")
                            || matches!(&inst2.fields, Fields::Valu(fv) if fv.dpp.is_some());
                        for &(r2, rv) in &inst2.reads {
                            if rv != v {
                                continue;
                            }
                            if !matches!(r2, Reg::V(_)) {
                                return false;
                            }
                            if ops.contains(&r2) {
                                // Real operand read: allowed directly on `w` inside the same round,
                                // or if every reading lane was provably overwritten by `guards_v`.
                                if v == w && (lp[b2] || pre[b2]) && !is_cross {
                                    continue;
                                }
                                let active = if is_cross {
                                    Bool::TRUE
                                } else {
                                    st.guards[b2][i2].unwrap_or(st.reach[b2])
                                };
                                let mut query: Vec<(Bool, bool)> = Vec::with_capacity(guards_v.len() + 1);
                                query.push((active, true));
                                for &g in &guards_v {
                                    query.push((g, false));
                                }
                                if st.bools.meet(&query) {
                                    return false;
                                }
                            } else {
                                // Not an operand read: old VGPR value carried past a guarded write.
                                let Some(out) = inst2.write(r2) else {
                                    return false;
                                };
                                let Some(g) = st.guards[b2][i2] else {
                                    // Unguarded whole overwrite kills `w` completely.
                                    if vgpr_overwrites(inst2, r2) {
                                        continue;
                                    }
                                    return false;
                                };
                                let mut next_g = guards_v.clone();
                                if vgpr_overwrites(inst2, r2) && next_g.len() < 8 && !next_g.contains(&g) {
                                    next_g.push(g);
                                }
                                let merged = match overwritten.get(&out) {
                                    None => Some(next_g),
                                    Some(old) => {
                                        let inter: Vec<Bool> = old
                                            .iter()
                                            .copied()
                                            .filter(|x| next_g.contains(x))
                                            .collect();
                                        (inter.len() != old.len()).then_some(inter)
                                    }
                                };
                                if let Some(m) = merged {
                                    overwritten.insert(out, m);
                                    work.push(out);
                                }
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// One wave OR `t` of `x` over the lanes of `mask`, left by a section of block `sb`: the
    /// VGPR values its loop keeps alike, or where and why it is not such a loop.
    fn site(&self, sb: usize, t: Value, x: Value, mask: Value) -> Result<Vec<Value>, (usize, Why)> {
        let p = self.p;
        let st = self.st;
        let n = p.blocks.len();
        let here = p.blocks[sb].offset;
        let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
        // every lane that runs the section is one of the lanes ORed
        let &mb = st.masks.get(&mask).ok_or((here, MASK))?;
        if st.bools.meet(&[(st.reach[sb], true), (mb, false)]) {
            return Err((here, MASK));
        }
        // ---- the bits still to visit, and the loop's own steps ----
        let mut rem: FxHashSet<Value> = FxHashSet::from_iter([t]);
        let mut pattern: FxHashSet<(usize, usize)> = FxHashSet::default();
        let mut alike: Vec<Value> = Vec::new();
        // an unguarded copy
        let copy = |u: (usize, usize)| -> Option<Value> {
            let i = self.inst(u);
            (matches!(i.name(), "v_mov_b32" | "s_mov_b32") && args(i).len() == 1 && st.guards[u.0][u.1].is_none())
                .then(|| result(i))
                .flatten()
        };
        let mut init = vec![t];
        // (SCC, whether it is set when the OR is empty)
        let mut zero: Option<(Value, bool)> = None;
        for u in self.readers(t) {
            let i = self.inst(u);
            let name = i.name();
            if matches!(name, "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32")
                && other(i, t) == Some(Arg::K(0))
                && zero.is_none()
                && let Some(scc) = i.write(Reg::Scc)
            {
                zero = Some((scc, name.contains("_eq_")));
                rem.insert(scc);
            } else if let Some(w) = copy(u) {
                init.push(w);
                rem.insert(w);
                if matches!(i.writes[0].0, Reg::V(_)) {
                    alike.push(w);
                }
            } else {
                return Err((self.at(u), USED));
            }
            pattern.insert(u);
        }
        // the loop's join of them
        let mut join: Option<(usize, usize)> = None;
        for &v in &init {
            if v != t
                && let Some(&u) = self.readers(v).first()
            {
                return Err((self.at(u), USED));
            }
            for j in self.joins(v) {
                if join.is_some_and(|q| q != j) {
                    return Err((p.blocks[j.0].offset, USED));
                }
                join = Some(j);
            }
        }
        let (h, k) = join.ok_or((here, NO_LOOP))?;
        let phi = &p.blocks[h].phis[k];
        let r = phi.value;
        rem.insert(r);
        let head = p.blocks[h].offset;
        let lp = self.natural_loop(h);
        if !lp[h] || lp[sb] {
            return Err((head, NO_LOOP));
        }
        // the set as a scalar: the first lane's copy of it
        let cur = if matches!(phi.reg, Reg::V(_)) {
            alike.push(r);
            let [u] = self.readers(r)[..] else {
                return Err((head, USED));
            };
            let i = self.inst(u);
            if i.name() != "v_readfirstlane_b32" || args(i).len() != 1 || !lp[u.0] {
                return Err((self.at(u), USED));
            }
            pattern.insert(u);
            let c = result(i).ok_or((self.at(u), SHAPE))?;
            if !self.joins(r).is_empty() {
                return Err((head, USED));
            }
            c
        } else {
            r
        };
        rem.insert(cur);
        // its lowest bit, the set without it, the tests for "that was the last"
        let mut idx: Option<Value> = None;
        let mut next: Option<(Value, Value)> = None;
        // (SCC, whether it is set while bits remain)
        let mut more: Vec<(Value, bool)> = Vec::new();
        let mut bits: Vec<Value> = Vec::new();
        for u in self.readers(cur) {
            let i = self.inst(u);
            let name = i.name();
            if !lp[u.0] {
                return Err((self.at(u), USED));
            }
            match (name, &args(i)[..]) {
                ("s_ff1_i32_b32", [Arg::Val(_)]) if idx.is_none() => idx = result(i),
                ("s_xor_b32", _) | ("s_andn2_b32", [Arg::Val(_), Arg::Val(_)]) if next.is_none() => {
                    let bit = match (name, &args(i)[..]) {
                        ("s_andn2_b32", [Arg::Val(c), Arg::Val(b)]) if *c == cur && *b != cur => *b,
                        ("s_xor_b32", _) => match other(i, cur) {
                            Some(Arg::Val(b)) if b != cur => b,
                            _ => return Err((self.at(u), USED)),
                        },
                        _ => return Err((self.at(u), USED)),
                    };
                    let w = result(i).ok_or((self.at(u), SHAPE))?;
                    next = Some((w, bit));
                    bits.push(bit);
                    if let Some(scc) = i.write(Reg::Scc) {
                        more.push((scc, true));
                        rem.insert(scc);
                    }
                }
                ("s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32", _) => {
                    let (Some(Arg::Val(b)), Some(scc)) = (other(i, cur), i.write(Reg::Scc)) else {
                        return Err((self.at(u), USED));
                    };
                    bits.push(b);
                    more.push((scc, name.contains("_lg_")));
                    rem.insert(scc);
                }
                _ => return Err((self.at(u), USED)),
            }
            pattern.insert(u);
        }
        if cur != r && !self.joins(cur).is_empty() {
            return Err((head, USED));
        }
        let (Some(idx), Some((nx, bit))) = (idx, next) else {
            return Err((head, SHAPE));
        };
        if bits.iter().any(|&b| b != bit) {
            return Err((head, SHAPE));
        }
        // the bit: 1 shifted by the lowest set bit's number (a shift takes five bits of it)
        let made = |v: Value| self.def.get(&v).map(|&u| (u, self.inst(u)));
        let shifted = match made(bit) {
            Some((u, i)) if i.name() == "s_lshl_b32" && lp[u.0] => match args(i)[..] {
                [Arg::K(1), Arg::Val(sh)] => Some(sh),
                _ => None,
            },
            _ => None,
        };
        let by_idx = shifted.is_some_and(|sh| {
            sh == idx
                || made(sh).is_some_and(|(_, i)| i.name() == "s_and_b32" && other(i, idx) == Some(Arg::K(31)))
        });
        if !by_idx {
            return Err((head, SHAPE));
        }
        // the set less the bit: back into the join, or tested for empty
        rem.insert(nx);
        let mut nexts = vec![nx];
        for u in self.readers(nx) {
            let i = self.inst(u);
            let name = i.name();
            if matches!(name, "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32")
                && other(i, nx) == Some(Arg::K(0))
                && let Some(scc) = i.write(Reg::Scc)
            {
                more.push((scc, name.contains("_lg_")));
                rem.insert(scc);
            } else if let Some(w) = copy(u) {
                nexts.push(w);
                rem.insert(w);
                if matches!(i.writes[0].0, Reg::V(_)) {
                    alike.push(w);
                }
            } else {
                return Err((self.at(u), USED));
            }
            pattern.insert(u);
        }
        for &v in &nexts {
            if v != nx
                && let Some(&u) = self.readers(v).first()
            {
                return Err((self.at(u), USED));
            }
            if self.joins(v).iter().any(|&j| j != (h, k)) {
                return Err((head, USED));
            }
        }
        for (q, a) in p.blocks[h].preds.iter().zip(&phi.args) {
            let ok = if lp[*q] { nexts.contains(a) } else { init.contains(a) };
            if !ok {
                return Err((head, SHAPE));
            }
        }
        // the loop goes on while bits remain and is left when none does
        let mut leaves: FxHashSet<usize> = FxHashSet::default();
        for &(scc, set_while_more) in &more {
            if !self.joins(scc).is_empty() {
                return Err((head, USED));
            }
            if self.readers(scc).is_empty() {
                continue;
            }
            let (u, set, clear) = self.branch(scc).ok_or((head, USED))?;
            let (on, out) = if set_while_more { (set, clear) } else { (clear, set) };
            if !lp[u.0] || !lp[on] || lp[out] {
                return Err((self.at(u), SHAPE));
            }
            leaves.insert(u.0);
            pattern.insert(u);
        }
        if leaves.is_empty() {
            return Err((head, SHAPE));
        }
        // "no bit at all" skips the loop; what lies between that test and the loop runs only
        // when there is one
        let mut pre = vec![false; n];
        if let Some((scc, set_when_empty)) = zero {
            if !self.joins(scc).is_empty() {
                return Err((here, USED));
            }
            if !self.readers(scc).is_empty() {
                let (u, set, clear) = self.branch(scc).ok_or((here, USED))?;
                let (none, some) = if set_when_empty { (set, clear) } else { (clear, set) };
                if none == some || lp[u.0] {
                    return Err((self.at(u), SHAPE));
                }
                if some != h {
                    if p.blocks[some].preds[..] != [u.0] || !self.dominates(some, h) {
                        return Err((self.at(u), SHAPE));
                    }
                    for b in 0..n {
                        pre[b] = self.dominates(some, b) && !self.dominates(h, b);
                    }
                    for b in (0..n).filter(|&b| pre[b]) {
                        let inside = match p.blocks[b].exit {
                            Exit::End | Exit::Indirect => false,
                            ref e => e.successors().iter().all(|&s| pre[s] || s == h),
                        };
                        if !inside {
                            return Err((p.blocks[b].offset, SHAPE));
                        }
                    }
                }
                pattern.insert(u);
            }
        }
        // ---- the lane's test of its own bit ----
        // (the atom of the compare, its block, its index)
        let mut tests: Vec<(Atom, usize, usize)> = Vec::new();
        let mut add_cmp_tests = |y: Value| {
            for c in self.readers(y) {
                let ci = self.inst(c);
                if matches!(
                    ci.name(),
                    "v_cmp_ne_u32" | "v_cmpx_ne_u32" | "v_cmp_lg_u32" | "v_cmpx_lg_u32" | "v_cmp_ne_i32" | "v_cmpx_ne_i32"
                        | "v_cmp_lg_i32" | "v_cmpx_lg_i32"
                ) && other(ci, y) == Some(Arg::K(0))
                    && lp[c.0]
                {
                    tests.extend(ci.writes.iter().map(|w| (Atom::Lane(w.1), c.0, c.1)));
                }
            }
        };
        for u in self.readers(bit) {
            let i = self.inst(u);
            if i.name() != "v_and_b32" || other(i, bit) != Some(Arg::Val(x)) || st.guards[u.0][u.1].is_some() {
                continue;
            }
            let Some(y) = result(i) else { continue };
            add_cmp_tests(y);
        }
        // Under `VICTORY_SHADER_WAVE64_OPT_V2=1`, also recognize `(x >> idx) & 1 != 0` and
        // `v_bfe_u32(x, idx, 1) != 0`, which are bit-exact equivalents of `(x & (1 << idx)) != 0`.
        if super::wave64_opt_v2() {
            let is_idx = |v: Value| {
                v == idx
                    || made(v).is_some_and(|(_, i)| {
                        i.name() == "s_and_b32" && other(i, idx) == Some(Arg::K(31))
                    })
            };
            for u in self.readers(x) {
                let i = self.inst(u);
                if !lp[u.0] || st.guards[u.0][u.1].is_some() {
                    continue;
                }
                match (i.name(), &args(i)[..]) {
                    ("v_bfe_u32", [Arg::Val(xv), Arg::Val(sh), Arg::K(1)])
                        if *xv == x && is_idx(*sh) =>
                    {
                        if let Some(y) = result(i) {
                            add_cmp_tests(y);
                        }
                    }
                    ("v_lshrrev_b32", [Arg::Val(sh), Arg::Val(xv)])
                        if *xv == x && is_idx(*sh) =>
                    {
                        if let Some(shifted_x) = result(i) {
                            for u2 in self.readers(shifted_x) {
                                let i2 = self.inst(u2);
                                if lp[u2.0]
                                    && i2.name() == "v_and_b32"
                                    && other(i2, shifted_x) == Some(Arg::K(1))
                                    && st.guards[u2.0][u2.1].is_none()
                                    && let Some(y) = result(i2)
                                {
                                    add_cmp_tests(y);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if tests.is_empty() {
            return Err((head, TEST));
        }
        let mut memo: Vec<FxHashMap<Bool, bool>> = vec![FxHashMap::default(); tests.len()];
        // what a lane only reaches with its own bit set, in the round of that test
        let mut body_block = vec![false; n];
        for b in (0..n).filter(|&b| lp[b]) {
            body_block[b] = tests.iter().enumerate().any(|(j, &(a, tb, _))| {
                b != tb && self.dominates(tb, b) && self.implied(st.reach[b], a, &mut memo[j])
            });
        }
        let body_inst = |b: usize, i: usize, memo: &mut Vec<FxHashMap<Bool, bool>>| {
            body_block[b]
                || lp[b]
                    && st.guards[b][i].is_some_and(|g| {
                        tests.iter().enumerate().any(|(j, &(a, tb, ti))| {
                            (b == tb && i > ti || b != tb && self.dominates(tb, b)) && self.implied(g, a, &mut memo[j])
                        })
                    })
        };
        // ---- a round outside the body leaves nothing behind ----
        for b in (0..n).filter(|&b| lp[b] || pre[b]) {
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if lp[b] && body_inst(b, i, &mut memo) {
                    continue;
                }
                let u = (b, i);
                for &(reg, w) in &inst.writes {
                    if rem.contains(&w) || is_mask(w) || matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                        continue;
                    }
                    for user in self.users.get(&w).into_iter().flatten() {
                        let stays = match *user {
                            User::Inst(b2, _) => lp[b2] || pre[b2],
                            User::Phi(b2, k2) => {
                                body_block[b2] || !self.live.contains(&p.blocks[b2].phis[k2].value)
                            }
                        };
                        if !stays {
                            let dead_vgpr = super::wave64_opt_v2()
                                && matches!(reg, Reg::V(_))
                                && self.vgpr_dead_past_round(w, &lp, &pre);
                            if !dead_vgpr {
                                return Err((self.at(u), LEAVES));
                            }
                        }
                    }
                }
                if pattern.contains(&u) {
                    continue;
                }
                if effect(inst) {
                    return Err((self.at(u), EFFECT));
                }
                let name = inst.name();
                let cross = name.starts_with("ds_swizzle")
                    || name.contains("permute")
                    || name.starts_with("v_mbcnt")
                    || name.contains("lane")
                    || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
                    || super::lower::reads_mask_as_data(st, inst)
                    || self.sections[b].iter().any(|(&s, sec)| i >= s && i <= sec.end);
                if cross {
                    return Err((self.at(u), CROSS));
                }
                if used(p, st, b, i).iter().any(|v| rem.contains(v)) {
                    return Err((self.at(u), USED));
                }
            }
            // left only by "no bits left"; the body may leave it as it likes
            if lp[b] && !body_block[b] {
                let ok = match p.blocks[b].exit {
                    Exit::End | Exit::Indirect => false,
                    ref e => leaves.contains(&b) || e.successors().iter().all(|&s| lp[s]),
                };
                if !ok {
                    return Err((p.blocks[b].offset, EXIT));
                }
            }
        }
        // ---- no mask that depends on the test outlives its round ----
        let mut dep: FxHashSet<Atom> = tests.iter().map(|t| t.0).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (&id, edges) in &st.phi_masks {
                if !dep.contains(&Atom::Phi(id))
                    && edges.iter().any(|&e| st.bools.support(e).iter().any(|a| dep.contains(a)))
                {
                    dep.insert(Atom::Phi(id));
                    changed = true;
                }
            }
        }
        let mut seen: FxHashMap<Bool, bool> = FxHashMap::default();
        let mut tainted = |b: Bool| -> bool {
            *seen
                .entry(b)
                .or_insert_with(|| st.bools.support(b).iter().any(|a| dep.contains(a)))
        };
        for b in 0..n {
            if lp[b] && tests.iter().any(|&(_, tb, _)| self.dominates(tb, b)) {
                continue;
            }
            let stale = st.guards[b].iter().flatten().any(|&g| tainted(g))
                || matches!(st.exits[b], LaneExit::Branch { when, .. } if tainted(when));
            if stale {
                return Err((p.blocks[b].offset, STALE));
            }
        }
        for (&v, &m) in &st.masks {
            if !tainted(m) {
                continue;
            }
            for user in self.users.get(&v).into_iter().flatten() {
                let outside = match *user {
                    User::Inst(b2, _) => !lp[b2],
                    User::Phi(b2, k2) => !lp[b2] && self.live.contains(&p.blocks[b2].phis[k2].value),
                };
                if outside {
                    return Err((head, STALE));
                }
            }
        }
        Ok(alike)
    }
}

/// The wave ORs of `p` that only steer a loop over each lane's own bits (see the module
/// notes). `why`: one line on stderr for each wave OR that is not one.
pub(super) fn find(p: &Program, st: &Structured, why: bool) -> OwnBits {
    let mut out = OwnBits::default();
    let mut ctx: Option<Ctx> = None;
    for b in 0..p.blocks.len() {
        let sections = wave::sections(p, b);
        let mut starts: Vec<_> = sections.keys().copied().collect();
        starts.sort_unstable();
        for s in starts {
            let sec = &sections[&s];
            let mut left: Vec<_> = sec.shapes.iter().collect();
            left.sort_unstable_by_key(|(v, _)| v.0);
            for (&t, &shape) in left {
                let Shape::Active(Op::Or, x, mask, 0) = shape else {
                    continue;
                };
                let ctx = ctx.get_or_insert_with(|| Ctx::new(p, st));
                // (values only the section itself reads are not results)
                let inside = |u: &User| matches!(*u, User::Inst(b2, i) if b2 == b && i > s && i < sec.end);
                if ctx.users.get(&t).is_none_or(|us| us.iter().all(inside)) {
                    continue;
                }
                match ctx.site(b, t, x, mask) {
                    Ok(alike) => {
                        out.totals.insert(t);
                        out.alike.extend(alike);
                    }
                    Err((offset, what)) => {
                        if why {
                            eprintln!(
                                "WAVE64-OWN-BITS the wave OR at {:#x}: not a loop over the lanes' own bits at {offset:#x}: {what}",
                                p.blocks[b].insts[s].machine.offset
                            );
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::wave::WAVE_OR_V7_TO_S7;

    const ADD_BIT_NUMBER: u32 = 0x4A0A_0A0A; // v_add_nc_u32 v5, s10, v5

    /// The title's scalarised light loop (`indirect_light_probes:CS_IrradianceCache_Shade`,
    /// 0x71f8 on), in small: the wave OR of v7 in s7, a loop over its bits with the lowest
    /// one's number in s10 and the bit in s11, and `body` for the lanes whose v7 has the bit
    /// (`own`) or for every lane; `latch` runs in every lane after the body, `after` after
    /// the loop.
    fn light_loop(own: bool, body: &[u32], latch: &[u32], after: &[u32]) -> Program {
        let mut w = WAVE_OR_V7_TO_S7.to_vec();
        let test: &[u32] = if own {
            &[
                0x3608_0E0B, // v_and_b32 v4, s11, v7
                0xBE8C_047E, // s_mov_b64 s[12:13], exec
                0x7DAA_0880, // v_cmpx_ne_u32 exec, 0, v4
            ]
        } else {
            &[0xBE8C_047E] // s_mov_b64 s[12:13], exec
        };
        // from the loop's head to its last branch
        let head = 3 + test.len() + usize::from(own) + body.len() + 1 + latch.len() + 3;
        w.extend_from_slice(&[
            0xBF06_8007,                     // s_cmp_eq_u32 s7, 0
            0xBF85_0000 | (3 + head) as u32, // s_cbranch_scc1 past the loop
            0x7E06_0207,                     // v_mov_b32 v3, s7
            0xBF82_0001,                     // s_branch to the loop's head
            0x7E06_0209,                     // again: v_mov_b32 v3, s9
            0x7E10_0503,                     // head: v_readfirstlane_b32 s8, v3
            0xBE8A_1308,                     // s_ff1_i32_b32 s10, s8
            0x8F0B_0A81,                     // s_lshl_b32 s11, 1, s10
        ]);
        w.extend_from_slice(test);
        if own {
            w.push(0xBF88_0000 | body.len() as u32); // s_cbranch_execz past the body
        }
        w.extend_from_slice(body);
        w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
        w.extend_from_slice(latch);
        w.extend_from_slice(&[
            0x8909_080B,                            // s_xor_b32 s9, s11, s8
            0xBF06_0B08,                            // s_cmp_eq_u32 s8, s11
            0xBF84_0000 | (0x1_0000 - head - 1) as u32, // s_cbranch_scc0 again
        ]);
        w.extend_from_slice(after);
        w.push(0xBF81_0000); // s_endpgm
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        crate::ir::build(&code, true, 256).unwrap()
    }

    fn found(p: &Program) -> OwnBits {
        let st = crate::structure::structure(p).unwrap();
        find(p, &st, false)
    }

    #[test]
    fn a_wave_or_that_only_steers_a_loop_over_own_bits_is_found() {
        let p = light_loop(true, &[ADD_BIT_NUMBER], &[], &[]);
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let names: Vec<&str> = insts().map(|i| i.name()).collect();
        for n in [
            "s_ff1_i32_b32",
            "s_lshl_b32",
            "v_and_b32",
            "v_cmpx_ne_u32",
            "s_xor_b32",
            "v_readfirstlane_b32",
            "s_cbranch_execz",
        ] {
            assert!(names.contains(&n), "{n} in {names:?}");
        }
        // a loop: its last branch goes back to the copy of the bits still to visit
        assert!(p.blocks.iter().enumerate().any(|(b, blk)| blk.exit.successors().iter().any(|&s| s < b)));
        let own = found(&p);
        // the OR is the section's last lane read, and the bits still to visit (v3) are alike
        let total = insts()
            .rfind(|i| i.name() == "v_readlane_b32")
            .and_then(|i| i.write(Reg::S(7)))
            .unwrap();
        assert_eq!(own.totals, FxHashSet::from_iter([total]));
        let first = insts().find(|i| i.name() == "v_readfirstlane_b32").unwrap();
        assert!(own.alike.contains(&first.read(Reg::V(3)).unwrap()));
    }

    #[test]
    fn a_loop_whose_lanes_all_work_at_every_bit_needs_the_whole_waves_or() {
        // (the same title's volume loops, 0xa668 on: no test of the lane's own mask)
        let p = light_loop(false, &[ADD_BIT_NUMBER], &[], &[]);
        assert!(found(&p).totals.is_empty());
    }

    #[test]
    fn a_bit_number_read_after_the_loop_is_not_the_lanes_own() {
        // v_mov_b32 v6, s10: the last bit of the OR, which another lane may have set
        let p = light_loop(true, &[ADD_BIT_NUMBER], &[], &[0x7E0C_020A]);
        assert!(found(&p).totals.is_empty());
    }

    #[test]
    fn the_bits_still_to_visit_read_in_the_body_are_not_the_lanes_own() {
        // v_add_nc_u32 v5, s8, v5: s8 holds the other lanes' bits too
        let p = light_loop(true, &[0x4A0A_0A08], &[], &[]);
        assert!(found(&p).totals.is_empty());
    }

    #[test]
    fn a_count_of_the_rounds_is_not_the_lanes_own() {
        // s_add_i32 s14, s14, 1 where every lane passes, read after the loop
        // (v_mov_b32 v6, s14): one round for each bit any lane has
        let p = light_loop(true, &[ADD_BIT_NUMBER], &[0x810E_810E], &[0x7E0C_020E]);
        assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "s_add_i32"));
        assert!(found(&p).totals.is_empty());
        // (reading s14 there without counting in it is nothing of the loop's)
        let p = light_loop(true, &[ADD_BIT_NUMBER], &[], &[0x7E0C_020E]);
        assert_eq!(found(&p).totals.len(), 1);
    }

    #[test]
    fn an_effect_where_every_lane_passes_is_not_the_lanes_own() {
        // ds_write_b32 v5, v5 after the body: once for each bit any lane has
        let p = light_loop(true, &[ADD_BIT_NUMBER], &[0xD834_0000, 0x0000_0505], &[]);
        assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "ds_write_b32"));
        assert!(found(&p).totals.is_empty());
    }

    #[test]
    fn wave64_opt_v2_recognizes_lshr_and_1_own_bit_test_and_refuses_live_escape() {
        // v_mov_b32 v6, s10 after the loop (reading loop bit number) is refused even with V2=1.
        let live_escape = light_loop(true, &[ADD_BIT_NUMBER], &[], &[0x7E0C_020A]);
        assert!(super::super::with_wave64_opt_v2(true, || found(&live_escape).totals.is_empty()));

        // Own-bit test written as `(v7 >> s10) & 1 != 0` instead of `v7 & (1 << s10) != 0`:
        // rejected with V2=0, accepted with V2=1.
        let mut w = WAVE_OR_V7_TO_S7.to_vec();
        let test: &[u32] = &[
            0x2C08_0E0A, // v_lshrrev_b32 v4, s10, v7
            0x3608_0881, // v_and_b32 v4, 1, v4
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DAA_0880, // v_cmpx_ne_u32 exec, 0, v4
        ];
        let body: &[u32] = &[ADD_BIT_NUMBER];
        let head = 3 + test.len() + 1 + body.len() + 1 + 3;
        w.extend_from_slice(&[
            0xBF06_8007,                     // s_cmp_eq_u32 s7, 0
            0xBF85_0000 | (3 + head) as u32, // s_cbranch_scc1 past the loop
            0x7E06_0207,                     // v_mov_b32 v3, s7
            0xBF82_0001,                     // s_branch to the loop's head
            0x7E06_0209,                     // again: v_mov_b32 v3, s9
            0x7E10_0503,                     // head: v_readfirstlane_b32 s8, v3
            0xBE8A_1308,                     // s_ff1_i32_b32 s10, s8
            0x8F0B_0A81,                     // s_lshl_b32 s11, 1, s10
        ]);
        w.extend_from_slice(test);
        w.push(0xBF88_0000 | body.len() as u32); // s_cbranch_execz past the body
        w.extend_from_slice(body);
        w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
        w.extend_from_slice(&[
            0x8909_080B,                                 // s_xor_b32 s9, s11, s8
            0xBF06_0B08,                                 // s_cmp_eq_u32 s8, s11
            0xBF84_0000 | (0x1_0000 - head - 1) as u32,  // s_cbranch_scc0 again
            0xBF81_0000,                                 // s_endpgm
        ]);
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let p = crate::ir::build(&code, true, 256).unwrap();
        assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_lshrrev_b32"));
        assert!(super::super::with_wave64_opt_v2(false, || found(&p).totals.is_empty()));
        assert_eq!(super::super::with_wave64_opt_v2(true, || found(&p).totals.len()), 1);
    }

    /// Pins P1 #2 (back-edge guard merging in `vgpr_dead_past_round`), Mutant #5
    /// (`vgpr_dead_past_round` rejects genuinely live-out VGPRs), and Mutant #6
    /// (`v_bfe_u32` width == 1 accepted, width != 1 rejected).
    #[test]
    fn wave64_opt_v2_pins_dead_vgpr_back_edge_live_out_and_bfe_width() {
        // --- Mutant #5a: genuinely live-out VGPR (`v4` written outside own-bit body, read after) ---
        // `v_mov_b32 v6, v4` after `light_loop`: `v4` is a VGPR written outside the own-bit body
        // (`v_and_b32 v4, s11, v7`), so it MUST be refused even with V2=1.
        let live_vgpr_after = light_loop(true, &[ADD_BIT_NUMBER], &[], &[0x7E0C_0304]);
        assert!(
            super::super::with_wave64_opt_v2(true, || found(&live_vgpr_after).totals.is_empty()),
            "live-out VGPR v4 must be rejected even with V2=1"
        );

        // --- Mutant #5b (positive contrast): straight-line guarded overwrite + read under SAME guard `c` ---
        // After the light loop: `v_cmp_gt_u32 s[16:17], 16, v0`; under `c`, overwrite `v4 = 0`,
        // then under the SAME `c`, read `v4` (`v_add_nc_u32 v6, v4, v6`). No back-edge separates
        // the overwrite from the read, so `v4` from the light loop cannot reach the read.
        let straight_overwrite_then_read: &[u32] = &[
            0xD4C4_0010, 0x0002_0090, // v_cmp_gt_u32 s[16:17], 16, v0
            0xBE92_2410,              // s_and_saveexec_b64 s[18:19], s[16:17]
            0x7E08_0280,              // v_mov_b32 v4, 0 (guarded overwrite under c)
            0xBEFE_0412,              // s_mov_b64 exec, s[18:19]
            0xBE92_2410,              // s_and_saveexec_b64 s[18:19], s[16:17]
            0x4A0C_0D04,              // v_add_nc_u32 v6, v4, v6 (guarded read under same c)
            0xBEFE_0412,              // s_mov_b64 exec, s[18:19]
        ];
        let p_straight = light_loop(true, &[ADD_BIT_NUMBER], &[], straight_overwrite_then_read);
        assert!(
            super::super::with_wave64_opt_v2(false, || found(&p_straight).totals.is_empty()),
            "V2=0 refuses guarded-overwrite passthrough of v4"
        );
        assert_eq!(
            super::super::with_wave64_opt_v2(true, || found(&p_straight).totals.len()),
            1,
            "V2=1 accepts straight-line guarded overwrite before read under same guard"
        );

        // --- P1 #2: Fable's exact outer-loop back-edge counterexample ---
        // Outer loop `s14 = 0..4`:
        //   c = (s14 > v0)
        //   if (c) { v6 += v4; }       // read v4 under c (in iteration k+1, c is wider!)
        //   <light loop writing v4 outside own-bit body>
        //   if (c) { v4 = 0; }         // overwrite v4 under c (from iteration k)
        //   s14 += 1; if (s14 < 4) goto outer;
        // Across the back-edge, `Lane(c)` from iteration k does NOT cover recomputed `Lane(c)`
        // in iteration k+1 (lane v0 == k skips overwrite in iter k, then reads tainted v4 in k+1).
        let mut outer = vec![
            0xBE8E_0380, // s_mov_b32 s14, 0
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0C_0280, // v_mov_b32 v6, 0
        ];
        let outer_head = outer.len();
        outer.extend_from_slice(&[
            0xD4C4_0010, 0x0002_000E, // outer: v_cmp_gt_u32 s[16:17], s14, v0
            0xBE92_2410,              // s_and_saveexec_b64 s[18:19], s[16:17]
            0x4A0C_0D04,              // v_add_nc_u32 v6, v4, v6 (guarded read under c)
            0xBEFE_0412,              // s_mov_b64 exec, s[18:19]
        ]);
        // Inline the light loop body (same as `light_loop(true, &[ADD_BIT_NUMBER], &[], &[])` without s_endpgm)
        outer.extend_from_slice(&WAVE_OR_V7_TO_S7);
        let ll_test: &[u32] = &[
            0x3608_0E0B, // v_and_b32 v4, s11, v7
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DAA_0880, // v_cmpx_ne_u32 exec, 0, v4
        ];
        let ll_body: &[u32] = &[ADD_BIT_NUMBER];
        let ll_head = 3 + ll_test.len() + 1 + ll_body.len() + 1 + 3;
        outer.extend_from_slice(&[
            0xBF06_8007,                        // s_cmp_eq_u32 s7, 0
            0xBF85_0000 | (3 + ll_head) as u32, // s_cbranch_scc1 past the light loop
            0x7E06_0207,                        // v_mov_b32 v3, s7
            0xBF82_0001,                        // s_branch to the light loop's head
            0x7E06_0209,                        // again: v_mov_b32 v3, s9
            0x7E10_0503,                        // head: v_readfirstlane_b32 s8, v3
            0xBE8A_1308,                        // s_ff1_i32_b32 s10, s8
            0x8F0B_0A81,                        // s_lshl_b32 s11, 1, s10
        ]);
        outer.extend_from_slice(ll_test);
        outer.push(0xBF88_0000 | ll_body.len() as u32);
        outer.extend_from_slice(ll_body);
        outer.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
        outer.extend_from_slice(&[
            0x8909_080B,                                     // s_xor_b32 s9, s11, s8
            0xBF06_0B08,                                     // s_cmp_eq_u32 s8, s11
            0xBF84_0000 | (0x1_0000 - ll_head - 1) as u32,   // s_cbranch_scc0 again
        ]);
        // Overwrite v4 = 0 under c (guarded, no execz branch), then loop back while s14 < 4.
        outer.extend_from_slice(&[
            0xBE92_2410, // s_and_saveexec_b64 s[18:19], s[16:17]
            0x7E08_0280, // v_mov_b32 v4, 0
            0xBEFE_0412, // s_mov_b64 exec, s[18:19]
            0x800E_810E, // s_add_u32 s14, s14, 1
            0xBF0A_840E, // s_cmp_lt_u32 s14, 4
        ]);
        let back_delta = (outer.len() + 1) - outer_head;
        outer.push(0xBF85_0000 | ((0x1_0000 - back_delta) as u32)); // s_cbranch_scc1 outer
        outer.push(0xBF81_0000); // s_endpgm
        let outer_code: Vec<u8> = outer.iter().flat_map(|x| x.to_le_bytes()).collect();
        let p_outer = crate::ir::build(&outer_code, true, 256).unwrap();
        assert!(
            p_outer.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "s_cmp_lt_u32"),
            "outer loop counter decoded"
        );
        assert!(
            super::super::with_wave64_opt_v2(true, || found(&p_outer).totals.is_empty()),
            "back-edge guard merge counterexample MUST be rejected under V2=1"
        );

        // --- Mutant #6: `v_bfe_u32(v7, s10, width)` accepted iff width == 1 ---
        let bfe_loop = |width_inline: u32| -> Program {
            let mut w = WAVE_OR_V7_TO_S7.to_vec();
            let bfe_w0 = 0xD548_0004; // v_bfe_u32 v4, ...
            let bfe_w1 = ((128 + width_inline) << 18) | (10 << 9) | (256 + 7);
            let test: &[u32] = &[
                bfe_w0, bfe_w1, // v_bfe_u32 v4, v7, s10, <width>
                0xBE8C_047E,    // s_mov_b64 s[12:13], exec
                0x7DAA_0880,    // v_cmpx_ne_u32 exec, 0, v4
            ];
            let body: &[u32] = &[ADD_BIT_NUMBER];
            let head = 3 + test.len() + 1 + body.len() + 1 + 3;
            w.extend_from_slice(&[
                0xBF06_8007,                     // s_cmp_eq_u32 s7, 0
                0xBF85_0000 | (3 + head) as u32, // s_cbranch_scc1 past the loop
                0x7E06_0207,                     // v_mov_b32 v3, s7
                0xBF82_0001,                     // s_branch to the loop's head
                0x7E06_0209,                     // again: v_mov_b32 v3, s9
                0x7E10_0503,                     // head: v_readfirstlane_b32 s8, v3
                0xBE8A_1308,                     // s_ff1_i32_b32 s10, s8
                0x8F0B_0A81,                     // s_lshl_b32 s11, 1, s10
            ]);
            w.extend_from_slice(test);
            w.push(0xBF88_0000 | body.len() as u32);
            w.extend_from_slice(body);
            w.push(0xBEFE_040C);
            w.extend_from_slice(&[
                0x8909_080B,
                0xBF06_0B08,
                0xBF84_0000 | (0x1_0000 - head - 1) as u32,
                0xBF81_0000,
            ]);
            let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            crate::ir::build(&code, true, 256).unwrap()
        };
        let p_bfe1 = bfe_loop(1);
        assert!(p_bfe1.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_bfe_u32"));
        assert!(super::super::with_wave64_opt_v2(false, || found(&p_bfe1).totals.is_empty()));
        assert_eq!(
            super::super::with_wave64_opt_v2(true, || found(&p_bfe1).totals.len()),
            1,
            "v_bfe_u32 width 1 must be accepted under V2=1"
        );
        let p_bfe2 = bfe_loop(2);
        assert!(p_bfe2.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_bfe_u32"));
        assert!(
            super::super::with_wave64_opt_v2(true, || found(&p_bfe2).totals.is_empty()),
            "v_bfe_u32 width != 1 must be rejected even under V2=1"
        );
    }
}
