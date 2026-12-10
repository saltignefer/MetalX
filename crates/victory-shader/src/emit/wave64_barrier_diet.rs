//! `VICTORY_SHADER_WAVE64_BARRIER_DIET` (W12-264, off by default).
//!
//! Lossless barrier reduction for console wave64 compute shaders on 32-lane host waves:
//!
//! - **Part A (`sync`, Minimal-Sync Scheduled Wave64):**
//!   1. **Guarded-uniform `v_readfirstlane` elimination:** When a `v_readfirstlane_b32` reads a
//!      VGPR whose active lanes were all written by a pure wave-uniform VALU expression (or a
//!      fixed-point phi of them, e.g. SGPR-to-VGPR spills across loops) under an `EXEC` mask
//!      that covers the read's `EXEC`, both host halves already compute the exact same scalar
//!      value before the lane-guard `select`. Reading that uniform value directly eliminates the
//!      cross-half LDS exchange (2–4 barriers) and stops the read from blocking enclosing
//!      wave-wide branches.
//!   2. **Minimal-sync local branches & local loops (`host_wide`):** Wave-wide branches whose
//!      region up to `IPDOM(b)` (including inner local loops!) or whose single-exit natural loop
//!      contains no barrier, scalar store/atomic/message, non-eliminated cross-lane op, or
//!      exchanged branch, keeps `EXEC` within the branch's mask (proved by a greatest-fixed-point
//!      monotone subset analysis over loop-carried phis), writes no live-out scalar other than
//!      `EXEC`, and satisfies `deviates_only_idle`, are decided per host half without an LDS
//!      exchange. Every admitted branch and loop is verified again on the emitted DXIL CFG
//!      (`Module::reconverges_without_barrier` / `Module::loop_without_barrier`) so no
//!      `dx.op.barrier` is ever control-dependent on a per-half divergent branch.
//!
//! - **Part B (`atomic`, Per-Half Commuting Atomics Without Return):**
//!   Full-wave integer reductions (`Shape::Active`) feeding return-value-unused (`!glc`) commuting
//!   `buffer_atomic_{smin,smax,umin,umax,add,and,or,xor}` inside a first-active-lane guard
//!   (`s_ff1_i32_b64` + `v_mbcnt` + `v_cmpx_eq_i32`) are lowered as per-half 32-lane SIMD
//!   reductions + per-half first-active-lane commuting atomics (automatically skipped when a
//!   half has 0 active lanes), eliminating both the reduction exchanges and the `s_ff1`
//!   exchange. Supports exact integer matches (`MinI`/`MaxI`/`MinU`/`MaxU`/`AddU`/`And`/`Or`/`Xor`).
//!
//! Strictly OFF by default: when unset or `0`/`off`, nothing changes in DXIL, Direct MSL,
//! cache keys, or AIR shard tags.

use crate::fxhash::{FxHashMap, FxHashSet};

use super::wave::{Op as WaveOp, Section, Shape};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Users, Value};
use crate::structure::{Atom, Bool, Bools, LaneExit, Structured};

/// Maximum uniform atoms enumerated in `deviates_only_idle` (`2^n` assignments).
const MAX_UNIFORM: usize = 10;
/// Case-split budget for a single SAT check; past it, conservatively return `true`.
const SAT_BUDGET: u32 = 20_000;

/// Active submodes of `VICTORY_SHADER_WAVE64_BARRIER_DIET`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mode {
    /// Part A: Minimal-Sync Scheduled Wave64 + guarded-uniform `v_readfirstlane`.
    pub sync: bool,
    /// Part B: Per-half commuting atomics without return.
    pub atomic: bool,
}

impl Mode {
    pub const fn any(self) -> bool {
        self.sync || self.atomic
    }

    /// Canonical cache-key string: `None` when off, else `"1"`, `"sync"`, or `"atomic"`.
    pub const fn key(self) -> Option<&'static str> {
        match (self.sync, self.atomic) {
            (false, false) => None,
            (true, true) => Some("1"),
            (true, false) => Some("sync"),
            (false, true) => Some("atomic"),
        }
    }
}

/// Parses a `VICTORY_SHADER_WAVE64_BARRIER_DIET` value (`None` = unset -> off).
pub fn parse(value: Option<&str>) -> Mode {
    let Some(raw) = value else {
        return Mode::default();
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Mode::default();
    }
    let mut mode = Mode::default();
    for part in trimmed.split(',') {
        match part.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" => {}
            "1" | "on" | "all" | "true" => {
                mode.sync = true;
                mode.atomic = true;
            }
            "sync" => mode.sync = true,
            "atomic" => mode.atomic = true,
            _ => {}
        }
    }
    mode
}

fn env_mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_SHADER_WAVE64_BARRIER_DIET").ok().as_deref()))
}

thread_local! {
    static OVERRIDE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

/// Active `VICTORY_SHADER_WAVE64_BARRIER_DIET` mode for this thread.
pub fn mode() -> Mode {
    OVERRIDE.get().unwrap_or_else(env_mode)
}

/// Canonical cache-key string (`None` when off).
pub fn key() -> Option<&'static str> {
    mode().key()
}

/// Runs `f` on this thread with `VICTORY_SHADER_WAVE64_BARRIER_DIET` overridden to `m`.
#[cfg(test)]
pub(crate) fn with_mode<R>(m: Mode, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Mode>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.set(self.0);
        }
    }
    let _r = Restore(OVERRIDE.replace(Some(m)));
    f()
}

/// Plan computed for a single compute program when `VICTORY_SHADER_WAVE64_BARRIER_DIET` is on.
#[derive(Debug, Default, Clone)]
pub(crate) struct DietPlan {
    /// Part A: wave-wide branches admitted to per-half (`Structured::host_wide`).
    pub host_wide: FxHashSet<usize>,
    /// Part A: `(branch_block, join_block)` for forward `host_wide` branches (DXIL verified).
    pub forward_joins: Vec<(usize, usize)>,
    /// Part A: `(header_block, latch_block, exit_block)` for local-loop `host_wide` latches (DXIL verified).
    pub loop_exits: Vec<(usize, usize, usize)>,
    /// Part A: IR blocks inside any `host_wide` region or local loop; any loop header in this
    /// set uses a dedicated per-half back-edge budget alloca instead of the shared outer budget.
    pub local_loop_headers: FxHashSet<usize>,
    /// Part A: VGPR SSA values whose raw pre-select value is wave-uniform and needed by a
    /// `uniform_first_lanes` read.
    pub uniform_vgprs: FxHashSet<Value>,
    /// Part A: `v_readfirstlane_b32` destination SSA values whose source is in `uniform_vgprs`.
    pub uniform_first_lanes: FxHashSet<Value>,
    /// Part B: `Shape::Active` reduction output SSA values lowered per-half (no exchange).
    pub local_reductions: FxHashSet<Value>,
    /// Part B: `s_ff1_i32_b64` output SSA values lowered per-half (no exchange).
    pub local_firsts: FxHashSet<Value>,
}

impl DietPlan {
    pub fn is_empty(&self) -> bool {
        self.host_wide.is_empty()
            && self.uniform_first_lanes.is_empty()
            && self.local_reductions.is_empty()
            && self.local_firsts.is_empty()
    }

    /// Rebuilds `local_loop_headers` strictly from surviving accepted `host_wide`
    /// forward regions and `loop_exits` bodies, dropping any blocks belonging only
    /// to pruned branches/loops.
    pub(crate) fn rebuild_local_loop_headers(&mut self, p: &Program) {
        self.local_loop_headers.clear();
        for &(b, join) in &self.forward_joins {
            if self.host_wide.contains(&b)
                && let Ok(region) = forward_region(p, b, join)
            {
                self.local_loop_headers.extend(region);
            }
        }
        for &(header, latch, _) in &self.loop_exits {
            if self.host_wide.contains(&latch) {
                self.local_loop_headers.extend(natural_loop(p, header, latch));
                for s in p.blocks[latch].exit.successors() {
                    if p.blocks[s].preds == [latch] && p.blocks[s].exit == Exit::Jump(header) {
                        self.local_loop_headers.insert(s);
                    }
                }
            }
        }
    }
}

/// Diagnostics string for rejected branches.
pub(crate) type Why = &'static str;

// ---------------------------------------------------------------------------
// CFG Dominance & Post-Dominance
// ---------------------------------------------------------------------------

/// Bitset dominators: `dom[b]` has bit `d` set iff `d` dominates `b`.
pub(crate) fn dominators(p: &Program) -> Vec<Vec<u64>> {
    let n = p.blocks.len();
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let one = |b: usize| {
        let mut v = vec![0u64; words];
        v[b / 64] |= 1u64 << (b % 64);
        v
    };
    let mut dom: Vec<Vec<u64>> = (0..n)
        .map(|b| if b == 0 { one(0) } else { full.clone() })
        .collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut changed = true;
    while changed {
        crate::budget::check();
        changed = false;
        for &b in &order {
            crate::budget::tick();
            if b == 0 || p.blocks[b].preds.is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &pred in &p.blocks[b].preds {
                for (w, x) in v.iter_mut().zip(&dom[pred]) {
                    *w &= *x;
                }
            }
            v[b / 64] |= 1u64 << (b % 64);
            if v != dom[b] {
                dom[b] = v;
                changed = true;
            }
        }
    }
    dom
}

#[inline]
fn bit_in(set: &[u64], b: usize) -> bool {
    (set[b / 64] >> (b % 64)) & 1 == 1
}

/// Immediate post-dominator per block; `None` if the block ends, diverges to different exits,
/// cannot reach an end, or the program has an indirect exit.
pub(crate) fn post_dominators(p: &Program) -> Vec<Option<usize>> {
    let n = p.blocks.len();
    if p.blocks.iter().any(|b| b.exit == Exit::Indirect) {
        return vec![None; n];
    }
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let one = |b: usize| {
        let mut v = vec![0u64; words];
        v[b / 64] |= 1u64 << (b % 64);
        v
    };
    let mut pdom: Vec<Vec<u64>> = (0..n)
        .map(|b| if p.blocks[b].exit == Exit::End { one(b) } else { full.clone() })
        .collect();
    let mut changed = true;
    while changed {
        crate::budget::check();
        changed = false;
        for b in (0..n).rev() {
            crate::budget::tick();
            let succ = p.blocks[b].exit.successors();
            if succ.is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ {
                for (w, x) in v.iter_mut().zip(&pdom[t]) {
                    *w &= *x;
                }
            }
            v[b / 64] |= 1u64 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let count = |v: &[u64]| v.iter().map(|w| w.count_ones()).sum::<u32>();
    (0..n)
        .map(|b| {
            let set = &pdom[b];
            if set.iter().zip(&full).all(|(a, f)| a == f) && n > 1 {
                return None;
            }
            let size = count(set);
            (0..n).find(|&d| d != b && bit_in(set, d) && count(&pdom[d]) == size - 1)
        })
        .collect()
}

/// All blocks reachable from `b`'s successors without passing through `join`.
/// Allows inner cycles (loops) as long as they do not return to `b` and do not hit `End`/`Indirect`.
fn forward_region(p: &Program, b: usize, join: usize) -> Result<Vec<usize>, Why> {
    let mut seen = vec![false; p.blocks.len()];
    let mut order = Vec::new();
    let mut stack = p.blocks[b].exit.successors();
    while let Some(at) = stack.pop() {
        if at == join {
            continue;
        }
        if at == b {
            return Err("a way back to the branch before its join");
        }
        if std::mem::replace(&mut seen[at], true) {
            continue;
        }
        if matches!(p.blocks[at].exit, Exit::End | Exit::Indirect) {
            return Err("an end between the branch and its join");
        }
        order.push(at);
        stack.extend(p.blocks[at].exit.successors());
    }
    Ok(order)
}

/// Natural loop of back-edge `latch -> header` (where `header` dominates `latch`).
fn natural_loop(p: &Program, header: usize, latch: usize) -> Vec<usize> {
    let mut in_loop = FxHashSet::default();
    in_loop.insert(header);
    let mut stack = Vec::new();
    if in_loop.insert(latch) {
        stack.push(latch);
    }
    while let Some(cur) = stack.pop() {
        for &pred in &p.blocks[cur].preds {
            if in_loop.insert(pred) {
                stack.push(pred);
            }
        }
    }
    let mut out: Vec<usize> = in_loop.into_iter().collect();
    out.sort_unstable();
    out
}

// ---------------------------------------------------------------------------
// Boolean SAT & Idle-Half Deviation Proof
// ---------------------------------------------------------------------------

fn sat(bools: &Bools, lits: &[(Bool, bool)], fixed: &mut FxHashMap<Atom, bool>, budget: &mut u32) -> bool {
    if *budget == 0 {
        return true;
    }
    *budget -= 1;
    let mut free = None;
    for &(b, holds) in lits {
        let mut x = b;
        while let Some((atom, lo, hi)) = bools.node(x) {
            match fixed.get(&atom) {
                Some(&v) => x = if v { hi } else { lo },
                None => break,
            }
        }
        match bools.node(x) {
            None => {
                if (x == Bool::TRUE) != holds {
                    return false;
                }
            }
            Some((atom, ..)) => {
                free.get_or_insert(atom);
            }
        }
    }
    let Some(atom) = free else { return true };
    for v in [false, true] {
        fixed.insert(atom, v);
        let found = sat(bools, lits, fixed, budget);
        fixed.remove(&atom);
        if found {
            return true;
        }
    }
    false
}

/// Whether a half can deviate from the console wave's decision on `(when, any)` ONLY when none
/// of its lanes has `exec` set.
pub(crate) fn deviates_only_idle(bools: &Bools, when: Bool, any: bool, exec: Bool) -> bool {
    let quiet = !any;
    let mut uniform: Vec<Atom> = bools
        .support(when)
        .into_iter()
        .chain(bools.support(exec))
        .filter(|a| matches!(a, Atom::Uniform(_)))
        .collect();
    uniform.sort_unstable_by_key(|a| format!("{a:?}"));
    uniform.dedup();
    if uniform.len() > MAX_UNIFORM {
        return false;
    }
    for bits in 0u32..(1u32 << uniform.len()) {
        let mut fixed: FxHashMap<Atom, bool> = uniform
            .iter()
            .enumerate()
            .map(|(i, &a)| (a, (bits >> i) & 1 == 1))
            .collect();
        let mut budget = SAT_BUDGET;
        let idle_breaker = sat(bools, &[(when, quiet), (exec, true)], &mut fixed, &mut budget);
        let mut budget = SAT_BUDGET;
        if idle_breaker && sat(bools, &[(when, !quiet)], &mut fixed, &mut budget) {
            return false;
        }
    }
    true
}

/// The SSA value of EXEC (low dword) at the end of block `b`.
fn exec_out(p: &Program, mut b: usize) -> Option<Value> {
    for _ in 0..=p.blocks.len() {
        let block = &p.blocks[b];
        if let Some(v) = block.insts.iter().rev().find_map(|i| i.write(Reg::S(EXEC))) {
            return Some(v);
        }
        if let Some(phi) = block.phis.iter().find(|phi| phi.reg == Reg::S(EXEC)) {
            return Some(phi.value);
        }
        if b == 0 {
            return p.inputs.iter().find(|(r, _)| *r == Reg::S(EXEC)).map(|&(_, v)| v);
        }
        b = *block.preds.first()?;
    }
    None
}

/// The SSA value of EXEC (low dword) at the entry of block `b` (after phis).
fn exec_in(p: &Program, b: usize) -> Option<Value> {
    if let Some(phi) = p.blocks[b].phis.iter().find(|phi| phi.reg == Reg::S(EXEC)) {
        return Some(phi.value);
    }
    if b == 0 {
        return p.inputs.iter().find(|(r, _)| *r == Reg::S(EXEC)).map(|&(_, v)| v);
    }
    exec_out(p, *p.blocks[b].preds.first()?)
}

/// Monotone greatest-fixed-point proof that every EXEC value in `region` is a subset of `bound`
/// (with `bound_bool = st.masks[bound]`).
///
/// Unlike a single-shot BDD `sat(m, !e)` check, this handles loop-carried EXEC phis where
/// every incoming edge starts inside `bound` and back-edges only shrink `EXEC` via `s_and_b64`,
/// `s_and_saveexec_b64`, `s_andn2_b64`, `v_cmpx_*`, etc.
fn prove_exec_subset(
    p: &Program,
    st: &Structured,
    region: &[usize],
    bound: Value,
    bound_bool: Bool,
    loop_header: Option<usize>,
) -> Result<(), Why> {
    let region_set: FxHashSet<usize> = region.iter().copied().collect();
    let mut candidates: FxHashSet<Value> = FxHashSet::default();
    let mut exec_values: Vec<Value> = Vec::new();

    // Collect all scalar mask values defined inside `region` (candidate phis + insts).
    for &r in region {
        let block = &p.blocks[r];
        for phi in &block.phis {
            if phi.reg == Reg::S(EXEC) {
                exec_values.push(phi.value);
            } else if phi.reg == Reg::S(EXEC + 1)
                && !block.phis.iter().any(|lo| lo.reg == Reg::S(EXEC))
            {
                return Err("EXEC's high dword joined alone");
            }
            if matches!(phi.reg, Reg::S(_)) {
                candidates.insert(phi.value);
            }
        }
        for inst in &block.insts {
            if let Some(v) = inst.write(Reg::S(EXEC)) {
                exec_values.push(v);
            } else if inst.write(Reg::S(EXEC + 1)).is_some() {
                return Err("EXEC's high dword written alone");
            }
            for &(reg, v) in &inst.writes {
                if matches!(reg, Reg::S(_)) {
                    candidates.insert(v);
                }
            }
        }
    }

    // Helper: known subset of `bound` via BDD `st.masks` or identity.
    let mut bdd_subset: FxHashMap<Value, bool> = FxHashMap::default();
    let mut is_bdd_sub = |v: Value| -> bool {
        if v == bound {
            return true;
        }
        *bdd_subset.entry(v).or_insert_with(|| {
            let Some(&m) = st.masks.get(&v) else {
                return false;
            };
            if m == Bool::FALSE || m == bound_bool {
                return true;
            }
            let mut fixed = FxHashMap::default();
            let mut budget = SAT_BUDGET;
            !sat(&st.bools, &[(m, true), (bound_bool, false)], &mut fixed, &mut budget)
        })
    };

    // Greatest fixed point: start with all in-region candidates assumed subset, then shrink.
    let mut subset: FxHashSet<Value> = candidates.clone();
    subset.insert(bound);

    let check_op_sub = |inst: &Inst, dst: Value, subset: &FxHashSet<Value>, is_bdd_sub: &mut dyn FnMut(Value) -> bool| -> bool {
        if is_bdd_sub(dst) {
            return true;
        }
        let in_sub = |v: Option<Value>, is_bdd_sub: &mut dyn FnMut(Value) -> bool| -> bool {
            v.is_some_and(|x| subset.contains(&x) || is_bdd_sub(x))
        };
        let name = inst.name();
        match &inst.fields {
            Fields::Valu(_) if name.starts_with("v_cmpx_") => {
                // v_cmpx_* sets new_exec = old_exec & cmp
                in_sub(inst.read(Reg::S(EXEC)), is_bdd_sub)
            }
            Fields::Sop { src, .. } => match name {
                "s_mov_b64" => match src.first() {
                    Some(Operand::Const(128)) | Some(Operand::Literal(0)) => true,
                    Some(&Operand::Scalar { code, .. }) => in_sub(inst.read(Reg::S(code)), is_bdd_sub),
                    _ => false,
                },
                "s_and_b64" => src.iter().any(|op| match *op {
                    Operand::Const(128) | Operand::Literal(0) => true,
                    Operand::Scalar { code, .. } => in_sub(inst.read(Reg::S(code)), is_bdd_sub),
                    _ => false,
                }),
                "s_and_saveexec_b64" => {
                    let exec_sub = in_sub(inst.read(Reg::S(EXEC)), is_bdd_sub);
                    if inst.write(Reg::S(EXEC)) == Some(dst) {
                        // new_exec = old_exec & src0
                        let src_sub = match src.first() {
                            Some(Operand::Const(128)) | Some(Operand::Literal(0)) => true,
                            Some(&Operand::Scalar { code, .. }) => in_sub(inst.read(Reg::S(code)), is_bdd_sub),
                            _ => false,
                        };
                        exec_sub || src_sub
                    } else {
                        // saved = old_exec
                        exec_sub
                    }
                }
                "s_andn2_b64" => match src.first() {
                    Some(Operand::Const(128)) | Some(Operand::Literal(0)) => true,
                    Some(&Operand::Scalar { code, .. }) => in_sub(inst.read(Reg::S(code)), is_bdd_sub),
                    _ => false,
                },
                "s_andn2_saveexec_b64" => {
                    let exec_sub = in_sub(inst.read(Reg::S(EXEC)), is_bdd_sub);
                    if inst.write(Reg::S(EXEC)) == Some(dst) {
                        // new_exec = src0 & !old_exec
                        match src.first() {
                            Some(Operand::Const(128)) | Some(Operand::Literal(0)) => true,
                            Some(&Operand::Scalar { code, .. }) => in_sub(inst.read(Reg::S(code)), is_bdd_sub),
                            _ => false,
                        }
                    } else {
                        exec_sub
                    }
                }
                "s_or_b64" | "s_xor_b64" | "s_cselect_b64" => src.len() >= 2
                    && src[..2].iter().all(|op| match *op {
                        Operand::Const(128) | Operand::Literal(0) => true,
                        Operand::Scalar { code, .. } => in_sub(inst.read(Reg::S(code)), is_bdd_sub),
                        _ => false,
                    }),
                _ => false,
            },
            _ => false,
        }
    };

    loop {
        crate::budget::check();
        let mut changed = false;
        for &r in region {
            crate::budget::tick();
            let block = &p.blocks[r];
            for phi in &block.phis {
                if !subset.contains(&phi.value) {
                    continue;
                }
                let ok = is_bdd_sub(phi.value)
                    || if loop_header == Some(r) {
                        let mut any_in_loop = false;
                        let all_in_loop_ok = phi.args.iter().zip(&block.preds).all(|(&a, &pred)| {
                            if region_set.contains(&pred) {
                                any_in_loop = true;
                                subset.contains(&a) || is_bdd_sub(a)
                            } else {
                                true
                            }
                        });
                        any_in_loop && all_in_loop_ok
                    } else {
                        phi.args.iter().all(|&a| subset.contains(&a) || is_bdd_sub(a))
                    };
                if !ok {
                    subset.remove(&phi.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                for &(reg, v) in &inst.writes {
                    if !matches!(reg, Reg::S(_)) || !subset.contains(&v) {
                        continue;
                    }
                    if !check_op_sub(inst, v, &subset, &mut is_bdd_sub) {
                        subset.remove(&v);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    for v in exec_values {
        if !subset.contains(&v) && !is_bdd_sub(v) {
            return Err("an EXEC of the region holds a lane outside the branch's");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Scalar effects & Cross-lane ops
// ---------------------------------------------------------------------------

fn scalar_effect(name: &str) -> bool {
    name.starts_with("s_store")
        || name.starts_with("s_buffer_store")
        || name.starts_with("s_scratch_store")
        || name.starts_with("s_atomic")
        || name.starts_with("s_buffer_atomic")
        || name.starts_with("s_sendmsg")
        || name.starts_with("s_dcache")
        || matches!(name, "s_barrier" | "s_trap" | "s_ttracedata" | "s_setpc_b64" | "s_swappc_b64")
}

/// Whether `inst` requires cross-half synchronization, excluding sites already eliminated by
/// Part A-1 (`uniform_first_lanes`) or Part B (`local_reductions`, `local_firsts`).
fn crosses_lanes(
    st: &Structured,
    inst: &Inst,
    uniform_first_lanes: &FxHashSet<Value>,
    local_firsts: &FxHashSet<Value>,
    local_reduction_insts: &FxHashSet<(usize, usize)>,
    site: (usize, usize),
) -> bool {
    if local_reduction_insts.contains(&site) {
        return false;
    }
    let n = inst.name();
    if n.starts_with("v_readfirstlane") {
        if inst.writes.first().is_some_and(|w| uniform_first_lanes.contains(&w.1)) {
            return false;
        }
        return true;
    }
    if n == "s_ff1_i32_b64" {
        if inst.writes.first().is_some_and(|w| local_firsts.contains(&w.1)) {
            return false;
        }
        return true;
    }
    matches!(inst.fields, Fields::Ds { .. })
        || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
        || n.starts_with("v_readlane")
        || n.starts_with("v_writelane")
        || n.starts_with("v_mbcnt")
        || n.starts_with("v_permlane")
        || n.starts_with("s_bcnt")
        || n.starts_with("s_ff0")
        || n.starts_with("s_ff1")
        || n.starts_with("s_flbit")
        || n.starts_with("s_bitreplicate")
        || n.starts_with("s_quadmask")
        || n.starts_with("s_wqm")
        || super::lower::reads_mask_as_data(st, inst)
}

// ---------------------------------------------------------------------------
// Part A-1: Guarded Uniform `v_readfirstlane` Elimination
// ---------------------------------------------------------------------------

/// Finds `v_readfirstlane_b32` reads whose source VGPR is provably wave-uniform across ALL 64
/// lanes (never reading a lane-guarded VGPR operand, and never reading a VGPR defined inside or
/// joined at a per-half `host_wide` region).
///
/// Returns `(uniform_vgprs_needed, uniform_first_lanes)`.
fn find_uniform_first_lanes(
    p: &Program,
    st: &Structured,
    dom: &[Vec<u64>],
    per_half_blocks: &FxHashSet<usize>,
    per_half_joins: &FxHashSet<usize>,
) -> (FxHashSet<Value>, FxHashSet<Value>) {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);

    // Track blocks dominated by a non-taken `s_cbranch_execz` on a specific EXEC value, so we
    // know `EXEC != 0` at those blocks.
    let mut nonzero_exec_blocks: FxHashMap<usize, FxHashSet<Value>> = FxHashMap::default();
    for (b, block) in p.blocks.iter().enumerate() {
        let Some(last) = block.insts.last() else { continue };
        if last.name() != "s_cbranch_execz" {
            continue;
        }
        let Exit::Branch { not_taken, .. } = block.exit else { continue };
        let Some(e) = last.read(Reg::S(EXEC)) else { continue };
        // `not_taken` is entered only when `e != 0`. If `not_taken` has `b` as its sole pred,
        // every block dominated by `not_taken` knows `e != 0`.
        if p.blocks[not_taken].preds.len() == 1 && p.blocks[not_taken].preds[0] == b {
            nonzero_exec_blocks.entry(not_taken).or_default().insert(e);
        }
    }

    // Track per-instruction EXEC value for every block.
    let mut inst_exec: Vec<Vec<Option<Value>>> = Vec::with_capacity(p.blocks.len());
    for (b, block) in p.blocks.iter().enumerate() {
        let mut cur = exec_in(p, b);
        let mut row = Vec::with_capacity(block.insts.len());
        for inst in &block.insts {
            row.push(cur);
            if let Some(w) = inst.write(Reg::S(EXEC)) {
                cur = Some(w);
            }
        }
        inst_exec.push(row);
    }

    // Collect pure-uniform VALU candidates (outside `per_half_blocks`) and VGPR phis
    // (outside `per_half_blocks` and `per_half_joins`).
    let mut is_pure_valu_candidate: FxHashMap<Value, (usize, usize)> = FxHashMap::default();
    let mut phi_map: FxHashMap<Value, (usize, usize)> = FxHashMap::default();
    let mut everywhere: FxHashSet<Value> = FxHashSet::default();

    for (b, block) in p.blocks.iter().enumerate() {
        if per_half_blocks.contains(&b) {
            continue;
        }
        if !per_half_joins.contains(&b) {
            for (pi, phi) in block.phis.iter().enumerate() {
                if matches!(phi.reg, Reg::V(_)) {
                    everywhere.insert(phi.value);
                    phi_map.insert(phi.value, (b, pi));
                }
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let Fields::Valu(v) = &inst.fields else { continue };
            if v.dpp.is_some()
                || v.sdwa.is_some()
                || name.starts_with("v_mbcnt")
                || name.starts_with("v_cmpx")
                || name.starts_with("v_cmp_")
                || name.starts_with("v_movrel")
                || name.starts_with("v_swaprel")
                || name.starts_with("v_div_fmas")
                || name.contains("lane")
                || name == "v_swap_b32"
                || name.contains("mac_")
                || name == "v_cndmask_b32"
            {
                continue;
            }
            let dst_type = name.rsplit('_').nth(usize::from(name.starts_with("v_cvt_")));
            let preserves_half = matches!(dst_type, Some("b16" | "f16" | "i16" | "u16"))
                && !name.starts_with("v_pk_")
                && !name.starts_with("v_cvt_pk");
            if preserves_half {
                continue;
            }
            if let Some(Operand::Vector { reg, dwords: 1 }) = v.dst
                && let Some(w) = inst.write(Reg::V(reg))
            {
                if st.guards[b][i].is_none() {
                    everywhere.insert(w);
                }
                is_pure_valu_candidate.insert(w, (b, i));
            }
        }
    }

    let valu_operands_everywhere = |b: usize, i: usize, everywhere: &FxHashSet<Value>| -> bool {
        let inst = &p.blocks[b].insts[i];
        let Fields::Valu(vu) = &inst.fields else { unreachable!() };
        vu.src.iter().all(|op| match *op {
            Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
                reg.checked_add(k)
                    .and_then(|r| inst.read(Reg::V(r)))
                    .is_some_and(|x| everywhere.contains(&x))
            }),
            Operand::Scalar { code, dwords } if code != 125 => (0..dwords).all(|k| {
                code.checked_add(k)
                    .and_then(|r| inst.read(Reg::S(r)))
                    .is_some_and(|x| !is_mask(x))
            }),
            Operand::Const(251..=254) | Operand::Attr { .. } => false,
            _ => true,
        })
    };

    // Greatest fixed point 1: `everywhere` — VGPRs whose lowered `self.vals[v]` is provably
    // identical across ALL 64 lanes (unguarded pure-uniform VALU ops and non-per-half phis).
    loop {
        crate::budget::check();
        let mut changed = false;
        let snapshot: Vec<Value> = everywhere.iter().copied().collect();
        for v in snapshot {
            crate::budget::tick();
            if let Some(&(b, pi)) = phi_map.get(&v) {
                let phi = &p.blocks[b].phis[pi];
                if !phi.args.iter().all(|a| everywhere.contains(a)) {
                    everywhere.remove(&v);
                    changed = true;
                }
            } else if let Some(&(b, i)) = is_pure_valu_candidate.get(&v)
                && !valu_operands_everywhere(b, i, &everywhere)
            {
                everywhere.remove(&v);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Greatest fixed point 2: `same` (pre-select uniform) — VGPRs whose `diet.uniform_vals[v]`
    // (the pre-select `raw_x` or parallel `diet_phi`) is provably identical across ALL 64 lanes:
    // - any VALU candidate (guarded or unguarded) whose VGPR inputs are ALL in `everywhere`
    //   (NEVER reading a lane-guarded VGPR operand!) and scalar inputs are non-mask wave-uniform;
    // - any non-per-half VGPR phi whose incoming args are all in `same`.
    let mut same: FxHashSet<Value> = FxHashSet::default();
    for (&v, &(b, i)) in &is_pure_valu_candidate {
        if valu_operands_everywhere(b, i, &everywhere) {
            same.insert(v);
        }
    }
    for &v in phi_map.keys() {
        same.insert(v);
    }
    loop {
        crate::budget::check();
        let mut changed = false;
        let snapshot: Vec<Value> = same.iter().copied().collect();
        for v in snapshot {
            crate::budget::tick();
            if let Some(&(b, pi)) = phi_map.get(&v) {
                let phi = &p.blocks[b].phis[pi];
                if !phi.args.iter().all(|a| same.contains(a)) {
                    same.remove(&v);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Now verify `def_exec` coverage for each `v_readfirstlane_b32`:
    // For a candidate `v ∈ same`, compute whether every active lane at `use_exec` was written:
    // - An unguarded def (`st.guards[b][i].is_none()`) covers ALL lanes (`None` = universal).
    // - A guarded def covers `inst_exec[b][i]`.
    // - A phi at `b` covers `exec_in(p, b)` if on every incoming edge `pred -> b`,
    //   `exec_out(pred)` is covered by `def_exec[arg]` (same SSA value or unguarded).
    let mut def_covers: FxHashMap<Value, Option<Value>> = FxHashMap::default(); // None = all lanes, Some(e) = lanes in e
    for &v in &same {
        if let Some(&(b, i)) = is_pure_valu_candidate.get(&v) {
            if st.guards[b][i].is_none() {
                def_covers.insert(v, None);
            } else if let Some(e) = inst_exec[b][i] {
                def_covers.insert(v, Some(e));
            }
        } else if let Some(&(b, _)) = phi_map.get(&v)
            && let Some(e) = exec_in(p, b)
        {
            def_covers.insert(v, Some(e));
        }
    }
    // Greatest fixed point on phi `def_covers`: drop any phi whose incoming edge isn't covered.
    loop {
        crate::budget::check();
        let mut changed = false;
        for &v in &same {
            crate::budget::tick();
            let Some(&(b, pi)) = phi_map.get(&v) else { continue };
            if !def_covers.contains_key(&v) {
                continue;
            }
            let phi = &p.blocks[b].phis[pi];
            let block = &p.blocks[b];
            let ok = phi.args.iter().zip(&block.preds).all(|(&arg, &pred)| {
                let Some(cov) = def_covers.get(&arg) else {
                    return false;
                };
                match cov {
                    None => true,
                    Some(e_def) => exec_out(p, pred) == Some(*e_def),
                }
            });
            if !ok {
                def_covers.remove(&v);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let exec_is_sub = |use_e: Value, def_cov: Option<Value>| -> bool {
        let Some(def_e) = def_cov else { return true };
        if use_e == def_e {
            return true;
        }
        let (Some(&um), Some(&dm)) = (st.masks.get(&use_e), st.masks.get(&def_e)) else {
            return false;
        };
        let mut fixed = FxHashMap::default();
        let mut budget = SAT_BUDGET;
        !sat(&st.bools, &[(um, true), (dm, false)], &mut fixed, &mut budget)
    };

    let exec_known_nonzero = |b: usize, use_e: Value, guard_none: bool| -> bool {
        if guard_none {
            return true;
        }
        nonzero_exec_blocks
            .iter()
            .any(|(&dom_b, execs)| bit_in(&dom[b], dom_b) && execs.contains(&use_e))
    };

    // Collect `v_readfirstlane_b32` sites that pass all checks.
    let mut uniform_first_lanes: FxHashSet<Value> = FxHashSet::default();
    let mut root_vgprs: Vec<Value> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() != "v_readfirstlane_b32" {
                continue;
            }
            let Fields::Valu(vu) = &inst.fields else { continue };
            let Some(&Operand::Vector { reg, .. }) = vu.src.first() else { continue };
            let Some(src_v) = inst.read(Reg::V(reg)) else { continue };
            let Some(dst_v) = inst.writes.first().map(|w| w.1) else { continue };
            let Some(&cov) = def_covers.get(&src_v) else { continue };
            let guard_none = st.guards[b][i].is_none();
            let Some(use_e) = inst_exec[b][i] else { continue };
            if !exec_is_sub(use_e, cov) {
                continue;
            }
            if !exec_known_nonzero(b, use_e, guard_none) {
                continue;
            }
            uniform_first_lanes.insert(dst_v);
            root_vgprs.push(src_v);
        }
    }

    // Collect only the transitive closure of `uniform_vgprs` actually needed by `uniform_first_lanes`
    // (roots and recursive phi incoming values; VALU operands are read from `self.vals`).
    let mut needed: FxHashSet<Value> = FxHashSet::default();
    let mut stack = root_vgprs;
    while let Some(v) = stack.pop() {
        if !needed.insert(v) {
            continue;
        }
        if let Some(&(b, pi)) = phi_map.get(&v) {
            for &a in &p.blocks[b].phis[pi].args {
                stack.push(a);
            }
        }
    }

    (needed, uniform_first_lanes)
}

// ---------------------------------------------------------------------------
// Part B: Per-Half Commuting Atomics Without Return
// ---------------------------------------------------------------------------

/// Matching commuting atomic name for an integer `WaveOp`.
/// Float-to-int chains are intentionally excluded: when one half is all-NaN and the other is
/// finite (or both halves are all-NaN), per-half `fmin/fmax -> cvt_i32_f32` cannot match
/// full-wave `minNum/maxNum -> cvt(NaN)=0` without cross-half NaN coordination.
fn matching_int_atomic(op: WaveOp) -> Option<&'static str> {
    match op {
        WaveOp::MinI => Some("buffer_atomic_smin"),
        WaveOp::MaxI => Some("buffer_atomic_smax"),
        WaveOp::MinU => Some("buffer_atomic_umin"),
        WaveOp::MaxU => Some("buffer_atomic_umax"),
        WaveOp::AddU => Some("buffer_atomic_add"),
        WaveOp::And => Some("buffer_atomic_and"),
        WaveOp::Or => Some("buffer_atomic_or"),
        WaveOp::Xor => Some("buffer_atomic_xor"),
        _ => None,
    }
}

/// Whether `inst` is a pure memory read / address / ALU op with no side effects.
fn is_side_effect_free_in_atomic_region(inst: &Inst) -> bool {
    let n = inst.name();
    if scalar_effect(n) || matches!(inst.fields, Fields::Ds { .. }) {
        return false;
    }
    match &inst.fields {
        Fields::Smem { .. } => !n.contains("store") && !n.contains("atomic"),
        Fields::Valu(v) => v.dpp.is_none() && !n.contains("lane") && !n.starts_with("v_mbcnt"),
        Fields::Sop { .. } => true,
        Fields::Sopp { .. } => n.starts_with("s_waitcnt") || n == "s_nop" || n == "s_branch",
        _ => false,
    }
}

/// Result of Part B analysis.
struct CommutingAtomics {
    local_reductions: FxHashSet<Value>,
    local_firsts: FxHashSet<Value>,
    /// `(block, inst)` inside matched whole-wave sections (so `crosses_lanes` ignores them).
    local_reduction_insts: FxHashSet<(usize, usize)>,
    /// `s_cbranch_execz` blocks after matched `v_cmpx_eq_i32` (may be made `host_wide`).
    local_atomic_branches: FxHashSet<usize>,
}

fn find_commuting_atomics(
    p: &Program,
    st: &Structured,
    sections: &[FxHashMap<usize, Section>],
    pdom: &[Option<usize>],
) -> CommutingAtomics {
    let mut out = CommutingAtomics {
        local_reductions: FxHashSet::default(),
        local_firsts: FxHashSet::default(),
        local_reduction_insts: FxHashSet::default(),
        local_atomic_branches: FxHashSet::default(),
    };

    // Map every SSA Value to its defining (block, inst_idx), and count total uses.
    let mut def_site: FxHashMap<Value, (usize, usize)> = FxHashMap::default();
    let mut use_sites: FxHashMap<Value, Vec<(usize, usize)>> = FxHashMap::default();
    let mut phi_uses: FxHashSet<Value> = FxHashSet::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            for &a in &phi.args {
                phi_uses.insert(a);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def_site.insert(w, (b, i));
            }
            for &(_, r) in &inst.reads {
                use_sites.entry(r).or_default().push((b, i));
            }
        }
    }

    // Index all `Shape::Active` reduction outputs: `val -> (op, mask_bool, block, start, end)`.
    let mut reductions: FxHashMap<Value, (WaveOp, Bool, usize, usize, usize)> = FxHashMap::default();
    for (b, secs) in sections.iter().enumerate() {
        for (&start, sec) in secs {
            for (&w, &sh) in &sec.shapes {
                if let Shape::Active(op, _, mask, _) = sh
                    && let Some(&mb) = st.masks.get(&mask)
                {
                    reductions.insert(w, (op, mb, b, start, sec.end));
                }
            }
        }
    }
    if reductions.is_empty() {
        return out;
    }

    // Scan for `s_ff1_i32_b64 s_first, exec_mask` -> `v_cmpx_eq_{i,u}32 exec, s_first, lane_id`
    // -> optional `s_cbranch_execz join` -> atomic-only region.
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() != "s_ff1_i32_b64" {
                continue;
            }
            let Fields::Sop { src, .. } = &inst.fields else { continue };
            let Some(&Operand::Scalar { code, .. }) = src.first() else { continue };
            let Some(mask_val) = inst.read(Reg::S(code)) else { continue };
            let Some(&mask_bool) = st.masks.get(&mask_val) else { continue };
            let Some(first_val) = inst.writes.first().map(|w| w.1) else { continue };
            if phi_uses.contains(&first_val) {
                continue;
            }
            let Some(f_uses) = use_sites.get(&first_val) else { continue };
            if f_uses.len() != 1 {
                continue;
            }
            let (cb, ci) = f_uses[0];
            if cb != b || ci <= i {
                continue;
            }
            let cmp = &p.blocks[cb].insts[ci];
            if !matches!(cmp.name(), "v_cmpx_eq_i32" | "v_cmpx_eq_u32") {
                continue;
            }
            // Verify the other operand of `v_cmpx_eq` is exact console lane id:
            // `v_mbcnt_hi_u32_b32(-1, v_mbcnt_lo_u32_b32(-1, 0))` covering `mask_bool`.
            let is_neg1 = |op: &Operand| matches!(*op, Operand::Const(193) | Operand::Literal(u32::MAX));
            let is_zero = |op: &Operand| matches!(*op, Operand::Const(128) | Operand::Literal(0));
            let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
            let def_covers_mask = |db: usize, di: usize, target_mask: Bool| -> bool {
                if st.guards[db][di].is_none() {
                    return true;
                }
                let Some(def_e) = p.blocks[db].insts[di].read(Reg::S(EXEC)) else {
                    return false;
                };
                let Some(&dm) = st.masks.get(&def_e) else {
                    return false;
                };
                if dm == target_mask {
                    return true;
                }
                let mut fixed = FxHashMap::default();
                let mut budget = SAT_BUDGET;
                !sat(&st.bools, &[(target_mask, true), (dm, false)], &mut fixed, &mut budget)
            };
            let Fields::Valu(cv) = &cmp.fields else { continue };
            let other_v = cv.src.iter().find_map(|op| match *op {
                Operand::Vector { reg, .. } => cmp.read(Reg::V(reg)),
                _ => None,
            });
            let Some(lane_v) = other_v else { continue };
            let is_lane_id = def_site.get(&lane_v).is_some_and(|&(hb, hi)| {
                let hinst = &p.blocks[hb].insts[hi];
                if hinst.name() != "v_mbcnt_hi_u32_b32" || !def_covers_mask(hb, hi, mask_bool) {
                    return false;
                }
                let Fields::Valu(hv) = &hinst.fields else { return false };
                if hv.dpp.is_some() || hv.sdwa.is_some() || hv.src.len() < 2 || !is_neg1(&hv.src[0]) {
                    return false;
                }
                let Operand::Vector { reg: lo_reg, dwords: 1 } = hv.src[1] else {
                    return false;
                };
                let Some(lo_v) = hinst.read(Reg::V(lo_reg)) else { return false };
                def_site.get(&lo_v).is_some_and(|&(lb, li)| {
                    let linst = &p.blocks[lb].insts[li];
                    if linst.name() != "v_mbcnt_lo_u32_b32" || !def_covers_mask(lb, li, mask_bool) {
                        return false;
                    }
                    let Fields::Valu(lv) = &linst.fields else { return false };
                    lv.dpp.is_none()
                        && lv.sdwa.is_none()
                        && lv.src.len() >= 2
                        && is_neg1(&lv.src[0])
                        && is_zero(&lv.src[1])
                })
            });
            if !is_lane_id {
                continue;
            }
            // Verify `v_cmpx_eq` runs under `mask_val` (same mask as `s_ff1_i32_b64`).
            if cmp.read(Reg::S(EXEC)).and_then(|e| st.masks.get(&e).copied()) != Some(mask_bool) {
                continue;
            }
            let Some(single_exec) = cmp.write(Reg::S(EXEC)) else { continue };

            // Expect `s_cbranch_execz join` right after `v_cmpx_eq` (at end of block `b`).
            let next_i = ci + 1;
            if next_i + 1 != block.insts.len()
                || block.insts[next_i].name() != "s_cbranch_execz"
                || block.insts[next_i].read(Reg::S(EXEC)) != Some(single_exec)
            {
                continue;
            }
            let Some(join) = pdom[b] else { continue };
            let Ok(region) = forward_region(p, b, join) else { continue };
            if region.is_empty() {
                continue;
            }
            let region_set: FxHashSet<usize> = region.iter().copied().collect();
            // Require acyclic region and no live-out scalars.
            if region.iter().any(|&r| p.blocks[r].exit.successors().contains(&b)) {
                continue;
            }

            // Inspect every instruction in `region`: must be either side-effect-free or a
            // return-value-unused commuting `buffer_atomic_*` fed by a matching reduction.
            let mut matched_reds: FxHashSet<Value> = FxHashSet::default();
            let mut chain_vals: FxHashSet<Value> = FxHashSet::default();
            let mut atomic_count = 0usize;
            let mut region_ok = true;
            let mut region_scalars: FxHashSet<Value> = FxHashSet::default();
            let mut region_vgprs: FxHashSet<Value> = FxHashSet::default();

            for &r in &region {
                for phi in &p.blocks[r].phis {
                    if matches!(phi.reg, Reg::V(_)) {
                        region_vgprs.insert(phi.value);
                    } else {
                        region_scalars.insert(phi.value);
                    }
                }
                for rinst in &p.blocks[r].insts {
                    for &(reg, w) in &rinst.writes {
                        if matches!(reg, Reg::V(_)) {
                            region_vgprs.insert(w);
                        } else if !matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                            region_scalars.insert(w);
                        }
                    }
                    let rn = rinst.name();
                    if rn.starts_with("buffer_atomic_") {
                        let Fields::Buffer { data, addr, rsrc, soffset, offen, idxen, cache, lds, tfe, .. } = &rinst.fields else {
                            region_ok = false;
                            break;
                        };
                        // Must be return-value-unused (`!glc`), not LDS/TFE, and execute under `single_exec`.
                        if cache.glc || *lds || *tfe || rinst.read(Reg::S(EXEC)) != Some(single_exec) {
                            region_ok = false;
                            break;
                        }
                        // Descriptor and soffset must be scalar/constant (uniform).
                        if !matches!(rsrc, Operand::Scalar { .. })
                            || matches!(soffset, Operand::Vector { .. })
                        {
                            region_ok = false;
                            break;
                        }
                        // Address VGPR (if used via offen/idxen) must come from a non-mask
                        // scalar/constant move covering both halves' first active lanes.
                        if (*offen || *idxen)
                            && let Operand::Vector { reg, .. } = *addr
                        {
                            let Some(av) = rinst.read(Reg::V(reg)) else {
                                region_ok = false;
                                break;
                            };
                            let uniform_addr = def_site.get(&av).is_some_and(|&(ab, ai)| {
                                let ainst = &p.blocks[ab].insts[ai];
                                if ainst.name() != "v_mov_b32" {
                                    return false;
                                }
                                let Fields::Valu(v) = &ainst.fields else { return false };
                                if v.dpp.is_some() || v.sdwa.is_some() {
                                    return false;
                                }
                                let src_ok = match v.src.first() {
                                    Some(&Operand::Scalar { code, dwords: 1 }) if code != 125 => {
                                        ainst.read(Reg::S(code)).is_some_and(|x| !is_mask(x))
                                    }
                                    Some(Operand::Const(c)) if !(251..=254).contains(c) => true,
                                    Some(Operand::Literal(_)) => true,
                                    _ => false,
                                };
                                if !src_ok {
                                    return false;
                                }
                                if region_set.contains(&ab) {
                                    st.guards[ab][ai].is_none()
                                        || ainst.read(Reg::S(EXEC)) == Some(single_exec)
                                } else {
                                    def_covers_mask(ab, ai, mask_bool)
                                }
                            });
                            if !uniform_addr {
                                region_ok = false;
                                break;
                            }
                        }
                        // Trace data operand back to a matching `Shape::Active` reduction.
                        let Some(Operand::Vector { reg: dreg, dwords: 1 }) = *data else {
                            region_ok = false;
                            break;
                        };
                        let Some(dv) = rinst.read(Reg::V(dreg)) else {
                            region_ok = false;
                            break;
                        };
                        if let Some((red_v, used_chain)) = trace_commuting_data(
                            p, &def_site, &reductions, &region_set, dv, rn, mask_bool,
                        ) {
                            matched_reds.insert(red_v);
                            chain_vals.extend(used_chain);
                            atomic_count += 1;
                        } else {
                            region_ok = false;
                            break;
                        }
                    } else if !is_side_effect_free_in_atomic_region(rinst) {
                        region_ok = false;
                        break;
                    }
                }
                if !region_ok {
                    break;
                }
            }

            if !region_ok || atomic_count == 0 || matched_reds.is_empty() {
                continue;
            }

            // Ensure no scalar or VGPR written in `region` is read outside `region` (since both
            // halves' first active lanes now execute `region` instead of only wave64's first lane).
            let value_escapes = p.blocks.iter().enumerate().any(|(rb, blk)| {
                if region_set.contains(&rb) {
                    return false;
                }
                blk.phis.iter().any(|phi| {
                    phi.args
                        .iter()
                        .any(|a| region_scalars.contains(a) || region_vgprs.contains(a))
                }) || blk.insts.iter().any(|ins| {
                    ins.reads
                        .iter()
                        .any(|(_, v)| region_scalars.contains(v) || region_vgprs.contains(v))
                })
            });
            if value_escapes {
                continue;
            }

            // Ensure every matched reduction is ONLY consumed inside `region` (by the matched
            // atomic chains, never elsewhere).
            let red_escapes = matched_reds.iter().any(|&rv| {
                phi_uses.contains(&rv)
                    || use_sites.get(&rv).is_some_and(|uses| {
                        uses.iter().any(|&(ub, ui)| {
                            !region_set.contains(&ub)
                                || !p.blocks[ub].insts[ui]
                                    .writes
                                    .iter()
                                    .any(|(_, w)| chain_vals.contains(w))
                                    && !p.blocks[ub].insts[ui].name().starts_with("buffer_atomic_")
                        })
                    })
            });
            if red_escapes {
                continue;
            }

            // Admit this entire group!
            out.local_firsts.insert(first_val);
            out.local_atomic_branches.insert(b);
            for rv in matched_reds {
                out.local_reductions.insert(rv);
                let (_, _, rb, start, end) = reductions[&rv];
                for j in start..=end {
                    out.local_reduction_insts.insert((rb, j));
                }
            }
        }
    }

    out
}

/// Traces `val` backwards inside `region_set` through direct `v_mov_b32` copies back to an
/// exact integer `Shape::Active` reduction with `mask_bool`.
fn trace_commuting_data(
    p: &Program,
    def_site: &FxHashMap<Value, (usize, usize)>,
    reductions: &FxHashMap<Value, (WaveOp, Bool, usize, usize, usize)>,
    region_set: &FxHashSet<usize>,
    start_val: Value,
    atomic_name: &str,
    mask_bool: Bool,
) -> Option<(Value, Vec<Value>)> {
    let mut cur = start_val;
    let mut visited = Vec::new();

    for _ in 0..16 {
        if let Some(&(op, mb, ..)) = reductions.get(&cur) {
            if mb != mask_bool {
                return None;
            }
            return (matching_int_atomic(op) == Some(atomic_name)).then_some((cur, visited));
        }
        let &(db, di) = def_site.get(&cur)?;
        if !region_set.contains(&db) {
            return None;
        }
        visited.push(cur);
        let inst = &p.blocks[db].insts[di];
        let Fields::Valu(v) = &inst.fields else { return None };
        if v.dpp.is_some() || v.sdwa.is_some() || v.clamp || v.omod != 0 {
            return None;
        }
        let read_op = |op: &Operand| -> Option<Value> {
            match *op {
                Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
                Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)),
                _ => None,
            }
        };
        if inst.name() == "v_mov_b32" {
            cur = read_op(v.src.first()?)?;
        } else {
            return None;
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Part A-2: Minimal-Sync Scheduled Local Branches & Local Loops
// ---------------------------------------------------------------------------

/// Whether no scalar the region defines (SGPR or SCC, not EXEC), directly or
/// through phis outside it, is read past the region or joined into EXEC there.
/// `users`: the users of `p`'s values.
fn no_live_out_scalars(p: &Program, users: &Users, region: &[usize]) -> Result<(), Why> {
    let inside: FxHashSet<usize> = region.iter().copied().collect();
    let scalar = |r: Reg| !matches!(r, Reg::V(_)) && !is_exec(r);
    let mut tainted: FxHashSet<Value> = FxHashSet::default();
    let mut todo = Vec::new();
    for &r in region {
        let block = &p.blocks[r];
        let phis = block.phis.iter().map(|phi| (phi.reg, phi.value));
        let writes = block.insts.iter().flat_map(|i| i.writes.iter().copied());
        for (_, v) in phis.chain(writes).filter(|&(reg, _)| scalar(reg)) {
            if tainted.insert(v) {
                todo.push(v);
            }
        }
    }
    while let Some(v) = todo.pop() {
        crate::budget::tick();
        for &(b, k) in users.phis_of(v) {
            let phi = &p.blocks[b].phis[k];
            if !inside.contains(&b) && scalar(phi.reg) && tainted.insert(phi.value) {
                todo.push(phi.value);
            }
        }
    }
    // The first block past the region with such a use, and there a read
    // before a join into EXEC.
    let mut first: Option<(usize, bool)> = None;
    for &v in &tainted {
        let reads = users.insts_of(v).iter().map(|&(b, _)| (b, false));
        let joins = users
            .phis_of(v)
            .iter()
            .filter(|&&(b, k)| is_exec(p.blocks[b].phis[k].reg))
            .map(|&(b, _)| (b, true));
        for at in reads.chain(joins).filter(|(b, _)| !inside.contains(b)) {
            first = Some(first.map_or(at, |f| f.min(at)));
        }
    }
    match first {
        None => Ok(()),
        Some((_, false)) => Err("a scalar of the region read past it"),
        Some((_, true)) => Err("a scalar of the region joined into EXEC"),
    }
}

fn is_exec(r: Reg) -> bool {
    matches!(r, Reg::S(n) if n == EXEC || n == EXEC + 1)
}

/// Admitted local branch shape.
enum LocalShape {
    Forward { join: usize, region: Vec<usize> },
    Loop { header: usize, exit: usize, body: Vec<usize> },
}

impl LocalShape {
    fn blocks(&self) -> &[usize] {
        match self {
            Self::Forward { region, .. } => region,
            Self::Loop { body, .. } => body,
        }
    }
}

/// Checks whether wave-wide branch `b` can be decided per host half (either forward diamond/skip
/// possibly containing inner local loops, OR a single-exit natural loop latch).
#[allow(clippy::too_many_arguments)]
fn check_local_branch(
    p: &Program,
    st: &Structured,
    b: usize,
    dom: &[Vec<u64>],
    pdom: &[Option<usize>],
    uniform_first_lanes: &FxHashSet<Value>,
    local_firsts: &FxHashSet<Value>,
    local_reduction_insts: &FxHashSet<(usize, usize)>,
    users: &Users,
) -> Result<LocalShape, Why> {
    let LaneExit::Branch { when, .. } = st.exits[b] else {
        return Err("not a branch");
    };
    let any = st.wave_any.get(b).copied().flatten().ok_or("not a wave-wide branch")?;

    // Check if `b` is a loop latch: one target `cont` either dominates `b` directly or is a
    // single-predecessor back-edge trampoline (`b -> cont -> header`) where `header` dominates `b`.
    if let Exit::Branch { taken, not_taken } = p.blocks[b].exit {
        let latch_header = |target: usize| -> Option<usize> {
            if bit_in(&dom[b], target) {
                return Some(target);
            }
            if p.blocks[target].preds == [b]
                && let Exit::Jump(h) = p.blocks[target].exit
                && bit_in(&dom[b], h)
            {
                return Some(h);
            }
            None
        };
        let back = if let Some(h) = latch_header(taken) && latch_header(not_taken).is_none() {
            Some((h, taken, not_taken, true))
        } else if let Some(h) = latch_header(not_taken) && latch_header(taken).is_none() {
            Some((h, not_taken, taken, false))
        } else {
            None
        };
        if let Some((header, cont, exit, continue_when_taken)) = back {
            let mut body = natural_loop(p, header, b);
            if cont != header && !body.contains(&cont) {
                body.push(cont);
                body.sort_unstable();
            }
            let body_set: FxHashSet<usize> = body.iter().copied().collect();
            if body_set.contains(&exit) {
                return Err("loop exit inside loop body");
            }
            // Single-exit loop and no End/Indirect inside body.
            for &r in &body {
                if matches!(p.blocks[r].exit, Exit::End | Exit::Indirect) {
                    return Err("an end inside the loop");
                }
                for s in p.blocks[r].exit.successors() {
                    if !body_set.contains(&s) && s != exit {
                        return Err("a loop with multiple exits");
                    }
                }
            }
            for &r in &body {
                for (ii, inst) in p.blocks[r].insts.iter().enumerate() {
                    if scalar_effect(inst.name()) {
                        return Err("a scalar store, message or barrier in the loop");
                    }
                    if crosses_lanes(st, inst, uniform_first_lanes, local_firsts, local_reduction_insts, (r, ii)) {
                        return Err("a cross-lane operation in the loop");
                    }
                }
            }
            // Idle-half safety on loop back-edge:
            // If `continue_when_taken` and `any`: loop continues while SOME lane has `when == true`;
            // a half that exits early has `when == false` on all its lanes. We need the EXEC
            // produced on the back-edge (`cont`, or `header` if `cont == header`) to be `⊆ when`,
            // and every EXEC in the loop on that iteration to stay `⊆ when`!
            let (continue_mask_bool, continue_holds) = if continue_when_taken && any {
                (when, true)
            } else if !continue_when_taken && !any {
                (when, false)
            } else {
                return Err("a loop latch that can exit with active lanes");
            };
            let scc_mask = p.blocks[b]
                .insts
                .last()
                .and_then(|i| i.read(Reg::Scc))
                .and_then(|scc| st.scc_some.get(&scc).copied());
            let back_exec = p.blocks[cont]
                .insts
                .iter()
                .find_map(|i| i.write(Reg::S(EXEC)))
                .or_else(|| {
                    p.blocks[header]
                        .insts
                        .iter()
                        .find_map(|i| i.write(Reg::S(EXEC)))
                })
                .or_else(|| exec_in(p, header))
                .ok_or("no EXEC at loop back-edge")?;
            let Some(&be_bool) = st.masks.get(&back_exec) else {
                return Err("loop back-edge EXEC is no known mask");
            };
            let mut fixed = FxHashMap::default();
            let mut budget = SAT_BUDGET;
            let bounded_by_when = !sat(
                &st.bools,
                &[(be_bool, true), (continue_mask_bool, !continue_holds)],
                &mut fixed,
                &mut budget,
            );
            let bounded_by_scc = scc_mask.is_some_and(|sm| {
                let mut f = FxHashMap::default();
                let mut bg = SAT_BUDGET;
                !sat(&st.bools, &[(be_bool, true), (sm, false)], &mut f, &mut bg)
            });
            if !bounded_by_when && !bounded_by_scc {
                return Err("loop back-edge EXEC not bounded by latch condition");
            }
            // Prove every EXEC inside the loop body on back-edge iterations stays ⊆ `back_exec`.
            prove_exec_subset(p, st, &body, back_exec, be_bool, Some(header))?;
            // Prove monotone shrinking: every EXEC in the loop body (including `back_exec`) stays
            // ⊆ `exec_in(header)` so an exited lane can never re-enter on a later iteration.
            let header_exec = exec_in(p, header).ok_or("no EXEC at loop header")?;
            let Some(&he_bool) = st.masks.get(&header_exec) else {
                return Err("loop header EXEC is no known mask");
            };
            prove_exec_subset(p, st, &body, header_exec, he_bool, Some(header))?;
            // Verify exit EXEC: either `exec_out(b)` is dead outside the loop body (e.g. `exit`
            // restores outer EXEC immediately), or `exec_out(b)` is bounded by the continue mask
            // so an early-exiting half has EXEC == 0 at `exit` on any iteration.
            let latch_exec = exec_out(p, b).ok_or("no EXEC at loop latch")?;
            let latch_exec_escapes = p.blocks.iter().enumerate().any(|(rb, blk)| {
                if body_set.contains(&rb) {
                    return false;
                }
                blk.phis.iter().any(|phi| phi.args.contains(&latch_exec))
                    || blk.insts.iter().any(|ins| ins.reads.iter().any(|&(_, v)| v == latch_exec))
            });
            if latch_exec_escapes {
                let Some(&le_bool) = st.masks.get(&latch_exec) else {
                    return Err("loop exit EXEC escapes and is no known mask");
                };
                let mut f = FxHashMap::default();
                let mut bg = SAT_BUDGET;
                let exit_by_when = !sat(
                    &st.bools,
                    &[(le_bool, true), (continue_mask_bool, !continue_holds)],
                    &mut f,
                    &mut bg,
                );
                let exit_by_scc = scc_mask.is_some_and(|sm| {
                    let mut f2 = FxHashMap::default();
                    let mut bg2 = SAT_BUDGET;
                    !sat(&st.bools, &[(le_bool, true), (sm, false)], &mut f2, &mut bg2)
                });
                if !exit_by_when && !exit_by_scc {
                    return Err("loop exit EXEC escapes without being bounded by latch condition");
                }
            }
            no_live_out_scalars(p, users, &body)?;
            return Ok(LocalShape::Loop { header, exit, body });
        }
    }

    // Forward branch: `b` -> `join = IPDOM(b)`
    let join = pdom[b].ok_or("no join")?;
    let region = forward_region(p, b, join)?;
    let exec = exec_out(p, b).ok_or("no EXEC at the branch")?;
    let e = *st.masks.get(&exec).ok_or("EXEC at the branch is no known mask")?;
    if !deviates_only_idle(&st.bools, when, any, e) {
        return Err("a half with active lanes can decide otherwise");
    }
    for &r in &region {
        for (ii, inst) in p.blocks[r].insts.iter().enumerate() {
            if scalar_effect(inst.name()) {
                return Err("a scalar store, message or barrier in the region");
            }
            if crosses_lanes(st, inst, uniform_first_lanes, local_firsts, local_reduction_insts, (r, ii)) {
                return Err("a cross-lane operation in the region");
            }
        }
    }
    prove_exec_subset(p, st, &region, exec, e, None)?;
    no_live_out_scalars(p, users, &region)?;
    Ok(LocalShape::Forward { join, region })
}

/// Computes the complete `DietPlan` for a compute program (both Part A and Part B according to
/// [`mode`]).
///
/// - When `scheduled` is true (called from `schedule_wave64`), both Part A (`sync`) and Part B
///   (`atomic`) may apply.
/// - When `scheduled` is false (split form, e.g. `66081415`), Part B (`atomic`) and Part A-1
///   (`uniform_first_lanes`) apply without altering `host_wide` (except for matched Part-B
///   `s_cbranch_execz` if in `wide`).
pub(crate) fn plan(
    p: &Program,
    st: &Structured,
    wide: &FxHashSet<usize>,
    group: u32,
    scheduled: bool,
) -> DietPlan {
    let m = mode();
    if !m.any() || !p.wave64 || group <= 32 {
        return DietPlan::default();
    }

    let dom = dominators(p);
    let pdom = post_dominators(p);

    // Part A-1: Guarded uniform `v_readfirstlane` (scheduled form only; split-form `v_readfirstlane`
    // without an exchange saves 0 barriers and would cause no-op DXIL churn).
    let empty_blocks = FxHashSet::default();
    let (mut uniform_vgprs, mut uniform_first_lanes) = if scheduled && m.sync {
        find_uniform_first_lanes(p, st, &dom, &empty_blocks, &empty_blocks)
    } else {
        (FxHashSet::default(), FxHashSet::default())
    };

    // Part B: Per-half commuting atomics without return
    let atomics = if m.atomic {
        let sections: Vec<_> = (0..p.blocks.len())
            .map(|b| super::wave::sections(p, b))
            .collect();
        find_commuting_atomics(p, st, &sections, &pdom)
    } else {
        CommutingAtomics {
            local_reductions: FxHashSet::default(),
            local_firsts: FxHashSet::default(),
            local_reduction_insts: FxHashSet::default(),
            local_atomic_branches: FxHashSet::default(),
        }
    };

    // Part A-2: Minimal-sync local branches & local loops (scheduled form, 64-thread group)
    let mut host_wide = FxHashSet::default();
    let mut forward_joins = Vec::new();
    let mut loop_exits = Vec::new();
    let mut local_loop_headers = FxHashSet::default();

    if scheduled && m.sync && group == 64 && !wide.is_empty() {
        let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
        let mut sorted: Vec<usize> = wide.iter().copied().collect();
        sorted.sort_unstable();
        let users = Users::new(p);
        let shapes = loop {
            crate::budget::check();
            let mut shapes: FxHashMap<usize, LocalShape> = FxHashMap::default();
            for &b in &sorted {
                crate::budget::check();
                match check_local_branch(
                    p,
                    st,
                    b,
                    &dom,
                    &pdom,
                    &uniform_first_lanes,
                    &atomics.local_firsts,
                    &atomics.local_reduction_insts,
                    &users,
                ) {
                    Ok(shape) => {
                        shapes.insert(b, shape);
                    }
                    Err(e) if why => eprintln!("WAVE64-BARRIER-DIET keep {:#x}: {e}", p.blocks[b].offset),
                    Err(_) => {}
                }
            }
            // Fixed-point closure: if a region/loop contains any wave-wide branch NOT admitted,
            // drop the enclosing branch too so both halves always reach every exchanged branch
            // in lockstep.
            loop {
                crate::budget::check();
                let out: Vec<usize> = shapes
                    .iter()
                    .filter(|&(&b, shape)| {
                        shape
                            .blocks()
                            .iter()
                            .any(|&r| r != b && wide.contains(&r) && !shapes.contains_key(&r))
                    })
                    .map(|(&b, _)| b)
                    .collect();
                if out.is_empty() {
                    break;
                }
                for b in out {
                    shapes.remove(&b);
                }
            }
            // Mutual consistency between Part A-1 and Part A-2: no `uniform_vgprs` value may be
            // defined inside a per-half region or joined at a per-half join/exit (since halves can
            // take different paths through a per-half region and produce different VGPR values).
            let mut per_half_blocks = FxHashSet::default();
            let mut per_half_joins = FxHashSet::default();
            for shape in shapes.values() {
                per_half_blocks.extend(shape.blocks().iter().copied());
                match *shape {
                    LocalShape::Forward { join, .. } => {
                        per_half_joins.insert(join);
                    }
                    LocalShape::Loop { exit, .. } => {
                        per_half_joins.insert(exit);
                    }
                }
            }
            if uniform_first_lanes.is_empty() || per_half_blocks.is_empty() {
                break shapes;
            }
            let (new_vgprs, mut new_ufl) =
                find_uniform_first_lanes(p, st, &dom, &per_half_blocks, &per_half_joins);
            new_ufl.retain(|v| uniform_first_lanes.contains(v));
            if new_ufl.len() == uniform_first_lanes.len() {
                uniform_vgprs = new_vgprs;
                uniform_first_lanes = new_ufl;
                break shapes;
            }
            uniform_vgprs = new_vgprs;
            uniform_first_lanes = new_ufl;
        };
        if why {
            eprintln!(
                "WAVE64-BARRIER-DIET {} of {} wave-wide branches local, {} uniform_first_lane, {} commuting_atomics",
                shapes.len(),
                wide.len(),
                uniform_first_lanes.len(),
                atomics.local_reductions.len(),
            );
        }
        for (b, shape) in shapes {
            host_wide.insert(b);
            local_loop_headers.extend(shape.blocks().iter().copied());
            match shape {
                LocalShape::Forward { join, .. } => forward_joins.push((b, join)),
                LocalShape::Loop { header, exit, .. } => loop_exits.push((header, b, exit)),
            }
        }
        forward_joins.sort_unstable();
        loop_exits.sort_unstable();
    } else if scheduled && m.atomic && group == 64 && !atomics.local_atomic_branches.is_empty() {
        for b in atomics.local_atomic_branches {
            if wide.contains(&b)
                && let Some(join) = pdom[b]
            {
                host_wide.insert(b);
                forward_joins.push((b, join));
                if let Ok(region) = forward_region(p, b, join) {
                    local_loop_headers.extend(region);
                }
            }
        }
        forward_joins.sort_unstable();
    }

    DietPlan {
        host_wide,
        forward_joins,
        loop_exits,
        local_loop_headers,
        uniform_vgprs,
        uniform_first_lanes,
        local_reductions: atomics.local_reductions,
        local_firsts: atomics.local_firsts,
    }
}

#[cfg(test)]
#[path = "wave64_barrier_diet_tests.rs"]
mod tests;
