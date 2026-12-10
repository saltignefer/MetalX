//! Lowering-side hooks for `VICTORY_SHADER_WAVE64_BARRIER_DIET`
//! (`emit::wave64_barrier_diet`):
//! - Part A-1: guarded-uniform `v_readfirstlane_b32` pre-select scalar tracking.
//! - Part A-2: post-lowering DXIL barrier-freedom verification for forward branches and local loops.
//! - Part B: per-half `s_ff1_i32_b64` and `Shape::Active` reduction lowering without exchange.

use super::*;
use crate::emit::wave64_barrier_diet::{self, DietPlan};

thread_local! {
    /// Plan passed from `schedule_wave64` into `lower_scheduled`.
    static STASHED_PLAN: std::cell::RefCell<Option<DietPlan>> = const { std::cell::RefCell::new(None) };
    /// Branch blocks that failed `check_barrier_diet` on the last lowering attempt.
    static FAILED_BRANCHES: std::cell::RefCell<FxHashSet<usize>> = std::cell::RefCell::new(FxHashSet::default());
}

/// Takes the branch blocks that failed `check_barrier_diet` on the last lowering attempt.
pub(crate) fn take_failed_branches() -> FxHashSet<usize> {
    FAILED_BRANCHES.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

/// Runs `f` with `plan` stashed for the next `Lower::new` (scheduled form).
pub(crate) fn with_plan<R>(plan: DietPlan, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<DietPlan>);
    impl Drop for Restore {
        fn drop(&mut self) {
            STASHED_PLAN.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = STASHED_PLAN.with(|c| c.borrow_mut().replace(plan));
    let _restore = Restore(prev);
    f()
}

/// Per-lowering state for `VICTORY_SHADER_WAVE64_BARRIER_DIET`.
#[derive(Default)]
pub(super) struct DietState {
    pub(super) plan: DietPlan,
    /// Pre-select wave-uniform DXIL i32 value for each `Value` in `plan.uniform_vgprs`.
    pub(super) uniform_vals: FxHashMap<Value, V>,
    /// Parallel scalar phis created for `plan.uniform_vgprs` phis: `(phi_v, ir_block, phi_idx)`.
    pub(super) uniform_phis: Vec<(V, usize, usize)>,
    /// Dedicated back-edge budget alloca for per-half local loops so they never perturb the
    /// shared outer `back_edge_budget` across host halves.
    pub(super) local_budget: Option<V>,
}

impl DietState {
    pub(super) fn new(
        x: &Parts<'_>,
        exchange: &Option<Exchange>,
        scheduled: bool,
    ) -> Self {
        if LOCAL_WAVES.get() || !exchange.as_ref().is_some_and(|e| !e.small) {
            return Self::default();
        }
        let plan = if scheduled {
            STASHED_PLAN.with(|c| c.borrow().clone()).unwrap_or_default()
        } else if wave64_barrier_diet::mode().any() {
            let group = match &x.native.io {
                StageIo::Cs(cs) => cs.threads.iter().product::<u32>(),
                _ => 0,
            };
            wave64_barrier_diet::plan(x.p, x.st, &FxHashSet::default(), group, false)
        } else {
            DietPlan::default()
        };
        Self {
            plan,
            uniform_vals: FxHashMap::default(),
            uniform_phis: Vec::new(),
            local_budget: None,
        }
    }
}

impl Lower<'_> {
    /// Creates a parallel pre-select uniform phi when `phi_val` is in `diet.plan.uniform_vgprs`.
    pub(super) fn diet_phi(&mut self, b: usize, i: usize, phi_val: Value) {
        if self.diet.plan.uniform_vgprs.contains(&phi_val) {
            let v = self.s.m.phi(self.cur, self.s.t.i32);
            self.diet.uniform_vals.insert(phi_val, v);
            self.diet.uniform_phis.push((v, b, i));
        }
    }

    /// Returns the back-edge budget alloca for loop header `to`: per-half local loops use a
    /// dedicated alloca so differing iteration counts between halves never skew the outer
    /// shader-wide `back_edge_budget` (preventing early exit across a barrier).
    pub(super) fn diet_budget_alloca(&mut self, to: usize) -> V {
        if self.diet.plan.local_loop_headers.contains(&to) {
            if let Some(b) = self.diet.local_budget {
                return b;
            }
            let b = self.s.m.alloca(0, self.s.t.i32);
            let zero = self.s.m.i32(0);
            self.s.m.store(0, b, zero);
            self.diet.local_budget = Some(b);
            return b;
        }
        self.back_edge_budget.expect("a shader with loops")
    }

    /// Fills incoming edges of all parallel uniform phis created by [`Self::diet_phi`].
    /// Never substitutes `0` on a missing incoming value: rejects so caller falls back to exchange.
    pub(super) fn diet_fill_phis(&mut self) -> Result<(), Stop> {
        if self.diet.uniform_phis.is_empty() {
            return Ok(());
        }
        let p = self.x.p;
        let phis = std::mem::take(&mut self.diet.uniform_phis);
        for (v, b, i) in phis {
            let phi = &p.blocks[b].phis[i];
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let Some(&val) = self.diet.uniform_vals.get(&phi.args[n]) else {
                    return Err(unsupported(
                        p.blocks[b].offset,
                        "missing barrier-diet uniform phi value",
                    ));
                };
                incoming.push((val, qb));
            }
            self.s.m.set_phi(v, incoming);
        }
        Ok(())
    }

    /// Records the pre-select raw i32 value of a VGPR write when it is in `diet.plan.uniform_vgprs`.
    #[inline]
    pub(super) fn diet_record_write(&mut self, new: Value, raw_x: V) {
        if self.diet.plan.uniform_vgprs.contains(&new) {
            self.diet.uniform_vals.insert(new, raw_x);
        }
    }

    /// If `inst` is an admitted guarded-uniform `v_readfirstlane_b32`, returns the pre-select
    /// wave-uniform DXIL i32 value directly (no LDS exchange, no barrier).
    pub(super) fn diet_uniform_first_lane(&self, inst: &Inst) -> Option<V> {
        let dst = inst.writes.first()?.1;
        if !self.diet.plan.uniform_first_lanes.contains(&dst) {
            return None;
        }
        let Fields::Valu(vu) = &inst.fields else { return None };
        let &Operand::Vector { reg, .. } = vu.src.first()? else { return None };
        let src_v = inst.read(Reg::V(reg))?;
        self.diet.uniform_vals.get(&src_v).copied()
    }

    /// Whether `w` is a Part-B per-half commuting atomic reduction (skips `exchange_halves`).
    #[inline]
    pub(super) fn diet_local_reduction(&self, w: Value) -> bool {
        self.diet.plan.local_reductions.contains(&w)
    }

    /// Part B: lowers an admitted `s_ff1_i32_b64` per host half using `waveActiveBallot` on this
    /// half's 32 lanes (returns `-1` when this half has 0 active lanes, `first_in_half + 0/32`
    /// otherwise — automatic empty-half guard with zero LDS exchange).
    pub(super) fn diet_local_ff1(&mut self, inst: &Inst, lo: Option<Value>, c: usize) -> Result<bool, Why> {
        let Some(lo_val) = lo else { return Ok(false) };
        if !self.diet.plan.local_firsts.contains(&lo_val) {
            return Ok(false);
        }
        let Fields::Sop { src, .. } = &inst.fields else { return Ok(false) };
        let Some(&Operand::Scalar { code, .. }) = src.first() else { return Ok(false) };
        let Some(mask_val) = inst.read(Reg::S(code)) else { return Ok(false) };
        let Some(&mask_bool) = self.x.st.masks.get(&mask_val) else { return Ok(false) };

        let bit = self.boolean(mask_bool, c)?;
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot4 = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        let ballot = self.s.m.extract(c, ballot4, 0);
        let first_in_half = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[ballot]);
        let cl = self.console_lane();
        let (z, k32, neg1) = (self.s.m.i32(0), self.s.m.i32(32), self.s.m.i32(u32::MAX));
        let upper = self.s.m.cmp(c, pred::IUGE, cl, k32);
        let offset = self.s.m.select(c, upper, k32, z);
        let lane = self.s.m.bin(c, Bin::Add, first_in_half, offset);
        let empty = self.s.m.cmp(c, pred::EQ, ballot, z);
        let r = self.s.m.select(c, empty, neg1, lane);
        self.set(lo, Val::I32(r));
        Ok(true)
    }

    /// Post-lowering DXIL deadlock-freedom verification: every forward `host_wide` branch
    /// reconverges at its join without any `dx.op.barrier` or `Ret`, and every local-loop
    /// `host_wide` latch has no `dx.op.barrier` or `Ret` inside its loop body.
    pub(super) fn check_barrier_diet(&self) -> Result<(), Stop> {
        let mut failed = FxHashSet::default();
        let mut first_offset = None;
        for &(b, join) in &self.diet.plan.forward_joins {
            let ok = matches!(
                (self.tail[b], self.block[join]),
                (Some(from), Some(to)) if self.s.m.reconverges_without_barrier(from, to)
            );
            if !ok {
                failed.insert(b);
                first_offset.get_or_insert(self.x.p.blocks[b].offset);
            }
        }
        for &(header, latch, exit) in &self.diet.plan.loop_exits {
            let ok = matches!(
                (self.block[header], self.block[exit]),
                (Some(h), Some(e)) if self.s.m.loop_without_barrier(h, e)
            );
            if !ok {
                failed.insert(latch);
                first_offset.get_or_insert(self.x.p.blocks[latch].offset);
            }
        }
        if let Some(off) = first_offset {
            FAILED_BRANCHES.with(|c| *c.borrow_mut() = failed);
            return Err(unsupported(
                off,
                "a group barrier inside a barrier-diet per-half region",
            ));
        }
        Ok(())
    }
}
