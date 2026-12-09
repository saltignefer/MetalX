//! The encoder loop's side of `VICTORY_METAL_RT_RESOLVE_SCOPE` (R1): its
//! ops as the pure deciders in `metal_rt_resolve_scope` see them, the
//! encoder's plan, the kept-write join and parts, and `shadow`'s dry plan.
//! Every decision is the host-tested module's; this file only feeds it.

use super::super::metal_rt_resolve_scope::{self as scope, DryEncoder, EncoderPlan, PartOp};
use super::{
    BarrierScope, ComputeGrid, ComputeStep, ConcurrentCs, ConcurrentCsConfig, DispatchGrid, HazardWave, INDIRECT_GUARD_QUIET,
    IndirectBatch, IndirectOverlapGuard, MetalBackend, MetalCmd, MetalOp, SerialCs, WaveDecision, fill_title_pass_plan, kept_kind,
    metal_ccs_hazards, parts_between_writes,
};
use super::super::metal_const_window::Entries;
use super::super::metal_submit_plan::{pass_list_splits, sole_backing_head, with_list_barriers};

pub(super) fn part_op(op: &&MetalOp) -> PartOp {
    match op {
        MetalOp::Compute(cmd) => PartOp::Dispatch { resolve: cmd.shader.is_ray_resolve() },
        op if kept_kind(op) => PartOp::Kept,
        MetalOp::UavBarrier(_) | MetalOp::SkinFill(_) => PartOp::Through,
        _ => PartOp::End,
    }
}

/// The [`EncoderPlan`] of the encoder of `cmds` ([`scope::plan_env`]).
pub(super) fn plan<'a>(config: &ConcurrentCsConfig, cmds: &[&'a MetalCmd]) -> EncoderPlan<'a> {
    let own = cmds[0].shader.hash.as_str();
    scope::plan_env(
        own,
        || scope::resolve_count(cmds.iter().map(|cmd| cmd.shader.is_ray_resolve())),
        || config.hazards(own),
        sole_backing_head(own, false),
    )
}

/// [`ConcurrentCsConfig::joins_across_write`] of the run opened at
/// `ops[start..]` (headed by `head`) and the dispatch `ops[next]` after a kept
/// write ([`scope::joins_env`]); `count`: the encoder loop's call, not the E5
/// prescan's.
pub(super) fn joins_across_write(
    config: &ConcurrentCsConfig, ops: &[&MetalOp], start: usize, next: usize, head: &str, next_head: &str, count: bool,
) -> bool {
    if scope::Mode::get() == scope::Mode::Off {
        return config.joins_across_write(head, next_head);
    }
    let resolves = |at: usize| scope::part_resolves(ops[at..].iter().map(part_op));
    scope::joins_env(
        |a, b| config.joins_across_write(a, b), |own| config.hazards(own), (head, resolves(start)), (next_head, resolves(next)), count,
    )
}

/// The live chooser of the encoder of `encoded` dispatches over `ops`
/// (`kept`: it took kept writes, asked by their parts) with its plan's
/// `head` and `taken` ([`scope::choose_live`]). Counts a `chain` encoder
/// that a part keeps serial.
pub(super) fn choose(
    config: &ConcurrentCsConfig, head: &str, taken: bool, encoded: usize, kept: bool, ops: &[&MetalOp], grids: &[DispatchGrid],
) -> Result<ConcurrentCs, SerialCs> {
    let mode = scope::Mode::get();
    let writes = kept.then(|| parts_between_writes(ops, grids));
    let choice = scope::choose_live(config, mode, head, taken, encoded, writes,
        || scope::parts_resolves(ops.iter().map(part_op)), |own| config.hazards(own));
    scope::note_live_choice(mode, taken, choice);
    choice
}

/// `shadow`'s dry head of the encoder (`dry`, `live_hazards` as
/// [`scope::dry_gate`] takes them), asked as `chain` would ask it
/// ([`scope::choose_dry`]); the parts of one with kept writes are counted.
pub(super) fn dry_gate(
    config: &ConcurrentCsConfig, dry: Option<&'static str>, live_hazards: bool, encoded: usize, kept: bool, ops: &[&MetalOp],
    grids: &[DispatchGrid],
) -> Option<&'static str> {
    scope::dry_gate_env(dry, live_hazards, || {
        let own = |head: &str| config.hazards(head);
        if !kept {
            return scope::choose_dry(config, encoded, None, Vec::new, own);
        }
        let parts = parts_between_writes(ops, grids);
        let resolves = scope::parts_resolves(ops.iter().map(part_op));
        scope::note_census(&scope::census(&parts, &resolves, own));
        scope::choose_dry(config, encoded, Some(parts), || resolves, own)
    })
}

impl MetalBackend {
    /// `shadow`: plans the encoder of `cmds` (ops `ops[start..end]`) as
    /// `chain` would, under `head`, from its grids before any hoisting, and
    /// counts it against its live `plan` (`[vm-rt-resolve-scope]`). The live
    /// encoder is unchanged: accesses are collected anew and decided on a
    /// quiet dry wave; no frame counter, `[vm-rt-resolve-batch]` total or
    /// `indirect_guard_ns` lap takes it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rt_scope_dry(
        &self, head: &str, ops: &[&MetalOp], start: usize, end: usize, cmds: &[&MetalCmd], mut grids: Vec<DispatchGrid>,
        translated: &[Option<IndirectBatch<'_>>], live: &[ComputeStep], live_concurrent: bool, list_splits: &[usize],
        guard: &mut IndirectOverlapGuard, windows: &Entries, rolling: bool,
    ) {
        let own = &cmds[0].shader.hash;
        // As `chain` plans it (`EncoderPlan`): its own head's backing, the RT
        // head's listing, sole backing on, IdRound on.
        let backed = ConcurrentCsConfig::get().proves_backing(own) || metal_ccs_hazards::heap_resolve_backs_live();
        let base_sole = sole_backing_head(own, true);
        let rt = scope::listing(metal_ccs_hazards::rt_batch_head(head, true));
        // The run's list boundary barriers, as the shadow planner takes them.
        let splits = if list_splits.is_empty() { Vec::new() } else {
            let ordinal = ops[..start].iter().filter(|op| matches!(op, MetalOp::Compute(_))).count();
            pass_list_splits(list_splits, ordinal, cmds.len())
        };
        let barrier = MetalOp::UavBarrier(BarrierScope::all());
        let split_ops;
        let pass = if splits.is_empty() { &ops[start..end] } else {
            split_ops = with_list_barriers(&ops[start..end], |op| matches!(op, MetalOp::Compute(_)), &splits, &barrier);
            &split_ops[..]
        };
        let mut dry = DryEncoder {
            resolve: scope::resolve_count(cmds.iter().map(|cmd| cmd.shader.is_ray_resolve())) as u64,
            dispatches: cmds.len() as u64,
            ..DryEncoder::default()
        };
        if grids.contains(&DispatchGrid::Indirect) {
            // The guard's lap is the live plan's: the dry pass takes none.
            INDIRECT_GUARD_QUIET.set(true);
            self.mark_interval_early(pass, &mut grids, guard, true, backed, rt.hoist, windows, None, true, rolling);
            INDIRECT_GUARD_QUIET.set(false);
        }
        let records = |n: usize| match &cmds[n].grid {
            ComputeGrid::Direct(_) => 1,
            ComputeGrid::Indirect(_) => translated[n].as_ref().map_or(0, |batch| batch.records().count()),
        };
        let scope::PlanCounts { steps, barriers, serial_edges } = scope::plan_counts(live, live_concurrent, |n| records(n) as u64);
        (dry.live_steps, dry.live_barriers, dry.live_serial_edges) = (steps, barriers, serial_edges);
        let mut plan = Vec::new();
        fill_title_pass_plan(pass, start, cmds.len(), &grids, true, true, &mut plan);
        // Its kept writes' fences are barrier steps of the plan; the wave
        // clears at each below.
        let scope::PlanCounts { steps, barriers, .. } = scope::plan_counts(&plan, true, |n| records(n) as u64);
        (dry.dry_steps, dry.dry_barriers) = (steps, barriers);
        let mut wave = HazardWave::dry_for_head(head).quiet();
        debug_assert_eq!(wave.rt_resolve_batch_on(), rt.wave);
        for &step in &plan {
            match step {
                ComputeStep::Barrier => wave.clear(),
                ComputeStep::Dispatch(n) => {
                    let cmd = cmds[n];
                    let mut fresh = None;
                    let base = self.collect_planned(None, &mut fresh, cmd, windows, backed, rt.wave, base_sole);
                    let mut access = base.clone();
                    access.require_sole_backing(true, |gpu, title| self.sole_gpu_name(gpu, title));
                    dry.sole_unknown += u64::from(access.unknown() && !base.unknown());
                    // IdRound, as `chain` collects it (`DispatchAccess::rt_round`).
                    if let ComputeGrid::Indirect(args) = &cmd.grid {
                        access.rt_round = scope::round_key(true, args.round);
                    }
                    let indirect = matches!(cmd.grid, ComputeGrid::Indirect(_));
                    for record in 0..records(n) {
                        let (decision, _) = wave.decide_record(&access, &cmd.shader.hash, indirect, record > 0, None);
                        dry.decision(decision == WaveDecision::Barrier, wave.last_rt);
                    }
                    // Its replacement kernels are fenced on both sides.
                    if cmd.ambient.is_some() {
                        wave.clear();
                    }
                }
                ComputeStep::Translate(_) => dry.dry_kept += 1,
                ComputeStep::TranslateSite { .. } => dry.dry_sites += 1,
                ComputeStep::SkinFill(_) | ComputeStep::WriteBuffer { .. } => {}
            }
        }
        scope::note_dry(own, &dry);
    }
}
