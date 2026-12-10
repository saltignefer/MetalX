//! `VICTORY_SHADER_WAVE32_PROVEN_V2` (W12-183): a console wave64 compute group of several waves
//! (a multiple of 64 threads) with LDS, split into host waves of 32 like a group of one wave.
//!
//! The direct split of one console wave ([`super::lower`]) keeps its LDS order with a group
//! barrier before each LDS access in a block every lane runs (and host waves meeting around
//! the lane branches that hold LDS accesses). The console runs a wave's lanes in step, so for
//! LDS a group barrier before each access is the same order; between console waves it adds
//! meetings the console does not have, which only leaves out interleavings the console allows.
//!
//! What a group of one wave has for free and several do not: every host wave must meet each
//! of those barriers the same number of times, or the group hangs. With one console wave both
//! halves compute the same scalars; with several, a scalar may differ between console waves
//! (`WaveReadLaneFirst` of a lane value, the wave's hardware ID, a lane mask, a load of memory
//! another wave writes), and a scalar branch on it may send one wave past a barrier the other
//! skips. [`admits`] requires every branch closing a block every lane runs to be a lane branch
//! by its structured condition (the barriers stay out of its blocks) or to decide only on SCCs
//! the same in every console wave ([`wave_alike`]). A loop a lane branch leaves runs as many
//! rounds as the wave's last lane needs, so its blocks count as not run by every lane: no LDS
//! access, barrier or meeting in them ([`lane_loops`]), and no scalar set there is alike. Then
//! every host wave goes through the blocks every lane runs in the same order, and meets each
//! barrier there once per visit.
//! (`scripts/formal/wave32_proven_v2/check.py`, models M and U.)

use crate::fxhash::FxHashSet;

use super::exact_loop::{self, Memory};
use crate::gfx10::Fields;
use crate::ir::{EXEC, Exit, Program, Reg, Value};
use crate::native::ComputeIo;
use crate::structure::{Atom, LaneExit, Structured};

/// [`admits`] while `VICTORY_SHADER_WAVE32_PROVEN_V2` is set and the program is translated in
/// the exact form's selection ([`exact_loop::on`]), for a program needing no lane exchange.
pub(super) fn split(
    p: &Program,
    st: &Structured,
    cs: &ComputeIo,
    native: &crate::native::NativeProgram,
    res: &crate::resource::Resources,
    all: Option<&[bool]>,
    crosses: bool,
) -> bool {
    !crosses
        && exact_loop::v2()
        && exact_loop::on()
        && all.is_some_and(|all| admits(p, st, cs, Memory { native, res }, all))
}

/// Whether the group of `cs` (several console waves of 64) may take the one-wave split with
/// `VICTORY_SHADER_WAVE32_PROVEN_V2`: see the module notes. `all` is the blocks every lane runs.
pub(super) fn admits(p: &Program, st: &Structured, cs: &ComputeIo, mem: Memory, all: &[bool]) -> bool {
    let group: u32 = cs.threads.iter().product();
    if !p.wave64 || group <= 64 || !group.is_multiple_of(64) || !st.wide.is_empty() || !st.wave_scc.is_empty() {
        return false;
    }
    if p.blocks.iter().any(|b| matches!(b.exit, Exit::Indirect)) {
        return false;
    }
    let in_lane_loop = lane_loops(p, st);
    if meetings(p, st, all).iter().zip(&in_lane_loop).any(|(&meet, &looped)| meet && looped) {
        return false;
    }
    let alike = wave_alike(p, cs, mem, all, &in_lane_loop);
    (0..p.blocks.len()).filter(|&b| all.get(b).copied().unwrap_or(false)).all(|b| {
        let LaneExit::Branch { when, .. } = st.exits[b] else { return true };
        // a condition with a lane atom is a lane branch (no barrier in its blocks); one over
        // scalars only (an EXEC select on SCC included) reads SCCs that must be alike
        let atoms = st.bools.support(when);
        !atoms.iter().all(|a| matches!(a, Atom::Uniform(_)))
            || atoms.iter().all(|a| matches!(a, Atom::Uniform(scc) if alike.contains(scc)))
    })
}

/// Per block: whether it lies in a loop some lane branch leaves (by its structured condition).
fn lane_loops(p: &Program, st: &Structured) -> Vec<bool> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (i, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        rpo[b] = i;
    }
    let mut out = vec![false; n];
    for latch in (0..n).filter(|&b| rpo[b] != usize::MAX) {
        for head in p.blocks[latch].exit.successors().into_iter().filter(|&h| rpo[h] <= rpo[latch]) {
            let mut body = vec![false; n];
            body[head] = true;
            let mut stack = vec![latch];
            while let Some(b) = stack.pop() {
                if !std::mem::replace(&mut body[b], true) {
                    stack.extend(p.blocks[b].preds.iter().copied().filter(|&q| rpo[q] != usize::MAX));
                }
            }
            let left_by_lane = (0..n).filter(|&b| body[b]).any(|b| {
                let LaneExit::Branch { when, taken, not_taken } = st.exits[b] else { return false };
                (!body[taken] || !body[not_taken]) && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)))
            });
            if left_by_lane {
                out.iter_mut().zip(&body).for_each(|(o, &inside)| *o |= inside);
            }
        }
    }
    out
}

/// Per block: whether host waves meet in it – an LDS access or `s_barrier` in it, or (a block
/// every lane runs) an edge to or from a lane branch's region with LDS accesses, where the
/// split puts the meetings around that region.
fn meetings(p: &Program, st: &Structured, all: &[bool]) -> Vec<bool> {
    let n = p.blocks.len();
    let everyone = |b: usize| all.get(b).copied().unwrap_or(false);
    let edges: Vec<(usize, usize)> = (0..n)
        .flat_map(|b| match st.exits[b] {
            LaneExit::Jump(t) => vec![(b, t)],
            LaneExit::Branch { taken, not_taken, .. } => vec![(b, taken), (b, not_taken)],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        })
        .collect();
    let mut out: Vec<bool> = p
        .blocks
        .iter()
        .map(|block| {
            block.insts.iter().any(|i| {
                let name = i.name();
                name == "s_barrier"
                    || matches!(i.fields, Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. })
                    || matches!(i.fields, Fields::Ds { .. })
                        && !(name.starts_with("ds_swizzle") || name.contains("permute") || name == "ds_nop")
            })
        })
        .collect();
    // the regions: blocks not every lane runs, joined by the edges between them
    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for &(a, b) in edges.iter().filter(|&&(a, b)| !everyone(a) && !everyone(b)) {
        let (x, y) = (find(&mut region, a), find(&mut region, b));
        region[x] = y;
    }
    let mut lds = vec![false; n];
    for b in (0..n).filter(|&b| !everyone(b) && out[b]) {
        lds[find(&mut region, b)] = true;
    }
    for &(a, b) in &edges {
        for (at, other) in [(a, b), (b, a)] {
            if everyone(at) && !everyone(other) && lds[find(&mut region, other)] {
                out[at] = true;
            }
        }
    }
    out
}

/// The scalar values (SGPR, SCC) the same in every console wave of the group: made by scalar
/// instructions in blocks every lane runs from the user SGPRs, the group ID SGPRs, constants
/// and scalar loads of memory no wave writes during the dispatch
/// ([`exact_loop::read_only_load`]). Not: the thread-group info and scratch SGPRs, EXEC and
/// what is made from it, a vector instruction's scalar result (`v_readfirstlane_b32`,
/// `v_readlane_b32`, a compare), `s_getreg`/`s_memtime`, other memory, and every scalar set in
/// a block not every lane runs (whether the wave runs it depends on its lanes) or in a loop a
/// lane branch leaves (`in_lane_loop`: its rounds depend on them).
fn wave_alike(p: &Program, cs: &ComputeIo, mem: Memory, all: &[bool], in_lane_loop: &[bool]) -> FxHashSet<Value> {
    let user = cs.user_sgprs();
    let (ids, _) = cs.system_sgprs();
    let uniform_input = |c: u8| c < user || ids.contains(&Some(c));
    let mut differs: FxHashSet<Value> = p
        .inputs
        .iter()
        .filter(|(r, _)| match *r {
            Reg::S(c) => c == EXEC || c == EXEC + 1 || !uniform_input(c),
            Reg::Scc => true,
            Reg::V(_) => false,
        })
        .map(|&(_, v)| v)
        .collect();
    let scalar = |r: Reg| !matches!(r, Reg::V(_));
    loop {
        let before = differs.len();
        for (b, block) in p.blocks.iter().enumerate() {
            let everyone = all.get(b).copied().unwrap_or(false) && !in_lane_loop[b];
            for phi in block.phis.iter().filter(|phi| scalar(phi.reg)) {
                if !everyone || phi.args.iter().any(|a| differs.contains(a)) {
                    differs.insert(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                let own = match &inst.fields {
                    Fields::Sop { .. } | Fields::Sopp { .. } => {
                        name.starts_with("s_getreg") || name.starts_with("s_memtime") || name.starts_with("s_memrealtime")
                    }
                    Fields::Smem { .. } => !exact_loop::read_only_load(mem, (b, i), name),
                    _ => true,
                };
                let taint = !everyone
                    || own
                    || inst.reads.iter().any(|(r, v)| scalar(*r) && differs.contains(v))
                    || inst.reads.iter().any(|(r, _)| matches!(r, Reg::S(c) if *c == EXEC || *c == EXEC + 1));
                if taint {
                    differs.extend(inst.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1));
                }
            }
        }
        if differs.len() == before {
            break;
        }
    }
    let mut alike = FxHashSet::default();
    for block in &p.blocks {
        alike.extend(block.phis.iter().filter(|phi| scalar(phi.reg)).map(|phi| phi.value));
        for inst in &block.insts {
            alike.extend(inst.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1));
        }
    }
    alike.extend(p.inputs.iter().filter(|(r, _)| scalar(*r)).map(|&(_, v)| v));
    alike.retain(|v| !differs.contains(v));
    alike
}
