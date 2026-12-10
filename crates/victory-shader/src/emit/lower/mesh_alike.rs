//! `VICTORY_SHADER_MESH_ALIKE` (W12-199, off by default). A wave64 mesh program run on host
//! waves of 32 exchanges each run-once first-lane read (`v_readfirstlane_b32` of a VGPR) between
//! the two host halves of a console wave: two LDS stores, two group barriers and two loads
//! ([`super::Lower::mesh_first_lane`]). With the switch on, an unguarded read of a value
//! [`reads`] names takes this half's first lane instead, as the compute exchange does for
//! [`super::lane_uniform`] values.
//!
//! Such a value is the same in every lane, so both halves read the same number, when its
//! scalars are. A mesh program's scalars agree between the halves when they come from the
//! group's inputs (user SGPRs, the group, the console wave's index), from memory no lane
//! writes, and from the exchanged reads. A half makes a scalar alone from a lane read the
//! exchange does not cover, from a lane mask read as data (EXEC, a compare's mask, a bit
//! count or first set bit, whether a half has a lane in a mask) and from the clock or hardware
//! registers. So does a join past a branch on such a scalar, which the structure takes for one
//! every lane takes alike, and a scalar joined past a lane branch: each host thread holds its
//! own copy of a scalar, so the lanes that took the branch join one argument and the others
//! another. A lane mask read as data is a half's own where its bit tests one. [`reads`] drops
//! every value made from one of those, and all of them when the program writes memory.

use crate::fxhash::FxHashSet;

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::structure::{Atom, LaneExit, Structured};

#[cfg(test)]
thread_local! {
    /// The switch for a test, over the environment.
    pub(in crate::emit) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `VICTORY_SHADER_MESH_ALIKE=1`.
pub(in crate::emit) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_MESH_ALIKE").is_some_and(|v| v == "1"))
}

/// Scalar instructions that make a number of a lane mask or read the clock or the hardware.
const HALF_MADE: [&str; 8] = [
    "s_bcnt",
    "s_ff0",
    "s_ff1",
    "s_flbit",
    "s_bitcmp",
    "s_getreg",
    "s_memtime",
    "s_memrealtime",
];

/// A first-lane read of a VGPR.
pub(super) fn first_lane_read(inst: &Inst) -> bool {
    inst.name() == "v_readfirstlane_b32"
        && matches!(&inst.fields, Fields::Valu(v) if matches!(v.src.first(), Some(Operand::Vector { .. })))
}

/// Whether an unguarded first-lane read of `same` (what [`reads`] returned) takes this half's
/// first lane, without the exchange.
pub(super) fn alike(same: &FxHashSet<Value>, guarded: bool, inst: &Inst) -> bool {
    !guarded
        && inst.name() == "v_readfirstlane_b32"
        && matches!(&inst.fields, Fields::Valu(v) if matches!(v.src.first(),
            Some(&Operand::Vector { reg, .. }) if inst.read(Reg::V(reg)).is_some_and(|x| same.contains(&x))))
}

/// The VGPR values both host halves of a console wave hold alike in every lane, with the
/// switch on: [`super::lane_uniform`] values made of no scalar a half makes alone. `once`
/// names the blocks whose first-lane reads the exchange covers. Empty with the switch off,
/// without `all` ([`super::lane_facts::LaneFacts::all_lane_blocks`]) or when the program
/// writes memory.
pub(super) fn reads(
    p: &Program,
    st: &Structured,
    all: Option<&[bool]>,
    once: impl Fn(usize) -> bool,
) -> FxHashSet<Value> {
    let Some(all) = all.filter(|_| on()) else {
        return FxHashSet::default();
    };
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    if insts().any(writes_memory) {
        return FxHashSet::default();
    }
    let lane = super::lane_uniform(p, st, all);
    let lane_join = lane_joins(p, st);
    let exec = |r: &Reg| matches!(r, Reg::S(c) if *c == EXEC || *c == EXEC + 1);
    let bits = |v: &Value| st.masks.get(st.highs.get(v).unwrap_or(v)).copied();
    let mut half: FxHashSet<Value> = FxHashSet::default();
    loop {
        let before = half.len();
        // A mask whose bit is the same in every lane: of SCC values and compares of values
        // both halves hold alike.
        let even = |m| {
            st.bools.support(m).iter().all(|a| match *a {
                Atom::Uniform(x) => !half.contains(&x),
                Atom::Lane(x) => lane.contains(&x) && !half.contains(&x),
                // Not `Dispatched` either: a partial group's last console wave has lanes the
                // dispatch does not run. (Mesh programs never take the limited form it is of.)
                _ => false,
            })
        };
        // A branch on a half's own scalar: the structure takes one on SCC for a branch every
        // lane takes alike, so its joins count as blocks all lanes run. Past one, a join's
        // values are the path's, each half's own.
        let split = p.blocks.iter().any(|block| {
            matches!(block.exit, Exit::Branch { .. })
                && block
                    .insts
                    .last()
                    .is_some_and(|i| {
                        i.reads.iter().any(|(_, v)| {
                            half.contains(v)
                                || bits(v).is_some_and(|m| {
                                    st.bools.support(m).iter().any(|a| match *a {
                                        Atom::Lane(x)
                                        | Atom::Uniform(x)
                                        | Atom::Phi(x)
                                        | Atom::Quad(x)
                                        | Atom::Opaque(x) => half.contains(&x),
                                        Atom::Constant(_) | Atom::Dispatched => false,
                                    })
                                })
                        })
                    })
        });
        let mut more = Vec::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                // A scalar joined past a lane branch: each host thread's own path's.
                let lanes_split =
                    lane_join[b] && !matches!(phi.reg, Reg::V(_)) && bits(&phi.value).is_none();
                if lanes_split
                    || (split && block.preds.len() > 1)
                    || phi.args.iter().any(|a| half.contains(a))
                {
                    more.push(phi.value);
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if first_lane_read(inst) && once(b) {
                    continue; // exchanged, or alike and so of an agreeing value
                }
                // VALU instructions read EXEC for which lanes write, not as data. A mask read
                // as data whose bit tests a half's own value is that half's own, also when it
                // was copied from EXEC.
                let tainted = inst.reads.iter().any(|(r, v)| {
                    !exec(r)
                        && (half.contains(v)
                            || bits(v).is_some_and(|m| {
                                st.bools.support(m).iter().any(|a| match *a {
                                    Atom::Lane(x)
                                    | Atom::Uniform(x)
                                    | Atom::Phi(x)
                                    | Atom::Quad(x)
                                    | Atom::Opaque(x) => half.contains(&x),
                                    Atom::Constant(_) | Atom::Dispatched => false,
                                })
                            }))
                });
                // A lane read, a number made of a mask, the clock: each half's own. So is
                // "does a lane hold this mask" (SCC) where a half can answer otherwise: in a
                // block not every lane runs, or of a mask whose bit differs between lanes.
                let made = name.starts_with("v_readlane")
                    || name.starts_with("v_readfirstlane")
                    || HALF_MADE.iter().any(|s| name.starts_with(s))
                    || (!name.starts_with("v_")
                        && inst.reads.iter().any(|(r, v)| {
                            (exec(r) || bits(v).is_some()) && !(all[b] && bits(v).is_some_and(even))
                        }));
                for &(reg, v) in &inst.writes {
                    // A mask is lane_uniform's to judge lane by lane, unless made of a half's own.
                    let of_half =
                        tainted || (made && !matches!(reg, Reg::V(_)) && bits(&v).is_none());
                    if of_half {
                        more.push(v);
                    }
                }
            }
        }
        half.extend(more);
        if half.len() == before {
            break;
        }
    }
    let mut same = lane;
    same.retain(|v| !half.contains(v));
    same
}

/// Per block: whether it joins lanes a lane branch may have split, that is, some branch between
/// its immediate dominator and it is not one both host halves take alike.
fn lane_joins(p: &Program, st: &Structured) -> Vec<bool> {
    let alike = |b: usize| match st.exits[b] {
        LaneExit::Jump(_) => true,
        LaneExit::Branch { when, .. } => {
            st.bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
                || (st.wide.contains(&b) && !st.host_wide.contains(&b))
        }
        LaneExit::End | LaneExit::Indirect => false,
    };
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    (0..p.blocks.len())
        .map(|j| {
            let dom = idom[j];
            if p.blocks[j].preds.len() < 2 {
                return false;
            }
            if dom == usize::MAX || dom == j || !alike(dom) {
                return true;
            }
            let mut seen = vec![false; p.blocks.len()];
            let mut work = p.blocks[j].preds.clone();
            while let Some(q) = work.pop() {
                if q == dom || q == j || std::mem::replace(&mut seen[q], true) {
                    continue;
                }
                if !alike(q) {
                    return true;
                }
                work.extend_from_slice(&p.blocks[q].preds);
            }
            false
        })
        .collect()
}

/// A store or atomic to memory other than LDS.
fn writes_memory(inst: &Inst) -> bool {
    let n = inst.name();
    match inst.fields {
        Fields::Buffer { .. } | Fields::Image { .. } | Fields::Smem { .. } => {
            n.contains("store") || n.contains("atomic")
        }
        Fields::Flat { .. } => !n.starts_with("global_load_") && !n.starts_with("flat_load_"),
        _ => false,
    }
}
