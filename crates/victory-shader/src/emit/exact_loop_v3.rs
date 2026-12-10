//! `VICTORY_SHADER_WAVE32_PROVEN_V3` (W12-219; off by default, values as
//! `VICTORY_SHADER_WAVE32_PROVEN`): the containers it names take the exact wave32 loop-exit
//! form ([`super::exact_loop`]), everything `VICTORY_SHADER_WAVE32_PROVEN_V2` admits is
//! admitted, and while it is set [`super::exact_loop::proof`] also admits:
//!
//! - **S1 shared guarded tails** (check 7, `MASKED_SCALAR`): a lane-mask branch whose guarded
//!   blocks are also entered from outside them, not only from the branch (the console compiler
//!   shares one tail between two lane branches), when none of the blocks dominates the branch.
//!   Check 7 asks that no scalar defined in the blocks is read outside them; that is a fact of the
//!   program's SSA def-use, whichever way the wave entered. A half that skips the blocks while the
//!   console's wave runs them then differs only in scalars nobody past the blocks reads, as with
//!   one entry. The blocks must still not lead back to the branch, and must still leave only
//!   through the branch's immediate post-dominator (they are what the branch reaches before it).
//!   A block that dominates the branch would be one the wave runs on every way to it: a loop
//!   through the branch then carries a scalar the blocks set into their next run through their
//!   own phis (`D: s20 += 1; v9 += s20 -> J -> B: s_cbranch_execz J else D`), which check 7
//!   never sees read outside them, and a half that skipped one run counts otherwise. Nor may a
//!   block that both ways out of the branch reach have a scalar phi something reads
//!   ([`merges_read_scalar`]): a half that skips the blocks arrives there with the scalars from
//!   before them (`if (t < 32) { s20 = 5; if (s2 == 3) goto J } M: v9 += s20` with a second way
//!   into `M`), where check 7 sees the read inside them.
//! - **S2 whole-wave selects** (check 7): a branch on VCC (`s_cbranch_vccz/vccnz`) whose VCC is
//!   `s_and_b64 vcc, exec, m` with `m = s_cselect_b64 exec_d, 0` (either order, or `-1` for
//!   `exec_d`) on the SCC of a scalar that is no lane mask, the EXEC at the AND being `exec_d`
//!   or narrowed from it (`v_cmpx`, `s_and_saveexec_b64`, `s_and/andn2_b64 exec, exec, x`). Every
//!   lane active at the branch then holds the same VCC bit, the scalar condition, so a wave
//!   (or half) with an active lane decides by that condition alone. And every wave that reaches
//!   the branch has one: the EXEC there is the program's entry EXEC (every host wave of a
//!   dispatch starts with its lanes on), or the branch follows the not-taken edge of an
//!   `s_cbranch_execz` on that same EXEC value through blocks with one predecessor each. The console's wave and each host half
//!   then go the same way and run the same blocks with the same scalars: nothing for check 7
//!   to keep in.
//! - **S3 commuting atomics** (check 4, `LOOP_ATOMIC`): a vector atomic in a wave-wide exit loop
//!   that returns nothing (no VGPR written: no `glc`) and is an integer `add`, `sub`, `smin`,
//!   `umin`, `smax`, `umax`, `and`, `or` or `xor`, when every vector atomic of the program is
//!   the same instruction (same name and, for an image, the same `dmask`) and returns nothing,
//!   the program has no scalar memory atomic, and no other access of the program may reach the
//!   atomics' memory ([`commuting_atomics`]).
//!   Every atomic of the dispatch (every wave runs this program) is then one commutative and
//!   associative update: the halves running their atomics in another order than the console's
//!   wave leaves every address with the same value, and no lane sees a value in between: none is
//!   returned, and no plain load or store touches that memory. A plain read of the atomics'
//!   memory would see the halves' order (`if (cell < 2) atomic_add(cell, 1)` adds three times
//!   where the console's wave adds twice), so every other access must go through a read-only view
//!   (a resource bound as one is in no UAV state in the dispatch). Another UAV binding is no proof
//!   of other memory: D3D12 lets two UAV descriptors name one resource. One read of the atomics'
//!   own address is admitted: the monotone pre-check `old = load(r, a); if (old < new) umax(r, a,
//!   new)` (`umin` with `>`), where `old` decides only that atomic. Every update of the memory
//!   being that `umax`, the address only grows, so a lane the check skips (`old >= new`) would
//!   have left it as it was: the check changes no address, whichever order the halves read it in.
//!   The load must run under the EXEC the compare reads (a lane on at the compare alone would
//!   compare what its register held before), and `old` must reach nothing else
//!   ([`guards_only`]): no instruction reads a lane that may still hold it. A plain whole
//!   overwrite leaves it only in the lanes off at its EXEC, which a lane-local read under that
//!   same EXEC later in its block does not see (a write in place keeps them); an accumulator,
//!   `v_swap_b32`, SDWA or `op_sel` read of a lane that may hold it, a cross-lane read (DPP,
//!   `v_readlane`...) and a read under another EXEC are refused, and so is any M0-relative VGPR
//!   access in the program.
//!
//! With it unset nothing differs from `VICTORY_SHADER_WAVE32_PROVEN_V2` alone
//! (`scripts/formal/wave32_proven_v3/check.py`).

use crate::fxhash::{FxHashMap, FxHashSet};

use super::exact_loop::{Choice, Memory, is_explicitly_off, parse_proven, read_only_load, read_only_view};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};
use crate::resource::{Role, Site, Source};

pub(super) fn on_with(
    opt_v2: bool,
    v3_choice: &Choice,
    v3_off: bool,
    exact_off: bool,
    proven_off: bool,
    v2_off: bool,
) -> bool {
    *v3_choice != Choice::Off || (opt_v2 && !v3_off && !exact_off && !proven_off && !v2_off)
}

/// Whether `VICTORY_SHADER_WAVE32_PROVEN_V3` is active (explicitly, or via
/// `VICTORY_SHADER_WAVE64_OPT_V2=1` when neither exact-loop nor proven/v2/v3 is explicitly `0`).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_V3.get() {
        return on;
    }
    on_with(
        super::wave64_opt_v2(),
        choice(),
        explicitly_off(),
        super::exact_loop::choice_explicitly_off(),
        super::exact_loop::proven_explicitly_off(),
        super::exact_loop::v2_explicitly_off(),
    )
}

pub(super) fn choice() -> &'static Choice {
    static CHOICE: std::sync::OnceLock<Choice> = std::sync::OnceLock::new();
    CHOICE.get_or_init(|| parse_proven(std::env::var("VICTORY_SHADER_WAVE32_PROVEN_V3").ok().as_deref()))
}

fn explicitly_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        is_explicitly_off(std::env::var("VICTORY_SHADER_WAVE32_PROVEN_V3").ok().as_deref())
    })
}

/// What the shader cache hashes for `VICTORY_SHADER_WAVE32_PROVEN_V3`: `None` while off
/// (or `"0"` when `VICTORY_SHADER_WAVE64_OPT_V2=1` and explicitly disabled).
pub(super) fn key() -> Option<String> {
    match choice() {
        Choice::Off => (super::wave64_opt_v2() && explicitly_off()).then(|| "0".to_owned()),
        Choice::All => Some("all".to_owned()),
        Choice::Hashes(list) => Some(list.join(",")),
    }
}

#[cfg(test)]
thread_local! {
    static TEST_V3: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `VICTORY_SHADER_WAVE32_PROVEN_V3` read as `on` on this thread (tests).
#[cfg(test)]
pub(super) fn with_v3<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = TEST_V3.replace(Some(on));
    let r = f();
    TEST_V3.set(was);
    r
}

/// Each value an instruction of `p` writes, with that instruction.
pub(super) fn definitions(p: &Program) -> FxHashMap<Value, &Inst> {
    p.blocks.iter().flat_map(|b| &b.insts).flat_map(|i| i.writes.iter().map(move |w| (w.1, i))).collect()
}

/// S2 (module notes): whether the branch closing block `b` is on a VCC that every lane active at
/// it holds alike, the SCC of a scalar that is no lane mask (`masks`), at an EXEC with an active
/// lane in every wave that reaches it. `def` is [`definitions`], `idom` is [`idoms`].
///
/// Under `VICTORY_SHADER_WAVE64_OPT_V2=1`, also admits:
/// - **S2a**: active-lane proof along the dominator tree (`idom`), where a dominating block
///   has a single predecessor ending in `s_cbranch_execz` on the exact same SSA `exec` pair.
/// - **S2b**: generalized whole-wave uniform masks built from `s_cselect_b64`, scalar-operand
///   `v_cmp_*` (non-mask scalars/constants only), `exec_d`, `0`/`-1`, and 64-bit bitwise
///   combinations (`s_and/or/xor/andn2/orn2/nand/nor/xnor/not/mov_b64`), as well as direct
///   scalar-operand `v_cmp_*` writing VCC.
pub(super) fn whole_wave_select(
    p: &Program,
    b: usize,
    masks: &FxHashSet<Value>,
    def: &FxHashMap<Value, &Inst>,
    idom: &[usize],
) -> bool {
    let Some(branch) = p.blocks[b].insts.last() else { return false };
    if !matches!(p.blocks[b].exit, Exit::Branch { .. })
        || !matches!(branch.name(), "s_cbranch_vccz" | "s_cbranch_vccnz")
    {
        return false;
    }
    let pair = |inst: &Inst, code: u8| Some([inst.read(Reg::S(code))?, inst.read(Reg::S(code + 1))?]);
    let Some(vcc) = pair(branch, VCC) else { return false };
    let v2 = super::wave64_opt_v2() && on();
    let Some(vcc_def) = def.get(&vcc[0]).copied() else { return false };
    if vcc_def.write(Reg::S(VCC + 1)) != Some(vcc[1]) || vcc_def.write(Reg::S(VCC)) != Some(vcc[0]) {
        return false;
    }

    // S2b direct scalar-operand `v_cmp_* vcc, s_a, s_b`: every active lane of `exec` gets the
    // same bit because `v_cmp_*` inherently masks its output with `exec`.
    if v2
        && is_scalar_vcmp(vcc_def, masks)
        && let Some(exec) = exec_of(vcc_def)
    {
        return has_active_lane(p, b, exec, idom, true);
    }

    // `s_and_b64 vcc, exec, m` (either order; under V2 also `s_andn2_b64 vcc, exec, m`)
    let is_and = vcc_def.name() == "s_and_b64";
    let is_andn2 = v2 && vcc_def.name() == "s_andn2_b64";
    if !is_and && !is_andn2 {
        return false;
    }
    let Fields::Sop { src, .. } = &vcc_def.fields else { return false };
    let codes: Vec<Option<u8>> = src
        .iter()
        .map(|o| match *o {
            Operand::Scalar { code, dwords: 2 } if code != NULL => Some(code),
            _ => None,
        })
        .collect();
    let m = match (is_andn2, codes.as_slice()) {
        (false, [Some(EXEC), Some(m)] | [Some(m), Some(EXEC)]) if *m != EXEC => *m,
        // `s_andn2_b64 vcc, exec, m` computes `exec & !m`.
        (true, [Some(EXEC), Some(m)]) if *m != EXEC => *m,
        _ => return false,
    };
    let (Some(exec), Some(mask)) = (pair(vcc_def, EXEC), pair(vcc_def, m)) else { return false };

    let uniform_ok = if v2 {
        is_uniform_mask(mask, exec, masks, def, 16)
    } else {
        is_v3_cselect_mask(mask, m, exec, masks, def)
    };
    if !uniform_ok {
        return false;
    }
    has_active_lane(p, b, exec, idom, v2)
}

/// Original V3 S2 check: `m = s_cselect_b64 exec_d (or -1), 0` on a non-mask SCC.
fn is_v3_cselect_mask(
    mask: [Value; 2],
    m: u8,
    exec: [Value; 2],
    masks: &FxHashSet<Value>,
    def: &FxHashMap<Value, &Inst>,
) -> bool {
    let pair = |inst: &Inst, code: u8| Some([inst.read(Reg::S(code))?, inst.read(Reg::S(code + 1))?]);
    let Some(select) = def.get(&mask[0]).copied() else { return false };
    if select.name() != "s_cselect_b64"
        || select.write(Reg::S(m + 1)) != Some(mask[1])
        || select.write(Reg::S(m)) != Some(mask[0])
    {
        return false;
    }
    let Fields::Sop { src, .. } = &select.fields else { return false };
    let zero = |o: &Operand| matches!(o, Operand::Const(128) | Operand::Literal(0));
    let whole = |o: &Operand| match *o {
        Operand::Scalar { code: EXEC, dwords: 2 } => {
            pair(select, EXEC).is_some_and(|d| narrowed_from(def, exec, d))
        }
        Operand::Const(193) => true,
        _ => false,
    };
    let picks = match src.as_slice() {
        [a, c] => whole(a) && zero(c) || zero(a) && whole(c),
        _ => false,
    };
    picks && !select.read(Reg::Scc).is_none_or(|c| masks.contains(&c))
}

/// Whether `inst` is a non-modifying `v_cmp_*` (not `v_cmpx_*`) whose explicit sources are all
/// non-mask scalars or constants, so every active lane computes the identical comparison bit.
fn is_scalar_vcmp(inst: &Inst, masks: &FxHashSet<Value>) -> bool {
    let name = inst.name();
    if !name.starts_with("v_cmp_") || name.starts_with("v_cmpx_") {
        return false;
    }
    let Fields::Valu(valu) = &inst.fields else { return false };
    if valu.dpp.is_some() || valu.sdwa.is_some() || valu.src.is_empty() {
        return false;
    }
    valu.src.iter().all(|op| match *op {
        Operand::Const(_) | Operand::Literal(_) => true,
        Operand::Scalar { code, .. } if code == NULL => true,
        Operand::Scalar { code, dwords } if code < 106 => {
            (0..dwords).all(|k| inst.read(Reg::S(code + k)).is_some_and(|v| !masks.contains(&v)))
        }
        _ => false,
    })
}

/// S2b (`VICTORY_SHADER_WAVE64_OPT_V2=1`): whether every lane active in `exec` holds the exact
/// same bit of the 64-bit mask pair `val` (the same in a 64-lane console wave and each 32-lane
/// host half).
fn is_uniform_mask(
    val: [Value; 2],
    exec: [Value; 2],
    masks: &FxHashSet<Value>,
    def: &FxHashMap<Value, &Inst>,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    if val == exec || narrowed_from(def, exec, val) {
        return true;
    }
    let (Some(&inst), Some(&inst_hi)) = (def.get(&val[0]), def.get(&val[1])) else {
        return false;
    };
    if !std::ptr::eq(inst, inst_hi) {
        return false;
    }
    let name = inst.name();
    if is_scalar_vcmp(inst, masks) {
        return exec_of(inst).is_some_and(|d| narrowed_from(def, exec, d));
    }
    let Fields::Sop { src, .. } = &inst.fields else { return false };
    let pair = |code: u8| Some([inst.read(Reg::S(code))?, inst.read(Reg::S(code + 1))?]);
    let uniform_op = |op: &Operand| -> bool {
        match *op {
            Operand::Const(128) | Operand::Const(193) | Operand::Literal(0) => true,
            Operand::Scalar { code, .. } if code == NULL => true,
            Operand::Scalar { code: EXEC, dwords: 2 } => {
                pair(EXEC).is_some_and(|d| narrowed_from(def, exec, d))
            }
            Operand::Scalar { code, dwords: 2 } => {
                pair(code).is_some_and(|p| is_uniform_mask(p, exec, masks, def, depth - 1))
            }
            _ => false,
        }
    };
    match name {
        "s_cselect_b64" => {
            !inst.read(Reg::Scc).is_none_or(|c| masks.contains(&c))
                && src.len() == 2
                && uniform_op(&src[0])
                && uniform_op(&src[1])
        }
        "s_mov_b64" | "s_not_b64" => src.len() == 1 && uniform_op(&src[0]),
        "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
        | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => {
            src.len() == 2 && uniform_op(&src[0]) && uniform_op(&src[1])
        }
        _ => false,
    }
}

/// Whether every host wave reaching block `b` is guaranteed to have at least one active lane in
/// SSA pair `exec`: entry EXEC, a straight-line single-predecessor `s_cbranch_execz` on `exec`,
/// or (S2a under `VICTORY_SHADER_WAVE64_OPT_V2=1`) a dominator whose sole entry is the not-taken
/// edge of an `s_cbranch_execz` on the exact same SSA `exec` pair.
fn has_active_lane(p: &Program, b: usize, exec: [Value; 2], idom: &[usize], use_dom: bool) -> bool {
    if entry_exec(p) == Some(exec) {
        return true;
    }
    let pair = |inst: &Inst, code: u8| Some([inst.read(Reg::S(code))?, inst.read(Reg::S(code + 1))?]);
    let is_execz_guard = |d: usize, child: usize| -> bool {
        let block = &p.blocks[d];
        matches!(block.exit, Exit::Branch { taken, not_taken } if not_taken == child && taken != not_taken)
            && block
                .insts
                .last()
                .is_some_and(|i| i.name() == "s_cbranch_execz" && pair(i, EXEC) == Some(exec))
    };
    let mut at = b;
    for _ in 0..p.blocks.len() {
        let &[d] = p.blocks[at].preds.as_slice() else { break };
        if is_execz_guard(d, at) {
            return true;
        }
        if d == b {
            break;
        }
        at = d;
    }
    if !use_dom {
        return false;
    }
    // S2a: walk up the dominator tree. If a dominator `cur` of `b` has sole predecessor `d`
    // ending in `s_cbranch_execz` on `exec` with `not_taken == cur`, then every path to `b`
    // passed through `d -> cur` with that exact SSA value `exec != 0`.
    let mut cur = b;
    for _ in 0..idom.len() {
        if let &[d] = p.blocks[cur].preds.as_slice()
            && d != b
            && is_execz_guard(d, cur)
        {
            return true;
        }
        match idom.get(cur) {
            Some(&up) if up != cur && up != usize::MAX => cur = up,
            _ => break,
        }
    }
    false
}

/// Whether EXEC pair `now` is `from` or made from it by instructions that only narrow EXEC.
fn narrowed_from(def: &FxHashMap<Value, &Inst>, now: [Value; 2], from: [Value; 2]) -> bool {
    (0..2).all(|k| {
        let mut v = now[k];
        for _ in 0..=def.len() {
            if v == from[k] {
                return true;
            }
            let Some(inst) = def.get(&v) else { return false };
            let name = inst.name();
            let narrows = name.starts_with("v_cmpx")
                || name == "s_and_saveexec_b64"
                || matches!(
                    (&inst.fields, name),
                    (Fields::Sop { dst: Some(Operand::Scalar { code: EXEC, dwords: 2 }), src, .. }, "s_and_b64" | "s_andn2_b64")
                        if matches!(src.first(), Some(Operand::Scalar { code: EXEC, dwords: 2 }))
                );
            let half = Reg::S(EXEC + k as u8);
            match inst.read(half) {
                Some(old) if narrows && inst.write(half) == Some(v) => v = old,
                _ => return false,
            }
        }
        false
    })
}


/// Each block's immediate dominator on the program's graph ([`crate::ir::idoms`]).
pub(super) fn idoms(p: &Program) -> Vec<usize> {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    crate::ir::idoms(&p.blocks, &order, &index)
}

/// S1 (module notes): whether a block of `region` dominates block `b` (`idom` is [`idoms`]).
pub(super) fn dominates_branch(idom: &[usize], region: &[bool], b: usize) -> bool {
    let mut d = b;
    for _ in 0..idom.len() {
        if region.get(d).copied().unwrap_or(false) {
            return true;
        }
        match idom.get(d) {
            Some(&up) if up != d && up != usize::MAX => d = up,
            _ => return false,
        }
    }
    false
}

/// S1 (module notes): whether a block both ways out of the branch closing `b` reach before
/// `join` (`succ` the graph, node `succ.len() - 1` its end) has a scalar phi something reads.
/// A half that skips the guarded blocks enters such a block with the scalars from before them, the
/// console's wave with theirs. (EXEC is left out: each lane's bit of it is the same either way.)
pub(super) fn merges_read_scalar(p: &Program, succ: &[Vec<usize>], b: usize, join: usize) -> bool {
    let reach = |from: usize| {
        let mut seen = vec![false; succ.len()];
        let mut stack = vec![from];
        while let Some(q) = stack.pop() {
            if q == join || q == b || q >= p.blocks.len() || std::mem::replace(&mut seen[q], true) {
                continue;
            }
            stack.extend(succ[q].iter().copied());
        }
        seen
    };
    let ways: Vec<Vec<bool>> = succ[b].iter().map(|&s| reach(s)).collect();
    let [x, y] = ways.as_slice() else { return true };
    let read: FxHashSet<Value> = p
        .blocks
        .iter()
        .flat_map(|q| q.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1)).chain(q.phis.iter().flat_map(|phi| phi.args.iter().copied())))
        .collect();
    (0..p.blocks.len()).any(|q| {
        x[q] && y[q] && p.blocks[q].phis.iter().any(|phi| !matches!(phi.reg, Reg::V(_)) && !matches!(phi.reg, Reg::S(c) if c >> 1 == EXEC >> 1) && read.contains(&phi.value))
    })
}

/// The integer read-modify-write operations whose updates commute (S3).
const COMMUTING: [&str; 9] = ["add", "sub", "smin", "umin", "smax", "umax", "and", "or", "xor"];

/// Every instruction of `p` with its site.
fn sites(p: &Program) -> impl Iterator<Item = (Site, &Inst)> {
    p.blocks.iter().enumerate().flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| ((b, i), inst)))
}

fn vector_memory(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. })
}

/// S3 (module notes): whether every vector atomic of `p` is one commuting operation that
/// returns nothing, `p` has no scalar memory atomic, and every other memory access of `p` goes
/// through a read-only view or is one's monotone pre-check, so the one in a wave-wide exit loop
/// may run in another order.
pub(super) fn commuting_atomics(p: &Program, mem: Memory) -> bool {
    if sites(p).any(|(_, i)| matches!(i.fields, Fields::Smem { .. }) && i.name().contains("_atomic")) {
        return false;
    }
    let key = |i: &Inst| (i.name(), match i.fields { Fields::Image { dmask, .. } => dmask, _ => 0 });
    let returns = |i: &Inst| i.writes.iter().any(|w| matches!(w.0, Reg::V(_)));
    let atomics: Vec<(Site, &Inst)> = sites(p).filter(|(_, i)| vector_memory(i) && i.name().contains("_atomic_")).collect();
    let Some(&(_, first)) = atomics.first() else { return false };
    let Some(op) = first.name().split_once("_atomic_").map(|(_, op)| op.strip_suffix("_x2").unwrap_or(op)) else {
        return false;
    };
    if !COMMUTING.contains(&op) || !atomics.iter().all(|(_, i)| key(i) == key(first) && !returns(i)) {
        return false;
    }
    let checks: FxHashSet<Site> = atomics.iter().filter_map(|&(site, a)| pre_check(p, site, a, op)).collect();
    sites(p).all(|(site, inst)| checks.contains(&site) || apart(mem, site, inst))
}

/// The resource descriptors the access at `site` reads.
fn resources<'a>(mem: Memory<'a>, site: Site) -> Vec<&'a Source> {
    mem.res.descriptors.iter().filter(|d| d.site == site && d.role == Role::Resource).map(|d| &d.source).collect()
}

/// Whether the access at `site` cannot reach the memory of the atomics: no memory access, the
/// atomics themselves, or one through read-only views alone. (Another UAV binding is no proof:
/// D3D12 lets two UAV descriptors name one resource.)
fn apart(mem: Memory, site: Site, inst: &Inst) -> bool {
    let name = inst.name();
    let through = |site: Site| {
        let sources = resources(mem, site);
        !sources.is_empty() && sources.into_iter().all(|src| read_only_view(mem, src))
    };
    match inst.fields {
        _ if vector_memory(inst) && name.contains("_atomic_") => true,
        Fields::Buffer { .. } | Fields::Image { .. } => through(site),
        // (scratch is each lane's own)
        Fields::Flat { .. } => name.starts_with("scratch_"),
        Fields::Smem { .. } if name.starts_with("s_buffer_load") => through(site),
        Fields::Smem { .. } if name.starts_with("s_load") => read_only_load(mem, site, name),
        Fields::Smem { .. } => !["s_store", "s_buffer_store", "s_scratch"].iter().any(|s| name.starts_with(s)),
        _ => true,
    }
}

/// The site of the load of the monotone pre-check (module notes) the atomic `a` at `at` (`op`)
/// closes, if it does: `old = load(r, x)` in the block before, `v_cmpx` of `old` against `a`'s
/// operand (`old < new` for `umax`/`smax`, `old > new` for `umin`/`smin`, `<=`/`>=` alike), then
/// `s_cbranch_execz` past a block that is `a` (and waits) alone.
fn pre_check(p: &Program, at: Site, a: &Inst, op: &str) -> Option<Site> {
    let (grows, signed) = match op {
        "umax" => (true, false),
        "smax" => (true, true),
        "umin" => (false, false),
        "smin" => (false, true),
        _ => return None,
    };
    let (g, j) = at;
    let block = &p.blocks[g];
    if !block.insts.iter().enumerate().all(|(i, x)| i == j || matches!(x.fields, Fields::Sopp { .. })) {
        return None;
    }
    let &[before] = block.preds.as_slice() else { return None };
    let check = &p.blocks[before];
    let Exit::Branch { taken: join, not_taken } = check.exit else { return None };
    if not_taken != g || block.exit.successors() != [join] {
        return None;
    }
    let [.., cmpx, skip] = check.insts.as_slice() else { return None };
    let exec = [cmpx.write(Reg::S(EXEC))?, cmpx.write(Reg::S(EXEC + 1))?];
    if skip.name() != "s_cbranch_execz" || exec_of(skip) != Some(exec) || exec_of(a) != Some(exec) || cmpx.writes.len() != 2 {
        return None;
    }
    // the compare: no modifiers, the order and type the atomic's
    let Fields::Valu(valu) = &cmpx.fields else { return None };
    let (rel, ty) = cmpx.name().strip_prefix("v_cmpx_")?.split_once('_')?;
    let data = match a.fields {
        Fields::Buffer { data: Some(d), .. } | Fields::Image { data: d, .. } => d,
        _ => return None,
    };
    let Operand::Vector { dwords, .. } = data else { return None };
    let want = format!("{}{}", if signed { 'i' } else { 'u' }, if dwords == 2 { 64 } else { 32 });
    let old_first = match rel {
        "lt" | "le" => grows,
        "gt" | "ge" => !grows,
        _ => return None,
    };
    let plain = valu.neg == 0 && valu.abs == 0 && valu.sdwa.is_none() && valu.dpp.is_none() && !valu.clamp && valu.omod == 0;
    let [s0, s1] = valu.src.as_slice() else { return None };
    if ty != want || !plain || !(1..=2).contains(&dwords) {
        return None;
    }
    let (old, new) = if old_first { (s0, s1) } else { (s1, s0) };
    let values = |inst: &Inst, op: &Operand| match *op {
        Operand::Vector { reg, .. } => (0..dwords).map(|k| inst.read(Reg::V(reg + k))).collect::<Option<Vec<Value>>>(),
        _ => None,
    };
    if values(cmpx, new)? != values(a, &data)? {
        return None;
    }
    let old = values(cmpx, old)?;
    // the load: the old value's dwords, at the atomic's address through its descriptor, under
    // the EXEC the compare reads (a lane on at the compare and off at the load would compare
    // what its register held before: another round's `old`, say)
    let (i, load) = check.insts.iter().enumerate().find(|(_, x)| {
        let loaded: Vec<Value> = x.writes.iter().map(|w| w.1).collect();
        loaded == old && x.writes.iter().all(|w| matches!(w.0, Reg::V(_))) && same_place(x, a, dwords)
    })?;
    let at = exec_of(load)?;
    if exec_of(cmpx) != Some(at) {
        return None;
    }
    (guards_only(p, &old, cmpx) && unread(p, &exec, &[a, skip])).then_some((before, i))
}

/// Whether `load` is a plain load of `dwords` dwords from where the atomic `a` updates.
fn same_place(load: &Inst, a: &Inst, dwords: u8) -> bool {
    // (the same operand holding the same values; one neither reads, as the address of a buffer
    // access with neither `offen` nor `idxen`, is no part of the place)
    let same = |x: &Operand, y: &Operand| {
        let regs: Vec<Reg> = match *x {
            Operand::Scalar { code, dwords } if code != NULL => (0..dwords).map(|k| Reg::S(code + k)).collect(),
            Operand::Vector { reg, dwords } => (0..dwords).map(|k| Reg::V(reg + k)).collect(),
            _ => Vec::new(),
        };
        x == y && regs.into_iter().all(|r| load.read(r) == a.read(r))
    };
    match (&load.fields, &a.fields) {
        (
            Fields::Buffer { addr, rsrc, soffset, offset, offen, idxen, format: None, lds: false, tfe: false, .. },
            Fields::Buffer { addr: a2, rsrc: r2, soffset: s2, offset: o2, offen: f2, idxen: i2, .. },
        ) => {
            load.name() == if dwords == 2 { "buffer_load_dwordx2" } else { "buffer_load_dword" }
                && (offset, offen, idxen) == (o2, f2, i2)
                && same(addr, a2)
                && same(rsrc, r2)
                && same(soffset, s2)
        }
        (
            Fields::Image { addr, rsrc, sampler: None, dmask, dim, a16, r128, d16: false, tfe: false, lwe: false, .. },
            Fields::Image { addr: a2, rsrc: r2, dmask: m2, dim: d2, a16: x2, r128: y2, .. },
        ) => {
            load.name() == "image_load"
                && (dmask, dim, a16, r128) == (m2, d2, x2, y2)
                && addr.len() == a2.len()
                && addr.iter().zip(a2).all(|(x, y)| same(x, y))
                && same(rsrc, r2)
        }
        _ => false,
    }
}

/// Whether nothing reads the values `vals` but the instructions `by`, through phis too.
fn unread(p: &Program, vals: &[Value], by: &[&Inst]) -> bool {
    let mut seen: FxHashSet<Value> = vals.iter().copied().collect();
    let mut work: Vec<Value> = vals.to_vec();
    while let Some(v) = work.pop() {
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            if inst.reads.iter().any(|r| r.1 == v) && !by.iter().any(|b| std::ptr::eq(*b, inst)) {
                return false;
            }
        }
        for phi in p.blocks.iter().flat_map(|b| &b.phis).filter(|phi| phi.args.contains(&v)) {
            if seen.insert(phi.value) {
                work.push(phi.value);
            }
        }
    }
    true
}

/// Where lanes of a value may hold a pre-check's `old`: every lane, or only lanes off at the
/// EXEC of a write that left them (block, instruction, EXEC).
#[derive(Clone, PartialEq)]
enum Taint {
    All,
    Off(Vec<(usize, usize, [Value; 2])>),
}

/// Whether the loaded `old` decides only the pre-check `guard`: no lane holding it (or a value a
/// later write left at it in the lanes that write did not run) is read past the guard. A plain
/// overwrite ([`overwrites`]) under an EXEC leaves `old` only in the lanes off there; a lane-local
/// instruction ([`lane_local`]) may read such a value under that same EXEC later in the write's
/// block (its lanes on hold no `old`), and what it writes in place keeps the lanes off. Any other
/// read is refused: an accumulator, `v_swap_b32`, SDWA or `op_sel` read of a value that may hold
/// `old` in a lane it runs, a cross-lane read, or a read under another EXEC (one narrower than the
/// write's sees the lanes it left). M0-relative VGPR access (`v_movrel*`, `v_swaprel`) picks
/// registers by lane data: the program is refused.
fn guards_only(p: &Program, old: &[Value], guard: &Inst) -> bool {
    if sites(p).any(|(_, i)| i.name().starts_with("v_movrel") || i.name().starts_with("v_swaprel")) {
        return false;
    }
    let mut taint: FxHashMap<Value, Taint> = old.iter().map(|&v| (v, Taint::All)).collect();
    let mut work: Vec<Value> = old.to_vec();
    let add = |taint: &mut FxHashMap<Value, Taint>, work: &mut Vec<Value>, v: Value, t: Taint| {
        let now = match (taint.get(&v), t) {
            (None, t) => t,
            (Some(Taint::All), _) | (_, Taint::All) => Taint::All,
            (Some(Taint::Off(a)), Taint::Off(b)) => {
                let mut a = a.clone();
                a.extend(b.into_iter().filter(|x| !a.contains(x)).collect::<Vec<_>>());
                Taint::Off(a)
            }
        };
        if taint.get(&v) != Some(&now) {
            taint.insert(v, now);
            work.push(v);
        }
    };
    let mut steps = 0;
    while let Some(v) = work.pop() {
        steps += 1;
        if steps > 64 * (p.blocks.len() + old.len()) {
            return false;
        }
        let now = taint[&v].clone();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(reg, _) in inst.reads.iter().filter(|r| r.1 == v) {
                    if std::ptr::eq(inst, guard) && old.contains(&v) {
                        continue;
                    }
                    let exec = exec_of(inst);
                    if let (true, Some(out), Some(exec)) = (overwrites(inst, reg), inst.write(reg), exec) {
                        // the write keeps `v` in the lanes off at `exec`
                        add(&mut taint, &mut work, out, Taint::Off(vec![(b, i, exec)]));
                        continue;
                    }
                    let Taint::Off(writes) = &now else { return false };
                    if !lane_local(inst) || !writes.iter().all(|&(wb, wi, we)| wb == b && wi < i && exec == Some(we)) {
                        return false;
                    }
                    // (in place: the lanes off keep `v`)
                    if let Some(out) = inst.write(reg) {
                        add(&mut taint, &mut work, out, now.clone());
                    }
                }
            }
        }
        for phi in p.blocks.iter().flat_map(|b| &b.phis).filter(|phi| phi.args.contains(&v)) {
            add(&mut taint, &mut work, phi.value, now.clone());
        }
    }
    true
}

/// Whether each lane `inst` runs reads only its own lanes of its vector operands: a VALU
/// instruction with no DPP and no lane, permute or M0-relative access, or a buffer, image or
/// flat access.
fn lane_local(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(valu) => valu.dpp.is_none() && !["lane", "movrel", "swaprel"].iter().any(|x| name.contains(x)),
        Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. } => true,
        _ => false,
    }
}

/// The EXEC pair `inst` reads.
fn exec_of(inst: &Inst) -> Option<[Value; 2]> {
    Some([inst.read(Reg::S(EXEC))?, inst.read(Reg::S(EXEC + 1))?])
}

/// The program's entry EXEC pair.
fn entry_exec(p: &Program) -> Option<[Value; 2]> {
    let half = |k: u8| p.inputs.iter().find(|(r, _)| *r == Reg::S(EXEC + k)).map(|w| w.1);
    Some([half(0)?, half(1)?])
}

/// Whether `inst` reads VGPR `reg` only as the lanes its write leaves and writes all of it in
/// each lane it runs: a plain 32- or 64-bit VALU result (no SDWA, DPP or `op_sel`, no 16-bit
/// type, no accumulator, lane, swap, packed or interpolation operation) or a whole-dword buffer
/// or image load, `reg` being no source operand.
fn overwrites(inst: &Inst, reg: Reg) -> bool {
    let Reg::V(r) = reg else { return false };
    if inst.write(reg).is_none() {
        return false;
    }
    let holds = |op: &Operand| matches!(*op, Operand::Vector { reg, dwords } if (reg..reg.saturating_add(dwords.max(1))).contains(&r));
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(valu) => {
            const WHOLE: [&str; 8] = ["_f32", "_u32", "_i32", "_b32", "_f64", "_u64", "_i64", "_b64"];
            const READS_DST: [&str; 12] =
                ["mac", "madak", "madmk", "fmaak", "fmamk", "dot", "swap", "lane", "movrel", "interp", "pk", "16"];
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
