#!/usr/bin/env python3
"""Z3 checks for direct MSL pixel programs under `VICTORY_SHADER_DIRECT_MSL_PS_WF=1` and
`VICTORY_SHADER_DIRECT_MSL_PS_COMPACT=1` (W12-212).

A console wave64 pixel program runs on Apple GPUs in SIMD groups of 32 lanes. Under the WF form
the fragment printer (`crates/victory-shader/src/msl/fragment.rs`) no longer refuses such a
program for a first-lane read (`dx.op.waveReadLaneFirst`, opcode 118) whose operand
the `wave_first` module of `msl/fragment.rs` proves the same in every lane. The checks:

1. Uniform operands, by structural induction over 64 lanes: for each kind of instruction
   (constant, `undef` (printed as the literal zero), input, constant-buffer load, pure math, select, phi of a branch, UAV
   load, first-lane read, helper test, read-only view load,
   view load in a program that writes, helper-lane select of a value and its first lane) and each choice of which operands are uniform, with arbitrary
   values, phi choices, helper and active masks, UAV contents per host wave and first-lane
   picks (any active lane of the lane's wave, a helper lane included): when the rule of
   `wave_first` (`msl/fragment.rs`) marks the instruction uniform it holds one value in every lane at width 32
   and 64, and a first-lane read of it gives each active lane the same value at both widths.
1b. Loop values read past their loop, as an operand or as a phi's incoming value by an exit
   edge (the W12-212 review's counterexample), in a nest of an outer and an inner loop: the
   lanes' trip counts follow from per-lane exit branches, uniform or not, and the rule
   derives which loops lanes leave apart (a divergent branch in the loop's body) and which
   loops the read is past (holding the definition, not the reading block; for a phi both its
   predecessor and its own block) from that structure alone. Whatever it marks uniform holds
   one value in every lane that runs the read together, with first-lane reads alike at 32 and
   64. The review's program itself (bound 1 in lanes 0..31, 2 in 32..63: the exit phi is 0 in
   one half, 1 in the other) is run concretely: the widths differ and the rule refuses it.
2. Waterfall scalarization (`v = first(x); if (x == v) { out = f(v); leave }`), as an
   inductive invariant over 64 lanes: every step, at width 32 or 64, keeps "each lane that
   left holds f(its own x)" and removes at least one lane of every group with lanes left, so
   every active lane ends with f(x) whatever the width. (The rule in 1 does not need it: no
   waterfall of the title's rejected programs is printed on its account; it is the shape the
   console compiler emits for divergent values, and the reason 3 must be refused.)
3. Refusals: a first-lane read of a divergent value (no `x == v` guard), and a waterfall
   body that takes a derivative (a quad neighbour in the same iteration), differ between
   waves of 32 and 64 for some inputs (Z3 finds the counterexamples).
4. Compacted pairs: `Printed::links_with` (the check `metal_direct_msl.rs` runs on every
   direct fragment, `metal_direct_msl_fragment_cache.rs`) and `Fragment::links_with` accept a fragment only when every varying it
   reads is one the compacted mesh program writes under the same `user(...)` name and type;
   with the names in either signature distinct, that is an injective, type-preserving map of
   the fragment's inputs into the mesh outputs. Interpolation is the fragment's own qualifier,
   printed from the pixel DXIL's signature, which is the pixel DXIL MSC's fragment converts.
5. Mutants: each model mutant (a rule that admits more, a loop-exit phi checked in its
   predecessor only, a waterfall without its guard or progress, a derivative in the body, a
   weaker link check) must break its property, and each
   source mutant (an edit of a pinned line) must fail the pin check.

The source lines the model stands for are pinned below; an edit to one fails the check until
the model follows it.

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -I -B scripts/formal/direct_msl_ps_wf/check.py
"""

from __future__ import annotations

import pathlib
import re
import sys

import z3

ROOT = pathlib.Path(__file__).resolve().parents[3]
LANES = 64

# Kinds of the symbolic program's instructions.
# PHI: incoming `a` or `b` by the edge the branch on `c` sends the lane down (uniform `c`: no
# divergent branch splits lanes onto its edges). Loop values read past their loop are 1b
# (`loop_exit_model`). SRV: a read-only view's load; WLOAD: a load in a program that writes memory
# (each host wave may read after other writes). OWNSEL: the helper-lane select
# `select(helper, a, first(a))`.
CONST, UNDEF, INPUT, CBUF, PURE, SELECT, PHI, LOAD, FIRST, HELPER, SRV, WLOAD, OWNSEL = range(13)
KINDS = 13

# --- pinned sources -------------------------------------------------------------------------

PINS = {
    "crates/victory-shader/src/msl/fragment.rs": [
        "const PURE_OPS: &[std::ops::RangeInclusive<i64>] = &[6..=56, 130..=131];",
        "const CBUFFER_LOADS: [i64; 2] = [58, 59];",
        "const READ_FIRST: i64 = 118;",
        "V::Const(_) => false,",
        "const VIEW_READS: [i64; 5] = [62, 66, 68, 72, 139];",
        "const WRITES: [i64; 6] = [67, 69, 78, 79, 140, 225];",
        "OpView::Bin(_, x, y) | OpView::Cmp(_, x, y) => all(&d, &[x, y]),",
        "OpView::Cast(_, x) | OpView::Extract(x, _) => all(&d, &[x]),",
        "OpView::Select(c, t, f) => all(&d, &[t, f]) && (own_first(m, t, f) || all(&d, &[c])),",
        "OpView::Call(name, args) => uniform_call(m, name, args, writes) && all(&d, &args[1..]),",
        "incoming.iter().all(|&(v, pred)| !read_divergent(&d, v, pred) && !read_divergent(&d, v, at))",
        "*split.entry((b, i)).or_insert_with(|| splits(cfg, b, at, incoming))",
        "cfg.loops.iter().zip(&loops_apart).any(|(body, &apart)| apart && body[bj] && !body[at])",
        ".map(|body| d.branches.iter().any(|&b| body[b]))",
        "&& read_divergent(&d, c, b)",
        "one.iter().any(|&x| other.iter().any(|&y| x != y && value(x) != value(y)))",
        "&& args.get(1) == Some(&x)),",
        "(VIEW_READS.contains(&op) && !writes && args.get(1).is_some_and(|&h| shader_resource_view(m, h)))",
        "Some(ConstView::Int(p0)) if p0 & 0x3000 == 0)",
        "| OpView::Load(_)",
        "| OpView::CmpXchg(..) => false,",
        "V::Global(_) | V::Func(_) => true,",
        "(seen == reached.iter().filter(|&&r| r).count()).then_some(",
        ".filter(|&i| dx_op(m, i) == Some(READ_FIRST) && !div.values.contains(&i))",

        "let exempt = if FRAGMENT_WAVE_FIRST.get() {",
        "wave_first::uniform_first_reads(m)",
        "if let Some(op) = super::ops::wave_size_dependent(m, &exempt) {",
        "Some(p) if p.ty == v.ty => {}",
        "None => return unsupported(format!(\"user({}) is not written by the producer\", v.name)),",
    ],
    "crates/victory-gpu/src/backend/metal_direct_msl_fragment_cache.rs": [
        "pub(super) fn links_with(&self, producer: &[Varying]) -> Result<(), String> {",
        "Some(p) if p.ty == v.ty => {}",
        'None => return Err(format!("direct MSL: user({}) is not written by the producer", v.name)),',
    ],
    "crates/victory-shader/src/msl/ops.rs": [
        "ConstView::Undef => 0,",
        "if !exempt.contains(&i)",
        "&& matches!(code, 110..=121 | 135 | 136 | 165..=167)",
        '118 => format!("simd_broadcast_first({xs})"),',
    ],
    "crates/victory-gpu/src/backend/metal_render/pipelines.rs": [
        "&& (!mesh_compacted || super::super::metal_direct_msl::fragment_forms().compact),",
        "let pair = mesh_compacted.then(|| primary_shader.container());",
    ],
    "crates/victory-gpu/src/backend/metal_direct_msl.rs": [
        "emit::translate_mesh_pair_with_integer_targets(mesh, container, mask).map(|(_, fragment)| fragment.dxil)",
        "*translated = Some(reprint().map(|made| made == dxil));",
        "let version = ps_forms::fragment_version(version, fragment_forms());",
        "let linked = msl::producer_varyings(&producer.dxil)",
        ".and_then(|outputs| fragment.printed.links_with(&outputs));",
    ],
}

# Ops that read another lane, the lane's quad, its inputs, memory a lane writes, or which lanes
# are active: none may be in the uniform rule's pure list.
NOT_PURE = (
    {4, 5}  # loadInput, storeOutput
    | set(range(60, 70))  # sample*, textureLoad/Store, bufferLoad/Store
    | {78, 79, 81, 82}  # atomics, calculateLOD, discard
    | set(range(83, 92))  # derivatives, evalSnapped/SampleIndex/Centroid, sampleIndex, coverage
    | set(range(110, 124))  # wave and quad ops
    | {135, 136, 139, 140, 165, 166, 167, 221}
)


def pin_check(sources: dict[str, str]) -> list[str]:
    errors = []
    for path, lines in PINS.items():
        text = sources[path]
        for line in lines:
            if line not in text:
                errors.append(f"{path}: pinned line missing: {line}")
    wf = sources["crates/victory-shader/src/msl/fragment.rs"]
    m = re.search(r"const PURE_OPS: [^=]*= &\[(.*?)\];", wf)
    pure: set[int] = set()
    for lo, hi in re.findall(r"(\d+)\.\.=(\d+)", m.group(1) if m else ""):
        pure |= set(range(int(lo), int(hi) + 1))
    if not pure or pure & NOT_PURE:
        errors.append(f"fragment.rs wave_first: PURE_OPS takes lane-dependent ops {sorted(pure & NOT_PURE)}")
    # View reads: explicit-LOD and point reads of a view only, never a write, a sample with
    # implicit LOD (60, 61, 64, 65: derivatives) or a quad/wave op.
    m = re.search(r"const VIEW_READS: \[i64; \d+\] = \[(.*?)\];", wf)
    views = {int(x) for x in re.findall(r"\d+", m.group(1))} if m else set()
    if not views or views - {62, 66, 68, 72, 139}:
        errors.append(f"fragment.rs wave_first: VIEW_READS takes {sorted(views - {62, 66, 68, 72, 139})}")
    m = re.search(r"const WRITES: \[i64; \d+\] = \[(.*?)\];", wf)
    writes = {int(x) for x in re.findall(r"\d+", m.group(1))} if m else set()
    if {67, 69, 78, 79, 140} - writes:
        errors.append(f"fragment.rs wave_first: WRITES misses {sorted({67, 69, 78, 79, 140} - writes)}")
    # The production link check (`Printed::links_with`, run by `metal_direct_msl.rs`) is the
    # model's `links_with`: every varying looked up by name, the type compared, a missing one
    # refused, inside that function's own body.
    cache = sources["crates/victory-gpu/src/backend/metal_direct_msl_fragment_cache.rs"]
    start = cache.find("impl Printed {")
    body = cache[start : cache.find("\n}\n", start)] if start >= 0 else ""
    for part in ["for v in &self.varyings {", "producer.iter().find(|p| p.name == v.name)",
                 "Some(p) if p.ty == v.ty => {}", "Some(p) => {", "return Err(", "None => return Err("]:
        if part not in body:
            errors.append(f"metal_direct_msl_fragment_cache.rs Printed::links_with: missing {part}")
    # The non-uniform arm must keep every kind the model calls non-uniform.
    arm = wf[wf.find("OpView::Gep(..)") : wf.find("=> false,", wf.find("OpView::Gep(..)"))]
    for kind in ["Gep", "Alloca", "Load", "Store", "AtomicRmw", "CmpXchg"]:
        if f"OpView::{kind}" not in arm:
            errors.append(f"fragment.rs wave_first: OpView::{kind} is not in the non-uniform arm")
    return errors


# --- 1. uniform operands ----------------------------------------------------------------------


class Rule:
    """Which kinds the uniform rule admits: the source's, or a mutant's."""

    def __init__(self, **mutations: bool):
        self.m = mutations

    def uniform(self, kind, ua, ub, uc):
        m = self.m
        return z3.Or(
            kind == CONST,
            kind == UNDEF,
            z3.And(kind == INPUT, z3.BoolVal(m.get("input", False))),
            z3.And(kind == HELPER, z3.BoolVal(m.get("helper", False))),
            z3.And(kind == CBUF, ua, z3.BoolVal(True) if m.get("cbuf_row") else ub),
            z3.And(kind == PURE, z3.Or(ua, ub) if m.get("pure_any") else z3.And(ua, ub)),
            z3.And(kind == SELECT, z3.And(ua, ub) if m.get("select_arms") else z3.And(uc, ua, ub)),
            z3.And(kind == PHI, z3.And(ua, ub) if m.get("phi") else z3.And(ua, ub, uc)),
            z3.And(kind == LOAD, z3.And(ua, z3.BoolVal(m.get("load", False)))),
            z3.And(kind == FIRST, z3.BoolVal(True) if m.get("first_any") else ua),
            z3.And(kind == SRV, ua),
            z3.And(kind == WLOAD, z3.And(ua, z3.BoolVal(m.get("srv_writes", False)))),
            z3.And(kind == OWNSEL, z3.BoolVal(True) if m.get("ownsel_any") else ua),
        )


def bv(name):
    return z3.BitVec(name, 32)


def uniform_model(rule: Rule):
    """Solver whose models are counterexamples to property 1 under `rule`, by structural
    induction: for each kind of instruction and each way its operands may be uniform (one value
    in all 64 lanes) or not (any value per lane), if the rule marks the instruction uniform then
    it holds one value in every lane at either width, and a first-lane read of it gives every
    active lane the same value in waves of 32 as in waves of 64. Every program the rule marks is
    built from these steps, so this covers programs of any size."""
    s = z3.Solver()
    cbuf = z3.Function("cbuf", z3.BitVecSort(32), z3.BitVecSort(32), z3.BitVecSort(32))
    pure = z3.Function("pure", z3.BitVecSort(32), z3.BitVecSort(32), z3.BitVecSort(32))
    uav = [z3.Function(f"uav{h}", z3.BitVecSort(32), z3.BitVecSort(32)) for h in range(2)]
    srv = z3.Function("srv", z3.BitVecSort(32), z3.BitVecSort(32))
    active = [z3.Bool(f"a{i}") for i in range(LANES)]
    helper = [z3.Bool(f"h{i}") for i in range(LANES)]

    def first(xs, width, tag):
        """Each lane's first-lane read of `xs` at `width`: some active lane of its wave (a helper
        too: Metal may count one; any lane of a wave with none active)."""
        out = []
        for g in range(0, LANES, width):
            p = z3.Int(f"p{tag}{width}_{g}")
            s.add(p >= g, p < g + width)
            s.add(z3.Implies(z3.Or(active[g : g + width]), z3.Or([z3.And(p == j, active[j]) for j in range(g, g + width)])))
            v = xs[g]
            for j in range(g + 1, g + width):
                v = z3.If(p == j, xs[j], v)
            out += [v] * width
        return out

    cases = []
    for kind in range(KINDS):
        for ua in (False, True):
            for ub in (False, True):
                for uc in (False, True):
                    if not z3.is_true(z3.simplify(rule.uniform(z3.IntVal(kind), z3.BoolVal(ua), z3.BoolVal(ub), z3.BoolVal(uc)))):
                        continue
                    tag = f"{kind}{int(ua)}{int(ub)}{int(uc)}"

                    def operand(name, uni):
                        return [bv(f"{name}{tag}") if uni else bv(f"{name}{tag}_{i}") for i in range(LANES)]

                    a, b, c = operand("a", ua), operand("b", ub), operand("c", uc)
                    vals = {}
                    for width in (32, 64):
                        fa = first(a, width, tag + "a")
                        v = []
                        for i in range(LANES):
                            v.append({
                                CONST: bv(f"k{tag}"),
                                # The printer's literal for `undef` (`P::literal`): zero.
                                UNDEF: z3.BitVecVal(0, 32),
                                INPUT: bv(f"in{tag}_{i}"),
                                HELPER: z3.If(helper[i], z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)),
                                CBUF: cbuf(a[i], b[i]),
                                PURE: pure(a[i], b[i]),
                                SELECT: z3.If(c[i] != 0, a[i], b[i]),
                                PHI: z3.If(c[i] != 0, a[i], b[i]),
                                LOAD: uav[i // 32](a[i]),
                                FIRST: fa[i],
                                SRV: srv(a[i]),
                                WLOAD: uav[i // 32](a[i]),
                                OWNSEL: z3.If(helper[i], a[i], fa[i]),
                            }[kind])
                        vals[width] = v
                    one = z3.And([vals[w][i] == vals[w][0] for w in (32, 64) for i in range(1, LANES)])
                    reads = {w: first(vals[w], w, tag + "r") for w in (32, 64)}
                    alike = z3.And([z3.Implies(active[i], reads[32][i] == reads[64][i]) for i in range(LANES)])
                    cases.append(z3.Not(z3.And(one, alike)))
    s.add(z3.Or(cases) if cases else z3.BoolVal(False))
    return s


# --- 1b. loop values read past their loop ------------------------------------------------------

# The nest: loop 1 (outer) holds loop 2 (inner); depth 0 is past both. The inner loop's exit
# branch is in the outer loop's body too.
OUTER_TRIPS = INNER_TRIPS = 2


def loop_rule(ua, uo, ui, def_depth, pred_depth, phi_depth, mutant=None):
    """`wave_first`'s answer (`msl/fragment.rs`) for a phi at depth `phi_depth` whose incoming
    value is made at depth `def_depth` (uniform among the lanes of each iteration: `ua`) and
    comes by an edge from a block at `pred_depth`; an operand read is the phi with
    `pred_depth == phi_depth`. `uo`, `ui`: whether the outer and inner exit branches are
    uniform. All of it is the graph's structure and the branches' own uniformity; which values
    lanes end up with is left to the semantics."""
    # `loops_apart`: a loop whose body holds a divergent branch.
    apart = {1: not (uo and ui), 2: not ui}

    def read_divergent(at):
        # `read_divergent`: divergent, or made in a loop lanes leave apart that `at` is outside of.
        loops = [d for d in (1, 2) if d <= def_depth and d > at]
        if mutant == "own_loop_only":
            loops = [d for d in loops if d == def_depth]
        return not ua or any(apart[d] for d in loops)

    if mutant == "pred_only":
        return not read_divergent(pred_depth)
    return not read_divergent(pred_depth) and not read_divergent(phi_depth)


def loop_exit_model(mutant=None):
    """Solver whose models are counterexamples to 1b under `loop_rule` (or a mutant): a nest
    the rule calls uniform in which two lanes that run the read together hold other values, or
    a first-lane read gives an active lane another value at 32 than at 64."""
    s = z3.Solver()
    cases = []
    for ua, uo, ui in [(a, o, i) for a in (False, True) for o in (False, True) for i in (False, True)]:
        for def_depth in (1, 2):
            for phi_depth in (0, 1, 2):
                for pred_depth in range(phi_depth, 3):
                    if not loop_rule(ua, uo, ui, def_depth, pred_depth, phi_depth, mutant):
                        continue
                    tag = f"L{int(ua)}{int(uo)}{int(ui)}{def_depth}{pred_depth}{phi_depth}"
                    cases += loop_exit_cases(s, tag, ua, uo, ui, def_depth, phi_depth)
    s.add(z3.Or(cases) if cases else z3.BoolVal(False))
    return s


def loop_exit_cases(s, tag, ua, uo, ui, def_depth, phi_depth):
    """The ways the read of one nest may go wrong: per context of lanes that run the read
    together, `Not(one value and alike first-lane reads)`."""
    active = [z3.Bool(f"{tag}a{l}") for l in range(LANES)]

    def exits(name, uniform, l, *at):
        # The exit branch's answer for lane `l`: one per iteration of the lanes running it
        # together when the branch is uniform, each lane's own otherwise.
        return z3.Bool(f"{tag}{name}{'u' if uniform else l}_" + "_".join(map(str, at)))

    def value(l, k, i):
        if def_depth == 2:
            return bv(f"{tag}v{'u' if ua else l}_{k}_{i}")
        return bv(f"{tag}v{'u' if ua else l}_{k}")

    def pick(options, index):
        # options[index] for a symbolic index (0 or 1).
        return z3.If(index == 0, options[0], options[1])

    in_outer, in_inner, left_inner, left_outer = [], [], [], []
    for l in range(LANES):
        eo = [exits("eo", uo, l, k) for k in range(OUTER_TRIPS - 1)] + [z3.BoolVal(True)]
        ko = z3.If(eo[0], 0, 1)
        outer = [active[l], z3.And(active[l], z3.Not(eo[0]))]
        inner, t = [], []
        for k in range(OUTER_TRIPS):
            ei = [exits("ei", ui, l, k, i) for i in range(INNER_TRIPS - 1)] + [z3.BoolVal(True)]
            inner.append([outer[k], z3.And(outer[k], z3.Not(ei[0]))])
            t.append(z3.If(ei[0], 0, 1))
        in_outer.append(outer)
        in_inner.append(inner)
        left_inner.append(t)
        left_outer.append(ko)

    def lane_value(l, k, i):
        # The value lane `l` holds at the read (`k`, `i`: symbolic or concrete iterations).
        if def_depth == 2:
            return pick([pick([value(l, kk, ii) for ii in range(INNER_TRIPS)], i) for kk in range(OUTER_TRIPS)], k)
        return pick([value(l, kk, 0) for kk in range(OUTER_TRIPS)], k)

    contexts = []  # (lanes running the read together, each lane's value)
    if phi_depth == 2:
        for k in range(OUTER_TRIPS):
            for i in range(INNER_TRIPS):
                contexts.append(([in_inner[l][k][i] for l in range(LANES)],
                                 [lane_value(l, z3.IntVal(k), z3.IntVal(i)) for l in range(LANES)]))
    elif phi_depth == 1:
        for k in range(OUTER_TRIPS):
            contexts.append(([in_outer[l][k] for l in range(LANES)],
                             [lane_value(l, z3.IntVal(k), left_inner[l][k]) for l in range(LANES)]))
    else:
        contexts.append((active, [lane_value(l, left_outer[l], pick(left_inner[l], left_outer[l])) for l in range(LANES)]))

    out = []
    for n, (here, vals) in enumerate(contexts):
        # Some lane running the read (any lane when none does): every other one holds its value.
        q = z3.Int(f"{tag}q{n}")
        s.add(q >= 0, q < LANES, z3.Implies(z3.Or(here), z3.Or([z3.And(q == l, here[l]) for l in range(LANES)])))
        u = vals[0]
        for l in range(1, LANES):
            u = z3.If(q == l, vals[l], u)
        one = z3.And([z3.Implies(here[l], vals[l] == u) for l in range(LANES)])
        reads = {w: first_of(s, vals, here, w, f"{tag}c{n}") for w in (32, 64)}
        alike = z3.And([z3.Implies(here[l], reads[32][l] == reads[64][l]) for l in range(LANES)])
        out.append(z3.Not(z3.And(one, alike)))
    return out


def first_of(s, xs, here, width, tag):
    """Each lane's first-lane read of `xs` at `width` among the lanes `here` (any lane of a wave
    with none here)."""
    out = []
    for g in range(0, LANES, width):
        p = z3.Int(f"p{tag}{width}_{g}")
        s.add(p >= g, p < g + width)
        s.add(z3.Implies(z3.Or(here[g : g + width]), z3.Or([z3.And(p == j, here[j]) for j in range(g, g + width)])))
        v = xs[g]
        for j in range(g + 1, g + width):
            v = z3.If(p == j, xs[j], v)
        out += [v] * width
    return out


def review_counterexample():
    """The W12-212 review's program, run concretely: `for (i = 0; i + 1 < bound; i++) {}` with
    bound 1 in lanes 0..31 and 2 in lanes 32..63, then a first-lane read of the exit phi of
    `i`. Returns (exit values, first-lane reads at 32, at 64, the rule's answer for the read: an
    inner loop of a divergent exit branch, its counter uniform in each iteration, the phi past
    both loops (as in the loop-only program), by the exit edge from the loop's own block)."""
    bound = [1 if l < 32 else 2 for l in range(LANES)]
    exit_phi = []
    for l in range(LANES):
        i = 0
        while i + 1 < bound[l]:
            i += 1
        exit_phi.append(i)
    reads = {w: [exit_phi[(l // w) * w] for l in range(LANES)] for w in (32, 64)}
    rule = loop_rule(ua=True, uo=True, ui=False, def_depth=2, pred_depth=2, phi_depth=0)
    return exit_phi, reads[32], reads[64], rule


# --- 2. and 3. waterfalls (3 scaled to 8 lanes in waves of 4 and 8) ----------------------------------------------------------------------


def waterfall_step(width: int, guarded=True, progress=True, inverted=False):
    """Solver whose models are counterexamples to the waterfall's inductive step."""
    s = z3.Solver()
    f = z3.Function("f", z3.BitVecSort(32), z3.BitVecSort(32))
    x = [bv(f"x{i}") for i in range(LANES)]
    out = [bv(f"out{i}") for i in range(LANES)]
    left = [z3.Bool(f"r{i}") for i in range(LANES)]  # still in the loop
    active = [z3.Bool(f"a{i}") for i in range(LANES)]
    s.add([z3.Implies(left[i], active[i]) for i in range(LANES)])
    inv = z3.And([z3.Implies(z3.And(active[i], z3.Not(left[i])), out[i] == f(x[i])) for i in range(LANES)])
    s.add(inv)
    new_out, new_left, progressed = [], [], []
    for g in range(0, LANES, width):
        lanes = range(g, g + width)
        p = z3.Int(f"p{g}")
        pool = left if progress else active
        any_left = z3.Or([left[j] for j in lanes])
        s.add(p >= g, p < g + width)
        s.add(z3.Implies(z3.Or([pool[j] for j in lanes]), z3.Or([z3.And(p == j, pool[j]) for j in lanes])))
        v = bv(f"v{g}")
        s.add([z3.Implies(p == j, v == x[j]) for j in lanes])
        for i in lanes:
            test = x[i] != v if inverted else x[i] == v
            leaves = z3.And(left[i], test) if guarded else left[i]
            new_out.append(z3.If(leaves, f(v), out[i]))
            new_left.append(z3.And(left[i], z3.Not(leaves)))
        progressed.append(z3.Implies(any_left, z3.Or([z3.And(left[j], z3.Not(new_left[j])) for j in lanes])))
    keeps = z3.And([z3.Implies(z3.And(active[i], z3.Not(new_left[i])), new_out[i] == f(x[i])) for i in range(LANES)])
    s.add(z3.Not(z3.And(keeps, z3.And(progressed))))
    return s


def run_waterfall(lanes: int, width: int, x, active, derivative: bool, guarded=True):
    """Concrete-structure symbolic run of a waterfall over `lanes` lanes in waves of `width`,
    the first active lane of each wave picked; the body is `f(v)`, plus, with `derivative`, a read of
    the quad neighbour (lane ^ 1, as `ddx` reads it): its body in this iteration, or the stale value
    its register holds when it is not in it. Without `guarded`, the read's value is used without the `x == v` test (each lane
    takes the wave's first lane's value once)."""
    bits = x[0].size()
    out = [z3.BitVecVal(0, bits) for _ in range(lanes)]
    left = list(active)
    for _ in range(lanes if guarded else 1):
        here = [z3.BoolVal(False)] * lanes
        vs = [None] * lanes
        for g in range(0, lanes, width):
            v = z3.BitVecVal(0, bits)
            for j in reversed(range(g, g + width)):
                v = z3.If(left[j], x[j], v)
            for i in range(g, g + width):
                vs[i] = v
                here[i] = z3.And(left[i], x[i] == v) if guarded else left[i]
        new = []
        for i in range(lanes):
            body = vs[i] * 3 + 1
            if derivative:
                n = i ^ 1
                # A neighbour outside this iteration gives what its register holds (Metal leaves
                # it undefined; any one value it may hold is enough for a counterexample).
                body = body * 5 + z3.If(here[n], vs[n] * 3 + 1, out[n])
            new.append(z3.If(here[i], body, out[i]))
        out = new
        left = [z3.And(left[i], z3.Not(here[i])) for i in range(lanes)]
    return out


def widths_differ(derivative: bool, guarded: bool):
    """Solver whose models are inputs on which waves of 4 and 8 lanes (the 32/64 split, scaled
    down: two host waves of one console wave; quads are the same four lanes in both) give some
    active lane another value. The waterfall runs to completion (as many iterations as lanes)."""
    lanes = 8
    x = [z3.BitVec(f"x{i}", 8) for i in range(lanes)]
    active = [z3.Bool(f"a{i}") for i in range(lanes)]
    small = run_waterfall(lanes, 4, x, active, derivative, guarded)
    large = run_waterfall(lanes, 8, x, active, derivative, guarded)
    s = z3.Solver()
    s.add(z3.Or([z3.And(active[i], small[i] != large[i]) for i in range(lanes)]))
    return s


# --- 4. compacted pairs ------------------------------------------------------------------------


def links_model(check: str):
    """Solver whose models are pairs `links_with` (or a mutant `check`) accepts although some
    fragment input has no mesh output of its name and type, or two map to one output."""
    k = 3
    s = z3.Solver()
    fname = [z3.Int(f"fn{i}") for i in range(k)]
    fty = [z3.Int(f"ft{i}") for i in range(k)]
    pname = [z3.Int(f"pn{i}") for i in range(k)]
    pty = [z3.Int(f"pt{i}") for i in range(k)]
    s.add(z3.Distinct(fname), z3.Distinct(pname))

    def found(i, by_type=True):
        return z3.Or([z3.And(pname[j] == fname[i], pty[j] == fty[i] if by_type else True) for j in range(k)])

    if check == "links_with":
        accepts = z3.And([found(i) for i in range(k)])
    elif check == "name_only":
        accepts = z3.And([found(i, by_type=False) for i in range(k)])
    elif check == "first_only":
        accepts = found(0)
    else:
        raise ValueError(check)
    s.add(accepts)
    s.add(z3.Not(exists_map(fname, fty, pname, pty, k)))
    return s


def exists_map(fname, fty, pname, pty, k):
    """There is an injective map of the fragment inputs onto mesh outputs of the same name and
    type (enumerated: k is small)."""
    import itertools

    options = []
    for perm in itertools.permutations(range(k)):
        options.append(z3.And([z3.And(pname[perm[i]] == fname[i], pty[perm[i]] == fty[i]) for i in range(k)]))
    return z3.Or(options)


# --- driver ------------------------------------------------------------------------------------


def unsat(s: z3.Solver) -> bool:
    r = s.check()
    assert r != z3.unknown, s.reason_unknown()
    return r == z3.unsat


def main() -> int:
    sources = {p: (ROOT / p).read_text() for p in PINS}
    failures = 0

    def report(name, ok):
        nonlocal failures
        print(f"{'ok  ' if ok else 'FAIL'} {name}", flush=True)
        failures += not ok

    errors = pin_check(sources)
    for e in errors:
        print("  " + e)
    report("pinned source lines and the pure-op list", not errors)

    report("1. uniform operands: one value in every lane, first-lane reads alike at 32 and 64", unsat(uniform_model(Rule())))
    report("1b. loop values past their loop (operands and exit-edge phis, nested): one value, reads alike", unsat(loop_exit_model()))
    exit_phi, at32, at64, admitted = review_counterexample()
    report("1c. the review's loop (bound 1 | 2): exit phi 0 | 1, lane 32 reads 1 at 32 and 0 at 64, refused",
           exit_phi[0] == 0 and exit_phi[32] == 1 and at32[32] == 1 and at64[32] == 0 and not admitted)
    for width in (32, 64):
        report(f"2. waterfall step at width {width}: invariant kept, every group progresses", unsat(waterfall_step(width)))
    report("3a. an unguarded first-lane read of a divergent value differs between widths", not unsat(widths_differ(False, False)))
    report("3b. a derivative in a waterfall body differs between widths", not unsat(widths_differ(True, True)))
    report("3c. (control) the guarded waterfall without a derivative never differs", unsat(widths_differ(False, True)))
    report("4. Printed::links_with: an injective name- and type-preserving map", unsat(links_model("links_with")))

    model_mutants = [
        ("phi with uniform incoming values after a divergent branch", lambda: uniform_model(Rule(phi=True))),
        ("loop-exit phi checked in its predecessor only (the review's P1)", lambda: loop_exit_model("pred_only")),
        ("loop value checked against its own loop only (not the outer one it also leaves)", lambda: loop_exit_model("own_loop_only")),
        ("view load in a program that writes memory", lambda: uniform_model(Rule(srv_writes=True))),
        ("helper-lane select of any value", lambda: uniform_model(Rule(ownsel_any=True))),
        ("UAV load at a uniform address", lambda: uniform_model(Rule(load=True))),
        ("pixel input", lambda: uniform_model(Rule(input=True))),
        ("first-lane read of any operand", lambda: uniform_model(Rule(first_any=True))),
        ("pure op with one uniform operand", lambda: uniform_model(Rule(pure_any=True))),
        ("select ignoring its condition", lambda: uniform_model(Rule(select_arms=True))),
        ("helper-lane test", lambda: uniform_model(Rule(helper=True))),
        ("waterfall without the x == v guard (width 64)", lambda: waterfall_step(64, guarded=False)),
        ("waterfall picking a lane that already left (width 32)", lambda: waterfall_step(32, progress=False)),
        ("constant-buffer load at a divergent row", lambda: uniform_model(Rule(cbuf_row=True))),
        ("waterfall whose lanes leave when x != v (width 32)", lambda: waterfall_step(32, inverted=True)),
        ("links_with by name only", lambda: links_model("name_only")),
        ("links_with of the first varying only", lambda: links_model("first_only")),
    ]
    killed = 0
    for name, build in model_mutants:
        dead = not unsat(build())
        killed += dead
        print(f"  {'killed' if dead else 'ALIVE '} model mutant: {name}", flush=True)
    report(f"model mutants killed: {killed}/{len(model_mutants)}", killed == len(model_mutants))

    wf = "crates/victory-shader/src/msl/fragment.rs"
    source_mutants = [
        ("phis ignore divergent branches", wf, "*split.entry((b, i)).or_insert_with(|| splits(cfg, b, at, incoming))", "false"),
        ("no temporal divergence", wf, "apart && body[bj] && !body[at]", "false"),
        ("view reads in programs that write", wf, "&& !writes && args.get(1)", "&& args.get(1)"),
        ("UAV views count as read-only", wf, "if p0 & 0x3000 == 0)", "if p0 & 0x2000 == 0)"),
        ("implicit-LOD samples in the view reads", wf, "[62, 66, 68, 72, 139]", "[60, 62, 66, 68, 72, 139]"),
        ("irreducible graphs analysed", wf, "(seen == reached.iter().filter(|&&r| r).count()).then_some(", "Some("),
        ("loads join the uniform values", wf, "        | OpView::Load(_)\n", "\n"),
        ("derivatives in the pure ops", wf, "&[6..=56, 130..=131]", "&[6..=56, 83..=86, 130..=131]"),
        ("sampling in the pure ops", wf, "&[6..=56, 130..=131]", "&[6..=64, 130..=131]"),
        ("wave ops in the pure ops", wf, "&[6..=56, 130..=131]", "&[6..=56, 110..=121, 130..=131]"),
        ("globals read as uniform", wf, "V::Global(_) | V::Func(_) => true,", "V::Global(_) | V::Func(_) => false,"),
        ("the printer prints undef as a lane value", "crates/victory-shader/src/msl/ops.rs", "ConstView::Undef => 0,", "ConstView::Undef => return unsupported(\"undef\"),"),
        ("one uniform argument suffices", wf, "uniform_call(m, name, args, writes) && all(&d, &args[1..])", "uniform_call(m, name, args, writes)"),
        ("selects ignore their condition", wf, "(own_first(m, t, f) || all(&d, &[c]))", "true"),
        ("the exemption ignores the switch", "crates/victory-shader/src/msl/fragment.rs",
         "let exempt = if FRAGMENT_WAVE_FIRST.get() {", "let exempt = if true {"),
        ("loop-exit phis read in the predecessor only", wf,
         "!read_divergent(&d, v, pred) && !read_divergent(&d, v, at))", "!read_divergent(&d, v, pred))"),
        ("Fragment::links_with drops the type", "crates/victory-shader/src/msl/fragment.rs",
         "Some(p) if p.ty == v.ty => {}", "Some(_) => {}"),
        ("production Printed::links_with drops the type", "crates/victory-gpu/src/backend/metal_direct_msl_fragment_cache.rs",
         "Some(p) if p.ty == v.ty => {}", "Some(_) => {}"),
        ("production Printed::links_with accepts a missing varying", "crates/victory-gpu/src/backend/metal_direct_msl_fragment_cache.rs",
         'None => return Err(format!("direct MSL: user({}) is not written by the producer", v.name)),', "None => {}"),
        ("the direct path skips Printed::links_with", "crates/victory-gpu/src/backend/metal_direct_msl.rs",
         ".and_then(|outputs| fragment.printed.links_with(&outputs));", ".map(|_| ());"),
        ("compacted pairs always taken", "crates/victory-gpu/src/backend/metal_render/pipelines.rs",
         "&& (!mesh_compacted || super::super::metal_direct_msl::fragment_forms().compact),", "&& true,"),
        ("the pair reprint compares nothing", "crates/victory-gpu/src/backend/metal_direct_msl.rs",
         "*translated = Some(reprint().map(|made| made == dxil));", "*translated = Some(reprint().map(|_| true));"),
        ("the WF form shares the .vmsl keys", "crates/victory-gpu/src/backend/metal_direct_msl.rs",
         "let version = ps_forms::fragment_version(version, fragment_forms());", ""),
    ]
    killed = 0
    for name, path, old, new in source_mutants:
        assert old in sources[path], f"source mutant {name!r}: text not found"
        mutated = dict(sources)
        mutated[path] = sources[path].replace(old, new, 1)
        dead = bool(pin_check(mutated))
        killed += dead
        print(f"  {'killed' if dead else 'ALIVE '} source mutant: {name}")
    report(f"source mutants killed: {killed}/{len(source_mutants)}", killed == len(source_mutants))

    print("all hold" if failures == 0 else f"{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
