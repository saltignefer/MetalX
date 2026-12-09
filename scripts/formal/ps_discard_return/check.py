#!/usr/bin/env python3
"""Z3 model of VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN (W12-175, msl/ops.rs
`P::returns_after_discard`, `reads_neighbours_from`).

A pixel program's branch `if (c) { <arm>; discard; return; } <rest>` prints, under
W12-53 (`P::demotes`), as `if (c) { <arm>; discard_fragment(); } <rest>`: the discarded
lanes run on through <rest> as helper lanes (MSL 2.3+: a discarded fragment keeps
executing, its colour, depth and every later buffer and texture write dropped). That is
the reference here ("run on"). With the switch, the arm keeps its `return` ("return")
when no op in a block reached from <rest> reads another lane: an implicit-level sample
or level query (derivatives of the quad), a derivative, a quad read/swap/vote, or a wave
op. A program with an atomic, a store or a lane-reading wave op never demotes (W12-53's
`discard_falls_through`), so it keeps the early return either way; stores are modelled
anyway, with Metal's helper-lane suppression.

The model: a 2x2 quad (lanes 0..3, lane ^ 1 the horizontal neighbour, lane ^ 2 the
vertical one), R registers of 8-bit values per lane, free per-lane inputs (whatever the
code before the branch computed, derivatives included: it runs identically in both
forms), a free kill condition per lane, and <rest> as N ops of symbolic kind in two
blocks (the second reached only after the first: what the guard's reachability covers):
  ALU        r[d] = f_j(r[a], r[b])             (uninterpreted, per op)
  LEVEL      r[d] = tex_level_j(r[a], r[b])     explicit-level / gradient sample, gather
  IMPLICIT   r[d] = tex_j(r[a], ddx, ddy)       coarse derivatives of r[a] over the quad
  QUAD       r[d] = r[a] of quad lane `s`
  WAVE       r[d] = sum of r[a] over the lanes that execute it
  PRED       the lane runs later ops only while bit 0 of r[a] is set (divergent if)
  STORE      mem[r[a]] = r[b]                   (dropped for a helper lane)
  COLOR      colour = r[a]
  DEPTH      depth = r[a]
A lane that returned contributes an undefined value (a fresh free variable) to a
neighbour's derivative or quad read, and does not join a wave op; a helper lane that runs
on contributes its own value and (Apple) joins wave ops.

Properties (each a counterexample query that must be unsat):
  Equivalent: with every op of <rest> lane-local (the guard), for every program, input,
              kill mask and undefined value: each lane is killed in both forms or in
              neither, and every surviving lane ends with the same colour, depth and
              registers (so the same sample and derivative results), and memory is the
              same at every address.
Mutants (each must be sat, i.e. the model sees the bug):
  implicit_after_discard: the guard admits an implicit-level sample in <rest>.
  quad_after_discard:     the guard admits a quad read.
  wave_after_discard:     the guard admits a wave op.
  guard_first_block_only: the guard looks at the first block of <rest> alone.
  drop_discard:           the return form returns without `discard_fragment()`.
  helper_stores_kept:     the reference keeps a helper lane's stores (pre-MSL 2.3).
"""

import sys

from z3 import (
    And, Array, BitVec, BitVecSort, BitVecVal, Bool, BoolVal, Extract, Function, If, Int, Not,
    Or, Select, Solver, Store, sat, unsat,
)

LANES = 4
REGS = 3
BLOCKS = (2, 2)  # ops in the first and the second block of <rest>
W = 8
ALU, LEVEL, IMPLICIT, QUAD, WAVE, PRED, STORE, COLOR, DEPTH = range(9)
KINDS = 9
CROSS = (IMPLICIT, QUAD, WAVE)


def bv(x):
    return BitVecVal(x, W)


class Program:
    def __init__(self):
        n = sum(BLOCKS)
        self.n = n
        self.kind = [Int(f"kind{j}") for j in range(n)]
        self.d = [Int(f"d{j}") for j in range(n)]
        self.a = [Int(f"a{j}") for j in range(n)]
        self.b = [Int(f"b{j}") for j in range(n)]
        self.s = [Int(f"s{j}") for j in range(n)]
        self.f = [Function(f"f{j}", BitVecSort(W), BitVecSort(W), BitVecSort(W)) for j in range(n)]
        self.lvl = [Function(f"lvl{j}", BitVecSort(W), BitVecSort(W), BitVecSort(W)) for j in range(n)]
        self.tex = [
            Function(f"tex{j}", BitVecSort(W), BitVecSort(W), BitVecSort(W), BitVecSort(W)) for j in range(n)
        ]

    def wellformed(self):
        c = []
        for j in range(self.n):
            c += [self.kind[j] >= 0, self.kind[j] < KINDS]
            for x in (self.d[j], self.a[j], self.b[j]):
                c += [x >= 0, x < REGS]
            c += [self.s[j] >= 0, self.s[j] < LANES]
        return And(c)

    def lane_local(self, ops):
        return And([And([self.kind[j] != k for k in CROSS]) for j in ops])


def reg(regs, i):
    """regs[i] for a symbolic register index i."""
    out = regs[REGS - 1]
    for k in reversed(range(REGS - 1)):
        out = If(i == k, regs[k], out)
    return out


def lane_pick(values, i):
    out = values[LANES - 1]
    for k in reversed(range(LANES - 1)):
        out = If(i == k, values[k], out)
    return out


def run(p, inputs, kill, undef, form, *, drop_discard=False, helper_stores_kept=False):
    """Executes <rest> in `form` ("run_on" or "return"). Returns per-lane killed, colour,
    depth and registers, and memory."""
    regs = [list(inputs[l]) for l in range(LANES)]
    # `returned`: the lane left at its discard (return form); `helper`: discarded, running on.
    never = [BoolVal(False)] * LANES
    if form == "return":
        returned = list(kill)
        # Without `discard_fragment()` the lane returns its outputs as a live pixel.
        killed = never if drop_discard else list(kill)
    else:
        returned = never
        killed = list(kill)
    helper = [And(killed[l], Not(returned[l])) for l in range(LANES)]
    # Which lanes run <rest> when it starts (the branch may sit in divergent flow): free,
    # the same in both forms.
    pred = [Bool(f"pred_init_{l}") for l in range(LANES)]
    color = [bv(0) for _ in range(LANES)]
    depth = [bv(0) for _ in range(LANES)]
    mem = Array("mem0", BitVecSort(W), BitVecSort(W))
    for j in range(p.n):
        k = p.kind[j]
        runs = [And(Not(returned[l]), pred[l]) for l in range(LANES)]

        def seen(l, i):
            # What a neighbour reads of lane l's register i: undefined once l returned.
            return If(returned[l], undef[j][l], reg(regs[l], i))

        new_regs = []
        for l in range(LANES):
            ra, rb = reg(regs[l], p.a[j]), reg(regs[l], p.b[j])
            q = l & ~3
            x0, x1 = seen(q, p.a[j]), seen(q ^ 1, p.a[j])
            y0, y1 = seen(q, p.a[j]), seen(q ^ 2, p.a[j])
            # Coarse derivatives: lane 0 of the quad against its neighbours.
            ddx, ddy = x1 - x0, y1 - y0
            quad = lane_pick([seen(n, p.a[j]) for n in range(LANES)], p.s[j])
            wave = bv(0)
            for n in range(LANES):
                wave = wave + If(runs[n], reg(regs[n], p.a[j]), bv(0))
            value = If(k == ALU, p.f[j](ra, rb),
                    If(k == LEVEL, p.lvl[j](ra, rb),
                    If(k == IMPLICIT, p.tex[j](ra, ddx, ddy),
                    If(k == QUAD, quad, wave))))
            writes = Or(k == ALU, k == LEVEL, k == IMPLICIT, k == QUAD, k == WAVE)
            lane = []
            for r in range(REGS):
                lane.append(If(And(runs[l], writes, p.d[j] == r), value, regs[l][r]))
            new_regs.append(lane)
            color[l] = If(And(runs[l], k == COLOR), ra, color[l])
            depth[l] = If(And(runs[l], k == DEPTH), ra, depth[l])
        for l in range(LANES):
            ra, rb = reg(regs[l], p.a[j]), reg(regs[l], p.b[j])
            dropped = BoolVal(False) if helper_stores_kept else helper[l]
            mem = If(And(runs[l], k == STORE, Not(dropped)), Store(mem, ra, rb), mem)
        pred = [If(And(runs[l], k == PRED), Extract(0, 0, reg(regs[l], p.a[j])) == 1, pred[l]) for l in range(LANES)]
        regs = new_regs
    return killed, color, depth, regs, mem


def counterexample(guard_ops, **mutant):
    p = Program()
    inputs = [[BitVec(f"in_{l}_{r}", W) for r in range(REGS)] for l in range(LANES)]
    kill = [Bool(f"kill{l}") for l in range(LANES)]
    undef = [[BitVec(f"undef_{j}_{l}", W) for l in range(LANES)] for j in range(p.n)]
    ref = run(p, inputs, kill, undef, "run_on", helper_stores_kept=mutant.get("helper_stores_kept", False))
    got = run(p, inputs, kill, undef, "return", drop_discard=mutant.get("drop_discard", False))
    at = BitVec("addr", W)
    differs = [Select(ref[4], at) != Select(got[4], at)]
    for l in range(LANES):
        differs.append(ref[0][l] != got[0][l])
        same = [ref[1][l] == got[1][l], ref[2][l] == got[2][l]]
        same += [ref[3][l][r] == got[3][l][r] for r in range(REGS)]
        differs.append(And(Not(ref[0][l]), Not(And(same))))
    s = Solver()
    s.add(p.wellformed(), p.lane_local(guard_ops), Or(differs))
    return s, p


def main():
    everything = range(sum(BLOCKS))
    first = range(BLOCKS[0])
    cases = [
        # (name, guard ops, mutant, extra constraint on the program, expected)
        ("Equivalent", everything, {}, None, unsat),
        ("implicit_after_discard", [j for j in everything if j != 0], {}, lambda p: p.kind[0] == IMPLICIT, sat),
        ("quad_after_discard", [j for j in everything if j != 0], {}, lambda p: p.kind[0] == QUAD, sat),
        ("wave_after_discard", [j for j in everything if j != 0], {}, lambda p: p.kind[0] == WAVE, sat),
        ("guard_first_block_only", first, {}, None, sat),
        ("drop_discard", everything, {"drop_discard": True}, None, sat),
        ("helper_stores_kept", everything, {"helper_stores_kept": True}, None, sat),
    ]
    failures = 0
    for name, guard, mutant, extra, expected in cases:
        s, p = counterexample(list(guard), **mutant)
        if extra is not None:
            s.add(extra(p))
        r = s.check()
        ok = r == expected
        failures += not ok
        kind = "property" if expected == unsat else "mutant"
        print(f"{'PASS' if ok else 'FAIL'} {kind:8} {name}: {r} (want {expected})")
    props = sum(1 for c in cases if c[4] == unsat)
    muts = len(cases) - props
    print(f"OK: {props}/{props} properties, {muts}/{muts} mutants killed" if failures == 0 else f"FAILED: {failures} case(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
