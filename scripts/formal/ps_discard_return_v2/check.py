#!/usr/bin/env python3
"""Z3 model of the early `return` at a discard in a direct MSL fragment (W12-175's
`VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN`), over a wave of two 2x2 quads, for W12-196's
audit of the arms W12-175b refused (a later implicit derivative or quad op).

The model is W12-175's (`scripts/formal/ps_discard_return/check.py` on
t3/veha12-ps-discard-return-v1) with 8 lanes, so that a quad differs from the wave. A lane
that returned contributes an undefined value to a neighbour's derivative or quad read and
leaves wave ops; a discarded lane that runs on (the reference) contributes its own value,
its writes dropped.

`kill` is which lanes discard at the arm: a lane that does not reach the branch never does.
So "every lane of the quad reaches the branch and takes the same arm" is exactly "kill is
the same on the four lanes".

Properties (unsat = no counterexample):
  v1_lane_local_rest            W12-175: nothing after reads another lane.
  v2_quad_uniform_kill_no_wave  kill equal on each quad, no wave op after: anything else
                                after (implicit samples, derivatives, quad reads) is safe.
  v2_wave_uniform_kill          kill equal on the wave: everything after is safe.
Mutants (sat = the model finds the bug): a kill that differs inside a quad with a later
implicit sample / quad read / wave op (also behind a divergent if), a kill uniform only on
lane pairs with a later implicit sample, a quad-uniform kill with a later wave op, the return
without `discard_fragment()` (wave- and quad-uniform), helper stores kept, the arm returning
on every lane. Uniform kills are checked as each concrete kill pattern in turn. A mutant that
pins a cross-lane op keeps every other op lane-local, and is re-run with that op localized
(`[localized]`), where it must be unsat: the counterexample comes from the op under test.
Only Z3's unsat proves a property; unknown fails the case.
"""

import sys

from z3 import (
    And, Array, BitVec, BitVecSort, BitVecVal, Bool, BoolVal, Extract, Function, If, Int, Not,
    Or, Select, Solver, Store, sat, unknown, unsat,
)

LANES = 8  # two quads in one wave
REGS = 2
BLOCKS = (2, 2)  # ops in the first and the second block of <rest>
# 4-bit values and two registers: the ops are uninterpreted, so what a property needs is that
# values can differ and flow between registers, which this keeps; 8 bits and three registers
# take the quad property past 20 minutes.
W = 4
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
            c += [self.s[j] >= 0, self.s[j] < 4]  # a lane of the reader's quad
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
    out = values[len(values) - 1]
    for k in reversed(range(len(values) - 1)):
        out = If(i == k, values[k], out)
    return out


def run(p, inputs, kill, undef, form, *, drop_discard=False, helper_stores_kept=False, return_all=False,
        localized=False):
    """Executes <rest> in `form` ("run_on" or "return"). Returns per-lane killed, colour,
    depth and registers, and memory. `localized` (a mutant's control) makes the cross-lane ops
    read their own lane only: an implicit sample with zero derivatives, a quad read and a wave
    op of the lane's own register."""
    regs = [list(inputs[l]) for l in range(LANES)]
    # `returned`: the lane left at its discard (return form); `helper`: discarded, running on.
    never = [BoolVal(False)] * LANES
    if form == "return":
        # `return_all`: the arm returns on every lane, not only on the discarding ones.
        returned = [BoolVal(True)] * LANES if return_all else list(kill)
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
            quad = lane_pick([seen(q + n, p.a[j]) for n in range(4)], p.s[j])
            wave = bv(0)
            for n in range(LANES):
                wave = wave + If(runs[n], reg(regs[n], p.a[j]), bv(0))
            if localized:
                ddx = ddy = bv(0)
                quad = wave = ra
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


def kill_patterns(uniform):
    """The kills to check: one free kill, or each concrete kill that is the same on every
    lane of each `uniform` group (a pair of lanes, a quad, the wave). Splitting the uniform
    cases into concrete kills keeps each query small."""
    if uniform == "none":
        return [None]
    group = {"pair": 2, "quad": 4, "wave": LANES}[uniform]
    groups = LANES // group
    return [[bool(bits >> (l // group) & 1) for l in range(LANES)] for bits in range(1 << groups)]


def counterexample(guard_ops, pattern, no_wave=False, extra=None, **mutant):
    p = Program()
    inputs = [[BitVec(f"in_{l}_{r}", W) for r in range(REGS)] for l in range(LANES)]
    # Which lanes discard and return at the arm (a lane that does not reach the branch has
    # kill false): free, or the concrete `pattern`.
    kill = [Bool(f"kill{l}") for l in range(LANES)] if pattern is None else [BoolVal(k) for k in pattern]
    undef = [[BitVec(f"undef_{j}_{l}", W) for l in range(LANES)] for j in range(p.n)]
    ref = run(p, inputs, kill, undef, "run_on", helper_stores_kept=mutant.get("helper_stores_kept", False),
              localized=mutant.get("localized", False))
    got = run(p, inputs, kill, undef, "return", drop_discard=mutant.get("drop_discard", False),
              return_all=mutant.get("return_all", False), localized=mutant.get("localized", False))
    at = BitVec("addr", W)
    differs = [Select(ref[4], at) != Select(got[4], at)]
    for l in range(LANES):
        differs.append(ref[0][l] != got[0][l])
        same = [ref[1][l] == got[1][l], ref[2][l] == got[2][l]]
        same += [ref[3][l][r] == got[3][l][r] for r in range(REGS)]
        differs.append(And(Not(ref[0][l]), Not(And(same))))
    s = Solver()
    s.add(p.wellformed(), p.lane_local(guard_ops), Or(differs))
    if no_wave:
        s.add(And([p.kind[j] != WAVE for j in range(p.n)]))
    if extra is not None:
        s.add(extra(p))
    return s


def check(guard_ops, uniform="none", **options):
    """sat when some kill of the `uniform` kind gives a counterexample; unsat only when Z3
    proves every kill has none; else unknown, which no case accepts."""
    for pattern in kill_patterns(uniform):
        res = counterexample(guard_ops, pattern, **options).check()
        if res == sat:
            return sat
        if res != unsat:
            return unknown
    return unsat


def main():
    everything = list(range(sum(BLOCKS)))
    nothing = []

    def but(op):
        return [j for j in everything if j != op]

    cases = [
        # (name, guard ops, options, expected)
        # v1 (W12-175), re-proved over two quads: a lane-local <rest> needs nothing of the kill.
        ("v1_lane_local_rest", everything, {}, unsat),
        # v2: any <rest> (implicit samples, derivatives, quad ops) once the kill is the same
        # on every lane of each quad, and no wave op follows.
        ("v2_quad_uniform_kill_no_wave", nothing, {"uniform": "quad", "no_wave": True}, unsat),
        # v2: any <rest>, wave ops too, once the kill is the same on every lane of the wave.
        ("v2_wave_uniform_kill", nothing, {"uniform": "wave"}, unsat),
        # Mutants. The 738 refused programs (W12-175b): a kill that differs inside a quad and
        # a later implicit sample, derivative or quad op.
        # Every other op is lane-local, so the counterexample needs the pinned cross-lane op:
        # each such mutant is re-run with that op localized and must then be unsat.
        ("divergent_kill_implicit", but(0), {"extra": lambda p: p.kind[0] == IMPLICIT}, sat),
        ("divergent_kill_quad", but(0), {"extra": lambda p: p.kind[0] == QUAD}, sat),
        ("divergent_kill_wave", but(0), {"extra": lambda p: p.kind[0] == WAVE}, sat),
        # A derivative only in the second block (after a divergent if of its own).
        ("divergent_kill_implicit_late", but(2),
         {"extra": lambda p: And(p.kind[2] == IMPLICIT, p.kind[0] == PRED)}, sat),
        # Uniform on each horizontal pair is not a quad: ddy reads the other pair.
        ("pair_uniform_kill_implicit", but(0), {"uniform": "pair", "extra": lambda p: p.kind[0] == IMPLICIT}, sat),
        # Quad-uniform is not enough for a wave op: the other quad's lanes leave it.
        ("quad_uniform_kill_wave_op", but(0), {"uniform": "quad", "extra": lambda p: p.kind[0] == WAVE}, sat),
        ("drop_discard", nothing, {"uniform": "wave", "drop_discard": True}, sat),
        ("quad_uniform_drop_discard", nothing, {"uniform": "quad", "no_wave": True, "drop_discard": True}, sat),
        ("helper_stores_kept", nothing, {"uniform": "wave", "helper_stores_kept": True}, sat),
        ("return_on_every_lane", everything, {"return_all": True}, sat),
    ]
    failures = 0
    # The isolated mutants, with their pinned op localized: their sat must come from it.
    controls = [(f"{name}[localized]", guard, {**options, "localized": True}, unsat)
                for name, guard, options, _ in cases if guard and guard != everything]
    for name, guard, options, expected in cases + controls:
        r = check(guard, **options)
        ok = r == expected
        failures += not ok
        kind = "control" if options.get("localized") else "property" if expected == unsat else "mutant"
        print(f"{'PASS' if ok else 'FAIL'} {kind:8} {name}: {r} (want {expected})", flush=True)
    props = sum(1 for c in cases if c[3] == unsat)
    muts = len(cases) - props
    print(f"OK: {props}/{props} properties, {muts}/{muts} mutants killed, "
          f"{len(controls)}/{len(controls)} isolated mutants flip when localized"
          if failures == 0 else f"FAILED: {failures} case(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
