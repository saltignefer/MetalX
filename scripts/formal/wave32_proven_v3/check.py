#!/usr/bin/env python3
"""Z3 proof for `VICTORY_SHADER_WAVE32_PROVEN_V3` (W12-219): what the switch admits beyond
`VICTORY_SHADER_WAVE32_PROVEN_V2` (`scripts/formal/wave32_proven_v2/check.py`) runs a console
wave64 compute program as two host waves of 32 lanes exactly.

The switch relaxes two checks of `crates/victory-shader/src/emit/exact_loop.rs` (`proof`); the
rules are in `emit/exact_loop_v3.rs`:

S1. Shared guarded tails (check 7, `MASKED_SCALAR`). A lane-mask branch's guarded blocks may also
    be entered another way (the console compiler shares one tail between two paths, each with its
    own `s_cbranch_execz`). Check 7 still asks that no scalar set in the blocks is read outside
    them. Model: a path picked by a scalar `P`, each arm `v = A_i(v)` for the lanes on, then
    `if (any lane of E & c) goto tail` under `s_cbranch_execz`; the tail sets `s_t = F(s)` and runs
    `v = G(v, s_t)` for the lanes of `E & c`; EXEC is restored at the join. Proved: every lane ends
    with the same `v` in the wave of 64 and in its half of 32 (UNSAT of a difference).
    No block of the tail may dominate the branch. Model of a cycle through the branch (W12-219b):
    rounds `r`, each `if (any lane of E & c_r) { s_t = F(base); v = G(v, s_t) }` (`G`
    uninterpreted: a lane ends alike when it runs the tail in the same rounds with the same `s_t`). A tail none
    of whose blocks dominates the branch is entered from outside each round: `base` is a value
    set outside it (check 7 refuses a phi outside the tail that reads `s_t`). A tail block that
    dominates the branch carries `s_t` into its next run through its own phi: `base` is the
    last `s_t`. Proved: the rule's case gives every lane the same `v` (UNSAT), and the dominating
    case has a counterexample (SAT), so the rule must refuse it.

S2. Whole-wave selects (check 7). `s_cbranch_vccz/vccnz` on `vcc = exec & m`,
    `m = s_cselect_b64 exec_d (or -1), 0` on the SCC of a scalar (no lane mask), with `exec`
    narrowed from `exec_d`, and an active lane in every wave reaching the branch (the entry EXEC,
    or a dominating `s_cbranch_execz` on that EXEC). Proved: each half with an active lane
    decides the branch as the wave of 64 does (UNSAT), so the scalars the blocks set are the same.
    The skip must test the EXEC the AND reads: one before a further narrowing proves no lane at
    the AND (`SelectPastSkip`: the skip on `t < 48`, the AND on `t < 16`).

S3. Commuting atomics (check 4, `LOOP_ATOMIC`). Every vector atomic of the program is one integer
    `add`/`sub`/`smin`/`umin`/`smax`/`umax`/`and`/`or`/`xor` that returns nothing. Model: one
    address, half A's updates `a1 a2` in the loop and `a3` after it, half B's `b1 b2 b3`; the
    console orders them by rounds (`a1 b1 a2 b2 a3 b3`), the host in any merge of the halves'
    sequences. Proved: the address ends with the same value for every merge (UNSAT).
    No other access may observe the atomics' memory (W12-219b). Model: lanes `a0 a1` (half A) and
    `b0 b1` (half B), each group loading the address (or another resource) at once and then
    updating it lane by lane; the console runs the four lanes as one group, the host the halves'
    two steps in every merge. Proved for what the rule admits (UNSAT): no load, a load through a
    read-only view (no resource in a UAV state), and the monotone pre-check `old = load; if (old <
    new) umax(new)` (`umin` with `>`) whose `old` decides only that. Refused, each with a
    counterexample (SAT): `if (cell < 2) add(cell, 1)`, a load of the address read as data, the
    pre-check whose `old` is read again, and a load through another UAV binding (W12-219c: D3D12
    lets two UAV descriptors name one resource, so the model lets it read the atomics' memory).
    What "decides only that" admits (W12-219c, `guards_only`): lanes `a0 a1 b0 b1`, each with a
    register `r`; rounds of `load` (each lane's `r` = the cell, under the load's EXEC), compare and
    `umax`, then a write of `r` under a narrower EXEC `w` and a read of it. Proved (UNSAT): a plain
    overwrite (also followed by a write in place) read under `w`, and two rounds each loading under
    its compare's EXEC. Refused (SAT): the read under the loop's EXEC (lanes off at `w` keep `old`),
    `v_fmac r, 0, q` and `v_swap r, q` (they keep or move `old` into lanes they run), and a round
    whose load runs under a narrower EXEC than its compare (it compares the last round's `old`).

`--mutations` runs each model with one condition of its rule broken; each must give a
counterexample (SAT). The Rust tests `exact_loop_tests::the_v3_*` run the same patterns and
counterexamples through the console-wave interpreter.

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python scripts/formal/wave32_proven_v3/check.py [--mutations] [--lanes N]
"""
import argparse
import itertools
import sys

import z3

DATA = 8
Data = z3.BitVecSort(DATA)


def lane_bit(mask, lane):
    return z3.Extract(lane, lane, mask) == 1


def half_mask(n, high):
    half = n // 2
    bits = ((1 << half) - 1) << (half if high else 0)
    return z3.BitVecVal(bits, n)


# --- S1: a shared guarded tail -------------------------------------------------------------------

def s1_run(n, lanes, entry, c, path, s_in, v_in, F, G, A1, A2, H, mutant):
    """One wave (the lanes `lanes` of `entry`): returns each lane's final v."""
    exec_ = entry
    v = list(v_in)
    for l in lanes:
        a = z3.If(path, A1(v[l]), A2(v[l]))
        v[l] = z3.If(lane_bit(exec_, l), a, v[l])
    narrowed = exec_ & c  # s_and_saveexec_b64 with the tail's lanes
    takes = z3.Or(*[lane_bit(narrowed, l) for l in lanes])  # s_cbranch_execz not taken
    s_t = F(s_in)
    tail_exec = narrowed if mutant != "unnarrowed" else exec_
    for l in lanes:
        v[l] = z3.If(z3.And(takes, lane_bit(tail_exec, l)), G(v[l], s_t), v[l])
    # the join: EXEC restored
    s_join = z3.If(takes, s_t, s_in)
    if mutant == "leak":
        # `v += s20` past the join
        for l in lanes:
            v[l] = z3.If(lane_bit(entry, l), H(v[l], s_join), v[l])
    if mutant == "leak_phi":
        # a scalar branch on the join's phi of the tail's scalar
        for l in lanes:
            v[l] = z3.If(z3.And(lane_bit(entry, l), s_join == 0), H(v[l], s_in), v[l])
    return v


def check_s1(n, mutant=None):
    entry, c = z3.BitVecs("entry c", n)
    path = z3.Bool("path")
    s_in = z3.BitVec("s_in", DATA)
    v_in = [z3.BitVec(f"v{l}", DATA) for l in range(n)]
    F = z3.Function("F", Data, Data)
    G = z3.Function("G", Data, Data, Data)
    A1 = z3.Function("A1", Data, Data)
    A2 = z3.Function("A2", Data, Data)
    H = z3.Function("H", Data, Data, Data)
    every = list(range(n))
    whole = s1_run(n, every, entry, c, path, s_in, v_in, F, G, A1, A2, H, mutant)
    diffs = []
    for high in (False, True):
        lanes = [l for l in every if (l >= n // 2) == high]
        half = s1_run(n, lanes, entry & half_mask(n, high), c, path, s_in, v_in, F, G, A1, A2, H, mutant)
        diffs += [whole[l] != half[l] for l in lanes]
    solver = z3.Tactic("qfufbv_ackr").solver()
    solver.add(z3.Or(*diffs))
    return solver.check()


def s1_cycle_run(lanes_mask, entry, conds, bases, s0, F, dominates):
    """Rounds through the branch: each `if (any lane of entry & c_r)` runs the tail. Returns
    each round's EXEC in the tail (0 when skipped) and the `s_t` it runs with."""
    s = s0  # the tail's last `s_t` (its own phi when a tail block dominates the branch)
    out = []
    for c, base in zip(conds, bases):
        exec_ = entry & c & lanes_mask
        takes = exec_ != 0
        s_t = F(s if dominates else base)
        out.append((z3.If(takes, exec_, z3.BitVecVal(0, exec_.size())), s_t))
        s = z3.If(takes, s_t, s)
    return out


def s1_cycle(n, dominates, rounds=3):
    """A lane's `v = G(v, s_t)` (`G` uninterpreted) ends alike in the wave of 64 and its half
    exactly when the lane runs the tail in the same rounds with the same `s_t`: a difference is
    a round where the lane is on in one and not the other, or on in both with another `s_t`."""
    entry = z3.BitVec("entry", n)
    conds = [z3.BitVec(f"c{r}", n) for r in range(rounds)]
    bases = [z3.BitVec(f"base{r}", DATA) for r in range(rounds)]
    s0 = z3.BitVec("s0", DATA)
    F = z3.Function("F", Data, Data)
    whole = s1_cycle_run(z3.BitVecVal(-1, n), entry, conds, bases, s0, F, dominates)
    diffs = []
    for high in (False, True):
        hm = half_mask(n, high)
        half = s1_cycle_run(hm, entry, conds, bases, s0, F, dominates)
        for (we, ws), (he, hs) in zip(whole, half):
            diffs.append(we & hm != he)
            diffs.append(z3.And(he != 0, ws != hs))
    solver = z3.Tactic("qfufbv_ackr").solver()
    solver.add(z3.Or(*diffs))
    return solver.check()


def s1_rule(dominates):
    """`exact_loop_v3::dominates_branch`: a shared tail is admitted when no block of it dominates the branch."""
    return not dominates


def check_s1_cycle(n, rule=s1_rule):
    """UNSAT when every case `rule` admits keeps each lane alike."""
    for dominates in (False, True):
        if rule(dominates) and s1_cycle(n, dominates) == z3.sat:
            return z3.sat
    return z3.unsat


# --- S2: a whole-wave select -----------------------------------------------------------------------

def check_s2(n, mutant=None, ones=False):
    exec_d, narrow, lane_mask, further = z3.BitVecs("exec_d narrow lane_mask further", n)
    cond = z3.Bool("cond")
    exec_ = exec_d & narrow  # `exec` made from `exec_d` by narrowing only
    if mutant == "not_narrowed":
        exec_ = narrow  # an EXEC that may hold lanes `exec_d` lacks (restored, widened)
    skipped = exec_  # the EXEC the `s_cbranch_execz` before the branch tests: the AND's
    if mutant == "skip_other_exec":
        exec_ = skipped & further  # narrowed again past the skip (`t < 48`, then `t < 16`)
    picked = z3.BitVecVal(-1, n) if ones else exec_d
    if mutant == "select_lane_mask":
        picked = lane_mask  # `s_cselect_b64 m, s[x:y], 0` of a compare's mask
    zero = z3.BitVecVal(0, n)
    goal = []
    for high in (False, True):
        hm = half_mask(n, high)
        cond64, cond_h = cond, cond
        if mutant == "mask_cond":
            # the SCC of a mask operation: "some lane" of the wave, of the half
            cond64, cond_h = lane_mask != 0, lane_mask & hm != 0
        vcc64 = exec_ & z3.If(cond64, picked, zero)
        vcc_h = exec_ & hm & z3.If(cond_h, picked & hm, zero)
        guarded = skipped & hm != 0  # an active lane in the half (entry EXEC or a skip on EXEC)
        if mutant == "no_guard":
            guarded = z3.BoolVal(True)
        # the half reaches the branch with an active lane and decides otherwise
        goal.append(z3.And(guarded, (vcc64 != 0) != (vcc_h != 0)))
    solver = z3.Solver()
    solver.add(z3.Or(*goal))
    return solver.check()


def check_s2_entry(n, mutant=None):
    """The entry EXEC: every host wave of the dispatch starts with its launched lanes on (one at
    least), and EXEC there is that. The branch is then decided alike."""
    launched = z3.BitVec("launched", n)
    cond = z3.Bool("cond")
    goal = []
    for high in (False, True):
        hm = half_mask(n, high)
        exists = launched & hm != 0  # the host wave exists
        if mutant == "empty_wave":
            exists = z3.BoolVal(True)  # a host wave with no lane would still decide
        vcc64 = launched & z3.If(cond, launched, z3.BitVecVal(0, n))
        vcc_h = vcc64 & hm
        goal.append(z3.And(exists, (vcc64 != 0) != (vcc_h != 0)))
    solver = z3.Solver()
    solver.add(z3.Or(*goal))
    return solver.check()


# --- S3: commuting atomics -------------------------------------------------------------------------

OPS = {
    "add": lambda x, a: x + a,
    "sub": lambda x, a: x - a,
    "umax": lambda x, a: z3.If(z3.UGT(x, a), x, a),
    "umin": lambda x, a: z3.If(z3.ULT(x, a), x, a),
    "smax": lambda x, a: z3.If(x > a, x, a),
    "smin": lambda x, a: z3.If(x < a, x, a),
    "and": lambda x, a: x & a,
    "or": lambda x, a: x | a,
    "xor": lambda x, a: x ^ a,
}


def merges(a, b):
    """Every interleaving of the sequences `a` and `b` keeping each one's order."""
    n = len(a) + len(b)
    for pos in itertools.combinations(range(n), len(a)):
        out, ia, ib = [], 0, 0
        for i in range(n):
            if i in pos:
                out.append(a[ia])
                ia += 1
            else:
                out.append(b[ib])
                ib += 1
        yield out


def check_s3(op, mutant=None):
    x0 = z3.BitVec("x0", DATA)
    A = [("A", i, z3.BitVec(f"a{i}", DATA)) for i in range(3)]
    B = [("B", i, z3.BitVec(f"b{i}", DATA)) for i in range(3)]
    f = OPS[op]

    def apply(seq):
        x = x0
        returned = {}
        for half, i, val in seq:
            g = f
            if mutant == "swap":
                g = lambda _x, a: a  # buffer_atomic_swap
            if mutant == "mixed" and i == 2:
                g = OPS["umax"] if op != "umax" else OPS["add"]  # another op after the loop
            if mutant == "inc":
                g = lambda x, a: z3.If(z3.UGE(x, a), z3.BitVecVal(0, DATA), x + 1)  # atomic_inc wraps at a
            returned[(half, i)] = x
            x = g(x, val)
        return x, returned

    console = [A[0], B[0], A[1], B[1], A[2], B[2]]
    final_c, ret_c = apply(console)
    diffs = []
    for seq in merges(A, B):
        final_h, ret_h = apply(seq)
        diffs.append(final_c != final_h)
        if mutant == "returns":
            # with `glc` each lane reads the old value
            diffs += [ret_c[k] != ret_h[k] for k in ret_c]
    solver = z3.Solver()
    solver.add(z3.Or(*diffs))
    return solver.check()


# what loads the atomics' memory before (or besides) the atomics: `load` "same" (the atomics'
# address), "other" (another resource) or None; `gate` the per-lane condition on `old` before the
# update (None: every lane); `op` the atomics; `use` whether `old` is read as data too
OBSERVERS = {
    "none": dict(load=None, gate=None, op="add", use=False),
    "read-only view": dict(load="other", gate=None, op="add", use=True),
    "another UAV binding (one resource may be both)": dict(load="alias", gate=None, op="add", use=True),
    "monotone umax pre-check": dict(load="same", gate="lt", op="umax", use=False),
    "monotone umin pre-check": dict(load="same", gate="gt", op="umin", use=False),
    "gated add (cell < 2)": dict(load="same", gate="lt2", op="add", use=False),
    "load read as data": dict(load="same", gate=None, op="add", use=True),
    "pre-check whose old is read again": dict(load="same", gate="lt", op="umax", use=True),
    "umax gated by old < 2": dict(load="same", gate="lt2", op="umax", use=False),
}


def s3_rule(o):
    """`exact_loop_v3::commuting_atomics`: no plain access of the atomics' memory but the monotone pre-check."""
    if o["load"] in (None, "other"):
        return True
    return o["load"] == "same" and o["gate"] == {"umax": "lt", "umin": "gt", "smax": "lt", "smin": "gt"}.get(o["op"]) and not o["use"]


def s3_observer(o):
    x0, y0 = z3.BitVecs("x0 y0", DATA)
    lanes = ["a0", "a1", "b0", "b1"]
    new = {l: z3.BitVec(f"new_{l}", DATA) for l in lanes}
    f = OPS[o["op"]]

    def gate(old, l):
        g = o["gate"]
        if g is None:
            return z3.BoolVal(True)
        if g == "lt2":
            return z3.ULT(old, 2)
        return z3.ULT(old, new[l]) if g == "lt" else z3.UGT(old, new[l])

    def run(steps):
        x, olds = x0, {}
        for kind, group in steps:
            if kind == "load":
                for l in group:
                    olds[l] = x if o["load"] in ("same", "alias") else y0
            else:
                for l in group:
                    upd = f(x, 1 if o["op"] == "add" else new[l])
                    x = z3.If(gate(olds.get(l), l), upd, x) if o["gate"] else upd
        seen = [olds[l] for l in lanes] if o["use"] and o["load"] else []
        return x, seen

    def program(group):
        return ([("load", group)] if o["load"] else []) + [("atomic", group)]

    final_c, seen_c = run(program(lanes))
    diffs = []
    for seq in merges(program(lanes[:2]), program(lanes[2:])):
        final_h, seen_h = run(seq)
        diffs.append(final_c != final_h)
        diffs += [a != b for a, b in zip(seen_c, seen_h)]
    solver = z3.Solver()
    solver.add(z3.Or(*diffs))
    return solver.check()


def check_s3_observers(rule=s3_rule):
    """UNSAT when every observer `rule` admits leaves the memory and what lanes read alike."""
    for o in OBSERVERS.values():
        if rule(o) and s3_observer(o) == z3.sat:
            return z3.sat
    return z3.unsat


# the pre-check's `old` past its guard: `write` what is done to `r` under the narrower EXEC `w`
# ("plain" `r = f`, "inplace" `r = f; r += 1`, "fmac" `r += 0 * q`, "swap" `r <-> q`, None), `read`
# the EXEC `r` (`q` for a swap) is read under ("write": `w`; "loop": the loop's), `ld2` the second
# round's load EXEC ("cmp": its compare's, "narrow": narrowed from it; None: one round)
LAUNDER = {
    "plain overwrite read under its EXEC": dict(write="plain", read="write", ld2=None),
    "plain overwrite and a write in place, read under its EXEC": dict(write="inplace", read="write", ld2=None),
    "two rounds, each load under its compare's EXEC": dict(write=None, read=None, ld2="cmp"),
    "plain overwrite read under the loop's EXEC": dict(write="plain", read="loop", ld2=None),
    "write in place after a narrower overwrite, read under the loop's EXEC": dict(write="inplace", read="loop", ld2=None),
    "accumulator v_fmac r, 0, q": dict(write="fmac", read="write", ld2=None),
    "v_swap r, q, then q read": dict(write="swap", read="write", ld2=None),
    "a round loading under a narrower EXEC than its compare": dict(write=None, read=None, ld2="narrow"),
}


def launder_rule(c):
    """`exact_loop_v3::guards_only` and `pre_check`: a plain overwrite (and writes in place after it)
    read only under its EXEC, each load under its compare's EXEC."""
    return c["write"] in (None, "plain", "inplace") and c["read"] in (None, "write") and c["ld2"] in (None, "cmp")


def s3_launder(c):
    lanes = ["a0", "a1", "b0", "b1"]
    cells0 = z3.BitVecs("x0 y0", DATA)
    on = {l: z3.Bool(f"on_{l}") for l in lanes}  # the loop's EXEC: the compares'
    narrow = {l: z3.Bool(f"narrow_{l}") for l in lanes}
    w = {l: z3.And(on[l], z3.Bool(f"w_{l}")) for l in lanes}  # the write's EXEC, narrowed
    stale = {l: z3.BitVec(f"stale_{l}", DATA) for l in lanes}
    q0 = {l: z3.BitVec(f"q_{l}", DATA) for l in lanes}
    f = {l: z3.BitVec(f"f_{l}", DATA) for l in lanes}
    new = [{l: z3.BitVec(f"new{k}_{l}", DATA) for l in lanes} for k in range(2)]
    rounds = 2 if c["ld2"] else 1

    def load_on(k, l):
        return z3.And(on[l], narrow[l]) if k == 1 and c["ld2"] == "narrow" else on[l]

    def run(steps):
        cells, r = list(cells0), dict(stale)
        for kind, k, group in steps:
            for l in group:
                if kind == "load":
                    r[l] = z3.If(load_on(k, l), cells[k], r[l])
                else:
                    gate = z3.And(on[l], z3.ULT(r[l], new[k][l]))
                    cells[k] = z3.If(gate, OPS["umax"](cells[k], new[k][l]), cells[k])
        q = dict(q0)
        for l in lanes:
            if c["write"] in ("plain", "inplace"):
                r[l] = z3.If(w[l], f[l], r[l])
            if c["write"] == "inplace":
                r[l] = z3.If(w[l], r[l] + 1, r[l])
            if c["write"] == "fmac":
                r[l] = z3.If(w[l], r[l] + 0 * q[l], r[l])
            if c["write"] == "swap":
                r[l], q[l] = z3.If(w[l], q[l], r[l]), z3.If(w[l], r[l], q[l])
        seen = []
        if c["read"]:
            for l in lanes:
                val = q[l] if c["write"] == "swap" else r[l]
                seen.append(z3.If(w[l] if c["read"] == "write" else on[l], val, 0))
        return cells[:rounds], seen

    def program(group):
        return [step for k in range(rounds) for step in (("load", k, group), ("atomic", k, group))]

    final_c, seen_c = run(program(lanes))
    diffs = []
    for seq in merges(program(lanes[:2]), program(lanes[2:])):
        final_h, seen_h = run(seq)
        diffs += [a != b for a, b in zip(final_c, final_h)]
        diffs += [a != b for a, b in zip(seen_c, seen_h)]
    solver = z3.Solver()
    solver.add(z3.Or(*diffs))
    return solver.check()


def check_s3_launder(rule=launder_rule):
    """UNSAT when every case `rule` admits leaves the cells and what lanes read alike."""
    for c in LAUNDER.values():
        if rule(c) and s3_launder(c) == z3.sat:
            return z3.sat
    return z3.unsat


def check_s3_float(mutant="fadd"):
    """A float add (not associative) as the mutant of the integer list."""
    fp = z3.Float32()
    rm = z3.RNE()
    x0 = z3.FP("x0", fp)
    A = [z3.FP(f"a{i}", fp) for i in range(2)]
    B = [z3.FP(f"b{i}", fp) for i in range(2)]

    def run(seq):
        x = x0
        for v in seq:
            x = z3.fpAdd(rm, x, v)
        return x

    console = run([A[0], B[0], A[1], B[1]])
    host = run([A[0], A[1], B[0], B[1]])
    solver = z3.Solver()
    vals = [x0, *A, *B]
    solver.add(*[z3.Not(z3.fpIsNaN(v)) for v in vals], *[z3.Not(z3.fpIsInf(v)) for v in vals])
    solver.add(z3.Not(z3.fpEQ(console, host)))
    return solver.check()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--mutations", action="store_true", help="also check that each broken rule gives a counterexample")
    ap.add_argument("--lanes", type=int, default=64, help="lanes of a console wave (halves of lanes/2)")
    args = ap.parse_args()
    n = args.lanes
    ok = True
    print(f"lanes {n} (halves of {n // 2}), data {DATA} bits")
    proofs = [
        ("S1 shared guarded tail: each lane ends alike in the wave of 64 and its half", lambda: check_s1(n)),
        ("S1 shared tail on a cycle through the branch, no tail block dominating it: each lane ends alike", lambda: check_s1_cycle(n)),
        ("S2 whole-wave select (cselect exec_d, 0): each half with a lane decides as the wave", lambda: check_s2(n)),
        ("S2 whole-wave select (cselect -1, 0): each half with a lane decides as the wave", lambda: check_s2(n, ones=True)),
        ("S2 at the entry EXEC: every host wave has a lane, decides as the wave", lambda: check_s2_entry(n)),
    ] + [(f"S3 commuting atomic {op}: every merge of the halves ends as the console's order", (lambda op=op: check_s3(op))) for op in OPS]
    proofs += [
        (f"S3 observer '{k}': every merge ends and reads as the console's", (lambda o=o: s3_observer(o)))
        for k, o in OBSERVERS.items()
        if s3_rule(o)
    ]
    proofs += [
        (f"S3 pre-check '{k}': every merge ends and reads as the console's", (lambda c=c: s3_launder(c)))
        for k, c in LAUNDER.items()
        if launder_rule(c)
    ]
    # the cases the rules refuse, each with a counterexample (the refusal is needed)
    needed = [
        ("S1 a tail block dominating the branch carries its scalar round the cycle", lambda: s1_cycle(n, True)),
    ] + [(f"S3 observer '{k}' sees the halves' order", (lambda o=o: s3_observer(o))) for k, o in OBSERVERS.items() if not s3_rule(o)]
    needed += [(f"S3 pre-check '{k}' sees the halves' order", (lambda c=c: s3_launder(c))) for k, c in LAUNDER.items() if not launder_rule(c)]
    for name, run in proofs:
        r = run()
        good = r == z3.unsat
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: {r}")
    for name, run in needed:
        r = run()
        good = r == z3.sat
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} refused: {name}: {r}")
    if args.mutations:
        mutants = [
            ("S1 leak", "the tail's scalar read past the join", lambda: check_s1(n, "leak")),
            ("S1 leak_phi", "a scalar branch on the join's phi of the tail's scalar", lambda: check_s1(n, "leak_phi")),
            ("S1 unnarrowed", "the tail's vector work not under the narrowed EXEC (the standing assumption)", lambda: check_s1(n, "unnarrowed")),
            ("S2 no_guard", "no active lane guaranteed in the half (no skip on EXEC, not the entry)", lambda: check_s2(n, "no_guard")),
            ("S2 mask_cond", "the select on the SCC of a lane mask", lambda: check_s2(n, "mask_cond")),
            ("S2 not_narrowed", "EXEC at the AND not narrowed from the select's EXEC", lambda: check_s2(n, "not_narrowed")),
            ("S2 select_lane_mask", "the select picks a compare's mask, not EXEC or -1", lambda: check_s2(n, "select_lane_mask")),
            ("S2 empty_wave", "the entry rule without a lane in every host wave", lambda: check_s2_entry(n, "empty_wave")),
            ("S2 skip_other_exec", "the skip tests an EXEC the AND's is narrowed from again", lambda: check_s2(n, "skip_other_exec")),
            ("S1 no_dominator_check", "a shared tail admitted though a block of it dominates the branch", lambda: check_s1_cycle(n, lambda d: True)),
            ("S3 no_observer_check", "plain loads of the atomics' memory admitted", lambda: check_s3_observers(lambda o: True)),
            ("S3 aliased_binding", "a load through another UAV binding admitted as other memory", lambda: check_s3_observers(lambda o: o["load"] != "same" or s3_rule(o))),
            ("S3 launder_exec", "a value a narrower write left read under another EXEC", lambda: check_s3_launder(lambda c: launder_rule(dict(c, read="write")))),
            ("S3 launder_accumulator", "an accumulator or swap taken as a plain overwrite", lambda: check_s3_launder(lambda c: launder_rule(dict(c, write="plain") if c["write"] else c))),
            ("S3 launder_load_exec", "a load under a narrower EXEC than its compare", lambda: check_s3_launder(lambda c: launder_rule(dict(c, ld2="cmp") if c["ld2"] else c))),
            ("S3 observer_use", "the pre-check admitted though its old value is read again", lambda: check_s3_observers(lambda o: s3_rule(o) or o["load"] == "same" and (o["op"] in ("umax", "umin")))),
            ("S3 observer_gate", "the pre-check admitted with any compare", lambda: check_s3_observers(lambda o: s3_rule(o) or o["load"] == "same" and (o["op"] in ("umax", "umin") and not o["use"]))),
            ("S3 observer_op", "the pre-check admitted before any commuting operation", lambda: check_s3_observers(lambda o: s3_rule(o) or o["load"] == "same" and (o["gate"] is not None and not o["use"]))),
            ("S3 swap", "buffer_atomic_swap does not commute", lambda: check_s3("add", "swap")),
            ("S3 mixed", "another operation after the loop", lambda: check_s3("add", "mixed")),
            ("S3 returns", "the atomic returns the old value (glc)", lambda: check_s3("add", "returns")),
            ("S3 inc", "atomic_inc wraps at the operand: does not commute", lambda: check_s3("add", "inc")),
            ("S3 fadd", "a float add: not associative", check_s3_float),
        ]
        killed = 0
        for name, what, run in mutants:
            r = run()
            dead = r == z3.sat
            killed += dead
            ok &= dead
            print(f"{'KILLED' if dead else 'SURVIVED'} {name} ({what}): {r}")
        print(f"{killed}/{len(mutants)} mutants killed")
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
