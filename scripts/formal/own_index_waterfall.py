#!/usr/bin/env python3
"""Z3 proof for `VICTORY_SHADER_OWN_INDEX_WATERFALL` (`emit/own_index_waterfall.rs`): a
register-index waterfall run once, each lane with its own index, ends with the registers the
waterfall gives every lane.

The console compiler's form of `v[idx]` for a lane-dependent `idx`
(`emit/lower/first_lane.rs::index_waterfalls_of`):

    loop: v_readfirstlane_b32 s, v_idx      ; an index one lane left holds
          v_cmp_eq_u32 c, s, v_idx          ; the lanes holding it
          s_and_saveexec_b64 m, c           ; run just those
          s_mov_b32 m0, s
          <lane-local VALU, m0-relative>    ; v_movrels/v_movreld, VALU reading `s`
          s_xor_b64 exec, exec, m           ; drop them
          s_cbranch_execnz loop

The recognizer's conditions:
  W1  that shape exactly (read, eq compare of `s` and the read VGPR, saveexec of it, xor of EXEC
      with the saved mask, execnz back to the block);
  W2  the body: `s_mov_b32 m0, s`, `s_nop`/`s_waitcnt`, VALU writing only VGPRs, with no
      VCC/EXEC/M0 operand, DPP, SDWA, lane, mbcnt, permlane, interp or cmp (it may read `s`);
  W3  `s`, each `m0`, the compare and the saved mask are read only inside the block.

The switch lowers the read `s` to the lane's own `v_idx`. Then the compare holds in every active
lane, every lane runs the body in the first round and leaves (the own form).

Model: a SIMD-group of N lanes, an arbitrary EXEC, index vector and register file (rows as Z3
arrays). The body is two steps, both uninterpreted functions of the lane's own state: a
movrels read `t = row[m0]`, then a movreld write `row[m0] = F(m0, s, x, t)`, plus a VGPR
`out = G(m0, s, x, t)` (VALU reading `s`). Checked UNSAT (no counterexample):
  A. own form == waterfall, in every lane's row and `out`, for every EXEC/index/register file;
  B. own form == the closed form `row[idx] = F(idx, idx, x, row[idx])` (what the console ends
     with whatever the wave size), and the waterfall ends in at most K rounds (K index values),
     so the translator's loop guards (`0x1000` a loop, `0x4000` in all) cannot fire on it.
Each mutant breaks one condition or the lowering; each must give a counterexample (SAT).

Run: ~/formal-venv/bin/python scripts/formal/own_index_waterfall.py [lanes]
"""
import sys

import z3

N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
IDX_BITS = 2  # K = 4 index values (the argument is independent of K: F, G uninterpreted)
K = 1 << IDX_BITS
DATA = 8

Idx = z3.BitVecSort(IDX_BITS)
Data = z3.BitVecSort(DATA)
Row = z3.ArraySort(Idx, Data)
F = z3.Function("F", Idx, Idx, Data, Data, Data)  # the movreld value: F(m0, s, x, row[m0])
G = z3.Function("G", Idx, Idx, Data, Data, Data)  # a VGPR the body writes: G(m0, s, x, row[m0])


def bit(mask, lane):
    return z3.Extract(lane, lane, mask) == 1


def first_index(active, idx):
    """`v_readfirstlane_b32` of `v_idx`: the lowest active lane's (0 with none)."""
    out = z3.BitVecVal(0, IDX_BITS)
    for lane in reversed(range(N)):
        out = z3.If(bit(active, lane), idx[lane], out)
    return out


def body(lane, m0, s, x, rows, outs, mutant):
    row = rows[lane]
    own = x[lane]
    t = z3.Select(row, m0)
    if mutant == "cross_lane":
        t = z3.Select(rows[(lane + 1) % N], m0)  # W2 broken: another lane's register (readlane, DPP)
    return z3.Store(row, m0, F(m0, s, own, t)), G(m0, s, own, t)


def waterfall(entry, idx, x, rows, outs, mutant=None):
    rows, outs = list(rows), list(outs)
    active = entry
    last_s = z3.BitVecVal(0, IDX_BITS)
    rounds = z3.BitVecVal(0, 8)
    for _ in range(K):
        live = active != 0
        s = first_index(active, idx)
        pop = z3.Sum([z3.If(bit(active, l), z3.BitVecVal(1, DATA), z3.BitVecVal(0, DATA)) for l in range(N)])
        taken = [z3.And(bit(active, l), idx[l] == s) for l in range(N)]
        new = [body(l, s, s, x, rows, outs, mutant) for l in range(N)]
        for l in range(N):
            row, out = new[l]
            if mutant == "exec_count":
                out = out + pop  # W2 broken: a mask's bit count read as data
            rows[l] = z3.If(taken[l], row, rows[l])
            outs[l] = z3.If(taken[l], out, outs[l])
        mask = z3.Concat(*[z3.If(t, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for t in reversed(taken)])
        last_s = z3.If(live, s, last_s)
        rounds = z3.If(live, rounds + 1, rounds)
        active = active & ~mask
    return rows, outs, active, last_s, rounds


def own_form(entry, idx, x, rows, outs, mutant=None):
    """The switch: `s` is each lane's own `v_idx`; one round, every active lane in it."""
    rows, outs = list(rows), list(outs)
    pop = z3.Sum([z3.If(bit(entry, l), z3.BitVecVal(1, DATA), z3.BitVecVal(0, DATA)) for l in range(N)])
    s_of = list(idx)
    if mutant == "neighbour_index":
        s_of = [idx[(l + 1) % N] for l in range(N)]  # the lowering takes another lane's index
    if mutant == "first_lane_index":
        s_of = [first_index(entry, idx)] * N  # one round of the waterfall only (no retry)
    new = [body(l, s_of[l], s_of[l], x, rows, outs, mutant) for l in range(N)]
    for l in range(N):
        taken = bit(entry, l)
        if mutant in ("neighbour_index", "first_lane_index"):
            taken = z3.And(taken, idx[l] == s_of[l])  # the compare kept: lanes not served keep theirs
        row, out = new[l]
        if mutant == "exec_count":
            out = out + pop
        rows[l] = z3.If(taken, row, rows[l])
        outs[l] = z3.If(taken, out, outs[l])
    return rows, outs, s_of[0]


def check(mutant=None):
    entry = z3.BitVec("exec", N)
    idx = [z3.BitVec(f"idx{l}", IDX_BITS) for l in range(N)]
    x = [z3.BitVec(f"x{l}", DATA) for l in range(N)]
    rows = [z3.Array(f"row{l}", Idx, Data) for l in range(N)]
    outs = [z3.BitVec(f"out{l}", DATA) for l in range(N)]
    w_rows, w_outs, left, w_s, rounds = waterfall(entry, idx, x, rows, outs, mutant)
    o_rows, o_outs, o_s = own_form(entry, idx, x, rows, outs, mutant)
    goal = [z3.Or(*[z3.Or(w_rows[l] != o_rows[l], w_outs[l] != o_outs[l]) for l in range(N)])]
    closed = []
    for l in range(N):
        t = z3.Select(rows[l], idx[l])
        want_row = z3.If(bit(entry, l), z3.Store(rows[l], idx[l], F(idx[l], idx[l], x[l], t)), rows[l])
        want_out = z3.If(bit(entry, l), G(idx[l], idx[l], x[l], t), outs[l])
        closed.append(z3.Or(o_rows[l] != want_row, o_outs[l] != want_out))
    goal.append(z3.Or(*closed))
    goal.append(left != 0)  # the waterfall leaves no lane after K rounds
    goal.append(z3.UGT(rounds, K))
    if mutant == "leak_index":
        goal.append(w_s != o_s)  # W3 broken: `s` read after the loop
    if mutant == "leak_rounds":
        goal.append(rounds != 1)  # W3 broken: a scalar counting the rounds read after it
    solver = z3.Solver()
    solver.add(z3.Or(*goal))
    return solver.check()


def main():
    print(f"lanes {N}, index values {K}, data {DATA} bits")
    r = check()
    ok = r == z3.unsat
    print(f"{'PASS' if ok else 'FAIL'} own form == waterfall == closed form; waterfall ends in <= K rounds: {r}")
    mutants = [
        ("leak_index", "W3: the waterfall's `s` read after it"),
        ("leak_rounds", "W3: a round count read after it"),
        ("cross_lane", "W2: the body reads another lane's register"),
        ("exec_count", "W2: the round's EXEC bit count read as data"),
        ("neighbour_index", "lowering: `s` as another lane's index"),
        ("first_lane_index", "lowering: one round with the first lane's index, no retry"),
    ]
    killed = 0
    for mutant, what in mutants:
        r = check(mutant)
        dead = r == z3.sat
        killed += dead
        ok &= dead
        print(f"{'KILLED' if dead else 'SURVIVED'} {mutant} ({what}): {r}")
    print(f"{killed}/{len(mutants)} mutants killed")
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
