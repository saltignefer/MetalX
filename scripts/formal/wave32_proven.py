#!/usr/bin/env python3
"""Z3 proof for `VICTORY_SHADER_WAVE32_PROVEN` (W12-155): a console wave of 64 lanes run as two
host waves of 32 is exact for the programs `exact_loop::proof` admits with the switch.

The switch extends the exact loop-exit form (`emit/exact_loop.rs`) in one place: inside a loop
with wave-wide exits it admits a register-index waterfall
(`emit/first_lane.rs::index_waterfalls_of`), the console compiler's form of `v[idx]` for a
lane-dependent `idx`:

    loop: v_readfirstlane_b32 s, v_idx      ; an index one lane left holds
          v_cmp_eq_u32 c, s, v_idx          ; the lanes holding it
          s_and_saveexec_b64 m, c           ; run just those
          s_mov_b32 m0, s
          <lane-local VALU, m0-relative>    ; v_movrels/v_movreld ...
          s_xor_b64 exec, exec, m           ; drop them
          s_cbranch_execnz loop

The analyzer's predicate (index_waterfalls_of, then exact_loop's checks 1-7 for the rest):
  W1  the block is exactly that shape (read, eq compare of `s` and the read VGPR, saveexec of
      that compare, xor of EXEC with the saved mask, execnz back to itself);
  W2  the body is `s_mov_b32 m0, s`, `s_nop`/`s_waitcnt`, and VALU ops writing only VGPRs,
      reading no VCC/EXEC/M0 operand, with no DPP/SDWA, lane, mbcnt, permlane, interp or cmp;
  W3  `s`, each `m0`, the compare and the saved mask are read only inside the block.

Models (N lanes, N = 64; halves 0..31 and 32..63; per-lane register rows as Z3 arrays, the
lane-local body as an uninterpreted function of m0 and the lane's own registers):
  A. the waterfall: for every EXEC, index vector and register file, the wave of 64 and its two
     halves (each run on its own lanes) end with the same registers in every lane, equal to the
     closed form `row[idx] = F(idx, x, row[idx])` (round order does not matter), and both
     terminate within K rounds (K = the number of index values).
  B. the loop with wave-wide exits around it (exact_loop checks 1, 3, 4, 6): per-lane trip
     counts; the wave goes round while some lane of its 64 (each half: of its 32) is left. With
     the lanes past their exit inactive and nothing but lane-local work, both forms end equal.
Each model is also run with each W/L condition broken (the mutants below); every mutant must
give a counterexample (SAT), and the true model must be UNSAT.

Run: ~/formal-venv/bin/python scripts/formal/wave32_proven.py [lanes]
"""
import sys

import z3

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
HALF = N // 2
IDX_BITS = 2  # K = 4 index values
K = 1 << IDX_BITS
DATA = 8  # register width: the argument is width-independent (F is uninterpreted)

Idx = z3.BitVecSort(IDX_BITS)
Data = z3.BitVecSort(DATA)
Row = z3.ArraySort(Idx, Data)
F = z3.Function("F", Idx, Data, Data, Data)  # the body: F(m0, x, row[m0])


def bit(mask, lane):
    return z3.Extract(lane, lane, mask) == 1


def first_index(active, idx, lanes):
    """`v_readfirstlane_b32`: the index of the lowest active lane (0 with none)."""
    out = z3.BitVecVal(0, IDX_BITS)
    for lane in reversed(lanes):
        out = z3.If(bit(active, lane), idx[lane], out)
    return out


def waterfall(entry, idx, x, rows, lanes, mutant=None):
    """Runs the waterfall on `lanes` (a wave: all 64, or one half) from EXEC `entry`.

    Returns (rows, left, last_s, rounds, pop): the registers, the lanes left after K rounds,
    the last index read, the number of rounds taken and the popcount the first round saw."""
    rows = list(rows)
    active = entry
    last_s = z3.BitVecVal(0, IDX_BITS)
    rounds = z3.BitVecVal(0, 8)
    order = z3.BitVecVal(0, 8)
    pop = z3.Sum([z3.If(bit(entry, l), z3.BitVecVal(1, 8), z3.BitVecVal(0, 8)) for l in lanes])
    for _ in range(K + (1 if mutant == "no_drop" else 0)):
        live = active != 0
        s = first_index(active, idx, lanes)
        taken = []
        for lane in range(N):
            if lane not in lanes:
                taken.append(z3.BoolVal(False))
                continue
            same = idx[lane] == s
            if mutant == "no_compare":
                same = z3.BoolVal(True)  # every active lane runs with the first lane's m0
            taken.append(z3.And(bit(active, lane), same))
        for lane in lanes:
            m0 = s
            row = rows[lane]
            own = x[lane]
            if mutant == "cross_half":
                own = x[lane ^ HALF]  # the body reads the other half's lane (ds_bpermute, readlane)
            if mutant == "host_lane":
                own = z3.BitVecVal(lane % HALF if lanes != list(range(N)) else lane, DATA)
            if mutant == "ballot_count":
                own = z3.Extract(DATA - 1, 0, pop)  # a mask's popcount read as data
            new = z3.Store(row, m0, F(m0, own, z3.Select(row, m0)))
            rows[lane] = z3.If(taken[lane], new, row)
        mask = z3.Concat(*[z3.If(t, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for t in reversed(taken)])
        if mutant == "no_drop":
            mask = z3.BitVecVal(0, N)  # the retry keeps every lane: never ends
        last_s = z3.If(live, s, last_s)
        rounds = z3.If(live, rounds + 1, rounds)
        order = z3.If(live, order * 3 + z3.ZeroExt(8 - IDX_BITS, s), order)
        active = active & ~mask
    return rows, active, last_s, rounds, order


def lanes_mask(lanes):
    m = 0
    for lane in lanes:
        m |= 1 << lane
    return z3.BitVecVal(m, N)


def check_waterfall(mutant=None):
    entry = z3.BitVec("exec", N)
    idx = [z3.BitVec(f"idx{l}", IDX_BITS) for l in range(N)]
    x = [z3.BitVec(f"x{l}", DATA) for l in range(N)]
    rows = [z3.Array(f"row{l}", Idx, Data) for l in range(N)]
    every = list(range(N))
    lo, hi = list(range(HALF)), list(range(HALF, N))
    whole, left, s64, r64, o64 = waterfall(entry, idx, x, rows, every, mutant)
    low, left_lo, s_lo, r_lo, o_lo = waterfall(entry & lanes_mask(lo), idx, x, rows, lo, mutant)
    high, left_hi, s_hi, r_hi, o_hi = waterfall(entry & lanes_mask(hi), idx, x, rows, hi, mutant)
    halves = low[:HALF] + high[HALF:]
    differs = [z3.Not(whole[l] == halves[l]) for l in every]
    closed = []
    for l in every:
        want = z3.If(bit(entry, l), z3.Store(rows[l], idx[l], F(idx[l], x[l], z3.Select(rows[l], idx[l]))), rows[l])
        closed.append(z3.Not(whole[l] == want))
    goal = [z3.Or(*differs), z3.Or(*closed), left != 0, left_lo != 0, left_hi != 0]
    if mutant == "leak_index":
        # W3 broken: `s` read after the waterfall (`v9 += s20`)
        goal.append(z3.And(s64 != s_lo, entry & lanes_mask(lo) != 0))
        goal.append(z3.And(s64 != s_hi, entry & lanes_mask(hi) != 0))
    if mutant == "leak_rounds":
        # W3 broken: a scalar counting the rounds read after it
        goal.append(r64 != r_lo + r_hi)
        goal.append(z3.And(r64 != r_lo, entry & lanes_mask(lo) != 0))
    if mutant == "leak_order":
        # a non-commutative scalar fold over the rounds (s = 3 s + idx) read after it
        goal.append(z3.And(o64 != o_hi, entry & lanes_mask(lo) == 0))
        goal.append(z3.And(o64 != o_lo, entry & lanes_mask(lo) != 0, entry & lanes_mask(hi) != 0))
    solver = z3.Solver()
    solver.add(z3.Or(*goal))
    return solver.check()


def loop(entry, trips, x, lanes, rounds_max, mutant=None):
    """exact_loop's loop: lane `l` goes round `trips[l]` times (its exit by a compare into the
    loop mask); the wave goes round while some lane of `lanes` is left (SCC of the mask)."""
    vals = list(x)
    mask = entry
    counter = z3.BitVecVal(0, 8)
    barriers = z3.BitVecVal(0, 8)
    for r in range(rounds_max):
        some = mask != 0
        for lane in lanes:
            on = bit(mask, lane)
            if mutant == "revive":
                on = bit(entry, lane)  # a mask saved before the loop: dead lanes run again
            body = vals[lane] + z3.BitVecVal(r + 1, DATA)
            if mutant == "mask_count":
                # check 5 broken: the loop mask's bit count read as data (`s_bcnt1_i32_b64`)
                count = z3.Sum([z3.If(bit(mask, l), z3.BitVecVal(1, DATA), z3.BitVecVal(0, DATA)) for l in lanes])
                body = vals[lane] + count
            vals[lane] = z3.If(z3.And(some, on), body, vals[lane])
        leave = z3.Concat(*[
            z3.If(z3.And(bit(mask, l), trips[l] == r + 1), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            if l in lanes else z3.BitVecVal(0, 1)
            for l in reversed(range(N))
        ])
        counter = z3.If(some, counter + 1, counter)
        barriers = z3.If(some, barriers + 1, barriers)
        mask = mask & ~leave
    return vals, counter, barriers


def check_loop(mutant=None, rounds_max=4):
    entry = z3.BitVec("exec", N)
    trips = [z3.BitVec(f"t{l}", 3) for l in range(N)]
    x = [z3.BitVec(f"x{l}", DATA) for l in range(N)]
    pre = [z3.And(z3.UGE(t, 1), z3.ULE(t, rounds_max)) for t in trips]
    every = list(range(N))
    lo, hi = list(range(HALF)), list(range(HALF, N))
    whole, c64, b64 = loop(entry, trips, x, every, rounds_max, mutant)
    low, c_lo, b_lo = loop(entry & lanes_mask(lo), trips, x, lo, rounds_max, mutant)
    high, c_hi, b_hi = loop(entry & lanes_mask(hi), trips, x, hi, rounds_max, mutant)
    goal = [z3.Or(*[whole[l] != (low[l] if l < HALF else high[l]) for l in every])]
    if mutant == "counter_after":
        # check 6 broken: the round counter read past the loop (`v3 = s55`)
        goal.append(z3.And(c64 != c_lo, entry & lanes_mask(lo) != 0))
    if mutant == "barrier":
        # check 4 broken: a group barrier per round; the halves must meet it alike or hang
        goal.append(b_lo != b_hi)
    solver = z3.Solver()
    solver.add(*pre)
    solver.add(z3.Or(*goal))
    return solver.check()


def main():
    ok = True
    print(f"lanes {N} (halves of {HALF}), index values {K}, data {DATA} bits")
    for name, run in [
        ("A waterfall: wave64 == two wave32 halves == closed form; ends in K rounds", lambda: check_waterfall()),
        ("B wave-wide exit loop: wave64 == two wave32 halves", lambda: check_loop()),
    ]:
        r = run()
        good = r == z3.unsat
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: {r}")
    mutants = [
        ("waterfall", "leak_index", "W3: the waterfall's index read after it"),
        ("waterfall", "leak_rounds", "W3: a round count read after it"),
        ("waterfall", "leak_order", "non-commutative scalar fold over the rounds read after it"),
        ("waterfall", "no_compare", "W1: no eq compare (lanes run with another lane's m0)"),
        ("waterfall", "no_drop", "W1: the retry does not drop the lanes done"),
        ("waterfall", "cross_half", "W2: the body reads the other half's lane"),
        ("waterfall", "host_lane", "lane id as the host's 0..31, not the console's 0..63"),
        ("waterfall", "ballot_count", "W2: a mask's bit count read as data"),
        ("loop", "revive", "check 3: dead lanes run again"),
        ("loop", "mask_count", "check 5: the loop mask's bit count read as data"),
        ("loop", "counter_after", "check 6: the round counter read after the loop"),
        ("loop", "barrier", "check 4: a group barrier in the loop"),
    ]
    killed = 0
    for model, mutant, what in mutants:
        r = check_waterfall(mutant) if model == "waterfall" else check_loop(mutant)
        dead = r == z3.sat
        killed += dead
        ok &= dead
        print(f"{'KILLED' if dead else 'SURVIVED'} {model}/{mutant} ({what}): {r}")
    print(f"{killed}/{len(mutants)} mutants killed")
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
