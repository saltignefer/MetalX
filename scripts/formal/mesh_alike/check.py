#!/usr/bin/env python3
"""Z3 model of VICTORY_SHADER_MESH_ALIKE (W12-199, emit/lower/mesh_alike.rs).

A wave64 mesh program on host waves of 32: console lane i is host thread i, and console
wave w is host halves 2w (lanes 0..31) and 2w + 1 (lanes 32..63). A run-once
`v_readfirstlane_b32` of a VGPR reads, on the console, the first lane of the wave's EXEC.
Without the switch both halves exchange what their own first lane holds through LDS (two
group barriers) and take the lower half's unless it has no lane in EXEC. With the switch an
unguarded read of a value `reads` names takes each half's own first lane.

`reads` keeps a `lane_uniform` value (written by an instruction every arriving lane runs,
lane by lane, from scalars, constants and such values) unless it is made of a scalar a half
makes alone. The model takes each scalar as a pair (lower half's, upper half's) and proves
which instructions keep the pair equal.

Properties (each must be unsat as a counterexample query):
  Read:     a value every lane that wrote it holds alike, read by an unguarded first-lane
            read in a block its write dominates: each half's first lane in EXEC holds what
            the console's first lane in EXEC holds.
  Any:      "does a lane of EXEC hold mask m" (the SCC of s_and_b64 and friends), with m's
            bit the same in every lane (`even`: of agreeing SCCs and compares of alike
            values) in a block every lane runs: both halves answer alike.
  Join:     a phi past a branch on an SCC both halves hold alike: both halves take the
            same path, so they join the same arguments.
  Load:     a load from an agreeing address in a program that writes no memory: both
            halves read the same word, whatever order the halves run in.
  Chain:    an instruction of agreeing operands (a pure function) writes agreeing values.
  LaneJoin: a scalar joined past a branch both halves take alike agrees. Each host thread
            holds its own copy of a scalar, so past a lane branch thread 0 and thread 32 can
            join different arguments (`lane_joins`).
  Select:   v_cndmask by a lane mask (a compare's, or a copy of the EXEC it narrowed) whose
            bit tests only agreeing values: each half's first lane selects what the console's
            does (`tainted` over the mask's atoms).

Mutations (each must make some property sat):
  guarded       an unguarded read is not required: the reading lanes need not have written
                the value (a guarded write, or a read under its own guard).
  uneven_mask   Any without the mask's bit being the same in every lane.
  partial_block Any in a block not every lane runs: a half can have no lane in EXEC.
  split_join    Join past a branch on a half's own SCC.
  stores        Load in a program that writes memory: one half's store lands between.
  readlane      v_readlane_b32 (the host half's own lane n) taken as agreeing.
  bcnt          s_bcnt1 of EXEC taken as agreeing: a trailing half of 16 lanes counts 16.
  per_half_scc  Chain with an operand made by a non-exchanged first-lane read.
  lane_join     LaneJoin past a lane branch (`v_cmp_eq_u32 vcc, 0, v0` -> `s4 = 1`, else 0).
  exec_copy     Select by a copy of EXEC narrowed by a compare with a half's own scalar.
"""
import sys

import z3

LANES = 64
HALF = 32


def first(mask, n):
    """Index of the lowest set bit of an n-bit mask (n when none)."""
    r = z3.BitVecVal(n, 8)
    for i in reversed(range(n)):
        r = z3.If(z3.Extract(i, i, mask) == 1, z3.BitVecVal(i, 8), r)
    return r


def pick(x, idx):
    """x[idx] for a list of 32-bit lane values and an 8-bit index."""
    r = x[0]
    for i in range(1, len(x)):
        r = z3.If(idx == i, x[i], r)
    return r


def halves(mask):
    return z3.Extract(HALF - 1, 0, mask), z3.Extract(LANES - 1, HALF, mask)


def read(mut):
    """Read: each executing half's first lane holds the console's first lane's value."""
    s = z3.Solver()
    exec_ = z3.BitVec("exec", LANES)
    holders = z3.BitVec("holders", LANES)
    c = z3.BitVec("c", 32)
    x = [z3.BitVec(f"x{i}", 32) for i in range(LANES)]
    for i in range(LANES):
        s.add(z3.Implies(z3.Extract(i, i, holders) == 1, x[i] == c))
    if mut != "guarded":
        # unguarded, dominated by an unguarded write: every lane here wrote it
        s.add(exec_ & ~holders == 0)
    s.add(exec_ != 0)
    console = pick(x, first(exec_, LANES))
    lo, hi = halves(exec_)
    lo_read = pick(x[:HALF], first(lo, HALF))
    hi_read = pick(x[HALF:], first(hi, HALF))
    s.add(z3.Or(z3.And(lo != 0, lo_read != console), z3.And(hi != 0, hi_read != console)))
    return s


def any_lane(mut):
    """Any: both halves answer "is a lane of EXEC in m" alike."""
    s = z3.Solver()
    exec_ = z3.BitVec("exec", LANES)
    m = z3.BitVec("m", LANES)
    threads = z3.BitVec("threads", 8)  # lanes of the console wave the group has
    s.add(z3.UGT(threads, HALF), z3.ULE(threads, LANES))
    present = z3.BitVec("present", LANES)
    for i in range(LANES):
        s.add(z3.Extract(i, i, present) == z3.If(z3.ULT(z3.BitVecVal(i, 8), threads), z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)))
    if mut != "partial_block":
        s.add(exec_ == present)  # a block every lane runs
    else:
        s.add(exec_ & ~present == 0)
    if mut != "uneven_mask":
        bit = z3.Bool("bit")  # the same in every lane
        s.add(m == z3.If(bit, z3.BitVecVal(-1, LANES), z3.BitVecVal(0, LANES)))
    lo, hi = halves(exec_ & m)
    s.add((lo != 0) != (hi != 0))
    return s


def join(mut):
    """Join: a phi past a branch on SCC joins the same argument in both halves."""
    s = z3.Solver()
    scc_lo, scc_hi = z3.Bools("scc_lo scc_hi")
    a, b = z3.BitVecs("a b", 32)  # agreeing arguments (constants, say)
    if mut != "split_join":
        s.add(scc_lo == scc_hi)
    s.add(z3.If(scc_lo, a, b) != z3.If(scc_hi, a, b))
    return s


def load(mut):
    """Load: both halves read the same word from an agreeing address."""
    s = z3.Solver()
    mem = z3.Array("mem", z3.BitVecSort(32), z3.BitVecSort(32))
    addr, store_addr, data = z3.BitVecs("addr store_addr data", 32)
    lo_first = z3.Bool("lo_first")  # the halves run in either order
    if mut == "stores":
        # the lower half stores, then loads; the upper half loads before or after it
        after = z3.Store(mem, store_addr, data)
        lo_val = z3.Select(after, addr)
        hi_val = z3.If(lo_first, z3.Select(after, addr), z3.Select(mem, addr))
    else:
        lo_val = z3.Select(mem, addr)
        hi_val = z3.Select(mem, addr)
    s.add(lo_val != hi_val)
    return s


def chain(mut):
    """Chain: a pure instruction of agreeing operands writes agreeing values."""
    s = z3.Solver()
    f = z3.Function("f", z3.BitVecSort(32), z3.BitVecSort(32), z3.BitVecSort(32))
    s_lo, s_hi, k = z3.BitVecs("s_lo s_hi k", 32)
    if mut == "readlane":
        # v_readlane_b32 s, v, n: lane n of each host half
        v = [z3.BitVec(f"v{i}", 32) for i in range(LANES)]
        n = z3.BitVec("n", 8)
        s.add(z3.ULT(n, HALF))
        s_lo, s_hi = pick(v[:HALF], n), pick(v[HALF:], n)
    elif mut == "bcnt":
        # s_bcnt1_i32_b64 s, exec of a console wave of 48 lanes, every lane on
        lo_lanes, hi_lanes = 32, 16
        s_lo, s_hi = z3.BitVecVal(lo_lanes, 32), z3.BitVecVal(hi_lanes, 32)
    elif mut == "per_half_scc":
        # v_readfirstlane_b32 of a lane-varying value, not exchanged (in a loop)
        v = [z3.BitVec(f"v{i}", 32) for i in range(LANES)]
        e = z3.BitVec("e", LANES)
        lo, hi = halves(e)
        s.add(lo != 0, hi != 0)
        s_lo, s_hi = pick(v[:HALF], first(lo, HALF)), pick(v[HALF:], first(hi, HALF))
    else:
        s.add(s_lo == s_hi)
    s.add(f(s_lo, k) != f(s_hi, k))
    return s


def lane_join(mut):
    """LaneJoin: s = phi(a, b) past a branch; thread 0 and thread 32 read their own copy."""
    s = z3.Solver()
    a, b = z3.BitVecs("a b", 32)  # agreeing arguments (constants, say)
    taken = [z3.Bool(f"taken{i}") for i in range(LANES)]  # the branch, lane by lane
    if mut != "lane_join":
        # a branch both halves take alike: SCC, or one the whole wave takes on the host too
        s.add(*[t == taken[0] for t in taken])
    # every lane runs past the join, so each half's first lane is its lane 0
    s.add(z3.If(taken[0], a, b) != z3.If(taken[HALF], a, b))
    return s


def select(mut):
    """Select: v_cndmask v1, v3, v4, m with m's bit `s == v2` in each lane."""
    s = z3.Solver()
    s_lo, s_hi, v2, v3, v4 = z3.BitVecs("s_lo s_hi v2 v3 v4", 32)  # v2..v4 alike in every lane
    if mut != "exec_copy":
        # the mask's atoms name no half's own value, whether read as VCC or copied from EXEC
        s.add(s_lo == s_hi)
    exec_ = z3.BitVec("exec", LANES)  # EXEC where v1 is read: all lanes, after s_or_b64
    s.add(exec_ == z3.BitVecVal(-1, LANES))
    lane_bit = [s_lo == v2 if i < HALF else s_hi == v2 for i in range(LANES)]
    v1 = [z3.If(bit, v4, v3) for bit in lane_bit]
    lo, hi = halves(exec_)
    console = pick(v1, first(exec_, LANES))
    lo_read = pick(v1[:HALF], first(lo, HALF))
    hi_read = pick(v1[HALF:], first(hi, HALF))
    s.add(z3.Or(lo_read != console, hi_read != console))
    return s


SAFETY = {"Read": read, "Any": any_lane, "Join": join, "Load": load, "Chain": chain,
          "LaneJoin": lane_join, "Select": select}
MUTATIONS = ["guarded", "uneven_mask", "partial_block", "split_join", "stores", "readlane", "bcnt",
             "per_half_scc", "lane_join", "exec_copy"]


def main():
    ok = True
    for name, prop in SAFETY.items():
        bad = prop(None).check() == z3.sat
        print(f"base {name:8s} {'VIOLATED' if bad else 'holds'}")
        ok &= not bad
    for mut in MUTATIONS:
        killed = [name for name, prop in SAFETY.items() if prop(mut).check() == z3.sat]
        print(f"mutation {mut:14s} {'killed by ' + ','.join(killed) if killed else 'SURVIVED'}")
        ok &= bool(killed)
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
