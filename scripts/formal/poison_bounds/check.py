#!/usr/bin/env python3
"""Z3 proof of `VICTORY_SHADER_POISON_BOUNDS=1` (bitcode/opt/poison_bounds.rs).

EXEC-SSA reads `s = select(g, new, old)` through only for a `new` that `Module::poison` calls
non-poison (`scripts/formal/poison_exact/check.py` E: non-poison suffices). The pass changes
no rewrite. It only lets `Module::poison` call two more instructions defined: a shift whose
amount, and a lane read whose index, the bound `Module::may_set` keeps in range. The
obligations are:

  T   Transfer: for values inside their bounds (`x & ~px == 0`), each rule's result is inside
      its bound: `and`, `or`, `xor`, `shl`/`lshr` by a constant below the width, `add` when
      `px + py` does not wrap (the bits up to the sum's top bit), `select` (either arm), `zext`.
      Mutants: `add` that may wrap, `shl` without the width mask, `sub` treated as `add`.
  H   Host facts (a SIMD group of 32): a lane index has no bit past 31 (HOST_LANES - 1), a
      ballot's words past the first are 0, `firstbitlo` (DXIL `unaryBits` opcode FIRSTBIT_LO) of
      a 32-bit `x != 0` is at most 31. Mutants: a 64-lane group, `firstbitlo` where `x` may be 0.
  F   Facts: what `assume` adds and `truth` decides hold: both terms of a true `and` or a false
      `or`, the other term of a true `or` whose one term is false, a compare decided by a
      constant bit one side must have and the other cannot.
  C   Conclusion: a value inside a bound below `n` (a power of two) is below `n`; a shift by an
      amount below the width is defined (LLVM: poison only at the width or more), a lane read
      by an index below 32 (4 for a quad) is in range.
  L   The lowering's two idioms, as values: the cross-row amount `(lane & 32) << 0` is 0, and
      the first-lane index `any ? (lo != 0 ? fbl(lo) : fbl(hi) + 32) : lane` of a ballot is a
      lane. Mutants: a second ballot word with bits, `fbl(lo)` read unguarded, a 64-lane group.
  S   Stable under EXEC-SSA: every rewrite picks an arm of a guarded select, and a select's
      bound covers both arms, so the bound proved before the rewrites still holds after.
      Mutant: a select bounded by one arm only.

Each obligation is also bound to the source: the constants and rules are read from
`poison_bounds.rs` and the hooks from `opt.rs`; a missing one fails the run. Every mutant must
be refuted (Z3 finds a counterexample).
Run: ~/formal-venv/bin/python -I -B scripts/formal/poison_bounds/check.py [repo-root]
"""
import pathlib
import re
import sys

import z3

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[3])
PASS = (ROOT / "crates/victory-shader/src/emit/bitcode/opt/poison_bounds.rs").read_text()
OPT = (ROOT / "crates/victory-shader/src/emit/bitcode/opt.rs").read_text()
RESULTS = []


def const(name):
    m = re.search(r"const " + name + r": u64 = (\d+);", PASS)
    assert m, name
    return int(m.group(1))


HOST_LANES = const("HOST_LANES")
FIRSTBIT_LO = const("FIRSTBIT_LO")
# The rules the Rust has (each line as written there), and the hooks that make them count.
for needle in [
    '"dx.op.waveGetLaneIndex" => HOST_LANES - 1,',
    'Op::Extract(V::Inst(j), k) if k >= 1 && self.is_call(j, "dx.op.waveActiveBallot") => 0,',
    "Some(&x) if self.nonzero(x, facts) => 31,",
    "self.may_set(a, facts, depth, budget) & self.may_set(b, facts, depth, budget)",
    "self.may_set(a, facts, depth, budget) | self.may_set(b, facts, depth, budget)",
    "x | y",
    "Op::Bin(Bin::Or | Bin::Xor, a, b) => {",
    "Some(k) => self.may_set(a, facts, depth, budget) << k,",
    "Some(k) => (self.may_set(a, facts, depth, budget) & all) >> k,",
    "match x.checked_add(y).filter(|&s| s <= all) {",
    "Some(s) => u64::MAX >> s.leading_zeros(),",
    "Op::Cast(Cast::ZExt, a) => self.may_set(a, facts, depth, budget),",
    "set & all",
    "set < n",
    "&& bits == 32",
]:
    assert needle in PASS, f"poison_bounds.rs lost: {needle}"
for needle in [
    "!self.below_width(inst.ty, *by) && !self.bounded_shift(inst.ty, *by)",
    "&& !self.bounded_lane_read(*f, args)",
    "passes & !(SPILL_DIET_V2 | POISON_EXACT | POISON_BOUNDS)",
    "poison_bounds::with(passes & POISON_BOUNDS != 0, || self.guards_ssa(v2, v3, exact))",
    # S rests on this: only `below_width` frees a shift amount for EXEC-SSA, so an amount the
    # bound proves stays a kept operand (and a lane read is no total math: its index too).
    "Bin::Shl | Bin::LShr | Bin::AShr => Some([true, self.below_width(ty, rhs)]),",
]:
    assert needle in OPT, f"opt.rs lost: {needle}"
assert FIRSTBIT_LO == 32, "DXIL FirstbitLo is unaryBits opcode 32"


def proved(name, claim):
    s = z3.Solver()
    s.add(z3.Not(claim))
    ok = s.check() == z3.unsat
    RESULTS.append(("PROOF", name, ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  counterexample: {s.model()}"))


def killed(name, claim):
    s = z3.Solver()
    s.add(z3.Not(claim))
    ok = s.check() == z3.sat
    RESULTS.append(("MUTANT", name, ok))
    print(f"{'KILLED' if ok else 'SURVIVED'}  mutant: {name}")


W = 32
ALL = z3.BitVecVal(2**W - 1, W)
x, y, px, py, k = z3.BitVecs("x y px py k", W)
inside = lambda v, p: v & ~p == 0  # noqa: E731
pre = z3.And(inside(x, px), inside(y, py))


def smear(s):
    """u64::MAX >> s.leading_zeros(), at width W: every bit up to s's top bit."""
    r = s
    for sh in (1, 2, 4, 8, 16):
        r = r | z3.LShR(r, sh)
    return r


# ---- T: transfer -----------------------------------------------------------------------
proved("T: and", z3.Implies(pre, inside(x & y, px & py)))
proved("T: or", z3.Implies(pre, inside(x | y, px | py)))
proved("T: xor", z3.Implies(pre, inside(x ^ y, px | py)))
proved("T: shl by a constant below the width", z3.Implies(z3.And(pre, z3.ULT(k, W)), inside(x << k, (px << k) & ALL)))
proved("T: lshr by a constant below the width", z3.Implies(z3.And(pre, z3.ULT(k, W)), inside(z3.LShR(x, k), z3.LShR(px, k))))
px33, py33 = z3.ZeroExt(1, px), z3.ZeroExt(1, py)
no_wrap = z3.ULE(px33 + py33, z3.ZeroExt(1, ALL))
proved("T: add that cannot wrap (bits up to the sum's top bit)", z3.Implies(z3.And(pre, no_wrap), inside(x + y, smear(px + py))))
killed("T: add that may wrap", z3.Implies(pre, inside(x + y, smear(px + py))))
killed("T: sub read as add", z3.Implies(z3.And(pre, no_wrap), inside(x - y, smear(px + py))))
c = z3.Bool("c")
proved("T: select is inside the union of its arms", z3.Implies(pre, inside(z3.If(c, x, y), px | py)))
x16, p16 = z3.BitVecs("x16 p16", 16)
proved("T: zext keeps the bound", z3.Implies(inside(x16, p16), inside(z3.ZeroExt(16, x16), z3.ZeroExt(16, p16))))

# ---- H: host facts ---------------------------------------------------------------------
lane = z3.BitVec("lane", W)
group = z3.BitVecVal(HOST_LANES, W)
in_group = z3.ULT(lane, group)
proved("H: a lane of the host group is inside HOST_LANES - 1", z3.Implies(in_group, inside(lane, group - 1)))
killed("H: a 64-lane group inside 31", z3.Implies(z3.ULT(lane, 64), inside(lane, group - 1)))
# A ballot: one bit per lane of the group, as 4 words of 32.
votes = z3.BitVec("votes", 128)
ballot = votes & ((z3.BitVecVal(1, 128) << HOST_LANES) - 1)
word = lambda b, i: z3.Extract(32 * i + 31, 32 * i, b)  # noqa: E731
for i in (1, 2, 3):
    proved(f"H: ballot word {i} of a {HOST_LANES}-lane group is 0", word(ballot, i) == 0)
ballot64 = votes & ((z3.BitVecVal(1, 128) << 64) - 1)
killed("H: ballot word 1 of a 64-lane group is 0", word(ballot64, 1) == 0)


def fbl(v):
    """DXIL FirstbitLo: the lowest set bit's index, -1 for 0."""
    r = z3.BitVecVal(2**W - 1, W)
    for i in reversed(range(W)):
        r = z3.If(z3.Extract(i, i, v) == 1, z3.BitVecVal(i, W), r)
    return r


proved("H: firstbitlo of x != 0 is inside 31", z3.Implies(x != 0, inside(fbl(x), z3.BitVecVal(31, W))))
killed("H: firstbitlo where x may be 0", inside(fbl(x), z3.BitVecVal(31, W)))

# ---- F: facts --------------------------------------------------------------------------
p, q = z3.Bools("p q")
proved("F: a true and holds both terms", z3.Implies(z3.And(p, q), z3.And(p, q)))
proved("F: a false or refutes both terms", z3.Implies(z3.Not(z3.Or(p, q)), z3.And(z3.Not(p), z3.Not(q))))
proved("F: a true or with one false term holds the other", z3.Implies(z3.And(z3.Or(p, q), z3.Not(q)), p))
killed("F: a true or holds a term by itself", z3.Implies(z3.Or(p, q), p))
# compare: `a` exactly the constant `ka`, `b` inside `pb`, `ka` has a bit `pb` lacks => a != b
ka, pb = z3.BitVecs("ka pb", W)
proved("F: a constant with a bit the other side cannot have is unequal",
       z3.Implies(z3.And(inside(y, pb), ka & ~pb != 0), ka != y))
proved("F: both sides exactly known (0 when no bit is possible) decide equality",
       z3.Implies(z3.And(inside(x, z3.BitVecVal(0, W)), inside(y, z3.BitVecVal(0, W))), x == y))
killed("F: a side merely inside a bound decides equality", z3.Implies(z3.And(inside(x, px), inside(y, px)), x == y))

# ---- C: conclusion ---------------------------------------------------------------------
n = z3.BitVec("n", W)
pow2 = z3.And(n != 0, n & (n - 1) == 0)
proved("C: inside a bound below a power of two n is below n", z3.Implies(z3.And(pow2, inside(x, px), z3.ULT(px, n)), z3.ULT(x, n)))
killed("C: a bound equal to n", z3.Implies(z3.And(pow2, inside(x, px), z3.ULE(px, n)), z3.ULT(x, n)))
# LLVM shl/lshr/ashr i32 are poison exactly when the amount is the width or more.
proved("C: an amount below the width is a defined shift", z3.Implies(z3.And(inside(k, px), z3.ULT(px, W)), z3.ULT(k, W)))
proved("C: an index inside a bound below 32 reads a lane of the group",
       z3.Implies(z3.And(inside(k, px), z3.ULT(px, HOST_LANES)), z3.ULT(k, HOST_LANES)))

# ---- L: the lowering's idioms -----------------------------------------------------------
amount = (lane & 32) << 0
proved("L: the cross-row amount (lane & 32) << 0 of a host lane is 0", z3.Implies(in_group, amount == 0))
killed("L: the cross-row amount in a 64-lane group", z3.Implies(z3.ULT(lane, 64), amount == 0))


def first_lane(lo, hi):
    any_ = z3.Or(lo != 0, hi != 0)
    return z3.If(any_, z3.If(lo != 0, fbl(lo), fbl(hi) + 32), lane)


lo_w, hi_w = z3.BitVecs("lo hi", W)
proved("L: the first-lane index over a host ballot is a lane",
       z3.Implies(in_group, z3.ULT(first_lane(word(ballot, 0), word(ballot, 1)), HOST_LANES)))
killed("L: a second ballot word with bits", z3.Implies(in_group, z3.ULT(first_lane(lo_w, hi_w), HOST_LANES)))
killed("L: firstbitlo(lo) read without its lo != 0 guard",
       z3.Implies(in_group, z3.ULT(z3.If(lo_w != 0, fbl(lo_w), fbl(lo_w)), HOST_LANES)))

# ---- S: stable under EXEC-SSA -----------------------------------------------------------
g = z3.Bool("g")
new, old, pn, po = z3.BitVecs("new old pn po", W)
bounded = z3.And(inside(new, pn), inside(old, po))
proved("S: either arm a rewrite picks stays inside the select's bound",
       z3.Implies(bounded, z3.And(inside(new, pn | po), inside(old, pn | po), inside(z3.If(g, new, old), pn | po))))
killed("S: a select bounded by its true arm only", z3.Implies(bounded, inside(z3.If(g, new, old), pn)))

failed = [r for r in RESULTS if not r[2]]
proofs = sum(1 for r in RESULTS if r[0] == "PROOF")
mutants = sum(1 for r in RESULTS if r[0] == "MUTANT")
print(f"\n{proofs - sum(1 for r in failed if r[0] == 'PROOF')}/{proofs} proofs, "
      f"{mutants - sum(1 for r in failed if r[0] == 'MUTANT')}/{mutants} mutants killed")
sys.exit(1 if failed else 0)
