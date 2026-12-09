#!/usr/bin/env python3
"""Z3 proof of `VICTORY_SHADER_POISON_EXACT=1` (W12-170, bitcode/opt/poison_exact.rs).

EXEC-SSA rewrites a reader of `s = select(g, new, old)` to read `new` where the reader's
value is seen only in lanes where `g` holds. The pass changes nothing about that rewrite. It
only lets EXEC-SSA accept more values as `new`: values that `Module::poison` used to call
possibly poison. The obligations are:

  E   Non-poison suffices: with `new` not poison (any value, unspecified included), the
      rewrite and the CHAINS form `and(c, t)` of `select(c, t, false)` give the same
      non-poison bits in every lane the value is seen, and `false` where `c` is false. With a
      poison `new`, the `and` leaks poison (mutant).
  R1  The range tables are exact: a bit pattern is in SIGNED_IN_RANGE (UNSIGNED_IN_RANGE)
      iff LLVM `fptosi` (`fptoui`) to i32 of that float is defined (not NaN, truncation fits).
  R2  `excluded(p, k)` is exactly the set where `cmp(p, b, k)` holds, for every k and b
      (sge, sgt, uge, ugt).
  R3  The lowering's bounds (lower.rs `v_cvt_i32_f32` / `v_cvt_u32_f32`, read from the source)
      leave only patterns that convert, and the select's literal 0.0 converts. So
      `fptosi(select(sge(b, over) | uge(b, under), 0.0, bitcast(b)))` is never poison.
  R4  Anchors: the compares must test the same bits that the select converts. If EXEC-SSA
      rewrote one side (the compares read `old`, the converted value is `new`), a lane
      outside the guard converts an out-of-range value (mutant), which is why
      `range_anchors` keep their operands.
  U   An `undef` literal given to an opaque resource call (an uninterpreted function of
      concrete operands) gives a non-poison result for every value the placeholder takes.
      Mutants: a poison instruction operand forwarded by the call, and a math call that
      LLVM lowers to a shift by that operand.
  L   A lane index `n & k` with `k < 32` is in range for a SIMD group of 32 (quad: `k < 4`
      for 4). Mutants: `k = 32`, `k = 63`, a 16-lane group, `k = 4` for a quad.

Every precondition has a mutant, and every mutant must be refuted (Z3 finds a
counterexample). Run: ~/formal-venv/bin/python scripts/formal/poison_exact/check.py [repo-root]
"""
import pathlib
import re
import sys

import z3

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[3])
PASS = (ROOT / "crates/victory-shader/src/emit/bitcode/opt/poison_exact.rs").read_text()
LOWER = (ROOT / "crates/victory-shader/src/emit/lower.rs").read_text()

F32 = z3.Float32()
RESULTS = []


def num(s):
    return int(s.replace("_", ""), 16) if s.startswith("0x") else int(s.replace("_", ""))


def table(name):
    m = re.search(name + r": \[\(u32, u32\); 2\] = \[\((\w+), (\w+)\), \((\w+), (\w+)\)\]", PASS)
    assert m, name
    v = [num(x) for x in m.groups()]
    return [(v[0], v[1]), (v[2], v[3])]


SIGNED = table("SIGNED_IN_RANGE")
UNSIGNED = table("UNSIGNED_IN_RANGE")
m = re.search(r"\(Cast::FpToUi, (0x\w+), (0x\w+), u32::MAX, 0\)", LOWER)
UI_OVER, UI_UNDER = num(m.group(1)), num(m.group(2))
m = re.search(r"\(Cast::FpToSi, (0x\w+), (0x\w+), 0x7fff_ffff, 0x8000_0000\)", LOWER)
SI_OVER, SI_UNDER = num(m.group(1)), num(m.group(2))
assert "let safe = self.s.m.select(c, out, zero, a);" in LOWER and "let zero = self.s.m.f32(0);" in LOWER
ZERO_BITS = 0


def proved(name, claim):
    s = z3.Solver()
    s.add(z3.Not(claim))
    r = s.check()
    ok = r == z3.unsat
    RESULTS.append(("PROOF", name, ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  counterexample: {s.model()}"))


def killed(name, claim):
    s = z3.Solver()
    s.add(z3.Not(claim))
    ok = s.check() == z3.sat
    RESULTS.append(("MUTANT", name, ok))
    print(f"{'KILLED' if ok else 'SURVIVED'}  mutant: {name}")


def within(tab, b):
    return z3.Or([z3.And(z3.ULE(lo, b), z3.ULE(b, hi)) for lo, hi in tab])


def fp(b):
    return z3.fpBVToFP(b, F32)


def defined_si(b, bits=32):
    x = fp(b)
    t = z3.fpRoundToIntegral(z3.RTZ(), x)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1)
    return z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(t, z3.FPVal(float(lo), F32)), z3.fpLT(t, z3.FPVal(float(hi), F32)))


def defined_ui(b, bits=32):
    x = fp(b)
    t = z3.fpRoundToIntegral(z3.RTZ(), x)
    return z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(t, z3.FPVal(0.0, F32)), z3.fpLT(t, z3.FPVal(float(2 ** bits), F32)))


b, k, n = z3.BitVecs("b k n", 32)

# ---- E: non-poison suffices ----------------------------------------------------------
# A lane value: (poison flag, bits). LLVM: arithmetic on poison is poison; `and i1` with a
# poison operand is poison; `select` with a non-poison condition is the chosen arm.
g, c = z3.Bools("g c")
new_p, old_p = z3.Bools("new_p old_p")
new_v, old_v = z3.BitVecs("new_v old_v", 32)


def reader(p, v):  # a total pure reader (an add); poison in, poison out
    return p, v + 1


def to_bool(p, v):  # the reader's compare, made an i1 (`t` of CHAINS)
    return p, v != 7


def select(cond, a, d):
    return z3.If(cond, a[0], d[0]), z3.If(cond, a[1], d[1])


def chain_and(cond, t):  # CHAINS: select(c, t, false) as and(c, t)
    return t[0], z3.And(cond, t[1])


def exec_ssa_case(new_poison):
    s_ = select(g, (new_poison, new_v), (old_p, old_v))
    before = select(c, to_bool(*reader(*s_)), (z3.BoolVal(False), z3.BoolVal(False)))
    after = chain_and(c, to_bool(*reader(new_poison, new_v)))
    # c implies g: the reader is seen only under the guard (the need set holds there)
    return z3.Implies(z3.And(z3.Implies(c, g), z3.Not(old_p)),
                      z3.And(after[0] == before[0], z3.Implies(z3.Not(before[0]), after[1] == before[1])))


proved("E: a non-poison new value read through is exact under CHAINS", exec_ssa_case(z3.BoolVal(False)))
killed("E: a poison new value (the guard the pass keeps)", exec_ssa_case(new_p))

# ---- R1: range tables ------------------------------------------------------------------
proved("R1: SIGNED_IN_RANGE is exactly where fptosi i32 is defined", within(SIGNED, b) == defined_si(b))
proved("R1: UNSIGNED_IN_RANGE is exactly where fptoui i32 is defined", within(UNSIGNED, b) == defined_ui(b))
killed("R1: the signed table for fptoui", within(SIGNED, b) == defined_ui(b))
killed("R1: the unsigned table for fptosi", within(UNSIGNED, b) == defined_si(b))
killed("R1: the signed table for an i16 destination (dest must be i32)", z3.Implies(within(SIGNED, b), defined_si(b, 16)))
killed("R1: the unsigned table for an i16 destination", z3.Implies(within(UNSIGNED, b), defined_ui(b, 16)))
killed("R1: SIGNED_IN_RANGE one pattern wider at 2^31", z3.Implies(within([(0, SIGNED[0][1] + 1), SIGNED[1]], b), defined_si(b)))
killed("R1: SIGNED_IN_RANGE one pattern wider below -2^31", z3.Implies(within([SIGNED[0], (SIGNED[1][0], SIGNED[1][1] + 1)], b), defined_si(b)))
killed("R1: UNSIGNED_IN_RANGE reaching -1.0", z3.Implies(within([UNSIGNED[0], (UNSIGNED[1][0], UNSIGNED[1][1] + 1)], b), defined_ui(b)))

# ---- R2: excluded(p, k) as poison_exact.rs writes it -----------------------------------
MAX = z3.BitVecVal(0xFFFF_FFFF, 32)
SMAX = z3.BitVecVal(0x7FFF_FFFF, 32)


def member_unsigned_from(lo):
    return z3.UGE(b, lo)  # [(lo, MAX)]


def member_signed_from(lo):
    # if lo as i32 >= 0 { [(lo, 0x7FFF_FFFF)] } else { [(0, 0x7FFF_FFFF), (lo, MAX)] }
    pos = z3.And(z3.UGE(b, lo), z3.ULE(b, SMAX))
    neg = z3.Or(z3.ULE(b, SMAX), z3.UGE(b, lo))
    return z3.If(lo >= 0, pos, neg)


def excluded(p):
    if p == "uge":
        return member_unsigned_from(k)
    if p == "ugt":
        return z3.If(k == MAX, z3.BoolVal(False), member_unsigned_from(k + 1))
    if p == "sge":
        return member_signed_from(k)
    if p == "sgt":
        return z3.If(k == SMAX, z3.BoolVal(False), member_signed_from(k + 1))


cmp = {"uge": z3.UGE(b, k), "ugt": z3.UGT(b, k), "sge": b >= k, "sgt": b > k}
for p in cmp:
    proved(f"R2: excluded({p}, k) is exactly cmp {p} b, k for every k", excluded(p) == cmp[p])
killed("R2: sgt read as sge (off by one)", member_signed_from(k) == cmp["sgt"])
killed("R2: uge read as signed", member_signed_from(k) == cmp["uge"])
killed("R2: sge read as unsigned", member_unsigned_from(k) == cmp["sge"])
killed("R2: ugt without its k == MAX case", member_unsigned_from(k + 1) == cmp["ugt"])


# ---- R3: the lowering's bounds ---------------------------------------------------------
def kept(over, under, over_pred="sge", under_pred="uge"):
    """Bits the select converts: neither compare holds."""
    hi = {"sge": b >= over, "uge": z3.UGE(b, over), "sgt": b > over}[over_pred]
    lo = {"uge": z3.UGE(b, under), "sge": b >= under, "ugt": z3.UGT(b, under)}[under_pred]
    return z3.Not(z3.Or(hi, lo))


def converted_defined(defined, over, under, zero=ZERO_BITS, **kw):
    # select(out, zero, a): out picks the literal, else a = bitcast(b)
    zb = z3.BitVecVal(zero, 32)
    return z3.And(z3.Implies(kept(over, under, **kw), defined(b)), defined(zb))


proved("R3: v_cvt_i32_f32's bounds keep fptosi defined (and 0.0 converts)", converted_defined(defined_si, SI_OVER, SI_UNDER))
proved("R3: v_cvt_u32_f32's bounds keep fptoui defined (and 0.0 converts)", converted_defined(defined_ui, UI_OVER, UI_UNDER))
proved("R3: the kept bits lie in SIGNED_IN_RANGE", z3.Implies(kept(SI_OVER, SI_UNDER), within(SIGNED, b)))
proved("R3: the kept bits lie in UNSIGNED_IN_RANGE", z3.Implies(kept(UI_OVER, UI_UNDER), within(UNSIGNED, b)))
killed("R3: over one pattern looser (2^31 kept)", converted_defined(defined_si, SI_OVER + 1, SI_UNDER))
killed("R3: under one pattern looser (below -2^31 kept)", converted_defined(defined_si, SI_OVER, SI_UNDER + 1))
killed("R3: unsigned over one looser (2^32 kept)", converted_defined(defined_ui, UI_OVER + 1, UI_UNDER))
killed("R3: unsigned under one looser (-1.0 kept)", converted_defined(defined_ui, UI_OVER, UI_UNDER + 1))
killed("R3: over tested strictly (sgt: 2^31 itself kept)", converted_defined(defined_si, SI_OVER, SI_UNDER, over_pred="sgt"))
killed("R3: under tested strictly (ugt: the first pattern below -2^31 kept)", converted_defined(defined_si, SI_OVER, SI_UNDER, under_pred="ugt"))
killed("R3: signed bounds for fptoui", converted_defined(defined_ui, SI_OVER, SI_UNDER))
killed("R3: a literal out of range (2^31 instead of 0.0)", converted_defined(defined_si, SI_OVER, SI_UNDER, zero=0x4F00_0000))
killed("R3: a literal NaN", converted_defined(defined_si, SI_OVER, SI_UNDER, zero=0x7FC0_0000))
killed("R3: only one compare (over alone)", z3.Implies(z3.Not(b >= SI_OVER), defined_si(b)))
killed("R3: only one compare (under alone)", z3.Implies(z3.Not(z3.UGE(b, SI_UNDER)), defined_si(b)))

# ---- R4: anchors -----------------------------------------------------------------------
old_b, new_b = z3.BitVecs("old_b new_b", 32)


def cast_defined(tested, converted):
    return z3.Implies(kept_of(tested), defined_si(converted))


def kept_of(x):
    return z3.Not(z3.Or(x >= SI_OVER, z3.UGE(x, SI_UNDER)))


bits = z3.If(g, new_b, old_b)  # the guarded write both read
proved("R4: compares and cast read one value: defined in every lane", cast_defined(bits, bits))
killed("R4: the cast's operand read through the guard, the compares not (no anchors)", cast_defined(bits, new_b))
killed("R4: the compares read through, the cast not", cast_defined(new_b, bits))

# ---- U: undef placeholders of opaque resource calls ------------------------------------
F = z3.Function("resource_read", z3.BitVecSort(32), z3.BitVecSort(32), z3.BitVecSort(32))
u = z3.BitVec("u", 32)  # the value the placeholder takes (any)
x_p = z3.Bool("x_p")


def opaque_call(index, placeholder_p):
    # An opaque call is a function of the concrete operands it receives: never poison by
    # itself. Model a call that forwards a poison operand (what LLVM does with a value it
    # can see through) to show why only literal undef is excused.
    return placeholder_p, F(index, u)


proved("U: an undef literal placeholder gives a non-poison result for every value", z3.Not(opaque_call(n, z3.BoolVal(False))[0]))
killed("U: a poison instruction in the placeholder's place", z3.Not(opaque_call(n, x_p)[0]))
# A math call LLVM lowers to `shl x, operand` (poison for an amount of 32 or more): an undef
# operand there may be poison.
killed("U: undef given to math lowered as a shift (not an opaque resource read)", z3.ULT(u, 32))

# ---- L: lane indices -------------------------------------------------------------------
for k_, lanes, ok in [(31, 32, True), (3, 4, True), (32, 32, False), (63, 32, False), (31, 16, False), (4, 4, False)]:
    claim = z3.ULT(n & k_, lanes)
    (proved if ok else killed)(f"L: index n & {k_} inside {lanes} lanes", claim)

proofs = [r for r in RESULTS if r[0] == "PROOF"]
mutants = [r for r in RESULTS if r[0] == "MUTANT"]
print(f"\n{sum(r[2] for r in proofs)}/{len(proofs)} PASS, {sum(r[2] for r in mutants)}/{len(mutants)} mutants KILLED")
sys.exit(0 if all(r[2] for r in RESULTS) else 1)
