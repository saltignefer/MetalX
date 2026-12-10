#!/usr/bin/env python3
"""Z3 proof of `VICTORY_SHADER_CVT_LEAN=1` (emit/lower/cvt_lean.rs): the six-instruction
`v_cvt_u32_f32` gives the general lowering's result for every one of the 2^32 inputs.

Both forms are read from the source (constants and the instruction lines they rest on):

  general (lower.rs, ten instructions):
    high = bits s>= OVER; low = bits u>= UNDER; out = high | low
    r = fptoui(select(out, 0.0, x)); r = select(low, 0, r); r = select(high, MAX, r)
    r = select((bits & 0x7fffffff) u> 0x7f800000, 0, r)
  lean (cvt_lean.rs, six instructions):
    out = bits u>= OUT_FROM; r = fptoui(select(out, 0.0, x))
    top = select(bits u< HIGH_BELOW, MAX, 0); res = select(out, top, r)

Obligations:
  D   The lean conversion reads only patterns where LLVM `fptoui` to i32 is defined (not NaN,
      truncation in [0, 2^32)), the literal 0.0 included.
  P   POISON_EXACT's view of it (`bounded_conversion`, one `uge` leaf): every pattern the leaf
      leaves lies in UNSIGNED_IN_RANGE (read from poison_exact.rs).
  C   Both forms are the console's saturating conversion: NaN -> 0, x >= 2^32 (and +inf) ->
      0xffffffff, x <= 0 -> 0, else the integer part.
  =   The lean form equals the general one, bit for bit, for all 2^32 inputs.

Each constant and each compare has a mutant that Z3 must refute.
Run: ~/formal-venv/bin/python scripts/formal/cvt_lean/check.py [repo-root]
"""
import pathlib
import re
import sys

import z3

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[3])
LEAN = (ROOT / "crates/victory-shader/src/emit/lower/cvt_lean.rs").read_text()
LOWER = (ROOT / "crates/victory-shader/src/emit/lower.rs").read_text()
PASS = (ROOT / "crates/victory-shader/src/emit/bitcode/opt/poison_exact.rs").read_text()

F32 = z3.Float32()
RESULTS = []


def num(s):
    return int(s.replace("_", ""), 16) if s.startswith("0x") else int(s.replace("_", ""))


def const(name):
    m = re.search(r"pub\(super\) const " + name + r": u32 = (0x[0-9a-f_]+);", LEAN)
    assert m, name
    return num(m.group(1))


OUT_FROM = const("OUT_FROM")
HIGH_BELOW = const("HIGH_BELOW")
# The lean lines the proof models.
for line in [
    "let out = self.s.m.cmp(c, pred::IUGE, bits, from);",
    "let safe = self.s.m.select(c, out, zero, a);",
    "let r = self.s.m.cast(c, Cast::FpToUi, safe, self.s.t.i32);",
    "let high = self.s.m.cmp(c, pred::IULT, bits, below);",
    "let (top, bottom) = (self.s.m.i32(u32::MAX), self.s.m.i32(0));",
    "let top = self.s.m.select(c, high, top, bottom);",
    "self.s.m.select(c, out, top, r)",
    "let zero = self.s.m.f32(0);",
    "let bits = self.as_int(a);",
]:
    assert line in LEAN, line
# The hook: only `v_cvt_u32_f32`, before the general lowering.
assert 'if name == "v_cvt_u32_f32" && super::cvt_lean() {' in LOWER
# The general lowering's constants and lines.
m = re.search(r"\(Cast::FpToUi, (0x\w+), (0x\w+), u32::MAX, 0\)", LOWER)
UI_OVER, UI_UNDER = num(m.group(1)), num(m.group(2))
for line in [
    "let high = self.s.m.cmp(c, pred::SGE, bits, over);",
    "let low = self.s.m.cmp(c, pred::IUGE, bits, under);",
    "let out = self.s.m.bin(c, Bin::Or, high, low);",
    "let safe = self.s.m.select(c, out, zero, a);",
    "let r = self.s.m.select(c, low, bottom, r);",
    "let r = self.s.m.select(c, high, top, r);",
    "let abs_mask = self.s.m.i32(0x7fff_ffff);",
    "let inf = self.s.m.i32(0x7f80_0000);",
    "let nan = self.s.m.cmp(c, pred::IUGT, magnitude, inf);",
    "let r = self.s.m.select(c, nan, zero, r);",
]:
    assert line in LOWER, line
m = re.search(r"UNSIGNED_IN_RANGE: \[\(u32, u32\); 2\] = \[\((\w+), (\w+)\), \((\w+), (\w+)\)\]", PASS)
v = [num(x) for x in m.groups()]
UNSIGNED = [(v[0], v[1]), (v[2], v[3])]

b = z3.BitVec("b", 32)
MAX = z3.BitVecVal(0xFFFF_FFFF, 32)
ZERO = z3.BitVecVal(0, 32)
FZERO_BITS = z3.BitVecVal(0, 32)


def fp(bits):
    return z3.fpBVToFP(bits, F32)


def defined_ui(bits):
    x = fp(bits)
    t = z3.fpRoundToIntegral(z3.RTZ(), x)
    return z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(t, z3.FPVal(0.0, F32)), z3.fpLT(t, z3.FPVal(2.0 ** 32, F32)))


def fptoui(bits):
    return z3.fpToUBV(z3.RTZ(), fp(bits), z3.BitVecSort(32))


def console(bits):
    x = fp(bits)
    return z3.If(z3.fpIsNaN(x), ZERO,
                 z3.If(z3.fpGEQ(x, z3.FPVal(2.0 ** 32, F32)), MAX,
                       z3.If(z3.fpLEQ(x, z3.FPVal(0.0, F32)), ZERO, fptoui(bits))))


def general(bits, over=UI_OVER, under=UI_UNDER):
    high = bits >= over  # signed
    low = z3.UGE(bits, under)
    out = z3.Or(high, low)
    safe = z3.If(out, FZERO_BITS, bits)
    r = fptoui(safe)
    r = z3.If(low, ZERO, r)
    r = z3.If(high, MAX, r)
    nan = z3.UGT(bits & 0x7FFF_FFFF, 0x7F80_0000)
    return z3.If(nan, ZERO, r), safe


def lean(bits, out_from=OUT_FROM, high_below=HIGH_BELOW, signed_out=False, ule_high=False, swap=False):
    out = (bits >= out_from) if signed_out else z3.UGE(bits, out_from)
    safe = z3.If(out, FZERO_BITS, bits)
    r = fptoui(safe)
    high = z3.ULE(bits, high_below) if ule_high else z3.ULT(bits, high_below)
    top = z3.If(high, MAX, ZERO)
    res = z3.If(out, r, top) if swap else z3.If(out, top, r)
    return res, safe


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


def exact(form):
    res, safe = form
    g, _ = general(b)
    return z3.And(defined_ui(safe), res == g, res == console(b))


# ---- D: the conversion reads only defined patterns --------------------------------------
proved("D: the lean conversion's operand is always in fptoui's range", defined_ui(lean(b)[1]))
proved("D: the literal 0.0 converts", defined_ui(FZERO_BITS))
killed("D: OUT_FROM one higher lets 2^32 reach fptoui", defined_ui(lean(b, out_from=OUT_FROM + 1)[1]))
killed("D: a signed compare for `out` lets the negatives reach fptoui", defined_ui(lean(b, signed_out=True)[1]))

# ---- P: POISON_EXACT's one-leaf view -----------------------------------------------------
within = z3.Or([z3.And(z3.ULE(lo, b), z3.ULE(b, hi)) for lo, hi in UNSIGNED])
proved("P: what `uge(bits, OUT_FROM)` leaves lies in UNSIGNED_IN_RANGE", z3.Implies(z3.Not(z3.UGE(b, OUT_FROM)), within))
killed("P: OUT_FROM one higher", z3.Implies(z3.Not(z3.UGE(b, OUT_FROM + 1)), within))

# ---- C and =: the console's result, the general lowering's bits --------------------------
g_res, g_safe = general(b)
proved("C: the general lowering is the console conversion (model check)", z3.And(defined_ui(g_safe), g_res == console(b)))
proved("C: the lean lowering is the console conversion", lean(b)[0] == console(b))
proved("=: lean == general, bit for bit, for all 2^32 inputs", lean(b)[0] == g_res)
proved("=: D, C and = at once", exact(lean(b)))
killed("=: OUT_FROM one lower (0x4f7fffff, 4294967040, saturates)", exact(lean(b, out_from=OUT_FROM - 1)))
killed("=: HIGH_BELOW one lower (+inf gives 0)", exact(lean(b, high_below=HIGH_BELOW - 1)))
killed("=: HIGH_BELOW one higher (the first NaN saturates)", exact(lean(b, high_below=HIGH_BELOW + 1)))
killed("=: `ule` for `ult` in `high`", exact(lean(b, ule_high=True)))
killed("=: the final select's arms swapped", exact(lean(b, swap=True)))
killed("=: the general lowering without its NaN test", lean(b)[0] == z3.If(z3.Or(b >= UI_OVER, z3.UGE(b, UI_UNDER)),
                                                                       z3.If(b >= UI_OVER, MAX, ZERO), fptoui(b)))

proofs = [r for r in RESULTS if r[0] == "PROOF"]
mutants = [r for r in RESULTS if r[0] == "MUTANT"]
print(f"\n{sum(r[2] for r in proofs)}/{len(proofs)} PASS, {sum(r[2] for r in mutants)}/{len(mutants)} mutants killed")
sys.exit(0 if all(r[2] for r in RESULTS) else 1)
