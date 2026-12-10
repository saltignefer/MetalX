#!/usr/bin/env python3
"""Z3 proof of `VICTORY_SHADER_ZERO_SIGN=1` (bitcode/opt/zero_sign.rs).

`Lower::max_min` follows each `FMax`/`FMin` with a zero fixup:

    r = FMax(a, b)                      (FMin)
    c = ((bits a | bits b) & 0x7fffffff) == 0
    s = bits a & bits b                 (min: |)
    select(c, float s, r)

and the clean-up folds a literal operand into `c` and `s` (`c = (bits x & 0x7fffffff) == 0`,
`s` a literal or `bits x`). The pass replaces the select by `r`. Obligations, for all 2^64
operand pairs and every choice a host may make:

  F1  An operand whose bits have a magnitude bit set (NEVER) makes `c` false: the select is r.
  F2  Two operands that are never -0 nor a negative subnormal (PLUS): where `c` holds both are
      +0, `s` is 0 and r is +0 under both host models, so the select is r.
  H   Host models of `FMax`/`FMin`: KEEP (IEEE maxNum/minNum, NaN-ignoring, either zero of
      +0 and -0) and FLUSH (operands flushed to the zero of their sign for the comparison,
      the result the chosen operand or its flush).
  S   The fact sources are sound under both models: FAbs, `x * x` (RNE, inputs and output
      flushed or not), `uitofp`/`sitofp` (never subnormal, 0 is +0), FMax/FMin of two PLUS
      values, `or` with a NEVER operand, literals by their bits.
  A   The source anchors: the lowering's fixup and the pass's constants are those modelled.

Every precondition has a mutant that Z3 refutes. Run:
~/formal-venv/bin/python scripts/formal/zero_sign/check.py [repo-root]
"""
import pathlib
import re
import sys

import z3

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[3])
PASS = (ROOT / "crates/victory-shader/src/emit/bitcode/opt/zero_sign.rs").read_text()
LOWER = (ROOT / "crates/victory-shader/src/emit/lower.rs").read_text()

F32 = z3.Float32()
RNE = z3.RNE()
M = 0x7FFF_FFFF
RESULTS = []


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


# ---- A: anchors ------------------------------------------------------------------------
body = LOWER[LOWER.index("fn max_min(&mut self, max: bool, a: V, b: V) -> V {"):]
body = body[: body.index("\n    }\n")]
for line in [
    "let r = self.binary(if max { 35 } else { 36 }, a, b);",
    "let either = self.s.m.bin(c, Bin::Or, ia, ib);",
    "let magnitude = self.s.m.i32(0x7FFF_FFFF);",
    "let either = self.s.m.bin(c, Bin::And, either, magnitude);",
    "let zeros = self.s.m.cmp(c, pred::EQ, either, zero);",
    "let op = if max { Bin::And } else { Bin::Or };",
    "self.s.m.select(c, zeros, signed, r)",
]:
    assert line in body, line
assert "const MAGNITUDE: u64 = 0x7FFF_FFFF;" in PASS
assert "let negative_small = bits >> 31 != 0 && bits & 0x7F80_0000 == 0;" in PASS
assert re.search(r"Some\(\(6, _\)\) => plus", PASS)
assert re.search(r"Op::Cast\(Cast::UiToFp \| Cast::SiToFp, _\) => plus", PASS)
assert re.search(r"Op::Bin\(Bin::Mul, a, b\) if a == b && self.is_f32\(inst.ty\) => plus", PASS)
assert re.search(r"Some\(\(35 \| 36, \[a, b\]\)\) if of\(a\).has\(Zero::PLUS\) && of\(b\).has\(Zero::PLUS\) => plus", PASS)
print("PASS  A: anchors (lower.rs max_min, zero_sign.rs rules)")


# ---- facts as predicates on bits -------------------------------------------------------
def never(x):
    return x & M != 0


def plus(x):  # neither -0 nor a negative subnormal
    return z3.Not(z3.And(z3.Extract(31, 31, x) == 1, x & 0x7F80_0000 == 0))


def fp(x):
    return z3.fpBVToFP(x, F32)


def bits(f):
    return z3.fpToIEEEBV(f)


def ftz(x):  # a subnormal to the zero of its sign
    return z3.If(x & 0x7F80_0000 == 0, x & 0x8000_0000, x)


# ---- H: host models of FMax/FMin -------------------------------------------------------
def host(max_, a, b, flush, pick_a, flush_result):
    """Result bits of FMax/FMin(a, b). `pick_a`: which operand a tie or zero pair returns;
    `flush_result`: whether a flushing host returns the operand flushed."""
    ca, cb = (ftz(a), ftz(b)) if flush else (a, b)
    fa, fb = fp(ca), fp(cb)
    better_a = z3.fpGT(fa, fb) if max_ else z3.fpLT(fa, fb)
    better_b = z3.fpGT(fb, fa) if max_ else z3.fpLT(fb, fa)
    take_a = z3.If(z3.fpIsNaN(fa), False,
                   z3.If(z3.fpIsNaN(fb), True,
                         z3.If(better_a, True, z3.If(better_b, False, pick_a))))
    chosen = z3.If(take_a, a, b)
    if flush:
        return z3.If(flush_result, ftz(chosen), chosen)
    return chosen


def fixup(max_, a, b, r):
    c = (a | b) & M == 0
    s = (a & b) if max_ else (a | b)
    return z3.If(c, s, r)


a, b = z3.BitVecs("a b", 32)
pick_a, flush_result = z3.Bools("pick_a flush_result")

for max_ in [True, False]:
    name = "max" if max_ else "min"
    for flush in [False, True]:
        model = "FLUSH" if flush else "KEEP"
        r = host(max_, a, b, flush, pick_a, flush_result)
        proved(f"F1 {name} {model}: a NEVER, select is r", z3.Implies(never(a), fixup(max_, a, b, r) == r))
        proved(f"F1 {name} {model}: b NEVER, select is r", z3.Implies(never(b), fixup(max_, a, b, r) == r))
        proved(f"F2 {name} {model}: a, b PLUS, select is r",
               z3.Implies(z3.And(plus(a), plus(b)), fixup(max_, a, b, r) == r))
        # the folded literal forms: b a literal zero of either sign, `c` on a's bits alone
        for lit in [0, 0x8000_0000]:
            lb = z3.BitVecVal(lit, 32)
            r1 = host(max_, a, lb, flush, pick_a, flush_result)
            folded = z3.If(a & M == 0, (a & lb) if max_ else (a | lb), r1)
            ok = z3.Implies(never(a), folded == r1)
            proved(f"F1 {name} {model}: literal {lit:#x} partner, c on a's bits", ok)
        lb = z3.BitVecVal(0, 32)
        r1 = host(max_, a, lb, flush, pick_a, flush_result)
        folded = z3.If(a & M == 0, (a & lb) if max_ else (a | lb), r1)
        proved(f"F2 {name} {model}: +0 literal partner", z3.Implies(plus(a), folded == r1))
        # mutants: one PLUS operand only; -0 literal partner; the fixup really is needed
        killed(f"F2 {name} {model}: only a PLUS", z3.Implies(plus(a), fixup(max_, a, b, r) == r))
        lb = z3.BitVecVal(0x8000_0000, 32)
        r1 = host(max_, a, lb, flush, pick_a, flush_result)
        folded = z3.If(a & M == 0, (a & lb) if max_ else (a | lb), r1)
        killed(f"F2 {name} {model}: -0 literal partner", z3.Implies(plus(a), folded == r1))
        killed(f"{name} {model}: no fact, fixup dropped", fixup(max_, a, b, r) == r)

# ---- S: sources ------------------------------------------------------------------------
x, y = z3.BitVecs("x y", 32)
flush_in, flush_out = z3.Bools("flush_in flush_out")
proved("S FAbs is PLUS (flushed or not)", z3.And(plus(x & M), plus(ftz(x & M))))


def mul(p, q):
    pi = z3.If(flush_in, ftz(p), p)
    qi = z3.If(flush_in, ftz(q), q)
    out = bits(z3.fpMul(RNE, fp(pi), fp(qi)))
    return z3.If(flush_out, ftz(out), out)


# A NaN's sign is the host's: model it free (a product that is NaN is never a zero anyway).
sq = mul(x, x)
proved("S x * x is PLUS (inputs and output flushed or not)", z3.Or(plus(sq), z3.fpIsNaN(fp(sq))))
killed("S x * y is PLUS", z3.Or(plus(mul(x, y)), z3.fpIsNaN(fp(mul(x, y)))))
proved("S uitofp is PLUS", plus(bits(z3.fpToFPUnsigned(RNE, x, F32))))
proved("S sitofp is PLUS", plus(bits(z3.fpSignedToFP(RNE, x, F32))))
killed("S sqrt is PLUS (sqrt(-0) = -0)", plus(bits(z3.fpSqrt(RNE, fp(x)))))
for max_ in [True, False]:
    for flush in [False, True]:
        r = host(max_, x, y, flush, pick_a, flush_result)
        proved(f"S {'FMax' if max_ else 'FMin'} {'FLUSH' if flush else 'KEEP'} of PLUS is PLUS",
               z3.Implies(z3.And(plus(x), plus(y)), plus(r)))
        killed(f"S {'FMax' if max_ else 'FMin'} {'FLUSH' if flush else 'KEEP'} of PLUS and NEVER is PLUS",
               z3.Implies(z3.And(plus(x), never(y)), plus(r)))
proved("S or with a NEVER operand is NEVER", z3.Implies(never(x), never(x | y)))
proved("S a select or join of PLUS arms is PLUS",
       z3.Implies(z3.And(plus(x), plus(y)), z3.ForAll([flush_in], plus(z3.If(flush_in, x, y)))))
killed("S -0 literal is PLUS", plus(z3.BitVecVal(0x8000_0000, 32)))
killed("S negative subnormal literal is PLUS", plus(z3.BitVecVal(0x8000_0001, 32)))
proved("S zero_at_zeros: and/or/xor of zero words is 0",
       z3.Implies(z3.And(x == 0, y == 0), z3.And(x & y == 0, x | y == 0, x ^ y == 0)))

proofs = [r for r in RESULTS if r[0] == "PROOF"]
mutants = [r for r in RESULTS if r[0] == "MUTANT"]
print(f"\n{sum(r[2] for r in proofs)}/{len(proofs)} PASS, {sum(r[2] for r in mutants)}/{len(mutants)} mutants KILLED")
sys.exit(0 if all(r[2] for r in RESULTS) else 1)
