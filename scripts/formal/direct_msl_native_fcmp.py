#!/usr/bin/env python3
"""Z3 proof that direct MSL under `math_mode(safe)` keeps `VICTORY_SHADER_NATIVE_FCMP=1`'s compares.

The chain is read from this checkout's sources, not retyped:
  GFX10 `v_cmp_<op>_f32`  --lower/compare.rs (native arm)-->  LLVM fcmp predicate(s)
                          --msl/ops.rs `cmp` / `is_nan`-->      MSL boolean expression.
Under `math_mode(safe)` (MSL 3.2, the only mode a safe source compiles in) Metal's `<`, `<=`,
`>`, `>=`, `==` are IEEE 754 compares, modelled with Z3's FP theory. Operands start as raw
register bits (`BitVec` 32 or 16, every NaN payload and sign distinct) and the printer's NaN
tests read those bits; only the compares see them as floats (`fpBVToFP`). An f16 operand is
widened as production widens it (lower.rs `half_fsrc` -> op 131 -> ops.rs
`float(as_type<half>(ushort(x)))`, i.e. `fpToFP(RNE, h, Float32)`), and the printed f32
compare and f32 NaN test on the widened bits must equal the ISA's f16 compare. The proof
shows, for every pair (NaN of any payload, both zeros, infinities, subnormals), that the
printed expression equals the ISA's compare. Mutants of each link must be killed, and fast
math (no-NaN folding) must break at least one op, which is why the gate stays for
`DIRECT_MSL_FAST_MATH=1`.

Run: ~/formal-venv/bin/python scripts/formal/direct_msl_native_fcmp.py [repo-root]
"""
import pathlib
import re
import sys

import z3

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2])
COMPARE = (ROOT / "crates/victory-shader/src/emit/lower/compare.rs").read_text()
LOWER = (ROOT / "crates/victory-shader/src/emit/lower.rs").read_text()
OPS = (ROOT / "crates/victory-shader/src/msl/ops.rs").read_text()

F32, F16 = z3.Float32(), z3.Float16()


def gfx10(op, a, b):
    """RDNA2 ISA `V_CMP_*_F32`: IEEE compares, `o`/`u` ordered/unordered."""
    lt, eq, gt = z3.fpLT(a, b), z3.fpEQ(a, b), z3.fpGT(a, b)
    le, ge = z3.fpLEQ(a, b), z3.fpGEQ(a, b)
    nan = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
    return {
        "f": z3.BoolVal(False), "lt": lt, "eq": eq, "le": le, "gt": gt, "lg": z3.Or(lt, gt),
        "ge": ge, "o": z3.Not(nan), "u": nan, "nge": z3.Not(ge), "nlg": z3.Not(z3.Or(lt, gt)),
        "ngt": z3.Not(gt), "nle": z3.Not(le), "neq": z3.Not(eq), "nlt": z3.Not(lt),
        "tru": z3.BoolVal(True),
    }[op]


def llvm(pred, a, b):
    """LLVM `fcmp` semantics (LangRef): `o*` false on NaN, `u*` true on NaN."""
    nan = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
    base = {"EQ": z3.fpEQ(a, b), "GT": z3.fpGT(a, b), "GE": z3.fpGEQ(a, b),
            "LT": z3.fpLT(a, b), "LE": z3.fpLEQ(a, b), "NE": z3.Or(z3.fpLT(a, b), z3.fpGT(a, b))}
    if pred == "FALSE":
        return z3.BoolVal(False)
    if pred == "TRUE":
        return z3.BoolVal(True)
    if pred == "ORD":
        return z3.Not(nan)
    if pred == "UNO":
        return nan
    kind, rel = pred[0], pred[1:]
    return z3.And(z3.Not(nan), base[rel]) if kind == "O" else z3.Or(nan, base[rel])


def lowering_table(src):
    """The native arm of the f32/f16 `v_cmp` lowering: op -> list of predicates OR-ed."""
    arm = src[src.index("if super::super::native_fcmp() {"):]
    arm = arm[: arm.index("self.s.m.cmp(c, p, a, b)")]
    table = {op: [p] for op, p in re.findall(r'"(\w+)" => pred::(\w+),', arm)}
    lg = re.search(r'"lg" => \{(.*?)return Ok', arm, re.S).group(1)
    named = dict(re.findall(r"let (\w+) = self\.s\.m\.cmp\(c, pred::(\w+), a, b\);", lg))
    joins = re.findall(r"let (\w+) = self\.s\.m\.bin\(c, Bin::(\w+), (\w+), (\w+)\);", lg)
    lanes = re.findall(r"self\.lane_bits_for\(inst, (\w+)\);", lg)
    assert len(named) == 2 and len(joins) == 1 and len(lanes) == 1, lg
    (out, op, left, right), = joins
    # Only `left || right` of two named compares, written to the lanes, is modelled.
    assert op == "Or" and lanes == [out] and left in named and right in named, lg
    table["lg"] = [named[left], named[right]]
    return table


def widening(lower_src, ops_src):
    """The f16 operand path: `half_fsrc` widens by op 131, printed as an f16 -> f32 cast."""
    half = lower_src[lower_src.index("    fn half_fsrc(&mut self, inst: &Inst, k: usize)"):]
    half = half[: half.index("    fn write_half(")]
    assert re.search(r'"legacyF16ToF32", Attr::ReadNone, f32t, 131, &\[h\]', half), half
    assert re.search(r'131 => format!\("float\(as_type<half>\(ushort\(\{\}\)\)\)", x\(\)\?\),', ops_src)
    return lambda bits: z3.fpToFP(z3.RNE(), z3.fpBVToFP(bits, F16), F32)


def printer_table(src):
    """`cmp`'s float arm: predicate -> MSL format string."""
    body = src[src.index("    fn cmp(&self, p: u8, x: V, y: V)"):]
    body = body[: body.index("other => return unsupported(format!(\"float predicate")]
    out = {}
    for pred, rhs in re.findall(r"pred::(\w+) => (.*?),\n", body):
        if rhs.startswith('"'):
            out[pred] = rhs.split('"')[1]
        else:
            m = re.match(r'format!\("(.*)"(.*)\)$', rhs)
            fmt, args = m.group(1), m.group(2)
            nan_args = re.findall(r"self\.is_nan\((\w)\)", args)
            for v in nan_args:
                fmt = fmt.replace("{}", "NAN" + v.upper(), 1)
            out[pred] = fmt
    return out


def nan_bits(src):
    """`is_nan`'s two forms (half, float): (mask, bound, width)."""
    body = src[src.index("    fn is_nan(&self, v: V)"):]
    body = body[: body.index("    fn cmp(")]
    half = re.search(r"as_type<ushort>\(\{x\}\) & (0x[0-9a-f]+)\) > (0x[0-9a-f]+)", body)
    full = re.search(r"as_type<uint>\(\{x\}\) & (0x[0-9a-f]+)u\) > (0x[0-9a-f]+)u", body)
    return {16: (int(half.group(1), 16), int(half.group(2), 16)), 32: (int(full.group(1), 16), int(full.group(2), 16))}


def msl_eval(text, a, b, nan_a, nan_b, safe=True):
    """A small parser for the printer's boolean grammar: `||`, `!`, parens, `x OP y`, NAN tests.
    `safe=False` models fast math: compares assume no NaN operand (LLVM `nnan`)."""
    toks = re.findall(r"\{xs\}|\{ys\}|NANX|NANY|\|\||<=|>=|==|<|>|!|\(|\)|true|false", text)
    assert "".join(toks) == re.sub(r"\s+", "", text), (text, toks)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def expr():
        terms = [term()]
        while peek() == "||":
            take()
            terms.append(term())
        return terms[0] if len(terms) == 1 else z3.Or(*terms)

    def operand(t):
        return {"{xs}": a, "{ys}": b}[t]

    def term():
        t = take()
        if t == "!":
            return z3.Not(term())
        if t == "(":
            e = expr()
            assert take() == ")"
            return e
        if t in ("true", "false"):
            return z3.BoolVal(t == "true")
        if t == "NANX":
            return nan_a
        if t == "NANY":
            return nan_b
        x, op, y = operand(t), take(), operand(take())
        r = {"<": z3.fpLT, "<=": z3.fpLEQ, ">": z3.fpGT, ">=": z3.fpGEQ, "==": z3.fpEQ}[op](x, y)
        if not safe:
            # nnan: a compare with a NaN operand is poison, so the compiler may answer anything.
            free = z3.FreshBool("nnan")
            r = z3.If(z3.Or(z3.fpIsNaN(x), z3.fpIsNaN(y)), free, r)
        return r

    e = expr()
    assert pos[0] == len(toks), text
    return e


def bits_isnan(width, mask, bound):
    """The printer's NaN test on raw `width`-bit register bits (never through `fpToIEEEBV`)."""
    def f(bits):
        assert bits.size() == width
        return z3.UGT(bits & mask, bound)
    return f


def valid(claim):
    s = z3.Solver()
    s.add(z3.Not(claim))
    r = s.check()
    return r == z3.unsat, (s.model() if r == z3.sat else None)


def operands(sort, widen):
    """The ISA's operands (raw register bits as `sort`) and the printed f32 compare's operands
    with their raw f32 bits, plus the facts tying the two (the widening)."""
    if sort == F32:
        ab, bb = z3.BitVec("a_bits", 32), z3.BitVec("b_bits", 32)
        a, b = z3.fpBVToFP(ab, F32), z3.fpBVToFP(bb, F32)
        return (a, b), (a, b, ab, bb), z3.BoolVal(True)
    ah, bh = z3.BitVec("a_bits", 16), z3.BitVec("b_bits", 16)
    # The widened float's register bits: any encoding of `widen(h)` (every NaN payload when
    # it is NaN; SMT `=` tells the two zeros apart).
    aw, bw = z3.BitVec("a_wide_bits", 32), z3.BitVec("b_wide_bits", 32)
    a, b = z3.fpBVToFP(aw, F32), z3.fpBVToFP(bw, F32)
    facts = z3.And(a == widen(ah), b == widen(bh))
    return (z3.fpBVToFP(ah, F16), z3.fpBVToFP(bh, F16)), (a, b, aw, bw), facts


def prove(lower, printer, nanb, safe=True, sort=F32, widen=None):
    (ia, ib), (a, b, ab, bb), facts = operands(sort, widen)
    isnan = bits_isnan(32, *nanb[32])
    bad = []
    for op in ["f", "lt", "eq", "le", "gt", "lg", "ge", "o", "u", "nge", "nlg", "ngt", "nle", "neq", "nlt", "tru"]:
        printed = [msl_eval(printer[p], a, b, isnan(ab), isnan(bb), safe) for p in lower[op]]
        got = printed[0] if len(printed) == 1 else z3.Or(*printed)
        via_llvm = z3.Or(*[llvm(p, a, b) for p in lower[op]]) if len(lower[op]) > 1 else llvm(lower[op][0], a, b)
        isa = gfx10(op, ia, ib)
        ok1, _ = valid(z3.Implies(facts, via_llvm == isa))
        ok2, cex = valid(z3.Implies(facts, got == isa))
        if not (ok1 and ok2):
            bad.append((op, cex))
    return bad


def main():
    lower, printer, nanb = lowering_table(COMPARE), printer_table(OPS), nan_bits(OPS)
    widen = widening(LOWER, OPS)
    assert len(lower) == 16, sorted(lower)
    assert lower["lg"] == ["OLT", "OGT"], lower["lg"]
    results = []

    for sort, name in ((F32, "f32"), (F16, "f16 widened to f32")):
        bad = prove(lower, printer, nanb, sort=sort, widen=widen)
        results.append((f"safe {name}: 16 v_cmp ops, printed == ISA for all raw bits", not bad, bad))
    for w, sort in ((32, F32), (16, F16)):
        bits = z3.BitVec("bits", w)
        ok, _ = valid(bits_isnan(w, *nanb[w])(bits) == z3.fpIsNaN(z3.fpBVToFP(bits, sort)))
        results.append((f"is_nan on raw bits == fpIsNaN (f{w}, every payload)", ok, None))
    bits = z3.BitVec("bits", 16)
    wide = widen(bits)
    ok, _ = valid(z3.And(z3.fpIsNaN(wide) == z3.fpIsNaN(z3.fpBVToFP(bits, F16)),
                         z3.Implies(z3.Not(z3.fpIsNaN(wide)), z3.fpToFP(z3.RNE(), wide, F16) == z3.fpBVToFP(bits, F16))))
    results.append(("f16 -> f32 widening is exact (round trip, NaN kept)", ok, None))

    mutants = []
    for op in lower:
        for alt in ["OLT", "ULT", "OEQ", "UNE", "OGE", "UGE", "ORD", "UNO"]:
            if lower[op] != [alt] and alt in printer:
                mutants.append((f"lower {op}->{alt}", {**lower, op: [alt]}, printer, nanb))
    flips = {"ULT": "{xs} < {ys}", "UGT": "{xs} > {ys}", "UNE": "{xs} < {ys} || {xs} > {ys}",
             "UEQ": "{xs} == {ys}", "OLT": "!({xs} >= {ys})", "UNO": "(NANX)", "ORD": "!(NANX)"}
    for p, text in flips.items():
        mutants.append((f"printer {p}: {text}", lower, {**printer, p: text}, nanb))
    mutants.append(("is_nan >= (counts inf)", lower, printer, {16: (0x7fff, 0x7bff), 32: (0x7fffffff, 0x7f7fffff)}))
    mutants.append(("is_nan without sign mask", lower, printer, {16: (0xffff, 0x7c00), 32: (0xffffffff, 0x7f800000)}))
    mutants.append(("lower lg -> lt | lt", {**lower, "lg": ["OLT", "OLT"]}, printer, nanb))
    killed = sum(1 for _, lo, pr, nb in mutants if prove(lo, pr, nb))
    survivors = [m for m, lo, pr, nb in mutants if not prove(lo, pr, nb)] if killed != len(mutants) else []
    results.append((f"mutants killed {killed}/{len(mutants)}", killed == len(mutants), survivors))

    # Source-level mutants of `lg`: the extractor must read the predicates the code names.
    lg_at = COMPARE.index('"lg" => {')
    lg_end = COMPARE.index("return Ok", lg_at)
    def lg_mutant(old, new):
        return COMPARE[:lg_at] + COMPARE[lg_at:lg_end].replace(old, new) + COMPARE[lg_end:]
    source_killed = []
    for name, text in (("lt | lt", lg_mutant("pred::OGT, a, b", "pred::OLT, a, b")),
                       ("gt | gt", lg_mutant("pred::OLT, a, b", "pred::OGT, a, b")),
                       ("lt & gt", lg_mutant("Bin::Or", "Bin::And"))):
        assert text != COMPARE, name
        try:
            kept = bool(prove(lowering_table(text), printer, nanb))
        except AssertionError:
            kept = True  # the extractor refuses a shape it does not model
        source_killed.append((name, kept))
    results.append((f"compare.rs lg mutants killed {sum(k for _, k in source_killed)}/{len(source_killed)}",
                    all(k for _, k in source_killed), [n for n, k in source_killed if not k]))

    # Widening mutant: f16 subnormal 0x0001 flushed to +0 on the way to f32.
    def flushed(bits):
        return z3.If(bits == 0x0001, z3.FPVal(0.0, F32), widen(bits))
    flush_bad = prove(lower, printer, nanb, sort=F16, widen=flushed)
    results.append(("widening mutant (f16 0x0001 flushed to 0) killed", bool(flush_bad), None))

    fast_bad = prove(lower, printer, nanb, safe=False)
    results.append((f"fast math (nnan) breaks {len(fast_bad)} ops: gate kept for FAST_MATH", bool(fast_bad), [o for o, _ in fast_bad]))

    ok = True
    for name, passed, extra in results:
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"  {extra}" if extra and not passed else ""))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
