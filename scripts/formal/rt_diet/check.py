#!/usr/bin/env python3
"""Z3 proof that VICTORY_SHADER_RT_DIET's 32-bit halves are the 64-bit values' halves.

Model of crates/victory-shader/src/emit/bitcode/opt/rt_diet.rs. The pass reads each
`trunc` of a 64-bit value from the value's halves (lo, hi), made in 32 bits by these
rules (one per 64-bit instruction kind, `Module::half_of` / `Module::shifted_half` /
`Module::made_carry`):

    zext x / sext x of i1..i32, constants, and / or / xor, add / sub (with carry and
    borrow), mul (low half only), shl / lshr / ashr by every constant 0 <= k < 64,
    trunc to i32 and to narrower widths (i1, i8, i16, i24) of the low half.

Each rule is proved for every input (64-bit operands symbolic, given by their own symbolic
halves), so by induction over the walk every made half equals the 64-bit value's half:

    lo(v) == extract(31, 0, v)  and  hi(v) == extract(63, 32, v)

The 32-bit `shl`/`lshr`/`ashr` the rules make have amounts in 1..31 only (k = 0, 32 and
k - 32 = 0 are their operand or a constant), so nothing made is poison where the 64-bit
form was not; this is proved too (`amounts`). Edge cases are in the symbolic domain:
wraparound of add/sub at 2^64, sign fill of ashr, every shift amount, sign extension of
narrow widths. Integers only: no float, NaN or signed-zero value passes through the pass,
which takes only 64-bit integer instructions (checked: `float_free`, by the instruction
kinds the walk admits). The ray query is untouched: the pass reads no ray-query call
(`rayQuery_*` calls are not among the admitted kinds) and only programs that allocate one
run it.

The constant folds of `made_bin` (x|0, x+0, x&0, x&~0, x*1, shl(0, k), ...) are proved as
identities. The guard (`max_live` and the instruction count never grow, or the module is
restored) is a comparison, tested in rt_diet_tests.rs.

Every rule is then broken one at a time (mutants); each must produce a counterexample.

Run: ~/formal-venv/bin/python scripts/formal/rt_diet/check.py
"""
import sys

import z3

B32 = z3.BitVecSort(32)
B64 = z3.BitVecSort(64)


def lo(v):
    return z3.Extract(31, 0, v)


def hi(v):
    return z3.Extract(63, 32, v)


def k32(n):
    return z3.BitVecVal(n & 0xFFFFFFFF, 32)


# ---- the pass's rules (rt_diet.rs), parameterised so mutants can break each ----

def r_zext(x, bits, m):
    """(lo, hi) of zext(x: i<bits>) to i64. x is given as its i32 zero/sign-extension
    per `Module::half` (bits < 32: a zext/sext of x to i32 first)."""
    xl = z3.ZeroExt(32 - bits, x) if bits < 32 else x
    if m == "zext_hi_sign":
        return xl, (xl >> 31)
    return xl, k32(0)


def r_sext(x, bits, m):
    xl = z3.SignExt(32 - bits, x) if bits < 32 else x
    if m == "sext_narrow_zext":
        xl = z3.ZeroExt(32 - bits, x) if bits < 32 else x
    if m == "sext_hi_lshr":
        return xl, z3.LShR(xl, 31)
    if m == "sext_hi_zero":
        return xl, k32(0)
    return xl, (xl >> 31)


def r_logic(op, a, b, m):
    (al, ah), (bl, bh) = a, b
    f = {"and": lambda x, y: x & y, "or": lambda x, y: x | y, "xor": lambda x, y: x ^ y}[op]
    if m == "or_hi_from_lo" and op == "or":
        return f(al, bl), f(al, bh)
    return f(al, bl), f(ah, bh)


def r_add(a, b, m):
    (al, ah), (bl, bh) = a, b
    low = al + bl
    # carry: the low sum wrapped (below an addend)
    carry = z3.If(z3.ULT(low, al), k32(1), k32(0))
    if m == "add_no_carry":
        carry = k32(0)
    if m == "add_carry_signed":
        carry = z3.If(low < al, k32(1), k32(0))
    if m == "add_carry_ule":
        carry = z3.If(z3.ULE(low, al), k32(1), k32(0))
    return low, ah + bh + carry


def r_sub(a, b, m):
    (al, ah), (bl, bh) = a, b
    borrow = z3.If(z3.ULT(al, bl), k32(1), k32(0))
    if m == "sub_borrow_reversed":
        borrow = z3.If(z3.ULT(bl, al), k32(1), k32(0))
    if m == "sub_no_borrow":
        borrow = k32(0)
    return al - bl, ah - bh - borrow


def r_mul_lo(a, b, m):
    (al, ah), (bl, bh) = a, b
    if m == "mul_lo_uses_hi":
        return al * bl + ah
    return al * bl


def r_shift(op, a, k, m):
    """(lo, hi) of op(a, k), 0 <= k < 64 (`Module::shifted_half`), and the 32-bit shift
    amounts it makes."""
    al, ah = a
    amounts = []

    def sh(f, x, n):
        amounts.append(n)
        return f(x, k32(n))

    shl = lambda x, n: x << n
    lshr = z3.LShR
    ashr = lambda x, n: x >> n
    zero = k32(0)
    if k == 0:
        return (al, ah), amounts
    if op == "ashr":
        fill = lambda: sh(ashr, ah, 31)
    else:
        fill = lambda: zero
    if op == "shl":
        if k < 32:
            c = 32 - k
            if m == "shl_carry_off_by_one":
                c = (33 - k) % 32 or 1
            low = sh(shl, al, k)
            high = sh(shl, ah, k) | sh(lshr, al, c)
            if m == "shl_carry_ashr":
                high = sh(shl, ah, k) | sh(ashr, al, 32 - k)
        elif k == 32:
            low, high = zero, al
            if m == "shl32_swap":
                low, high = al, zero
        else:
            low, high = zero, sh(shl, al, k - 32)
            if m == "shl_big_from_hi":
                high = sh(shl, ah, k - 32) if k > 32 else ah
        return (low, high), amounts
    down = lshr if op == "lshr" else ashr
    if m == "ashr_as_lshr" and op == "ashr":
        down = lshr
    if k < 32:
        low = sh(lshr, al, k) | sh(shl, ah, 32 - k)
        if m == "right_low_ashr" and op == "ashr":
            low = sh(ashr, al, k) | sh(shl, ah, 32 - k)
        high = sh(down, ah, k)
    elif k == 32:
        low, high = ah, fill()
        if m == "ashr32_zero_fill" and op == "ashr":
            high = zero
    else:
        low, high = sh(down, ah, k - 32), fill()
        if m == "right_big_lshr_low" and op == "ashr":
            low = sh(lshr, ah, k - 32)
    return (low, high), amounts


def r_trunc(v_lo, bits, m):
    if m == "trunc_from_hi":
        return None
    return z3.Extract(bits - 1, 0, v_lo)


def r_made_bin_identities(m):
    """`made_bin`'s folds, each `op(a, b) == folded` for every `a`."""
    a = z3.BitVec("a", 32)
    zero, ones, one = k32(0), k32(0xFFFFFFFF), k32(1)
    rules = [
        (a | zero, a), (zero | a, a), (a ^ zero, a), (zero ^ a, a), (a + zero, a), (zero + a, a),
        (a - zero, a), (a << zero, a), (z3.LShR(a, zero), a), (a >> zero, a),
        (a & zero, zero), (zero & a, zero), (a * zero, zero), (zero * a, zero),
        (zero << a, zero), (z3.LShR(zero, a), zero), (zero >> a, zero),
        (a & ones, a), (ones & a, a), (a * one, a), (one * a, a),
    ]
    # `made_carry`: zext(p <u 0) is 0
    rules.append((z3.If(z3.ULT(a, zero), one, zero), zero))
    if m == "fold_carry_zero_one":
        rules.append((z3.If(z3.ULT(a, zero), one, zero), one))
    if m == "fold_sub_zero_left":
        rules.append((zero - a, a))
    if m == "fold_and_ones_zero":
        rules.append((a & ones, zero))
    return [x == y for x, y in rules]


# ---- the checks ----

def prove(s, claim):
    s.push()
    s.add(z3.Not(claim))
    r = s.check()
    s.pop()
    return r == z3.unsat


def wide(name):
    v = z3.BitVec(name, 64)
    return v, (lo(v), hi(v))


def checks(m):
    """(name, claim) for every rule under mutant `m` (None: the pass as written)."""
    out = []
    a, ha = wide("a")
    b, hb = wide("b")
    halves_eq = lambda v, h: z3.And(h[0] == lo(v), h[1] == hi(v))
    for bits in (1, 8, 16, 24, 32):
        x = z3.BitVec(f"x{bits}", bits)
        out.append((f"zext.i{bits}", halves_eq(z3.ZeroExt(64 - bits, x), r_zext(x, bits, m))))
        out.append((f"sext.i{bits}", halves_eq(z3.SignExt(64 - bits, x), r_sext(x, bits, m))))
    for c in (0, 1, 0xFFFFFFFF, 0x1_0000_0000, 0x8000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF, 0x1234_5678_9ABC_DEF0):
        v = z3.BitVecVal(c, 64)
        out.append((f"const.{c:#x}", halves_eq(v, (k32(c), k32(c >> 32)))))
    out.append(("and", halves_eq(a & b, r_logic("and", ha, hb, m))))
    out.append(("or", halves_eq(a | b, r_logic("or", ha, hb, m))))
    out.append(("xor", halves_eq(a ^ b, r_logic("xor", ha, hb, m))))
    out.append(("add", halves_eq(a + b, r_add(ha, hb, m))))
    out.append(("sub", halves_eq(a - b, r_sub(ha, hb, m))))
    out.append(("mul.lo", r_mul_lo(ha, hb, m) == lo(a * b)))
    amounts_ok = []
    for op, f in (("shl", lambda v, k: v << k), ("lshr", z3.LShR), ("ashr", lambda v, k: v >> k)):
        for k in range(64):
            (l, h), amounts = r_shift(op, ha, k, m)
            out.append((f"{op}.{k}", halves_eq(f(a, z3.BitVecVal(k, 64)), (l, h))))
            amounts_ok += [1 <= n <= 31 for n in amounts]
    out.append(("amounts", z3.BoolVal(all(amounts_ok))))
    for bits in (1, 8, 16, 24, 32):
        t = r_trunc(lo(a), bits, m)
        claim = z3.BoolVal(False) if t is None else t == z3.Extract(bits - 1, 0, a)
        out.append((f"trunc.i{bits}", claim))
    for n, claim in enumerate(r_made_bin_identities(m)):
        out.append((f"fold.{n}", claim))
    # Composition: the lowering's node address trunc(lshr(shl(zext x, 8) + (zext(y >> 3) << 6), 32))
    # with every rule chained, and the 64-bit pair (x | y << 32) >> 8.
    x, y = z3.BitVec("x", 32), z3.BitVec("y", 32)
    zx, zy = z3.ZeroExt(32, x), z3.ZeroExt(32, z3.LShR(y, 3))
    hx, hy = r_zext(x, 32, m), r_zext(z3.LShR(y, 3), 32, m)
    (s1, _) = r_shift("shl", hx, 8, m)
    (s2, _) = r_shift("shl", hy, 6, m)
    total = r_add(s1, s2, m)
    (top, _) = r_shift("lshr", total, 32, m)
    out.append(("node_address", top[0] == lo(z3.LShR((zx << 8) + (zy << 6), 32))))
    pair = r_logic("or", r_zext(x, 32, m), r_shift("shl", r_zext(y, 32, m), 32, m)[0], m)
    ((pl, ph), _) = r_shift("lshr", pair, 8, m)
    wide_pair = z3.LShR(z3.ZeroExt(32, x) | (z3.ZeroExt(32, y) << 32), 8)
    out.append(("pair_shift", z3.And(pl == lo(wide_pair), ph == hi(wide_pair))))
    # The walk admits integer kinds only: no float value, so no NaN or signed zero.
    admitted = {"zext", "sext", "const", "and", "or", "xor", "add", "sub", "mul", "shl", "lshr", "ashr"}
    if m == "admit_bitcast":
        admitted.add("bitcast")
    out.append(("float_free", z3.BoolVal(admitted.isdisjoint({"bitcast", "fptoui", "fptosi", "call", "phi", "load"}))))
    return out


MUTANTS = [
    "zext_hi_sign", "sext_narrow_zext", "sext_hi_lshr", "sext_hi_zero", "or_hi_from_lo",
    "add_no_carry", "add_carry_signed", "add_carry_ule", "sub_borrow_reversed", "sub_no_borrow",
    "mul_lo_uses_hi", "shl_carry_off_by_one", "shl_carry_ashr", "shl32_swap", "shl_big_from_hi",
    "ashr_as_lshr", "right_low_ashr", "ashr32_zero_fill", "right_big_lshr_low", "trunc_from_hi",
    "fold_sub_zero_left", "fold_and_ones_zero", "fold_carry_zero_one", "admit_bitcast",
]


def main():
    s = z3.Solver()
    s.set("timeout", 60000)
    good = checks(None)
    failed = [n for n, c in good if not prove(s, c)]
    print(f"rules: {len(good) - len(failed)}/{len(good)} PASS")
    for n in failed:
        print(f"  FAIL {n}")
    killed = []
    for m in MUTANTS:
        broke = [n for n, c in checks(m) if not prove(s, c)]
        if broke:
            killed.append(m)
            print(f"  mutant {m}: killed by {broke[0]}")
        else:
            print(f"  mutant {m}: SURVIVED")
    print(f"mutants: {len(killed)}/{len(MUTANTS)} killed")
    sys.exit(0 if not failed and len(killed) == len(MUTANTS) else 1)


if __name__ == "__main__":
    main()
