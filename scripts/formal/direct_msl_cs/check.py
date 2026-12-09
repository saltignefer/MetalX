#!/usr/bin/env python3
"""Z3 proof that VICTORY_SHADER_DIRECT_MSL_CS=1 (msl::Options::narrow64) prints exact halves.

Model of crates/victory-shader/src/msl/narrow.rs and the ballot arm of ops.rs. Under
the switch an i64 value built from 32-bit values is printed by its two 32-bit halves
(lo, hi), and a `trunc` to i32 of it prints as `lo`. For every form the printer takes,
with every operand symbolic, the printed halves equal the halves of LLVM's 64-bit
result:

- zext of an i32 (hi 0), and/or/xor half by half (with a 0u side folded away);
- shl and lshr of a pair by each constant c in 0..64 (`shl_pair`, `shl_pair_rev`);
- mul of two values whose high halves are 0: lo `a * b`, hi `mulhi(a, b)`;
- chains of those (the guest's `v_lshlrev_b64` of a zext/or pair read back by
  `trunc` and `trunc(x >> 32)`, the magic-number division `mulhi`);
- a shift amount the printer folds to a constant (`const_u64`) is cut to its type's
  width as LLVM's integer is;
- a ballot of a 32-lane SIMD group: `uint(vote)` (the integer conversion, modulo 2^32,
  whatever the byte order) is the low word, for every vote, and the high word is 0 (bits
  32..63 of the vote are lanes that do not exist).

Then the dead-value retention (narrow.rs `keep_read_whole` and the roots `narrow_i64` gives
it) over every program of up to RETAIN_EXHAUSTIVE instructions in two blocks, and a fixed
sample of larger ones: a value left unprinted is an `i64` of the forms above, never a
store, atomic, call, phi or `trunc`; no printed instruction (a phi on any edge, a store, an
atomic, a select, a `trunc` in another block) and no branch reads one whole; a value a
narrowed `trunc` reads and something else reads whole is printed; and the backward worklist
keeps exactly the forward fixed point it replaced.

Every rule is then broken one at a time (mutants); each must produce a counterexample.

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python scripts/formal/direct_msl_cs/check.py
"""
import sys

import z3

U32 = 32
ZERO = z3.BitVecVal(0, U32)


def is_zero(e):
    return z3.is_bv_value(e) and e.as_long() == 0


def bitwise(op, x, y, m):
    """narrow.rs `bitwise`."""
    if op == "and" and (is_zero(x) or is_zero(y)):
        return ZERO if "and_zero_keeps" not in m else (y if is_zero(x) else x)
    if op in ("or", "xor") and is_zero(x):
        return y
    if op in ("or", "xor") and is_zero(y):
        return x
    if op == "and":
        return x & y
    if op == "or":
        return x | y
    return (x | y) if "xor_as_or" in m else (x ^ y)


def shl_pair(lo, hi, c, m):
    """narrow.rs `shl_pair`: the halves (lo, hi) of (hi:lo) << c."""
    if c == 0:
        return lo, hi
    if 1 <= c <= 31:
        carry = 31 - c if "carry_off_by_one" in m else 32 - c
        carried = ZERO if is_zero(lo) else z3.LShR(lo, carry)
        kept = ZERO if is_zero(hi) else hi << c
        if "shl_drops_carry" in m:
            carried = ZERO
        new_lo = ZERO if is_zero(lo) else lo << c
        return new_lo, bitwise("or", kept, carried, m)
    if c == 32:
        return (lo, ZERO) if "shl32_swapped" in m else (ZERO, lo)
    s = c if "shl_high_unadjusted" in m else c - 32
    return ZERO, (ZERO if is_zero(lo) else lo << s)


def shl_pair_rev(hi, lo, c, m):
    """narrow.rs `shl_pair_rev`: the halves (hi, lo) of (hi:lo) >> c, logical."""
    if c == 0:
        return hi, lo
    if 1 <= c <= 31:
        carried = ZERO if is_zero(hi) else hi << (32 - c)
        if "lshr_carry_wrong_way" in m:
            carried = ZERO if is_zero(hi) else z3.LShR(hi, 32 - c)
        kept = ZERO if is_zero(lo) else z3.LShR(lo, c)
        new_hi = ZERO if is_zero(hi) else z3.LShR(hi, c)
        if "lshr_arithmetic" in m:
            new_hi = ZERO if is_zero(hi) else hi >> c
        return new_hi, bitwise("or", kept, carried, m)
    if c == 32:
        return ZERO, hi
    return ZERO, (ZERO if is_zero(hi) else z3.LShR(hi, c - 32))


def mulhi(a, b):
    """Metal `mulhi(uint, uint)`: the high 32 bits of the full unsigned product."""
    return z3.Extract(63, 32, z3.ZeroExt(32, a) * z3.ZeroExt(32, b))


def mul_halves(x, y, m):
    """narrow.rs `halves_of` for `mul`: only when both high halves are 0."""
    (xl, xh), (yl, yh) = x, y
    if not (is_zero(xh) and is_zero(yh)) and "mul_any_high" not in m:
        return None
    if "mul_signed_high" in m:
        return xl * yl, z3.Extract(63, 32, z3.SignExt(32, xl) * z3.SignExt(32, yl))
    if "mul_high_zero" in m:
        return xl * yl, ZERO
    return xl * yl, mulhi(xl, yl)


def cut(value, bits, m):
    """narrow.rs `const_u64`'s cut of a folded constant to its type's width."""
    if "const_uncut" in m:
        return value
    return value & ((1 << bits) - 1)


def ballot(vote, m):
    """ops.rs opcode 116 under narrow64: (lo, hi) of the 64-bit vote; lo is `uint(vote)`."""
    lo = z3.Extract(63, 32, vote) if "ballot_high_word" in m else z3.Extract(31, 0, vote)
    if "ballot_saturates" in m:
        lo = z3.If(z3.ULE(vote, 0xFFFF_FFFF), z3.Extract(31, 0, vote), z3.BitVecVal(0xFFFF_FFFF, U32))
    hi = z3.BitVecVal(1, U32) if "ballot_high_one" in m else ZERO
    return lo, hi


def pair(lo, hi):
    return z3.Concat(hi, lo)


def check(claim):
    """None when `claim` holds for every input, else a counterexample."""
    s = z3.Solver()
    s.add(z3.Not(claim))
    return None if s.check() == z3.unsat else s.model()


def obligations(m):
    """(name, claim) for every printed form; all must hold for the real printer."""
    a, b, lo, hi = z3.BitVecs("a b lo hi", U32)
    yl, yh = z3.BitVecs("yl yh", U32)
    out = []
    x64 = pair(lo, hi)
    for c in range(64):
        l, h = shl_pair(lo, hi, c, m)
        out.append((f"shl {c}", pair(l, h) == x64 << c))
        h, l = shl_pair_rev(hi, lo, c, m)
        out.append((f"lshr {c}", pair(l, h) == z3.LShR(x64, c)))
        # The forms the lowering writes: a zext (hi 0u, folded) shifted.
        l, h = shl_pair(a, ZERO, c, m)
        out.append((f"shl zext {c}", pair(l, h) == z3.ZeroExt(32, a) << c))
        h, l = shl_pair_rev(ZERO, a, c, m)
        out.append((f"lshr zext {c}", pair(l, h) == z3.LShR(z3.ZeroExt(32, a), c)))
    y64 = pair(yl, yh)
    for op, f in (("and", lambda p, q: p & q), ("or", lambda p, q: p | q), ("xor", lambda p, q: p ^ q)):
        l, h = bitwise(op, lo, yl, m), bitwise(op, hi, yh, m)
        out.append((f"{op}", pair(l, h) == f(x64, y64)))
        # A zext operand: its 0u high half folds.
        l, h = bitwise(op, lo, a, m), bitwise(op, hi, ZERO, m)
        out.append((f"{op} zext", pair(l, h) == f(x64, z3.ZeroExt(32, a))))
    # v_lshrrev_b64 of a zext/or pair, read back by trunc and trunc(x >> 32).
    for c in (1, 8, 16, 31, 32, 33):
        pl, ph = bitwise("or", a, ZERO, m), bitwise("or", ZERO, b, m)  # zext(a) | (zext(b) << 32)
        h, l = shl_pair_rev(ph, pl, c, m)
        full = z3.LShR(pair(a, b), c)
        out.append((f"pair lshr {c} trunc", l == z3.Extract(31, 0, full)))
        h2, l2 = shl_pair_rev(h, l, 32, m)
        out.append((f"pair lshr {c} >> 32 trunc", l2 == z3.Extract(63, 32, full)))
    # mul of two zexts (magic-number division), read as trunc(x >> 32) and trunc(x).
    halves = mul_halves((a, ZERO), (b, ZERO), m)
    prod = z3.ZeroExt(32, a) * z3.ZeroExt(32, b)
    if halves is None:
        out.append(("mul zext", z3.BoolVal(False)))
    else:
        out.append(("mul zext", pair(*halves) == prod))
        h, l = shl_pair_rev(halves[1], halves[0], 32, m)
        out.append(("mul zext >> 32 trunc", l == z3.Extract(63, 32, prod)))
    # A mul whose high halves are not both 0 is never taken.
    taken = mul_halves((a, b), (yl, yh), m)
    if taken is not None:
        out.append(("mul with a high half", pair(*taken) == pair(a, b) * pair(yl, yh)))
    # A shift amount folded from `0x8u & 0x3fu`-like constants, cut to i32 then zext to i64.
    for raw in (8, 0x1_0000_0008, 0xffff_ffff_0000_0020):
        c = cut(raw, 32, m)
        if c >= 64:
            out.append((f"const cut {raw:#x}", z3.BoolVal(c >= 64 and cut(raw, 32, set()) >= 64)))
            continue
        l, h = shl_pair(a, ZERO, c, m)
        amount = z3.ZeroExt(32, z3.Extract(31, 0, z3.BitVecVal(raw, 64)))
        out.append((f"const cut {raw:#x}", pair(l, h) == z3.ZeroExt(32, a) << amount))
    # Ballot of a 32-lane SIMD group: lanes 32..63 do not exist, so their bits are 0.
    vote = z3.BitVec("vote", 64)
    l, h = ballot(vote, m)
    out.append(("ballot", z3.Implies(z3.Extract(63, 32, vote) == 0, pair(l, h) == vote)))
    # `uint(vote)` is the low word for every vote, lanes past 31 or not.
    out.append(("ballot low word", l == z3.Extract(31, 0, vote)))
    return out


# ---- Dead-value retention (narrow.rs `narrow_i64` roots + `keep_read_whole`) ----

# Instruction kinds: (is an i64 form `halves_of` may take, side effect).
KINDS = {
    "leaf": (False, False),  # an i32 value, printed
    "zext": (True, False),  # zext of an i32 to i64
    "or": (True, False),  # or of two i64 values
    "trunc": (False, False),  # trunc to i32
    "store": (False, True),
    "atomic": (False, True),
    "call": (False, True),
    "phi": (False, False),
    "select": (False, False),  # reads an i64 whole
    "dead": (False, False),  # not live: never printed
}
ARITY = {"leaf": 0, "zext": 1, "or": 2, "trunc": 1, "store": 1, "atomic": 1, "call": 1, "phi": 1, "select": 1, "dead": 1}
RETAIN_EXHAUSTIVE = 4
RETAIN_SAMPLES = 40000
RETAIN_SIZE = 7


def halves(prog):
    """Which instructions `halves_of` gives halves: a zext (of anything), an or of two with
    halves in the same block; only live ones."""
    out = []
    for i, (kind, ops, block) in enumerate(prog):
        if kind == "zext":
            out.append(True)
        elif kind == "or":
            out.append(all(out[a] and prog[a][2] == block for a in ops if a < i)
                       and all(a < i for a in ops))
        else:
            out.append(False)
    return out


def narrowed_truncs(prog, has, m):
    """trunc j -> a, when the trunc prints as a's low half: a has halves, same block."""
    t = {}
    for j, (kind, ops, block) in enumerate(prog):
        if kind == "trunc" and has[ops[0]] and (prog[ops[0]][2] == block or "trunc_any_block" in m):
            t[j] = ops[0]
    return t


def reads_whole(prog, trunc_of, j, m):
    """What instruction j reads whole: every operand but a narrowed trunc's own."""
    _, ops, _ = prog[j]
    if "exempt_by_value" in m:
        # Broken: a value some narrowed trunc reads is exempt for every reader.
        return [a for a in ops if a not in trunc_of.values()]
    return [a for a in ops if trunc_of.get(j) != a]


def retain(prog, conds, m):
    """narrow.rs: (gone, live) after the worklist; `m` breaks one rule."""
    live = [k != "dead" for k, _, _ in prog]
    has = halves(prog)
    if "store_candidate" in m:
        has = [h or prog[i][0] == "store" for i, h in enumerate(has)]
    trunc_of = narrowed_truncs(prog, has, m)
    gone = [h and live[i] for i, h in enumerate(has)]
    roots = [j for j in range(len(prog)) if (live[j] or "dead_roots" in m) and not gone[j]]
    if "phis_not_roots" in m:
        roots = [j for j in roots if prog[j][0] != "phi"]
    if "atomics_not_roots" in m:
        roots = [j for j in roots if prog[j][0] != "atomic"]
    if "conds_not_roots" not in m:
        for a in conds:
            if gone[a]:
                gone[a] = False
                roots.append(a)
    work = list(roots)
    visits = [0] * len(prog)
    while work:
        j = work.pop()
        visits[j] += 1
        for a in reads_whole(prog, trunc_of, j, m):
            if gone[a]:
                gone[a] = False
                if "no_transitive" not in m:
                    work.append(a)
    return gone, live, trunc_of, has, visits


def fixed_point(prog, conds):
    """W12-201's forward fixed point (the reference)."""
    live = [k != "dead" for k, _, _ in prog]
    has = halves(prog)
    trunc_of = narrowed_truncs(prog, has, set())
    gone = [h and live[i] for i, h in enumerate(has)]
    while True:
        changed = False
        for j in range(len(prog)):
            if not live[j] or gone[j]:
                continue
            for a in reads_whole(prog, trunc_of, j, set()):
                if gone[a]:
                    gone[a] = False
                    changed = True
        for a in conds:
            if gone[a]:
                gone[a] = False
                changed = True
        if not changed:
            return gone


def retain_violation(prog, conds, m):
    """The first broken retention property of `prog`, or None."""
    gone, live, trunc_of, has, visits = retain(prog, conds, m)
    for j, (kind, ops, _) in enumerate(prog):
        if gone[j] and (KINDS[kind][1] or not KINDS[kind][0]):
            return f"{kind} {j} unprinted"
        if gone[j] and not live[j]:
            return f"dead {j} unprinted"
        if live[j] and not gone[j]:
            for a in reads_whole(prog, trunc_of, j, set()):
                if gone[a]:
                    return f"{kind} {j} reads unprinted {a} whole"
    for a in conds:
        if gone[a]:
            return f"branch reads unprinted {a}"
    if gone != fixed_point(prog, conds):
        return "not the fixed point"
    if any(v > 1 for v in visits):
        return "an instruction's operands read twice"
    return None


def programs(n):
    """Every SSA program of n instructions in blocks 0 then 1: a phi reads any instruction,
    the rest earlier ones; the branch of block 0 reads one or none."""
    import itertools

    def instrs(i):
        for kind, arity in ARITY.items():
            if i == 0 and arity and kind != "phi":
                continue
            pool = range(n) if kind == "phi" else range(i)
            for ops in itertools.product(pool, repeat=arity):
                yield kind, ops

    for blocks in itertools.product((0, 1), repeat=n):
        if list(blocks) != sorted(blocks):
            continue
        for body in itertools.product(*(list(instrs(i)) for i in range(n))):
            prog = [(k, ops, b) for (k, ops), b in zip(body, blocks)]
            for cond in [None] + list(range(n)):
                yield prog, ([] if cond is None else [cond])


def sampled(count, n, seed=201):
    import random

    rng = random.Random(seed)
    kinds = list(ARITY)
    for _ in range(count):
        blocks = sorted(rng.randint(0, 1) for _ in range(n))
        prog = []
        for i in range(n):
            kind = rng.choice(kinds) if i else rng.choice(["leaf", "phi"])
            pool = n if kind == "phi" else i
            ops = tuple(rng.randrange(pool) for _ in range(ARITY[kind]))
            prog.append((kind, ops, blocks[i]))
        conds = [rng.randrange(n) for _ in range(rng.randint(0, 2))]
        yield prog, conds


# The shapes the properties name, each a program and its branch conditions.
RETAIN_SHAPES = {
    # zext(0) read by a narrowed trunc and whole by a select: printed.
    "whole+trunc dual use": ([("leaf", (), 0), ("zext", (0,), 0), ("trunc", (1,), 0), ("select", (1,), 0)], []),
    # A trunc in another block reads it whole.
    "cross-block trunc": ([("leaf", (), 0), ("zext", (0,), 0), ("trunc", (1,), 1), ("store", (3,), 1)], []),
    # A phi on a back edge reads a later or.
    "live phi edge": ([("leaf", (), 0), ("phi", (3,), 1), ("zext", (0,), 1), ("or", (2, 2), 1)], []),
    "atomic": ([("leaf", (), 0), ("zext", (0,), 0), ("or", (1, 1), 0), ("atomic", (2,), 0)], []),
    "store of a chain": ([("leaf", (), 0), ("zext", (0,), 0), ("or", (1, 1), 0), ("store", (2,), 0)], []),
    "branch": ([("leaf", (), 0), ("zext", (0,), 0), ("or", (1, 1), 0)], [2]),
}


def retention_checks(m):
    """(name, violation or None) for the retention properties under mutant set `m`."""
    out = [(f"shape {name}", retain_violation(prog, conds, m)) for name, (prog, conds) in RETAIN_SHAPES.items()]
    for n in range(1, RETAIN_EXHAUSTIVE + 1):
        bad = next((f"{prog} {conds}: {v}" for prog, conds in programs(n)
                    if (v := retain_violation(prog, conds, m))), None)
        out.append((f"every program of {n}", bad))
    bad = next((f"{prog} {conds}: {v}" for prog, conds in sampled(RETAIN_SAMPLES, RETAIN_SIZE)
                if (v := retain_violation(prog, conds, m))), None)
    out.append((f"{RETAIN_SAMPLES} programs of {RETAIN_SIZE}", bad))
    return out


MUTANTS = [
    "carry_off_by_one",
    "shl_drops_carry",
    "shl32_swapped",
    "shl_high_unadjusted",
    "lshr_carry_wrong_way",
    "lshr_arithmetic",
    "xor_as_or",
    "and_zero_keeps",
    "mul_high_zero",
    "mul_signed_high",
    "mul_any_high",
    "const_uncut",
    "ballot_high_word",
    "ballot_high_one",
    "ballot_saturates",
]

RETAIN_MUTANTS = [
    "store_candidate",
    "phis_not_roots",
    "atomics_not_roots",
    "conds_not_roots",
    "no_transitive",
    "dead_roots",
    "trunc_any_block",
    "exempt_by_value",
]


def main():
    failed = 0
    real = obligations(set())
    for name, claim in real:
        cex = check(claim)
        if cex is not None:
            print(f"FAIL {name}: {cex}")
            failed += 1
    print(f"proved {len(real) - failed}/{len(real)} obligations")
    killed = 0
    for mutant in MUTANTS:
        broken = next((name for name, claim in obligations({mutant}) if check(claim) is not None), None)
        if broken:
            killed += 1
            print(f"mutant {mutant}: killed ({broken})")
        else:
            print(f"mutant {mutant}: SURVIVED")
    for name, bad in retention_checks(set()):
        if bad is not None:
            print(f"FAIL retention {name}: {bad}")
            failed += 1
    print(f"retention: {len(retention_checks(set()))} checks, {'all hold' if not failed else 'FAILED'}")
    for mutant in RETAIN_MUTANTS:
        broken = next((f"{name}: {bad}" for name, bad in retention_checks({mutant}) if bad is not None), None)
        if broken:
            killed += 1
            print(f"mutant {mutant}: killed ({broken[:160]})")
        else:
            print(f"mutant {mutant}: SURVIVED")
    total = len(MUTANTS) + len(RETAIN_MUTANTS)
    print(f"mutants killed {killed}/{total}")
    if failed or killed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
