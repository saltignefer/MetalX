"""W12-153: Z3 model of `EncoderHazards::blame` / `blame_n` / `add` (metal_ccs_hazards.rs).

`VICTORY_METAL_CCS_UNKNOWN_SHADERS=1` names a head's unknown dispatches by their own shader in
CULPRITS (8) slots keyed by the full 64-bit digest (16 hex digits; two shaders sharing an 8-hex
prefix are two keys), plus an `other` count. The census is diagnostic: it must not misreport.
Proved for every sequence of N dispatches over S shaders (symbolic shader, unknown flag and
reason bits):

- P1 conservation: named counts + other == unknown dispatches (one encoder, and after `add`).
- P2 exact per encoder: a named slot of shader s counts exactly the unknown dispatches of s, its
  reasons are the OR of theirs, and no two slots name one shader.
- P3 merge bound: after `add` of two encoders a named slot never over-counts its shader.
- P5 exact without overflow: after `add`, when `other` is 0 every named slot counts exactly the
  unknown dispatches of its shader in both encoders.

So the log line `{shader:n[..]|..}` (no `+other`) is exact; with `+other:m` suffix, m unknown
dispatches went unnamed and each named n is a lower bound (another encoder of the head may have
put more of that shader into `other`). A dispatch whose hash is not a 16-hex digest goes to
`other` directly (one more unblamed dispatch; P1 holds, not modelled apart). With the flag off no
slot is ever filled, so `add` skips its slot scan (Rust: `other.culprits[0].unknown == 0`).
- P4 no reads of decision state: blame takes only (shader, unknown, why); the planner's fields
  are not inputs or outputs of the model (structural, mirrored by the Rust unit test
  `blame_names_the_unknown_dispatches_by_shader`, which checks decisions are unchanged).

Each mutant below must break one property (its negation is SAT).
Run: ~/formal-venv/bin/python scripts/formal/ccs_unknown_blame.py
"""
from z3 import And, BitVec, BitVecVal, Bool, BoolVal, If, Int, IntVal, Not, Or, Solver, sat, unsat

N, S, K, W = 5, 4, 3, 4  # dispatches per encoder, shaders, slots (CULPRITS is 8; K < S and K < N reach `other`), reason bits
ONE = IntVal(1)  # a dispatch's count in `blame`; `add` passes a slot's


def blame_n(state, shader, count, why, mutant):
    """One `blame_n` over a symbolic state: (slots[(named, shader, count, why)], other)."""
    slots, other = state
    new = []
    done = BoolVal(False)
    for named, s, c, w in slots:
        hit = And(Not(done), named, s == shader)
        if mutant == "first_free_only" or (mutant == "add_no_hit" and count is not ONE):
            hit = BoolVal(False)
        free = And(Not(done), Not(named))
        why_hit = why if mutant == "why_overwrite" else w | why
        new.append((
            Or(named, free),
            If(free, shader, s),
            If(hit, c + count, If(free, count, c)),
            If(hit, why_hit, If(free, why, w)),
        ))
        done = Or(done, hit, free)
    other = If(done, other, other if mutant == "drop_other" else other + count)
    return new, other


def empty():
    return [(BoolVal(False), IntVal(0), IntVal(0), BitVecVal(0, W)) for _ in range(K)], IntVal(0)


def encoder(tag, mutant):
    """N symbolic dispatches through `blame` (unknown ones only)."""
    state = empty()
    ds = []
    for i in range(N):
        shader, unknown, why = Int(f"{tag}s{i}"), Bool(f"{tag}u{i}"), BitVec(f"{tag}w{i}", W)
        ds.append((shader, unknown, why))
        blamed = Not(unknown) if mutant == "blame_known" else unknown
        slots, other = blame_n(state, shader, ONE, why, mutant)
        state = ([tuple(If(blamed, a, b) for a, b in zip(n, o)) for n, o in zip(slots, state[0])],
                 If(blamed, other, state[1]))
    domain = And(*[And(s >= 0, s < S) for s, _, _ in ds])
    return ds, state, domain


def add(a, b, mutant):
    """`EncoderHazards::add`: b's named slots through `blame_n`, then b's other."""
    state = a
    for named, s, c, w in b[0]:
        slots, other = blame_n(state, s, c, w, mutant)
        state = ([tuple(If(named, x, y) for x, y in zip(n, o)) for n, o in zip(slots, state[0])],
                 If(named, other, state[1]))
    slots, other = state
    return slots, other if mutant == "add_drops_other" else other + b[1]


def total(state):
    slots, other = state
    return sum(If(named, c, 0) for named, _, c, _ in slots) + other


def unknowns(ds):
    return sum(If(u, 1, 0) for _, u, _ in ds)


def count_of(ds, shader):
    return sum(If(And(u, s == shader), 1, 0) for s, u, _ in ds)


def why_of(ds, shader):
    acc = BitVecVal(0, W)
    for s, u, w in ds:
        acc = acc | If(And(u, s == shader), w, BitVecVal(0, W))
    return acc


def props(mutant):
    da, ea, dom_a = encoder("a", mutant)
    db, eb, dom_b = encoder("b", mutant)
    merged = add(ea, eb, mutant)
    p1 = And(total(ea) == unknowns(da), total(merged) == unknowns(da) + unknowns(db))
    p2 = And(*[
        And(
            Or(Not(named), And(c == count_of(da, s), w == why_of(da, s))),
            *[Or(Not(named), Not(ea[0][j][0]), ea[0][j][1] != s) for j in range(i + 1, K)],
        )
        for i, (named, s, c, w) in enumerate(ea[0])
    ])
    p3 = And(*[Or(Not(named), c <= count_of(da, s) + count_of(db, s)) for named, s, c, _ in merged[0]])
    p5 = Or(merged[1] != 0, And(*[Or(Not(named), c == count_of(da, s) + count_of(db, s)) for named, s, c, _ in merged[0]]))
    return And(dom_a, dom_b), {"P1 conservation": p1, "P2 exact per encoder": p2, "P3 merge bound": p3, "P5 exact without overflow": p5}


def check(mutant):
    domain, ps = props(mutant)
    broken = []
    for name, p in ps.items():
        s = Solver()
        s.add(domain, Not(p))
        r = s.check()
        if r == sat:
            broken.append(name)
        elif r != unsat:
            raise SystemExit(f"{mutant}: {name}: {r}")
    return broken


MUTANTS = ["drop_other", "first_free_only", "why_overwrite", "blame_known", "add_drops_other", "add_no_hit"]

if __name__ == "__main__":
    ok = True
    broken = check(None)
    print(f"model: {'PASS' if not broken else 'FAIL ' + ', '.join(broken)}")
    ok &= not broken
    killed = 0
    for m in MUTANTS:
        broken = check(m)
        killed += bool(broken)
        print(f"mutant {m}: {'killed by ' + ', '.join(broken) if broken else 'SURVIVED'}")
    print(f"{killed}/{len(MUTANTS)} mutants killed")
    raise SystemExit(0 if ok and killed == len(MUTANTS) else 1)
