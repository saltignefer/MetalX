"""W12-198: model check of `VICTORY_METAL_INDIRECT_BATCH_V2`.

The switch gives every plain serial title compute encoder the serial batching rule:
`compute_indirect_batches` (metal_submit_plan.rs) with `prove_backing`, then
`metal_indirect_batch_v2::verified` drops any group it cannot prove again. A group's indirect
members past its head run their translation at the head, so each must read the bytes it would
have read right before its own dispatch.

Model. Names are buffer views (Metal address, title address) over physical bytes:
  n0 (g0, t0) -> p0 and n1 (g1, t1) -> p1 are sole names of their bytes;
  n2 (g2, t2) and n3 (g3, t3) are two views of p2 (another Metal wrapper AND another title view:
  neither name overlaps the other, the bytes are the same).
A dispatch is direct or indirect; an indirect one names its argument bytes and maybe a count buffer,
or names nothing (unlisted arguments). Its store probe lists names, or fails (unknown writer).
`prove_backing` turns a list with a name that is not the sole name of its bytes into unknown. A title
barrier before a dispatch, or a helper after it, is a boundary. Ground truth: a moved translation of
member n of group [s, e) is fresh iff no dispatch s <= j < n may store to the physical bytes of n's
arguments or count (an unknown writer may store anywhere; a helper or barrier in between orders
writes the plan cannot see), and n's arguments are named.

Properties:
- P1 fresh (zero stale arguments, zero missed RAW): every group the pipeline keeps moves only fresh
  translations, including count buffers, aliased backing and unknown writers.
- P2 mismatch=0: the independent check never refuses a group the planner formed.
- P3 checker soundness (Z3, N=6, arbitrary planner output): a group the check accepts is fresh,
  given that every listed store is the sole name of its bytes (what `prove_backing` guarantees) or
  is refused for its missing title.
- P4 no title reordering: structural, the plan only moves translation steps (`grouped` grids turn
  `Indirect` into `Direct` inside the range; dispatch order is the op order).

Planner: exhaustive for N=3 (every encoder of the domain below, TLC-style), seeded random for N=4..6.
Each mutant must break P1, P2 or P3.
Run: ~/formal-venv/bin/python scripts/formal/indirect_batch_v2/check.py
"""
import itertools
import random
import sys

NAMES = 4
GPU = [0, 1, 2, 3]
TITLE = [0, 1, 2, 3]
PHYS = [0, 1, 2, 2]
SOLE = [sum(1 for m in range(NAMES) if PHYS[m] == PHYS[n]) == 1 for n in range(NAMES)]

# Dispatch: (indirect, args, probe, boundary_before, boundary_after)
#   indirect: False / True; args: None (unlisted) or tuple of names (args, maybe count)
#   probe: None (unknown) or tuple of written names
ARGS = [None] + [(a,) for a in range(NAMES)] + [(a, 1) for a in range(NAMES)]
PROBES = [None, ()] + [(w,) for w in range(NAMES)]
BOUND = [(False, False), (True, False), (False, True)]


def dispatch_domain():
    for bb, ba in BOUND:
        for probe in PROBES:
            yield (False, None, probe, bb, ba)
            for args in ARGS:
                yield (True, args, probe, bb, ba)


def overlaps(a, b, m):
    if m.get("gpu_only_overlap"):
        return GPU[a] == GPU[b]
    return GPU[a] == GPU[b] or TITLE[a] == TITLE[b]


def accesses_of(encoder, m):
    """`compute_batch_accesses` with `prove_backing`, as `ComputeBatchAccess` dicts."""
    out = []
    for indirect, args, probe, bb, ba in encoder:
        unknown_args = indirect and args is None
        writes = None if probe is None else list(probe)
        if writes is not None and not m.get("no_prove_backing") and not all(SOLE[w] for w in writes):
            writes = None
        if m.get("unknown_as_empty") and writes is None:
            writes = []
        a = list(args) if indirect and args is not None else None
        if a is not None and m.get("ignore_count"):
            a = a[:1]
        unl = unknown_args and not m.get("unlisted_args_inside")
        out.append(dict(args=a, writes=writes, bb=(bb or unl) and not m.get("ignore_bb"),
                        ba=(ba or unl) and not m.get("ignore_ba"), indirect=indirect))
    return out


def plan(acc, m):
    """`compute_indirect_batches` (exact off, no unproven backing: the V2 call)."""
    batches, opened, last, count, writes = [], None, 0, 0, []

    def close():
        nonlocal opened, count, writes
        if opened is not None and count > 1:
            batches.append((opened, last + 1))
        opened, count, writes = None, 0, []

    for n, a in enumerate(acc):
        if a["bb"] and opened is not None:
            close()
        if a["indirect"] and (a["args"] is not None or m.get("unlisted_args_inside")):
            args = a["args"] or []
            if opened is not None and not m.get("no_writer_split"):
                seen = writes[-1:] if m.get("window_one") else writes
                if any(overlaps(x, w, m) for x in args for w in seen):
                    close()
            if opened is None:
                opened = n
            last = n
            count += 1
        if opened is not None:
            if a["writes"] is not None and not a["ba"]:
                if not (m.get("indirect_writes_only") and not a["indirect"]):
                    writes.extend(a["writes"])
            else:
                close()
    close()
    if m.get("no_recheck"):
        return batches
    kept = []
    for s, e in batches:
        ok = True
        for n in range(s + 1, e):
            if not acc[n]["indirect"] or acc[n]["args"] is None:
                continue
            args = acc[n]["args"]
            crossed = acc[s:n]
            if any(c["ba"] or c["writes"] is None or any(overlaps(x, w, m) for x in args for w in c["writes"])
                   for c in crossed) or any(c["bb"] for c in acc[s + 1:n + 1]):
                ok = False
        if ok:
            kept.append((s, e))
    return kept


def verified(acc, groups, m):
    """`metal_indirect_batch_v2::verified`; returns (kept, mismatches)."""
    kept, bad = [], 0
    for s, e in groups:
        ok = True
        for n in range(s + 1, e):
            a = acc[n]
            if not a["indirect"]:
                continue
            if a["args"] is None:
                continue  # `moved_fresh`: nothing named to read
            args = a["args"]
            lo = s + 1 if m.get("v_skip_head") else s
            for c in acc[lo:n]:
                if (c["ba"] and not m.get("v_skip_ba")) or (c["writes"] is None and not m.get("v_skip_unknown")):
                    ok = False
                elif c["writes"] is not None and any(overlaps(x, w, m) for x in args for w in c["writes"]):
                    ok = False
            hi = n if m.get("v_bb_excl_n") else n + 1
            if not m.get("v_skip_bb") and any(c["bb"] for c in acc[s + 1:hi]):
                ok = False
        if ok:
            kept.append((s, e))
        else:
            bad += 1
    return kept, bad


def fresh(encoder, s, n):
    """Ground truth: member n's translation moved to s reads what it read at n."""
    indirect, args, _, _, _ = encoder[n]
    if not indirect:
        return True
    if args is None:
        return False
    phys = {PHYS[x] for x in args}
    for j in range(s, n):
        _, _, probe, bb, ba = encoder[j]
        if ba or probe is None or any(PHYS[w] in phys for w in probe):
            return False
    return not any(encoder[j][3] for j in range(s + 1, n + 1))


def run_encoder(encoder, m):
    acc = accesses_of(encoder, m)
    groups = plan(acc, m)
    kept, bad = verified(acc, groups, {k: v for k, v in m.items() if k.startswith("v_") or k == "gpu_only_overlap"})
    if bad:
        return "P2"
    for s, e in kept:
        if any(not fresh(encoder, s, n) for n in range(s + 1, e)):
            return "P1"
    return None


def check_planner(m, exhaustive_n=3, samples=60000, seed=198):
    domain = list(dispatch_domain())
    cases = 0
    for encoder in itertools.product(domain, repeat=exhaustive_n):
        cases += 1
        bad = run_encoder(encoder, m)
        if bad:
            return bad, encoder, cases
    rng = random.Random(seed)
    for _ in range(samples):
        encoder = tuple(rng.choice(domain) for _ in range(rng.randint(4, 6)))
        cases += 1
        bad = run_encoder(encoder, m)
        if bad:
            return bad, encoder, cases
    return None, None, cases


def check_verifier_z3(m, n=6):
    """P3 by Z3: any group [0, n) the check accepts moves only fresh translations."""
    from z3 import And, Bool, Implies, Int, Not, Or, Solver, sat

    s = Solver()
    ind = [Bool(f"ind{j}") for j in range(n)]
    named = [Bool(f"named{j}") for j in range(n)]
    arg = [Int(f"arg{j}") for j in range(n)]
    has_cnt = [Bool(f"hc{j}") for j in range(n)]
    cnt = [Int(f"cnt{j}") for j in range(n)]
    unknown = [Bool(f"unk{j}") for j in range(n)]
    wr = [[Bool(f"w{j}_{k}") for k in range(NAMES)] for j in range(n)]
    untitled = [Bool(f"ut{j}") for j in range(n)]  # a listed store with no title: any bytes
    bb = [Bool(f"bb{j}") for j in range(n)]
    ba = [Bool(f"ba{j}") for j in range(n)]
    for j in range(n):
        s.add(arg[j] >= 0, arg[j] < NAMES, cnt[j] >= 0, cnt[j] < NAMES)
        # Premise (`prove_backing`): every titled listed store is the sole name of its bytes.
        if not m.get("v_no_sole_premise"):
            for k in range(NAMES):
                if not SOLE[k]:
                    s.add(Not(wr[j][k]))

    def name_eq(x, k, f):
        return Or(*[And(x == a, f(a, k)) for a in range(NAMES)])

    def arg_hits(j, k, rel):
        return Or(name_eq(arg[j], k, rel), And(has_cnt[j], name_eq(cnt[j], k, rel)))

    check_rel = (lambda a, k: GPU[a] == GPU[k]) if m.get("gpu_only_overlap") else \
        (lambda a, k: GPU[a] == GPU[k] or TITLE[a] == TITLE[k])
    phys_rel = lambda a, k: PHYS[a] == PHYS[k]

    accept, stale = [], []
    for t in range(1, n):
        lo = 1 if m.get("v_skip_head") else 0
        crossed_ok = []
        for c in range(lo, t):
            ok = [Not(untitled[c])] if not m.get("v_skip_untitled") else []
            if not m.get("v_skip_ba"):
                ok.append(Not(ba[c]))
            if not m.get("v_skip_unknown"):
                ok.append(Not(unknown[c]))
            hits = [And(wr[c][k], arg_hits(t, k, check_rel) if not m.get("ignore_count")
                        else name_eq(arg[t], k, check_rel)) for k in range(NAMES)]
            ok.append(Not(Or(*hits)))
            crossed_ok.append(And(*ok))
        hi = t if m.get("v_bb_excl_n") else t + 1
        no_bb = [] if m.get("v_skip_bb") else [Not(bb[c]) for c in range(1, hi)]
        accept.append(Implies(And(ind[t], named[t]), And(*(crossed_ok + no_bb))))
        truly = []
        for c in range(0, t):
            truly.append(Or(ba[c], unknown[c], untitled[c],
                            Or(*[And(wr[c][k], arg_hits(t, k, phys_rel)) for k in range(NAMES)])))
        truly += [bb[c] for c in range(1, t + 1)]
        stale.append(And(ind[t], named[t], Or(*truly)))
    s.add(And(*accept), Or(*stale))
    return s.check() == sat


PLANNER_MUTANTS = {
    "M1 no split at a writer of the arguments": {"no_writer_split": True, "no_recheck": True},
    "M2 count buffer not compared": {"ignore_count": True},
    "M3 stores not proven sole names (no prove_backing)": {"no_prove_backing": True},
    "M4 unknown writer taken as storing nothing": {"unknown_as_empty": True},
    "M5 title barrier before a dispatch ignored": {"ignore_bb": True},
    "M6 helper after a dispatch ignored": {"ignore_ba": True},
    "M7 stores of direct dispatches not collected": {"indirect_writes_only": True, "no_recheck": True},
    "M8 only the last crossed store compared": {"window_one": True, "no_recheck": True},
    "M9 unlisted arguments joined to a batch": {"unlisted_args_inside": True},
    "M10 planner and check compare Metal names only (+ no prove_backing)": {"gpu_only_overlap": True, "no_prove_backing": True},
}
VERIFIER_MUTANTS = {
    "V1 check accepts an untitled store": {"v_skip_untitled": True},
    "V2 check ignores a helper after a crossed dispatch": {"v_skip_ba": True},
    "V3 check ignores an unknown writer": {"v_skip_unknown": True},
    "V4 check ignores a barrier between": {"v_skip_bb": True},
    "V5 check skips the head's own stores": {"v_skip_head": True},
    "V6 check misses a barrier right before the member": {"v_bb_excl_n": True},
    "V7 check ignores the count buffer": {"ignore_count": True},
    "V8 check without the sole-name premise": {"v_no_sole_premise": True},
}


def main():
    failures = 0
    bad, enc, cases = check_planner({})
    print(f"P1+P2 base pipeline: {cases} encoders, {'VIOLATED ' + bad + ' ' + str(enc) if bad else 'hold'}")
    failures += bool(bad)
    p3 = check_verifier_z3({})
    print(f"P3 base check (Z3, N=6): {'VIOLATED' if p3 else 'unsat: holds'}")
    failures += p3
    killed = 0
    for name, m in PLANNER_MUTANTS.items():
        bad, enc, cases = check_planner(m, samples=20000)
        print(f"  {name}: {'killed (' + bad + ') by ' + str(enc) if bad else 'SURVIVED'}")
        killed += bool(bad)
    for name, m in VERIFIER_MUTANTS.items():
        k = check_verifier_z3(m)
        print(f"  {name}: {'killed (P3 sat)' if k else 'SURVIVED'}")
        killed += k
    total = len(PLANNER_MUTANTS) + len(VERIFIER_MUTANTS)
    print(f"mutants killed: {killed}/{total}")
    if failures or killed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
