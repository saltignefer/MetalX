"""W12-157: Z3 model of `VICTORY_METAL_XLATE_ROLLING_SITES` (metal_submit_plan.rs `IntervalSites`,
metal_render.rs `mark_interval_early`, `fill_compute_pass_plan`'s `IndirectSite`).

A title compute encoder runs dispatches 0..N in order, with title barriers (and helpers) between
some of them. An indirect dispatch reads its argument bytes through a translation that runs at a
point p(i) <= i of the encoder: right before its own dispatch (in place), at its interval's start
(base site), or, with the switch, at the site an earlier kept translation k opened right before
dispatch k (`IndirectSite`). Every such point is fenced from the dispatches before it (a barrier
on a concurrent encoder, the serial order otherwise): the translation sees every write of a
dispatch before p(i) and none of a dispatch at or after p(i). The guard (`HoistGuard` and the
overlap guard) is the listed write set of each dispatch, or unknown.

Locations are names (Metal or title addresses); `same[a][b]` says names a and b map the same section
bytes (another title view or Metal wrapper of one section), any symmetric reflexive relation. A
dispatch physically hits i's arguments when one of its written names maps bytes one of i's argument
names maps. An encoder's guard is `safe` (`metal_ccs_hazards::hoist_sees_aliases`: backed, or every
store proven the sole name of its bytes) when it compares the physical bytes; otherwise names only.
Rolling sites open only on a safe guard.

Proved for every encoder of N dispatches over M byte locations (symbolic barrier, indirect,
unknown-writer, unlisted-argument flags, write sets and argument locations):

- P1 fresh arguments: no dispatch j with p(i) <= j < i writes (or may write, if unknown) the
  argument names of i; with a safe guard, nor the argument bytes under any other name.
- P1a aliases: a translation that joins a rolling site never moves past a write of its argument
  bytes through another mapping of their section, whatever the guard.
- P2 barriers: p(i) never precedes the title barrier (or helper) that starts i's interval.
- P3 no loss: every translation the base rule moves to a site still moves under the switch, and
  the base rule's own plan (switch off) satisfies P1 and P2 too.
- P5 no new exposure: with a guard that is not safe, the switch changes no translation's point.
- P4 same title order: dispatches are never reordered (structural: the plan only places
  translation steps; `a_rolling_site_translates_in_place_and_takes_later_ones`).

Each mutant below must break one property (its negation is SAT).
Run: ~/formal-venv/bin/python scripts/formal/xlate_rolling_sites.py
"""
import sys

from z3 import And, Bool, BitVec, BitVecVal, BoolVal, If, IntVal, Not, Or, Solver, sat, unsat

N, M = 6, 3  # dispatches, byte locations


def symbols(tag):
    bar = [Bool(f"{tag}bar{i}") for i in range(N)]  # a title barrier or helper right before i
    ind = [Bool(f"{tag}ind{i}") for i in range(N)]  # i is an indirect (translated) dispatch
    unk = [Bool(f"{tag}unk{i}") for i in range(N)]  # i's accesses cannot all be listed
    unlisted = [Bool(f"{tag}arg{i}") for i in range(N)]  # i's argument bytes cannot be named
    writes = [BitVec(f"{tag}w{i}", M) for i in range(N)]
    args = [BitVec(f"{tag}a{i}", M) for i in range(N)]
    raw = [[Bool(f"{tag}same{a}_{b}") for b in range(M)] for a in range(M)]
    same = [[BoolVal(True) if a == b else raw[min(a, b)][max(a, b)] for b in range(M)] for a in range(M)]
    safe = Bool(f"{tag}safe")
    return bar, ind, unk, unlisted, writes, args, same, safe


def bit(v, k):
    return (v & BitVecVal(1 << k, M)) != BitVecVal(0, M)


def by_name(sym, j, i):
    writes, args = sym[4], sym[5]
    return (writes[j] & args[i]) != BitVecVal(0, M)


def by_bytes(sym, j, i):
    writes, args, same = sym[4], sym[5], sym[6]
    return Or([And(bit(writes[j], a), bit(args[i], b), same[a][b]) for a in range(M) for b in range(M)])


def plan(sym, rolling, mutant=None):
    """`mark_interval_early` + `fill_compute_pass_plan`: p(i) for each dispatch, and its interval start."""
    bar, ind, unk, unlisted, writes, args, same, safe = sym
    start = IntVal(0)  # where the guard starts collecting (`collected`)
    interval = IntVal(0)  # the start of the title barrier interval
    site = IntVal(0)  # the open site's point
    is_open, closed = BoolVal(False), BoolVal(False)
    rolled_site = BoolVal(False)  # the open site was opened by a kept translation
    points, intervals, early, rolled = [], [], [], []
    sees = BoolVal(False) if mutant == "safe_guard_by_name" else safe
    may_roll = BoolVal(rolling) if mutant == "rolling_without_alias_safety" else And(BoolVal(rolling), safe)
    for i in range(N):
        reset = bar[i] if i else BoolVal(False)
        start = If(reset, IntVal(i), start)
        interval = If(reset, IntVal(i), interval)
        if mutant != "barrier_keeps_site":
            is_open = And(Not(reset), is_open)
            closed = And(Not(reset), closed)
            rolled_site = And(Not(reset), rolled_site)
        # The guard: every dispatch from `start` to i lists its writes and none meets i's args.
        clean = BoolVal(True)
        for j in range(i):
            unknown = BoolVal(False) if mutant == "ignore_unknown" else unk[j]
            hit = Or(unknown, If(sees, by_bytes(sym, j, i), by_name(sym, j, i)))
            clean = And(clean, Or(IntVal(j) < start, Not(hit)))
        hoistable = And(clean, Not(unlisted[i]))
        if mutant == "ignore_guard":
            hoistable = Not(unlisted[i])
        joins = And(ind[i], hoistable, Not(closed))
        restart = And(ind[i], Not(joins), may_roll)
        # A site opens at the interval's start (base) or at a kept translation (rolling).
        site = If(And(joins, Not(is_open)), interval, site)
        point = If(joins, site, IntVal(i))
        if mutant == "join_at_interval_start":
            point = If(joins, interval, IntVal(i))
        points.append(point)
        intervals.append(interval)
        early.append(joins)
        rolled.append(And(joins, rolled_site))
        closed = If(joins, closed, If(restart, BoolVal(False), If(ind[i], is_open, closed)))
        is_open = Or(is_open, joins, restart)
        site = If(restart, IntVal(i), site)
        rolled_site = Or(restart, rolled_site)
        guard_from = IntVal(i + 1) if mutant == "skip_site_dispatch" else IntVal(i)
        if mutant != "restart_keeps_guard":
            start = If(restart, guard_from, start)
    return points, intervals, early, rolled


def fresh(sym, points, physical=False, only=None):
    ind, unk = sym[1], sym[2]
    props = []
    for i in range(N):
        for j in range(i):
            hit = Or(unk[j], by_bytes(sym, j, i) if physical else by_name(sym, j, i))
            moved = ind[i] if only is None else And(ind[i], only[i])
            props.append(Not(And(moved, points[i] <= IntVal(j), hit)))
    return And(props)


def in_interval(sym, points, intervals):
    return And([Or(Not(sym[1][i]), points[i] >= intervals[i]) for i in range(N)])


def holds(prop):
    s = Solver()
    s.add(Not(prop))
    return s.check() == unsat


def properties(mutant=None):
    sym = symbols("x")
    safe = sym[7]
    points, intervals, early, rolled = plan(sym, True, mutant)
    base_points, base_intervals, base_early, _ = plan(sym, False)
    return {
        "P1": And(fresh(sym, points), Or(Not(safe), fresh(sym, points, physical=True))),
        "P1a": fresh(sym, points, physical=True, only=rolled),
        "P2": in_interval(sym, points, intervals),
        "P3": And(And([Or(Not(b), r) for b, r in zip(base_early, early)]),
                  fresh(sym, base_points), in_interval(sym, base_points, base_intervals),
                  Or(Not(safe), fresh(sym, base_points, physical=True))),
        "P5": Or(safe, And([p == q for p, q in zip(points, base_points)])),
    }


MUTANTS = {
    # The guard skips the site's own dispatch, which runs after the joined translations.
    "skip_site_dispatch": "P1",
    # A joined translation goes to the interval's start instead of the kept one's site.
    "join_at_interval_start": "P1",
    # A dispatch whose accesses cannot be listed counts as writing nothing.
    "ignore_unknown": "P1",
    # A translation joins whatever the guard says.
    "ignore_guard": "P1",
    # A title barrier does not close the open site: a joiner crosses it.
    "barrier_keeps_site": "P2",
    # Rolling sites open on a guard that compares names only (a plain `INDIRECT_INTERVAL=1`
    # encoder, or a forced one with no backing proof): a joiner moves past a store through
    # another mapping of its argument bytes' section.
    "rolling_without_alias_safety": "P1a",
    # The safe guard compares names, not the section bytes behind them.
    "safe_guard_by_name": "P1",
}


def main():
    ok = True
    for name, prop in properties().items():
        good = holds(prop)
        ok &= good
        print(f"{name}: {'proved' if good else 'FAILED'}")
    # Keeping the guard's start across a restart only refuses more: it must stay safe.
    conservative = properties("restart_keeps_guard")
    stays = all(holds(conservative[p]) for p in ("P1", "P1a", "P2"))
    ok &= stays
    print(f"restart_keeps_guard stays safe: {stays}")
    killed = 0
    for mutant, prop in MUTANTS.items():
        dead = not holds(properties(mutant)[prop])
        killed += dead
        ok &= dead
        print(f"mutant {mutant}: {'killed' if dead else 'SURVIVED'} by {prop}")
    print(f"{killed}/{len(MUTANTS)} mutants killed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
