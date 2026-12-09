#!/usr/bin/env python3
"""W12-188 VICTORY_METAL_HS_PENDING_V2: formal check.

The pending drain (`boundary_slots`, `hs_pending`) writes a pending pool
alias buffer slot the way the pure pass writes a plan slot
(`MetalBackend::pending_v2_slot`): it reads the range's pool memory M0,
resolves the record, answers it from a lean page/section kept for the drain
(the page while the registry generation is the one it was read under, the
section while its span is live), writes the entry with `pure_write` (pool
index kept) and publishes a Pool stamp (K, M0).

Two parts, both exhaustive and bounded:

1. Z3:
   - the decision (`metal_hs_pending_v2::decide`) over every mode, outcome
     and `DIRECT_PIN=shadow`: off never leaves the general path, shadow never
     writes, only a pool (or pinned, pin shadow off) answer is taken;
   - the stamp lemma over arbitrary timelines of remaps: a Pool stamp
     (K, M0) that holds later (memory now == M0) names exactly the answer
     for the memory now, given M0 is read before the page is used and a
     kept page is used only while the registry generation is the one it
     was read under (a remap moves both).

2. Explicit-state BFS over every interleaving of one slot with: title
   writes (constant, table, placed and texture records; pending set,
   `note_title_write`), remaps of the slot's range and elsewhere (registry
   generation), view release (the table record dies), section retirement
   (under the heaps lock: never during a drain; nulls and invalidates the
   slots the pool index names), and the drain itself in steps (take the
   pending set, optionally an earlier slot of the same drain fills the lean
   page, read M0 and resolve, page and section, write and publish), with
   title events between every step. Invariants, every state, every mode:
   - NoUAF:        no entry names a retired section;
   - NoStaleHeld:  whenever the stamp holds for the slot's record now, the
                   entry is the answer for that record and memory now;
   - NoLost:       a title write is never left unwritten without the slot
                   pending (outside a drain);
   - Quiescent:    a drain write no event raced equals the general path's;
   - ShadowBase:   off and shadow write exactly the general path's entry,
                   and shadow reports no mismatch unless something raced.

Each guard is then removed alone (negative mutations); each must be caught
by part 1 or part 2.

Usage: ~/formal-venv/bin/python scripts/formal/hs_pending_v2/check.py
Exit 0 when the model holds and every mutation is killed.
"""
from __future__ import annotations

import sys
from collections import deque

import z3

OFF, ON, SHADOW = 0, 1, 2
MODES = (OFF, ON, SHADOW)
MODE_NAMES = ("off", "on", "shadow")

GUARDS = (
    "m0_first",          # M0 read before the page is used
    "regen_check",       # a kept page used only under the generation it was read with
    "stamp_m0",          # the stamp holds by M0, not the memory at the write
    "stamp_key_read",    # the stamp names the record resolved, not the slot's record at the write
    "live_check",        # a dead table record is not resolved
    "refuse_texture",    # a texture is the general path's
    "pool_index",        # pure_write keeps the pool index (retirement finds the slot)
    "run_per_drain",     # the lean run (page, section) lives for one drain; sections asked span_live
    "heaps_lock",        # no section retires during a drain
    "take_first",        # the pending set is taken before the slots are written
    "shadow_no_write",   # shadow never writes
    "off_no_v2",         # off is the general path
    "pin_shadow",        # DIRECT_PIN=shadow: pinned answers are the general path's
)

# ------------------------------------------------------------- the decision
GENERAL, TAKE, COMPARE = 0, 1, 2
# outcomes
NO_VIEW, REFUSED, POOL, PINNED = 0, 1, 2, 3


def decide(mode, outcome, pin_shadow, mut=frozenset()):
    """metal_hs_pending_v2::decide."""
    if mode == OFF and "off_no_v2" not in mut:
        return GENERAL
    if outcome in (NO_VIEW, REFUSED):
        return GENERAL
    if outcome == PINNED and pin_shadow and "pin_shadow" not in mut:
        return GENERAL
    if mode == SHADOW and "shadow_no_write" not in mut:
        return COMPARE
    return TAKE


def z3_part(mut=frozenset()):
    """Returns the names of the properties that fail (empty: all proven)."""
    failed = []
    # (a) the decision, exhaustively through Z3 over a symbolic table.
    mode, outcome = z3.Ints("mode outcome")
    pin_shadow = z3.Bool("pin_shadow")
    table = {}
    for m in MODES:
        for o in (NO_VIEW, REFUSED, POOL, PINNED):
            for p in (False, True):
                table[(m, o, p)] = decide(m, o, p, mut)
    d = z3.Int("d")
    rows = [z3.Implies(z3.And(mode == m, outcome == o, pin_shadow == p), d == v) for (m, o, p), v in table.items()]
    dom = z3.And(z3.Or([mode == m for m in MODES]), z3.Or([outcome == o for o in (NO_VIEW, REFUSED, POOL, PINNED)]), *rows)
    props = {
        "off_general": z3.Implies(mode == OFF, d == GENERAL),
        "shadow_no_take": z3.Implies(mode == SHADOW, d != TAKE),
        "take_only_answers": z3.Implies(d == TAKE, z3.Or(outcome == POOL, z3.And(outcome == PINNED, z3.Not(pin_shadow)))),
        "refused_general": z3.Implies(z3.Or(outcome == NO_VIEW, outcome == REFUSED), d == GENERAL),
        "pin_shadow_general": z3.Implies(z3.And(outcome == PINNED, pin_shadow), d == GENERAL),
    }
    for name, prop in props.items():
        s = z3.Solver()
        s.add(dom, z3.Not(prop))
        if s.check() == z3.sat:
            failed.append(name)

    # (b) the stamp lemma over timelines. mem(t), regen(t): a remap of the
    # range moves both; regen never goes back.
    mem = z3.Function("mem", z3.IntSort(), z3.IntSort())
    regen = z3.Function("regen", z3.IntSort(), z3.IntSort())
    t1, t2 = z3.Ints("t1 t2")
    axioms = [
        z3.ForAll([t1, t2], z3.Implies(z3.And(t1 <= t2, regen(t1) == regen(t2)), mem(t1) == mem(t2))),
        z3.ForAll([t1, t2], z3.Implies(t1 <= t2, regen(t1) <= regen(t2))),
        z3.ForAll([t1, t2], z3.Implies(t1 <= t2, mem(t1) <= mem(t2))),
    ]
    # t0: M0 read; tf: the page read (fill); tc: the page used; tw: the
    # write and stamp; tl: a later boundary where the stamp holds.
    t0, tf, tc, tw, tl = z3.Ints("t0 tf tc tw tl")
    cached = z3.Bool("cached")
    # Base: M0 is read before the page is used (a fresh fill happens then).
    if "m0_first" not in mut:
        order = [tf <= tc, tc <= tw, tw <= tl, t0 <= tc]
    else:
        order = [tf <= tc, tc <= tw, tw <= tl, tc <= t0, t0 <= tw]
    fresh = z3.Implies(z3.Not(cached), tf == tc)
    use_ok = z3.Implies(cached, regen(tf) == regen(tc)) if "regen_check" not in mut else z3.BoolVal(True)
    m0 = mem(t0)
    stamp_mem = m0 if "stamp_m0" not in mut else mem(tw)
    answer_mem = mem(tf)
    holds = mem(tl) == stamp_mem
    lemma = z3.Implies(holds, answer_mem == mem(tl))
    s = z3.Solver()
    s.add(*axioms, *order, fresh, use_ok, z3.Not(lemma))
    if s.check() == z3.sat:
        failed.append("stamp_lemma")
    return failed


# ----------------------------------------------------- part 2: explicit BFS
KEYS = (1, 2, 3, 4)   # 1 constant, 2 table (can die), 3 placed, 4 texture
POOL_KEYS = (1, 2, 3)
MAX_MEM, MAX_GEN, MAX_RET = 2, 3, 2
NULL = ("null",)


def answer(key, memv, retv):
    if key == 4:
        return ("tex", 4)
    return ("pool", key, memv, retv)


def general_entry(key, live2, mem, ret):
    """What the general path writes for `key` now."""
    if key == 0 or (key == 2 and not live2):
        return NULL
    return answer(key, mem, ret)


def holds(stamp, key, mem):
    return stamp is not None and stamp[0] == key and stamp[1] == mem


def bfs(mode, mut=frozenset(), limit=3_000_000):
    """Returns (violation or None, distinct states)."""
    # state: (key, pending, dirty, live2, mem, gen, ret, entry, stamp, pidx, drain, run)
    # drain: None or (phase, K, M0, gen0, live0, cache_page, ans)
    #   phase: 'fill' (an earlier slot may fill the page), 'resolve', 'page', 'm0late', 'write'
    #   cache_page: None or (gen_read, mem_read)
    # run: the section kept across drains (mutation run_per_drain only): None or ret
    init = (0, False, False, True, 0, 0, 0, NULL, None, False, None, None)
    seen = {init}
    queue = deque([init])
    v2 = mode != OFF or "off_no_v2" in mut

    def check(st):
        key, pending, dirty, live2, mem, gen, ret, entry, stamp, pidx, drain, run = st
        if entry[0] == "pool" and entry[3] != ret:
            return "NoUAF"
        if drain is None and holds(stamp, key, mem) and entry != answer(key, mem, ret):
            return "NoStaleHeld"
        if drain is None and dirty and not pending:
            return "NoLost"
        return None

    while queue:
        st = queue.popleft()
        key, pending, dirty, live2, mem, gen, ret, entry, stamp, pidx, drain, run = st
        succ = []

        def title_events():
            out = []
            for k in KEYS:
                if k == 2 and not live2:
                    continue
                # note_title_write: a stamp for another record is withdrawn.
                nstamp = stamp if stamp is not None and stamp[0] == k else None
                out.append((k, True, True, live2, mem, gen, ret, entry, nstamp, pidx, drain, run))
            if mem < MAX_MEM and gen < MAX_GEN:
                out.append((key, pending, dirty, live2, mem + 1, gen + 1, ret, entry, stamp, pidx, drain, run))
            if gen < MAX_GEN:
                out.append((key, pending, dirty, live2, mem, gen + 1, ret, entry, stamp, pidx, drain, run))
            if live2:
                out.append((key, pending, dirty, False, mem, gen, ret, entry, stamp, pidx, drain, run))
            # Section retirement takes the heaps lock: never during a drain.
            if ret < MAX_RET and (drain is None or "heaps_lock" in mut):
                if pidx:
                    out.append((key, pending, dirty, live2, mem, gen, ret + 1, NULL, None, False, drain, run))
                else:
                    out.append((key, pending, dirty, live2, mem, gen, ret + 1, entry, stamp, pidx, drain, run))
            return out

        succ.extend(title_events())

        def general_write(pending_now):
            """The general path, at one instant (no stamp for a pool slot)."""
            e = general_entry(key, live2, mem, ret)
            return (key, pending_now, False, live2, mem, gen, ret, e, None, e[0] == "pool", None,
                    run if "run_per_drain" in mut else None)

        if drain is None and pending:
            # take_pending, then the held test.
            npend = pending if "take_first" in mut else False
            if holds(stamp, key, mem):
                succ.append((key, npend, False, live2, mem, gen, ret, entry, stamp, pidx, None, run))
            elif not v2 or key == 0:
                succ.append(general_write(npend))
            else:
                succ.append((key, npend, dirty, live2, mem, gen, ret, entry, stamp, pidx,
                             ("fill", key, None, None, None, None, None), run))
        elif drain is not None:
            phase, K, M0, gen0, live0, page, ans = drain
            # Mutation take_first: the pending set is cleared only when the drain ends.
            end_pending = False if "take_first" in mut else pending

            def end(nentry, nstamp, npidx, ndirty, nrun):
                return (key, end_pending, ndirty, live2, mem, gen, ret, nentry, nstamp, npidx, None,
                        nrun if "run_per_drain" in mut else None)

            if phase == "fill":
                # An earlier slot of this drain may have read the page now.
                succ.append((key, pending, dirty, live2, mem, gen, ret, entry, stamp, pidx,
                             ("resolve", K, M0, gen0, live0, None, None), run))
                succ.append((key, pending, dirty, live2, mem, gen, ret, entry, stamp, pidx,
                             ("resolve", K, M0, gen0, live0, (gen, mem), None), run))
            elif phase == "resolve":
                m0 = None if "m0_first" in mut else mem
                dead = K == 2 and not live2 and "live_check" not in mut
                texture = K == 4 and "refuse_texture" not in mut
                if dead or texture:
                    # Left to the general path, which writes the record read at the take.
                    e = general_entry(K, live2, mem, ret)
                    succ.append(end(e, None, e[0] == "pool", dirty and key != K, run))
                else:
                    succ.append((key, pending, dirty, live2, mem, gen, ret, entry, stamp, pidx,
                                 ("page", K, m0, gen, live2, page, None), run))
            elif phase == "page":
                if page is not None and (page[0] == gen or "regen_check" in mut):
                    pm = page[1]
                else:
                    pm = mem
                if run is not None and "run_per_drain" in mut:
                    rv = run
                else:
                    rv = ret
                # The pass's pool answer (a texture reaches here only with refuse_texture removed).
                a = ("pool", K, pm, rv)
                nxt = "m0late" if M0 is None else "write"
                succ.append((key, pending, dirty, live2, mem, gen, ret, entry, stamp, pidx,
                             (nxt, K, M0, gen0, live0, page, a), rv))
            elif phase == "m0late":
                succ.append((key, pending, dirty, live2, mem, gen, ret, entry, stamp, pidx,
                             ("write", K, mem, gen0, live0, page, ans), run))
            elif phase == "write":
                raced = key != K or mem != M0 or gen != gen0 or live2 != live0
                ndirty = dirty and key != K
                general = general_entry(K, live2, mem, ret)
                if mode == SHADOW and "shadow_no_write" not in mut:
                    if not raced and general != ans:
                        return (f"ShadowFalseMismatch mode={MODE_NAMES[mode]} state={st}", len(seen))
                    succ.append(end(general, None, general[0] == "pool", ndirty, run))
                else:
                    if (mode == OFF or mode == SHADOW) and ans != general:
                        return (f"ShadowBase mode={MODE_NAMES[mode]} wrote={ans} general={general} state={st}", len(seen))
                    if not raced and ans != general:
                        return (f"Quiescent mode={MODE_NAMES[mode]} wrote={ans} general={general} state={st}", len(seen))
                    skey = key if "stamp_key_read" in mut else K
                    smem = mem if "stamp_m0" in mut else M0
                    npidx = "pool_index" not in mut
                    succ.append(end(ans, (skey, smem), npidx, ndirty, run))

        for nxt in succ:
            why = check(nxt)
            if why:
                return (f"{why} mode={MODE_NAMES[mode]} state={nxt}", len(seen))
            if nxt not in seen:
                seen.add(nxt)
                if len(seen) > limit:
                    return ("state limit", len(seen))
                queue.append(nxt)
    return (None, len(seen))


def run(mut=frozenset(), verbose=False):
    failures = []
    z = z3_part(mut)
    if z:
        failures.append(f"z3: {', '.join(z)}")
    for mode in MODES:
        violation, states = bfs(mode, mut)
        if verbose:
            print(f"  bfs mode={MODE_NAMES[mode]}: {states} distinct states, "
                  f"{'violation: ' + violation[:200] if violation else 'invariants hold'}")
        if violation:
            failures.append(f"bfs[{MODE_NAMES[mode]}]: {violation.split(' ')[0]}")
    return failures


def main():
    print("W12-188 hs_pending v2: base model")
    base = run(verbose=True)
    if base:
        print("FAIL: base model violates:", base)
        return 1
    print("  z3: off_general, shadow_no_take, take_only_answers, refused_general, pin_shadow_general, "
          "stamp_lemma: proven (negations unsat)")
    print("mutations (each guard removed alone):")
    survived = []
    for guard in GUARDS:
        failures = run(frozenset({guard}))
        status = "killed by " + "; ".join(failures) if failures else "SURVIVED"
        print(f"  {guard:16s} {status}")
        if not failures:
            survived.append(guard)
    if survived:
        print("FAIL: mutations survived:", survived)
        return 1
    print(f"OK: model holds; {len(GUARDS)}/{len(GUARDS)} mutations killed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
