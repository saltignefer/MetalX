#!/usr/bin/env python3
"""W12-167 VICTORY_METAL_HS_PENDING_FAST: formal check.

Two parts, both exhaustive and bounded:

1. Z3: the drain's decision (`metal_hs_pending_fast::route` composed with
   `cbv_wt::judge`) over every mode, record kind, liveness, cell state,
   retire count and pool memory. Proven (unsat of the negation):
   - off: no table record is ever looked up or taken (the base);
   - shadow: no table record is ever taken;
   - a taken table answer has the slot's key now, the key live, the retire
     count and the pool memory read before it resolved still current;
   - constant records route exactly as before the lever (all modes).

2. Explicit-state model check (TLC-style BFS over every interleaving) of one
   title slot with: title writes (new record, pending set) and the title
   thread's prepare (read retires and pool memory, resolve, publish the
   cell: two steps, so anything may interleave), pool remaps, section
   retires, view release (`forget`: table records die), the refresh-ahead
   helper rewriting the slot under the heaps lock, and the boundary drain.
   Invariants after every drain, for every mode:
   - NoStale:  the entry is exactly what the general path writes at that
     instant (answer of key, memory, retires; NULL for a dead key);
   - NoUAF:    no entry names a released view's resource;
   - NoLost:   the drain that clears a title write's pending flag writes
     that write's record (the slot's key then), never an earlier one's;
   - ShadowBase: shadow and off write exactly the general path's entry and
     the shadow comparison never reports a mismatch.

Every guard is then removed one at a time (negative mutations); each must
be caught by part 1 or part 2.

Usage: ~/formal-venv/bin/python scripts/formal/hs_pending_fast/check.py
Exit 0 when the model holds and every mutation is killed.
"""
from __future__ import annotations

import sys
from collections import deque

import z3

OFF, ON, SHADOW = 0, 1, 2
MODES = (OFF, ON, SHADOW)
GENERAL, TAKE, COMPARE = "general", "take", "compare"

GUARDS = ("key", "retires", "memory", "live", "shadow_no_take", "off_no_lookup",
          "prep_reads_first", "table_only")


# ---------------------------------------------------------------- the code
def route(mode, constant, table, live, mut=frozenset()):
    """metal_hs_pending_fast::route."""
    if constant:
        return TAKE
    if "off_no_lookup" in mut and mode == OFF and table and live:
        return TAKE
    if mode == OFF or (not table and "table_only" not in mut) or (not live and "live" not in mut):
        return GENERAL
    if mode == ON:
        return TAKE
    return TAKE if "shadow_no_take" in mut else COMPARE


def judge(cell, key, retires, memory, mut=frozenset()):
    """cbv_wt::judge on the cell read for `key` (`PrepCell::read`)."""
    if cell is None:
        return None
    ckey, cret, cmem, ans = cell
    if ckey != key and "key" not in mut:
        return None
    if cret != retires and "retires" not in mut:
        return None
    if cmem != memory and "memory" not in mut:
        return None
    return ans


# --------------------------------------------------------------- part 1: Z3
def z3_part(mut=frozenset()):
    """Returns the names of the properties that fail (empty: all proven)."""
    mode = z3.Int("mode")
    constant, table, live = z3.Bools("constant table live")
    has_cell = z3.Bool("has_cell")
    ckey, key, cret, ret, cmem, mem = z3.Ints("ckey key cret ret cmem mem")

    def z_route():
        r_take, r_gen, r_cmp = z3.IntVal(1), z3.IntVal(0), z3.IntVal(2)
        off_lookup = z3.And(mode == OFF, table, live) if "off_no_lookup" in mut else z3.BoolVal(False)
        tbl = z3.BoolVal(True) if "table_only" in mut else table
        lv = z3.BoolVal(True) if "live" in mut else live
        general = z3.Or(mode == OFF, z3.Not(tbl), z3.Not(lv))
        shadow_r = r_take if "shadow_no_take" in mut else r_cmp
        return z3.If(constant, r_take,
                     z3.If(off_lookup, r_take,
                           z3.If(general, r_gen, z3.If(mode == ON, r_take, shadow_r))))

    def z_ready():
        conds = [has_cell]
        if "key" not in mut:
            conds.append(ckey == key)
        if "retires" not in mut:
            conds.append(cret == ret)
        if "memory" not in mut:
            conds.append(cmem == mem)
        return z3.And(*conds)

    r = z_route()
    taken = z3.And(r == 1, z_ready())
    dom = z3.And(z3.Or(mode == OFF, mode == ON, mode == SHADOW), z3.Not(z3.And(constant, table)),
                 z3.Implies(constant, live))
    props = {
        "off_base": z3.Implies(z3.And(mode == OFF, z3.Not(constant)), r == 0),
        "shadow_never_takes_table": z3.Implies(z3.And(mode == SHADOW, z3.Not(constant)), r != 1),
        "taken_is_current": z3.Implies(z3.And(taken, z3.Not(constant)),
                                       z3.And(table, live, ckey == key, cret == ret, cmem == mem)),
        "constant_unchanged": z3.Implies(constant, r == 1),
        # Scope: only the records title threads offer (W12-39/W12-58) are
        # looked up; placed and other inline records stay the general path's.
        "scope_offered_only": z3.Implies(r != 0, z3.Or(constant, table)),
    }
    failed = []
    for name, prop in props.items():
        s = z3.Solver()
        s.add(dom, z3.Not(prop))
        if s.check() == z3.sat:
            failed.append(name)
    return failed


# ----------------------------------------------------- part 2: explicit BFS
KEYS = (1, 2, 3)          # 1: constant record, 2 and 3: table records
CONSTANT = {1}
MAX_MEM = 2               # pool memory versions 0..MAX_MEM
MAX_RET = 2               # section retire counts 0..MAX_RET
NULL = ("null",)


def answer(key, memory, retires):
    """The pure pass's own answer: a function of the record, the range's
    pool memory and the sections retired (what `judge` rests on)."""
    return ("pool", key, memory, retires)


def general_entry(key, live, memory, retires):
    """What the general path (or the pass) writes for `key` now."""
    if key is None:
        return NULL
    if key not in CONSTANT and not live[key]:
        return NULL
    return answer(key, memory, retires)


def bfs(mode, mut=frozenset(), limit=2_000_000):
    """Returns (violation or None, distinct states)."""
    # state: (slot_key, pending, live(tuple), mem, ret, cell, prep, entry, written_key, released)
    #   prep: None or (key, mem_read, ret_read) between the two prepare steps
    #   written_key: the key the last drain/helper wrote for (NoLost)
    #   released: keys whose view was released (resources gone)
    live0 = {k: True for k in KEYS}
    init = (None, False, tuple(sorted(live0.items())), 0, 0, None, None, NULL, None, frozenset())
    seen = {init}
    queue = deque([init])
    while queue:
        st = queue.popleft()
        slot_key, pending, live_t, mem, ret, cell, prep, entry, wkey, released = st
        live = dict(live_t)
        succ = []
        # Title writes a new record into the slot: pending, and its thread
        # starts preparing (read retires and memory first, then resolve).
        for k in KEYS:
            if k in CONSTANT or live[k]:
                if "prep_reads_first" in mut:
                    # Mutation: the answer resolved with state read later than
                    # the retire/memory snapshot it is published with.
                    succ.append((k, True, live_t, mem, ret, cell, (k, None, None), entry, wkey, released))
                else:
                    succ.append((k, True, live_t, mem, ret, cell, (k, mem, ret), entry, wkey, released))
        # Prepare publishes its cell (a write-through answer).
        if prep is not None:
            pk, pmem, pret = prep
            if pmem is None:  # mutation: snapshot taken after resolving
                # resolved against an earlier state, published with the current one
                for old_mem in range(0, mem + 1):
                    for old_ret in range(0, ret + 1):
                        stale = answer(pk, old_mem, old_ret)
                        succ.append((slot_key, pending, live_t, mem, ret, (pk, mem, ret, stale), None,
                                     entry, wkey, released))
            else:
                live_now = pk in CONSTANT or live[pk]
                if live_now:
                    succ.append((slot_key, pending, live_t, mem, ret,
                                  (pk, pmem, pret, answer(pk, pmem, pret)), None, entry, wkey, released))
                else:
                    succ.append((slot_key, pending, live_t, mem, ret, cell, None, entry, wkey, released))
        # A pool remap over the range, a section retiring.
        if mem < MAX_MEM:
            succ.append((slot_key, pending, live_t, mem + 1, ret, cell, prep, entry, wkey, released))
        if ret < MAX_RET:
            succ.append((slot_key, pending, live_t, mem, ret + 1, cell, prep, entry, wkey, released))
        # A view released: its table record dies, its resource is gone.
        for k in KEYS:
            if k not in CONSTANT and live[k]:
                nl = dict(live)
                nl[k] = False
                succ.append((slot_key, pending, tuple(sorted(nl.items())), mem, ret, cell, prep, entry, wkey,
                             released | {k}))
        # The refresh-ahead helper rewrites the slot under the heaps lock
        # (it writes what the pass resolves now; pending is the drain's).
        if slot_key is not None:
            succ.append((slot_key, pending, live_t, mem, ret, cell, prep,
                         general_entry(slot_key, live, mem, ret), wkey, released))
        # The boundary drain (under the heaps lock): hs_pending.
        if pending:
            base = general_entry(slot_key, live, mem, ret)
            constant = slot_key in CONSTANT
            r = route(mode, constant, slot_key not in CONSTANT, live[slot_key] if not constant else True, mut)
            new_entry = base
            if r in (TAKE, COMPARE):
                ready = judge(cell, slot_key, ret, mem, mut)
                if ready is not None and r == TAKE:
                    new_entry = ready
                elif ready is not None and r == COMPARE:
                    if ready != answer(slot_key, mem, ret):
                        return (f"ShadowMismatch mode={mode} state={st}", len(seen))
            # Invariants of the drain.
            if new_entry != base:
                return (f"NoStale mode={mode} wrote={new_entry} general={base} state={st}", len(seen))
            if new_entry != NULL and new_entry[1] in released and new_entry[1] not in CONSTANT:
                return (f"NoUAF mode={mode} wrote={new_entry} state={st}", len(seen))
            if new_entry != NULL and new_entry[1] != slot_key:
                return (f"NoLost mode={mode} wrote={new_entry} key={slot_key} state={st}", len(seen))
            if mode in (OFF, SHADOW) and new_entry != base:
                return (f"ShadowBase mode={mode} state={st}", len(seen))
            succ.append((slot_key, False, live_t, mem, ret, cell, prep, new_entry, slot_key, released))
        for nxt in succ:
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
            print(f"  bfs mode={['off', 'on', 'shadow'][mode]}: {states} distinct states, "
                  f"{'violation: ' + violation[:160] if violation else 'invariants hold'}")
        if violation:
            failures.append(f"bfs[{['off', 'on', 'shadow'][mode]}]: {violation.split(' ')[0]}")
    return failures


def main():
    print("W12-167 hs_pending fast: base model")
    base = run(verbose=True)
    if base:
        print("FAIL: base model violates:", base)
        return 1
    print("  z3: off_base, shadow_never_takes_table, taken_is_current, constant_unchanged, scope_offered_only: "
          "proven (negations unsat)")
    print("mutations (each guard removed alone):")
    survived = []
    for guard in GUARDS:
        failures = run(frozenset({guard}))
        status = "killed by " + "; ".join(failures) if failures else "SURVIVED"
        print(f"  {guard:18s} {status}")
        if not failures:
            survived.append(guard)
    if survived:
        print("FAIL: mutations survived:", survived)
        return 1
    print(f"OK: model holds; {len(GUARDS)}/{len(GUARDS)} mutations killed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
