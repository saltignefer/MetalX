#!/usr/bin/env python3
"""W12-172 VICTORY_METAL_PURE_WRITE_FAST, proved with Z3 and an exhaustive
interleaving check, with mutation kills.

The lever (`crates/victory-gpu/src/backend/metal_pure_write_fast.rs`) reads
a pool slot once (`plan`) and then writes it (`apply`), where the off path
asks `pure_kept` and then runs `rewrite` (`metal/pure_slots.rs`). Both
paths make the same writes through the same functions
(`PoolRanges::set_pool_fast_memo`, `ViewTables::set_if_changed`,
`write_entry`); what differs is the decision. Three parts:

A  Decision equivalence (Z3, one symbolic slot and answer; the entry is
   its three words, `gpu_va`, `texture_view_id`, `metadata`): the plan is
   none exactly when the off path takes the general write; its `kept` is
   `pure_kept`; its `push`, `written` and `live` predict what the off path's
   `set_pool_fast_memo` and entry write do. The stamps may be withdrawn (a
   title write) between the plan and `apply`, never published (that holds
   the heaps lock): `apply` asks `keep_pool_publications` again and on a
   refusal rewrites as the off path does when `pure_kept` refuses.

B  Invalidation reachability (Z3, inductive). For one symbolic slot, every
   transition (texture -> pool and direct -> pool by the general write,
   pool(P1) -> pool(P1) and pool(P1) -> pool(P2) by the fused rewrite, a
   long range either way, another writer, pool -> null by a retirement, any
   page list compaction) keeps
     I1  a short range is listed under its page (`PoolRanges::lists`),
     I2  a long range is in the long set with its own bounds (the set
         answers `overlapping` by the bounds it stores),
     I3  a pool entry has its `pool_marked` bit and its range;
   and I1 to I3 make `PoolRanges::affected` (what a remap asks) name every
   slot whose range overlaps the change, and a retirement of the section a
   pool entry names reach the slot through its bit.

C  Publication order (exhaustive interleavings): the writer's steps for a
   rewrite (stamp withdrawal: epoch 0, revision bump; entry: length 0,
   address, length; publication: fields, epoch, revision bump) against a
   reader's `SlotStamp::holds_scoped` (revision, epoch, key and range,
   epoch, revision), its entry read (address, then length), and the same
   validation again. A stamp that holds for an answer (old or new) was read
   while the entry was that answer, whole (at the reader's second epoch
   read); holds for the new answer implies the entry read after it is the
   whole new entry. A stamp that holds for the old answer says nothing of
   an entry read after it: the reader may see the old address and the new
   length (the interleaving is reachable, and checked to be), and such an
   entry read is used only when the second validation holds at the same
   revision, which every torn read fails.

Every mutation must give a counterexample (sat / a violating interleaving).

usage: check.py
"""

import itertools
import sys

from z3 import (And, Array, Bool, BoolSort, If, Implies, Int, IntSort, Not, Or, Select, Solver, Store, sat,
                unsat)

PAGE = 1 << 16


def valid(lo, hi):
    return lo < hi


def short(lo, hi):
    return hi - lo <= PAGE


def page(lo):
    return lo / PAGE  # Z3 integer division (floor for non-negatives)


# ---------------------------------------------------------------- part A

def part_a(mut=None):
    """unsat: the fused decision is the off path's, for every slot and answer."""
    # The slot.
    e_va, e_tv, e_meta = Int("e_va"), Int("e_tv"), Int("e_meta")
    rlo, rhi, rkey = Int("rlo"), Int("rhi"), Int("rkey")
    marked = Bool("marked")
    tables, tab = Bool("tables"), Int("tab")
    # The stamps at the plan, and at `apply` (the off path's kept check).
    stamp_same, shadow_made, shadow_same = Bool("stamp_same"), Bool("shadow_made"), Bool("shadow_same")
    stamp_now, shadow_now = Bool("stamp_now"), Bool("shadow_now")
    # The answer.
    a_key, a_va, a_bytes, a_eva, a_etv, a_emeta, a_tab = (Int(n) for n in
                                                          ("a_key", "a_va", "a_bytes", "a_eva", "a_etv", "a_emeta", "a_tab"))
    keep = Bool("keep")
    pre = And(rlo >= 0, rhi >= 0, a_va >= 0, a_bytes >= 0, e_va >= 0, e_tv >= 0, e_meta >= 0,
              # Between the plan and `apply` a stamp may only be withdrawn.
              Implies(stamp_now, stamp_same), Implies(shadow_now, shadow_same))
    has_range = valid(rlo, rhi)
    eq_entry = And(e_va == a_eva, e_tv == a_etv, e_meta == a_emeta)
    null_entry = And(e_va == 0, e_tv == 0, e_meta == 0)
    nlo, nhi = a_va, a_va + a_bytes
    stamps_plan = And(stamp_same, Or(Not(shadow_made), shadow_same))
    stamps = And(stamp_now, Or(Not(shadow_made), shadow_now))

    # Off: `pure_kept` (pool_slot_indexed and keep_pool_publications), then
    # `pure_write`'s fast branch, else the general write.
    off_kept = And(keep, eq_entry, a_bytes != 0, rlo == nlo, rhi == nhi, rkey == a_key, marked,
                   Or(Not(tables), tab == a_tab), stamps, has_range)
    off_pool = And(has_range, marked)
    off_written = And(Not(off_kept), off_pool, Not(eq_entry))
    off_live = And(off_written, Not(null_entry))
    # `set_pool_fast_memo` from a valid old range.
    same = And(rlo == nlo, rhi == nhi)
    smf_push = If(Not(valid(nlo, nhi)), False,
                  If(same, False,
                     If(And(short(rlo, rhi), short(nlo, nhi)), page(rlo) != page(nlo),
                        short(nlo, nhi))))
    off_push = And(Not(off_kept), off_pool, smf_push)

    # Fused: `plan`.
    plan_some = And(has_range, marked)
    t_ok = Or(Not(tables), tab == a_tab)
    s_ok = stamps_plan
    p_eq = eq_entry
    p_null = null_entry
    k_key = rkey == a_key
    if mut == "A1_kept_ignores_tables":
        t_ok = True
    if mut == "A2_kept_ignores_shadow":
        s_ok = stamp_same
    if mut == "A5_kept_ignores_key":
        k_key = True
    if mut == "A7_entry_ignores_view":
        p_eq = And(e_va == a_eva, e_meta == a_emeta)
    if mut == "A9_null_ignores_view":
        p_null = And(e_va == 0, e_meta == 0)
    planned_kept = And(keep, p_eq, a_bytes != 0, rlo == nlo, rhi == nhi, k_key, t_ok, s_ok)
    # `apply`: `keep_pool_publications` again; a refusal is a rewrite.
    recheck = And(stamp_now, Or(Not(shadow_made), shadow_now))
    if mut == "A8_apply_ignores_recheck":
        recheck = True
    p_kept = And(planned_kept, recheck)
    p_page_old, p_page_new = page(rlo), page(nlo)
    if mut == "A3_push_by_section":
        p_page_old, p_page_new = rlo / (4 * PAGE), nlo / (4 * PAGE)
    pushes = If(Or(Not(valid(nlo, nhi)), same), False,
                And(short(nlo, nhi), Not(And(short(rlo, rhi), p_page_old == p_page_new))))
    p_push = And(Not(p_kept), pushes)
    p_written = And(Not(p_kept), Not(p_eq))
    p_live = And(p_written, Not(p_null))
    if mut == "A4_live_ignores_null":
        p_live = p_written
    if mut == "A6_plan_ignores_bit":
        plan_some = has_range

    differs = Or(
        plan_some != off_pool,
        And(plan_some, p_kept != off_kept),
        And(plan_some, p_written != off_written),
        And(plan_some, p_live != off_live),
        And(plan_some, p_push != off_push),
        # Shadow checks the plan alone against `pure_kept`: equal with no race.
        And(plan_some, stamp_now == stamp_same, shadow_now == shadow_same, planned_kept != off_kept),
    )
    s = Solver()
    s.add(pre, differs)
    return s.check()


# ---------------------------------------------------------------- part B

def listed_ok(lo, hi, inlist):
    return Implies(And(valid(lo, hi), short(lo, hi)), Select(inlist, page(lo)))


def inv(st):
    lo, hi, inlist, inlong, marked, pool = st
    held, llo, lhi = inlong
    return And(lo >= 0, hi >= 0,
               listed_ok(lo, hi, inlist),
               Implies(And(valid(lo, hi), Not(short(lo, hi))), And(held, llo == lo, lhi == hi)),
               Implies(pool, And(marked, valid(lo, hi))))


def state(tag):
    long = (Bool(f"long{tag}"), Int(f"llo{tag}"), Int(f"lhi{tag}"))
    return (Int(f"lo{tag}"), Int(f"hi{tag}"), Array(f"list{tag}", IntSort(), BoolSort()), long,
            Bool(f"marked{tag}"), Bool(f"pool{tag}"))


def long_update(inlong, record):
    """`SlotRanges::update(slot, record)`: the slot's bounds, or none."""
    some, nlo, nhi = record
    held, llo, lhi = inlong
    return If(some, True, False), If(some, nlo, llo), If(some, nhi, lhi)


def long_if(cond, a, b):
    return tuple(If(cond, x, y) for x, y in zip(a, b))


def set_counted(st, nlo, nhi, mut=None):
    """`PoolRanges::set_counted(Some((nlo, nhi)))` (none when empty)."""
    held = st[3][0]
    lo, hi, inlist, inlong, marked, pool = st
    new_valid = valid(nlo, nhi)
    lo2, hi2 = If(new_valid, nlo, 0), If(new_valid, nhi, 0)
    same = Or(And(valid(lo, hi), new_valid, lo == nlo, hi == nhi), And(Not(valid(lo, hi)), Not(new_valid)))
    is_long = And(new_valid, Not(short(nlo, nhi)))
    long2 = long_if(Or(same, Not(Or(And(valid(lo, hi), Not(short(lo, hi))), is_long))), inlong,
                    long_update(inlong, (is_long, nlo, nhi)))
    if mut == "B8_general_keeps_old_bounds":
        long2 = long_if(And(held, is_long), inlong, long2)
    push = And(Not(same), new_valid, short(nlo, nhi), Or(Not(valid(lo, hi)), Not(short(lo, hi)), page(lo) != page(nlo)))
    inlist2 = If(push, Store(inlist, page(nlo), True), inlist)
    return lo2, hi2, inlist2, long2


def set_pool_fast_memo(st, nlo, nhi, mut=None):
    """From a valid old range (the plan's precondition)."""
    lo, hi, inlist, inlong, marked, pool = st
    if mut == "B2_fused_never_pushes":
        return If(valid(nlo, nhi), nlo, 0), If(valid(nlo, nhi), nhi, 0), inlist, inlong
    held = inlong[0]
    fallback = set_counted(st, nlo, nhi)
    same = And(lo == nlo, hi == nhi)
    os_, ns_ = short(lo, hi), short(nlo, nhi)
    po, pn = page(lo), page(nlo)
    if mut == "B1_fused_same_section_no_push":
        po, pn = lo / (4 * PAGE), nlo / (4 * PAGE)
    push = And(Not(same), ns_, Not(And(os_, po == pn)))
    update = long_update(inlong, (Not(ns_), nlo, nhi))
    if mut == "B7_long_keeps_old_bounds":
        update = long_if(held, inlong, update)
    long2 = long_if(Or(same, And(os_, ns_)), inlong, update)
    if mut == "B5_fused_ignores_long":
        long2 = inlong
    inlist2 = If(push, Store(inlist, page(nlo), True), inlist)
    fast = (nlo, nhi, inlist2, long2)
    use_fallback = Not(valid(nlo, nhi))
    return tuple(long_if(use_fallback, f, g) if isinstance(f, tuple) else If(use_fallback, f, g)
                 for f, g in zip(fallback, fast))


def transitions(st, mut=None):
    """(name, guard, next state) of slot `st` for one symbolic answer."""
    lo, hi, inlist, inlong, marked, pool = st
    nlo, nhi = Int("nlo"), Int("nhi")
    q = Int("q")
    rng = And(nlo >= 0, nhi >= 0)
    out = []
    # texture -> pool, direct -> pool, fresh: the general write (Index::Full).
    g = set_counted(st, nlo, nhi, mut)
    marked_g = True if mut != "B3_general_forgets_bit" else marked
    out.append(("general_to_pool", And(rng, valid(nlo, nhi)), (*g, marked_g, True)))
    # pool -> pool by the fused rewrite (plan some: a valid range and the bit).
    f = set_pool_fast_memo(st, nlo, nhi, mut)
    out.append(("fused_pool_to_pool", And(rng, valid(lo, hi), marked, valid(nlo, nhi)), (*f, marked, True)))
    # An empty answer: the range goes, so the entry is no pool entry the index needs.
    out.append(("fused_to_empty", And(rng, valid(lo, hi), marked, Not(valid(nlo, nhi))), (*f, marked, False)))
    # Another writer (texture, direct, null): its range goes, the bit stays.
    o = set_counted(st, 0, 0)
    out.append(("other_writer", True, (*o, marked, False)))
    # pool -> null by a retirement: the bit goes, the range may stay.
    out.append(("retire_null", True, (lo, hi, inlist, inlong, False, False)))
    # Compaction of page q's list (`push_page`): the slots whose range starts there.
    keep_q = And(valid(lo, hi), short(lo, hi), page(lo) == q)
    if mut == "B4_compact_by_end_page":
        keep_q = And(valid(lo, hi), short(lo, hi), page(hi - 1) == q)
    out.append(("compact", q >= 0, (lo, hi, Store(inlist, q, And(Select(inlist, q), keep_q)), inlong, marked, pool)))
    return out


def affected_finds(st, at, ln, mut=None):
    """`PoolRanges::affected(&[(at, ln)])` names the slot."""
    lo, hi, inlist, inlong, marked, pool = st
    end = at + ln
    first = If(at - (PAGE - 1) > 0, at - (PAGE - 1), 0) / PAGE
    if mut == "B6_affected_no_lookback":
        first = at / PAGE
    last = (end - 1) / PAGE
    overlaps = And(lo < end, hi > at)
    in_pages = And(short(lo, hi), page(lo) >= first, page(lo) <= last, Select(inlist, page(lo)))
    # The long set answers by the bounds it holds, not the slot's range.
    held, llo, lhi = inlong
    in_long = And(held, llo < end, lhi > at)
    return And(valid(lo, hi), overlaps, Or(in_pages, And(Not(short(lo, hi)), in_long)))


def part_b(mut=None):
    """unsat: every transition keeps the invariant, and the invariant finds every slot."""
    st = state("")
    for name, guard, nxt in transitions(st, mut):
        s = Solver()
        s.add(inv(st), guard, Not(inv(nxt)))
        if s.check() == sat:
            return sat, name
    # A remap of [at, at + ln) asks `affected`; a retirement of a pool entry's section reaches it by its bit.
    at, ln = Int("at"), Int("ln")
    lo, hi, inlist, inlong, marked, pool = st
    s = Solver()
    s.add(inv(st), at >= 0, ln > 0, valid(lo, hi), lo < at + ln, hi > at, Not(affected_finds(st, at, ln, mut)))
    if s.check() == sat:
        return sat, "remap_misses"
    s = Solver()
    s.add(inv(st), pool, Not(marked))
    if s.check() == sat:
        return sat, "retire_misses"
    return unsat, None


# ---------------------------------------------------------------- part C

OLD, NEW = "old", "new"


def writer_steps(mut=None):
    """The rewrite's stores in order (the off path's and the fused path's alike)."""
    withdraw = [("epoch", 0), ("rev", "+")]
    if mut == "C3_withdraw_no_revision":
        withdraw = [("epoch", 0)]
    entry = [("meta", 0), ("va", NEW), ("meta", NEW)]
    publish = [("fields", NEW), ("epoch", 1), ("rev", "+")]
    if mut == "C1_publish_before_entry":
        return withdraw + publish + entry
    if mut == "C2_no_withdrawal":
        return entry + publish
    if mut == "C4_withdraw_after_entry":
        return entry + withdraw + publish
    return withdraw + entry + publish


READER = ["r1", "e1", "fields", "e2", "r2", "va", "meta", "e3", "r3"]


def part_c(mut=None):
    """None: every interleaving keeps the property; else a bad one."""
    w = writer_steps(mut)
    n, m = len(w), len(READER)
    torn_seen = False
    for picks in itertools.combinations(range(n + m), m):
        mem = {"epoch": 1, "rev": 0, "fields": OLD, "va": OLD, "meta": OLD}
        seen = {}
        wi = ri = 0
        for t in range(n + m):
            if t in picks:
                what = READER[ri]
                ri += 1
                seen[what] = mem["rev" if what[0] == "r" else "epoch" if what[0] == "e" else what]
                if what == "e2":
                    seen["entry_at_e2"] = (mem["va"], mem["meta"])
            else:
                key, val = w[wi]
                wi += 1
                if val == "+":
                    mem[key] += 1
                else:
                    mem[key] = val
        holds = seen["e1"] != 0 and seen["e2"] == seen["e1"] and seen["r1"] == seen["r2"]
        if not holds:
            continue
        entry = (seen["va"], seen["meta"])
        if seen["fields"] == NEW and entry != (NEW, NEW):
            return picks, "holds new over an unfinished entry"
        if seen["entry_at_e2"] != (seen["fields"], seen["fields"]):
            return picks, f"holds {seen['fields']} while the entry is {seen['entry_at_e2']}"
        # Validated old, then the old address and the new length: possible,
        # and the second validation must refuse it.
        if seen["fields"] == OLD and entry == (OLD, NEW):
            torn_seen = True
        again = seen["e3"] == seen["e1"] and (mut == "C5_revalidate_epoch_only" or seen["r3"] == seen["r1"])
        if again and entry != (seen["fields"], seen["fields"]):
            return picks, f"validated {seen['fields']} twice around the entry {entry}"
    if mut is None and not torn_seen:
        return (), "the old-stamp torn read is not reachable: the model lost the race it guards"
    return None


# ---------------------------------------------------------------- runs

RUNS = [
    ("A", None, "holds"),
    ("A", "A1_kept_ignores_tables", "breaks"),
    ("A", "A2_kept_ignores_shadow", "breaks"),
    ("A", "A3_push_by_section", "breaks"),
    ("A", "A4_live_ignores_null", "breaks"),
    ("A", "A5_kept_ignores_key", "breaks"),
    ("A", "A6_plan_ignores_bit", "breaks"),
    ("A", "A7_entry_ignores_view", "breaks"),
    ("A", "A8_apply_ignores_recheck", "breaks"),
    ("A", "A9_null_ignores_view", "breaks"),
    ("B", None, "holds"),
    ("B", "B1_fused_same_section_no_push", "breaks"),
    ("B", "B2_fused_never_pushes", "breaks"),
    ("B", "B3_general_forgets_bit", "breaks"),
    ("B", "B4_compact_by_end_page", "breaks"),
    ("B", "B5_fused_ignores_long", "breaks"),
    ("B", "B6_affected_no_lookback", "breaks"),
    ("B", "B7_long_keeps_old_bounds", "breaks"),
    ("B", "B8_general_keeps_old_bounds", "breaks"),
    ("C", None, "holds"),
    ("C", "C1_publish_before_entry", "breaks"),
    ("C", "C2_no_withdrawal", "breaks"),
    ("C", "C3_withdraw_no_revision", "breaks"),
    ("C", "C4_withdraw_after_entry", "breaks"),
    ("C", "C5_revalidate_epoch_only", "breaks"),
]


def main():
    failed = 0
    for part, mut, expect in RUNS:
        if part == "A":
            r = part_a(mut)
            got, why = ("breaks" if r == sat else "holds" if r == unsat else "unknown"), ""
        elif part == "B":
            r, where = part_b(mut)
            got, why = ("breaks" if r == sat else "holds"), (f" at {where}" if where else "")
        else:
            bad = part_c(mut)
            got, why = ("breaks", f" ({bad[1]})") if bad else ("holds", "")
        ok = got == expect
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {part} {mut or 'model':<32} {got}{why}; expected {expect}")
    print(f"{len(RUNS) - failed}/{len(RUNS)} as expected")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
