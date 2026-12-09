#!/usr/bin/env python3
"""W12-210: model of VICTORY_METAL_DIRECT_INDIRECT_COMPUTE (metal_render/direct_indirect.rs,
the compute encoder loop of metal_render.rs, and translate_indirect in
crates/victory-metal/src/indirect.metal).

A title producer writes the three group counts of a dispatch into its buffer B. Off, the
encoder translates them (a kernel reads B, bounds the grid, writes scratch S) and the consumer
dispatches from S; on a concurrent encoder a fence stands before and after the translation.
`1` lets an eligible consumer dispatch from B itself and leaves the translation out.
`shadow` encodes as off, the eligible translations tagged.

Part A (Z3, words as integers in [0, 2^32)): the translation of one live dispatch record.
  IDENTITY     T(r) == r exactly when x <= 2^20, y, z <= 65535 and some axis is 0 or
               x*y*z <= 2^24 (the records a direct dispatch runs as the translation does);
               PRODUCT_LEMMA turns the kernel's divisions into the product bound.
  TAG_EXACT    a tagged record bumps clamps[13] exactly when T(r) != r: the shadow's
               `direct_indirect_wide_x_seen` counts the records `1` would run differently.
  TAG_PARITY   the tag changes neither the record written nor clamps[0..12].
Part B (Z3): one dispatch's facts and the encoder's route.
  FAIL_CLOSED  Direct only for mode 1, an open gate, one record, no count buffer, a stride of
               at least 12 bytes in whole words, a 4-aligned record whole inside an addressed
               buffer whose guest mapping the submission refreshed (not stale: a failed or
               busy refresh keeps the recorded allocation), a translation of its own (not
               batched, hoisted or hazard-ordered), no replacement kernels after it, and no
               reader of its translation (particle probe workload counts, light tracing).
  PROFILE_LIVE the frame profile reads no translation that holds `1` back: a dispatch eligible
               but for it goes direct (timing runs set VICTORY_METAL_FRAME_PROFILE=1).
  EXACT        a Direct dispatch whose record lies in the IDENTITY region launches exactly
               the grids off launches (same count, same groups, from the same bytes).
  METAL_VALID  a Direct dispatch's indirect read is one Metal accepts (aligned, in bounds).
Part C (exhaustive): encoder plans of up to 4 title ops (direct dispatches, eligible and
  other indirect dispatches, title barriers) on serial and concurrent encoders, each
  indirect dispatch with a producer before it or before the encoder and maybe a later
  writer of its B, with and without the title's barriers. The plan mirrors
  `fill_compute_pass_plan`, the encoding mirrors the loop with the switch's three arms.
  ORDER        every pair off orders, `1` orders: producer before the read of B, the read of B
               before a later writer (RAW and WAR on B; WAW is the title's, unchanged), and
               the consumer's own accesses against every other op.
  PARITY       `shadow` encodes exactly the steps off does, whatever its gate says.
  SAVED        `direct_indirect_barriers_saved` is exactly the fences `1` leaves out, on serial,
               concurrent and every-dispatch-fenced encoders (`fence_each_dispatch`).
  REVERT       steps whose direct dispatches are put back before the handoff (`revert`: the
               translation, a fence, the dispatch from it; `fence_each_dispatch` again on
               every-dispatch-fenced encoders) order every pair of translations and dispatches
               off orders.
Part D (Z3, frames in [0, 2^64)): the gate, kept by `1` and `shadow`. Events (dropped work, failed submissions,
  bounded sampled records) arrive on any thread between plans; a plan latches each event it
  has not latched at its own frame (`GateState::plan`), saturating at u64::MAX.
  GATE         Direct at plan frame c only when c >= QUIET and every event before that plan
               lies QUIET frames back from the first plan after it (two plans a <= b, events
               before a and between a and b, every event not only the last).
  FRAME_GAP    plans at frame 10, a drop, the next plan at 501: frames 501..740 are shut.
  SATURATE     a drop latched within QUIET of u64::MAX shuts every later frame, u64::MAX too.
  RECHECK      a dispatch planned Direct leaves its translation out at its step only when the
               events seen at its plan and there (`confirm`) are the same, and reaches the bridge
               direct only when those seen right before the handoff (`handoff`) are too:
               plan_epoch == confirm_epoch == handoff_epoch.
  REPLAY       a list whose recording dropped work shuts the gate QUIET frames from the first
               plan after each submission of it, not only after its recording (`ListDrops`).
  FIRST_SAMPLE the first frame the gate opens after the start is a sample frame.
  STEADY       W12-221: drops that keep coming at most QUIET - 1 frames apart keep the gate shut
               from the first to QUIET frames past the plan that latched the last; it then opens.
  RESET        a reset list that records clean stops renewing: the gate opens QUIET frames after
               the plan that latched the last submission of it while it still held the drop.
  SHADOW_GATE  W12-221: `shadow` notes every event to the same gate (`note_drop`, `note_bounded`,
               `ListDrops::replay`, refused passes), so its `dispatches_saved` at a plan is exactly
               what `1` routes direct there, for every event history (W12-210d's shadow counted
               every eligible dispatch: 80,597 saved where `1` dispatched 295).
  SITES        each gate event bumps exactly one `direct_indirect_drop_<site>` counter: their sum
               is the events the gate saw (a clean list's submission is neither).
  HAZARD_CAUSE a dispatch skipped for hazard facts names exactly one cause (ordered encoder,
               batch head, translation hoisted), and no other skip names one.
Part F (exhaustive and source): W12-221b, `shadow` against `1` past the plan.
  SHADOW_HANDOFF a dispatch `1` routes direct `shadow` routes `Shadow`, through the same confirm
               and handoff checks: for every gate and an event never, before the confirm or between
               the confirm and the handoff, `shadow`'s saved and skipped_drop are `1`'s.
  SHADOW_TAGS  `shadow` tags exactly the records `1` tags (none on an open unsampled frame, where
               `1` runs no translation), so a record the translation bounds shuts `shadow`'s gate
               exactly when it shuts `1`'s.
  NOTE_DROP_SRC the source of `note_drop_with` notes a drop under `shadow` and `1` and not off, and
               the Rust test that pins it is a live `#[test]`; `note_drop` itself is the one line
               handing `mode()` to it, and that test checks that line and calls `note_drop`.

Residual (stated, not proved): a record outside IDENTITY that no sample saw (a producer we
translate wrongly without dropping anything, or a consumer first run between samples) is run
as asked. That is why `1` stays off by default and `shadow` must show wide_x_seen == 0 first.

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python scripts/formal/direct_indirect_compute/check.py
"""
import itertools
import re
import sys
from pathlib import Path

from z3 import And, Bool, BoolVal, If, Int, Not, Or, Solver, sat, unsat

MAX_AXIS = 65535
WIDE_X = 1 << 20
MAX_GROUPS = 1 << 24
QUIET = 240
SAMPLE = 16
OFF, SHADOW, ON = 0, 1, 2


# ---------------------------------------------------------------- Part A: the kernel
def bv(v):
    return v


def ULE(a, b):
    return a <= b


def UDiv(a, b):
    return a / b


def word(s, name):
    """A 32-bit word. The kernel only compares, takes minima and divides, so
    unbounded integers in [0, 2^32) are its exact semantics."""
    v = Int(name)
    s.add(v >= 0, v < 1 << 32)
    return v


def umin(a, b):
    return If(ULE(a, b), a, b)


def translate(rec, mutant=None):
    """translate_indirect for a live dispatch record: (grid, changed)."""
    x, y, z = rec
    wide = MAX_AXIS if mutant == "x_bound_65535" else WIDE_X
    g = [umin(a, bv(MAX_AXIS)) for a in rec]
    g[0] = If(ULE(x, bv(wide)), x, g[0])
    allnz = And(g[0] != 0, g[1] != 0, g[2] != 0)
    b0 = umin(g[0], bv(MAX_GROUPS))
    r1 = UDiv(bv(MAX_GROUPS), b0)
    b1 = umin(g[1], r1)
    r2 = UDiv(r1, b1)
    b2 = umin(g[2], r2)
    h = [If(allnz, b, a) for a, b in zip(g, [b0, b1, b2])]
    changed = Or([h[a] != rec[a] for a in range(3)])
    zero = And(changed, Or([a == 0 for a in h]))
    return [If(zero, bv(0), a) for a in h], changed


def in_bounds(rec):
    """The IDENTITY region, its product bound as the kernel's divisions (PRODUCT_LEMMA)."""
    x, y, z = rec
    n = bv(MAX_GROUPS)
    return And(ULE(x, bv(WIDE_X)), ULE(y, bv(MAX_AXIS)), ULE(z, bv(MAX_AXIS)),
               Or(x == 0, y == 0, z == 0, And(ULE(y, UDiv(n, x)), ULE(z, UDiv(UDiv(n, x), y)))))


def product_lemma():
    """For nonzero axes in range: y <= N/x and z <= (N/x)/y exactly when x*y*z <= N."""
    from z3 import Ints
    x, y, z = Ints("x y z")
    s = Solver()
    s.add(x >= 1, x <= WIDE_X, y >= 1, y <= MAX_AXIS, z >= 1, z <= MAX_AXIS)
    s.add(And(y <= MAX_GROUPS / x, z <= (MAX_GROUPS / x) / y) != (x * y * z <= MAX_GROUPS))
    return s.check()


def kernel_counters(rec, count_work, mutant=None):
    """clamps[0], the work-count gate, clamps[13] for one live dispatch record."""
    grid, changed = translate(rec, mutant)
    tagged = (count_work & 8) != 0
    if mutant == "tag_outside_clamp":
        direct = If(tagged, 1, 0)
    else:
        direct = If(And(changed, tagged), 1, 0)
    work_on = count_work != 0 if mutant == "tag_gate_nonzero" else (count_work & 1) != 0
    return grid, If(changed, 1, 0), work_on, direct


def part_a(prop, mutant=None):
    if prop == "PRODUCT_LEMMA":
        return product_lemma()
    s = Solver()
    rec = [word(s, n) for n in "xyz"]
    grid, changed = translate(rec, mutant)
    if prop == "IDENTITY":
        same = And([grid[a] == rec[a] for a in range(3)])
        s.add(same != in_bounds(rec))
    elif prop == "TAG_EXACT":
        for cw in (8, 9):
            _, _, _, direct = kernel_counters(rec, cw, mutant)
            s.push()
            s.add((direct == 1) != Or([grid[a] != rec[a] for a in range(3)]))
            if s.check() == sat:
                return sat
            s.pop()
        return unsat
    elif prop == "TAG_PARITY":
        bad = []
        for cw in (0, 1):
            g0, c0, w0, _ = kernel_counters(rec, cw, mutant)
            g1, c1, w1, _ = kernel_counters(rec, cw | 8, mutant)
            bad.append(Or(Or([g0[a] != g1[a] for a in range(3)]), c0 != c1, BoolVal(w0) != BoolVal(w1)))
        s.add(Or(bad))
    return s.check()


# ---------------------------------------------------------------- Part B: eligibility
def eligible(f, mutant=None):
    """direct_indirect::eligible with an open gate; True: may go direct."""
    conds = []
    if mutant != "skip_count_check":
        conds.append(Not(f["counted"]))
    if mutant != "skip_multi_check":
        conds.append(f["max"] == 1)
    if mutant != "allow_short_stride":
        conds += [f["stride"] >= 12, f["stride"] % 4 == 0]
    if mutant != "skip_offset_align":
        conds.append(f["off"] % 4 == 0)
    if mutant != "skip_window_bound":
        conds.append(f["off"] + 12 <= f["len"])
    conds += [f["gpu"], f["translated"]]
    if mutant != "allow_stale":
        conds.append(Not(f["stale"]))
    if mutant != "skip_ambient":
        conds.append(Not(f["ambient"]))
    if mutant != "allow_observed":
        readers = [f["light"], f["probe"]] + ([f["profile"]] if mutant == "profile_blocks" else [])
        conds.append(Not(Or(readers)))
    if mutant != "allow_batched":
        conds += [f["plain"], Not(f["head"])]
    if mutant != "allow_hazard_ordered":
        conds.append(Not(f["hazard"]))
    return And(conds)


def route_direct(f, mode, gate_open, mutant=None):
    on = mode == ON if mutant != "shadow_leaks" else Or(mode == ON, mode == SHADOW)
    return And(on, gate_open, eligible(f, mutant))


def part_b(prop, mutant=None):
    s = Solver()
    f = {k: Bool(k) for k in ["counted", "gpu", "translated", "ambient", "light", "profile", "probe", "plain", "head", "hazard", "stale"]}
    f.update({k: Int(k) for k in ["max", "stride", "off", "len", "count"]})
    s.add(f["max"] >= 0, f["max"] <= 3, f["stride"] >= 0, f["stride"] <= 20, f["off"] >= 0, f["len"] >= 0,
          f["len"] <= 48, f["off"] <= 48, f["count"] >= 0, f["count"] <= 3)
    mode, gate_open = Int("mode"), Bool("gate_open")
    s.add(mode >= OFF, mode <= ON)
    direct = route_direct(f, mode, gate_open, mutant)
    if prop == "FAIL_CLOSED":
        spec = And(mode == ON, gate_open, Not(f["counted"]), f["max"] == 1, f["stride"] >= 12, f["stride"] % 4 == 0,
                   f["off"] % 4 == 0, f["off"] + 12 <= f["len"], f["gpu"], f["translated"], Not(f["stale"]), Not(f["ambient"]),
                   Not(f["light"]), Not(f["probe"]), f["plain"], Not(f["head"]), Not(f["hazard"]))
        s.add(direct, Not(spec))
        return s.check()
    if prop == "PROFILE_LIVE":
        base = And(Not(f["counted"]), f["max"] == 1, f["stride"] >= 12, f["stride"] % 4 == 0, f["off"] % 4 == 0,
                   f["off"] + 12 <= f["len"], f["gpu"], f["translated"], Not(f["stale"]), Not(f["ambient"]), Not(f["light"]),
                   Not(f["probe"]), f["plain"], Not(f["head"]), Not(f["hazard"]))
        s.add(mode == ON, gate_open, f["profile"], base, Not(direct))
        return s.check()
    if prop == "METAL_VALID":
        s.add(direct, Not(And(f["off"] % 4 == 0, f["off"] + 12 <= f["len"], f["gpu"], f["stride"] >= 12)))
        return s.check()
    # EXACT: words of B by byte offset (word-aligned reads only; an unaligned or
    # out-of-buffer read is an arbitrary value).
    words = [word(s, f"b{k}") for k in range(12)]
    junk = [word(s, f"junk{k}") for k in range(3)]

    def read(byte):
        out = junk[0]
        for k in range(12):
            out = If(byte == 4 * k, words[k], out)
        return If(Or(byte % 4 != 0, byte < 0, byte + 4 > f["len"]), junk[0], out)

    def record(at):
        return [read(at), read(at + 4), read(at + 8)]

    # Off: max records, record i live when i < max (or < min(max, count) with a count).
    off_grids = []
    for i in range(3):
        rec = record(f["off"] + i * f["stride"])
        grid, _ = translate(rec)
        live = If(f["counted"], And(i < f["max"], i < f["count"]), i < f["max"])
        off_grids.append((i < f["max"], [If(live, g, bv(0)) for g in grid]))
    at = f["off"] + f["stride"] if mutant == "wrong_offset" else f["off"]
    direct_rec = record(at)
    s.add(direct, in_bounds(record(f["off"])))
    # One dispatch, of direct_rec, against off's list.
    first_present, first = off_grids[0]
    differs = Or(Not(first_present), Or([first[a] != direct_rec[a] for a in range(3)]),
                 Or([present for present, _ in off_grids[1:]]))
    s.add(differs)
    return s.check()


# ---------------------------------------------------------------- Part C: ordering
def plan(grids, concurrent):
    """fill_compute_pass_plan for 'D' direct grid, 'I'/'J' indirect, 'B' title barrier."""
    steps = []
    n = 0
    for g in grids:
        if g == "B":
            if concurrent and (not steps or steps[-1] != ("bar",)):
                steps.append(("bar",))
            continue
        if g in "IJ":
            if concurrent and (not steps or steps[-1] != ("bar",)):
                steps.append(("bar",))
            steps.append(("xlate", n))
            if concurrent:
                steps.append(("bar",))
        steps.append(("disp", n))
        n += 1
    return steps


def encode(steps, routes, concurrent, mutant=None):
    """The step loop: ('bar',), ('xlate', n) a translation, ('disp', n, src)."""
    out = []
    skip_fence = False
    for at, step in enumerate(steps):
        if step[0] == "bar":
            if skip_fence:
                skip_fence = False
                continue
            out.append(("bar",))
        elif step[0] == "xlate":
            n = step[1]
            if routes[n] == "direct":
                if mutant == "drop_leading_barrier" and out and out[-1] == ("bar",):
                    out.pop()
                skip_fence = concurrent
                continue
            out.append(("xlate", n))
        else:
            n = step[1]
            if routes[n] == "direct":
                out.append(("disp", n, "B"))
                nxt = steps[at + 1] if at + 1 < len(steps) else None
                fence_after = concurrent and nxt not in (None, ("bar",))
                if mutant == "no_post_fence":
                    fence_after = False
                if fence_after:
                    out.append(("bar",))
            else:
                out.append(("disp", n, "S"))
    return out


def fence_each(out):
    """fence_each_dispatch: a fence after every dispatch (translations are dispatches too)."""
    fenced = []
    for at, step in enumerate(out):
        fenced.append(step)
        if step[0] in ("disp", "xlate") and (at + 1 == len(out) or out[at + 1] != ("bar",)):
            fenced.append(("bar",))
    return fenced


def saves_fence(steps, n, fencing, mutant=None):
    """direct_indirect::routes' `saves_fence` for dispatch n of plan `steps`."""
    if fencing == "serial":
        return False
    at = steps.index(("disp", n))
    nxt = steps[at + 1] if at + 1 < len(steps) else None
    fence_after = nxt not in (None, ("bar",))
    if mutant == "saved_ignores_every_dispatch":
        return not fence_after
    return not fence_after or fencing == "every"


def check_saved(grids, fencing, mutant=None):
    """True when the counted fences saved differ from the fences `1` leaves out."""
    concurrent = fencing != "serial"
    kinds = [g for g in grids if g != "B"]
    steps = plan(grids, concurrent)
    routes = ["direct" if g == "I" else "xlate" for g in kinds]
    off = encode(steps, ["xlate"] * len(kinds), concurrent)
    on = encode(steps, routes, concurrent)
    if fencing == "every":
        off, on = fence_each(off), fence_each(on)
    counted = sum(saves_fence(steps, n, fencing, mutant) for n, r in enumerate(routes) if r == "direct")
    return off.count(("bar",)) - on.count(("bar",)) != counted


def revert(out, concurrent, mutant=None):
    """direct_indirect::revert: each direct dispatch becomes its translation, a fence on a
    concurrent encoder, and the dispatch from the translation."""
    back = []
    for step in out:
        if step[0] == "disp" and step[2] == "B":
            back.append(("xlate", step[1]))
            if concurrent and mutant != "revert_no_fence":
                back.append(("bar",))
            back.append(("disp", step[1], "S"))
        else:
            back.append(step)
    return back


def check_revert(grids, fencing, mutant=None):
    """True when a pair of translations and dispatches off orders is unordered once reverted."""
    concurrent = fencing != "serial"
    kinds = [g for g in grids if g != "B"]
    steps = plan(grids, concurrent)
    off = encode(steps, ["xlate"] * len(kinds), concurrent)
    back = revert(encode(steps, ["direct" if g == "I" else "xlate" for g in kinds], concurrent), concurrent, mutant)
    if fencing == "every":
        off, back = fence_each(off), fence_each(back)
    events = [(kind, n) for n in range(len(kinds)) for kind in ("xlate", "disp")]

    def pos(out, event):
        return next((i for i, s in enumerate(out) if s[:2] == event), None)

    for a in events:
        for b in events:
            pa, pb = pos(off, a), pos(off, b)
            if pa is None or pb is None or not ordered(off, pa, pb, concurrent):
                continue
            if not ordered(back, pos(back, a), pos(back, b), concurrent):
                return True
    return False


def ordered(out, a, b, concurrent):
    """Event at index a completes before event at index b starts."""
    if a >= b:
        return False
    return not concurrent or any(step == ("bar",) for step in out[a + 1:b])


def check_order(grids, concurrent, mutant=None):
    """None, or a pair off orders and `1` does not."""
    kinds = [g for g in grids if g != "B"]
    indirect = [n for n, g in enumerate(kinds) if g in "IJ"]
    off = encode(plan(grids, concurrent), ["xlate"] * len(kinds), concurrent)
    routes = ["direct" if g == "I" else "xlate" for g in kinds]
    on = encode(plan(grids, concurrent), routes, concurrent, mutant)

    def pos(out, kind, n):
        return next(i for i, s in enumerate(out) if s[0] == kind and s[1] == n)

    def b_read(out, n, direct):
        return pos(out, "disp", n) if direct else pos(out, "xlate", n)

    for c in indirect:
        direct = routes[c] == "direct"
        # Producers: any earlier dispatch; later writers: any later dispatch.
        for p in range(c):
            if ordered(off, pos(off, "disp", p), b_read(off, c, False), concurrent) and \
                    not ordered(on, pos(on, "disp", p), b_read(on, c, direct), concurrent):
                return ("RAW", p, c)
        for w in range(c + 1, len(kinds)):
            if ordered(off, b_read(off, c, False), pos(off, "disp", w), concurrent) and \
                    not ordered(on, b_read(on, c, direct), pos(on, "disp", w), concurrent):
                return ("WAR", c, w)
        # The consumer's own accesses against every other dispatch.
        for o in range(len(kinds)):
            if o == c:
                continue
            a, b = (o, c) if o < c else (c, o)
            if ordered(off, pos(off, "disp", a), pos(off, "disp", b), concurrent) and \
                    not ordered(on, pos(on, "disp", a), pos(on, "disp", b), concurrent):
                return ("SELF", a, b)
    return None


def all_shapes(max_ops=4):
    for length in range(1, max_ops + 1):
        for grids in itertools.product("DIJB", repeat=length):
            if any(g != "B" for g in grids):
                yield grids


def part_c(prop, mutant=None):
    for grids in all_shapes():
        for concurrent in (False, True):
            if prop == "ORDER":
                if check_order(grids, concurrent, mutant):
                    return sat
            elif prop == "SAVED":
                for fencing in (("concurrent", "every") if concurrent else ("serial",)):
                    if check_saved(grids, fencing, mutant):
                        return sat
            elif prop == "REVERT":
                for fencing in (("concurrent", "every") if concurrent else ("serial",)):
                    if check_revert(grids, fencing, mutant):
                        return sat
            elif prop == "PARITY":
                kinds = [g for g in grids if g != "B"]
                steps = plan(grids, concurrent)
                off = encode(steps, ["xlate"] * len(kinds), concurrent)
                # `shadow` routes every eligible dispatch to its tagged translation.
                shadow_routes = ["direct" if (g == "I" and mutant == "shadow_leaks") else "xlate" for g in kinds]
                if encode(steps, shadow_routes, concurrent) != off:
                    return sat
    return unsat


# ---------------------------------------------------------------- Part D: the gate
U64_MAX = (1 << 64) - 1


def sat_add(a, b, mutant=None):
    """u64 saturating_add; the `wrap_until` mutant wraps as `+` would."""
    if mutant == "wrap_until":
        return If(a + b > U64_MAX, a + b - (1 << 64), a + b)
    return If(a + b > U64_MAX, U64_MAX, a + b)


def gate_open(frame, drop_until, bounded_until, mutant=None):
    """gate_at: (open, sample frame). `*_until` 0 for none, u64::MAX for ever."""
    within = lambda until: Or(frame < until, until == U64_MAX) if mutant != "until_max_reopens" else frame < until
    shut = within(bounded_until)
    if mutant != "gate_ignores_drop":
        shut = Or(shut, within(drop_until))
    if mutant != "gate_ignores_warmup":
        shut = Or(shut, frame < QUIET)
    sample = SAMPLE + 1 if mutant == "sample_unaligned" else SAMPLE
    return Not(shut), frame % sample == 0


def latch(until, has_new, plan_frame, last_plan_frame, mutant=None):
    """Events::latch: the window of events no plan latched opens at this plan's frame.
    The `stamp_last_plan` mutant stamps them with the frame that planned before them."""
    quiet = QUIET - 1 if mutant == "gate_window_short" else QUIET
    stamp = last_plan_frame if mutant == "stamp_last_plan" else plan_frame
    opened = sat_add(stamp, quiet, mutant)
    return If(has_new, If(opened > until, opened, until), until)


def frame_var(s, name):
    v = Int(name)
    s.add(v >= 0, v <= U64_MAX)
    return v


def three_plans(s, mutant=None):
    """Plans at frames a <= b <= c. Before a: maybe an event of each kind (latched at a); between
    a and b: maybe more (latched at b). Returns (open at c, sample at c, a, b, c, events) with
    events (kind, has, first plan frame after it)."""
    a, b, c = frame_var(s, "a"), frame_var(s, "b"), frame_var(s, "c")
    s.add(a <= b, b <= c)
    events = [(kind, Bool(f"{kind}{k}"), (a, b)[k]) for kind in ("drop", "bounded") for k in range(2)]
    until = {}
    for kind in ("drop", "bounded"):
        first, second = [h for k, h, _ in events if k == kind]
        u = latch(0, first, a, 0, mutant)
        u = latch(u, second, b, a, mutant)
        until[kind] = u
    open_, sample = gate_open(c, until["drop"], until["bounded"], mutant)
    return open_, sample, a, b, c, events


def part_d(prop, mutant=None):
    s = Solver()
    if prop == "GATE":
        open_, sample, _, _, c, events = three_plans(s, mutant)
        # Spec: shut for QUIET frames from the first plan after each event, past u64::MAX for ever.
        recent = Or([And(has, c < at + QUIET) for _, has, at in events])
        s.add(open_, Not(sample), Or(c < QUIET, recent))
        return s.check()
    if prop == "FRAME_GAP":
        open_, _, a, b, c, events = three_plans(s, mutant)
        s.add(a == 10, b == 501, c >= 501, c < 501 + QUIET)
        s.add([has == (kind == "drop" and at is b) for kind, has, at in events])
        s.add(open_)
        return s.check()
    if prop == "SATURATE":
        open_, _, a, b, c, events = three_plans(s, mutant)
        s.add(b > U64_MAX - QUIET, a <= b)
        s.add([has == (kind == "drop" and at is b) for kind, has, at in events])
        s.add(open_)
        return s.check()
    if prop == "RECHECK":
        # A dispatch planned Direct at event count e0, confirmed at its step at e1 and handed
        # to the bridge at e2 (counts only grow).
        e0, e1, e2 = Int("e0"), Int("e1"), Int("e2")
        s.add(e0 >= 0, e1 >= e0, e2 >= e1)
        planned_direct = Bool("planned_direct")
        confirmed = planned_direct if mutant == "no_recheck" else And(planned_direct, e1 == e0)
        handed_direct = confirmed if mutant == "stale_handoff" else And(confirmed, e2 == e0)
        # The step leaves the translation out only on e0 == e1; the bridge takes the dispatch
        # direct only on e0 == e1 == e2.
        s.add(Or(And(confirmed, e1 != e0), And(handed_direct, Not(And(e0 == e1, e1 == e2)))))
        return s.check()
    if prop == "REPLAY":
        # Recorded with a drop before the plan at a; submitted again between plans a and b.
        a, b, c = frame_var(s, "a"), frame_var(s, "b"), frame_var(s, "c")
        s.add(a <= b, b <= c)
        until = latch(0, BoolVal(True), a, 0, mutant)
        until = latch(until, BoolVal(mutant != "replay_forgets"), b, a, mutant)
        open_, _ = gate_open(c, until, 0, mutant)
        s.add(c < b + QUIET, open_)
        return s.check()
    # FIRST_SAMPLE: with no events, the first open frame is a sample frame.
    f = frame_var(s, "f")
    open_, sample = gate_open(f, 0, 0, mutant)
    prev_open, _ = gate_open(f - 1, 0, 0, mutant)
    s.add(f >= 1, open_, Not(prev_open), Not(sample))
    return s.check()


def part_e(prop, mutant=None):
    s = Solver()
    if prop == "STEADY":
        # Drops before plans at frames d1 <= d2 (each latched at its plan), gaps < QUIET; c past d1.
        d1, d2, c = frame_var(s, "d1"), frame_var(s, "d2"), frame_var(s, "c")
        s.add(d1 >= QUIET, d1 <= d2, d2 - d1 < QUIET, d2 < U64_MAX - QUIET)
        until = latch(0, BoolVal(True), d1, 0, mutant)
        until = latch(until, BoolVal(mutant != "steady_forgets_renewal"), d2, d1, mutant)
        open_, _ = gate_open(c, until, 0, mutant)
        shut_spec = And(c >= d1, c < d2 + QUIET)
        open_spec = c >= d2 + QUIET
        s.add(Or(And(shut_spec, open_), And(open_spec, c % SAMPLE != 0, Not(open_))))
        return s.check()
    if prop == "RESET":
        # Submitted with the drop, latched at a; reset and recorded clean; submitted again before b.
        a, b, c = frame_var(s, "a"), frame_var(s, "b"), frame_var(s, "c")
        s.add(a >= QUIET, a <= b, b <= c, a < U64_MAX - QUIET)
        held = BoolVal(mutant == "reset_keeps_drops")
        until = latch(0, BoolVal(True), a, 0, mutant)
        until = latch(until, held, b, a, mutant)
        open_, sample = gate_open(c, until, 0, mutant)
        s.add(c >= a + QUIET, Not(sample), Not(open_))
        return s.check()
    if prop == "SHADOW_GATE":
        # Events (a drop, a bounded record) maybe before the plan at a; the plan at c >= a.
        a, c = frame_var(s, "a"), frame_var(s, "c")
        s.add(a <= c)
        drop, bounded, elig = Bool("drop"), Bool("bounded"), Bool("elig")

        def gate_of(mode):
            notes = mode == ON or (mode == SHADOW and mutant != "shadow_gate_blind")
            until_d = latch(0, And(drop, BoolVal(notes)), a, 0, mutant)
            until_b = latch(0, And(bounded, BoolVal(notes)), a, 0, mutant)
            return gate_open(c, until_d, until_b, mutant)

        on_open, on_sample = gate_of(ON)
        sh_open, sh_sample = gate_of(SHADOW)
        on_direct = And(elig, on_open, Not(on_sample))
        shadow_saved = elig if mutant == "shadow_ignores_gate" else And(elig, sh_open, Not(sh_sample))
        s.add(on_direct != shadow_saved)
        return s.check()
    if prop == "SITES":
        # Every history of up to 4 events: (site, list held a drop) with site in sites or a replay.
        for n in range(1, 5):
            for history in itertools.product(["telemetry", "replay_dirty", "replay_clean", "refused"], repeat=n):
                counters, noted = {}, 0
                for event in history:
                    renews = event != "replay_clean"
                    noted += renews
                    counts = renews or mutant == "replay_counts_clean"
                    if counts:
                        site = "replay" if event.startswith("replay") else event
                        counters[site] = counters.get(site, 0) + 1
                if sum(counters.values()) != noted:
                    return sat
        return unsat
    # HAZARD_CAUSE: the facts after the xform checks pass.
    plain, head, hazard = Bool("plain"), Bool("head"), Bool("hazard")
    skipped = Or(Not(plain), head, hazard)
    ordered = hazard
    batch_head = And(Not(hazard), head) if mutant != "cause_misses_batch_head" else BoolVal(False)
    hoisted = And(Not(hazard), Not(head))
    causes = [If(And(skipped, c), 1, 0) for c in (ordered, batch_head, hoisted)]
    total = causes[0] + causes[1] + causes[2]
    s.add(total != If(skipped, 1, 0))
    return s.check()


# ---------------------------------------------------------------- Part F: shadow past the plan
ROOT = Path(__file__).resolve().parents[3]
DIRECT_INDIRECT_RS = ROOT / "crates/victory-gpu/src/backend/metal_render/direct_indirect.rs"
NOTE_DROP_TEST = "fn note_drop_shuts_the_gate_under_shadow_and_one_and_a_reset_list_stops_renewing()"
NOTE_DROP_WRAPPER = "pub(crate) fn note_drop(site: DropSite) {\n    note_drop_with(mode(), &GATE, site);\n}"


def shadow_encoder(mode, gate, event, n, mutant=None):
    """`routes`, `confirm` and `handoff` for `n` eligible dispatches: (saved, skipped_drop)."""
    saved = skipped = 0
    if gate != "direct":
        return 0, n if gate == "shut" else 0
    if mode == SHADOW and mutant == "shadow_counts_at_plan":
        return n, 0  # W12-221's shadow: counted at the plan, never checked again
    routes = ["direct" if mode == ON else "shadow"] * n
    changed = event == "before_confirm"
    for k, route in enumerate(routes):
        if changed and route in ("direct", "shadow"):
            skipped += 1
            routes[k] = "translate"
    predicted = [r for r in routes if r in ("direct", "shadow")]
    checks = not (mode == SHADOW and mutant == "shadow_handoff_blind")
    if predicted and event in ("before_confirm", "before_handoff") and checks:
        return saved, skipped + len(predicted)
    return saved + len(predicted), skipped


def tagged(mode, gate, mutant=None):
    """`decide`: the translation of an eligible record is tagged."""
    if mode == SHADOW and mutant == "shadow_tags_open":
        return True
    return gate != "direct"


def source_guard_modes(src):
    """The modes under which `note_drop_with` notes a drop to the gate, read from its source."""
    at = src.find("fn note_drop_with(mode: Mode, gate: &GateState, site: DropSite) {")
    if at < 0:
        return None
    body = src[at:src.index("\n}\n", at)]
    m = re.search(r"\n    if ([^{}]+) \{\n        add\(site\.count\(\), 1\);\n        gate\.note_drop\(\);\n    \}", body)
    if not m or not re.fullmatch(r"[\w\s:!=&|()]+", m.group(1)):
        return None
    expr = re.sub(r"Mode::(\w+)", r"'\1'", m.group(1)).replace("&&", " and ").replace("||", " or ")
    return {name for name in ("Off", "Shadow", "On") if eval(expr, {"__builtins__": {}}, {"mode": name})}


def live_test(src, signature):
    """`signature` is a `#[test]` function, not ignored."""
    at = src.find(signature)
    if at < 0:
        return False
    attrs = src[src.rfind("\n\n", 0, at):at]
    return "#[test]" in attrs and "#[ignore" not in attrs and "#[cfg(" not in attrs


def part_f(prop, mutant=None):
    if prop == "SHADOW_HANDOFF":
        for gate, event, n in itertools.product(["direct", "sample", "shut"], ["never", "before_confirm", "before_handoff"], [1, 2, 3]):
            if shadow_encoder(ON, gate, event, n) != shadow_encoder(SHADOW, gate, event, n, mutant):
                return sat
        return unsat
    if prop == "SHADOW_TAGS":
        for gate, clamps in itertools.product(["direct", "sample", "shut"], [False, True]):
            # The gate of the next plan: shut by the bounded record when it was tagged.
            if (tagged(ON, gate) and clamps) != (tagged(SHADOW, gate, mutant) and clamps):
                return sat
        return unsat
    # NOTE_DROP_SRC
    src = DIRECT_INDIRECT_RS.read_text()
    if mutant == "note_drop_skips_shadow":
        src = src.replace("fn note_drop_with(mode: Mode, gate: &GateState, site: DropSite) {\n    if mode != Mode::Off {",
                          "fn note_drop_with(mode: Mode, gate: &GateState, site: DropSite) {\n    if mode == Mode::On {", 1)
    if mutant == "note_drop_test_disabled":
        src = src.replace("    #[test]\n    " + NOTE_DROP_TEST, "    " + NOTE_DROP_TEST, 1)
    if mutant == "note_drop_returns_on_shadow":
        src = src.replace(NOTE_DROP_WRAPPER.split("\n")[0] + "\n",
                          NOTE_DROP_WRAPPER.split("\n")[0] + "\n    if mode() == Mode::Shadow {\n        return;\n    }\n", 1)
    if mutant == "note_drop_wrapper_untested":
        src = src.replace("        take_tally();\n        note_drop(DropSite::Recording);\n", "", 1)
    at = src.find(NOTE_DROP_WRAPPER.split("\n")[0])
    # The production wrapper (its first occurrence, ahead of the test that quotes it) is the one line.
    delegates = at >= 0 and src[at:src.find("\n}\n", at) + 2] == NOTE_DROP_WRAPPER
    modes = source_guard_modes(src)
    body = src[src.find(NOTE_DROP_TEST):][:4000]
    test = (live_test(src, NOTE_DROP_TEST) and "Mode::Shadow" in body
            and "take_tally();\n        note_drop(DropSite::Recording);\n" in body
            and 'wrapper.find("\\n}\\n")' in body and repr(NOTE_DROP_WRAPPER)[1:-1].replace("'", "") in body)
    return unsat if delegates and modes == {"Shadow", "On"} and test else sat


PROPS = {
    "IDENTITY": part_a, "PRODUCT_LEMMA": part_a, "TAG_EXACT": part_a, "TAG_PARITY": part_a,
    "FAIL_CLOSED": part_b, "PROFILE_LIVE": part_b, "EXACT": part_b, "METAL_VALID": part_b,
    "ORDER": part_c, "PARITY": part_c, "SAVED": part_c, "REVERT": part_c,
    "GATE": part_d, "FRAME_GAP": part_d, "SATURATE": part_d, "RECHECK": part_d, "REPLAY": part_d, "FIRST_SAMPLE": part_d,
    "STEADY": part_e, "RESET": part_e, "SHADOW_GATE": part_e, "SITES": part_e, "HAZARD_CAUSE": part_e,
    "SHADOW_HANDOFF": part_f, "SHADOW_TAGS": part_f, "NOTE_DROP_SRC": part_f,
}
MUTANTS = [
    "skip_count_check", "skip_multi_check", "allow_short_stride", "skip_offset_align", "skip_window_bound",
    "skip_ambient", "allow_observed", "allow_batched", "allow_hazard_ordered", "wrong_offset", "shadow_leaks",
    "drop_leading_barrier", "no_post_fence", "x_bound_65535", "tag_outside_clamp", "tag_gate_nonzero",
    "gate_ignores_drop", "gate_ignores_warmup", "gate_window_short", "sample_unaligned",
    "stamp_last_plan", "wrap_until", "until_max_reopens", "no_recheck", "saved_ignores_every_dispatch",
    "profile_blocks", "allow_stale", "stale_handoff", "replay_forgets", "revert_no_fence",
    "steady_forgets_renewal", "reset_keeps_drops", "shadow_gate_blind", "shadow_ignores_gate",
    "replay_counts_clean", "cause_misses_batch_head",
    "shadow_counts_at_plan", "shadow_handoff_blind", "shadow_tags_open", "note_drop_skips_shadow",
    "note_drop_test_disabled", "note_drop_returns_on_shadow", "note_drop_wrapper_untested",
]


def check(prop, mutant=None):
    return PROPS[prop](prop, mutant)


def nonvacuous():
    """`1` does take some dispatch: an eligible one in the IDENTITY region, a concurrent shape
    where the fence after it is saved, and an open gate."""
    s = Solver()
    rec = [word(s, n) for n in "xyz"]
    s.add(in_bounds(rec), rec[0] == 115_200)
    f = {k: Bool(k) for k in ["counted", "gpu", "translated", "ambient", "light", "profile", "probe", "plain", "head", "hazard", "stale"]}
    f.update({k: Int(k) for k in ["max", "stride", "off", "len"]})
    s.add(route_direct(f, ON, BoolVal(True)))
    saved = encode(plan("BIB", True), ["direct"], True)
    frame = frame_var(s, "frame")
    open_, sample = gate_open(frame, 0, 0)
    s.add(open_, Not(sample))
    return s.check() == sat and saved == [("bar",), ("disp", 0, "B"), ("bar",)]


def main():
    ok = True
    for prop in PROPS:
        r = check(prop)
        print(f"{prop}: {'proved' if r == unsat else 'FAILED (' + str(r) + ')'}")
        ok &= r == unsat
    nv = nonvacuous()
    print(f"NONVACUOUS: {'ok' if nv else 'FAILED'}")
    ok &= nv
    killed = 0
    for mutant in MUTANTS:
        broken = [prop for prop in PROPS if check(prop, mutant) == sat]
        print(f"  mutant {mutant}: {'killed by ' + ','.join(broken) if broken else 'SURVIVED'}")
        killed += bool(broken)
    print(f"mutants killed: {killed}/{len(MUTANTS)}")
    ok &= killed == len(MUTANTS)
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
