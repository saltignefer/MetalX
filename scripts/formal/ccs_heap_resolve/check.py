#!/usr/bin/env python3
"""W12-180: Z3 model of VICTORY_METAL_CCS_HEAP_RESOLVE (metal_ccs_heap_resolve.rs,
`HeapAccess::residue` in metal_heap_access.rs, `bindings::collect_rules` in
metal_ccs_hazards.rs and the encoder loop of metal_render.rs).

A wave of N=3 compute dispatches in one hazard-ordered encoder, in submission order. Each
dispatch makes two buffer accesses through table bindings and one access through a
descriptor it loads from the resource heap at index `cb[k]`, where `cb` is title memory:
  - Buffer bytes live in sections. A mapping names a section at its own Metal and title
    addresses. Two mappings of one section put the same bytes at disjoint names (W12-165b P1).
    A mapping's backing is PRIVATE (the sole mapping of its section), VIEW (a registered
    section view, so `title_backing` gives the section bytes), or UNPROVEN.
  - The heap access is consumed by an image read, an image write, a buffer read, a buffer
    write, an `image_bvh` node test (buffer bytes), or nothing (a resolved program). At run
    time it reaches the texture at the heap slot `cb[k]` names then, or for a buffer op the
    bytes of the buffer there. The CPU's snapshot of `cb[k]` differs from the run-time value
    after a GPU write by its own name, through an aliased section, or a late CPU write. A
    value past the heap reads an arbitrary entry.
  - Textures are not buffer bytes (R1), as the planner takes them. The model is
    per-texture (PRECISE_HAZARDS), which orders less than R1's one location. A rule sound
    here is also sound under R1.

The planner (mirrors the Rust). An unknown dispatch conflicts with everything. A known
dispatch's listed accesses conflict by Metal or title name (same mapping, ranges overlap), by
section bytes when both sides carry a backing, and by texture (a write against a read or a
write of the same texture or of "any texture"). A dispatch gets a barrier when it conflicts
with any dispatch of the current wave, and the barrier starts a new wave.

The rule (`1`): a dispatch with no exact list is known iff H1 (its heap consumer is an image
read or nothing), H2 (both buffer accesses go through bindings), H3 (both binding slots lie in
the view heap), and the plan is backed (H4). Under H4 every dispatch's accesses carry their
section backing, and an UNPROVEN one makes its dispatch unknown. The rescued heap read is a
read of any texture.
Off and `shadow`: a dispatch with no exact list is unknown in the live plan.

Proved (negations UNSAT):
  SOUND: for every i<j with a real RAW/WAR/WAW hazard (buffer bytes of one section, a
         texture, a heap target), some barrier falls in (i, j]. This covers aliased mappings,
         stale or out-of-bounds CBV indices, heap targets written by another dispatch, and
         multi-dispatch waves.
  PARITY: with `shadow`, every live decision equals `off`'s.
  FAIL_CLOSED: a dispatch with no exact list that the rule does not admit is unknown.

Each mutant must break SOUND, PARITY or FAIL_CLOSED (its negation SAT):
  residue_buffer_read   H1 admits a heap descriptor a buffer load takes
  residue_image_write   H1 admits a heap descriptor an image store takes
  residue_bvh           H1 admits an `image_bvh` node test (BVH nodes are buffer bytes)
  drop_texture_read     the rescued heap read is not taken as a read of any texture
  stale_cbv_index       names the texture at the CPU snapshot's `cb[k]` slot instead of any
  oob_index_clamped     names the clamped slot for an index past the heap
  unbacked_rescue       knows the rescued dispatch in an unbacked plan (missing alias check)
  backed_rescued_only   backs the rescued dispatch alone, not the wave
  unproven_known        takes an UNPROVEN backing as known (no fail-closed)
  ignore_write_mask     lists a binding's store as a read
  missing_binding_slot  knows a dispatch whose binding slot lies outside the view heap
  unresolved_fallback   lists a non-admitted dispatch through its bindings (no barrier)
  wave_last_only        compares a dispatch only with the one before it in the wave
  shadow_leaks          `shadow`'s live plan takes the rule's listing

Run: ~/formal-venv/bin/python scripts/formal/ccs_heap_resolve/check.py
"""
import sys

from z3 import And, Bool, BoolVal, If, Implies, Int, Not, Or, Solver, sat, unsat

N = 3            # dispatches in the encoder
A = 2            # binding accesses per dispatch
SECTIONS = 2
MAPPINGS = 3
TEXTURES = 2
HEAP = 3         # view heap slots holding textures (or buffers for buffer ops)
SPAN = 4         # bytes of a section

PRIVATE, VIEW, UNPROVEN = 0, 1, 2
NONE, IMG_READ, IMG_WRITE, BUF_READ, BUF_WRITE, BVH = range(6)
OFF, SHADOW, ON = 0, 1, 2


def overlap(lo1, hi1, lo2, hi2):
    return And(lo1 < hi2, lo2 < hi1)


def model(mutant=None):
    s = Solver()
    # Mappings: section and backing.
    sec_of = [Int(f"sec_of{m}") for m in range(MAPPINGS)]
    kind_of = [Int(f"kind_of{m}") for m in range(MAPPINGS)]
    for m in range(MAPPINGS):
        s.add(sec_of[m] >= 0, sec_of[m] < SECTIONS, kind_of[m] >= 0, kind_of[m] <= 2)
        # PRIVATE: the sole mapping of its section.
        for o in range(MAPPINGS):
            if o != m:
                s.add(Implies(kind_of[m] == PRIVATE, sec_of[o] != sec_of[m]))

    def pick(xs, i):
        out = xs[-1]
        for k in range(len(xs) - 2, -1, -1):
            out = If(i == k, xs[k], out)
        return out

    # The heap: what each slot holds now, a texture id and the buffer bytes a buffer op
    # through it reaches (mapping, lo).
    heap_tex = [Int(f"heap_tex{h}") for h in range(HEAP)]
    heap_map = [Int(f"heap_map{h}") for h in range(HEAP)]
    heap_lo = [Int(f"heap_lo{h}") for h in range(HEAP)]
    for h in range(HEAP):
        s.add(heap_tex[h] >= 0, heap_tex[h] < TEXTURES, heap_map[h] >= 0, heap_map[h] < MAPPINGS)
        s.add(heap_lo[h] >= 0, heap_lo[h] < SPAN)

    d = []
    for i in range(N):
        x = {}
        x["exact"] = Bool(f"exact{i}")             # the heap analysis resolved: exact list
        x["consumer"] = Int(f"consumer{i}")
        s.add(x["consumer"] >= 0, x["consumer"] <= 5)
        s.add(Implies(x["exact"], x["consumer"] == NONE))
        s.add(Implies(Not(x["exact"]), x["consumer"] != NONE))
        # The CPU snapshot of cb[k] and its value when the dispatch runs.
        x["snap"], x["idx"] = Int(f"snap{i}"), Int(f"idx{i}")
        stale = Bool(f"stale{i}")  # GPU write by name or alias, or a late CPU write
        s.add(x["snap"] >= 0, x["snap"] < HEAP, x["idx"] >= 0, x["idx"] <= HEAP)  # HEAP: past the heap
        s.add(Implies(Not(stale), x["idx"] == x["snap"]))
        oob_tex, oob_map, oob_lo = Int(f"oob_tex{i}"), Int(f"oob_map{i}"), Int(f"oob_lo{i}")
        s.add(oob_tex >= 0, oob_tex < TEXTURES, oob_map >= 0, oob_map < MAPPINGS, oob_lo >= 0, oob_lo < SPAN)
        past = x["idx"] >= HEAP
        x["htex"] = If(past, oob_tex, pick(heap_tex, x["idx"]))
        x["hmap"] = If(past, oob_map, pick(heap_map, x["idx"]))
        x["hlo"] = If(past, oob_lo, pick(heap_lo, x["idx"]))
        x["snaptex"] = pick(heap_tex, If(x["snap"] >= HEAP, HEAP - 1, x["snap"]))
        # Binding accesses.
        x["m"] = [Int(f"m{i}_{a}") for a in range(A)]
        x["lo"] = [Int(f"lo{i}_{a}") for a in range(A)]
        x["hi"] = [Int(f"hi{i}_{a}") for a in range(A)]
        x["w"] = [Bool(f"w{i}_{a}") for a in range(A)]
        x["via"] = [Bool(f"via{i}_{a}") for a in range(A)]         # through a listed binding
        x["inheap"] = [Bool(f"inheap{i}_{a}") for a in range(A)]   # its binding slot in the view heap
        for a in range(A):
            s.add(x["m"][a] >= 0, x["m"][a] < MAPPINGS, x["lo"][a] >= 0, x["hi"][a] > x["lo"][a], x["hi"][a] <= SPAN)
        # An exact list names every access (the base's own rule, not modelled further).
        s.add(Implies(x["exact"], And([And(x["via"][a], x["inheap"][a]) for a in range(A)])))
        # Named table textures.
        x["tr"] = [Bool(f"tr{i}_{t}") for t in range(TEXTURES)]
        x["tw"] = [Bool(f"tw{i}_{t}") for t in range(TEXTURES)]
        d.append(x)

    # ---- Ground truth -------------------------------------------------------------------
    def real_buffers(x):
        out = [(sec_of_m(x["m"][a]), x["lo"][a], x["hi"][a], x["w"][a], BoolVal(True)) for a in range(A)]
        c = x["consumer"]
        heap_buf = Or(c == BUF_READ, c == BUF_WRITE, c == BVH)
        out.append((sec_of_m(x["hmap"]), x["hlo"], x["hlo"] + 1, c == BUF_WRITE, heap_buf))
        return out

    def sec_of_m(m):
        return pick(sec_of, m)

    def kind_of_m(m):
        return pick(kind_of, m)

    def real_tex(x, t):
        c = x["consumer"]
        r = Or(x["tr"][t], And(c == IMG_READ, x["htex"] == t))
        w = Or(x["tw"][t], And(c == IMG_WRITE, x["htex"] == t))
        return r, w

    def hazard(x, y):
        terms = []
        for (s1, l1, h1, w1, on1) in real_buffers(x):
            for (s2, l2, h2, w2, on2) in real_buffers(y):
                terms.append(And(on1, on2, s1 == s2, overlap(l1, h1, l2, h2), Or(w1, w2)))
        for t in range(TEXTURES):
            r1, w1 = real_tex(x, t)
            r2, w2 = real_tex(y, t)
            terms.append(Or(And(w1, Or(r2, w2)), And(w2, r1)))
        return Or(terms)

    # ---- The planner's view ----------------------------------------------------------------
    def listing(x, mode):
        """(unknown, buffers [(m, lo, hi, write, backing-or-None)], tex reads, tex writes, any read)."""
        c = x["consumer"]
        h1 = Or(c == IMG_READ, c == NONE)
        if mutant == "residue_buffer_read":
            h1 = Or(h1, c == BUF_READ)
        if mutant == "residue_image_write":
            h1 = Or(h1, c == IMG_WRITE)
        if mutant == "residue_bvh":
            h1 = Or(h1, c == BVH)
        h2 = And(x["via"])
        h3 = And(x["inheap"])
        if mutant == "missing_binding_slot":
            h3 = BoolVal(True)
        rule_live = mode == ON or (mode == SHADOW and mutant == "shadow_leaks")
        rule_dry = mode == "dry"
        rule = rule_live or rule_dry
        backed = BoolVal(rule)
        if mutant in ("unbacked_rescue", "backed_rescued_only"):
            backed = BoolVal(False)
        admitted = And(Not(x["exact"]), h1, h2, h3) if rule else BoolVal(False)
        listed_unresolved = admitted
        if mutant == "unresolved_fallback" and rule:
            listed_unresolved = And(Not(x["exact"]), h3)
        known_listing = Or(x["exact"], listed_unresolved)
        if mutant == "backed_rescued_only" and rule:
            backed_here = And(Not(x["exact"]), listed_unresolved)
        else:
            backed_here = backed
        unknown = Not(known_listing)
        bufs = []
        for a in range(A):
            m = x["m"][a]
            # A binding access no binding names is not listed: H2 keeps it unknown.
            unknown = Or(unknown, And(Not(x["exact"]), Not(x["via"][a])))
            proven = kind_of_m(m) != UNPROVEN
            if mutant == "unproven_known":
                proven = BoolVal(True)
            unknown = Or(unknown, And(backed_here, Not(proven)))
            backing = If(And(backed_here, kind_of_m(m) == VIEW), sec_of_m(m), -1)
            w = x["w"][a]
            if mutant == "ignore_write_mask":
                w = BoolVal(False)
            # A binding slot outside the view heap is not probed: its bytes are not listed.
            listed = Or(x["exact"], x["inheap"][a])
            bufs.append((m, x["lo"][a], x["hi"][a], w, backing, listed))
        any_read = And(listed_unresolved, Not(x["exact"]), c == IMG_READ)
        named_extra = [BoolVal(False)] * TEXTURES
        if mutant == "drop_texture_read":
            any_read = BoolVal(False)
        elif mutant == "stale_cbv_index":
            named_extra = [And(any_read, x["snaptex"] == t) for t in range(TEXTURES)]
            any_read = BoolVal(False)
        elif mutant == "oob_index_clamped":
            clamp = pick(heap_tex, If(x["idx"] >= HEAP, HEAP - 1, x["idx"]))
            named_extra = [And(any_read, clamp == t) for t in range(TEXTURES)]
            any_read = BoolVal(False)
        tr = [Or(x["tr"][t], named_extra[t]) for t in range(TEXTURES)]
        tw = list(x["tw"])
        return unknown, bufs, tr, tw, any_read, backed_here

    def conflict(lx, ly):
        ux, bx, trx, twx, anyx, _ = lx
        uy, by, try_, twy, anyy, _ = ly
        terms = [ux, uy]
        for (m1, l1, h1, w1, k1, on1) in bx:
            for (m2, l2, h2, w2, k2, on2) in by:
                same_name = m1 == m2
                by_backing = And(k1 >= 0, k2 >= 0, k1 == k2)
                terms.append(And(on1, on2, overlap(l1, h1, l2, h2), Or(w1, w2), Or(same_name, by_backing)))
        for t in range(TEXTURES):
            terms.append(And(twx[t], Or(try_[t], twy[t], anyy)))
            terms.append(And(twy[t], Or(trx[t], anyx)))
        return Or(terms)

    def barriers(mode):
        ls = [listing(x, mode) for x in d]
        bar = [BoolVal(False)]
        start = Int(f"start_{mode}_0")
        s.add(start == 0)
        starts = [start]
        for j in range(1, N):
            if mutant == "wave_last_only":
                b = conflict(ls[j - 1], ls[j])
            else:
                b = Or([And(starts[j - 1] <= i, conflict(ls[i], ls[j])) for i in range(j)])
            st = Int(f"start_{mode}_{j}")
            s.add(st == If(b, j, starts[j - 1]))
            bar.append(b)
            starts.append(st)
        return bar, ls

    return s, d, hazard, barriers, listing


def check(prop, mutant=None):
    s, d, hazard, barriers, listing = model(mutant)
    if prop == "SOUND":
        bad = []
        for mode in (ON, "dry"):
            bar, _ = barriers(mode)
            for i in range(N):
                for j in range(i + 1, N):
                    bad.append(And(hazard(d[i], d[j]), Not(Or(bar[i + 1:j + 1]))))
        s.add(Or(bad))
    elif prop == "PARITY":
        live, _ = barriers(SHADOW)
        off, _ = barriers(OFF)
        s.add(Or([live[j] != off[j] for j in range(N)]))
    elif prop == "FAIL_CLOSED":
        bad = []
        for mode in (ON, "dry"):
            for x in d:
                c = x["consumer"]
                admitted = And(Not(x["exact"]), Or(c == IMG_READ, c == NONE), And(x["via"]), And(x["inheap"]))
                unknown = listing(x, mode)[0]
                bad.append(And(Not(x["exact"]), Not(admitted), Not(unknown)))
        s.add(Or(bad))
    return s.check()


PROPS = ["SOUND", "PARITY", "FAIL_CLOSED"]
MUTANTS = [
    "residue_buffer_read", "residue_image_write", "residue_bvh", "drop_texture_read", "stale_cbv_index",
    "oob_index_clamped", "unbacked_rescue", "backed_rescued_only", "unproven_known", "ignore_write_mask",
    "missing_binding_slot", "unresolved_fallback", "wave_last_only", "shadow_leaks",
]


def main():
    ok = True
    for prop in PROPS:
        r = check(prop)
        print(f"{prop}: {'proved' if r == unsat else 'FAILED (' + str(r) + ')'}")
        ok &= r == unsat
    # The rule must also rescue something (not vacuous): a known admitted dispatch.
    s, d, hazard, barriers, listing = model()
    x = d[0]
    s.add(Not(x["exact"]), Not(listing(x, ON)[0]))
    vacuous = s.check() != sat
    print(f"NONVACUOUS: {'ok' if not vacuous else 'FAILED'}")
    ok &= not vacuous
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
