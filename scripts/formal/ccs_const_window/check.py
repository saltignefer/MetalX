#!/usr/bin/env python3
"""W12-165: Z3 model of VICTORY_METAL_CCS_CONST_WINDOW (metal_ccs_const_window.rs and
`bindings::collect_in` in metal_ccs_hazards.rs).

One compute dispatch with no exact heap slot list (`heap_unresolved`). It makes K heap
accesses and has J constant windows. Each access is a buffer read, a store or an image read,
through a listed table binding (named: its binding slot) or through a descriptor the CPU
cannot name, like `ResourceDescriptorHeap[cb.index]` with `cb` in title memory. Each window
root is a root CBV that the submission patched from the entry live at its recorded slot.

The rule (mirrors the Rust):
  known = reads_listed(summary) and every binding slot is in the view heap
          and every window root has a recorded slot of the view heap (`window_probe`)
          and that slot probes, and `window_bound` accepts the bound entry against the live one.
  Then it lists the binding slots and window slots with the live entries' bytes, and treats
  image reads as reads of any texture (R1). It never reads the constant buffer.

The GPU semantics run each access on the entries live when the dispatch executes. The
index the shader loads is the CBV's value then. The CPU snapshot equals that value only when
nothing wrote the CBV in between: a GPU write by its own name or an aliased section, or a CPU
write after the snapshot.

Proved (negations UNSAT):
  SOUND: known => every byte any access reads or writes is listed with a kind that covers it,
         and every image read is taken as a read of any texture. Covers scenarios (a)-(e):
         (a) a GPU write to the CBV before the dispatch, (b) the same write through an aliased
         section, (c) an out-of-bounds or unmapped window (short view, unchecked loads),
         (d) several heap accesses of which some do not resolve, (e) a descriptor overwritten
         in the heap between recording/staging and the probe, or between waves.
  WAVE:  known => an earlier dispatch of the wave that races it gets a barrier (W12-165b):
         (f) it writes a texture the dispatch reads through an image read the summary may
         not name (the planner: texture_write && texture_read => barrier), (g) it stores the
         bytes a listed buffer access or the CBV reads through another mapping of their
         section (disjoint Metal and title addresses: met only by section bytes when the wave
         is `backed`, or impossible when every access is the sole GPU name of its bytes).
  OFF:   with the rule off, the window-root and window-probe steps are the base's
         (`window_root_step`, `window_probe_step` with cw=false: the split or the mark).
  NO_ANY: the rule never reads any bytes (`any_read`): what it cannot name stays unknown.

Each mutant must break SOUND or OFF or NO_ANY (its negation SAT):
  snapshot_index      resolves an unnamed buffer read at the CBV snapshot's slot (a)
  alias_blind_fence   as above, fenced only on GPU writes by the CBV's own Metal name (b)
  no_cover_check      accepts a heap-bound window without `covers` under unchecked loads (c)
  any_access_listed   knows the dispatch when one access is named (partial omission) (d)
  no_bound_eq_live    skips `bound == live` for a window-bound root (e)
  recorded_entry      probes the entry recorded at staging instead of the live one (e)
  other_heap_known    takes a window whose recorded slot is of another heap as known
  unrecorded_known    takes a window root with no recorded window as known
  off_probes          probes window slots with the rule off
  read_any_fallback   takes a window with no slot as reads of any bytes (the split's rule)
  drop_texture_read   takes image reads as texture reads only by the summary's flag (f)
  alias_unguarded     knows the dispatch without `backed` or a sole-name proof (g, 4e7bba07)
  sole_writes_only    proves only its stores sole (the hop heads' rule) without `backed` (g)

Run: ~/formal-venv/bin/python scripts/formal/ccs_const_window/check.py
"""
import sys

from z3 import (And, Bool, BoolVal, If, Implies, Int, Not, Or, Solver, sat, unsat)

K, J = 3, 2  # heap accesses, constant windows
BUF_READ, STORE, IMG_READ = 0, 1, 2
BIND_WINDOW, BIND_HEAP, BIND_ZERO = 0, 1, 2
SLOTS = 6  # view heap slots 0..SLOTS-1; a slot >= SLOTS is past the heap


def entry(prefix):
    """A heap entry: (id, bytes). id 0 is a null entry (no title bytes)."""
    return Int(f"{prefix}_id"), Int(f"{prefix}_len")


def model(mutant=None, rule_on=True):
    s = Solver()
    # Entries live in the heap when the dispatch runs, per slot.
    live = [entry(f"live{i}") for i in range(SLOTS)]
    for eid, ln in live:
        s.add(eid >= 0, eid <= 8, ln >= 0, ln <= 64)
    # The entries recorded at staging (what the probe would read if it read the recording).
    recorded = [entry(f"rec{i}") for i in range(SLOTS)]
    for eid, ln in recorded:
        s.add(eid >= 0, eid <= 8, ln >= 0, ln <= 64)
    overwritten = Bool("overwritten")  # (e): some slot changed between staging and the probe
    s.add(Implies(Not(overwritten), And([And(r[0] == l[0], r[1] == l[1]) for r, l in zip(recorded, live)])))

    def live_at(slot):
        eid, ln = Int("x_never"), Int("x_never_len")
        for i in range(SLOTS - 1, -1, -1):
            eid = If(slot == i, live[i][0], eid)
            ln = If(slot == i, live[i][1], ln)
        return eid, ln

    def recorded_at(slot):
        eid, ln = Int("y_never"), Int("y_never_len")
        for i in range(SLOTS - 1, -1, -1):
            eid = If(slot == i, recorded[i][0], eid)
            ln = If(slot == i, recorded[i][1], ln)
        return eid, ln

    # The constant buffer the unnamed descriptors index with: its value when the dispatch
    # runs, and the CPU's snapshot. (a) a GPU write by its own Metal name, (b) a GPU write
    # through an aliased section, or a CPU write after the snapshot changes the value.
    snapshot, gpu_value = Int("cb_snapshot"), Int("cb_value")
    gpu_write_own, gpu_write_alias, cpu_write_late = Bool("gpu_write_own"), Bool("gpu_write_alias"), Bool("cpu_write_late")
    s.add(Implies(Not(Or(gpu_write_own, gpu_write_alias, cpu_write_late)), gpu_value == snapshot))
    s.add(snapshot >= 0, snapshot < SLOTS, gpu_value >= 0, gpu_value < SLOTS)

    # Accesses.
    kind = [Int(f"kind{k}") for k in range(K)]
    named = [Bool(f"named{k}") for k in range(K)]
    bslot = [Int(f"bslot{k}") for k in range(K)]  # its binding slot (named only)
    offset = [Int(f"off{k}") for k in range(K)]
    width = [Int(f"width{k}") for k in range(K)]
    for k in range(K):
        s.add(Or(kind[k] == BUF_READ, kind[k] == STORE, kind[k] == IMG_READ))
        s.add(bslot[k] >= 0, bslot[k] <= SLOTS)  # SLOTS: outside the view heap
        s.add(offset[k] >= 0, width[k] >= 1, offset[k] + width[k] <= 64)
    raw_write = Bool("raw_write")

    # The summary's flags (metal_ccs_summary): an unnamed buffer access, an unnamed store.
    unnamed_buffer = Or([And(Not(named[k]), kind[k] != IMG_READ) for k in range(K)])
    unnamed_write = Or([And(Not(named[k]), kind[k] == STORE) for k in range(K)])
    reads_listed = And(Not(unnamed_buffer), Not(unnamed_write), Not(raw_write))
    if mutant == "any_access_listed":
        reads_listed = And(Or([And(named[k], kind[k] != IMG_READ) for k in range(K)]), Not(raw_write))
    if mutant in ("snapshot_index", "alias_blind_fence"):
        # Unnamed buffer reads resolved at the snapshot's slot (stores still need a name).
        fenced = gpu_write_own if mutant == "alias_blind_fence" else BoolVal(False)
        reads_listed = And(Not(unnamed_write), Not(raw_write), Not(fenced))
    bindings_in_heap = And([Implies(named[k], bslot[k] < SLOTS) for k in range(K)])

    # The wave (W12-165b): an earlier dispatch W, not unknown, and what the rule takes of
    # the aliases of this dispatch's buffer bytes. `backed`: the wave names each access by
    # its section bytes too. `sole`: every buffer access of this dispatch (reads included)
    # is proven the sole GPU name of its bytes; `sole_writes`: its stores alone are.
    w_texture_write = Bool("w_texture_write")
    w_same_name = Bool("w_same_name")  # W stores bytes it touches at the same Metal or title address
    w_alias = Bool("w_alias")  # W stores bytes it touches through another mapping of their section
    backed, sole, sole_writes = Bool("backed"), Bool("sole"), Bool("sole_writes")
    precise = Bool("precise")
    s.add(Implies(sole, sole_writes))
    # A sole GPU name: any other access to the bytes goes through that name.
    s.add(Implies(sole, Not(w_alias)))
    aliases_named = Or(backed, sole)
    if mutant == "alias_unguarded":
        aliases_named = BoolVal(True)
    elif mutant == "sole_writes_only":
        aliases_named = Or(backed, sole_writes)

    # Windows: a recorded slot (or none), its bytes, how the submission bound it, and the
    # entry it bound then (staging), against the live one the probe reads.
    # A window's state: recorded with a slot of the view heap (has_slot), recorded with no
    # slot (null entry, texture, past the heap: the zero buffer, no title bytes), recorded
    # with a slot of another heap, or not recorded at its root offset at all.
    has_slot = [Bool(f"w_has_slot{j}") for j in range(J)]
    other_heap = [Bool(f"w_other_heap{j}") for j in range(J)]
    unrecorded = [Bool(f"w_unrecorded{j}") for j in range(J)]
    foreign = [entry(f"w_foreign{j}") for j in range(J)]  # what such a root reads
    wslot = [Int(f"w_slot{j}") for j in range(J)]
    wbytes = [Int(f"w_bytes{j}") for j in range(J)]
    bind = [Int(f"w_bind{j}") for j in range(J)]
    short = [Bool(f"w_short{j}") for j in range(J)]  # Fallback::Short at binding
    bound = [entry(f"w_bound{j}") for j in range(J)]
    checked, shadow = Bool("bounds_checked"), Bool("window_shadow")
    for j in range(J):
        s.add(wslot[j] >= 0, wslot[j] < SLOTS, wbytes[j] >= 1, wbytes[j] <= 64)
        s.add(Not(And(has_slot[j], other_heap[j])), Not(And(has_slot[j], unrecorded[j])), Not(And(other_heap[j], unrecorded[j])))
        s.add(foreign[j][0] >= 1, foreign[j][0] <= 8, foreign[j][1] >= wbytes[j])
        s.add(Or(bind[j] == BIND_WINDOW, bind[j] == BIND_HEAP, bind[j] == BIND_ZERO))
        s.add(bound[j][0] >= 0, bound[j][0] <= 8, bound[j][1] >= 0, bound[j][1] <= 64)
        # A window bind takes a buffer at least the window long (metal_const_window::bind).
        s.add(Implies(bind[j] == BIND_WINDOW, And(bound[j][0] != 0, bound[j][1] >= wbytes[j])))

    def covers(ln, nbytes):
        return ln >= nbytes

    def window_bound(j, probed):
        """None (accepted) as a Z3 Bool: `window_bound` of metal_ccs_hazards.rs."""
        pid, pln = probed
        same = And(bound[j][0] == pid, bound[j][1] == pln)
        if mutant == "no_bound_eq_live":
            same = BoolVal(True)
        heap_ok = Not(Or(short[j], Not(covers(pln, wbytes[j]))))
        if mutant == "no_cover_check":
            heap_ok = BoolVal(True)
        return If(bind[j] == BIND_WINDOW, same,
                  If(bind[j] == BIND_HEAP, Or(checked, heap_ok),
                     Or(Not(And(shadow, Not(checked))), covers(pln, wbytes[j]))))

    def probe(slot):
        return recorded_at(slot) if mutant == "recorded_entry" else live_at(slot)

    windows_ok = []
    for j in range(J):
        # `window_root` + `split::window_probe`: no slot is nothing to list; a slot of the
        # view heap is probed; another heap's slot or no recorded window stays unknown.
        if mutant == "other_heap_known":
            listable = Not(unrecorded[j])
        elif mutant == "unrecorded_known":
            listable = Not(other_heap[j])
        else:
            listable = Not(Or(other_heap[j], unrecorded[j]))
        windows_ok.append(And(listable, Implies(has_slot[j], window_bound(j, probe(wslot[j])))))
    rule = rule_on
    known = And(BoolVal(rule), reads_listed, bindings_in_heap, And(windows_ok), aliases_named)
    # `collect_in`: a dispatch listed through its binding slots reads any texture (E2);
    # without them only the summary's unnamed image read under precise hazards does.
    unnamed_image_read = Or([And(Not(named[k]), kind[k] == IMG_READ) for k in range(K)])
    texture_read = Or(known, And(precise, unnamed_image_read))
    if mutant == "drop_texture_read":
        texture_read = And(precise, unnamed_image_read)

    # Listed: each binding slot's probed entry, each window slot's probed entry; the kind
    # each binding slot takes is the summary's (a store through it: a write).
    def listed_covers(eid, lo, hi, write):
        opts = []
        for k in range(K):
            pid, pln = probe(bslot[k])
            takes_write = Or([And(named[m], bslot[m] == bslot[k], kind[m] == STORE) for m in range(K)])
            opts.append(And(named[k], pid == eid, lo >= 0, hi <= pln, Or(Not(write), takes_write)))
        for j in range(J):
            pid, pln = probe(wslot[j])
            opts.append(And(has_slot[j], pid == eid, lo >= 0, hi <= pln, Not(write)))
        return Or(opts)

    # GPU semantics: what each access touches when it runs.
    ok = []
    texture_any = texture_read  # E2 under the rule: image reads read any texture
    for k in range(K):
        idx_slot = gpu_value  # the slot an unnamed descriptor really reads
        if mutant in ("snapshot_index", "alias_blind_fence"):
            # The mutants list the snapshot's slot for an unnamed read.
            pid_s, pln_s = live_at(snapshot)
            eid_r, ln_r = live_at(idx_slot)
            unnamed_ok = And(eid_r == pid_s, offset[k] + width[k] <= pln_s)
        else:
            unnamed_ok = BoolVal(False)
        eid, ln = live_at(bslot[k])
        # The planner's premise for every listed view (exact list, E2 alike): an access
        # through a view stays inside the view's bytes.
        s.add(Implies(named[k], offset[k] + width[k] <= ln))
        s.add(Implies(Not(named[k]), offset[k] + width[k] <= live_at(gpu_value)[1]))
        # A named access reads or writes the live entry at its binding slot, bounded by it.
        touched_named = Implies(eid != 0, listed_covers(eid, offset[k], offset[k] + width[k], kind[k] == STORE))
        ok.append(If(kind[k] == IMG_READ, texture_any,
                     If(named[k], touched_named, unnamed_ok)))
    for j in range(J):
        eid, ln = live_at(wslot[j])
        # What the window root reads at GPU time.
        reads_bound = And(bind[j] == BIND_WINDOW)
        reads_heap = Or(bind[j] == BIND_HEAP, And(bind[j] == BIND_ZERO, shadow))
        span = If(checked, If(ln < wbytes[j], ln, wbytes[j]), wbytes[j])
        ok.append(Implies(has_slot[j], And(
            Implies(reads_bound, Implies(bound[j][0] != 0, listed_covers(bound[j][0], 0, wbytes[j], False))),
            Implies(reads_heap, Implies(eid != 0, listed_covers(eid, 0, span, False))),
        )))
        # A window with no slot reads the zero buffer: no title bytes. One of another heap,
        # or not recorded, reads a title entry no list here names unless by chance.
        ok.append(Implies(Or(other_heap[j], unrecorded[j]), listed_covers(foreign[j][0], 0, wbytes[j], False)))
    # (f), (g): the wave's decision for this dispatch after W (`HazardWave::record`):
    # a barrier on texture_write && texture_read, or a buffer overlap by address, or by
    # section bytes when the wave is backed.
    image_read = Or([kind[k] == IMG_READ for k in range(K)])
    buffer = Or(Or([And(named[k], kind[k] != IMG_READ) for k in range(K)]), Or(has_slot))
    race = Or(And(w_texture_write, image_read), And(Or(w_same_name, w_alias), buffer))
    barrier = Or(And(w_texture_write, texture_read), And(w_same_name, buffer), And(backed, w_alias, buffer))
    ok.append(Implies(race, barrier))
    sound = Implies(known, And(ok))
    return s, sound, known


def window_steps(mutant=None):
    """OFF and NO_ANY over the two step functions (metal_ccs_const_window.rs)."""
    MARK, PROBE, READ_ANY = 0, 1, 2

    def root_step(probe_some, split, cw):
        if mutant == "off_probes":
            return If(probe_some, PROBE, If(split, READ_ANY, MARK))
        if mutant == "read_any_fallback":
            return If(And(Not(split), Not(cw)), MARK, If(probe_some, PROBE, READ_ANY))
        return If(And(Not(split), Not(cw)), MARK, If(probe_some, PROBE, If(split, READ_ANY, MARK)))

    def base_root_step(probe_some, split):
        return If(Not(split), MARK, If(probe_some, PROBE, READ_ANY))

    AGREED = 3

    def probe_step(mismatch, split):
        return If(Not(mismatch), AGREED, If(split, READ_ANY, MARK))

    def base_probe_step(mismatch, split):
        # Base: probes happen only under the split; a mismatch reads any bytes.
        return If(Not(mismatch), AGREED, READ_ANY)

    probe_some, split, cw, mismatch = Bool("probe_some"), Bool("split"), Bool("cw"), Bool("mismatch")
    off = And(root_step(probe_some, split, False) == base_root_step(probe_some, split),
              Implies(split, probe_step(mismatch, split) == base_probe_step(mismatch, split)))
    no_any = Implies(And(cw, Not(split)), And(root_step(probe_some, split, cw) != READ_ANY,
                                              probe_step(mismatch, split) != READ_ANY))
    return off, no_any


def proves(s, prop):
    s.push()
    s.add(Not(prop))
    r = s.check()
    s.pop()
    return r == unsat


def main():
    failures = []
    s, sound, known = model()
    if not proves(s, sound):
        failures.append("SOUND (base)")
    # The rule does know something: a dispatch with an unnamed image read and a window.
    s.push()
    s.add(known)
    if s.check() != sat:
        failures.append("VACUOUS (base knows nothing)")
    s.pop()
    off, no_any = window_steps()
    if not proves(Solver(), off):
        failures.append("OFF (base)")
    if not proves(Solver(), no_any):
        failures.append("NO_ANY (base)")
    # The rule knows a dispatch on the `4e7bba07` wave (not backed) once its accesses are
    # sole names, and one beside an earlier texture writer and an aliased store.
    for extra in [Not(Bool("backed")), And(Bool("w_texture_write"), Bool("w_alias"), Bool("backed"))]:
        s.push()
        s.add(known, extra)
        if s.check() != sat:
            failures.append(f"VACUOUS ({extra})")
        s.pop()
    print("base: SOUND (WAVE included), OFF, NO_ANY proved" if not failures else f"base FAILED: {failures}")

    killed = 0
    sound_mutants = ["snapshot_index", "alias_blind_fence", "no_cover_check", "any_access_listed",
                     "no_bound_eq_live", "recorded_entry", "other_heap_known", "unrecorded_known",
                     "drop_texture_read", "alias_unguarded", "sole_writes_only"]
    for m in sound_mutants:
        s, sound, _ = model(m)
        s.push()
        s.add(Not(sound))
        r = s.check()
        witness = ""
        if r == sat:
            mo = s.model()
            flags = [str(v) for v in ("gpu_write_own", "gpu_write_alias", "cpu_write_late", "overwritten", "bounds_checked",
                                      "w_texture_write", "w_alias", "backed", "sole", "precise")
                     if mo.eval(Bool(v), model_completion=True)]
            witness = f" (witness flags: {','.join(flags) or '-'})"
        s.pop()
        dead = r == sat
        killed += dead
        print(f"mutant {m:20s} {'killed' if dead else 'SURVIVED'}{witness}")
        if not dead:
            failures.append(f"mutant {m}")
    for m in ["off_probes", "read_any_fallback"]:
        off, no_any = window_steps(m)
        dead = not (proves(Solver(), off) and proves(Solver(), no_any))
        killed += dead
        print(f"mutant {m:20s} {'killed' if dead else 'SURVIVED'}")
        if not dead:
            failures.append(f"mutant {m}")
    # (a)/(b) specifically: the snapshot mutants are sound with no write to the CBV and the
    # heap unchanged, and broken by exactly the write each scenario names.
    writes = ["gpu_write_own", "gpu_write_alias", "cpu_write_late"]
    for m, write, want in [("snapshot_index", None, unsat), ("snapshot_index", "gpu_write_own", sat),
                           ("snapshot_index", "gpu_write_alias", sat), ("snapshot_index", "cpu_write_late", sat),
                           ("alias_blind_fence", "gpu_write_own", unsat), ("alias_blind_fence", "gpu_write_alias", sat)]:
        s, sound, _ = model(m)
        s.add(Not(Bool("overwritten")))
        for w in writes:
            s.add(Bool(w) if w == write else Not(Bool(w)))
        s.add(Not(sound))
        r = s.check()
        verdict = "unsound" if r == sat else "sound"
        print(f"scenario {m:18s} write={write or '-':16s} {verdict}")
        if r != want:
            failures.append(f"scenario {m}/{write}")
    # (e): probing the staged entries is sound exactly while no slot changed after staging.
    for over, want in [(False, unsat), (True, sat)]:
        s, sound, _ = model("recorded_entry")
        s.add(Bool("overwritten") if over else Not(Bool("overwritten")))
        s.add(Not(sound))
        r = s.check()
        print(f"scenario recorded_entry     overwritten={over!s:5s}        {'unsound' if r == sat else 'sound'}")
        if r != want:
            failures.append(f"scenario recorded_entry/{over}")
    total = len(sound_mutants) + 2
    print(f"mutants killed: {killed}/{total}")
    if failures:
        print("FAILED:", ", ".join(failures))
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
