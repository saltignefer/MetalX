#!/usr/bin/env python3
"""TLC model of W12-193: VICTORY_METAL_CCS_HEAP_RESOLVE_V2
(metal_ccs_heap_resolve_v2.rs, `bindings::collect_heap_resolve_v2` and
`collect_rules` in metal_ccs_hazards.rs, the encoder loop of metal_render.rs).

Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each; the asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text.

The world. Buffer bytes live in two sections: S1, mapped twice (mappings A
and B: disjoint Metal and title names, W12-165b P1), and S2, mapped once
(P, private title memory: `sole_gpu_name`). Textures are one location T
(R1). The backing of A and B is VIEW (`title_backing` gives the section) or
UNPROVEN, chosen by TLC.

A dispatch (N of them, in submission order) has a class and named accesses:
  named   an exact slot list
  robuf   no exact list: one unnamed buffer read (a resource-heap buffer
          load whose slot comes from title memory) that reaches S1, S2 or T
          at run time, any of them (the 101 of W12-193)
  image   no exact list: one heap image read of T (W12-180's 75)
  uwrite  no exact list: one unnamed store to S1 or S2 (the 3 V1 refuses)
Each also may store through A or P, read through B, and read or write the
texture by a listed binding. Its run-time footprint is every one of those.

The planner (mirrors the Rust). A dispatch's view: `unknown`, its listed
accesses by mapping, `anyRead`, `texR`, `texW`. In a `backed` plan (the
encoder's own choice, `ConcurrentCs::proves_backing`) a listed access of A
or B with an UNPROVEN backing makes its dispatch unknown, and two listed
accesses of A and B compare as S1's bytes. A dispatch with no exact list
is unknown unless the rule (`1`, live) admits it (V1: no unnamed store):
robuf takes `anyRead` and `texR` (V2, V3), image `texR` alone (E2); then,
in a plan that is not `backed`, V4: each listed access the wildcard does
not cover (stores with `anyRead`, every access without) must be the sole
GPU name of its bytes (P), else unknown. `shadow`'s live plan is `off`'s.
The wave joins the views of its dispatches; a dispatch that conflicts with
the wave gets a barrier and starts a new wave. Conflict: unknown on either
side; two listed accesses of one name (or of S1 by backing) with a write;
`anyRead` against a listed store of the other side; a texture write
against a texture access.

The GPU (`Exec`). Dispatches of one wave run their footprints' operations
interleaved in any order; a barrier waits for the whole wave. Memory keeps
the last writer of each location.

Checked:
  NoMissedHazard  two dispatches of one wave have no RAW, WAR or WAW pair
                  in their run-time footprints (so no interleaving inside
                  any wave of any multi-wave sequence can race), save the
                  base planner's own assumption (`BasePair`): two
                  exact-list dispatches of a plan that is not `backed`
                  meet by name only. Every pair the rule's dispatches are
                  in, and every pair of a `backed` plan, is exact.
  SeqConsistent   (Exec; outside `BaseRace`) every read sees the writer program order gives it
                  (its own write allowed), and the final memory is the last
                  writer's: the interleaved run equals the serial one.
  Parity          under `shadow` every live view equals `off`'s.
  NoBackingLost   under `1` a dispatch `off` knows stays known: the rule
                  forces no backing on any dispatch (W12-180 H4's
                  `backing_lost`).
  FailClosed      under `1` an uwrite dispatch is unknown.
  Rescued (witness, expected violated): under `1` an robuf dispatch is
                  known and shares a wave with another dispatch.

Mutants (each must be killed):
  no_any_read           robuf's unnamed read is not a read of any bytes
  no_texture_read       robuf's unnamed read is not a read of any texture
  any_read_one_sided    only the wave's anyRead meets the next one's stores
  join_drops_any_read   the wave join keeps the newest anyRead only
  stale_name            robuf's read named by the CPU snapshot (P) instead
  admit_uwrite          V1 admits an unnamed store (listed as nothing)
  v4_off                no sole-name check of a rescued dispatch's stores
  reads_unguarded       an image dispatch's reads skip V4 (no wildcard)
  sole_ignores_aliases  `sole_gpu_name` holds for a section view mapping
  unproven_known        a backed plan keeps an UNPROVEN backing known
  overlap_writes_only   two listed accesses conflict only when both write
  wave_last_only        a dispatch compared with the wave's last alone
  texture_write_as_read a listed texture write planned as a read
  shadow_leaks          `shadow`'s live plan takes the rule
  force_backed          the rule plans every encoder backed (W12-180 H4)
  backing_compare_off   a backed plan compares A and B by name only

Usage: check.py [--jar tla2tools.jar] [--only NAME]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

M = "CcsHeapV2"

SPEC = r"""
---- MODULE CcsHeapV2 ----
EXTENDS Naturals, FiniteSets, TLC
CONSTANTS Mut, N, Exec, Mode, Classes, Texs, Tgts

Idx == 1..N
Sec(m) == IF m = "P" THEN "S2" ELSE "S1"
Sole(m) == IF Mut = "sole_ignores_aliases" THEN TRUE ELSE m = "P"

Shapes == {d \in [cls: Classes, st: {"none", "A", "P"}, rd: {"none", "B"}, tex: Texs, tgt: Tgts] :
             /\ (d.cls \notin {"robuf", "uwrite"} => d.tgt = "S1")
             /\ (d.cls = "uwrite" => d.tgt # "T")}

\* The run-time footprint: <<location, op>>.
Foot(d) ==
    (IF d.st = "none" THEN {} ELSE {<<Sec(d.st), "W">>})
    \cup (IF d.rd = "none" THEN {} ELSE {<<Sec(d.rd), "R">>})
    \cup (IF d.tex = "none" THEN {} ELSE {<<"T", d.tex>>})
    \cup (CASE d.cls = "robuf" -> {<<d.tgt, "R">>}
            [] d.cls = "image" -> {<<"T", "R">>}
            [] d.cls = "uwrite" -> {<<d.tgt, "W">>}
            [] OTHER -> {})

Listed(d) == (IF d.st = "none" THEN {} ELSE {<<d.st, "W">>}) \cup (IF d.rd = "none" THEN {} ELSE {<<d.rd, "R">>})
NoExact(d) == d.cls \in {"robuf", "image", "uwrite"}
Admits(d) == d.cls \in {"robuf", "image"} \/ (Mut = "admit_uwrite" /\ d.cls = "uwrite")
Known == [unknown |-> FALSE, acc |-> {}, anyRead |-> FALSE, texR |-> FALSE, texW |-> FALSE]
Unknown == [Known EXCEPT !.unknown = TRUE]

\* The view of `d` with the rule live (`rule`) in a plan `backed`, the
\* backing of A and B `bk`.
View(d, rule, backed, bk) ==
    LET texW == d.tex = "W" /\ Mut # "texture_write_as_read"
        texR == d.tex = "R" \/ (d.tex = "W" /\ Mut = "texture_write_as_read")
        base == [Known EXCEPT !.acc = Listed(d), !.texR = texR, !.texW = texW]
        unproven == backed /\ bk = "UNPROVEN" /\ Mut # "unproven_known" /\ \E a \in Listed(d) : a[1] # "P"
        wild == d.cls \in {"robuf", "uwrite"}
        resc == [base EXCEPT
                   !.anyRead = wild /\ Mut \notin {"no_any_read", "stale_name"},
                   !.texR = texR \/ ((d.cls = "image" \/ wild) /\ Mut # "no_texture_read"),
                   !.acc = IF Mut = "stale_name" /\ wild THEN Listed(d) \cup {<<"P", "R">>} ELSE Listed(d)]
        need == IF Mut = "reads_unguarded" THEN {a \in resc.acc : a[2] = "W"}
                ELSE {a \in resc.acc : ~resc.anyRead \/ a[2] = "W"}
        v4 == backed \/ Mut = "v4_off" \/ \A a \in need : Sole(a[1])
    IN  IF unproven THEN Unknown
        ELSE IF ~NoExact(d) THEN base
        ELSE IF ~(rule /\ Admits(d)) THEN Unknown
        ELSE IF ~v4 THEN Unknown
        ELSE resc

Overlap(a, b, backed, bk) ==
    \/ a[1] = b[1]
    \/ (backed /\ bk = "VIEW" /\ Mut # "backing_compare_off" /\ a[1] # "P" /\ b[1] # "P")

Writes(v) == \E a \in v.acc : a[2] = "W"

Conflict(w, n, backed, bk) ==
    \/ w.unknown \/ n.unknown
    \/ \E a \in w.acc, b \in n.acc :
         Overlap(a, b, backed, bk) /\ IF Mut = "overlap_writes_only" THEN a[2] = "W" /\ b[2] = "W" ELSE a[2] = "W" \/ b[2] = "W"
    \/ (w.anyRead /\ Writes(n))
    \/ (Mut # "any_read_one_sided" /\ n.anyRead /\ Writes(w))
    \/ ((w.texR \/ w.texW) /\ n.texW)
    \/ (w.texW /\ (n.texR \/ n.texW))

Join(w, n) ==
    [unknown |-> w.unknown \/ n.unknown, acc |-> w.acc \cup n.acc,
     anyRead |-> IF Mut = "join_drops_any_read" THEN n.anyRead ELSE w.anyRead \/ n.anyRead,
     texR |-> w.texR \/ n.texR, texW |-> w.texW \/ n.texW]

RuleLive == Mode = "on" \/ (Mode = "shadow" /\ Mut = "shadow_leaks")
\* The plan's backing: the encoder's own; W12-180's H4 forces it.
Backed(own) == own \/ (Mut = "force_backed" /\ Mode = "on")

VARIABLES d, bk, own, bar, mem, done, seen, cur

vars == <<d, bk, own, bar, mem, done, seen, cur>>

LiveView(k) == View(d[k], RuleLive, Backed(own), bk)
OffView(k) == View(d[k], FALSE, own, bk)

\* The planner, one dispatch at a time: the wave's joined view, the last
\* dispatch's view, and the dispatches that take a barrier before them.
RECURSIVE PlanTo(_)
PlanTo(k) ==
    IF k = 1 THEN [wave |-> LiveView(1), last |-> LiveView(1), bar |-> {}]
    ELSE LET p == PlanTo(k - 1)
             v == LiveView(k)
             cmp == IF Mut = "wave_last_only" THEN p.last ELSE p.wave
             b == Conflict(cmp, v, Backed(own), bk)
         IN [wave |-> IF b THEN v ELSE Join(p.wave, v), last |-> v, bar |-> IF b THEN p.bar \cup {k} ELSE p.bar]

WaveOf(k) == Cardinality({b \in bar : b <= k}) + 1
Waves == WaveOf(N)

Init ==
    /\ d \in [Idx -> Shapes]
    /\ bk \in {"VIEW", "UNPROVEN"}
    /\ own \in BOOLEAN
    /\ bar = PlanTo(N).bar
    /\ mem = [l \in {"S1", "S2", "T"} |-> 0]
    /\ done = [k \in Idx |-> {}]
    /\ seen = {}
    /\ cur = 1

\* The GPU: the dispatches of wave `cur` run their operations in any
\* interleaving; the barrier waits for the whole wave.
Run ==
    /\ Exec /\ cur <= Waves
    /\ \E k \in Idx, op \in {"R", "W"}, l \in {"S1", "S2", "T"} :
         /\ WaveOf(k) = cur
         /\ <<l, op>> \in Foot(d[k]) \ done[k]
         /\ done' = [done EXCEPT ![k] = @ \cup {<<l, op>>}]
         /\ IF op = "W" THEN mem' = [mem EXCEPT ![l] = k] /\ seen' = seen
            ELSE seen' = seen \cup {<<k, l, mem[l]>>} /\ mem' = mem
    /\ UNCHANGED <<d, bk, own, bar, cur>>

Barrier ==
    /\ Exec /\ cur <= Waves
    /\ \A k \in Idx : WaveOf(k) = cur => done[k] = Foot(d[k])
    /\ cur' = cur + 1
    /\ UNCHANGED <<d, bk, own, bar, mem, done, seen>>

Next == Run \/ Barrier

Spec == Init /\ [][Next]_vars

\* ---- properties ----
Hazard(x, y) == \E p \in Foot(x), q \in Foot(y) : p[1] = q[1] /\ (p[2] = "W" \/ q[2] = "W")
Missed(a, b) == a < b /\ WaveOf(a) = WaveOf(b) /\ Hazard(d[a], d[b])

\* The base planner's own assumption, outside the rule: in a plan that is
\* not `backed`, two exact-list dispatches meet only by name, so a store
\* through A and an access through B of the same section are not compared
\* (W12-165b P1 holds the rescued dispatches to more; sole-backing heads
\* and `backed` encoders cover the rest). Only such pairs may be missed.
BasePair(a, b) == ~NoExact(d[a]) /\ ~NoExact(d[b])
BaseRace == \E a, b \in Idx : Missed(a, b) /\ BasePair(a, b)

NoMissedHazard == \A a, b \in Idx : Missed(a, b) => BasePair(a, b) /\ ~own

LastWriter(l, before) ==
    LET ws == {k \in Idx : k < before /\ <<l, "W">> \in Foot(d[k])}
    IN IF ws = {} THEN 0 ELSE CHOOSE k \in ws : \A o \in ws : o <= k

SeqConsistent ==
    BaseRace \/
    /\ \A r \in seen : r[3] = LastWriter(r[2], r[1]) \/ (r[3] = r[1] /\ <<r[2], "W">> \in Foot(d[r[1]]))
    /\ cur > Waves => \A l \in {"S1", "S2", "T"} : mem[l] = LastWriter(l, N + 1)

Parity == Mode = "shadow" => \A k \in Idx : LiveView(k) = OffView(k)

NoBackingLost == Mode = "on" => \A k \in Idx : ~OffView(k).unknown => ~LiveView(k).unknown

FailClosed == Mode = "on" => \A k \in Idx : d[k].cls = "uwrite" => LiveView(k).unknown

Rescued == ~\E a, b \in Idx : a # b /\ d[a].cls = "robuf" /\ ~LiveView(a).unknown /\ WaveOf(a) = WaveOf(b)
====
"""

ALL = '{"named", "robuf", "image", "uwrite"}'
TEX3 = '{"none", "R", "W"}'
SMALL = '{"named", "robuf", "image"}'
TEX2 = '{"none", "W"}'

TGT3 = '{"S1", "S2", "T"}'
PLAN = {"N": 3, "Exec": "FALSE", "Classes": ALL, "Texs": TEX2, "Tgts": TGT3}
TEX = {"N": 3, "Exec": "FALSE", "Classes": '{"named", "robuf"}', "Texs": TEX3, "Tgts": TGT3}
EXEC = {"N": 3, "Exec": "TRUE", "Classes": SMALL, "Texs": '{"none"}', "Tgts": TGT3}
DEEP = {"N": 4, "Exec": "FALSE", "Classes": '{"named", "robuf"}', "Texs": '{"none"}', "Tgts": '{"S1", "S2"}'}

SAFE = ["NoMissedHazard", "Parity", "NoBackingLost", "FailClosed"]

# (name, mutant, mode, invariants, expect violation, constants)
RUNS = [
    ("plan_on", "none", "on", SAFE, False, PLAN),
    ("plan_shadow", "none", "shadow", SAFE, False, PLAN),
    ("plan_off", "none", "off", SAFE, False, PLAN),
    ("exec_on", "none", "on", SAFE + ["SeqConsistent"], False, EXEC),
    ("tex_on", "none", "on", SAFE, False, TEX),
    ("exec_off", "none", "off", SAFE + ["SeqConsistent"], False, EXEC),
    ("deep_on", "none", "on", SAFE, False, DEEP),
    ("witness_rescued", "none", "on", ["Rescued"], True, PLAN),
]
MUTANTS = [
    ("no_any_read", "on", PLAN), ("no_texture_read", "on", PLAN), ("any_read_one_sided", "on", PLAN),
    ("join_drops_any_read", "on", PLAN), ("stale_name", "on", PLAN), ("admit_uwrite", "on", PLAN),
    ("v4_off", "on", PLAN), ("reads_unguarded", "on", PLAN), ("sole_ignores_aliases", "on", PLAN),
    ("unproven_known", "on", PLAN), ("overlap_writes_only", "on", PLAN), ("wave_last_only", "on", PLAN),
    ("texture_write_as_read", "on", TEX), ("shadow_leaks", "shadow", PLAN), ("force_backed", "on", PLAN),
    ("backing_compare_off", "on", PLAN),
]
RUNS += [(f"mut_{m}", m, mode, SAFE, True, c) for m, mode, c in MUTANTS]
# The interleaving model kills the soundness mutants on its own.
RUNS += [(f"exec_{m}", m, "on", ["SeqConsistent"], True, EXEC) for m in ("no_any_read", "v4_off", "join_drops_any_read", "wave_last_only")]


def find_jar(arg):
    if arg:
        return arg
    if os.environ.get("TLA2TOOLS_JAR"):
        return os.environ["TLA2TOOLS_JAR"]
    path = pathlib.Path.home() / "formal/tla2tools.jar"
    if path.exists():
        return str(path)
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def run(jar, work, name, mutant, mode, invariants, constants):
    cfg = work / f"{name}.cfg"
    consts = "".join(f"{k} = {v}\n" for k, v in constants.items())
    cfg.write_text(f'CONSTANTS Mut = "{mutant}"\nMode = "{mode}"\n{consts}SPECIFICATION Spec\n'
                   + "".join(f"INVARIANT {inv}\n" for inv in invariants))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "8", "-deadlock",
         "-metadir", str(work / f"states_{name}"), "-config", str(cfg), f"{M}.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    violated = "is violated" in text
    clean = "No error has been found" in text
    which = next((line.split("Invariant ")[1].split(" ")[0] for line in text.splitlines() if "Invariant " in line and "is violated" in line), "")
    distinct = next((line for line in reversed(text.splitlines()) if "distinct states found" in line), "")
    return violated, clean, which, distinct, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar")
    parser.add_argument("--only")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="ccs-heap-resolve-v2-"))
    (work / f"{M}.tla").write_text(SPEC)
    failed = False
    killed = total = 0
    for name, mutant, mode, invariants, expect_violation, constants in RUNS:
        if args.only and args.only != name:
            continue
        violated, clean, which, distinct, text = run(jar, work, name, mutant, mode, invariants, constants)
        ok = violated if expect_violation else (clean and not violated)
        if name.startswith(("mut_", "exec_")) and expect_violation:
            total += 1
            killed += int(violated)
        verdict = ("KILLED" if violated else "SURVIVED") if expect_violation else ("PASS" if ok else "FAIL")
        print(f"{name:28} {mode:7} {verdict:8} {which:16} {distinct.strip()}", flush=True)
        if not ok:
            failed = True
            print(text[-3000:])
    print(f"mutants killed: {killed}/{total}")
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
