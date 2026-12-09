#!/usr/bin/env python3
"""TLC models of W12-159: VICTORY_METAL_EVICTED_FAST (metal_evicted_fast.rs)
and VICTORY_METAL_AHEAD_DEMAND_YIELD (metal_refresh_ahead.rs DemandCut).

Writes the TLA+ modules and one config per run into a scratch directory
(TMPDIR) and runs TLC on each; the asset policy admits no .tla or .cfg file
in the repository, so the specs live here as text.

EvictedFast: one provisional slot on one texture whose staging stops at a
hole page `at`. Concurrent with the submit thread's boundaries run
  - xmem mapping `at` in a host-mapped reservation: the page turns readable,
    then the Remapping's drop notes the range (in flight, epoch bumped,
    count bumped) and only then opens the mapping gate;
  - a reservation released (tables' generation), registered again, and a
    title commit through kernel.rs, which makes an untracked page readable
    and notes nothing;
  - texture changes (content count, flags, keep_refreshing): the store,
    then `TextureWake::changed` (fence, read `armed`, queue the texture).
The boundary takes the woken textures, reads the tables' generation and
the mapping changes (`None` while a note is in flight), and when
`HoleWatch::due` compares the hole key; a slot still due takes the full
check (its entry rebuilt from what it sees), then the park decision
(`park_key_or_hole`: arm, facts, tables, epoch, extent, tracked, tables).
A ghost `stale` is set when a change the full check would see completes.

  NoMiss: at the end of a boundary's wake phase, a slot that was stale
          when the phase began is not parked (the change was before it).

DemandYield: the helper serves a job of S slots in holds of B, taking the
heaps lock only by try_lock while the submit thread does not wait; before
each slot after the first it reads `waiting` and ends the hold, giving the
rest back. The submit thread raises `waiting` and blocks on the lock.

  BoundedWait: while the submit thread waits, the helper serves at most one
               slot of the hold it is in (the one it checked before).
  Exact:       no slot is served twice; when the helper is done, all were.
  Progress:    the submit thread waiting gets the lock (liveness, WF).
TLC's deadlock check is on for DemandYield.

The base runs must find no error; each mutation must be killed, but for
two guards kept as defence in depth, whose removal is shown harmless
(IgnoreInflight, NoSecondTables; see MAP.md).

Usage: check.py [--jar tla2tools.jar] [--only NAME]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

EVICTED = r"""
---- MODULE EvictedFast ----
EXTENDS Naturals, TLC
CONSTANTS Mut, MaxEv

VARIABLES
    readable,   \* the hole page reads now (what committed_extent sees)
    gateOpen,   \* no remap holds the mapping gate (the full check sees readable)
    tracked,    \* the page lies in a registered host-mapped reservation
    tgen,       \* host_pages::generation
    repoch,     \* overlap_epoch of the texture's range
    changes,    \* Epochs::changes (finished notes)
    inflight,   \* notes under way
    facts,      \* the texture's watched facts (count, flags, keep_refreshing)
    armed, queued,
    xpc, tpc, kpc, ev,      \* xmem, texture writer, kernel/table actor; events used
    parked, key,            \* the slot parked on its hole, with its key
    seen,                   \* HoleWatch.seen: <<changes, tables>> or NoSeen
    obs,                    \* facts the last full check saw
    spc, t, c, g1, e, x, f, \* submit thread and its reads
    stale, pend

vars == <<readable, gateOpen, tracked, tgen, repoch, changes, inflight, facts, armed, queued,
          xpc, tpc, kpc, ev, parked, key, seen, obs, spc, t, c, g1, e, x, f, stale, pend>>

\* Epochs::changes answers None while a note is in flight.
None == 1000
NoSeen == <<None, None>>

Init ==
    /\ readable = FALSE /\ gateOpen = TRUE /\ tracked = TRUE /\ tgen = 0 /\ repoch = 0
    /\ changes = 0 /\ inflight = 0 /\ facts = 0 /\ armed = FALSE /\ queued = FALSE
    /\ xpc = "idle" /\ tpc = "idle" /\ kpc = "idle" /\ ev = 0
    /\ parked = FALSE /\ key = [epoch |-> 0, tables |-> 0] /\ seen = NoSeen /\ obs = 0
    /\ spc = "take" /\ t = 0 /\ c = 0 /\ g1 = 0 /\ e = 0 /\ x = FALSE /\ f = 0
    /\ stale = FALSE /\ pend = FALSE

\* ---- xmem host_map of the hole page (tracked) ----
XBegin == xpc = "idle" /\ ev < MaxEv /\ tracked /\ ~readable
          /\ xpc' = "changed" /\ ev' = ev + 1 /\ gateOpen' = FALSE /\ readable' = TRUE
          /\ UNCHANGED <<tracked, tgen, repoch, changes, inflight, facts, armed, queued, tpc, kpc, parked, key, seen, obs, spc, t, c, g1, e, x, f, stale, pend>>
XNote == xpc = "changed" /\ xpc' = "noted" /\ inflight' = inflight + 1
          /\ repoch' = (IF Mut = "NoEpochBump" THEN repoch ELSE repoch + 1)
          /\ UNCHANGED <<readable, gateOpen, tracked, tgen, changes, facts, armed, queued, tpc, kpc, ev, parked, key, seen, obs, spc, t, c, g1, e, x, f, stale, pend>>
XEnd == xpc = "noted" /\ xpc' = "idle" /\ changes' = changes + 1 /\ inflight' = inflight - 1
          /\ gateOpen' = TRUE /\ stale' = TRUE
          /\ UNCHANGED <<readable, tracked, tgen, repoch, facts, armed, queued, tpc, kpc, ev, parked, key, seen, obs, spc, t, c, g1, e, x, f, pend>>

\* ---- a reservation released / registered; a kernel.rs commit (no note) ----
Unregister == kpc = "idle" /\ ev < MaxEv /\ tracked /\ xpc = "idle"
          /\ tracked' = FALSE /\ tgen' = (IF Mut = "NoTables" THEN tgen ELSE tgen + 1) /\ ev' = ev + 1
          /\ UNCHANGED <<readable, gateOpen, repoch, changes, inflight, facts, armed, queued, xpc, tpc, kpc, parked, key, seen, obs, spc, t, c, g1, e, x, f, stale, pend>>
Register == kpc = "idle" /\ ev < MaxEv /\ ~tracked /\ ~readable
          /\ tracked' = TRUE /\ tgen' = (IF Mut = "NoTables" THEN tgen ELSE tgen + 1) /\ ev' = ev + 1
          /\ UNCHANGED <<readable, gateOpen, repoch, changes, inflight, facts, armed, queued, xpc, tpc, kpc, parked, key, seen, obs, spc, t, c, g1, e, x, f, stale, pend>>
KernelCommit == kpc = "idle" /\ ev < MaxEv /\ ~tracked /\ ~readable
          /\ readable' = TRUE /\ stale' = TRUE /\ ev' = ev + 1
          /\ UNCHANGED <<gateOpen, tracked, tgen, repoch, changes, inflight, facts, armed, queued, xpc, tpc, kpc, parked, key, seen, obs, spc, t, c, g1, e, x, f, pend>>

\* ---- a watched texture change: store, then TextureWake::changed ----
TStore == tpc = "idle" /\ ev < MaxEv /\ facts' = facts + 1 /\ tpc' = "stored" /\ ev' = ev + 1
          /\ UNCHANGED <<readable, gateOpen, tracked, tgen, repoch, changes, inflight, armed, queued, xpc, kpc, parked, key, seen, obs, spc, t, c, g1, e, x, f, stale, pend>>
\* Stale unless a full check already saw the stored change.
TChanged == tpc = "stored" /\ tpc' = "idle" /\ stale' = (stale \/ obs # facts)
          /\ (IF armed /\ Mut # "NoWake" THEN queued' = TRUE /\ armed' = FALSE ELSE UNCHANGED <<queued, armed>>)
          /\ UNCHANGED <<readable, gateOpen, tracked, tgen, repoch, changes, inflight, facts, xpc, kpc, ev, parked, key, seen, obs, spc, t, c, g1, e, x, f, pend>>

Env == XBegin \/ XNote \/ XEnd \/ Unregister \/ Register \/ KernelCommit \/ TStore \/ TChanged

\* ---- the submit thread's boundaries ----
Keep == <<readable, gateOpen, tracked, tgen, repoch, changes, inflight, facts, xpc, tpc, kpc, ev>>
Holds(k) == k.tables = tgen /\ k.epoch = repoch
Changes == IF inflight > 0 /\ Mut # "IgnoreInflight" THEN None ELSE changes

STake == spc = "take" /\ spc' = "tables" /\ pend' = stale
          /\ (IF queued THEN parked' = FALSE /\ queued' = FALSE ELSE UNCHANGED <<parked, queued>>)
          /\ UNCHANGED <<Keep, armed, key, seen, obs, t, c, g1, e, x, f, stale>>
STables == spc = "tables" /\ spc' = "changes" /\ t' = tgen
          /\ UNCHANGED <<Keep, armed, queued, parked, key, seen, obs, c, g1, e, x, f, stale, pend>>
SChanges == spc = "changes" /\ c' = Changes
          /\ LET due == ~(Changes # None /\ seen = <<Changes, t>>)
                 look == due /\ Mut # "NeverLook"
             IN /\ spc' = (IF look THEN "compare" ELSE "check")
                /\ seen' = (IF look /\ Mut # "SeenLate" THEN (IF Changes = None THEN NoSeen ELSE <<Changes, t>>) ELSE seen)
          /\ UNCHANGED <<Keep, armed, queued, parked, key, obs, t, g1, e, x, f, stale, pend>>
SCompare == spc = "compare" /\ spc' = (IF Mut = "SeenLate" THEN "seenlate" ELSE "check")
          /\ parked' = (parked /\ key.tables = t /\ key.epoch = repoch)
          /\ UNCHANGED <<Keep, armed, queued, key, seen, obs, t, c, g1, e, x, f, stale, pend>>
\* Mutation SeenLate: the watch takes reads made after the compare.
SSeenLate == spc = "seenlate" /\ spc' = "check"
          /\ seen' = (IF Changes = None THEN NoSeen ELSE <<Changes, tgen>>)
          /\ UNCHANGED <<Keep, armed, queued, parked, key, obs, t, c, g1, e, x, f, stale, pend>>
\* The end of the wake phase: NoMiss is checked here.
SCheck == spc = "check" /\ spc' = (IF parked THEN "take" ELSE "full")
          /\ UNCHANGED <<Keep, armed, queued, parked, key, seen, obs, t, c, g1, e, x, f, stale, pend>>
\* The full check: under the mapping gate (a remap under way reads as the hole).
SFull == spc = "full" /\ gateOpen /\ spc' = (IF readable THEN "take" ELSE "arm")
          /\ stale' = FALSE /\ obs' = facts
          /\ UNCHANGED <<Keep, armed, queued, parked, key, seen, t, c, g1, e, x, f, pend>>
\* park_key_or_hole: arm (SeqCst + fence), then the facts.
SArm == spc = "arm" /\ spc' = "facts"
          /\ (IF Mut = "ArmLate" THEN UNCHANGED armed ELSE armed' = TRUE)
          /\ UNCHANGED <<Keep, queued, parked, key, seen, obs, t, c, g1, e, x, f, stale, pend>>
SFacts == spc = "facts" /\ f' = facts /\ spc' = (IF facts # obs THEN "take" ELSE IF Mut = "ArmLate" THEN "armlate" ELSE "g1")
          /\ UNCHANGED <<Keep, armed, queued, parked, key, seen, obs, t, c, g1, e, x, stale, pend>>
\* Mutation ArmLate: the wake armed after the facts were read.
SArmLate == spc = "armlate" /\ spc' = "g1" /\ armed' = TRUE
          /\ UNCHANGED <<Keep, queued, parked, key, seen, obs, t, c, g1, e, x, f, stale, pend>>
SG1 == spc = "g1" /\ g1' = tgen /\ spc' = (IF Mut = "EpochAfterExtent" THEN "extent" ELSE "epoch")
          /\ UNCHANGED <<Keep, armed, queued, parked, key, seen, obs, t, c, e, x, f, stale, pend>>
SEpoch == spc = "epoch" /\ e' = repoch /\ spc' = (IF Mut = "EpochAfterExtent" THEN "tracked" ELSE "extent")
          /\ UNCHANGED <<Keep, armed, queued, parked, key, seen, obs, t, c, g1, x, f, stale, pend>>
SExtent == spc = "extent" /\ x' = readable
          /\ spc' = (IF readable THEN "take" ELSE IF Mut = "EpochAfterExtent" THEN "epoch" ELSE "tracked")
          /\ UNCHANGED <<Keep, armed, queued, parked, key, seen, obs, t, c, g1, e, f, stale, pend>>
STracked == spc = "tracked" /\ spc' = (IF tracked \/ Mut = "ParkUntracked" THEN "g2" ELSE "take")
          /\ UNCHANGED <<Keep, armed, queued, parked, key, seen, obs, t, c, g1, e, x, f, stale, pend>>
SG2 == spc = "g2" /\ spc' = "take"
          /\ (IF tgen = g1 \/ Mut = "NoSecondTables"
             THEN parked' = TRUE /\ key' = [epoch |-> e, tables |-> g1]
             ELSE UNCHANGED <<parked, key>>)
          /\ UNCHANGED <<Keep, armed, queued, seen, obs, t, c, g1, e, x, f, stale, pend>>

Submit == STake \/ STables \/ SChanges \/ SCompare \/ SSeenLate \/ SArmLate \/ SCheck \/ SFull \/ SArm \/ SFacts \/ SG1 \/ SEpoch \/ SExtent \/ STracked \/ SG2

Next == Env \/ Submit
Spec == Init /\ [][Next]_vars

NoMiss == spc = "check" /\ pend => ~parked
====
"""

DEMAND = r"""
---- MODULE DemandYield ----
EXTENDS Naturals, FiniteSets, TLC
CONSTANTS Mut, S, B, Rounds

VARIABLES owner, waiting, spc, rounds, hpc, at, hold, i, served, servedWaiting, hits
vars == <<owner, waiting, spc, rounds, hpc, at, hold, i, served, servedWaiting, hits>>

Slots == 1..S
Init == owner = "none" /\ waiting = FALSE /\ spc = "idle" /\ rounds = 0
        /\ hpc = "try" /\ at = 1 /\ hold = 0 /\ i = 0 /\ served = {} /\ servedWaiting = 0
        /\ hits = [s \in Slots |-> 0]

\* ---- submit: raise waiting, block on the lock, hold, release ----
SWant == spc = "idle" /\ rounds < Rounds /\ spc' = "wait" /\ waiting' = TRUE /\ rounds' = rounds + 1
        /\ UNCHANGED <<owner, hpc, at, hold, i, served, servedWaiting, hits>>
SLock == spc = "wait" /\ owner = "none" /\ owner' = "submit" /\ waiting' = FALSE /\ spc' = "held"
        /\ UNCHANGED <<rounds, hpc, at, hold, i, served, servedWaiting, hits>>
SFree == spc = "held" /\ owner' = "none" /\ spc' = "idle"
        /\ UNCHANGED <<waiting, rounds, hpc, at, hold, i, served, servedWaiting, hits>>

\* ---- helper: polite try_lock, serve slots, cut on demand, give back ----
HTry == hpc = "try" /\ at <= S
        /\ (IF (~waiting \/ Mut = "Impolite") /\ owner = "none"
           THEN owner' = "helper" /\ hpc' = "serve" /\ hold' = (IF at + B - 1 > S THEN S - at + 1 ELSE B)
                /\ i' = 0 /\ servedWaiting' = 0
           ELSE UNCHANGED <<owner, hpc, hold, i, servedWaiting>>)
        /\ UNCHANGED <<waiting, spc, rounds, at, served, hits>>
\* Before slot i of the hold (i > 0) the waiting flag is read; a cut gives the rest back.
HServe == hpc = "serve" /\ owner = "helper"
        /\ (IF i < hold /\ (i = 0 \/ ~waiting \/ Mut = "NoCut")
           THEN /\ hits' = [hits EXCEPT ![at + i] = @ + 1]
                /\ served' = served \cup {at + i}
                /\ i' = i + 1
                /\ servedWaiting' = (IF waiting THEN servedWaiting + 1 ELSE servedWaiting)
                /\ UNCHANGED <<hpc, at, owner>>
           ELSE /\ hpc' = "release"
                /\ at' = IF Mut = "GiveBackOne" /\ i < hold THEN at + i + 1
                         ELSE IF Mut = "NoGiveBack" THEN at + hold ELSE at + i
                /\ UNCHANGED <<hits, served, i, servedWaiting, owner>>)
        /\ UNCHANGED <<waiting, spc, rounds, hold>>
HRelease == hpc = "release" /\ owner' = "none" /\ hpc' = (IF at > S THEN "done" ELSE "try")
        /\ UNCHANGED <<waiting, spc, rounds, at, hold, i, served, servedWaiting, hits>>

Done == hpc = "done" /\ spc = "idle" /\ rounds = Rounds /\ UNCHANGED vars

Next == SWant \/ SLock \/ SFree \/ HTry \/ HServe \/ HRelease \/ Done
Spec == Init /\ [][Next]_vars /\ WF_vars(SLock) /\ WF_vars(SFree) /\ WF_vars(SWant)
        /\ WF_vars(HServe) /\ WF_vars(HRelease) /\ WF_vars(HTry)

\* Of the slots served while the submit thread waits in one hold: the one
\* checked just before it raised the flag at most.
BoundedWait == servedWaiting <= 1
Exact == /\ \A s \in Slots : hits[s] <= 1
         /\ hpc = "done" => served = Slots
Progress == (spc = "wait") ~> (spc = "held")
====
"""

# (module, name, invariants, properties, expect violation, constants)
E = "EvictedFast"
D = "DemandYield"
RUNS = [
    (E, "base", ["NoMiss"], [], False, {"MaxEv": 4}),
    (E, "NoTables", ["NoMiss"], [], True, {"MaxEv": 4}),
    (E, "NoEpochBump", ["NoMiss"], [], True, {"MaxEv": 3}),
    # Redundant guards (MAP.md): with them removed NoMiss still holds.
    (E, "IgnoreInflight", ["NoMiss"], [], False, {"MaxEv": 4}),
    (E, "SeenLate", ["NoMiss"], [], True, {"MaxEv": 3}),
    (E, "NeverLook", ["NoMiss"], [], True, {"MaxEv": 3}),
    (E, "ArmLate", ["NoMiss"], [], True, {"MaxEv": 3}),
    (E, "NoWake", ["NoMiss"], [], True, {"MaxEv": 3}),
    (E, "EpochAfterExtent", ["NoMiss"], [], True, {"MaxEv": 3}),
    (E, "ParkUntracked", ["NoMiss"], [], True, {"MaxEv": 3}),
    (E, "NoSecondTables", ["NoMiss"], [], False, {"MaxEv": 4}),
    (D, "base", ["BoundedWait", "Exact"], ["Progress"], False, {"S": 5, "B": 3, "Rounds": 3}),
    (D, "NoCut", ["BoundedWait"], [], True, {"S": 5, "B": 3, "Rounds": 3}),
    (D, "GiveBackOne", ["Exact"], [], True, {"S": 5, "B": 3, "Rounds": 3}),
    (D, "NoGiveBack", ["Exact"], [], True, {"S": 5, "B": 3, "Rounds": 3}),
]


def find_jar(arg):
    if arg:
        return arg
    if os.environ.get("TLA2TOOLS_JAR"):
        return os.environ["TLA2TOOLS_JAR"]
    for path in (pathlib.Path.home() / "formal/tla2tools.jar",):
        if path.exists():
            return str(path)
    for root in ("/work/data", os.path.expanduser("~")):
        for path in pathlib.Path(root).glob("**/tla2tools*.jar"):
            return str(path)
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def run(jar, work, module, name, invariants, properties, constants):
    cfg = work / f"{module}_{name}.cfg"
    consts = "".join(f"{k} = {v}\n" for k, v in constants.items())
    cfg.write_text(f'CONSTANTS Mut = "{name}"\n{consts}SPECIFICATION Spec\n'
                   + "".join(f"INVARIANT {inv}\n" for inv in invariants)
                   + "".join(f"PROPERTY {p}\n" for p in properties))
    states = work / f"states_{module}_{name}"
    # EvictedFast's environment stops after MaxEv events: its last states only
    # stutter, so the deadlock check is off there; DemandYield ends in `Done`.
    flags = ["-deadlock"] if module == E else []
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4", *flags,
         "-metadir", str(states), "-config", str(cfg), f"{module}.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    violated = "is violated" in text or "Deadlock reached" in text
    clean = "No error has been found" in text
    distinct = next((line for line in text.splitlines() if "distinct states found" in line), "")
    return violated, clean, distinct, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar")
    parser.add_argument("--only")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="evicted-fast-"))
    (work / f"{E}.tla").write_text(EVICTED)
    (work / f"{D}.tla").write_text(DEMAND)
    failed = False
    for module, name, invariants, properties, expect_violation, constants in RUNS:
        if args.only and args.only != name:
            continue
        violated, clean, distinct, text = run(jar, work, module, name, invariants, properties, constants)
        ok = violated if expect_violation else (clean and not violated)
        verdict = ("KILLED" if violated else "SURVIVED") if expect_violation else ("PASS" if ok else "FAIL")
        checks = "+".join(invariants + properties)
        print(f"{module:12} {name:18} {checks:28} {verdict:8} {distinct.strip()}")
        if not ok:
            failed = True
            print(text[-3000:])
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
