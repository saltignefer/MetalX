#!/usr/bin/env python3
"""TLC model of W12-189: VICTORY_METAL_HEAPS_LOCK_DIET
(crates/victory-gpu/src/backend/metal_heaps_lock_diet.rs, the helper's
`refresh_ahead_pool` and `pure_pass` take in metal/pure_slots.rs).

Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each; the asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text. MAP.md maps it to code.

Actors, S pool slots, one heaps lock `lock`, one views lock `views`:
  - helper (`metal-refresh-ahead`): one job over S slots, holds of one slot.
    Before each try for the lock it fills the answers of the slots ahead
    (`Prefetch::fill`): `heap_epoch` read first (a move drops the answers
    kept), then per slot `section_retires` and the pool memory, then the
    resolve (views lock tried, never waited for; the section map and the
    memory as they are now; a retired section gives no answer). Under the
    lock (taken by try only, never while the submit thread waits) it takes
    the slot's answer if the epoch, memory and retires are those read
    (`Prefetch::take` + `par::accept`), else resolves there; then writes
    the entry and publishes the stamp (the hold's epoch, the memory read).
  - submit thread: rounds of: want the lock (raise `waiting`), block for it,
    maybe remap (the section map moves, then `heap_epoch`: two steps under
    the lock), take the views lock (heaps -> views), let both go.
  - title: writes pool memory (no lock), begins retiring a section (span
    gone and `section_retires` moved, pool.rs), releases a texture
    (`heap_epoch` moves with no lock: metal.rs `texture_released`).

  Safe:      every answer taken under the lock is the one the lock holder
             would resolve then (no stale take, no lost eviction: a retired
             section's answer is never taken).
  StaleFree: whenever the submit thread is not between its two remap steps,
             a slot of a live section whose stamp holds (its epoch and
             memory the current ones) holds the entry the section map and
             memory give now. (A section retiring after its slot was
             written is the existing boundary's to handle, as before:
             out of scope here; Safe covers a retire before a take.)
  Complete:  when the helper is done every slot was written.
  Progress:  the submit thread waiting gets the lock (liveness, WF).
TLC's deadlock check is on: the views lock is taken heaps -> views only.

The base run must find no error; each mutation must be killed.

Usage: check.py [--jar tla2tools.jar] [--only NAME]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---- MODULE HeapsLockDiet ----
EXTENDS Naturals, TLC
CONSTANTS Mut, S, MaxEv, SR

Slots == 1..S
NONE == [k |-> "none"]
TRIED == [k |-> "tried"]
NULLV == <<0, 0>>

VARIABLES
    epoch, map, mem, live, ret, ev,      \* the world: heap_epoch, section map, pool memory, spans, retires, events
    lock, views, waiting,                \* heaps lock holder, views lock holder, submit_wants
    entry, stamp, written,               \* the heap: entries, stamps, written this job
    hpc, at, fi, ansEpoch, ans, tRet, tMem, tVal, holdEpoch, cur, bad,
    spc, rounds

world == <<epoch, map, mem, live, ret, ev>>
locks == <<lock, views, waiting>>
heap == <<entry, stamp, written>>
helper == <<hpc, at, fi, ansEpoch, ans, tRet, tMem, tVal, holdEpoch, cur, bad>>
submit == <<spc, rounds>>
vars == <<world, locks, heap, helper, submit>>

Truth(s) == IF live[s] THEN <<map, mem[s]>> ELSE NULLV

Init == /\ epoch = 1 /\ map = 1 /\ mem = [s \in Slots |-> 0] /\ live = [s \in Slots |-> TRUE]
        /\ ret = 0 /\ ev = 0
        /\ lock = "none" /\ views = "none" /\ waiting = FALSE
        /\ entry = [s \in Slots |-> NULLV] /\ stamp = [s \in Slots |-> NONE] /\ written = [s \in Slots |-> FALSE]
        /\ hpc = "fe" /\ at = 1 /\ fi = 1 /\ ansEpoch = 0 /\ ans = [s \in Slots |-> NONE]
        /\ tRet = 0 /\ tMem = 0 /\ tVal = NULLV /\ holdEpoch = 0 /\ cur = NONE /\ bad = FALSE
        /\ spc = "idle" /\ rounds = 0

\* Guard comparisons; the ABA mutations compare modulo 2.
EpochEq(a, b) == IF Mut = "EpochAba" THEN a % 2 = b % 2 ELSE a = b
MemEq(a, b) == IF Mut = "MemAba" THEN a % 2 = b % 2 ELSE a = b

\* ---- helper: fill (off the heaps lock) ----
FE == hpc = "fe"
      /\ (IF epoch # ansEpoch /\ Mut # "EpochReadLate"
          THEN /\ ans' = (IF Mut = "KeepAcrossEpoch" THEN ans ELSE [s \in Slots |-> NONE])
               /\ ansEpoch' = epoch
          ELSE UNCHANGED <<ans, ansEpoch>>)
      /\ fi' = at /\ hpc' = "f1"
      /\ UNCHANGED <<world, locks, heap, at, tRet, tMem, tVal, holdEpoch, cur, bad, submit>>
\* The guards read before the resolve.
F1 == hpc = "f1"
      /\ (IF fi > S THEN hpc' = "try" /\ UNCHANGED <<fi, tRet, tMem>>
          ELSE IF ans[fi] # NONE THEN fi' = fi + 1 /\ UNCHANGED <<hpc, tRet, tMem>>
          ELSE /\ tRet' = (IF Mut = "RetireReadLate" THEN tRet ELSE ret)
               /\ tMem' = (IF Mut = "MemReadLate" THEN tMem ELSE mem[fi])
               /\ hpc' = "f2" /\ UNCHANGED fi)
      /\ UNCHANGED <<world, locks, heap, at, ansEpoch, ans, tVal, holdEpoch, cur, bad, submit>>
\* The resolve: the views lock tried (busy: no answer); the section map and
\* memory as they are (no heaps lock); a retired section gives none.
F2 == hpc = "f2"
      /\ (IF views = "none" /\ live[fi]
          THEN views' = "helper" /\ tVal' = <<map, mem[fi]>> /\ hpc' = "f3" /\ UNCHANGED <<ans, fi>>
          ELSE ans' = [ans EXCEPT ![fi] = TRIED] /\ fi' = fi + 1 /\ hpc' = "f1" /\ UNCHANGED <<views, tVal>>)
      /\ UNCHANGED <<world, lock, waiting, heap, at, ansEpoch, tRet, tMem, holdEpoch, cur, bad, submit>>
F3 == hpc = "f3"
      /\ (LET r == IF Mut = "RetireReadLate" THEN ret ELSE tRet
              m == IF Mut = "MemReadLate" THEN mem[fi] ELSE tMem
          IN ans' = [ans EXCEPT ![fi] = [k |-> "ans", v |-> tVal, me |-> m, rt |-> r]])
      /\ ansEpoch' = (IF Mut = "EpochReadLate" THEN epoch ELSE ansEpoch)
      /\ views' = (IF Mut = "ViewsHeld" THEN views ELSE "none")
      /\ fi' = fi + 1 /\ hpc' = "f1"
      /\ UNCHANGED <<world, lock, waiting, heap, at, tRet, tMem, tVal, holdEpoch, cur, bad, submit>>

\* ---- helper: the hold ----
\* Polite try (never while the submit thread waits); ViewsHeld blocks for it
\* with the views lock still held.
HTry == hpc = "try" /\ lock = "none" /\ (~waiting \/ Mut = "ViewsHeld")
        /\ lock' = "helper" /\ holdEpoch' = epoch /\ hpc' = "take"
        /\ UNCHANGED <<world, views, waiting, heap, at, fi, ansEpoch, ans, tRet, tMem, tVal, cur, bad, submit>>
Accept(a) == /\ (Mut = "NoEpochGuard" \/ EpochEq(epoch, ansEpoch))
             /\ (Mut = "NoMemGuard" \/ MemEq(mem[at], a.me))
             /\ (Mut = "NoRetireGuard" \/ ret = a.rt)
HTake == hpc = "take"
        /\ (LET a == ans[at]
                taken == a.k = "ans" /\ Accept(a)
                serial == IF live[at] THEN [k |-> "ans", v |-> Truth(at), me |-> mem[at]] ELSE [k |-> "null"]
            IN /\ cur' = (IF taken THEN a ELSE IF Mut = "DropRejected" /\ a.k = "ans" THEN [k |-> "skip"] ELSE serial)
               /\ bad' = (bad \/ (taken /\ a.v # Truth(at))))
        /\ ans' = [ans EXCEPT ![at] = NONE]
        /\ hpc' = "write"
        /\ UNCHANGED <<world, locks, heap, at, fi, ansEpoch, tRet, tMem, tVal, holdEpoch, submit>>
HWrite == hpc = "write"
        /\ (IF cur.k = "ans"
            THEN /\ entry' = [entry EXCEPT ![at] = cur.v]
                 /\ stamp' = [stamp EXCEPT ![at] = [k |-> "stamp", ep |-> holdEpoch, me |-> cur.me]]
                 /\ written' = [written EXCEPT ![at] = TRUE]
            ELSE IF cur.k = "null"
            THEN /\ entry' = [entry EXCEPT ![at] = NULLV] /\ stamp' = [stamp EXCEPT ![at] = NONE]
                 /\ written' = [written EXCEPT ![at] = TRUE]
            ELSE UNCHANGED heap)
        /\ hpc' = "release"
        /\ UNCHANGED <<world, locks, at, fi, ansEpoch, ans, tRet, tMem, tVal, holdEpoch, cur, bad, submit>>
HRelease == hpc = "release"
        /\ lock' = "none"
        /\ views' = (IF views = "helper" THEN "none" ELSE views)
        /\ at' = at + 1 /\ hpc' = (IF at + 1 > S THEN "done" ELSE "fe")
        /\ UNCHANGED <<world, waiting, heap, fi, ansEpoch, ans, tRet, tMem, tVal, holdEpoch, cur, bad, submit>>

\* ---- submit thread ----
SWant == spc = "idle" /\ rounds < SR /\ waiting' = TRUE /\ spc' = "want"
        /\ UNCHANGED <<world, lock, views, heap, helper, rounds>>
SLock == spc = "want" /\ lock = "none" /\ lock' = "submit" /\ waiting' = FALSE /\ spc' = "held"
        /\ UNCHANGED <<world, views, heap, helper, rounds>>
\* A remap under the lock: the section map moves, then the epoch (GuardFirst: the other way).
SRemap == spc = "held" /\ ev < MaxEv /\ ev' = ev + 1 /\ spc' = "remap2"
        /\ (IF Mut = "GuardFirst" THEN epoch' = epoch + 1 /\ UNCHANGED map ELSE map' = map + 1 /\ UNCHANGED epoch)
        /\ UNCHANGED <<mem, live, ret, locks, heap, helper, rounds>>
SRemap2 == spc = "remap2" /\ spc' = "held"
        /\ (IF Mut = "GuardFirst" THEN map' = map + 1 /\ UNCHANGED epoch ELSE epoch' = epoch + 1 /\ UNCHANGED map)
        /\ UNCHANGED <<mem, live, ret, ev, locks, heap, helper, rounds>>
SViews == spc = "held" /\ views = "none" /\ views' = "submit" /\ spc' = "vheld"
        /\ UNCHANGED <<world, lock, waiting, heap, helper, rounds>>
SFree == spc = "vheld" /\ views' = "none" /\ lock' = "none" /\ spc' = "idle" /\ rounds' = rounds + 1
        /\ UNCHANGED <<world, waiting, heap, helper>>

\* ---- title ----
TMem(s) == ev < MaxEv /\ ev' = ev + 1 /\ mem' = [mem EXCEPT ![s] = @ + 1]
        /\ UNCHANGED <<epoch, map, live, ret, locks, heap, helper, submit>>
TRetire(s) == ev < MaxEv /\ live[s] /\ ev' = ev + 1 /\ live' = [live EXCEPT ![s] = FALSE] /\ ret' = ret + 1
        /\ UNCHANGED <<epoch, map, mem, locks, heap, helper, submit>>
TEpoch == ev < MaxEv /\ ev' = ev + 1 /\ epoch' = epoch + 1
        /\ UNCHANGED <<map, mem, live, ret, locks, heap, helper, submit>>

Done == hpc = "done" /\ spc = "idle" /\ rounds = SR /\ ev = MaxEv /\ UNCHANGED vars

Helper == FE \/ F1 \/ F2 \/ F3 \/ HTry \/ HTake \/ HWrite \/ HRelease
Submit == SWant \/ SLock \/ SRemap \/ SRemap2 \/ SViews \/ SFree
Title == TEpoch \/ \E s \in Slots : TMem(s) \/ TRetire(s)
Next == Helper \/ Submit \/ Title \/ Done
Spec == Init /\ [][Next]_vars /\ WF_vars(Helper) /\ WF_vars(Submit)

Safe == ~bad
StaleFree == spc # "remap2" =>
    \A s \in Slots : (stamp[s] # NONE /\ stamp[s].ep = epoch /\ stamp[s].me = mem[s] /\ live[s]) => entry[s] = Truth(s)
Complete == hpc = "done" => \A s \in Slots : written[s]
Progress == (spc = "want") ~> (spc = "held")
====
"""

M = "HeapsLockDiet"
BASE = {"S": 2, "MaxEv": 3, "SR": 2}
INV = ["Safe", "StaleFree", "Complete"]
# (name, invariants, properties, expect violation, constants)
RUNS = [
    ("base", INV, ["Progress"], False, BASE),
    ("NoEpochGuard", ["Safe"], [], True, BASE),
    ("NoMemGuard", ["Safe"], [], True, BASE),
    ("NoRetireGuard", ["Safe"], [], True, BASE),
    ("EpochReadLate", ["Safe"], [], True, BASE),
    ("MemReadLate", ["Safe", "StaleFree"], [], True, BASE),
    ("RetireReadLate", ["Safe"], [], True, BASE),
    ("KeepAcrossEpoch", ["Safe"], [], True, BASE),
    ("GuardFirst", ["Safe"], [], True, BASE),
    ("ViewsHeld", INV, [], True, BASE),
    ("DropRejected", ["Complete"], [], True, BASE),
    ("EpochAba", ["Safe"], [], True, BASE),
    ("MemAba", ["Safe"], [], True, BASE),
]


def find_jar(arg):
    if arg:
        return arg
    if os.environ.get("TLA2TOOLS_JAR"):
        return os.environ["TLA2TOOLS_JAR"]
    path = pathlib.Path.home() / "formal/tla2tools.jar"
    if path.exists():
        return str(path)
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def run(jar, work, name, invariants, properties, constants):
    cfg = work / f"{M}_{name}.cfg"
    consts = "".join(f"{k} = {v}\n" for k, v in constants.items())
    cfg.write_text(f'CONSTANTS Mut = "{name}"\n{consts}SPECIFICATION Spec\n'
                   + "".join(f"INVARIANT {inv}\n" for inv in invariants)
                   + "".join(f"PROPERTY {p}\n" for p in properties))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4",
         "-metadir", str(work / f"states_{name}"), "-config", str(cfg), f"{M}.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    violated = "is violated" in text or "Deadlock reached" in text
    clean = "No error has been found" in text
    distinct = next((line for line in reversed(text.splitlines())
                     if "distinct states found" in line and "left on queue" in line and "Progress(" not in line), "")
    return violated, clean, distinct, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar")
    parser.add_argument("--only")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="heaps-lock-diet-"))
    (work / f"{M}.tla").write_text(SPEC)
    failed = False
    for name, invariants, properties, expect_violation, constants in RUNS:
        if args.only and args.only != name:
            continue
        violated, clean, distinct, text = run(jar, work, name, invariants, properties, constants)
        ok = violated if expect_violation else (clean and not violated)
        verdict = ("KILLED" if violated else "SURVIVED") if expect_violation else ("PASS" if ok else "FAIL")
        checks = "+".join(invariants + properties)
        how = "deadlock" if "Deadlock reached" in text else next(
            (line.split()[2] for line in text.splitlines() if "is violated" in line and line.startswith("Error: ")), "")
        print(f"{name:16} {checks:36} {verdict:8} {how:12} {distinct.strip()}")
        if not ok:
            failed = True
            print(text[-3000:])
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
