#!/usr/bin/env python3
"""W12-149 VICTORY_METAL_DEFERRED_ORDINARY_V2: TLC model of the 4-way memo
(`crates/victory-gpu/src/backend/metal_ordinary_memo.rs`) and of the pure
pass's hints ahead (`metal/pure_slots.rs`, `Hints`), with mutation kills.

The spec is written here (the repository keeps no .tla files) to a scratch
directory and checked with TLC: the model as built must hold `Sound` (no
answer the pass takes differs from what the slot's record resolves to at
that moment) and `NoDup` (a record is kept in one way of its set at most);
each mutation must break the property named with it.

World moves at any interleaving with the submit thread: title remaps (a
range's pool memory), section retirements, heap epoch bumps, entry reuse
(a new generation for a view table index) and descriptor overwrites (the
title writes another record into a destination slot). The submit thread,
for each slot: reads the slot's record early for the hint (`Hints::take`),
then the record again and looks it up, else reads the guards, resolves
and inserts. All records share one set (the worst case for the ways).

usage: check.py [--jar PATH] [--workers N] [--keep DIR]
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SPEC = r"""
---------------------------- MODULE OrdinaryMemoV2 ----------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS Idx, Slots, Ways, MaxMoves,
          GuardEpoch, GuardRetire, GuardMemory, GuardTag, ReadBefore,
          KeyAtLookup, OwnWayFirst, SameWay, Shadow

VARIABLES mem, retires, epoch, gen, desc,   \* the world
          keys, kept,                       \* the set: tags by way, answers by way
          pc, slot, hinted, key, snap, ans, moves, bad

NoKey == <<0, 0>>
Live(k) == k # NoKey /\ k[2] = gen[k[1]]
\* What a record resolves to now (its index and generation are part of it).
Fresh(k) == <<k[1], k[2], mem[k[1]], retires, epoch>>
Guards(k) == [e |-> epoch, r |-> retires, m |-> mem[k[1]]]
NoAnswer == [e |-> 0, r |-> 0, m |-> 0, ans |-> <<0, 0, 0, 0, 0>>]
First(S) == CHOOSE w \in S : \A v \in S : w <= v

vars == <<mem, retires, epoch, gen, desc, keys, kept, pc, slot, hinted, key, snap, ans, moves, bad>>

Init ==
  /\ mem = [i \in Idx |-> 0] /\ retires = 0 /\ epoch = 0 /\ gen = [i \in Idx |-> 1]
  /\ desc \in [Slots -> {<<i, 1>> : i \in Idx}]
  /\ keys = [w \in Ways |-> NoKey] /\ kept = [w \in Ways |-> NoAnswer]
  /\ pc = "idle" /\ slot = CHOOSE s \in Slots : TRUE
  /\ hinted = NoKey /\ key = NoKey
  /\ snap = [e |-> 0, r |-> 0, m |-> 0] /\ ans = <<0, 0, 0, 0, 0>>
  /\ moves = 0 /\ bad = FALSE

Local == <<keys, kept, pc, slot, hinted, key, snap, ans, bad>>
Move == moves < MaxMoves /\ moves' = moves + 1
Remap(i)      == Move /\ mem' = [mem EXCEPT ![i] = @ + 1] /\ UNCHANGED <<retires, epoch, gen, desc>> /\ UNCHANGED Local
Retire        == Move /\ retires' = retires + 1 /\ UNCHANGED <<mem, epoch, gen, desc>> /\ UNCHANGED Local
Bump          == Move /\ epoch' = epoch + 1 /\ UNCHANGED <<mem, retires, gen, desc>> /\ UNCHANGED Local
Reuse(i)      == Move /\ gen' = [gen EXCEPT ![i] = @ + 1] /\ UNCHANGED <<mem, retires, epoch, desc>> /\ UNCHANGED Local
Overwrite(s, i) == Move /\ desc' = [desc EXCEPT ![s] = <<i, gen[i]>>]
                   /\ UNCHANGED <<mem, retires, epoch, gen>> /\ UNCHANGED Local

World == UNCHANGED <<mem, retires, epoch, gen, desc, moves>>

\* Hints::take: the slot's record read early, for the memo hint only.
Pick(s) ==
  /\ pc = "idle" /\ pc' = "lookup" /\ slot' = s /\ hinted' = desc[s]
  /\ UNCHANGED <<keys, kept, key, snap, ans, bad>> /\ World

\* The pass reads the slot's record (mutation KeyAtLookup=FALSE: the hint's)
\* and, for a live one, Memo::lookup.
Lookup ==
  /\ pc = "lookup"
  /\ LET k == IF KeyAtLookup THEN desc[slot] ELSE hinted
         W == {w \in Ways : keys[w] # NoKey /\ IF GuardTag THEN keys[w] = k ELSE keys[w][1] = k[1]}
     IN IF ~Live(k) THEN
          /\ pc' = "idle" /\ UNCHANGED <<keys, kept, key, snap, ans, bad>>
        ELSE IF W = {} THEN
          /\ pc' = "guards" /\ key' = k /\ UNCHANGED <<keys, kept, snap, ans, bad>>
        ELSE
          LET w == First(W)
              a == kept[w]
              ok == /\ (~GuardEpoch \/ a.e = epoch)
                    /\ (~GuardRetire \/ a.r = retires)
                    /\ (~GuardMemory \/ a.m = mem[k[1]])
              taken == IF SameWay THEN a ELSE kept[First(Ways)]
          IN IF ok
             THEN /\ bad' = (bad \/ taken.ans # Fresh(desc[slot]))
                  \* shadow: compared, and the slot still resolves and inserts.
                  /\ IF Shadow THEN pc' = "guards" /\ key' = k ELSE pc' = "idle" /\ key' = key
                  /\ UNCHANGED <<keys, kept, snap, ans>>
             ELSE /\ keys' = [keys EXCEPT ![w] = NoKey]
                  /\ pc' = "guards" /\ key' = k /\ UNCHANGED <<kept, snap, ans, bad>>
  /\ UNCHANGED <<slot, hinted>> /\ World

\* The guards are read before resolving (mutation ReadBefore=FALSE: after) ...
ReadGuards ==
  /\ pc = "guards" /\ pc' = "resolve"
  /\ snap' = IF ReadBefore THEN Guards(key) ELSE snap
  /\ UNCHANGED <<keys, kept, slot, hinted, key, ans, bad>> /\ World

\* ... the record resolves against the world of this step ...
Resolve ==
  /\ pc = "resolve" /\ pc' = "insert" /\ ans' = Fresh(key)
  /\ UNCHANGED <<keys, kept, slot, hinted, key, snap, bad>> /\ World

\* ... and Memo::insert takes the record's own way (mutation OwnWayFirst=FALSE:
\* not first), else a free one, else one of another epoch, else any.
Insert ==
  /\ pc = "insert" /\ pc' = "idle"
  /\ LET s == IF ReadBefore THEN snap ELSE Guards(key)
         own == {w \in Ways : keys[w] = key}
         free == {w \in Ways : keys[w] = NoKey}
         other == {w \in Ways : kept[w].e # s.e}
         choice == IF OwnWayFirst /\ own # {} THEN own
                   ELSE IF free # {} THEN free
                   ELSE IF own # {} THEN own
                   ELSE IF other # {} THEN other
                   ELSE Ways
     IN \E w \in choice :
          /\ keys' = [keys EXCEPT ![w] = key]
          /\ kept' = [kept EXCEPT ![w] = [e |-> s.e, r |-> s.r, m |-> s.m, ans |-> ans]]
  /\ UNCHANGED <<slot, hinted, key, snap, ans, bad>> /\ World

Next == \/ \E i \in Idx : Remap(i) \/ Reuse(i)
        \/ \E s \in Slots, i \in Idx : Overwrite(s, i)
        \/ Retire \/ Bump
        \/ \E s \in Slots : Pick(s)
        \/ Lookup \/ ReadGuards \/ Resolve \/ Insert

Spec == Init /\ [][Next]_vars
Sound == ~bad
NoDup == \A v, w \in Ways : v # w /\ keys[v] # NoKey => keys[v] # keys[w]
=============================================================================
"""

BASE = dict(GuardEpoch=True, GuardRetire=True, GuardMemory=True, GuardTag=True, ReadBefore=True,
            KeyAtLookup=True, OwnWayFirst=True, SameWay=True, Shadow=False)

# (name, switches changed, the invariant it must break or None for none)
RUNS = [
    ("MC", {}, None),
    ("MC_Shadow", {"Shadow": True}, None),
    ("M1_NoEpochGuard", {"GuardEpoch": False}, "Sound"),
    ("M2_NoRetireGuard", {"GuardRetire": False}, "Sound"),
    ("M3_NoMemoryGuard", {"GuardMemory": False}, "Sound"),
    ("M4_TagIndexOnly", {"GuardTag": False}, "Sound"),
    ("M5_GuardsReadAfterResolve", {"ReadBefore": False}, "Sound"),
    ("M6_KeyFromHint", {"KeyAtLookup": False}, "Sound"),
    # Shadow inserts a record its set holds: only own-way-first keeps one way.
    ("M7_NoOwnWayFirst_Shadow", {"OwnWayFirst": False, "Shadow": True}, "NoDup"),
    ("M8_AnswerOfAnotherWay", {"SameWay": False}, "Sound"),
]


def cfg(switches):
    values = dict(BASE, **switches)
    lines = ["SPECIFICATION Spec", "INVARIANT Sound", "INVARIANT NoDup", "CONSTANTS",
             "  Idx = {1, 2, 3}", "  Slots = {1, 2}", "  Ways = {1, 2}", "  MaxMoves = 3"]
    lines += [f"  {name} = {'TRUE' if on else 'FALSE'}" for name, on in values.items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--jar", default=os.environ.get("TLA2TOOLS", os.path.expanduser("~/formal/tla2tools.jar")))
    parser.add_argument("--workers", default="4")
    parser.add_argument("--keep", help="write the spec, configs and TLC output here")
    args = parser.parse_args()
    # TLC runs inside `out`: both paths resolved against the caller's directory first.
    jar = str(Path(args.jar).expanduser().resolve())
    out = str(Path(args.keep).expanduser().resolve()) if args.keep else tempfile.mkdtemp(prefix="ordinary-memo-v2-")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "OrdinaryMemoV2.tla"), "w") as f:
        f.write(SPEC.lstrip())
    failed = 0
    for name, switches, expect in RUNS:
        with open(os.path.join(out, f"{name}.cfg"), "w") as f:
            f.write(cfg(switches))
        run = subprocess.run(["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", args.workers,
                              "-metadir", os.path.join(out, "states", name), "-config", f"{name}.cfg",
                              "OrdinaryMemoV2.tla"], cwd=out, capture_output=True, text=True)
        with open(os.path.join(out, f"{name}.out"), "w") as f:
            f.write(run.stdout + run.stderr)
        broken = re.search(r"Invariant (\w+) is violated", run.stdout)
        states = re.search(r"([\d,]+) distinct states found", run.stdout)
        got = broken.group(1) if broken else None
        clean = "Model checking completed. No error has been found." in run.stdout
        ok = (got == expect) and (expect is not None or clean)
        failed += not ok
        verdict = f"breaks {got}" if got else ("holds" if clean else "TLC error")
        print(f"{'ok  ' if ok else 'FAIL'} {name:<28} {verdict:<14} expected {'breaks ' + expect if expect else 'holds'}"
              f" ({states.group(1) if states else '?'} distinct states)")
    print(f"output: {out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
