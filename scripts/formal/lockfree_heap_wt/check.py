#!/usr/bin/env python3
"""TLC model of W12-238: VICTORY_METAL_LOCKFREE_HEAP_WT
(crates/victory-gpu/src/backend/metal_lockfree_heap_wt.rs: Gate, WtTable,
WtCell, carry; metal/heap_wt.rs: begin_hold, drain_slot, close,
carry_batch; metal/heaps_lock.rs: HeapsGuard::new and drop;
metal_lockfree_facts.rs: SlotFactsTable::withdraw_unlocked).

Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each; the asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text. MAP.md maps it to code.

Two slots, one heaps lock, one gate:
  - titles (two threads, one carry each): the title writes a new record into
    a slot (its stamp withdrawn: note_title_write) and resolves an answer
    (an entry: the one the heap holds, the one the cell holds, or another);
    then, with no lock: enter the gate (closed: fall back), take the slot's
    cell (held: fall back), read it, check it (filled, this era, the answer's
    entry, no wrong view table words, the record still the one resolved),
    publish the stamp for the new record and make the slot's facts cell a
    miss, set the cell's key and the slot's dirty bit, give the cell back,
    leave the gate.
  - holder (heaps holds): lock, close the gate, wait for every window to
    leave, drain the dirty slots (heap checked against the cell, the pool key
    replaced, the slot marked), one change (remap: a new entry; retire: null;
    resolve: the boundary writes the slot for its record and publishes its
    stamp; tables: view tables made, every stamp withdrawn, a new era, no
    marks), refill the marked cells and facts cells, open the gate, unlock.
  - collect (metal-submit's lock-free hazard probe): reads a slot's facts
    cell; a filled one is its answer.
Invariants:
  StampCoherent (RemapCoherence, NoStaleAfterRetire): a published stamp
      names the entry the heap (the GPU) holds, and the slot's view table
      words are not wrong.
  NoLostWrite: once a hold has drained, every published stamp's record is
      the slot's pool key.
  NoTornEntry: with no hold and no title on a slot, a usable cell is the
      heap's slot (its key too unless a carry awaits the drain).
  LinearizableCollect: a facts answer is the slot's logical record key at
      some moment between the probe's start and its read.

The base run must find no error; each mutation must be killed.

Usage: check.py [--jar tla2tools.jar] [--only NAME] [--mutations]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---- MODULE LockfreeHeapWt ----
EXTENDS Naturals, Sequences, TLC
CONSTANTS Mut, MaxOps, MaxCarry, MaxC

Slots == {1, 2}
Titles == {1, 2}
\* heap[s] = <<entry, pool key, table words (0 none, 1 right, 2 wrong)>>
\* st[s]   = <<published, key, entry>>
\* cell[s] = <<usable, entry, table, key, era>>
\* fk[s]   = <<filled, key>> (the W12-236 facts cell)
VARIABLES heap, st, cell, cown, era, gclosed, gcount, dirty, fk, lk, khist, rec,
          lock, hpc, hops, hmarked, hpre, hop, hsl,
          tpc, tslot, tkey, tans, tread, texited, tn, nextk, nexte,
          cpc, cslot, cstart, cgot, cn

hvars == <<lock, hpc, hops, hmarked, hpre, hop, hsl>>
tvars == <<tpc, tslot, tkey, tans, tread, texited, tn>>
cvars == <<cpc, cslot, cstart, cgot, cn>>
shared == <<heap, st, cell, cown, era, gclosed, gcount, dirty, fk, lk, khist, rec, nextk, nexte>>
vars == <<shared, hvars, tvars, cvars>>

Init == /\ heap = [s \in Slots |-> <<s, s, 0>>]
        /\ st = [s \in Slots |-> <<TRUE, s, s>>]
        /\ cell = [s \in Slots |-> <<TRUE, s, 0, s, 0>>]
        /\ cown = [s \in Slots |-> 0] /\ era = 0 /\ gclosed = FALSE /\ gcount = 0 /\ dirty = {}
        /\ fk = [s \in Slots |-> <<TRUE, s>>] /\ lk = [s \in Slots |-> s] /\ khist = <<[s \in Slots |-> s]>>
        /\ rec = [s \in Slots |-> s]
        /\ lock = FALSE /\ hpc = "idle" /\ hops = 0 /\ hmarked = {} /\ hpre = [s \in Slots |-> <<s, s, 0>>]
        /\ hop = "none" /\ hsl = 1
        /\ tpc = [t \in Titles |-> "pick"] /\ tslot = [t \in Titles |-> 1] /\ tkey = [t \in Titles |-> 0]
        /\ tans = [t \in Titles |-> 0] /\ tread = [t \in Titles |-> <<FALSE, 0, 0, 0, 0>>]
        /\ texited = [t \in Titles |-> FALSE] /\ tn = [t \in Titles |-> 0]
        /\ nextk = 10 /\ nexte = 10
        /\ cpc = (IF MaxC > 0 THEN "start" ELSE "end") /\ cslot = 1 /\ cstart = 1 /\ cgot = 0 /\ cn = 0

Invalid(c) == <<FALSE, c[2], c[3], c[4], c[5]>>

\* ---------------- holder: one heaps hold ----------------
HAcq == /\ hpc = "idle" /\ hops < MaxOps /\ ~lock
        /\ lock' = TRUE /\ hpc' = "close"
        /\ UNCHANGED <<shared, hops, hmarked, hpre, hop, hsl, tvars, cvars>>
HClose == /\ hpc = "close"
          /\ gclosed' = (Mut # "NoGateClose")
          /\ hpc' = "wait"
          /\ UNCHANGED <<heap, st, cell, cown, era, gcount, dirty, fk, lk, khist, rec, nextk, nexte,
                         lock, hops, hmarked, hpre, hop, hsl, tvars, cvars>>
Next1 == IF Mut = "DrainAfterWork" THEN "op" ELSE "drain"
HWait == /\ hpc = "wait"
         /\ gcount = 0 \/ Mut \in {"NoGateClose", "NoWaitWindows"}
         /\ hpc' = IF Mut = "NoDrain" THEN "op" ELSE Next1
         /\ UNCHANGED <<shared, lock, hops, hmarked, hpre, hop, hsl, tvars, cvars>>
\* begin_hold / drain_slot: each dirty slot checked and its key replaced.
Same(s) == cell[s][2] = heap[s][1] /\ cell[s][3] = heap[s][3]
HDrain == /\ hpc = "drain"
          /\ heap' = [s \in Slots |-> IF s \in dirty /\ Same(s) THEN <<heap[s][1], cell[s][4], heap[s][3]>> ELSE heap[s]]
          /\ st' = [s \in Slots |-> IF s \in dirty /\ ~Same(s) THEN <<FALSE, st[s][2], st[s][3]>> ELSE st[s]]
          /\ cell' = [s \in Slots |-> IF s \in dirty THEN Invalid(cell[s]) ELSE cell[s]]
          /\ fk' = [s \in Slots |-> IF s \in dirty THEN <<FALSE, fk[s][2]>> ELSE fk[s]]
          /\ hmarked' = hmarked \cup dirty /\ dirty' = {}
          /\ hpc' = IF Mut = "DrainAfterWork" THEN "refill" ELSE "op"
          /\ UNCHANGED <<cown, era, gclosed, gcount, lk, khist, rec, nextk, nexte, lock, hops, hpre, hop, hsl, tvars, cvars>>
Mark(s, op) == IF Mut = "NoMarkRemap" /\ op = "remap" THEN hmarked ELSE hmarked \cup {s}
MarkCell(s, op) == IF Mut = "NoMarkRemap" /\ op = "remap" THEN cell ELSE [cell EXCEPT ![s] = Invalid(@)]
HOp == /\ hpc = "op"
       /\ hpre' = heap
       /\ \E op \in {"remap", "retire", "resolve", "tables"}, s \in Slots :
            /\ hop' = op /\ hsl' = s
            /\ CASE op = "remap" ->
                      /\ heap' = [heap EXCEPT ![s] = <<nexte, @[2], @[3]>>]
                      /\ st' = [st EXCEPT ![s] = <<FALSE, @[2], @[3]>>]
                      /\ cell' = MarkCell(s, op) /\ hmarked' = Mark(s, op)
                      /\ fk' = [fk EXCEPT ![s] = <<FALSE, @[2]>>]
                      /\ UNCHANGED <<era, lk, khist>>
                 [] op = "retire" ->
                      /\ heap' = [heap EXCEPT ![s] = <<0, 0, @[3]>>]
                      /\ st' = [st EXCEPT ![s] = <<FALSE, @[2], @[3]>>]
                      /\ cell' = MarkCell(s, op) /\ hmarked' = Mark(s, op)
                      /\ fk' = [fk EXCEPT ![s] = <<FALSE, @[2]>>]
                      /\ lk' = [lk EXCEPT ![s] = 0] /\ khist' = Append(khist, lk')
                      /\ UNCHANGED era
                 [] op = "resolve" ->
                      /\ heap' = [heap EXCEPT ![s] = <<nexte, rec[s], IF @[3] = 0 THEN 0 ELSE 1>>]
                      /\ st' = [st EXCEPT ![s] = <<TRUE, rec[s], nexte>>]
                      /\ cell' = MarkCell(s, op) /\ hmarked' = Mark(s, op)
                      /\ fk' = [fk EXCEPT ![s] = <<FALSE, @[2]>>]
                      /\ lk' = [lk EXCEPT ![s] = rec[s]] /\ khist' = Append(khist, lk')
                      /\ UNCHANGED era
                 [] op = "tables" ->
                      /\ \A x \in Slots : heap[x][3] = 0
                      /\ heap' = [x \in Slots |-> <<heap[x][1], heap[x][2], 2>>]
                      /\ st' = [x \in Slots |-> <<FALSE, st[x][2], st[x][3]>>]
                      /\ era' = era + 1
                      /\ UNCHANGED <<cell, hmarked, fk, lk, khist>>
       /\ nexte' = nexte + 1
       /\ hpc' = IF Mut = "DrainAfterWork" THEN "drain" ELSE "refill"
       /\ UNCHANGED <<cown, gclosed, gcount, dirty, rec, nextk, lock, hops, tvars, cvars>>
\* close: every marked cell (and facts cell) refilled from the heap.
Src == IF Mut = "RefillBeforeWrite" THEN hpre ELSE heap
HRefill == /\ hpc = "refill"
           /\ cell' = [s \in Slots |-> IF s \in hmarked THEN <<TRUE, Src[s][1], Src[s][3], Src[s][2], era>> ELSE cell[s]]
           /\ fk' = [s \in Slots |-> IF s \in hmarked THEN <<TRUE, heap[s][2]>> ELSE fk[s]]
           /\ hmarked' = {} /\ hpc' = "open"
           /\ UNCHANGED <<heap, st, cown, era, gclosed, gcount, dirty, lk, khist, rec, nextk, nexte,
                          lock, hops, hpre, hop, hsl, tvars, cvars>>
HOpen == /\ hpc = "open"
         /\ gclosed' = FALSE /\ lock' = FALSE /\ hops' = hops + 1 /\ hpc' = "idle"
         /\ UNCHANGED <<heap, st, cell, cown, era, gcount, dirty, fk, lk, khist, rec, nextk, nexte,
                        hmarked, hpre, hop, hsl, tvars, cvars>>
Holder == (HAcq \/ HClose \/ HWait \/ HDrain \/ HOp \/ HRefill \/ HOpen)

\* ---------------- titles: one lock-free carry each ----------------
TSet(t, pc) == tpc' = [tpc EXCEPT ![t] = pc]
TPick(t) == /\ tpc[t] = "pick" /\ tn[t] < MaxCarry
            /\ \E s \in Slots : \E a \in {heap[s][1], cell[s][2], 99} :
                 /\ tslot' = [tslot EXCEPT ![t] = s] /\ tans' = [tans EXCEPT ![t] = a]
                 /\ rec' = [rec EXCEPT ![s] = nextk]
                 \* note_title_write: another record, the stamp withdrawn.
                 /\ st' = [st EXCEPT ![s] = <<FALSE, @[2], @[3]>>]
            /\ tkey' = [tkey EXCEPT ![t] = nextk] /\ nextk' = nextk + 1
            /\ TSet(t, "enter")
            /\ UNCHANGED <<heap, cell, cown, era, gclosed, gcount, dirty, fk, lk, khist, nexte,
                           hvars, tread, texited, tn, cvars>>
TEnter(t) == /\ tpc[t] = "enter"
             /\ IF gclosed /\ Mut # "NoGateCheck"
                THEN TSet(t, "done") /\ UNCHANGED gcount
                ELSE gcount' = gcount + 1 /\ TSet(t, "own")
             /\ UNCHANGED <<heap, st, cell, cown, era, gclosed, dirty, fk, lk, khist, rec, nextk, nexte,
                            hvars, tslot, tkey, tans, tread, texited, tn, cvars>>
TOwn(t) == /\ tpc[t] = "own"
           /\ LET s == tslot[t] IN
              IF cown[s] # 0 /\ Mut # "NoCellOwn"
              THEN TSet(t, "exit") /\ UNCHANGED cown
              ELSE /\ cown' = IF Mut = "NoCellOwn" THEN cown ELSE [cown EXCEPT ![s] = t]
                   /\ TSet(t, "read")
           /\ UNCHANGED <<heap, st, cell, era, gclosed, gcount, dirty, fk, lk, khist, rec, nextk, nexte,
                          hvars, tslot, tkey, tans, tread, texited, tn, cvars>>
TRead(t) == /\ tpc[t] = "read"
            /\ tread' = [tread EXCEPT ![t] = cell[tslot[t]]]
            /\ TSet(t, "check")
            /\ UNCHANGED <<shared, hvars, tslot, tkey, tans, texited, tn, cvars>>
Carries(t) == LET c == tread[t] IN
              /\ c[1]
              /\ c[5] = era \/ Mut = "NoEraCheck"
              /\ c[2] = tans[t] \/ Mut = "NoVerdictEntry"
              /\ c[3] # 2
              /\ rec[tslot[t]] = tkey[t]
TCheck(t) == /\ tpc[t] = "check"
             /\ IF Carries(t)
                THEN TSet(t, IF Mut = "ExitBeforePublish" THEN "early" ELSE "pub")
                ELSE TSet(t, "release")
             /\ UNCHANGED <<shared, hvars, tslot, tkey, tans, tread, texited, tn, cvars>>
TEarly(t) == /\ tpc[t] = "early"
             /\ gcount' = gcount - 1 /\ texited' = [texited EXCEPT ![t] = TRUE] /\ TSet(t, "pub")
             /\ UNCHANGED <<heap, st, cell, cown, era, gclosed, dirty, fk, lk, khist, rec, nextk, nexte,
                            hvars, tslot, tkey, tans, tread, tn, cvars>>
TPub(t) == /\ tpc[t] = "pub"
           /\ LET s == tslot[t] IN
              /\ st' = [st EXCEPT ![s] = <<TRUE, tkey[t], tans[t]>>]
              /\ lk' = [lk EXCEPT ![s] = tkey[t]] /\ khist' = Append(khist, lk')
              /\ fk' = IF Mut = "NoFactsWithdraw" THEN fk ELSE [fk EXCEPT ![s] = <<FALSE, @[2]>>]
           /\ TSet(t, "key")
           /\ UNCHANGED <<heap, cell, cown, era, gclosed, gcount, dirty, rec, nextk, nexte,
                          hvars, tslot, tkey, tans, tread, texited, tn, cvars>>
TKey(t) == /\ tpc[t] = "key"
           /\ LET s == tslot[t] IN
              /\ cell' = [cell EXCEPT ![s] = <<@[1], @[2], @[3], tkey[t], @[5]>>]
              /\ dirty' = IF Mut = "NoDirtyBit" THEN dirty ELSE dirty \cup {s}
           /\ TSet(t, "release")
           /\ UNCHANGED <<heap, st, cown, era, gclosed, gcount, fk, lk, khist, rec, nextk, nexte,
                          hvars, tslot, tkey, tans, tread, texited, tn, cvars>>
TRelease(t) == /\ tpc[t] = "release"
               /\ cown' = IF cown[tslot[t]] = t THEN [cown EXCEPT ![tslot[t]] = 0] ELSE cown
               /\ TSet(t, IF texited[t] THEN "done" ELSE "exit")
               /\ UNCHANGED <<heap, st, cell, era, gclosed, gcount, dirty, fk, lk, khist, rec, nextk, nexte,
                              hvars, tslot, tkey, tans, tread, texited, tn, cvars>>
TExit(t) == /\ tpc[t] = "exit"
            /\ gcount' = gcount - 1 /\ TSet(t, "done")
            /\ UNCHANGED <<heap, st, cell, cown, era, gclosed, dirty, fk, lk, khist, rec, nextk, nexte,
                           hvars, tslot, tkey, tans, tread, texited, tn, cvars>>
TDone(t) == /\ tpc[t] = "done"
            /\ tn' = [tn EXCEPT ![t] = @ + 1] /\ texited' = [texited EXCEPT ![t] = FALSE] /\ TSet(t, "pick")
            /\ UNCHANGED <<shared, hvars, tslot, tkey, tans, tread, cvars>>
Title(t) == TPick(t) \/ TEnter(t) \/ TOwn(t) \/ TRead(t) \/ TCheck(t) \/ TEarly(t)
            \/ TPub(t) \/ TKey(t) \/ TRelease(t) \/ TExit(t) \/ TDone(t)

\* ---------------- collect: a lock-free facts probe ----------------
CStart == /\ cpc = "start" /\ \E s \in Slots : cslot' = s
          /\ cstart' = Len(khist) /\ cpc' = "read"
          /\ UNCHANGED <<shared, hvars, tvars, cgot, cn>>
CRead == /\ cpc = "read"
         /\ IF fk[cslot][1] THEN cgot' = fk[cslot][2] /\ cpc' = "check" ELSE cpc' = "next" /\ UNCHANGED cgot
         /\ UNCHANGED <<shared, hvars, tvars, cslot, cstart, cn>>
CNext == /\ cpc \in {"check", "next"}
         /\ cn' = cn + 1 /\ cpc' = IF cn + 1 < MaxC THEN "start" ELSE "end"
         /\ UNCHANGED <<shared, hvars, tvars, cslot, cstart, cgot>>
Collect == CStart \/ CRead \/ CNext

Done == /\ hpc = "idle" /\ hops = MaxOps /\ \A t \in Titles : tpc[t] = "pick" /\ tn[t] = MaxCarry
        /\ cpc = "end" /\ UNCHANGED vars
Next == Holder \/ (\E t \in Titles : Title(t)) \/ Collect \/ Done
Spec == Init /\ [][Next]_vars

StampCoherent == \A s \in Slots : st[s][1] => (st[s][3] = heap[s][1] /\ heap[s][3] # 2)
NoLostWrite == hpc = "op" => \A s \in Slots : st[s][1] => heap[s][2] = st[s][2]
NoTornEntry == (~lock /\ \A s \in Slots : cown[s] = 0) =>
    \A s \in Slots : (cell[s][1] /\ cell[s][5] = era) =>
        /\ cell[s][2] = heap[s][1] /\ cell[s][3] = heap[s][3]
        /\ (s \notin dirty => cell[s][4] = heap[s][2])
LinearizableCollect == cpc = "check" => \E i \in cstart..Len(khist) : khist[i][cslot] = cgot
====
"""

M = "LockfreeHeapWt"
CONSTS = {"MaxOps": 2, "MaxCarry": 1, "MaxC": 1}
INV = ["StampCoherent", "NoLostWrite", "NoTornEntry", "LinearizableCollect"]
# (name, invariants, expect violation, constants)
BASE = [
    ("base", INV, False, CONSTS),
    ("base_two_carries", INV, False, {"MaxOps": 1, "MaxCarry": 2, "MaxC": 0}),
]
MUTATIONS = [
    # a hold neither closes the gate nor waits for the windows
    ("NoGateClose", INV, True, CONSTS),
    # a title window enters a closed gate
    ("NoGateCheck", INV, True, CONSTS),
    # a hold closes the gate but does not wait for the windows inside
    ("NoWaitWindows", INV, True, CONSTS),
    # two title threads carry one slot at once (no cell compare-exchange)
    ("NoCellOwn", INV, True, CONSTS),
    # a carry leaves no dirty bit
    ("NoDirtyBit", INV, True, CONSTS),
    # a hold never drains the dirty bits
    ("NoDrain", INV, True, CONSTS),
    # a hold drains after its own change instead of before
    ("DrainAfterWork", INV, True, CONSTS),
    # a remap changes the entry without marking the slot's cell
    ("NoMarkRemap", INV, True, CONSTS),
    # the refill takes the heap from before the hold's change
    ("RefillBeforeWrite", INV, True, CONSTS),
    # the carry ignores the cell's entry (any answer carried)
    ("NoVerdictEntry", INV, True, CONSTS),
    # a cell from before the view tables were made is taken
    ("NoEraCheck", INV, True, CONSTS),
    # the window leaves the gate before it publishes
    ("ExitBeforePublish", INV, True, CONSTS),
    # the carry leaves the slot's facts cell standing with the old key
    ("NoFactsWithdraw", INV, True, CONSTS),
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


def run(jar, work, name, invariants, constants):
    mut = "none" if name.startswith("base") else name
    cfg = work / f"{M}_{name}.cfg"
    consts = "".join(f"{k} = {v}\n" for k, v in constants.items())
    cfg.write_text(f'CONSTANTS Mut = "{mut}"\n{consts}SPECIFICATION Spec\n'
                   + "".join(f"INVARIANT {inv}\n" for inv in invariants))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4",
         "-metadir", str(work / f"states_{name}"), "-config", str(cfg), f"{M}.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    violated = "is violated" in text or "Deadlock reached" in text
    clean = "No error has been found" in text
    distinct = next((line for line in reversed(text.splitlines())
                     if "distinct states found" in line and "left on queue" in line), "")
    return violated, clean, distinct, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar")
    parser.add_argument("--only")
    parser.add_argument("--mutations", action="store_true", help="also run every mutation (each must be killed)")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="lockfree-heap-wt-"))
    (work / f"{M}.tla").write_text(SPEC)
    runs = BASE + (MUTATIONS if args.mutations or args.only else [])
    failed = False
    killed = 0
    for name, invariants, expect_violation, constants in runs:
        if args.only and args.only != name:
            continue
        violated, clean, distinct, text = run(jar, work, name, invariants, constants)
        ok = violated if expect_violation else (clean and not violated)
        verdict = ("KILLED" if violated else "SURVIVED") if expect_violation else ("PASS" if ok else "FAIL")
        killed += int(expect_violation and violated)
        how = "deadlock" if "Deadlock reached" in text else next(
            (line.split()[2] for line in text.splitlines() if "is violated" in line and line.startswith("Error: ")), "")
        print(f"{name:22} {verdict:8} {how:20} {distinct.strip()}")
        if not ok:
            failed = True
            print(text[-3000:])
    if args.mutations and not args.only:
        print(f"mutations killed: {killed}/{len(MUTATIONS)}")
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
