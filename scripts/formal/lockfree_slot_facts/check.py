#!/usr/bin/env python3
"""TLC model of W12-236: VICTORY_METAL_LOCKFREE_FACTS
(crates/victory-gpu/src/backend/metal_lockfree_facts.rs: SlotFactsTable,
SlotFactCell, RecordFacts; metal_ccs_lockfree.rs: Facts, Probes::lock_free;
metal.rs: MetalHeap::close_facts and the marked write sites;
metal/heaps_lock.rs: HeapsGuard drop).

Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each; the asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text. MAP.md maps it to code.

Slot part (two slots on one page of cells, one heaps lock):
  - writer: holds of the heaps lock (title threads, the boundary, the
    refresh-ahead helper). A hold writes both slots with one new entry and
    key (`write2`), changes one slot's key alone (`remap`: replace_key),
    nulls one slot (`retire`: a pool section or wrapper retire, eviction),
    (the pure index, `gpu_pool`, is set once with no lock and no mark:
    `GpFlip`). Each
    changed slot is first marked (its cell made invalid in a two-step
    seqlock write, the table's moment odd, the slot listed dirty), then the
    heap changes; before the lock goes the hold refills each listed cell
    from the heap (two steps each) and makes the moment even.
  - reader (metal-submit's `collect_in` under `=1`): a dispatch reads a
    nondeterministic subset of the slots with no lock: the table's moment
    (odd: read again), per slot the cell's seq and first word, then its
    other words and seq again (moved or odd: torn, read again; not filled,
    dirty or another `gpu_pool`: a miss); at the end the moment again
    (moved: read again). A miss takes the heaps lock once, fills the cells
    of its slots from the heap and answers from the heap.
  Linearizable: an answer read with no lock is the heap's facts at some
                commit (a release of the lock) between the dispatch's first
                read and its last.
  Coherent:     whenever the lock is free, every cell a reader would take
                (filled, clean, even seq, this `gpu_pool`) equals what a
                locked probe reads of its slot now (`slot_view_locked`).
  MomentEven:   whenever the lock is free the moment is even.

Record part (one views-table index; `descriptor` frees and makes records
under the views lock, with no heaps lock):
  - title: frees the live record (its live generation 0) or makes a new
    one at the next generation, whose view never changes while it lives.
  - reader: a key with any generation; the cache cell (generation, facts);
    a hit is taken only for its own generation and only while that
    generation is live (`record_is_live`, read after the cell); a miss is
    read under the views lock and kept keyed by its generation.
  RecordLinearizable: the answer is a locked read of the key at some state
                      between the read's start and its end.

The base runs must find no error; each mutation must be killed.

Usage: check.py [--jar tla2tools.jar] [--only NAME] [--mutations]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---- MODULE LockfreeSlotFacts ----
EXTENDS Naturals, Sequences, TLC
CONSTANTS Mut, MaxOps, MaxReads, MaxGen, MaxQ, MaxT, MaxFlips, Spins

Slots == {1, 2}
\* A slot's heap state <<entry version, record key>>; its fact adds gpu_pool.
\* The key depends on gpu_pool (`live_slot_key` asks the pool ranges only
\* under it): a pool key under 1, the plain key under 0.
KeyOf(h, g, s) == IF g = 1 /\ h[s][2] # 0 THEN h[s][2] + 100 ELSE h[s][2]
Fact(h, g, s) == <<h[s][1], KeyOf(h, g, s), g>>
Facts(h, g) == [s \in Slots |-> Fact(h, g, s)]
NoCell == <<FALSE, 0>>          \* <<filled, gpu_pool>>
\* A dispatch's probes: one or two reads, a slot possibly read twice.
Probes == {<<1>>, <<2>>, <<1, 2>>, <<2, 1>>, <<1, 1>>}

VARIABLES heap, gp, lock, made, cseq, ca, cb, cst, dirty,
          wpc, wops, wop, wpend, wcur, nextv, wsl, committed,
          hist, rpc, rstart, rlist, ri, rs1, rta, rgot, rfrom, rreads, rgp, rspin, rtmp, flips,
          live, gen, view, cache, rhist, qpc, qkey, qstart, qgot, qtmp, qn, tops

slotw == <<heap, gp, lock, made, cseq, ca, cb, cst, dirty, wpc, wops, wop, wpend, wcur, nextv, wsl, committed, hist>>
slotr == <<rpc, rstart, rlist, ri, rs1, rta, rgot, rfrom, rreads, rgp, rspin, rtmp>>
rec == <<live, gen, view, cache, rhist, qpc, qkey, qstart, qgot, qtmp, qn, tops>>
vars == <<slotw, slotr, rec, flips>>

Init == /\ heap = [s \in Slots |-> <<0, 0>>] /\ gp = 0 /\ lock = "none" /\ made = FALSE
        /\ cseq = [s \in Slots |-> 0] /\ ca = [s \in Slots |-> 0] /\ cb = [s \in Slots |-> 0]
        /\ cst = [s \in Slots |-> NoCell] /\ dirty = {}
        /\ wpc = "idle" /\ wops = 0 /\ wop = "none" /\ wpend = <<>> /\ wcur = 0 /\ nextv = 1 /\ wsl = 1 /\ committed = [s \in Slots |-> <<0, 0>>]
        /\ hist = <<Facts([s \in Slots |-> <<0, 0>>], 0)>>
        /\ rpc = (IF MaxReads > 0 THEN "start" ELSE "end") /\ rstart = 1 /\ rlist = <<1>> /\ ri = 1
        /\ rs1 = 0 /\ rta = 0 /\ rgot = <<>> /\ rfrom = <<>> /\ rreads = 0 /\ rgp = 0 /\ rspin = 0 /\ rtmp = <<0, 0, 0>> /\ flips = 0
        /\ live = 1 /\ gen = 1 /\ view = [g \in 1..MaxGen |-> IF g = 1 THEN 1 ELSE 0] /\ cache = <<0, 0>>
        /\ rhist = <<<<1, 1>>>> /\ qpc = (IF MaxQ > 0 THEN "q0" ELSE "qend") /\ qkey = 1 /\ qstart = 1
        /\ qgot = 0 /\ qtmp = 0 /\ qn = 0 /\ tops = 0

\* ---------------- writer: one heaps hold ----------------
Marks(op) == ~ (  (Mut = "NoMarkWrite" /\ op = "write2")
               \/ (Mut = "NoMarkRemap" /\ op = "remap")
               \/ (Mut = "NoMarkRetire" /\ op = "retire"))
\* SlotFactsTable::mark's early return (W12-236c): a cell with no answer is
\* left alone. Mutation MarkSkipsFilled tests the flag the wrong way round.
Skip(s) == IF Mut = "MarkSkipsFilled" THEN cst[s][1] ELSE ~cst[s][1]

WAcquire == /\ wpc = "idle" /\ wops < MaxOps /\ lock = "none"
            /\ lock' = "w"
            /\ \E op \in {"write2", "remap", "retire"}, s \in Slots :
                 /\ wop' = op /\ wsl' = s
                 /\ wpend' = IF op = "write2" THEN <<1, 2>> ELSE <<s>>
            /\ wpc' = "mark"
            /\ UNCHANGED <<heap, gp, made, cseq, ca, cb, cst, dirty, wops, wcur, nextv, committed, hist>>

\* SlotFactsTable::mark: no page, or no answer in the cell: nothing (one
\* load). Else the cell emptied (two-step seqlock write) and listed.
WMark == /\ wpc = "mark" /\ wpend # <<>>
         /\ LET s == Head(wpend) IN
            IF made /\ ~Skip(s) /\ Marks(wop)
            THEN /\ cseq' = [cseq EXCEPT ![s] = @ + 1] /\ ca' = [ca EXCEPT ![s] = 0]
                 /\ wcur' = s /\ wpc' = "markB"
                 /\ UNCHANGED <<cb, cst, dirty, wpend>>
            ELSE /\ wpend' = Tail(wpend) /\ UNCHANGED <<cseq, ca, cb, cst, dirty, wcur, wpc>>
         /\ UNCHANGED <<heap, gp, lock, made, wops, wop, nextv, wsl, committed, hist>>
WMarkB == /\ wpc = "markB"
          /\ cb' = [cb EXCEPT ![wcur] = 0] /\ cst' = [cst EXCEPT ![wcur] = NoCell]
          /\ cseq' = [cseq EXCEPT ![wcur] = @ + 1] /\ dirty' = dirty \cup {wcur} /\ wpend' = Tail(wpend)
          /\ wpc' = "mark"
          /\ UNCHANGED <<heap, gp, lock, made, ca, wops, wop, wcur, nextv, wsl, committed, hist>>
\* Mutation FillBetweenMarkAndWrite: a fill of the hold's slot from the heap
\* after its mark and before its write (no hold that writes fills; only the
\* probes' holds, which write nothing, do).
WRacingFill == /\ Mut = "FillBetweenMarkAndWrite" /\ wpc = "mark" /\ wpend = <<>> /\ made
               /\ ca' = [ca EXCEPT ![wsl] = heap[wsl][1]] /\ cb' = [cb EXCEPT ![wsl] = KeyOf(heap, gp, wsl)]
               /\ cst' = [cst EXCEPT ![wsl] = <<TRUE, gp>>] /\ cseq' = [cseq EXCEPT ![wsl] = @ + 2]
               /\ wpc' = "apply"
               /\ UNCHANGED <<heap, gp, lock, made, dirty, wops, wop, wpend, wcur, nextv, wsl, committed, hist>>
WApply == /\ \/ (wpc = "mark" /\ wpend = <<>> /\ ~(Mut = "FillBetweenMarkAndWrite" /\ made))
             \/ wpc = "apply"
          /\ heap' = CASE wop = "write2" -> [s \in Slots |-> <<nextv, nextv>>]
                       [] wop = "remap" -> [heap EXCEPT ![wsl] = <<heap[wsl][1], nextv>>]
                       [] wop = "retire" -> [heap EXCEPT ![wsl] = <<0, 0>>]
                       [] OTHER -> heap
          /\ nextv' = nextv + 1
          /\ wpend' = IF dirty = {} THEN <<>> ELSE IF dirty = {1} THEN <<1>> ELSE IF dirty = {2} THEN <<2>> ELSE <<1, 2>>
          /\ wpc' = "close"
          /\ hist' = Append(hist, Facts(heap', gp)) /\ committed' = heap'
          /\ UNCHANGED <<gp, lock, made, cseq, ca, cb, cst, dirty, wops, wop, wcur, wsl>>
\* SlotFactsTable::close: each listed cell refilled from the heap.
WFill == /\ wpc = "close" /\ wpend # <<>>
         /\ LET s == Head(wpend) IN
              /\ cseq' = [cseq EXCEPT ![s] = @ + 1] /\ wcur' = s
              /\ ca' = [ca EXCEPT ![s] = IF Mut = "RefillBeforeWrite" THEN hist[1][s][1] ELSE heap[s][1]]
         /\ wpc' = "fillB"
         /\ UNCHANGED <<heap, gp, lock, made, cb, cst, dirty, wops, wop, wpend, nextv, wsl, committed, hist>>
WFillB == /\ wpc = "fillB"
          /\ cb' = [cb EXCEPT ![wcur] = IF Mut = "RefillBeforeWrite" THEN hist[1][wcur][2] ELSE KeyOf(heap, gp, wcur)]
          /\ cst' = [cst EXCEPT ![wcur] = <<TRUE, gp>>]
          /\ cseq' = [cseq EXCEPT ![wcur] = @ + 1] /\ wpend' = Tail(wpend) /\ wpc' = "close"
          /\ UNCHANGED <<heap, gp, lock, made, ca, dirty, wops, wop, wcur, nextv, wsl, committed, hist>>
WRelease == /\ wpc = "close" /\ wpend = <<>>
            /\ dirty' = {} /\ lock' = "none" /\ wops' = wops + 1 /\ wpc' = "idle"
            /\ UNCHANGED <<heap, gp, made, cseq, ca, cb, cst, wop, wpend, wcur, nextv, wsl, committed, hist>>
\* metal_pure_slots::decide_index: the pure index set once, with no lock
\* and no mark; a locked probe reads it as it is then, so it is a commit of
\* its own (the committed slot states under the new gpu_pool).
GpFlip == /\ flips < MaxFlips /\ flips' = flips + 1 /\ gp' = 1 - gp
          /\ hist' = Append(hist, [s \in Slots |-> Fact(committed, 1 - gp, s)])
          /\ UNCHANGED <<heap, lock, made, cseq, ca, cb, cst, dirty, wpc, wops, wop, wpend, wcur, nextv, wsl, committed, slotr, rec>>
Writer == WAcquire \/ WMark \/ WMarkB \/ WRacingFill \/ WApply \/ WFill \/ WFillB \/ WRelease

\* ---------------- reader: one dispatch's probes, cell by cell ----------------
Taken(s) == made /\ cst[s][1] /\ (cst[s][2] = rgp \/ Mut = "GpuPoolIgnored")
Slot == rlist[ri]

RStart == /\ rpc = "start"
          /\ \E list \in Probes : rlist' = list
          /\ ri' = 1 /\ rgot' = <<>> /\ rfrom' = <<>> /\ rgp' = gp /\ rspin' = 0 /\ rpc' = "r1"
          /\ rstart' = Len(hist)
          /\ UNCHANGED <<slotw, rs1, rta, rreads, rtmp, rec, flips>>
\* One cell: its seq and first word, then the rest and the seq again. The
\* dispatch's start (`rstart`, where it read `gpu_pool`) is the earliest
\* commit any of its cells may show.
RRead1 == /\ rpc = "r1"
          /\ rs1' = cseq[Slot] /\ rta' = ca[Slot] /\ rpc' = "r2"
          /\ UNCHANGED <<slotw, rstart, rlist, ri, rgot, rfrom, rreads, rgp, rspin, rtmp, rec, flips>>
RRead2 == /\ rpc = "r2"
          /\ LET torn == (rs1 % 2 = 1 \/ rs1 # cseq[Slot]) /\ Mut # "NoSeqCheck"
                 got == <<rta, cb[Slot], IF Mut = "GpuPoolIgnored" THEN rgp ELSE cst[Slot][2]>> IN
             CASE torn /\ rspin < Spins -> rspin' = rspin + 1 /\ rpc' = "r1" /\ UNCHANGED <<rgot, rfrom, ri, rtmp>>
               [] torn \/ ~Taken(Slot) -> /\ rpc' = (IF Mut = "FillUnlocked" THEN "ufill" ELSE "lock")
                                          /\ rtmp' = Fact(heap, rgp, Slot)
                                          /\ UNCHANGED <<rgot, rfrom, ri, rspin>>
               [] OTHER -> /\ rgot' = Append(rgot, got) /\ rfrom' = Append(rfrom, rstart)
                           /\ rspin' = 0 /\ UNCHANGED rtmp
                           /\ IF ri = Len(rlist) THEN rpc' = "check" /\ UNCHANGED ri
                                                 ELSE rpc' = "r1" /\ ri' = ri + 1
          /\ UNCHANGED <<slotw, rstart, rlist, rs1, rta, rreads, rgp, rec, flips>>
RDone == /\ rpc \in {"check", "lchecked"}
         /\ rreads' = rreads + 1 /\ rpc' = IF rreads + 1 < MaxReads THEN "start" ELSE "end"
         /\ UNCHANGED <<slotw, rstart, rlist, ri, rs1, rta, rgot, rfrom, rgp, rspin, rtmp, rec, flips>>
\* Mutation FillUnlocked: the miss fills its cell from what it read with no lock.
RUFill == /\ rpc = "ufill"
          /\ made' = TRUE
          /\ ca' = [ca EXCEPT ![Slot] = rtmp[1]] /\ cb' = [cb EXCEPT ![Slot] = rtmp[2]]
          /\ cst' = [cst EXCEPT ![Slot] = <<TRUE, rtmp[3]>>] /\ cseq' = [cseq EXCEPT ![Slot] = @ + 2]
          /\ rpc' = "lock"
          /\ UNCHANGED <<heap, gp, lock, dirty, wpc, wops, wop, wpend, wcur, nextv, wsl, committed, hist,
                         rstart, rlist, ri, rs1, rta, rgot, rfrom, rreads, rgp, rspin, rtmp, rec, flips>>
\* The miss: one heaps hold that writes nothing; every probe of the
\* dispatch read again from the heap, each missing cell filled (the page
\* made on first use).
Fresh(s) == IF Mut = "FreshPageFilled" THEN <<TRUE, gp>> ELSE NoCell
RLock == /\ rpc = "lock" /\ lock = "none"
         /\ LET page == IF made THEN cst ELSE [s \in Slots |-> Fresh(s)]
                fill == {s \in Slots : (\E i \in 1..Len(rlist) : rlist[i] = s) /\ ~(page[s][1] /\ page[s][2] = gp)}
                src == heap IN
            /\ made' = TRUE
            /\ ca' = [s \in Slots |-> IF s \in fill THEN src[s][1] ELSE IF made THEN ca[s] ELSE 0]
            /\ cb' = [s \in Slots |-> IF s \in fill THEN KeyOf(src, gp, s) ELSE IF made THEN cb[s] ELSE 0]
            /\ cst' = [s \in Slots |-> IF s \in fill THEN <<TRUE, gp>> ELSE page[s]]
            /\ cseq' = [s \in Slots |-> IF s \in fill THEN cseq[s] + 2 ELSE cseq[s]]
         /\ rgot' = [i \in 1..Len(rlist) |-> Fact(heap, gp, rlist[i])]
         /\ rfrom' = [i \in 1..Len(rlist) |-> Len(hist)]
         /\ rpc' = "lchecked"
         /\ UNCHANGED <<heap, gp, lock, dirty, wpc, wops, wop, wpend, wcur, nextv, wsl, committed, hist,
                        rstart, rlist, ri, rs1, rta, rreads, rgp, rspin, rtmp, rec, flips>>
Reader == RStart \/ RRead1 \/ RRead2 \/ RDone \/ RUFill \/ RLock

\* ---------------- records ----------------
TFree == /\ tops < MaxT /\ live # 0 /\ live' = 0 /\ tops' = tops + 1
         /\ rhist' = Append(rhist, <<0, 0>>)
         /\ UNCHANGED <<gen, view, cache, qpc, qkey, qstart, qgot, qtmp, qn>>
TMake == /\ tops < MaxT /\ live = 0
         /\ IF Mut = "RecordReuseGeneration"
            THEN /\ gen' = gen /\ live' = gen /\ view' = [view EXCEPT ![gen] = @ + 10]
                 /\ rhist' = Append(rhist, <<gen, view[gen] + 10>>)
            ELSE /\ gen < MaxGen /\ gen' = gen + 1 /\ live' = gen + 1 /\ view' = [view EXCEPT ![gen + 1] = gen + 1]
                 /\ rhist' = Append(rhist, <<gen + 1, gen + 1>>)
         /\ tops' = tops + 1
         /\ UNCHANGED <<cache, qpc, qkey, qstart, qgot, qtmp, qn>>
Ans(st, g) == IF st[1] = g THEN st[2] ELSE 0
Q0 == /\ qpc = "q0" /\ \E g \in 1..MaxGen : qkey' = g
      /\ qstart' = Len(rhist) /\ qpc' = "q1"
      /\ UNCHANGED <<live, gen, view, cache, rhist, qgot, qtmp, qn, tops>>
\* RecordFacts::read: the cell, then record_is_live.
Q1 == /\ qpc = "q1"
      /\ IF cache[1] = qkey \/ (Mut = "RecordNoGenCheck" /\ cache[1] # 0)
         THEN qtmp' = cache[2] /\ qpc' = "q2"
         ELSE qpc' = "q3" /\ UNCHANGED qtmp
      /\ UNCHANGED <<live, gen, view, cache, rhist, qkey, qstart, qgot, qn, tops>>
Q2 == /\ qpc = "q2"
      /\ qgot' = IF live = qkey \/ Mut = "RecordNoLiveCheck" THEN qtmp ELSE 0
      /\ qpc' = "qcheck"
      /\ UNCHANGED <<live, gen, view, cache, rhist, qkey, qstart, qtmp, qn, tops>>
\* read_view_at under the views lock, then the fill keyed by its generation.
Q3 == /\ qpc = "q3"
      /\ qgot' = (IF live = qkey THEN view[qkey] ELSE 0) /\ qpc' = "q4"
      /\ UNCHANGED <<live, gen, view, cache, rhist, qkey, qstart, qtmp, qn, tops>>
Q4 == /\ qpc = "q4"
      /\ cache' = IF qgot # 0 THEN <<qkey, qgot>> ELSE cache
      /\ qpc' = "qcheck"
      /\ UNCHANGED <<live, gen, view, rhist, qkey, qstart, qgot, qtmp, qn, tops>>
QDone == /\ qpc = "qcheck" /\ qn' = qn + 1 /\ qpc' = IF qn + 1 < MaxQ THEN "q0" ELSE "qend"
         /\ UNCHANGED <<live, gen, view, cache, rhist, qkey, qstart, qgot, qtmp, tops>>
Records == (TFree \/ TMake \/ Q0 \/ Q1 \/ Q2 \/ Q3 \/ Q4 \/ QDone) /\ UNCHANGED <<slotw, slotr, flips>>

Done == /\ (wpc = "idle" /\ wops = MaxOps) /\ rpc = "end" /\ qpc = "qend"
        /\ UNCHANGED vars
Next == (Writer /\ UNCHANGED <<slotr, rec, flips>>) \/ GpFlip \/ Reader \/ Records \/ Done
Spec == Init /\ [][Next]_vars

\* Per slot (W12-236c): each answer read with no lock is its slot's facts at
\* some commit between the dispatch's start and its end; two answers need
\* not be of one commit (no table-wide moment), a slot read twice may give
\* two of them.
\* A hold's refill is its commit for that cell (the hold writes nothing
\* after it), so a cell refilled before the release counts as committed,
\* under the `gpu_pool` it was resolved under (a flip after the refill and
\* before the release is later than that commit).
Linearizable == rpc = "check" =>
    \A i \in 1..Len(rgot) :
        \E k \in rfrom[i]..Len(hist) : rgot[i] = hist[k][rlist[i]]
LockedAnswer == rpc = "lchecked" => \A i \in 1..Len(rgot) : rgot[i] = hist[rfrom[i]][rlist[i]]
Coherent == lock = "none" =>
    \A s \in Slots : (made /\ cst[s][1] /\ cst[s][2] = gp /\ cseq[s] % 2 = 0)
        => <<ca[s], cb[s], gp>> = Fact(heap, gp, s)
\* A filled cell is never left between a hold's mark and its refill: when a
\* hold ends, nothing it emptied is left unlisted.
ListedOrEmpty == wpc = "close" => \A s \in Slots : (made /\ cst[s][1] /\ cst[s][2] = gp) => <<ca[s], cb[s]>> = <<heap[s][1], KeyOf(heap, gp, s)>> \/ s \in dirty
RecordLinearizable == qpc = "qcheck" =>
    \E k \in qstart..Len(rhist) : qgot = Ans(rhist[k], qkey)
====
"""

M = "LockfreeSlotFacts"
SLOT = {"MaxOps": 2, "MaxReads": 2, "MaxGen": 1, "MaxQ": 0, "MaxT": 0, "MaxFlips": 1, "Spins": 1}
REC = {"MaxOps": 0, "MaxReads": 0, "MaxGen": 3, "MaxQ": 3, "MaxT": 4, "MaxFlips": 0, "Spins": 0}
SINV = ["Linearizable", "LockedAnswer", "Coherent", "ListedOrEmpty"]
RINV = ["RecordLinearizable"]
# (name, invariants, expect violation, constants)
BASE = [
    ("base_slots", SINV, False, SLOT),
    ("base_records", RINV, False, REC),
]
MUTATIONS = [
    # a write site that changes the entry and key without marking its slot
    ("NoMarkWrite", SINV, True, SLOT),
    # a key remap (replace_key) that does not mark
    ("NoMarkRemap", SINV, True, SLOT),
    # a retire / eviction nulling the entry without marking
    ("NoMarkRetire", SINV, True, SLOT),
    # mark's early return tests the flag the wrong way round (skips filled cells)
    ("MarkSkipsFilled", SINV, True, SLOT),
    # a cell filled between a hold's mark (found empty) and its write
    ("FillBetweenMarkAndWrite", SINV, True, SLOT),
    # the cell seqlock is not checked: torn cells (no table moment backs it now)
    ("NoSeqCheck", SINV, True, SLOT),
    # a cell resolved under another pure index taken
    ("GpuPoolIgnored", SINV, True, SLOT),
    # the hold refills its cells with the entries from before its writes
    ("RefillBeforeWrite", SINV, True, SLOT),
    # a miss fills its cell from what it read with no heaps lock
    ("FillUnlocked", SINV, True, SLOT),
    # a page made (grown) with its cells filled instead of empty
    ("FreshPageFilled", SINV, True, SLOT),
    # a cached record's facts taken for another generation of its index
    ("RecordNoGenCheck", RINV, True, REC),
    # a cached record's facts taken after the record was freed
    ("RecordNoLiveCheck", RINV, True, REC),
    # the views table changes a live generation's view in place
    ("RecordReuseGeneration", RINV, True, REC),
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
    work = pathlib.Path(tempfile.mkdtemp(prefix="lockfree-slot-facts-"))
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
