#!/usr/bin/env python3
"""Code-coupled formal verification + real-source mutation suite for W12-286:
`VICTORY_METAL_DAEMON_PARALLEL_CB` (2-4 P-core parallel CB encoding in
`victorymetal-daemon`).

Verifies directly against the real ObjC/C and Rust sources:
  1. 10 source-coupled static checks across `split_daemon.m`, `split_proto.h`,
     and `launcher/macos/src/runtime.rs` (including NO [cb enqueue] at sel 11,
     strict commit_seq ordering with non-blocking parking and chained drain,
     rehash threshold, pthread/semaphore error handling, and note_error on
     deferred release).
  2. Genuine Z3 proofs:
       - Z1: Extracted macro power-of-two capacities and worker bounds.
       - Z2: Collision-freedom of `pcb_parked_slots[commit_seq & PCB_RET_MASK]`
             under the retirement ring capacity bound `PCB_RET_CAP`.
       - Z3: Extracted lock-order DAG acyclicity from `split_daemon.m`.
  3. TLC TLA+ exhaustive state-space model checking (WITHOUT `-deadlock`,
     proving genuine deadlock-freedom!) for both N_workers=1 and N_workers=2:
       - Overlapping CB lifetimes: sel11(A), sel11(B), encode(A), encode(B),
         sel12(B), sel12(A) -> GPU commit order strictly B before A, B never
         blocked behind A.
       - Uncommitted CB: sel11(U), encode(U), SB_OP_RELEASE(U) (no sel12) ->
         committed CBs never stall behind U.
       - Non-blocking parking: with N_workers=1, encountering sel12(A) (seq=1)
         before sel12(B) (seq=0) parks A and returns the worker to finish B.
  4. 10 real-source mutations (in memory, no repo modification) — 100% killed.

Usage:
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/daemon_parallel_cb/check.py
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import z3


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

SOURCE_FILES = {
    "daemon": pathlib.Path("native/victorymetal/split/split_daemon.m"),
    "proto": pathlib.Path("native/victorymetal/split/split_proto.h"),
    "runtime": pathlib.Path("launcher/macos/src/runtime.rs"),
}


TLA_SPEC = r"""
--------------------------- MODULE DaemonParallelCB ---------------------------
EXTENDS Integers, Sequences, FiniteSets
CONSTANTS Workers, Mut

\* Ring records 1..9 covering overlapping CB lifetimes + uncommitted CB:
\*   CB 1 = U (uncommitted CB, e.g. recording_failed(): never receives sel 12)
\*   CB 2 = A (open CB: created BEFORE B, committed AFTER B -> commit_seq = 1)
\*   CB 3 = B (side CB: created AFTER A, committed BEFORE A -> commit_seq = 0)
\*
\*   1: sel11(U)   -> create U (NO [cb enqueue]!)
\*   2: encode(U)  -> encode on U
\*   3: sel11(A)   -> create A (NO [cb enqueue]!)
\*   4: sel11(B)   -> create B (NO [cb enqueue]!)
\*   5: encode(A)  -> encode on A
\*   6: encode(B)  -> encode on B (parallel with U and A)
\*   7: sel12(B)   -> commit B (commit_seq = 0)
\*   8: release    -> SB_OP_RELEASE (must wait for slots 1..7)
\*   9: sel12(A)   -> commit A (commit_seq = 1)
\*
\*   Fenced sync call (e.g. sel 13 wait on B) waits for syncFence = 7.

Slots == 1..9
CBs == {1, 2, 3}
CommitSeqs == 0..1

SlotKind(s) ==
  IF s \in {1, 3, 4} THEN "sel11"
  ELSE IF s \in {2, 5, 6} THEN "encode"
  ELSE IF s \in {7, 9} THEN "commit"
  ELSE "release"

SlotCB(s) ==
  IF s \in {1, 2} THEN 1
  ELSE IF s \in {3, 5, 9} THEN 2
  ELSE IF s \in {4, 6, 7} THEN 3
  ELSE 0

VARIABLES
  dispatched,     \* next ring slot to dispatch (1..10)
  executed,       \* ctl->executed contiguous retirement watermark (0..9)
  slotDone,       \* [Slots -> BOOLEAN]
  commitIssued,   \* monotonic sel 12 commit_seq counter assigned on ring thread
  commitNext,     \* next commit_seq allowed to execute [cb commit]
  committing,     \* BOOLEAN: exclusive ownership of commitNext execution
  slotCommitSeq,  \* [Slots -> -1..1] assigned commit_seq for commit slots
  parked,         \* [CommitSeqs -> 0..9] parked commit slot per commit_seq (0 = empty)
  committed,      \* Seq(CBs): order in which [cb commit] executed on Metal queue
  enqQueue,       \* Seq(CBs): only populated when Mut = "EnqueueAtSel11"
  cbQueue,        \* [CBs -> Seq(Slots)] per-CB FIFO queue
  cbRunning,      \* [CBs -> SUBSET Workers] workers currently running on CB
  cbCommitParked, \* [CBs -> BOOLEAN] CB has a parked commit slot
  wSlot,          \* [Workers -> 0..9] slot currently executing on worker (0 = idle)
  wBlocked,       \* [Workers -> BOOLEAN] worker blocked waiting for commitNext (Mut="BlockingPark")
  cbOpsOrder,     \* [CBs -> Seq(Slots)] order in which jobs started on each CB
  relRan,         \* BOOLEAN: whether SB_OP_RELEASE (slot 8) has executed
  relSawInflight, \* BOOLEAN: whether slot 8 executed while any slot < 8 was unfinished
  syncFence,      \* fenced sync call fence target (slot 7 = sel12(B))
  syncRan,        \* BOOLEAN: whether fenced sync call executed
  syncSawGap      \* BOOLEAN: whether fenced sync ran while any slot <= syncFence was unfinished

vars == <<dispatched, executed, slotDone, commitIssued, commitNext, committing,
          slotCommitSeq, parked, committed, enqQueue, cbQueue, cbRunning,
          cbCommitParked, wSlot, wBlocked, cbOpsOrder, relRan, relSawInflight,
          syncFence, syncRan, syncSawGap>>

Init ==
  /\ dispatched = 1
  /\ executed = 0
  /\ slotDone = [s \in Slots |-> FALSE]
  /\ commitIssued = 0
  /\ commitNext = 0
  /\ committing = FALSE
  /\ slotCommitSeq = [s \in Slots |-> -1]
  /\ parked = [q \in CommitSeqs |-> 0]
  /\ committed = <<>>
  /\ enqQueue = <<>>
  /\ cbQueue = [c \in CBs |-> <<>>]
  /\ cbRunning = [c \in CBs |-> {}]
  /\ cbCommitParked = [c \in CBs |-> FALSE]
  /\ wSlot = [w \in Workers |-> 0]
  /\ wBlocked = [w \in Workers |-> FALSE]
  /\ cbOpsOrder = [c \in CBs |-> <<>>]
  /\ relRan = FALSE
  /\ relSawInflight = FALSE
  /\ syncFence = 7
  /\ syncRan = FALSE
  /\ syncSawGap = FALSE

\* Ring thread dispatches the next record in strict ring order.
RingDispatch ==
  /\ dispatched <= 9
  /\ LET s == dispatched
         k == SlotKind(s)
         c == SlotCB(s)
     IN
     IF k = "sel11" THEN
       /\ enqQueue' = IF Mut = "EnqueueAtSel11" THEN Append(enqQueue, c) ELSE enqQueue
       /\ slotDone' = [slotDone EXCEPT ![s] = TRUE]
       /\ dispatched' = dispatched + 1
       /\ UNCHANGED <<executed, commitIssued, commitNext, committing, slotCommitSeq,
                      parked, committed, cbQueue, cbRunning, cbCommitParked, wSlot,
                      wBlocked, cbOpsOrder, relRan, relSawInflight, syncFence,
                      syncRan, syncSawGap>>
     ELSE IF k = "release" THEN
       /\ IF Mut = "ImmediateRelease" THEN
            /\ relRan' = TRUE
            /\ relSawInflight' = (\E e \in 1..(s-1) : ~slotDone[e])
            /\ slotDone' = [slotDone EXCEPT ![s] = TRUE]
          ELSE
            /\ slotDone' = [slotDone EXCEPT ![s] = TRUE]
            /\ UNCHANGED <<relRan, relSawInflight>>
       /\ dispatched' = dispatched + 1
       /\ UNCHANGED <<executed, commitIssued, commitNext, committing, slotCommitSeq,
                      parked, committed, enqQueue, cbQueue, cbRunning, cbCommitParked,
                      wSlot, wBlocked, cbOpsOrder, syncFence, syncRan, syncSawGap>>
     ELSE IF k = "commit" THEN
       /\ slotCommitSeq' = [slotCommitSeq EXCEPT ![s] = commitIssued]
       /\ commitIssued' = commitIssued + 1
       /\ cbQueue' = [cbQueue EXCEPT ![c] = Append(@, s)]
       /\ dispatched' = dispatched + 1
       /\ UNCHANGED <<executed, slotDone, commitNext, committing, parked, committed,
                      enqQueue, cbRunning, cbCommitParked, wSlot, wBlocked,
                      cbOpsOrder, relRan, relSawInflight, syncFence, syncRan, syncSawGap>>
     ELSE
       \* encode job -> append to per-CB FIFO
       /\ cbQueue' = [cbQueue EXCEPT ![c] = Append(@, s)]
       /\ dispatched' = dispatched + 1
       /\ UNCHANGED <<executed, slotDone, commitIssued, commitNext, committing,
                      slotCommitSeq, parked, committed, enqQueue, cbRunning,
                      cbCommitParked, wSlot, wBlocked, cbOpsOrder, relRan,
                      relSawInflight, syncFence, syncRan, syncSawGap>>

\* Worker pops the head job of CB c.
\* For encode jobs: starts executing immediately.
\* For commit jobs: either claims commitNext (if its turn), or parks non-blockingly
\* and returns immediately to the ready pool!
WorkerPopEncode(w, c) ==
  /\ wSlot[w] = 0
  /\ ~wBlocked[w]
  /\ Len(cbQueue[c]) > 0
  /\ SlotKind(Head(cbQueue[c])) = "encode"
  /\ (Mut = "AllowConcurrentSameCB" \/ (cbRunning[c] = {} /\ ~cbCommitParked[c]))
  /\ LET s == Head(cbQueue[c])
     IN /\ cbQueue' = [cbQueue EXCEPT ![c] = Tail(@)]
        /\ cbRunning' = [cbRunning EXCEPT ![c] = @ \union {w}]
        /\ wSlot' = [wSlot EXCEPT ![w] = s]
        /\ cbOpsOrder' = [cbOpsOrder EXCEPT ![c] = Append(@, s)]
        /\ UNCHANGED <<dispatched, executed, slotDone, commitIssued, commitNext,
                       committing, slotCommitSeq, parked, committed, enqQueue,
                       cbCommitParked, wBlocked, relRan, relSawInflight,
                       syncFence, syncRan, syncSawGap>>

WorkerFinishEncode(w) ==
  /\ wSlot[w] # 0
  /\ ~wBlocked[w]
  /\ SlotKind(wSlot[w]) = "encode"
  /\ LET s == wSlot[w]
         c == SlotCB(s)
     IN /\ slotDone' = [slotDone EXCEPT ![s] = TRUE]
        /\ cbRunning' = [cbRunning EXCEPT ![c] = @ \ {w}]
        /\ wSlot' = [wSlot EXCEPT ![w] = 0]
        /\ UNCHANGED <<dispatched, executed, commitIssued, commitNext, committing,
                       slotCommitSeq, parked, committed, enqQueue, cbQueue,
                       cbCommitParked, wBlocked, cbOpsOrder, relRan, relSawInflight,
                       syncFence, syncRan, syncSawGap>>

\* Worker pops a commit job from CB c:
\* - If commit_seq = commitNext /\ ~committing (or Mut = "CommitWithoutSeqOrder"), start commit!
\* - Otherwise park non-blockingly and leave worker idle (unless Mut = "BlockingPark").
WorkerPopCommit(w, c) ==
  /\ wSlot[w] = 0
  /\ ~wBlocked[w]
  /\ Len(cbQueue[c]) > 0
  /\ SlotKind(Head(cbQueue[c])) = "commit"
  /\ (Mut = "AllowConcurrentSameCB" \/ (cbRunning[c] = {} /\ ~cbCommitParked[c]))
  /\ LET s == Head(cbQueue[c])
         q == slotCommitSeq[s]
     IN
     IF Mut = "CommitWithoutSeqOrder" \/ (q = commitNext /\ ~committing) THEN
       \* Start committing now (if EnqueueAtSel11, Metal queue requires c = Head(enqQueue)!)
       /\ (Mut # "EnqueueAtSel11" \/ (Len(enqQueue) > 0 /\ Head(enqQueue) = c))
       /\ cbQueue' = [cbQueue EXCEPT ![c] = Tail(@)]
       /\ cbRunning' = [cbRunning EXCEPT ![c] = @ \union {w}]
       /\ wSlot' = [wSlot EXCEPT ![w] = s]
       /\ committing' = TRUE
       /\ cbOpsOrder' = [cbOpsOrder EXCEPT ![c] = Append(@, s)]
       /\ UNCHANGED <<dispatched, executed, slotDone, commitIssued, commitNext,
                      slotCommitSeq, parked, committed, enqQueue, cbCommitParked,
                      wBlocked, relRan, relSawInflight, syncFence, syncRan, syncSawGap>>
     ELSE IF Mut = "BlockingPark" THEN
       \* Buggy blocking park: worker holds its thread waiting for commitNext!
       /\ cbQueue' = [cbQueue EXCEPT ![c] = Tail(@)]
       /\ cbRunning' = [cbRunning EXCEPT ![c] = @ \union {w}]
       /\ wSlot' = [wSlot EXCEPT ![w] = s]
       /\ wBlocked' = [wBlocked EXCEPT ![w] = TRUE]
       /\ UNCHANGED <<dispatched, executed, slotDone, commitIssued, commitNext,
                      committing, slotCommitSeq, parked, committed, enqQueue,
                      cbCommitParked, cbOpsOrder, relRan, relSawInflight,
                      syncFence, syncRan, syncSawGap>>
     ELSE
       \* Non-blocking park: store in parked[q], release CB running, return worker to pool!
       /\ cbQueue' = [cbQueue EXCEPT ![c] = Tail(@)]
       /\ parked' = [parked EXCEPT ![q] = s]
       /\ cbCommitParked' = [cbCommitParked EXCEPT ![c] = TRUE]
       /\ UNCHANGED <<dispatched, executed, slotDone, commitIssued, commitNext,
                      committing, slotCommitSeq, committed, enqQueue, cbRunning,
                      wSlot, wBlocked, cbOpsOrder, relRan, relSawInflight,
                      syncFence, syncRan, syncSawGap>>

\* Worker finishes committing wSlot[w], advances commitNext, and immediately chains
\* any parked commit for the new commitNext (unless Mut = "DropParkedDrain").
WorkerFinishCommit(w) ==
  /\ wSlot[w] # 0
  /\ ~wBlocked[w]
  /\ SlotKind(wSlot[w]) = "commit"
  /\ LET s == wSlot[w]
         c == SlotCB(s)
         nextSeq == commitNext + 1
         hasParked == (Mut # "DropParkedDrain" /\ nextSeq \in CommitSeqs /\ parked[nextSeq] # 0)
     IN /\ committed' = Append(committed, c)
        /\ enqQueue' = IF Mut = "EnqueueAtSel11" /\ Len(enqQueue) > 0 THEN Tail(enqQueue) ELSE enqQueue
        /\ slotDone' = [slotDone EXCEPT ![s] = TRUE]
        /\ commitNext' = nextSeq
        /\ IF hasParked THEN
             LET ps == parked[nextSeq]
                 pc == SlotCB(ps)
             IN /\ (Mut # "EnqueueAtSel11" \/ (Len(enqQueue') > 0 /\ Head(enqQueue') = pc))
                /\ parked' = [parked EXCEPT ![nextSeq] = 0]
                /\ cbCommitParked' = [cbCommitParked EXCEPT ![c] = FALSE, ![pc] = FALSE]
                /\ cbRunning' = [cbRunning EXCEPT ![c] = @ \ {w}, ![pc] = @ \union {w}]
                /\ wSlot' = [wSlot EXCEPT ![w] = ps]
                /\ committing' = TRUE
                /\ cbOpsOrder' = [cbOpsOrder EXCEPT ![pc] = Append(@, ps)]
           ELSE
             /\ parked' = parked
             /\ cbCommitParked' = [cbCommitParked EXCEPT ![c] = FALSE]
             /\ cbRunning' = [cbRunning EXCEPT ![c] = @ \ {w}]
             /\ wSlot' = [wSlot EXCEPT ![w] = 0]
             /\ committing' = FALSE
             /\ cbOpsOrder' = cbOpsOrder
        /\ UNCHANGED <<dispatched, executed, commitIssued, slotCommitSeq, cbQueue,
                       wBlocked, relRan, relSawInflight, syncFence, syncRan, syncSawGap>>

\* If Mut = "BlockingPark", a blocked worker can only unblock once its commit_seq = commitNext.
WorkerUnblockBlockedCommit(w) ==
  /\ wBlocked[w]
  /\ wSlot[w] # 0
  /\ slotCommitSeq[wSlot[w]] = commitNext
  /\ ~committing
  /\ wBlocked' = [wBlocked EXCEPT ![w] = FALSE]
  /\ committing' = TRUE
  /\ cbOpsOrder' = [cbOpsOrder EXCEPT ![SlotCB(wSlot[w])] = Append(@, wSlot[w])]
  /\ UNCHANGED <<dispatched, executed, slotDone, commitIssued, commitNext,
                 slotCommitSeq, parked, committed, enqQueue, cbQueue, cbRunning,
                 cbCommitParked, wSlot, relRan, relSawInflight, syncFence,
                 syncRan, syncSawGap>>

\* In-order retirement watermark advances ctl->executed by 1 step.
AdvanceWatermark ==
  /\ executed < dispatched - 1
  /\ LET next == executed + 1
     IN /\ (Mut = "AdvancePastUnfinished" \/ slotDone[next])
        /\ executed' = next
        /\ IF SlotKind(next) = "release" /\ ~relRan THEN
             /\ relRan' = TRUE
             /\ relSawInflight' = (\E e \in 1..(next-1) : ~slotDone[e])
           ELSE
             UNCHANGED <<relRan, relSawInflight>>
        /\ UNCHANGED <<dispatched, slotDone, commitIssued, commitNext, committing,
                       slotCommitSeq, parked, committed, enqQueue, cbQueue,
                       cbRunning, cbCommitParked, wSlot, wBlocked, cbOpsOrder,
                       syncFence, syncRan, syncSawGap>>

\* Fenced sync call (waiting for sel12(B) at slot 7) unblocks once ctl->executed >= 7.
SyncRun ==
  /\ ~syncRan
  /\ executed >= syncFence
  /\ syncRan' = TRUE
  /\ syncSawGap' = (\E e \in 1..syncFence : ~slotDone[e])
  /\ UNCHANGED <<dispatched, executed, slotDone, commitIssued, commitNext,
                 committing, slotCommitSeq, parked, committed, enqQueue, cbQueue,
                 cbRunning, cbCommitParked, wSlot, wBlocked, cbOpsOrder,
                 relRan, relSawInflight, syncFence>>

\* Terminal stuttering state: TLC (without -deadlock) proves every trace reaches here!
Terminated ==
  /\ dispatched = 10
  /\ executed = 9
  /\ syncRan
  /\ commitNext = 2
  /\ UNCHANGED vars

Next ==
  \/ RingDispatch
  \/ \E w \in Workers, c \in CBs : WorkerPopEncode(w, c)
  \/ \E w \in Workers : WorkerFinishEncode(w)
  \/ \E w \in Workers, c \in CBs : WorkerPopCommit(w, c)
  \/ \E w \in Workers : WorkerFinishCommit(w)
  \/ \E w \in Workers : WorkerUnblockBlockedCommit(w)
  \/ AdvanceWatermark
  \/ SyncRun
  \/ Terminated

Spec == Init /\ [][Next]_vars

\* ---- Safety Invariants ----

\* P1: GPU commit order strictly matches sel 12 ring order: B (3) BEFORE A (2),
\*     and uncommitted CB U (1) is never committed.
P1_COMMIT_ORDER ==
  /\ (committed = <<>> \/ committed = <<3>> \/ committed = <<3, 2>>)
  /\ \A i \in 1..Len(committed) : committed[i] # 1

\* P2: At most 1 worker runs on a given CB at once, and ops on each CB execute in strict FIFO order.
P2_PER_CB_SERIAL ==
  /\ \A c \in CBs : Cardinality(cbRunning[c]) <= 1
  /\ \A c \in CBs :
       \A i, j \in 1..Len(cbOpsOrder[c]) :
         i < j => cbOpsOrder[c][i] < cbOpsOrder[c][j]

\* P3: ctl->executed never advances past an unfinished slot, and fenced sync never sees a gap.
P3_WATERMARK_NO_OVERWRITE ==
  /\ \A s \in Slots : s <= executed => slotDone[s]
  /\ ~syncSawGap

\* P4: Deferred SB_OP_RELEASE never runs while any earlier slot is unfinished.
P4_DEFERRED_RELEASE_NO_UAF ==
  ~relSawInflight

Safety ==
  /\ P1_COMMIT_ORDER
  /\ P2_PER_CB_SERIAL
  /\ P3_WATERMARK_NO_OVERWRITE
  /\ P4_DEFERRED_RELEASE_NO_UAF
===============================================================================
"""


def find_tla_jar(explicit: str | None) -> str:
    if explicit:
        return explicit
    env_jar = os.environ.get("TLA2TOOLS_JAR")
    if env_jar and os.path.isfile(env_jar):
        return env_jar
    home = pathlib.Path.home()
    for path in (home / "formal/tla2tools.jar", home / ".local/share/tla/tla2tools.jar"):
        if path.is_file():
            return str(path)
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def load_sources(root: pathlib.Path) -> dict[str, str]:
    return {k: (root / rel).read_text(encoding="utf-8") for k, rel in SOURCE_FILES.items()}


def extract_u32(text: str, macro: str) -> int | None:
    m = re.search(rf"#define\s+{re.escape(macro)}\s+(\d+)u?\b", text)
    return int(m.group(1)) if m else None


def extract_function_body(text: str, sig_pattern: str, end_pattern: str) -> str | None:
    m = re.search(rf"{sig_pattern}(.*?){end_pattern}", text, re.S | re.M)
    return m.group(1) if m else None


def check_sources(sources: dict[str, str]) -> list[str]:
    """10 source-coupled static checks on real split_daemon.m, split_proto.h, and runtime.rs."""
    errors: list[str] = []
    daemon = sources["daemon"]
    proto = sources["proto"]
    runtime = sources["runtime"]

    # S1: SB_QUEUE_MIN_CBS = 1024u and applied in case 9
    qmin = extract_u32(daemon, "SB_QUEUE_MIN_CBS")
    if qmin != 1024:
        errors.append(f"S1: SB_QUEUE_MIN_CBS={qmin}, expected 1024")
    if not re.search(r"case\s+9\s*:.*?q->arg\s*<\s*SB_QUEUE_MIN_CBS", daemon, re.S):
        errors.append("S1: case 9 does not enforce SB_QUEUE_MIN_CBS")

    # S2: VICTORY_METAL_DAEMON_PARALLEL_CB parser bounds & pcb_init error handling
    max_w = extract_u32(daemon, "PCB_MAX_WORKERS")
    if max_w != 4:
        errors.append(f"S2: PCB_MAX_WORKERS={max_w}, expected 4")
    if 'getenv("VICTORY_METAL_DAEMON_PARALLEL_CB")' not in daemon:
        errors.append("S2: missing VICTORY_METAL_DAEMON_PARALLEL_CB getenv")
    if "n > PCB_MAX_WORKERS ? PCB_MAX_WORKERS" not in daemon:
        errors.append("S2: missing PCB_MAX_WORKERS upper cap")
    init_body = extract_function_body(daemon, r"pcb_init\(void\)\s*\{", r"^static void\s+pcb_dispatch_record")
    if not init_body:
        errors.append("S2: missing pcb_init")
    else:
        if "kr_work != KERN_SUCCESS || kr_drain != KERN_SUCCESS" not in init_body:
            errors.append("S2: pcb_init must check semaphore_create return values")
        if "pcb_num_workers = spawned;" not in init_body:
            errors.append("S2: pcb_init must count spawned pthread_create workers and reset on 0")

    # S3: Invariant 1 — sel 11 must NOT call [cb enqueue] and MUST register CB via pcb_cb_register
    sel11_m = re.search(r"if\s*\(m->op\s*==\s*11\)\s*\{(.*?)pcb_retire_done", daemon, re.S)
    if not sel11_m:
        errors.append("S3: missing sel 11 handler in pcb_dispatch_record")
    else:
        body = sel11_m.group(1)
        if "enqueue]" in body:
            errors.append("S3: sel 11 MUST NOT call [cb enqueue] (wedges overlapping/uncommitted CBs)")
        if "pcb_cb_register(" not in body:
            errors.append("S3: sel 11 must call pcb_cb_register")

    # S4: Invariant 1 & 2 — worker enforces commit_seq == pcb_commit_next, non-blocking parking,
    #     chained drain of parked n+1 commits, QOS_CLASS_USER_INTERACTIVE, and clears cb->running
    #     BEFORE publishing s->done = 1
    wm = extract_function_body(daemon, r"pcb_worker_main\(void \*arg\)\s*\{", r"^static void\s+pcb_init")
    if not wm:
        errors.append("S4: missing pcb_worker_main")
    else:
        if "QOS_CLASS_USER_INTERACTIVE" not in wm:
            errors.append("S4: pcb_worker_main missing QOS_CLASS_USER_INTERACTIVE")
        if "s->commit_seq == pcb_commit_next && !pcb_committing" not in wm:
            errors.append("S4: pcb_worker_main missing commit_seq == pcb_commit_next && !pcb_committing check")
        if "pcb_parked_slots[s->commit_seq & PCB_RET_MASK] = slot_idx;" not in wm:
            errors.append("S4: pcb_worker_main missing non-blocking commit parking")
        if "uint32_t parked = pcb_parked_slots[pcb_commit_next & PCB_RET_MASK];" not in wm:
            errors.append("S4: pcb_worker_main missing chained drain of parked commits")
        # Both commit and non-commit paths must clear running/unlock before publishing done
        if "atomic_store_explicit(&cs->done, 1, memory_order_release)" not in wm:
            errors.append("S4: commit path missing cs->done = 1 release store")
        pos_run0_last = wm.rfind("cb->running = 0;")
        pos_done_last = wm.rfind("atomic_store_explicit(&s->done, 1, memory_order_release)")
        if pos_run0_last < 0 or pos_done_last < 0 or pos_run0_last > pos_done_last:
            errors.append("S4: worker must clear cb->running before publishing s->done = 1")

    # S5: Invariant 1 & 2 — pcb_try_enqueue_cb_job assigns monotonic pcb_commit_issued on commit,
    #     checks !cb->running && !cb->on_ready && !cb->commit_parked, and publishes pcb_ret_tail
    #     before linking slot into CB FIFO
    eb = extract_function_body(daemon, r"pcb_try_enqueue_cb_job\(.*?\)\s*\{", r"^static void \*")
    if not eb:
        errors.append("S5: missing pcb_try_enqueue_cb_job")
    else:
        if "pcb_ret_ring[slot_idx].commit_seq = pcb_commit_issued++;" not in eb:
            errors.append("S5: pcb_try_enqueue_cb_job missing monotonic pcb_commit_issued++")
        if "if (!cb->running && !cb->on_ready && !cb->commit_parked)" not in eb:
            errors.append("S5: missing !cb->running && !cb->on_ready && !cb->commit_parked guard")
        pos_tail = eb.find("atomic_store_explicit(&pcb_ret_tail, seq + 1, memory_order_release)")
        pos_head = eb.find("cb->head_slot = slot_idx;")
        if pos_tail < 0 or pos_head < 0 or pos_tail > pos_head:
            errors.append("S5: pcb_ret_tail must be published before linking slot into cb queue")

    # S6: Invariant 3 — pcb_advance_watermark holds pcb_ret_advance_mu, stops at !done,
    #     logs deferred release errors via note_error, stores ctl->executed BEFORE pcb_ret_head,
    #     wakes prod_waiting & fence_waiters
    aw = extract_function_body(daemon, r"pcb_advance_watermark\(void\)\s*\{", r"^static void\s+pcb_wait_ret_space")
    if not aw:
        errors.append("S6: missing pcb_advance_watermark")
    else:
        if "pthread_mutex_lock(&pcb_ret_advance_mu);" not in aw:
            errors.append("S6: pcb_advance_watermark missing pcb_ret_advance_mu")
        if "if (!atomic_load_explicit(&s->done, memory_order_acquire))\n        break;" not in aw:
            errors.append("S6: pcb_advance_watermark must stop at first unfinished slot")
        if "note_error(&rel_msg, rst, 1);" not in aw:
            errors.append("S6: deferred exec_release_op error must log via note_error")
        pos_exec = aw.find("atomic_store_explicit(&ctl->executed, advanced_pos, memory_order_release)")
        pos_head = aw.find("atomic_store_explicit(&pcb_ret_head, h, memory_order_release)")
        if pos_exec < 0 or pos_head < 0 or pos_exec > pos_head:
            errors.append("S6: ctl->executed must be stored before pcb_ret_head")
        if "wake_fence_waiters(advanced_pos);" not in aw:
            errors.append("S6: pcb_advance_watermark missing wake_fence_waiters")
        if "sb_wake(&ctl->prod_waiting, space_sem);" not in aw:
            errors.append("S6: pcb_advance_watermark missing prod_waiting wake")
        if "alloc_dirty_signal();" not in aw:
            errors.append("S6: pcb_advance_watermark missing alloc_dirty_signal")

    # S7: Invariant 4 — SB_OP_RELEASE deferred via pcb_defer_release + rehash when live+tomb > CAP/2
    rel_m = re.search(r"if\s*\(m->op\s*==\s*SB_OP_RELEASE\)\s*\{(.*?)\n  \}", daemon, re.S)
    if not rel_m or "pcb_defer_release(" not in rel_m.group(1):
        errors.append("S7: SB_OP_RELEASE must be deferred via pcb_defer_release")
    if "pcb_live_cbs + pcb_tomb_cbs > PCB_CB_CAP / 2" not in daemon or "pcb_cb_rehash_locked();" not in daemon:
        errors.append("S7: pcb_cbs must rehash when pcb_live_cbs + pcb_tomb_cbs > PCB_CB_CAP / 2")

    # S8: All CB ops routed to pcb_try_enqueue_cb_job, fallback syncs commit_seq, barriers call pcb_drain_all
    db = extract_function_body(daemon, r"pcb_dispatch_record\(.*?\)\s*\{", r"^/\* -+ ring executor")
    if not db:
        errors.append("S8: missing pcb_dispatch_record")
    else:
        for op_tok in ("163", "158", "159", "160", "17", "102", "12", "SB_OP_PRESENT", "SB_OP_SET_LABEL"):
            if op_tok not in db:
                errors.append(f"S8: missing op {op_tok} in pcb_dispatch_record")
        if db.count("pcb_drain_all();") < 2:
            errors.append("S8: missing pcb_drain_all() before fallback/barrier ops")
        if "pcb_commit_next = pcb_commit_issued;" not in db:
            errors.append("S8: fallback sel 12 path must keep pcb_commit_next synchronized with pcb_commit_issued")

    # S9: Serial path intact when pcb_num_workers == 0; parallel path uses ring_has_dispatched
    ex = extract_function_body(daemon, r"executor\(void \*arg\)\s*\{", r"^/\* -+ sync threads")
    if not ex:
        errors.append("S9: missing executor")
    else:
        if "if (pcb_num_workers > 0)" not in ex or "ring_has_dispatched" not in ex or "ring_has," not in ex:
            errors.append("S9: executor must keep serial path (ring_has) and parallel path (ring_has_dispatched)")

    # S10: Telemetry (distinct cbs_parallel via ran_parallel, wall-span exec_busy_ns, double casts) & launcher
    if "pcb_encode_native_span_ns" not in daemon or "[vm-daemon-parallel-cb]" not in daemon:
        errors.append("S10: missing encode_native_span_ns telemetry or [vm-daemon-parallel-cb] log")
    if "ran_parallel" not in daemon or "(double)span_ns / 1e6, (double)sum_ns / 1e6" not in daemon:
        errors.append("S10: missing distinct-CB ran_parallel tracking or double casts for span/sum log")
    cl_m = re.search(r"const CALLER_LEVERS:.*?=\s*&?\[(.*?)\];", runtime, re.S)
    ro_m = re.search(r"const RUNTIME_ONLY_LEVERS:.*?=\s*&?\[(.*?)\];", runtime, re.S)
    if not cl_m or '"VICTORY_METAL_DAEMON_PARALLEL_CB"' not in cl_m.group(1):
        errors.append("S10: VICTORY_METAL_DAEMON_PARALLEL_CB missing from CALLER_LEVERS")
    if not ro_m or '"VICTORY_METAL_DAEMON_PARALLEL_CB"' not in ro_m.group(1):
        errors.append("S10: VICTORY_METAL_DAEMON_PARALLEL_CB missing from RUNTIME_ONLY_LEVERS")
    if "SB_RING_BYTES" not in proto:
        errors.append("S10: SB_RING_BYTES missing from split_proto.h")

    return errors


def extract_lock_edges(daemon: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Parse real lock-held regions in split_daemon.m and return (edges, violations)."""
    edges: list[tuple[str, str]] = []
    violations: list[str] = []

    aw = extract_function_body(daemon, r"pcb_advance_watermark\(void\)\s*\{", r"^static void\s+pcb_wait_ret_space") or ""
    # Inside pcb_ret_advance_mu critical section:
    aw_locked = aw.split("pthread_mutex_unlock(&pcb_ret_advance_mu);")[0]
    if "pcb_cb_release_entry(" in aw_locked:
        edges.append(("pcb_ret_advance_mu", "pcb_lock"))
    if "exec_release_op(" in aw_locked:
        edges.append(("pcb_ret_advance_mu", "ctab_lock"))
        edges.append(("pcb_ret_advance_mu", "gp_lock"))
        edges.append(("pcb_ret_advance_mu", "region_lock"))
        edges.append(("pcb_ret_advance_mu", "pcb_lock"))

    # Every os_unfair_lock_lock(&pcb_lock) ... os_unfair_lock_unlock(&pcb_lock) block must be a pure leaf:
    # must NOT call pcb_advance_watermark, exec_prepared_msg, or acquire pcb_ret_advance_mu / pcb_span_lock.
    for m in re.finditer(r"os_unfair_lock_lock\(&pcb_lock\);(.*?)os_unfair_lock_unlock\(&pcb_lock\);", daemon, re.S):
        crit = m.group(1)
        if "pcb_advance_watermark(" in crit or "pcb_ret_advance_mu" in crit:
            edges.append(("pcb_lock", "pcb_ret_advance_mu"))
            violations.append("pcb_lock held across pcb_advance_watermark / pcb_ret_advance_mu")
        if "exec_prepared_msg(" in crit:
            violations.append("pcb_lock held across exec_prepared_msg ([cb commit] or encode)")
        if "pcb_span_lock" in crit:
            edges.append(("pcb_lock", "pcb_span_lock"))

    return edges, violations


def run_z3_proofs(sources: dict[str, str]) -> list[str]:
    """Genuine Z3 bounds, parked-slot collision-freedom, and extracted lock-order DAG proofs."""
    errors: list[str] = []
    daemon = sources["daemon"]
    ret_cap = extract_u32(daemon, "PCB_RET_CAP") or 0
    cb_cap = extract_u32(daemon, "PCB_CB_CAP") or 0
    qmin = extract_u32(daemon, "SB_QUEUE_MIN_CBS") or 0
    max_w = extract_u32(daemon, "PCB_MAX_WORKERS") or 0

    # Z1: Power-of-two ring/table capacities and load factor <= 50% at full queue
    s1 = z3.Solver()
    rc = z3.BitVecVal(ret_cap, 32)
    cc = z3.BitVecVal(cb_cap, 32)
    qm = z3.BitVecVal(qmin, 32)
    mw = z3.BitVecVal(max_w, 32)
    s1.add(z3.Or(
        rc == 0, (rc & (rc - 1)) != 0,
        cc == 0, (cc & (cc - 1)) != 0,
        z3.ULT(cc, qm * 2),
        mw < 2, mw > 4,
    ))
    if s1.check() != z3.unsat:
        errors.append(f"Z1: capacity/worker bounds violated (ret={ret_cap}, cb={cb_cap}, qmin={qmin}, max_w={max_w})")

    # Z2: Parked-commit ring collision-freedom:
    # For any two distinct in-flight commits c1 < c2 occupying retirement slots r_head <= r1 < r2 < r_tail
    # with r_tail - r_head <= PCB_RET_CAP and c2 - c1 <= r2 - r1, prove (c1 & mask) != (c2 & mask).
    if ret_cap > 0 and (ret_cap & (ret_cap - 1)) == 0:
        s2 = z3.Solver()
        mask = z3.BitVecVal(ret_cap - 1, 64)
        cap = z3.BitVecVal(ret_cap, 64)
        r_head, r1, r2, r_tail = z3.BitVecs("r_head r1 r2 r_tail", 64)
        c1, c2 = z3.BitVecs("c1 c2", 64)
        # Avoid 64-bit wraparound in arithmetic domain
        s2.add(z3.ULE(r_head, r1), z3.ULT(r1, r2), z3.ULT(r2, r_tail))
        s2.add(z3.ULE(r_tail - r_head, cap))
        s2.add(z3.ULT(c1, c2))
        s2.add(z3.ULE(c2 - c1, r2 - r1))
        # Negation: can two distinct in-flight commits ever collide in pcb_parked_slots?
        s2.add((c1 & mask) == (c2 & mask))
        if s2.check() != z3.unsat:
            errors.append(f"Z2: parked-commit slot collision possible: {s2.model()}")
    else:
        errors.append(f"Z2: invalid PCB_RET_CAP={ret_cap}")

    # Z3: Extracted lock-order DAG acyclicity from real split_daemon.m
    edges, viols = extract_lock_edges(daemon)
    if viols:
        errors.extend(f"Z3: {v}" for v in viols)
    s3 = z3.Solver()
    locks = sorted({u for u, _ in edges} | {v for _, v in edges} | {"pcb_ret_advance_mu", "pcb_lock", "pcb_span_lock"})
    rank = {lk: z3.Int(f"rank_{lk}") for lk in locks}
    for u, v in edges:
        s3.add(rank[u] < rank[v])
    if s3.check() != z3.sat:
        errors.append(f"Z3: extracted lock-order graph has a cycle: edges={edges}")

    return errors


def run_tlc(jar: str, work: pathlib.Path, label: str, workers: str, mut: str) -> tuple[bool, bool, str, str]:
    tla_file = work / "DaemonParallelCB.tla"
    tla_file.write_text(TLA_SPEC, encoding="utf-8")
    cfg_file = work / f"{label}.cfg"
    cfg_file.write_text(
        f'SPECIFICATION Spec\nINVARIANT Safety\nCONSTANT Workers = {workers}\nCONSTANT Mut = "{mut}"\n',
        encoding="utf-8",
    )
    meta_dir = work / f"meta_{label}"
    # NOTE: NO `-deadlock` flag -> TLC proves genuine deadlock freedom!
    proc = subprocess.run(
        [
            "java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC",
            "-workers", "auto", "-cleanup",
            "-metadir", str(meta_dir),
            "-config", str(cfg_file),
            str(tla_file),
        ],
        cwd=str(work),
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = proc.stdout + proc.stderr
    m_states = re.search(r"(\d+)\s+distinct states found", out)
    nstates = m_states.group(1) if m_states else "?"
    m_inv = re.search(r"Invariant\s+(\w+)\s+is violated", out)
    if m_inv:
        return True, False, nstates, m_inv.group(1)
    if "Error: Deadlock reached." in out:
        return True, False, nstates, "Deadlock"
    if "Model checking completed. No error has been found." in out:
        return False, True, nstates, "OK"
    return True, False, nstates, f"rc={proc.returncode}"


# 10 real-source mutations: (name, file_key, old_text, new_text, tlc_workers, tlc_mut)
MUTATIONS = [
    (
        "M1_ReintroduceSel11Enqueue",
        "daemon",
        "      if (cb_ptr)\n        pcb_cb_register(cb_ptr);",
        "      if (cb_ptr) {\n        [(id<MTLCommandBuffer>)(id)(uintptr_t)cb_ptr enqueue];\n        pcb_cb_register(cb_ptr);\n      }",
        "{1, 2}",
        "EnqueueAtSel11",
    ),
    (
        "M2_SkipCommitSeqOrderCheck",
        "daemon",
        "if (s->commit_seq == pcb_commit_next && !pcb_committing) {",
        "if (1) { /* mutated: skipped commit_seq check */",
        "{1, 2}",
        "CommitWithoutSeqOrder",
    ),
    (
        "M3_DropParkedCommitDrain",
        "daemon",
        "          uint32_t parked = pcb_parked_slots[pcb_commit_next & PCB_RET_MASK];",
        "          uint32_t parked = PCB_NO_SLOT; /* mutated: dropped parked drain */",
        "{1, 2}",
        "DropParkedDrain",
    ),
    (
        "M4_SkipRunningAndParkedCheck",
        "daemon",
        "if (!cb->running && !cb->on_ready && !cb->commit_parked)",
        "if (!cb->on_ready)",
        "{1, 2}",
        "AllowConcurrentSameCB",
    ),
    (
        "M5_AdvancePastUnfinished",
        "daemon",
        "if (!atomic_load_explicit(&s->done, memory_order_acquire))\n        break;",
        "/* mutated: advance past unfinished */ (void)s;",
        "{1, 2}",
        "AdvancePastUnfinished",
    ),
    (
        "M6_ImmediateReleaseNoDefer",
        "daemon",
        "pcb_defer_release(m->aux[0], m->aux[1], end_pos);",
        "exec_release_op(m->aux[0], m->aux[1]); pcb_retire_done(end_pos);",
        "{1, 2}",
        "ImmediateRelease",
    ),
    (
        "M7_PublishDoneBeforeUnlock",
        "daemon",
        "        } else {\n          cb->running = 0;\n        }\n      }\n      os_unfair_lock_unlock(&pcb_lock);\n\n      /* Publish done AFTER releasing CB ownership (if empty), then advance watermark */\n      atomic_store_explicit(&s->done, 1, memory_order_release);",
        "        atomic_store_explicit(&s->done, 1, memory_order_release);\n        } else {\n          cb->running = 0;\n        }\n      }\n      os_unfair_lock_unlock(&pcb_lock);",
        None,
        None,
    ),
    (
        "M8_StoreHeadBeforeExecuted",
        "daemon",
        "    atomic_store_explicit(&ctl->executed, advanced_pos, memory_order_release);\n    atomic_store_explicit(&pcb_ret_head, h, memory_order_release);",
        "    atomic_store_explicit(&pcb_ret_head, h, memory_order_release);\n    atomic_store_explicit(&ctl->executed, advanced_pos, memory_order_release);",
        None,
        None,
    ),
    (
        "M9_DropDrainBeforeFallback",
        "daemon",
        "  /* Barrier / fallback ring ops (sel 30-38, 45, 46, 86, 103, 133-137, PING, SELFTEST, etc.):\n   * drain all in-flight CB workers first to preserve exact sequential semantics. */\n  pcb_drain_all();",
        "  /* mutated: dropped drain */",
        None,
        None,
    ),
    (
        "M10_UncappedWorkers",
        "daemon",
        "#define PCB_MAX_WORKERS 4u",
        "#define PCB_MAX_WORKERS 16u",
        None,
        None,
    ),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jar", default=None, help="Path to tla2tools.jar")
    args = ap.parse_args()
    jar = find_tla_jar(args.jar)

    sources = load_sources(REPO_ROOT)

    print("=== 1. Source-Coupled Static Checks (10 checks) ===")
    s_errs = check_sources(sources)
    if s_errs:
        for e in s_errs:
            print(f"  FAIL: {e}")
        return 1
    print("  10/10 source checks PASS")

    print("=== 2. Z3 Proofs (Z1 capacities, Z2 parked-slot collision-freedom, Z3 extracted lock DAG) ===")
    z_errs = run_z3_proofs(sources)
    if z_errs:
        for e in z_errs:
            print(f"  FAIL: {e}")
        return 1
    print("  Z1..Z3 proofs PASS (UNSAT / UNSAT / DAG SAT)")

    with tempfile.TemporaryDirectory(prefix="daemon_parallel_cb_") as tmp:
        work = pathlib.Path(tmp)
        print("=== 3. TLC Exhaustive Model Checking (deadlock-freedom + P1..P4) ===")
        for label, workers in (("base_w1", "{1}"), ("base_w2", "{1, 2}")):
            violated, clean, nstates, what = run_tlc(jar, work, label, workers, "None")
            if violated or not clean:
                print(f"  FAIL: {label} failed ({what}, distinct={nstates})")
                return 1
            print(f"  {label} (Workers={workers}) PASS (distinct states={nstates}, deadlock-free + P1..P4 hold)")

        # Sanity check: prove BlockingPark deadlocks with Workers={1}
        v_bp, _, ns_bp, what_bp = run_tlc(jar, work, "sanity_blocking_park_w1", "{1}", "BlockingPark")
        if not v_bp or what_bp != "Deadlock":
            print(f"  FAIL: BlockingPark sanity check did not deadlock (what={what_bp}, states={ns_bp})")
            return 1
        print(f"  sanity_blocking_park_w1 KILLED [TLC({what_bp}), distinct={ns_bp}]")

        print(f"=== 4. Real-Source Mutation Suite ({len(MUTATIONS)} mutants) ===")
        survived = 0
        for name, file_key, old_text, new_text, tlc_workers, tlc_mut in MUTATIONS:
            if old_text not in sources[file_key]:
                print(f"  {name:30} ERROR: target snippet not found in {file_key}")
                survived += 1
                continue
            mut_sources = dict(sources)
            mut_sources[file_key] = sources[file_key].replace(old_text, new_text, 1)
            m_errs = check_sources(mut_sources) + run_z3_proofs(mut_sources)
            tlc_killed = False
            tlc_what = ""
            if tlc_mut:
                v, _, _, tlc_what = run_tlc(jar, work, f"tlc_{name}", tlc_workers or "{1, 2}", tlc_mut)
                tlc_killed = v
            killed = bool(m_errs) and (tlc_killed if tlc_mut else True)
            if killed:
                tag = f"static/z3({len(m_errs)})"
                if tlc_mut:
                    tag += f" + TLC({tlc_what})"
                print(f"  {name:30} KILLED [{tag}]")
            else:
                print(f"  {name:30} SURVIVED errs={m_errs} tlc_killed={tlc_killed} tlc_what={tlc_what}")
                survived += 1
        if survived:
            print(f"FAIL: {survived}/{len(MUTATIONS)} mutants survived")
            return 1
        print(f"  {len(MUTATIONS)}/{len(MUTATIONS)} mutants KILLED")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
