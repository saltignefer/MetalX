#!/usr/bin/env python3
"""TLC model of W12-204: VICTORY_METAL_CB_COALESCE_V2
(`crates/victory-gpu/src/backend/metal_cb_coalesce.rs`, `metal_render.rs`
`signal_after` / `commit_native` / `try_flush_open_for_waiter`, `queue.rs`
`drain_lines` / `coalesce_head`, `fence.rs` `awaited` / `wake_registered`).
Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each; the asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text.

Actors, each a thread of the runtime:
  Enc   a sync-mode encoder holding the native state across an encode of
        unrelated work W0; at its end it commits when a waiter asked
        (`take_flush_request`) or, with Age, when the buffer is old.
  Q1    the submit thread on line 1: encodes W1 into the open buffer (its
        serial is the reserved one, last + 1), then the line's head is a
        fence signal. The head's decision (`decide`: skip or park) reads
        `last` unlocked; `signal_after` then, under the flights lock, attaches
        to a pending flight of that serial, parks on the reserved serial (no
        shutdown requested), or completes; after a park it asks the fence
        for a registered CPU wait (`fence::awaited`) and commits for one.
  Q2    the submit thread on line 2, whose head waits for the fence: it
        passes when the fence holds the value or a pending flight carries
        the signal; with the signal parked it commits the open buffer.
  W     a guest thread: `SetEventOnCompletion` (registers under the fence's
        lock, then looks for a parked signal under the parked lock) and its
        wait. A request tries the native state without blocking (then
        commits), else sets the request and nudges the submit thread.
  GPU   runs committed flights in order; the completion worker takes the
        flights lock, then the fence lock for the flight's signals (always,
        as an over-approximation: some signal of a flight is common), sets
        the fence, retires the flight.
  Sh    a shutdown request: from then on commits are refused, and the
        parked signals complete under the flights lock (`release_parked_at_shutdown`);
        a refused commit completes them as well.
A commit (`commit_native`) needs the flights lock; it gives the buffer the
next serial and adopts every parked signal at or before it.

KeepC (W12-229, `VICTORY_METAL_ASYNC_CB_KEEP=1`): the open buffer is a
compute-lane buffer, and a texture upload U may be committed on the primary
queue while it is open (a side buffer). Every commit of the open buffer,
whoever makes it (the encoder's end, a waiter, line 1 after a park, line 2's
wait, the nudged submit thread), first waits on the CPU, holding the native
state but not the flights lock, until U has completed (`order_commit`). U
waits on the GPU only for compute work committed before it, so the completion
worker (which never takes the native state) retires it and the commit goes
on: no deadlock, every waiter's commit lands. The mutation `UploadWaitsOpen`
makes U wait for the open buffer's own work: a deadlock.

Properties:
  Ordering    the fence never holds the signal's value before W1 has run on
              the GPU (no early signal), shutdown aside (as before: an
              unattachable signal completes).
  ShutClean   once the shutdown release ran, nothing is parked.
  Q2Order     W2 is encoded after W1.
  WaiterLive  W's wait ends; Q2Live: Q2's wait passes; ParkedLive: a parked
              signal is adopted or released. Age off: no timer commits, so
              only the waiter-triggered flushes can release a parked signal.
  Deadlock    TLC's deadlock check: a state with no step is a deadlock
              unless every actor is done (`Done`).
The base must hold everything; every mutation must break a property (or
deadlock); the redundant ones (NoNudge, NoEndFlush) must hold.

usage: PYTHONDONTWRITEBYTECODE=1 TMPDIR=/work/tmp python3 check.py [--jar J] [--only LABEL] [--mutations]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---------------------------- MODULE CbCoalesce ----------------------------
EXTENDS Naturals, Sequences, FiniteSets
CONSTANTS Mut, Age, Shut, Q2On, WOn, KeepC

VARIABLES native, flk, wlk, open, last, flights, gpu, done, parked, fence,
          req, nudge, shut, sh, q1, q1serial, q1park, q1act, q2, order, enc,
          wt, wtry, registered, cw, completed

bufv == <<open, last, flights, parked, req, fence>>
lockv == <<native, flk, wlk>>
q1v == <<q1, q1serial, q1park, q1act>>
wv == <<wt, wtry, registered>>
cwv == <<cw, gpu, done, completed>>
misc == <<nudge, shut, sh, q2, order, enc>>
vars == <<bufv, lockv, q1v, wv, cwv, misc>>

Init == /\ native = "none" /\ flk = "none" /\ wlk = "none"
        /\ open = {} /\ last = 0 /\ flights = <<>> /\ gpu = 0 /\ done = {}
        /\ parked = 0 /\ fence = 0 /\ req = FALSE /\ nudge = FALSE
        /\ shut = FALSE /\ sh = "no"
        /\ q1 = "enc" /\ q1serial = 0 /\ q1park = FALSE /\ q1act = "none"
        /\ q2 = (IF Q2On THEN "wait" ELSE "done") /\ order = <<>> /\ enc = "idle"
        /\ wt = (IF WOn THEN "start" ELSE "done") /\ wtry = FALSE /\ registered = FALSE
        /\ cw = "idle" /\ completed = 0

\* KeepC: an upload committed while the buffer was open has not completed
\* (it is still in the completion FIFO).
UploadBehind == \E i \in 1..Len(flights) : "U" \in flights[i].work

\* commit_native of the open buffer: the flights lock; refused after a
\* shutdown request (its parked signals complete, under the fence lock).
\* KeepC: first, without the flights lock, the CPU wait for an upload
\* behind it (`order_commit`; a shutdown ends that wait).
Commit ==
  /\ open # {}
  /\ flk = "none"
  /\ KeepC /\ ~shut => ~UploadBehind
  /\ IF shut
     THEN /\ wlk = "none"
          /\ open' = {}
          /\ IF parked # 0 /\ Mut # "NoOrphanRelease"
             THEN fence' = 1 /\ parked' = 0
             ELSE UNCHANGED <<fence, parked>>
          /\ UNCHANGED <<last, flights, req>>
     ELSE LET s == last + 1
              ad == /\ parked # 0 /\ Mut # "NoAdopt"
                    /\ IF Mut = "AdoptStrict" THEN parked < s ELSE parked <= s
          IN /\ last' = s
             /\ flights' = Append(flights, [s |-> s, work |-> open, sig |-> ad, needs |-> {}])
             /\ parked' = IF ad THEN 0 ELSE parked
             /\ req' = IF ad THEN FALSE ELSE req
             /\ open' = {}
             /\ UNCHANGED fence

\* ---- the sync-mode encoder ----
EncTake == /\ enc = "idle" /\ native = "none" /\ native' = "enc" /\ enc' = "held"
           /\ UNCHANGED <<bufv, flk, wlk, q1v, wv, cwv, nudge, shut, sh, q2, order>>
EncWork ==
  /\ enc = "held"
  /\ \/ /\ shut /\ enc' = "end" /\ UNCHANGED <<bufv, order>>
     \/ /\ ~shut /\ (Mut # "NewBesides" \/ open = {})
        /\ open' = open \cup {"W0"} /\ order' = Append(order, "W0") /\ enc' = "end"
        /\ UNCHANGED <<last, flights, parked, req, fence>>
     \/ /\ ~shut /\ Mut = "NewBesides" /\ open # {} /\ flk = "none"
        \* a fresh buffer committed beside the open one takes its reserved serial
        /\ LET s == last + 1
               ad == parked # 0 /\ parked <= s
           IN /\ last' = s
              /\ flights' = Append(flights, [s |-> s, work |-> {"W0"}, sig |-> ad, needs |-> {}])
              /\ parked' = IF ad THEN 0 ELSE parked
              /\ req' = IF ad THEN FALSE ELSE req
        /\ order' = Append(order, "W0") /\ enc' = "end" /\ UNCHANGED <<open, fence>>
  /\ UNCHANGED <<lockv, q1v, wv, cwv, nudge, shut, sh, q2>>
EndWanted == req /\ parked # 0 /\ Mut \notin {"NoEndFlush", "NoNudgeNoEndFlush"}
EncEnd ==
  /\ enc = "end"
  /\ \/ /\ (EndWanted \/ Age) /\ Commit /\ native' = "none" /\ enc' = "done"
     \/ /\ ~(EndWanted /\ open # {}) /\ native' = "none" /\ enc' = "done" /\ UNCHANGED bufv
  /\ UNCHANGED <<flk, wlk, q1v, wv, cwv, nudge, shut, sh, q2, order>>

\* ---- line 1: W1, then a fence signal at its head ----
Q1Enc ==
  /\ q1 = "enc" /\ native = "none"
  /\ IF shut THEN UNCHANGED <<open, order, q1serial>>
     ELSE /\ open' = open \cup {"W1"} /\ order' = Append(order, "W1") /\ q1serial' = last + 1
  /\ q1' = "sig"
  /\ UNCHANGED <<last, flights, parked, req, fence, lockv, q1park, q1act, wv, cwv, nudge, shut, sh, q2, enc>>
Q1Sig ==
  /\ q1 = "sig" /\ q1park' = (q1serial > last) /\ q1' = "lock"
  /\ UNCHANGED <<bufv, lockv, q1serial, q1act, wv, cwv, misc>>
Q1Lock ==
  /\ q1 = "lock" /\ flk = "none" /\ flk' = "q1" /\ q1' = "sig2a"
  /\ UNCHANGED <<bufv, native, wlk, q1serial, q1park, q1act, wv, cwv, misc>>
Found == \E i \in 1..Len(flights) : flights[i].s = q1serial
Q1Sig2a ==
  /\ q1 = "sig2a"
  /\ q1act' = IF Mut = "ParkUnlocked" /\ q1park THEN "park"
              ELSE IF Found THEN "attach"
              ELSE IF /\ q1serial > last /\ Mut # "NoPark"
                      /\ (~shut \/ Mut = "ParkAfterShutdown") THEN "park"
              ELSE "complete"
  /\ q1' = "sig2b"
  /\ UNCHANGED <<bufv, lockv, q1serial, q1park, wv, cwv, misc>>
Q1Sig2b ==
  /\ q1 = "sig2b"
  /\ CASE q1act = "park" -> /\ parked' = q1serial /\ q1' = "aw" /\ UNCHANGED <<fence, flights>>
       [] q1act = "attach" ->
            /\ flights' = [i \in 1..Len(flights) |->
                             IF flights[i].s = q1serial THEN [flights[i] EXCEPT !.sig = TRUE] ELSE flights[i]]
            /\ q1' = "done" /\ UNCHANGED <<fence, parked>>
       [] q1act = "complete" -> /\ wlk = "none" /\ fence' = 1 /\ q1' = "done" /\ UNCHANGED <<flights, parked>>
  /\ flk' = "none"
  /\ UNCHANGED <<open, last, req, native, wlk, q1serial, q1park, q1act, wv, cwv, misc>>
\* After a park: a CPU wait registered on the fence commits the buffer now.
Q1Aw ==
  /\ q1 = "aw" /\ wlk = "none"
  /\ q1' = IF registered /\ Mut # "NoAwaitedCheck" THEN "awf" ELSE "done"
  /\ UNCHANGED <<bufv, lockv, q1serial, q1park, q1act, wv, cwv, misc>>
Q1Awf ==
  /\ q1 = "awf" /\ native = "none"
  /\ IF open # {} THEN Commit ELSE UNCHANGED bufv
  /\ q1' = "done"
  /\ UNCHANGED <<lockv, q1serial, q1park, q1act, wv, cwv, misc>>

\* ---- line 2: a wait for the fence at its head, then W2 ----
SigFlight == \E i \in 1..Len(flights) : flights[i].sig
Q2Wait ==
  /\ q2 = "wait"
  /\ \/ /\ (fence = 1 \/ SigFlight) /\ q2' = "enc" /\ UNCHANGED bufv
     \/ /\ fence = 0 /\ ~SigFlight /\ parked # 0 /\ Mut # "NoQueueWaiter"
        /\ native = "none" /\ Commit /\ UNCHANGED q2
  /\ UNCHANGED <<lockv, q1v, wv, cwv, nudge, shut, sh, order, enc>>
Q2Enc ==
  /\ q2 = "enc" /\ native = "none"
  /\ IF shut THEN UNCHANGED <<open, order>>
     ELSE open' = open \cup {"W2"} /\ order' = Append(order, "W2")
  /\ q2' = "done"
  /\ UNCHANGED <<last, flights, parked, req, fence, lockv, q1v, wv, cwv, nudge, shut, sh, enc>>

\* ---- the submit thread's turn after a nudge; the age timer ----
WorkerFlush ==
  /\ nudge /\ nudge' = FALSE
  /\ \/ /\ req /\ parked # 0 /\ native = "none" /\ Commit
     \/ /\ ~(req /\ parked # 0 /\ open # {}) /\ UNCHANGED bufv
  /\ UNCHANGED <<lockv, q1v, wv, cwv, shut, sh, q2, order, enc>>
AgeCommit ==
  /\ Age /\ native = "none" /\ Commit
  /\ UNCHANGED <<lockv, q1v, wv, cwv, misc>>

\* ---- KeepC: a texture upload committed while the compute buffer is open ----
\* It joins only compute work committed before it (`order_side_buffer`);
\* `UploadWaitsOpen`: also the open buffer's work.
UpCommit ==
  /\ KeepC /\ ~UploadBehind /\ "U" \notin done /\ open # {} /\ flk = "none" /\ ~shut
  /\ flights' = Append(flights, [s |-> 0, work |-> {"U"}, sig |-> FALSE,
                                needs |-> IF Mut = "UploadWaitsOpen" THEN open ELSE {}])
  /\ UNCHANGED <<open, last, parked, req, fence, lockv, q1v, wv, cwv, misc>>

\* ---- the GPU and the completion worker ----
GpuRun ==
  /\ gpu < Len(flights) /\ flights[gpu + 1].needs \subseteq done
  /\ gpu' = gpu + 1 /\ done' = done \cup flights[gpu + 1].work
  /\ UNCHANGED <<bufv, lockv, q1v, wv, cw, completed, misc>>
CwTake ==
  /\ cw = "idle" /\ Len(flights) > 0 /\ (gpu >= 1 \/ Mut = "EarlyComplete") /\ flk = "none"
  /\ flk' = "cw" /\ cw' = "sig"
  /\ UNCHANGED <<bufv, native, wlk, q1v, wv, gpu, done, completed, misc>>
CwDone ==
  /\ cw = "sig" /\ wlk = "none"
  /\ fence' = IF Head(flights).sig THEN 1 ELSE fence
  /\ flights' = Tail(flights) /\ gpu' = IF gpu > 0 THEN gpu - 1 ELSE 0
  /\ completed' = completed + 1 /\ flk' = "none" /\ cw' = "idle"
  /\ UNCHANGED <<open, last, parked, req, native, wlk, q1v, wv, done, misc>>

\* ---- the guest waiter ----
WStart ==
  /\ wt = "start"
  /\ IF fence = 1 THEN /\ wt' = "done" /\ UNCHANGED <<wlk, registered, req>>
     ELSE IF Mut = "BlockUnderW"
          THEN /\ wlk = "none" /\ wlk' = "wt" /\ registered' = TRUE
               /\ req' = (req \/ parked # 0) /\ wt' = "blk"
     ELSE IF Mut = "CheckBeforeRegister" THEN /\ wt' = "chk0" /\ UNCHANGED <<wlk, registered, req>>
     ELSE /\ wt' = "reg" /\ UNCHANGED <<wlk, registered, req>>
  /\ UNCHANGED <<open, last, flights, parked, fence, native, flk, q1v, wtry, cwv, misc>>
WReg ==
  /\ wt = "reg" /\ wlk = "none" /\ registered' = TRUE /\ wt' = "chk"
  /\ UNCHANGED <<bufv, lockv, q1v, wtry, cwv, misc>>
WChk ==
  /\ wt = "chk"
  /\ wt' = IF parked # 0 /\ Mut # "NoWaiterFlush" THEN "try" ELSE "wait"
  /\ UNCHANGED <<bufv, lockv, q1v, wtry, registered, cwv, misc>>
WChk0 ==
  /\ wt = "chk0" /\ wtry' = (parked # 0) /\ wt' = "reg2"
  /\ UNCHANGED <<bufv, lockv, q1v, registered, cwv, misc>>
WReg2 ==
  /\ wt = "reg2" /\ wlk = "none" /\ registered' = TRUE
  /\ wt' = IF wtry THEN "try" ELSE "wait"
  /\ UNCHANGED <<bufv, lockv, q1v, wtry, cwv, misc>>
WTry ==
  /\ wt = "try" /\ req' = TRUE
  /\ IF native = "none"
     THEN /\ native' = "waiter" /\ wt' = "cm" /\ UNCHANGED nudge
     ELSE /\ wt' = "wait" /\ UNCHANGED native
          /\ nudge' = (nudge \/ Mut \notin {"NoNudge", "NoNudgeNoEndFlush"})
  /\ UNCHANGED <<open, last, flights, parked, fence, flk, wlk, q1v, wtry, registered, cwv, shut, sh, q2, order, enc>>
WCm ==
  /\ wt = "cm"
  /\ IF open # {} THEN Commit ELSE UNCHANGED bufv
  /\ native' = "none" /\ wt' = "wait"
  /\ UNCHANGED <<flk, wlk, q1v, wtry, registered, cwv, misc>>
WBlk ==
  /\ wt = "blk" /\ native = "none" /\ native' = "waiter" /\ wt' = "blk2"
  /\ UNCHANGED <<bufv, flk, wlk, q1v, wtry, registered, cwv, misc>>
WBlk2 ==
  /\ wt = "blk2" /\ (IF open # {} THEN Commit ELSE UNCHANGED bufv)
  /\ native' = "none" /\ wlk' = "none" /\ wt' = "wait"
  /\ UNCHANGED <<flk, q1v, wtry, registered, cwv, misc>>
WWait ==
  /\ wt = "wait" /\ fence = 1 /\ wt' = "done"
  /\ UNCHANGED <<bufv, lockv, q1v, wtry, registered, cwv, misc>>

\* ---- shutdown ----
ShReq ==
  /\ Shut /\ sh = "no" /\ shut' = TRUE /\ sh' = "rel"
  /\ UNCHANGED <<bufv, lockv, q1v, wv, cwv, nudge, q2, order, enc>>
ShRel ==
  /\ sh = "rel" /\ (flk = "none" \/ Mut = "OrphanUnlocked") /\ wlk = "none"
  /\ IF parked # 0 /\ Mut # "NoOrphanRelease"
     THEN fence' = 1 /\ parked' = 0
     ELSE UNCHANGED <<fence, parked>>
  /\ sh' = "done"
  /\ UNCHANGED <<open, last, flights, req, lockv, q1v, wv, cwv, nudge, shut, q2, order, enc>>

Terminal == /\ q1 = "done" /\ q2 = "done" /\ enc = "done" /\ wt = "done" /\ cw = "idle"
            /\ flights = <<>> /\ ~nudge /\ native = "none" /\ flk = "none" /\ wlk = "none"
            /\ (~Shut \/ sh = "done") /\ (~Age \/ open = {})
Done == Terminal /\ UNCHANGED vars

Next == \/ EncTake \/ EncWork \/ EncEnd
         \/ Q1Enc \/ Q1Sig \/ Q1Lock \/ Q1Sig2a \/ Q1Sig2b \/ Q1Aw \/ Q1Awf
         \/ Q2Wait \/ Q2Enc \/ WorkerFlush \/ AgeCommit
         \/ GpuRun \/ CwTake \/ CwDone
         \/ WStart \/ WReg \/ WChk \/ WChk0 \/ WReg2 \/ WTry \/ WCm \/ WBlk \/ WBlk2 \/ WWait
         \/ ShReq \/ ShRel \/ Done \/ UpCommit

Fair == /\ WF_vars(EncTake) /\ WF_vars(EncWork) /\ WF_vars(EncEnd)
        /\ WF_vars(Q1Enc) /\ WF_vars(Q1Sig) /\ WF_vars(Q1Lock) /\ WF_vars(Q1Sig2a) /\ WF_vars(Q1Sig2b)
        /\ WF_vars(Q1Aw) /\ WF_vars(Q1Awf) /\ WF_vars(Q2Wait) /\ WF_vars(Q2Enc)
        /\ WF_vars(WorkerFlush) /\ WF_vars(AgeCommit) /\ WF_vars(GpuRun) /\ WF_vars(CwTake) /\ WF_vars(CwDone)
        /\ WF_vars(WStart) /\ WF_vars(WReg) /\ WF_vars(WChk) /\ WF_vars(WChk0) /\ WF_vars(WReg2)
        /\ WF_vars(WTry) /\ WF_vars(WCm) /\ WF_vars(WBlk) /\ WF_vars(WBlk2) /\ WF_vars(WWait)
        /\ WF_vars(ShReq) /\ WF_vars(ShRel)
Spec == Init /\ [][Next]_vars /\ Fair

Ordering == fence = 1 => ("W1" \in done \/ shut \/ q1serial = 0)
ShutClean == sh = "done" => parked = 0
Q2Order == (\E j \in 1..Len(order) : order[j] = "W2") => (\E i \in 1..Len(order) : order[i] = "W1")
WaiterLive == (wt = "wait") ~> (wt = "done")
Q2Live == (q2 = "wait") ~> (q2 # "wait")
ParkedLive == (parked # 0) ~> (parked = 0)
=============================================================================
"""

SAFETY = ["Ordering", "ShutClean", "Q2Order"]
ALL_LIVE = ["WaiterLive", "Q2Live", "ParkedLive"]


def consts(age=False, shut=False, q2=True, w=True, keep=False):
    b = lambda v: "TRUE" if v else "FALSE"
    return {"Age": b(age), "Shut": b(shut), "Q2On": b(q2), "WOn": b(w), "KeepC": b(keep)}


# (label, mutation, invariants, properties, expect violation, constants)
RUNS = [
    ("base", "base", SAFETY, ALL_LIVE, False, consts()),
    ("base-age", "base", SAFETY, ALL_LIVE, False, consts(age=True)),
    ("base-shut", "base", SAFETY, ALL_LIVE, False, consts(shut=True)),
    ("base-waiter-only", "base", SAFETY, ["WaiterLive", "ParkedLive"], False, consts(q2=False)),
    ("base-queue-only", "base", SAFETY, ["Q2Live", "ParkedLive"], False, consts(w=False)),
    # W12-229: the open buffer is a compute-lane buffer an upload may land behind.
    ("base-keepc", "base", SAFETY, ALL_LIVE, False, consts(keep=True)),
    ("base-keepc-age", "base", SAFETY, ALL_LIVE, False, consts(age=True, keep=True)),
    ("base-keepc-shut", "base", SAFETY, ALL_LIVE, False, consts(shut=True, keep=True)),
    ("base-keepc-waiter-only", "base", SAFETY, ["WaiterLive", "ParkedLive"], False, consts(q2=False, keep=True)),
    ("base-keepc-queue-only", "base", SAFETY, ["Q2Live", "ParkedLive"], False, consts(w=False, keep=True)),
    # Redundant guards: a waiter's request still lands without one of them.
    ("NoNudge", "NoNudge", SAFETY, ["WaiterLive"], False, consts(q2=False)),
    ("NoEndFlush", "NoEndFlush", SAFETY, ["WaiterLive"], False, consts(q2=False)),
    # Mutations: each must be killed.
    ("NoPark", "NoPark", SAFETY, [], True, consts()),
    ("ParkUnlocked", "ParkUnlocked", SAFETY, ["WaiterLive"], True, consts(age=True, q2=False)),
    ("NoAdopt", "NoAdopt", SAFETY, ["WaiterLive"], True, consts(q2=False)),
    ("AdoptStrict", "AdoptStrict", SAFETY, ["WaiterLive"], True, consts(q2=False)),
    ("NoWaiterFlush", "NoWaiterFlush", SAFETY, ["WaiterLive"], True, consts(q2=False)),
    ("CheckBeforeRegister", "CheckBeforeRegister", SAFETY, ["WaiterLive"], True, consts(q2=False)),
    ("NoAwaitedCheck", "NoAwaitedCheck", SAFETY, ["WaiterLive"], True, consts(q2=False)),
    ("NoNudgeNoEndFlush", "NoNudgeNoEndFlush", SAFETY, ["WaiterLive"], True, consts(q2=False)),
    ("NoQueueWaiter", "NoQueueWaiter", SAFETY, ["Q2Live"], True, consts(w=False)),
    ("BlockUnderW", "BlockUnderW", SAFETY, ["WaiterLive"], True, consts(age=True)),
    ("EarlyComplete", "EarlyComplete", SAFETY, [], True, consts()),
    ("NewBesides", "NewBesides", SAFETY, [], True, consts()),
    ("ParkAfterShutdown", "ParkAfterShutdown", SAFETY, ["WaiterLive"], True, consts(shut=True)),
    ("NoOrphanRelease", "NoOrphanRelease", SAFETY, ["WaiterLive"], True, consts(shut=True)),
    ("OrphanUnlocked", "OrphanUnlocked", SAFETY, ["WaiterLive"], True, consts(shut=True)),
    ("UploadWaitsOpen", "UploadWaitsOpen", SAFETY, ["WaiterLive"], True, consts(q2=False, keep=True)),
    ("NoWaiterFlushKeepC", "NoWaiterFlush", SAFETY, ["WaiterLive"], True, consts(q2=False, keep=True)),
]


def find_jar(arg):
    if arg:
        return arg
    if os.environ.get("TLA2TOOLS_JAR"):
        return os.environ["TLA2TOOLS_JAR"]
    home = pathlib.Path.home()
    for path in (home / "formal/tla2tools.jar", home / ".local/share/tla/tla2tools.jar"):
        if path.exists():
            return str(path)
    for root in (home / ".local/share/tla", pathlib.Path("/work/data"), home):
        for path in pathlib.Path(root).glob("**/tla2tools*.jar"):
            return str(path)
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def run(jar, work, label, mutation, invariants, properties, constants):
    cfg = work / f"{label}.cfg"
    body = "".join(f"{k} = {v}\n" for k, v in constants.items())
    cfg.write_text(f'CONSTANTS Mut = "{mutation}"\n{body}SPECIFICATION Spec\n'
                   + "".join(f"INVARIANT {inv}\n" for inv in invariants)
                   + "".join(f"PROPERTY {p}\n" for p in properties))
    states = work / f"states_{label}"
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4",
         "-metadir", str(states), "-config", str(cfg), "CbCoalesce.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    violated = "is violated" in text or "Deadlock reached" in text
    clean = "No error has been found" in text
    # TLC's final summary, not a `Progress(...)` line printed while it runs.
    distinct = next((line for line in reversed(text.splitlines())
                     if "distinct states found" in line and not line.startswith("Progress")), "")
    what = ""
    for line in text.splitlines():
        if "is violated" in line or "Deadlock reached" in line:
            what = line.strip().removeprefix("Error: ")
            break
    return violated, clean, distinct, what, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar")
    parser.add_argument("--only")
    # Bases and mutations always run; accepted for the common invocation.
    parser.add_argument("--mutations", action="store_true")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="cb-coalesce-v2-"))
    (work / "CbCoalesce.tla").write_text(SPEC)
    failed = False
    killed = 0
    for label, mutation, invariants, properties, expect_violation, constants in RUNS:
        if args.only and args.only != label:
            continue
        violated, clean, distinct, what, text = run(jar, work, label, mutation, invariants, properties, constants)
        ok = violated if expect_violation else (clean and not violated)
        verdict = ("KILLED" if violated else "SURVIVED") if expect_violation else ("PASS" if ok else "FAIL")
        killed += expect_violation and violated
        states = distinct.strip().split(" distinct")[0].split()[-1] if distinct else "?"
        print(f"{label:20} {verdict:8} states={states:>8} {what}")
        if not ok:
            failed = True
            print(text[-3000:])
    print(f"killed: {killed}; scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
