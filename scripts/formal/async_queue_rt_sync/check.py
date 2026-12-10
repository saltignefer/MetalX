#!/usr/bin/env python3
"""TLC model of native RT under VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1 (W12-169, W12-169b, W12-169c, W12-169d).

Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each. The asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text.

The model (metal_async_queue.rs, metal_rt_exec.rs, metal_rt_heap.rs):
- Two guest queues, direct (D) and compute (C), each a fixed script of ops:
  P (a dispatch writing the TLAS instance table), B (BLAS build), T (TLAS
  build: reads the instance table and the BLAS registry on the CPU), R (a
  rayQuery dispatch reading the TLAS), fence signals and waits. Scenarios:
  Split (B, T on D; P, R on C), BlasAsync (P, B on C; T on D), BlasMain (B on
  D; P, T, R on C), DirectP (P, B, T on D: an encoder split may commit the
  direct producer ahead of T, and it may still run at the read), Burst
  (four B in one run: the ring wraps onto the open buffer's own partition).
  RT ops always encode on the direct lane (Private::Rt); one from the
  compute queue is a fallback (depend_on_latest).
- One submit thread encodes. Direct-lane buffers may stay open; compute-lane
  buffers commit at the end of their packet. A buffer begins with a wait for
  the other lane's boundary (Joins::target, `Aggr` either way); a lane switch
  or an owed wait closes the open buffer (must_close); a signal forces the
  open buffer's commit and attaches to the queue's flight; the encoder may
  commit the open buffer at any idle point (an encoder-budget split).
- The GPU runs each lane's committed buffers in order, each after its wait
  (the other lane's finished boundary). A buffer holding P (or P0, the last
  frame's producer still in flight at start) leaves the table, while it
  runs, torn in one of four ways on either lane: a BLAS address ("torn"), a
  transform or mask ("tornT"), a pointer-array entry ("unread") or a BLAS
  address still zero ("zero", an inactive instance). Completion follows
  commit order across both lanes (`comp`).
- The RT ring: three partitions of one build each, the frame stalled in a
  full one behind an old compute flight (nondeterministic start); -1 in
  `last` is the open (unsealed) buffer. A BLAS first probes the vertex
  staging cursor (a zero-byte allocation) in the current partition.
- `Fault`: the GPU may stall, recover before a shutdown, and a shutdown may
  be requested. Every RT CPU wait is bounded (timeout, shutdown) and then
  gives up (`escaped`); one that gave up records the oldest buffer not
  complete (`stallAt`), and a later wait at or past it fails at once until
  it completes (known_stalled). The timeout and that record are separate
  steps: the GPU may complete the target in between, and then the wait
  counts as completed and records nothing. `spent` holds the buffers a wait spent a
  whole budget on while the GPU was stalled.

The fix: before T reads its instances, the run waits for the newest
committed buffer of either lane (settle_lanes); a wait that gave up reads
nothing and defers T; a full partition moves on to the next once that
partition's committed buffer completed (rescue), never onto the open
buffer's own; a zero-byte probe marks no partition used.

Properties (the first and third unless a bounded wait gave up):
  ZeroMissingBottom          no TLAS resolve misses a BLAS submitted before it
  NoTornInstanceRead         no TLAS takes a torn instance, ever (no
                             exemption after a wait gave up)
  NoDeferredBuild            no RT build dropped for want of scratch
  BlasBeforeTlasBeforeTrace  GPU order: B and P before T, T before R
  NoScratchReuseInFlight     a partition is taken only once its buffer
                             completed (the open buffer's -1 included)
  StallCostBounded           a stalled buffer spends at most one wait
                             budget
  NoSpuriousFastFail         a wait fails at once only behind a buffer
                             that has not completed, and a timed-out
                             wait records no buffer past its target
  NoPhantomDeferral          no build deferred onto a partition only a
                             probe marked
  NoDeadlock                 TLC's deadlock check (the end state stutters):
                             with `Fault`, no wait outlasts a stall
                             once shutdown is requested

`KeepC` (W12-229, `VICTORY_METAL_ASYNC_CB_KEEP=1` with
`VICTORY_METAL_CB_COALESCE_V2=1`): a compute-lane packet (P, R or X, a
dispatch ordered by nothing) goes into the one open slot and stays there
across compute packets while the lane owes no wait; a compute queue's signal
of open work parks on it (`sig` = -1) and is adopted by its commit. Its
commit is not the encoder's free choice: only a lane switch (a direct-lane op
or an RT op at the front, `must_close`), an owed wait, a waiter on a parked
signal, a direct queue's signal of work in it, or the end (a present). A wait
on a parked signal passes only once that commit made it a flight.
`BaseKeepCFree` lifts that restriction: the buffer may be committed at any
step (an age or reclaim flush, the start close before an upload), and every
invariant must still hold.
`KeepMix` (C: X, WaitG, X; D: P, B, SigG, T) puts direct work right behind
an open compute buffer.
`KeepUpload` (C: X, Y; E2, `VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE=1`): a
boundary's slot writes may commit one texture upload between the compute
packets, a primary-queue buffer that waits for the compute lane's committed
boundary; compute buffers begun after it wait for it (wait_uploads). With
KeepC the open compute buffer commits first. `UploadOrder`: the upload runs
after compute work encoded before it and before compute work encoded after
it; `NoUploadCommitWait`: no compute commit waits on the CPU for an upload
committed after its buffer began (`upload_commit_waits = 0`).

The base must pass every scenario, `Aggr` and `Fault` off and on; each
mutation must be killed in at least one. `GpuOnly` takes the CPU settle out
(T reads at once) to check the lanes' GPU order (Joins) on its own: the
settle waits for every committed buffer, so it would hide a missing GPU
wait. `BaseGpuOnly` must keep that order; the GPU-order mutations run
against it.

Usage: check.py [--jar tla2tools.jar] [--only NAME] [--mutations]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---- MODULE AsyncQueueRtSync ----
EXTENDS Naturals, Integers, Sequences, FiniteSets, TLC
CONSTANTS Mut, Scn, Aggr, Fault, GpuOnly, KeepC

Lanes == {"D", "C"}
Other(l) == IF l = "D" THEN "C" ELSE "D"
Script(q) ==
    CASE Scn = "Split" -> IF q = "C" THEN <<"P", "SigF", "WaitG", "R">> ELSE <<"B", "WaitF", "T", "SigG">>
      [] Scn = "BlasAsync" -> IF q = "C" THEN <<"P", "B", "SigF", "WaitG", "R">> ELSE <<"WaitF", "T", "SigG">>
      [] Scn = "BlasMain" -> IF q = "C" THEN <<"WaitF", "P", "T", "R">> ELSE <<"B", "SigF">>
      [] Scn = "DirectP" -> IF q = "C" THEN <<>> ELSE <<"P", "B", "T">>
      [] Scn = "Burst" -> IF q = "C" THEN <<>> ELSE <<"B", "B", "B", "B">>
      [] Scn = "KeepMix" -> IF q = "C" THEN <<"X", "WaitG", "X">> ELSE <<"P", "B", "SigG", "T">>
      [] Scn = "KeepUpload" -> IF q = "C" THEN <<"X", "Y">> ELSE <<>>
CompOps == {"P", "R", "X", "Y"}
SigOf(o) == IF o \in {"SigF", "WaitF"} THEN "F" ELSE "G"
NoBuf == [lane |-> "none", ops |-> <<>>, w |-> 0]
Idle == [st |-> "idle", op |-> "-", q |-> "-", n |-> 0]
Max(a, b) == IF a > b THEN a ELSE b
SetMax(S) == IF S = {} THEN 0 ELSE CHOOSE x \in S : \A y \in S : y <= x
Range(s) == {s[i] : i \in 1..Len(s)}
Parts == 0..2
\* E2: the boundary upload (KeepUpload): not yet, or committed as the
\* direct-lane buffer `b`, after the compute ops `pre` were encoded; `after`:
\* committed after the open compute buffer began; `cw`: a compute commit
\* waited for it on the CPU (order_commit); `bad`: an order it needs broken.
NoUp == [st |-> "none", b |-> 0, pre |-> {}, after |-> FALSE, cw |-> FALSE, bad |-> FALSE]

VARIABLES bufs, open, gdone, grun, done, enc, comp, table, reg, missing, dropped,
          bad, reuseBad, owed, latest, sig, pc, lastSer, cpu, cur, used, last,
          tornUsed, escaped, stalled, shut, stallAt, spent, respent, probeOnly, phantomBad, spurious, up
vars == <<bufs, open, gdone, grun, done, enc, comp, table, reg, missing, dropped,
          bad, reuseBad, owed, latest, sig, pc, lastSer, cpu, cur, used, last,
          tornUsed, escaped, stalled, shut, stallAt, spent, respent, probeOnly, phantomBad, spurious, up>>
rd == <<tornUsed, escaped, stalled, shut, stallAt, spent, respent, probeOnly, phantomBad, spurious>>

Front(q) == IF pc[q] <= Len(Script(q)) THEN Script(q)[pc[q]] ELSE "end"

Cnt(l) == Cardinality({i \in 1..Len(bufs) : bufs[i].lane = l})

\* Joins::target with `latest` as given. Every value is a committed
\* boundary, but for the mutation that waits one ahead.
TargetW(l, lat) ==
    IF l = "D"
    THEN IF Mut = "MutDirectWaitsAhead" /\ lat["D"] THEN Cnt("C") + 1
         ELSE Max(owed["D"], IF lat["D"] THEN Cnt("C") ELSE 0)
    ELSE IF Mut = "MutTraceNoWait" THEN 0
         ELSE IF Aggr THEN Max(owed["C"], IF lat["C"] THEN Cnt("D") ELSE 0)
         ELSE Cnt("D")

Init ==
    \E hasOld \in BOOLEAN, u \in {0, 1}, l1 \in {0, 1}, l2 \in {0, 1} :
        /\ hasOld \/ (u = 0 /\ l1 = 0 /\ l2 = 0)
        /\ bufs = IF hasOld THEN <<[lane |-> "C", ops |-> <<"P0">>, w |-> 0, b |-> 1]>> ELSE <<>>
        /\ cur = 0 /\ used = u
        /\ last = [p \in Parts |-> CASE p = 0 -> u [] p = 1 -> l1 [] p = 2 -> l2]
        /\ open = NoBuf
        /\ gdone = [l \in Lanes |-> 0] /\ grun = [l \in Lanes |-> FALSE]
        /\ done = {} /\ enc = {} /\ comp = 0 /\ table = "ok" /\ reg = {}
        /\ missing = FALSE /\ dropped = FALSE /\ bad = FALSE /\ reuseBad = FALSE
        /\ owed = [l \in Lanes |-> 0] /\ latest = [l \in Lanes |-> FALSE]
        /\ sig = [x \in {"F", "G"} |-> 0] /\ pc = [q \in Lanes |-> 1]
        /\ lastSer = [q \in Lanes |-> 0] /\ cpu = Idle
        /\ tornUsed = FALSE /\ escaped = FALSE /\ stalled = FALSE /\ shut = FALSE
        /\ stallAt = 0 /\ spent = {} /\ respent = FALSE /\ probeOnly = [p \in Parts |-> FALSE]
        /\ phantomBad = FALSE /\ spurious = FALSE /\ up = NoUp

\* A bounded CPU wait may give up: the GPU stalled (timeout) or shutdown.
Escape == Mut # "MutUnboundedWait" /\ (stalled \/ shut)

\* known_stalled: a wait for t at or past the buffer an earlier wait gave
\* up on fails at once while that buffer has not completed.
FastFail(t) ==
    /\ Mut # "MutNoStallMemo" /\ stallAt > 0 /\ t >= stallAt
    /\ comp < stallAt \/ Mut = "MutStallMemoSticky"

\* wait_bounded for t (not complete) gives up at once behind a known stall.
FailFast(t) ==
    /\ FastFail(t)
    /\ escaped' = TRUE
    /\ spurious' = (spurious \/ comp >= stallAt)
    /\ UNCHANGED <<spent, respent, stallAt>>

\* wait_submission_bounded for t ran out: a whole budget on a stalled GPU, or
\* a shutdown. wait_bounded rereads COMPLETED in a later step (StallRecord),
\* so the GPU may complete t in between.
TimeOut(t) ==
    /\ ~FastFail(t) /\ Escape
    /\ IF stalled /\ ~shut
       THEN /\ spent' = spent \cup {comp + 1}
            /\ respent' = (respent \/ comp + 1 \in spent)
       ELSE UNCHANGED <<spent, respent>>
    /\ UNCHANGED <<escaped, stallAt, spurious>>

\* ---- The submit thread ----

\* An RT op begins: the fallback joins, then the open buffer of its lane if
\* it covers the wait (else the open buffer must close first).
BeginRt(q) ==
    /\ cpu = Idle /\ Front(q) \in {"B", "T"}
    /\ LET o == Front(q)
           fb == q = "C"
           lat == [latest EXCEPT !["D"] = @ \/ (fb /\ Mut # "MutNoFallbackJoin"),
                                 !["C"] = @ \/ (fb /\ Aggr)]
           tgt == TargetW("D", lat)
       IN /\ open = NoBuf \/ (open.lane = "D" /\ tgt <= open.w) \/ (open.lane = "C" /\ Mut = "MutKeepNoLaneClose")
          /\ latest' = [lat EXCEPT !["D"] = FALSE]
          /\ open' = IF open = NoBuf THEN [lane |-> "D", ops |-> <<>>, w |-> tgt] ELSE open
          /\ cpu' = [st |-> IF o = "T" THEN "lanes" ELSE "probe", op |-> o, q |-> q, n |-> 0]
    /\ UNCHANGED <<bufs, gdone, grun, done, enc, comp, table, reg, missing, dropped, bad, reuseBad,
                   owed, sig, pc, lastSer, cur, used, last>> /\ UNCHANGED rd

\* A direct-queue producer: encoded into the open direct buffer.
EncodeDirectP ==
    /\ cpu = Idle /\ Front("D") = "P"
    /\ LET tgt == TargetW("D", latest)
       IN /\ open = NoBuf \/ (open.lane = "D" /\ tgt <= open.w) \/ (open.lane = "C" /\ Mut = "MutKeepNoLaneClose")
          /\ open' = IF open = NoBuf THEN [lane |-> "D", ops |-> <<"P">>, w |-> tgt]
                     ELSE [open EXCEPT !.ops = Append(@, "P")]
    /\ latest' = [latest EXCEPT !["D"] = FALSE]
    /\ enc' = enc \cup {"P"}
    /\ pc' = [pc EXCEPT !["D"] = @ + 1]
    /\ lastSer' = [lastSer EXCEPT !["D"] = -1]
    /\ UNCHANGED <<bufs, gdone, grun, done, comp, table, reg, missing, dropped, bad, reuseBad,
                   owed, sig, cpu, cur, used, last>> /\ UNCHANGED rd

NewestC == SetMax({i \in 1..Len(bufs) : bufs[i].lane = "C"})

\* No scratch, or no settled read: the build is deferred (a BLAS then names
\* nothing: missing).
Defer ==
    /\ dropped' = (dropped \/ cpu.op = "T")
    /\ pc' = [pc EXCEPT ![cpu.q] = @ + 1]
    /\ lastSer' = [lastSer EXCEPT ![cpu.q] = -1]
    /\ cpu' = Idle
    /\ UNCHANGED <<open, enc, reg, reuseBad, cur, used, last, probeOnly>>

\* The op continues in state st with nothing encoded.
Go(st) ==
    /\ cpu' = [cpu EXCEPT !.st = st]
    /\ UNCHANGED <<dropped, pc, lastSer, open, enc, reg, reuseBad, cur, used, last, probeOnly>>

SettleT == IF Mut = "MutSettleComputeOnly" THEN NewestC ELSE Len(bufs)

\* After a settle that gave up: T is deferred unread.
SettleFailed == IF Mut = "MutTimeoutReads" THEN Go("resolve") ELSE Defer

\* GuestMemory::settle_lanes, the run's first instance read: the newest
\* committed buffer of either lane completed (never the open one). Gave up
\* (SettleOutcome::TimedOut): T is deferred unread. The old bugs: waiting
\* for the compute lane only (`MutSettleComputeOnly`), reading after the
\* wait gave up (`MutTimeoutReads`).
SettleLanes ==
    /\ cpu.st = "lanes"
    /\ LET t == SettleT IN
       \/ /\ comp >= t \/ Mut = "MutNoSettle" \/ GpuOnly
          /\ Mut = "MutSettleOpen" => open = NoBuf
          /\ Go("resolve")
          /\ UNCHANGED <<escaped, stallAt, spent, respent, spurious>>
       \/ /\ comp < t /\ Mut # "MutNoSettle" /\ ~GpuOnly
          /\ \/ FailFast(t) /\ SettleFailed
             \/ TimeOut(t) /\ Go("recL")
    /\ UNCHANGED <<bufs, gdone, grun, done, comp, table, missing, bad,
                   owed, latest, sig, tornUsed, stalled, shut, phantomBad>>

\* T reads its instances on the CPU and takes what it read.
Resolve ==
    /\ cpu.st = "resolve"
    /\ missing' = (missing \/ "b" \notin reg)
    /\ tornUsed' = (tornUsed \/ table # "ok")
    /\ cpu' = [cpu EXCEPT !.st = "alloc"]
    /\ UNCHANGED <<bufs, open, gdone, grun, done, enc, comp, table, reg, dropped, bad, reuseBad,
                   owed, latest, sig, pc, lastSer, cur, used, last,
                   escaped, stalled, shut, stallAt, spent, respent, probeOnly, phantomBad, spurious>>

\* A BLAS's vertex staging probes the cursor (alloc(0, ..)). The old bug
\* (`MutProbeStamps`): the probe marked the partition used by the open
\* buffer even when the real allocation then moved on.
Probe ==
    /\ cpu.st = "probe"
    /\ IF Mut = "MutProbeStamps" /\ used # 0
       THEN /\ last' = [last EXCEPT ![cur] = -1]
            /\ probeOnly' = [probeOnly EXCEPT ![cur] = @ \/ last[cur] # -1]
       ELSE UNCHANGED <<last, probeOnly>>
    /\ cpu' = [cpu EXCEPT !.st = "alloc"]
    /\ UNCHANGED <<bufs, open, gdone, grun, done, enc, comp, table, reg, missing, dropped, bad, reuseBad,
                   owed, latest, sig, pc, lastSer, cur, used,
                   tornUsed, escaped, stalled, shut, stallAt, spent, respent, phantomBad, spurious>>

\* The op is encoded into the open buffer from partition p (-1: unsealed).
Place(p) ==
    /\ reuseBad' = (reuseBad \/ last[p] = -1 \/ (last[p] > 0 /\ last[p] > comp))
    /\ last' = [last EXCEPT ![p] = -1]
    /\ probeOnly' = [probeOnly EXCEPT ![p] = FALSE]
    /\ cur' = p /\ used' = 1
    /\ open' = [open EXCEPT !.ops = Append(@, cpu.op)]
    /\ enc' = enc \cup {cpu.op}
    /\ reg' = IF cpu.op = "B" THEN reg \cup {"b"} ELSE reg
    /\ pc' = [pc EXCEPT ![cpu.q] = @ + 1]
    /\ lastSer' = [lastSer EXCEPT ![cpu.q] = -1]
    /\ cpu' = Idle
    /\ UNCHANGED dropped

Alloc ==
    /\ cpu.st = "alloc"
    /\ LET n == (cur + 1) % 3 IN
       IF used = 0 THEN Place(cur) /\ UNCHANGED phantomBad
       ELSE IF Mut = "MutNoRescue" THEN Defer /\ UNCHANGED phantomBad
       ELSE CASE last[n] = 0 -> Place(n) /\ UNCHANGED phantomBad
              [] last[n] = -1 -> IF Mut = "MutRescueOpenPartition" THEN Place(n) /\ UNCHANGED phantomBad
                                 ELSE Defer /\ phantomBad' = (phantomBad \/ probeOnly[n])
              [] last[n] <= comp \/ Mut = "MutRescueIgnoresLastUse" -> Place(n) /\ UNCHANGED phantomBad
              [] OTHER -> cpu' = [cpu EXCEPT !.st = "ring", !.n = n]
                          /\ UNCHANGED <<open, enc, reg, reuseBad, dropped, pc, lastSer, cur, used, last,
                                         probeOnly, phantomBad>>
    /\ UNCHANGED <<bufs, gdone, grun, done, comp, table, missing, bad, owed, latest, sig,
                   tornUsed, escaped, stalled, shut, stallAt, spent, respent, spurious>>

\* FrameRing::rescue's bounded CPU wait for the next partition's committed buffer.
RingWait ==
    /\ cpu.st = "ring"
    /\ LET t == last[cpu.n] IN
       \/ comp >= t /\ Place(cpu.n) /\ UNCHANGED <<escaped, stallAt, spent, respent, spurious>>
       \/ /\ comp < t
          /\ \/ FailFast(t) /\ Defer
             \/ TimeOut(t) /\ Go("recR")
    /\ UNCHANGED <<bufs, gdone, grun, done, comp, table, missing, bad, owed, latest, sig,
                   tornUsed, stalled, shut, phantomBad>>

\* wait_bounded after a timeout rereads COMPLETED (stall_mark): t completed
\* since is a completed wait; else the oldest buffer not complete, at most
\* t, is recorded. A record past t would make a later wait for a healthy
\* buffer no wait gave up on fail at once (spurious). The old bug
\* (`MutStallReread`): comp + 1 was stored whatever comp had become.
StallRecord ==
    /\ cpu.st \in {"recL", "recR"}
    /\ LET t == IF cpu.st = "recL" THEN SettleT ELSE last[cpu.n] IN
       IF comp >= t /\ Mut # "MutStallReread"
       THEN /\ UNCHANGED <<escaped, stallAt, spurious>>
            /\ IF cpu.st = "recL" THEN Go("resolve") ELSE Place(cpu.n)
       ELSE /\ escaped' = TRUE
            /\ stallAt' = comp + 1
            /\ spurious' = (spurious \/ comp + 1 > t)
            /\ IF cpu.st = "recL" THEN SettleFailed ELSE Defer
    /\ UNCHANGED <<bufs, gdone, grun, done, comp, table, missing, bad, owed, latest, sig,
                   tornUsed, stalled, shut, spent, respent, phantomBad>>

\* A compute-lane buffer's wait at its start: the lane's join target and
\* the newest committed upload (wait_uploads).
TargetC == Max(TargetW("C", latest), up.b)

\* A compute-lane packet: begun, encoded and committed.
EncodeCompute ==
    /\ ~KeepC
    /\ cpu = Idle /\ open = NoBuf /\ Front("C") \in CompOps
    /\ LET o == Front("C") IN
       /\ bufs' = Append(bufs, [lane |-> "C", ops |-> <<o>>, w |-> TargetC, b |-> Cnt("C") + 1])
       /\ enc' = enc \cup {o}
    /\ lastSer' = [lastSer EXCEPT !["C"] = Len(bufs) + 1]
    /\ latest' = [latest EXCEPT !["C"] = FALSE]
    /\ pc' = [pc EXCEPT !["C"] = @ + 1]
    /\ UNCHANGED <<open, gdone, grun, done, comp, table, reg, missing, dropped, bad, reuseBad,
                   owed, sig, cpu, cur, used, last>> /\ UNCHANGED rd

\* KeepC: a compute-lane packet goes into the open compute buffer, begun
\* with the lane's wait if none is open; an open buffer of the other lane
\* or an owed wait closes first (CommitOpen).
KeepCompute ==
    /\ KeepC
    /\ cpu = Idle /\ Front("C") \in CompOps
    /\ LET o == Front("C")
           tgt == TargetC
       IN /\ open = NoBuf \/ (open.lane = "C" /\ tgt <= open.w)
          /\ open' = IF open = NoBuf THEN [lane |-> "C", ops |-> <<o>>, w |-> tgt]
                     ELSE [open EXCEPT !.ops = Append(@, o)]
          /\ enc' = enc \cup {o}
    /\ lastSer' = [lastSer EXCEPT !["C"] = -1]
    /\ latest' = [latest EXCEPT !["C"] = FALSE]
    /\ pc' = [pc EXCEPT !["C"] = @ + 1]
    /\ UNCHANGED <<bufs, gdone, grun, done, comp, table, reg, missing, dropped, bad, reuseBad,
                   owed, sig, cpu, cur, used, last>> /\ UNCHANGED rd

RtFront(q) == Front(q) \in {"B", "T"}
DirectFront == RtFront("D") \/ RtFront("C") \/ Front("D") = "P"

\* KeepC: why an open compute buffer may be committed. A lane switch
\* (must_close), an owed wait or an upload behind it at the next compute
\* packet (Joins::owes, uploads_behind), a
\* waiter on a signal parked on it (CB_COALESCE_V2), a direct queue's signal
\* of work in it (a forced commit), the end (a present).
KeepCloses ==
    \/ DirectFront /\ Mut # "MutKeepNoLaneClose"
    \/ Front("C") \in CompOps /\ TargetC > open.w
    \/ \E q \in Lanes : Front(q) \in {"WaitF", "WaitG"} /\ sig[SigOf(Front(q))] = -1
                       /\ Mut # "MutKeepNoWaiterCommit"
    \/ Front("D") \in {"SigF", "SigG"} /\ lastSer["D"] = -1
    \/ \A q \in Lanes : pc[q] > Len(Script(q))

\* The open (direct-lane) buffer is committed: a lane switch, an owed wait,
\* a signal's forced flush, or the encoder's own choice (a budget split).
\* RT ranges and queues' flights taken unsealed get its serial;
\* `aggressive`: rt_build.
CommitOpen ==
    /\ cpu = Idle /\ open # NoBuf
    /\ KeepC /\ open.lane = "C" /\ Mut # "KeepFree" => KeepCloses
    \* order_commit: an upload committed after the buffer began completes
    \* first, a CPU wait (given up at a shutdown).
    /\ open.lane = "C" /\ up.after => (gdone["D"] >= up.b \/ shut)
    /\ up' = IF open.lane = "C" /\ up.after THEN [up EXCEPT !.after = FALSE, !.cw = TRUE] ELSE up
    /\ LET s == Len(bufs) + 1
           b == Cnt(open.lane) + 1
       IN /\ bufs' = Append(bufs, [lane |-> open.lane, ops |-> open.ops, w |-> open.w, b |-> b])
          /\ last' = [p \in Parts |-> IF last[p] = -1 THEN s ELSE last[p]]
          /\ lastSer' = [q \in Lanes |-> IF lastSer[q] = -1 THEN s ELSE lastSer[q]]
          /\ owed' = IF Aggr /\ Range(open.ops) \cap {"B", "T"} # {}
                     THEN [owed EXCEPT !["C"] = Max(@, b)] ELSE owed
          \* Parked signals: the commit adopts them (cb_coalesce::adopt).
          /\ sig' = [x \in {"F", "G"} |-> IF sig[x] = -1 THEN s ELSE sig[x]]
    /\ open' = NoBuf
    /\ probeOnly' = [p \in Parts |-> FALSE]
    /\ UNCHANGED <<gdone, grun, done, enc, comp, table, reg, missing, dropped, bad, reuseBad,
                   latest, pc, cpu, cur, used,
                   tornUsed, escaped, stalled, shut, stallAt, spent, respent, phantomBad, spurious>>

\* KeepC: a compute queue's signal of work in the open buffer parks there (-1).
Signal(q) ==
    /\ cpu = Idle /\ Front(q) \in {"SigF", "SigG"}
    /\ lastSer[q] > 0 \/ (KeepC /\ q = "C" /\ lastSer[q] = -1)
    /\ sig' = [sig EXCEPT ![SigOf(Front(q))] = lastSer[q]]
    /\ pc' = [pc EXCEPT ![q] = @ + 1]
    /\ UNCHANGED <<bufs, open, gdone, grun, done, enc, comp, table, reg, missing, dropped, bad,
                   reuseBad, owed, latest, lastSer, cpu, cur, used, last>> /\ UNCHANGED rd

\* A fence wait passed on the GPU: depend_on_flight (the other lane's newest
\* flight up to the signal's, `attached`'s alias included).
\* `MutKeepStaleAlias`: a wait on a parked signal passes uncommitted, on the
\* alias `attached` gave it (the lane's newest committed flight).
Wait(q) ==
    /\ cpu = Idle /\ Front(q) \in {"WaitF", "WaitG"}
    /\ sig[SigOf(Front(q))] > 0 \/ (sig[SigOf(Front(q))] = -1 /\ Mut = "MutKeepStaleAlias")
    /\ LET s == IF sig[SigOf(Front(q))] = -1 THEN Len(bufs) ELSE sig[SigOf(Front(q))]
           bnd == SetMax({bufs[i].b : i \in {j \in 1..s : bufs[j].lane = Other(q)}})
       IN owed' = IF Mut = "MutNoCrossWait" /\ q = "D" THEN owed ELSE [owed EXCEPT ![q] = Max(@, bnd)]
    /\ pc' = [pc EXCEPT ![q] = @ + 1]
    /\ UNCHANGED <<bufs, open, gdone, grun, done, enc, comp, table, reg, missing, dropped, bad,
                   reuseBad, latest, sig, lastSer, cpu, cur, used, last>> /\ UNCHANGED rd

\* E2 (KeepUpload, once): the boundary's slot writes commit a texture
\* upload, a primary-queue side buffer that waits for the compute lane's
\* committed boundary (wait_async_lane). With KeepC the open compute buffer
\* commits first (close_lent_for_upload, before side_buffer_order).
\* `MutKeepUploadNoClose`: it stays open and closes at the lane check, behind
\* the upload (the old path). `MutKeepUploadCloseAfter`: it commits only
\* after the upload read the compute boundary.
Upload ==
    /\ Scn = "KeepUpload" /\ cpu = Idle /\ up.st = "none"
    /\ LET close == KeepC /\ open.lane = "C" /\ Mut # "MutKeepUploadNoClose"
           s == Len(bufs) + 1
           cb == [lane |-> "C", ops |-> open.ops, w |-> open.w, b |-> Cnt("C") + 1]
           wU == IF close /\ Mut # "MutKeepUploadCloseAfter" THEN cb.b ELSE Cnt("C")
           ub == Cnt("D") + 1
       IN /\ bufs' = Append(IF close THEN Append(bufs, cb) ELSE bufs, [lane |-> "D", ops |-> <<"U">>, w |-> wU, b |-> ub])
          /\ open' = IF close THEN NoBuf ELSE open
          /\ last' = IF close THEN [p \in Parts |-> IF last[p] = -1 THEN s ELSE last[p]] ELSE last
          /\ lastSer' = IF close THEN [q \in Lanes |-> IF lastSer[q] = -1 THEN s ELSE lastSer[q]] ELSE lastSer
          /\ sig' = IF close THEN [x \in {"F", "G"} |-> IF sig[x] = -1 THEN s ELSE sig[x]] ELSE sig
          /\ up' = [up EXCEPT !.st = "done", !.b = ub, !.pre = enc \cap CompOps, !.after = (open.lane = "C" /\ ~close)]
    /\ UNCHANGED <<gdone, grun, done, enc, comp, table, reg, missing, dropped, bad, reuseBad,
                   owed, latest, pc, cpu, cur, used>> /\ UNCHANGED rd

\* ---- The GPU and the completion worker ----

Next(l) == {i \in 1..Len(bufs) : bufs[i].lane = l /\ bufs[i].b = gdone[l] + 1}
Writes(ops) == Range(ops) \cap {"P", "P0"} # {}
Tears == {"torn", "tornT", "unread", "zero"}
Before(ops, k, o) == o \in done \/ \E j \in 1..(k - 1) : ops[j] = o
OrderOK(ops) ==
    \A k \in 1..Len(ops) :
        /\ ops[k] = "T" => (("B" \in enc => Before(ops, k, "B")) /\ Before(ops, k, "P"))
        /\ ops[k] = "R" => ("T" \in enc => Before(ops, k, "T"))

\* The upload runs after the compute ops encoded before it, and compute
\* ops encoded after it run after it.
UpOrderOK(l, ops) ==
    /\ "U" \in Range(ops) => up.pre \subseteq done
    /\ l = "C" /\ up.st = "done" /\ Range(ops) \cap (CompOps \ up.pre) # {} => "U" \in done

Start(l) ==
    /\ ~stalled /\ ~grun[l]
    /\ \E i \in Next(l), tear \in Tears :
        /\ bufs[i].w <= gdone[Other(l)]
        /\ grun' = [grun EXCEPT ![l] = TRUE]
        /\ table' = IF Writes(bufs[i].ops) THEN tear ELSE table
        /\ bad' = (bad \/ ~OrderOK(bufs[i].ops))
        /\ up' = [up EXCEPT !.bad = @ \/ ~UpOrderOK(l, bufs[i].ops)]
    /\ UNCHANGED <<bufs, open, gdone, done, enc, comp, reg, missing, dropped, reuseBad, owed,
                   latest, sig, pc, lastSer, cpu, cur, used, last>> /\ UNCHANGED rd

Finish(l) ==
    /\ ~stalled /\ grun[l]
    /\ \E i \in Next(l) :
        /\ done' = done \cup Range(bufs[i].ops)
        /\ table' = IF Writes(bufs[i].ops) THEN "ok" ELSE table
    /\ gdone' = [gdone EXCEPT ![l] = @ + 1]
    /\ grun' = [grun EXCEPT ![l] = FALSE]
    /\ UNCHANGED <<bufs, open, enc, comp, reg, missing, dropped, bad, reuseBad, owed, latest,
                   sig, pc, lastSer, cpu, cur, used, last>> /\ UNCHANGED rd

Complete ==
    /\ comp < Len(bufs)
    /\ gdone[bufs[comp + 1].lane] >= bufs[comp + 1].b
    /\ comp' = comp + 1
    /\ UNCHANGED <<bufs, open, gdone, grun, done, enc, table, reg, missing, dropped, bad, reuseBad,
                   owed, latest, sig, pc, lastSer, cpu, cur, used, last>> /\ UNCHANGED rd

\* `Fault`: the GPU stops; it may come back before a shutdown; a shutdown
\* is requested.
Stall ==
    /\ Fault /\ ~stalled /\ stalled' = TRUE
    /\ UNCHANGED <<bufs, open, gdone, grun, done, enc, comp, table, reg, missing, dropped, bad,
                   reuseBad, owed, latest, sig, pc, lastSer, cpu, cur, used, last,
                   tornUsed, escaped, shut, stallAt, spent, respent, probeOnly, phantomBad, spurious>>

Unstall ==
    /\ Fault /\ stalled /\ ~shut /\ stalled' = FALSE
    /\ UNCHANGED <<bufs, open, gdone, grun, done, enc, comp, table, reg, missing, dropped, bad,
                   reuseBad, owed, latest, sig, pc, lastSer, cpu, cur, used, last,
                   tornUsed, escaped, shut, stallAt, spent, respent, probeOnly, phantomBad, spurious>>

Shutdown ==
    /\ Fault /\ ~shut /\ shut' = TRUE
    /\ UNCHANGED <<bufs, open, gdone, grun, done, enc, comp, table, reg, missing, dropped, bad,
                   reuseBad, owed, latest, sig, pc, lastSer, cpu, cur, used, last,
                   tornUsed, escaped, stalled, stallAt, spent, respent, probeOnly, phantomBad, spurious>>

Finished ==
    /\ cpu = Idle
    /\ \/ shut
       \/ open = NoBuf /\ comp = Len(bufs) /\ \A q \in Lanes : pc[q] > Len(Script(q))
    /\ UNCHANGED vars

Step ==
    \/ /\ \/ \E q \in Lanes : BeginRt(q) \/ Signal(q) \/ Wait(q)
          \/ EncodeDirectP \/ SettleLanes \/ Resolve \/ Probe \/ Alloc \/ RingWait \/ StallRecord \/ EncodeCompute \/ KeepCompute
          \/ \E l \in Lanes : Finish(l)
          \/ Complete \/ Stall \/ Unstall \/ Shutdown
       /\ UNCHANGED up
    \/ CommitOpen \/ Upload
    \/ \E l \in Lanes : Start(l)
    \/ Finished

Spec == Init /\ [][Step]_vars

ZeroMissingBottom == escaped \/ ~missing
NoTornInstanceRead == ~tornUsed
NoDeferredBuild == escaped \/ ~dropped
BlasBeforeTlasBeforeTrace == ~bad
NoScratchReuseInFlight == ~reuseBad
StallCostBounded == ~respent
NoSpuriousFastFail == ~spurious
NoPhantomDeferral == ~phantomBad
UploadOrder == ~up.bad
NoUploadCommitWait == ~up.cw
====
"""

INVARIANTS = ["ZeroMissingBottom", "NoTornInstanceRead", "NoDeferredBuild", "BlasBeforeTlasBeforeTrace",
              "NoScratchReuseInFlight", "StallCostBounded", "NoSpuriousFastFail", "NoPhantomDeferral",
              "UploadOrder", "NoUploadCommitWait"]
SCENARIOS = ["Split", "BlasAsync", "BlasMain", "DirectP", "Burst", "KeepMix", "KeepUpload"]

ORDER = ["BlasBeforeTlasBeforeTrace"]
# (name, what it breaks[, the invariants checked: all if absent[, GpuOnly[, KeepC]]]).
# "Base" is the fix as implemented; "BaseGpuOnly" its GPU order alone;
# "BaseKeepC", "BaseKeepCGpuOnly" the same with an open compute buffer kept;
# "BaseKeepCFree" with that buffer committed at any step, not only for
# `KeepCloses` (a commit may come early: an age or a reclaim flush, or the
# keep's start close before an upload, W12-229b).
BASES = [("Base", "the fix"), ("BaseGpuOnly", "the GPU order without the CPU settle", ORDER, True),
         ("BaseKeepC", "W12-229: compute-lane buffers kept open", INVARIANTS, False, True),
         ("BaseKeepCGpuOnly", "W12-229: their GPU order without the CPU settle", ORDER, True, True),
         ("BaseKeepCFree", "W12-229b: a kept compute buffer committed at any step", INVARIANTS, False, True)]
# The model a base runs (default "Base").
BASE_MODELS = {"BaseKeepCFree": "KeepFree"}
MUTATIONS = [
    ("MutNoSettle", "W12-169: the instance read waits for nothing: a producer still writing tears it"),
    ("MutSettleComputeOnly", "W12-169c P1 #2: 58ae1e5b settled the compute lane only: a direct producer "
     "an encoder split committed tears the read (a mask, a zero BLAS)"),
    ("MutTimeoutReads", "W12-169c P1 #1: 58ae1e5b read the table after the wait gave up: a torn TLAS"),
    ("MutNoStallMemo", "W12-169c P1 #3: each ring rescue or top level spends a fresh budget on the "
     "same stalled buffer"),
    ("MutStallMemoSticky", "W12-169c P1 #3: the stall is remembered after its buffer completed"),
    ("MutStallReread", "W12-169d P2 #2: cd22b0b4 stored a reread COMPLETED + 1 after a timeout: "
     "the target completed in between, a healthy later serial is marked stalled"),
    ("MutProbeStamps", "W12-169c P2: a zero-byte vertex-staging probe pins an unused partition UNSEALED"),
    ("MutRescueOpenPartition", "W12-169b: rescue reuses the open buffer's own partition (-1)"),
    ("MutUnboundedWait", "W12-169b P1 #4: an RT wait on a stalled GPU outlasts the shutdown"),
    ("MutNoRescue", "the W12-169 lag: a full partition defers the BLAS, which T then misses",
     ["ZeroMissingBottom"]),
    ("MutRescueIgnoresLastUse", "rescue reuses a partition its committed buffer still uses"),
    ("MutSettleOpen", "settle waits for the open buffer this thread holds"),
    ("MutDirectWaitsAhead", "a direct buffer waits for an uncommitted compute boundary"),
    ("MutNoCrossWait", "a passed fence on a compute flight adds no direct wait", ORDER, True),
    ("MutNoFallbackJoin", "an RT packet kept on the primary queue skips depend_on_latest", ORDER, True),
    ("MutTraceNoWait", "a compute-lane buffer waits for no direct boundary"),
    ("MutKeepNoLaneClose", "W12-229: a direct-lane op skips must_close and joins the open compute buffer",
     ORDER, True, True),
    ("MutKeepNoWaiterCommit", "W12-229: a waiter on a signal parked on the open compute buffer does not commit it",
     INVARIANTS, False, True),
    ("MutKeepStaleAlias", "W12-229: a direct wait on a parked compute signal passes on its alias, uncommitted",
     ORDER, True, True),
    ("MutKeepUploadNoClose", "E2: a boundary upload leaves the open compute buffer open; its commit waits "
     "for the upload on the CPU and runs earlier compute work after it", INVARIANTS, False, True),
    ("MutKeepUploadCloseAfter", "E2: the open compute buffer commits after the upload read the compute "
     "boundary: the upload overtakes compute work encoded before it", INVARIANTS, False, True),
]


def find_jar(arg):
    if arg:
        return arg
    if os.environ.get("TLA2TOOLS_JAR"):
        return os.environ["TLA2TOOLS_JAR"]
    for path in (pathlib.Path.home() / "formal" / "tla2tools.jar",):
        if path.exists():
            return str(path)
    for root in ("/work", os.path.expanduser("~")):
        for path in pathlib.Path(root).glob("**/tla2tools*.jar"):
            return str(path)
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def run(jar, work, mut, scn, aggr, fault, invariants=INVARIANTS, gpu_only=False, keep=False):
    tag = f"{mut}_{scn}_{'aggr' if aggr else 'coarse'}_{'fault' if fault else 'ok'}_{'keep' if keep else 'commit'}"
    cfg = work / f"{tag}.cfg"
    flag = lambda b: "TRUE" if b else "FALSE"
    model = BASE_MODELS.get(mut, "Base") if mut.startswith("Base") else mut
    cfg.write_text(f'CONSTANTS Mut = "{model}"\nScn = "{scn}"\nAggr = {flag(aggr)}\nFault = {flag(fault)}\n'
                   f'GpuOnly = {flag(gpu_only)}\nKeepC = {flag(keep)}\n'
                   "SPECIFICATION Spec\n" + "".join(f"INVARIANT {inv}\n" for inv in invariants))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4",
         "-metadir", str(work / f"states_{tag}"), "-config", str(cfg), "AsyncQueueRtSync.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    killed_by = None
    for inv in INVARIANTS:
        if f"Invariant {inv} is violated" in text:
            killed_by = inv
    if "Deadlock reached" in text:
        killed_by = "NoDeadlock"
    clean = "No error has been found" in text
    distinct = next((line.strip() for line in reversed(text.splitlines()) if "distinct states found" in line), "")
    return killed_by, clean, distinct, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar")
    parser.add_argument("--only")
    # Bases and mutations always run; accepted for the common invocation.
    parser.add_argument("--mutations", action="store_true")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="async-queue-rt-sync-"))
    (work / "AsyncQueueRtSync.tla").write_text(SPEC)
    failed = False
    for mut, what, *rest in BASES + MUTATIONS:
        if args.only and args.only != mut:
            continue
        invariants = rest[0] if rest else INVARIANTS
        gpu_only = len(rest) > 1 and rest[1]
        keep = len(rest) > 2 and rest[2]
        kills = []
        for scn, aggr, fault in ((s, a, f) for s in SCENARIOS for a in (False, True) for f in (False, True)):
            killed_by, clean, distinct, text = run(jar, work, mut, scn, aggr, fault, invariants, gpu_only, keep)
            mode = ("aggr" if aggr else "coarse") + ("+fault" if fault else "")
            if mut.startswith("Base"):
                ok = clean and killed_by is None
                print(f"{mut:26} {scn:10} {mode:12} {'PASS' if ok else 'FAIL':8} {distinct}")
                if not ok:
                    failed = True
                    print(text[-4000:])
            elif killed_by:
                kills.append(f"{scn}/{mode}:{killed_by}")
            elif not clean:
                failed = True
                print(f"{mut}: TLC did not finish on {scn}/{mode}\n{text[-4000:]}")
        if not mut.startswith("Base"):
            verdict = "KILLED" if kills else "SURVIVED"
            failed |= not kills
            print(f"{mut:26} {verdict:8} {', '.join(kills) or '-'}  ({what})")
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
