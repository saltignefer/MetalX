#!/usr/bin/env python3
"""TLC model of VICTORY_METAL_RT_ORDERED_SETTLE=1|shadow|shadow0|skip (W12-206, W12-215).

Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each. The asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text.

Why the settle stays on the CPU: the RT bridge reads the TLAS instance table
on the CPU while it encodes. A GPU event orders later GPU work, not that
read, so the model keeps the CPU wait and checks what it may skip.

The model (metal_rt_ordered_settle.rs, metal_async_queue.rs settle_lanes and
Joins::ordered_compute_serial, metal_rt_producer_track.rs, metal_rt_exec.rs
settle and its parity sample):
- One submit thread commits command buffers with one global serial:
    direct   (lane D) a write to the table (`w`), its BLAS addresses
             (`blas`), both or neither (graphics only)
    compute  (lane C) the same; each committed compute buffer signals the
             next compute boundary
    failed   either lane: recording failed, never committed to Metal; it
             writes nothing, retires in order, and counts as a producer; a
             failed compute buffer stands at the boundary before it
- `write_after` attaches a deferred CPU write to a committed buffer not yet
  complete; it lands when that buffer completes (prefix order).
- The title orders the direct lane (where the RT op is encoded) after a
  compute flight by a passed fence or memory wait on it (`Order`: owed, then
  encoded when the next direct buffer begins) or after every committed
  compute flight (`Latest`: an unmet wait at a present, a name switch).
- Truth: the RT op is ordered after every direct buffer, every attached CPU
  write, and every compute flight whose boundary the direct lane waits for.
- W12-192's settle (`Base`) waits for min(newest producer, newest committed)
  where every compute buffer, every writing or failed direct buffer and
  every attached buffer is a producer. The ordered settle waits for
  min(Base, max(newest direct producer incl. attached, newest compute serial
  not complete whose boundary the direct lane waits for)).
- The GPU completes buffers in commit order across both lanes; with `Fault`
  it may stall, and a shutdown may be requested: a bounded wait then gives
  up (TimedOut: nothing read, the top level deferred).
- Shadow waits for Base. When the ordered settle would not wait at all, it
  reads the table before the wait and again after it (the parity sample).
- Shadow0 waits for Base and takes the parity sample before every wait.
- Skip waits for no GPU producer, only for min(Base, newest buffer a CPU
  write is attached to) when that buffer has not completed.
- GpuTable: FALSE when no GPU buffer writes the table or BLAS addresses
  (only attached CPU writes do), the configuration where Skip is safe.

Properties:
  NoTornRead         no read while a writer the RT op is ordered after runs
  NoMissingBottom    no read while such a writer of BLAS addresses runs
  TargetWithinBase   the ordered target never passes W12-192's (never the
                     buffer being encoded)
  ShadowWaitsBase    shadow waits exactly as W12-192
  ParityExact        a parity verdict says "changed" exactly when a writer
                     ran at the first read (they all landed by the second)
  ParityWhenSkipped  a parity sample is taken only when the ordered settle
                     would skip the whole wait (shadow)
  Shadow0WaitsBase   shadow0 waits exactly as W12-192
  ParityDetectsGpuWrite  shadow0: a settle that waited while a GPU writer of
                     the table ran gives a "changed" verdict
  SkipWaitsOnlyForCpu    skip waits only while an attached CPU write is
                     pending (no CPU write: 0 wait)
  NoTornAny          no read while any writer runs, ordered or not: holds
                     Off and in shadow; On must break it (the race it leaves
                     to the title, witness); Skip with GpuTable breaks it
                     and NoTornRead, NoMissingBottom (witnesses: the reads
                     shadow0 checks on the live run)
  NeverSaves         witness: On and Skip must break it (wait less than W12-192)
  NoDeadlock         TLC's deadlock check (idle states stutter)

Usage: check.py [--jar tla2tools.jar] [--only NAME]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---- MODULE AsyncRtGpuSync ----
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Mut, Mode, Fault, GpuTable, N, R

\* `set`: the writers running when the sample was read; `run`: the GPU
\* writers running when the wait began (truth, sampled or not).
NoSample == [on |-> FALSE, set |-> {}, run |-> {}]

VARIABLES cbs, completed, titleB, owedB, encB, latest, wait, reads, stalled, shutdown,
          sample, torn, bottom, tornAny, overBase, shadowDiff, saved,
          parityBad, parityWrong, shadow0Diff, parityBlind, skipWaited

vars == <<cbs, completed, titleB, owedB, encB, latest, wait, reads, stalled, shutdown,
          sample, torn, bottom, tornAny, overBase, shadowDiff, saved,
          parityBad, parityWrong, shadow0Diff, parityBlind, skipWaited>>

Serials == 1..Len(cbs)
Max(S) == IF S = {} THEN 0 ELSE CHOOSE x \in S : \A y \in S : y <= x
Min2(a, b) == IF a < b THEN a ELSE b
Max2(a, b) == IF a < b THEN b ELSE a

\* The compute boundary at serial i: committed compute buffers up to it. A
\* failed compute buffer stands at the boundary before it.
Bc(i) == Cardinality({j \in 1..i : cbs[j].lane = "C" /\ ~cbs[j].failed})
MaxB == Bc(Len(cbs))

Writes(i) == cbs[i].w \/ cbs[i].blas
\* The compute boundary the title orders the direct lane after (truth,
\* whatever the code makes of it): its fences, and `latest` once taken.
TruthB == Max2(titleB, IF latest THEN MaxB ELSE 0)
\* What the next direct buffer waits for on the GPU (`Joins::target`).
DirectTarget == Max2(owedB, IF latest THEN MaxB ELSE 0)
\* What `ordered_compute_serial` reads, with its mutations.
CodeB == Max2(Max2(IF Mut = "MutOwedIgnored" THEN 0 ELSE owedB, encB),
              IF latest /\ Mut # "MutLatestIgnored" THEN MaxB ELSE 0)

\* Writers the RT op is ordered after (truth).
OrderedWriter(i) ==
  \/ cbs[i].lane = "D" /\ ~cbs[i].failed /\ Writes(i)
  \/ cbs[i].lane = "C" /\ ~cbs[i].failed /\ Writes(i) /\ Bc(i) <= TruthB
  \/ cbs[i].att
AnyWriter(i) == (~cbs[i].failed /\ Writes(i)) \/ cbs[i].att
GpuWriter(i) == ~cbs[i].failed /\ Writes(i)

Running == {i \in Serials : i > completed}
TornNow == \E i \in Running : OrderedWriter(i)
BottomNow == \E i \in Running : OrderedWriter(i) /\ (cbs[i].blas \/ cbs[i].att)
AnyTornNow == \E i \in Running : AnyWriter(i)

\* W12-192: every compute buffer, every writing, failed or attached buffer.
Producer == Max({i \in Serials : cbs[i].lane = "C" \/ Writes(i) \/ cbs[i].failed \/ cbs[i].att})
Base == IF Len(cbs) > completed /\ Producer > completed THEN Producer ELSE 0

\* `ordered_compute_serial`: flights not complete whose boundary is waited for.
Live(s) == IF Mut = "MutRetireEarly" THEN s > completed + 1 ELSE s > completed
OC == Max({s \in Serials : cbs[s].lane = "C" /\ Live(s) /\ Bc(s) # 0 /\ Bc(s) <= CodeB})
\* The direct-lane producer (`direct_write`, attached CPU work included).
DP == Max({i \in Serials :
             \/ Mut # "MutDirectIgnored" /\ cbs[i].lane = "D" /\ (Writes(i) \/ cbs[i].failed)
             \/ Mut # "MutAttachIgnored" /\ cbs[i].att})
Bound == CASE Mut = "MutWaitOpen" -> Len(cbs) + 1
           [] Mut = "MutComputeOrderedIgnored" -> DP
           [] OTHER -> Max2(DP, OC)
Ordered == IF Base = 0 THEN 0
           ELSE LET t == IF Mut = "MutWaitOpen" THEN Bound ELSE Min2(Base, Bound)
                IN IF t > completed THEN t ELSE 0
\* Skip: the newest buffer a CPU write is attached to (`Producers::cpu`).
CpuP == IF Mut = "MutSkipCpuIgnored" THEN 0 ELSE Max({i \in Serials : cbs[i].att})
SkipT == IF Base = 0 THEN 0
         ELSE LET t == Min2(Base, CpuP) IN IF t > completed THEN t ELSE 0
Chosen ==
  CASE Mut = "MutNoSettle" -> 0
    [] Mode = "Off" -> Base
    [] Mode = "Shadow" -> IF Mut = "MutShadowNarrows" THEN Ordered ELSE Base
    [] Mode = "Shadow0" -> IF Mut = "MutShadow0Narrows" THEN Ordered ELSE Base
    [] Mode = "On" -> Ordered
    [] Mode = "Skip" -> IF Mut = "MutSkipWaitsGpu" THEN Base ELSE SkipT

Init ==
  /\ cbs = <<>> /\ completed = 0 /\ titleB = 0 /\ owedB = 0 /\ encB = 0 /\ latest = FALSE
  /\ wait = 0 /\ reads = 0 /\ stalled = FALSE /\ shutdown = FALSE
  /\ sample = NoSample
  /\ torn = FALSE /\ bottom = FALSE /\ tornAny = FALSE /\ overBase = FALSE
  /\ shadowDiff = FALSE /\ saved = FALSE /\ parityBad = FALSE /\ parityWrong = FALSE
  /\ shadow0Diff = FALSE /\ parityBlind = FALSE /\ skipWaited = FALSE

Idle == wait = 0
Room == Len(cbs) < N
Keep == <<torn, bottom, tornAny, overBase, shadowDiff, saved, parityBad, parityWrong,
          shadow0Diff, parityBlind, skipWaited>>

\* Without GpuTable no GPU buffer writes the table or its BLAS addresses.
Rec(lane, w, blas, failed) == [lane |-> lane, w |-> w /\ GpuTable, blas |-> blas /\ GpuTable,
                               failed |-> failed, att |-> FALSE]

\* A direct buffer begins and commits: it encodes what the lane owes.
SubmitD(w, blas, failed) ==
  /\ Idle /\ Room
  /\ cbs' = Append(cbs, Rec("D", w /\ ~failed, blas /\ ~failed, failed))
  /\ encB' = IF failed THEN encB ELSE Max2(DirectTarget, encB)
  /\ latest' = IF failed THEN latest ELSE FALSE
  /\ titleB' = IF failed THEN titleB ELSE TruthB
  /\ owedB' = owedB
  /\ UNCHANGED <<completed, wait, reads, stalled, shutdown, sample>> /\ UNCHANGED Keep

SubmitC(w, blas, failed) ==
  /\ Idle /\ Room
  /\ cbs' = Append(cbs, Rec("C", w /\ ~failed, blas /\ ~failed, failed))
  /\ UNCHANGED <<completed, titleB, owedB, encB, latest, wait, reads, stalled, shutdown, sample>> /\ UNCHANGED Keep

\* `write_after` on a committed buffer not complete.
Attach(i) ==
  /\ Idle /\ i > completed /\ ~cbs[i].failed
  /\ cbs' = [cbs EXCEPT ![i].att = TRUE]
  /\ UNCHANGED <<completed, titleB, owedB, encB, latest, wait, reads, stalled, shutdown, sample>> /\ UNCHANGED Keep

\* A direct-queue fence or memory wait passed on compute flight i.
Order(i) ==
  /\ Idle /\ cbs[i].lane = "C" /\ i > completed
  /\ owedB' = IF cbs[i].failed /\ Mut = "MutFailedDrops" THEN owedB ELSE Max2(owedB, Bc(i))
  /\ titleB' = Max2(titleB, Bc(i))
  /\ UNCHANGED <<cbs, completed, encB, latest, wait, reads, stalled, shutdown, sample>> /\ UNCHANGED Keep

Latest ==
  /\ Idle /\ ~latest
  /\ latest' = TRUE
  /\ UNCHANGED <<cbs, completed, titleB, owedB, encB, wait, reads, stalled, shutdown, sample>> /\ UNCHANGED Keep

Complete ==
  /\ completed < Len(cbs) /\ ~stalled
  /\ completed' = completed + 1
  /\ UNCHANGED <<cbs, titleB, owedB, encB, latest, wait, reads, stalled, shutdown, sample>> /\ UNCHANGED Keep

Stall ==
  /\ Fault /\ ~stalled /\ completed < Len(cbs)
  /\ stalled' = TRUE
  /\ UNCHANGED <<cbs, completed, titleB, owedB, encB, latest, wait, reads, shutdown, sample>> /\ UNCHANGED Keep

Shutdown ==
  /\ Fault /\ ~shutdown
  /\ shutdown' = TRUE
  /\ UNCHANGED <<cbs, completed, titleB, owedB, encB, latest, wait, reads, stalled, sample>> /\ UNCHANGED Keep

\* The parity sample is wanted: shadow, where the ordered settle would skip;
\* shadow0, at every wait.
Wanted ==
  \/ Mode = "Shadow" /\ Base # 0 /\ (Ordered = 0 \/ Mut = "MutParityAlways")
  \/ Mode = "Shadow0" /\ Base # 0 /\ (Ordered = 0 \/ Mut # "MutShadow0SkippedOnly")
\* What the first read sees running. MutShadow0Ordered reads it after the
\* ordered stage, as shadow's narrowed settle does.
SampleSet == {i \in Running : AnyWriter(i) /\ (Mut # "MutShadow0Ordered" \/ i > Ordered)}

DoRead == /\ torn' = (torn \/ TornNow)
          /\ bottom' = (bottom \/ BottomNow)
          /\ tornAny' = (tornAny \/ AnyTornNow)
          /\ reads' = reads + 1

\* The RT op's settle begins.
Read ==
  /\ Idle /\ reads < R
  /\ LET t == Chosen IN
     /\ overBase' = (overBase \/ (Mode # "Off" /\ (Ordered > Base \/ t > Base)))
     /\ shadowDiff' = (shadowDiff \/ (Mode = "Shadow" /\ t # Base))
     /\ shadow0Diff' = (shadow0Diff \/ (Mode = "Shadow0" /\ t # Base))
     /\ saved' = (saved \/ (Mode \in {"On", "Skip"} /\ t < Base))
     /\ parityWrong' = (parityWrong \/ (Mode = "Shadow" /\ Wanted /\ Ordered # 0))
     /\ skipWaited' = (skipWaited \/ (Mode = "Skip" /\ t # 0 /\ ~\E i \in Running : cbs[i].att))
     /\ IF t = 0
        THEN /\ DoRead /\ wait' = 0 /\ sample' = NoSample
             /\ parityBlind' = (parityBlind \/ (Mode = "Shadow0" /\ \E i \in Running : GpuWriter(i)))
        ELSE /\ wait' = t /\ UNCHANGED <<torn, bottom, tornAny, reads, parityBlind>>
             /\ sample' = [on |-> Wanted, set |-> IF Wanted THEN SampleSet ELSE {},
                           run |-> {i \in Running : GpuWriter(i)}]
  /\ UNCHANGED <<cbs, completed, titleB, owedB, encB, latest, stalled, shutdown, parityBad>>

\* The bounded wait ends: the read, and the parity verdict.
Settled ==
  /\ wait # 0 /\ completed >= wait
  /\ DoRead
  /\ LET changed == IF Mut = "MutParityAfter" THEN AnyTornNow
                    ELSE \E i \in sample.set : i <= completed
     IN /\ parityBad' = (parityBad \/ (sample.on /\ changed # (sample.set # {})))
        /\ parityBlind' = (parityBlind \/ (Mode = "Shadow0" /\ sample.run # {} /\ ~(sample.on /\ changed)))
  /\ wait' = 0 /\ sample' = NoSample
  /\ UNCHANGED <<cbs, completed, titleB, owedB, encB, latest, stalled, shutdown,
                 overBase, shadowDiff, saved, parityWrong, shadow0Diff, skipWaited>>

\* It gives up on a stalled GPU or a shutdown: nothing is read, no verdict.
TimedOut ==
  /\ wait # 0 /\ completed < wait /\ (stalled \/ shutdown) /\ Mut # "MutUnboundedWait"
  /\ IF Mut \in {"MutTimeoutReads", "MutSkipTimeoutReads"} THEN DoRead ELSE /\ reads' = reads + 1
                                                 /\ UNCHANGED <<torn, bottom, tornAny>>
  /\ wait' = 0 /\ sample' = NoSample
  /\ UNCHANGED <<cbs, completed, titleB, owedB, encB, latest, stalled, shutdown,
                 overBase, shadowDiff, saved, parityBad, parityWrong, shadow0Diff, parityBlind, skipWaited>>

Done == Idle /\ UNCHANGED vars

Next ==
  \/ \E w, b \in BOOLEAN : SubmitD(w, b, FALSE) \/ SubmitC(w, b, FALSE)
  \/ SubmitD(FALSE, FALSE, TRUE) \/ SubmitC(FALSE, FALSE, TRUE)
  \/ \E i \in Serials : Attach(i) \/ Order(i)
  \/ Latest \/ Complete \/ Stall \/ Shutdown
  \/ Read \/ Settled \/ TimedOut
  \/ Done

Spec == Init /\ [][Next]_vars

NoTornRead == ~torn
NoMissingBottom == ~bottom
TargetWithinBase == ~overBase
ShadowWaitsBase == ~shadowDiff
ParityExact == ~parityBad
ParityWhenSkipped == ~parityWrong
NoTornAny == ~tornAny
NeverSaves == ~saved
Shadow0WaitsBase == ~shadow0Diff
ParityDetectsGpuWrite == ~parityBlind
SkipWaitsOnlyForCpu == ~skipWaited
====
"""

SAFETY = ["NoTornRead", "NoMissingBottom", "TargetWithinBase", "ShadowWaitsBase", "ParityExact", "ParityWhenSkipped",
          "Shadow0WaitsBase", "ParityDetectsGpuWrite", "SkipWaitsOnlyForCpu"]
# (mode, GpuTable): Skip runs with GPU writers of the table and without them.
MODES = [("Off", True), ("Shadow", True), ("Shadow0", True), ("On", True), ("Skip", False), ("Skip", True)]


def checked(mode, gpu_table=True):
    # Off, shadow and shadow0 wait for every producer: no read is torn at all.
    # Skip reads a table a GPU producer may still be writing: torn reads are
    # its tradeoff (witnesses below), checked only where no GPU writes it.
    if mode == "Skip" and gpu_table:
        return [inv for inv in SAFETY if inv not in ("NoTornRead", "NoMissingBottom")]
    return SAFETY + (["NoTornAny"] if mode != "On" else [])


def label(mode, gpu_table):
    return mode if mode != "Skip" else f"Skip/{'gpu' if gpu_table else 'cpu'}"


# (name, what it breaks, (mode, GpuTable) it runs in)
MUTATIONS = [
    ("MutNoSettle", "the read waits for nothing", ["On"]),
    ("MutComputeOrderedIgnored", "a compute flight the title fenced before the build is not waited for", ["On"]),
    ("MutDirectIgnored", "a direct-lane producer (an encoder split, a copy, a dispatch) is not waited for", ["On"]),
    ("MutAttachIgnored", "a CPU write attached to a committed buffer (write_after) is not waited for", ["On"]),
    ("MutLatestIgnored", "an unmet wait at a present or a name switch does not order every compute flight", ["On"]),
    ("MutOwedIgnored", "a wait owed but not yet encoded by a direct buffer is not counted", ["On"]),
    ("MutFailedDrops", "a fence on a failed compute buffer drops the compute work before it", ["On"]),
    ("MutRetireEarly", "the running flight just past the completed prefix is taken as complete", ["On"]),
    ("MutWaitOpen", "the bound is not clamped to W12-192's target: the buffer being encoded is waited for", ["On"]),
    ("MutTimeoutReads", "the read happens after the bounded wait gave up", ["On"]),
    ("MutUnboundedWait", "the wait never gives up on a stalled GPU or a shutdown", ["On"]),
    ("MutShadowNarrows", "shadow waits for the ordered target instead of W12-192's", ["Shadow"]),
    ("MutParityAfter", "the parity sample is taken after the wait, so it never sees a writer land", ["Shadow"]),
    ("MutParityAlways", "the parity sample is taken where the ordered settle waits too", ["Shadow"]),
    ("MutShadow0Narrows", "shadow0 waits for the ordered target instead of W12-192's", ["Shadow0"]),
    ("MutShadow0Ordered", "shadow0 samples after the ordered stage, so an ordered GPU write lands unseen", ["Shadow0"]),
    ("MutShadow0SkippedOnly", "shadow0 samples only where shadow does, so a narrowed settle is never checked", ["Shadow0"]),
    ("MutSkipCpuIgnored", "skip does not wait for a pending CPU write attached with write_after", [("Skip", False)]),
    ("MutSkipWaitsGpu", "skip still waits for the GPU producers (W12-192's target)", [("Skip", False)]),
    ("MutSkipTimeoutReads", "skip reads after a bounded wait for an attached CPU write gave up", [("Skip", False)]),
]


def find_jar(arg):
    if arg:
        return arg
    if os.environ.get("TLA2TOOLS_JAR"):
        return os.environ["TLA2TOOLS_JAR"]
    path = pathlib.Path.home() / "formal" / "tla2tools.jar"
    if path.exists():
        return str(path)
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def run(jar, work, mut, mode, fault, invariants, gpu_table=True, n=3, r=2):
    tag = (f"{mut}_{label(mode, gpu_table).replace('/', '_')}_{'fault' if fault else 'ok'}_"
           f"{'_'.join(invariants) if len(invariants) == 1 else 'all'}")
    cfg = work / f"{tag}.cfg"
    flag = lambda b: "TRUE" if b else "FALSE"
    cfg.write_text(f'CONSTANTS Mut = "{mut}"\nMode = "{mode}"\nFault = {flag(fault)}\nGpuTable = {flag(gpu_table)}\n'
                   f'N = {n}\nR = {r}\n'
                   "SPECIFICATION Spec\n" + "".join(f"INVARIANT {inv}\n" for inv in invariants))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4",
         "-metadir", str(work / f"states_{tag}"), "-config", str(cfg), "AsyncRtGpuSync.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    killed_by = next((inv for inv in invariants if f"Invariant {inv} is violated" in text), None)
    if "Deadlock reached" in text:
        killed_by = "NoDeadlock"
    clean = "No error has been found" in text
    distinct = next((line.strip() for line in reversed(text.splitlines()) if "distinct states found" in line), "")
    return killed_by, clean, distinct, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar")
    parser.add_argument("--only")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="async-rt-gpu-sync-"))
    (work / "AsyncRtGpuSync.tla").write_text(SPEC)
    failed = False
    if not args.only or args.only == "Base":
        for mode, gpu_table in MODES:
            for fault in (False, True):
                name = f"{label(mode, gpu_table)}{'+fault' if fault else ''}"
                invariants = checked(mode, gpu_table)
                killed_by, clean, distinct, text = run(jar, work, "Base", mode, fault, invariants, gpu_table)
                ok = clean and killed_by is None
                print(f"{'Base':26} {name:17} {'PASS' if ok else 'FAIL':8} {len(invariants)} invariants + deadlock, {distinct}")
                if not ok:
                    failed = True
                    print(text[-4000:])
        # Witnesses: On waits less than W12-192 somewhere, and the race it
        # leaves to the title (an unordered compute writer) is reachable.
        # Skip waits less too, and where a GPU buffer writes the table it
        # reads it torn or with a BLAS address not yet written: the reads
        # shadow0's parity_mismatch counts on the live run.
        for mode, gpu_table, inv in (("On", True, "NeverSaves"), ("On", True, "NoTornAny"),
                                     ("Skip", False, "NeverSaves"), ("Skip", True, "NoTornRead"),
                                     ("Skip", True, "NoMissingBottom")):
            killed_by, _, _, text = run(jar, work, "Base", mode, False, [inv], gpu_table)
            ok = killed_by == inv
            print(f"{'Base witness':26} {label(mode, gpu_table):17} {'PASS' if ok else 'FAIL':8} {inv} "
                  f"{'broken as expected' if ok else 'not broken'}")
            failed |= not ok
    survived = 0
    for mut, what, modes in MUTATIONS:
        if args.only and args.only != mut:
            continue
        kills = []
        for mode in modes:
            mode, gpu_table = mode if isinstance(mode, tuple) else (mode, True)
            for fault in (False, True):
                killed_by, clean, _, text = run(jar, work, mut, mode, fault, checked(mode, gpu_table), gpu_table)
                name = f"{label(mode, gpu_table)}{'+fault' if fault else ''}"
                if killed_by:
                    kills.append(f"{name}:{killed_by}")
                elif not clean:
                    failed = True
                    print(f"{mut}: TLC did not finish on {name}\n{text[-4000:]}")
        verdict = "KILLED" if kills else "SURVIVED"
        survived += not kills
        print(f"{mut:26} {verdict:8} {', '.join(kills) or '-'}  ({what})")
    failed |= survived != 0
    if not args.only:
        print(f"mutations: {len(MUTATIONS) - survived}/{len(MUTATIONS)} killed")
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
