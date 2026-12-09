#!/usr/bin/env python3
"""TLC model of VICTORY_METAL_RT_TARGETED_SETTLE=1|shadow (W12-192).

Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each. The asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text.

The model (metal_rt_producer_track.rs, metal_async_queue.rs settle_lanes,
metal_render.rs commit_native and the submission path):
- One submit thread. Direct-lane submissions coalesce into an open command
  buffer; a submission has one op kind:
    Gfx        draws, clears, resolves, texture copies: writes no buffer
    Copy       buffer copy, value write blit, texture-to-buffer readback
    UavDraw    a draw whose shaders store (`stores`)
    Alias      a draw whose image stores reach a typed buffer view, a texture
               aliasing a buffer's backing (`image_stores`)
    Unknown    an RT build, MetalFX, the skin fill: memory the op list does
               not name
    DDispatch  a dispatch kept on the direct lane
    Carry      graphics ops whose commit carries value writes, a UAV
               writeback or a readback (`take_proof(carries)`)
  A submission may hit an encoder-budget split (the open buffer commits, a
  new one carries on) with its writing ops on either side. The open buffer
  commits at an idle point; a compute-lane submission commits the open one
  first (must_close), then its own buffer. A present commits through a path
  that vouches nothing (`take_proof` on no proof).
- With no open buffer, the guest queue may attach a deferred CPU write or
  copy to a committed buffer not yet complete (`write_after`); the
  completion worker runs it before the buffer counts as complete, and the
  attach promotes that buffer to a producer (`rt_track::attached`).
- Truth: a committed buffer writes title memory (`w`) when any op in it
  does; every compute-lane buffer and present is taken as writing.
- Tracking: the producer serial is the newest committed buffer of the
  compute lane or whose proof says it writes (`p`).
- The GPU completes buffers in commit order across both lanes; with `Fault`
  it may stall, and a bounded wait then gives up (TimedOut: no read).
- A TLAS read (the RT op's CPU settle) waits for `full` (Off, Shadow: the
  newest committed buffer, if not complete) or the targeted serial (On:
  min(producer, full), if not complete), then reads the instances.

Properties:
  NoTornRead           no read while a committed writing buffer runs
  NoMissedProducer     each wait covers every committed writing buffer not
                       complete when it began
  TargetWithinFull     the targeted serial never passes `full` (mismatch=0)
  ShadowWaitsFull      shadow mode waits exactly as the full settle
  NoWaitOnPureGfx      On never waits for a direct-lane buffer whose
                       submissions all only draw, clear, resolve or copy
                       textures (Off and Shadow must break it: the full
                       settle waits for graphics-only tails, so On waits
                       strictly less)
  NeverSaves           a witness: On must break it (some read waits less
                       than the full settle would)
  NoDeadlock           TLC's deadlock check (idle states stutter)

Base runs Off, Shadow and On, `Fault` off and on: every safety property
holds, and NoWaitOnPureGfx in On; Off and Shadow must break
NoWaitOnPureGfx and On must break NeverSaves (the witnesses). Each mutation must be killed in at least one run.

Usage: check.py [--jar tla2tools.jar] [--only NAME]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---- MODULE RtTargetedSettle ----
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Mut, Mode, Fault, N, R

Kinds == {"Gfx", "Copy", "UavDraw", "Alias", "Unknown", "DDispatch", "Carry"}
NoOpen == [w |-> FALSE, p |-> FALSE, c |-> FALSE, g |-> TRUE, used |-> FALSE]

VARIABLES cbs, open, completed, wait, waitFull, reads, stalled, vouch,
          torn, missed, gfxWait, shadowDiff, saved, overFull

vars == <<cbs, open, completed, wait, waitFull, reads, stalled, vouch,
          torn, missed, gfxWait, shadowDiff, saved, overFull>>

\* What the op really writes.
TrueW(k) == k # "Gfx"
\* Op kinds that write through the op list (Carry writes through its commit).
OpW(k) == k \notin {"Gfx", "Carry"}
\* `submission_writes`: the classifier, with its mutations.
Cls(k) ==
  CASE k = "Gfx" -> Mut = "MutAllWrite"
    [] k = "Copy" -> Mut # "MutForgetCopy"
    [] k = "UavDraw" -> Mut # "MutForgetUavDraw"
    [] k = "Alias" -> Mut # "MutForgetAlias"
    [] k = "Unknown" -> Mut # "MutForgetUnknown"
    [] k = "DDispatch" -> Mut # "MutForgetDirectDispatch"
    [] k = "Carry" -> Mut = "MutAllWrite"

\* `take_proof(carries)` on a vouched proof.
Take(p, c) == p \/ (c /\ Mut # "MutForgetCarry")

Serials == 1..Len(cbs)
Max(S) == IF S = {} THEN 0 ELSE CHOOSE x \in S : \A y \in S : y <= x
Min2(a, b) == IF a < b THEN a ELSE b

\* The producer serial (`Producers::newest`).
Producer ==
  LET recorded == {i \in Serials : IF Mut = "MutComputeOnly"
                                   THEN cbs[i].lane = "C"
                                   ELSE cbs[i].lane = "C" \/ cbs[i].p}
      \* Mutation: the open buffer's reserved serial counted at encode.
      atEncode == IF Mut = "MutWaitOpenBuffer" /\ open.used /\ open.p
                  THEN {Len(cbs) + 1} ELSE {}
  IN Max(recorded \cup atEncode)

FullTarget == IF Len(cbs) > completed THEN Len(cbs) ELSE 0
Targeted ==
  LET t == IF Mut = "MutWaitOpenBuffer" THEN Producer
           ELSE Min2(Producer, FullTarget)
  IN IF FullTarget = 0 /\ Mut # "MutWaitOpenBuffer" THEN 0
     ELSE IF t > completed THEN t ELSE 0
Chosen ==
  CASE Mut = "MutNoSettle" -> 0
    [] Mode = "Off" -> FullTarget
    [] Mode = "Shadow" -> IF Mut = "MutShadowTargets" THEN Targeted ELSE FullTarget
    [] Mode = "On" -> Targeted

Running == {i \in Serials : i > completed}
TornNow == \E i \in Running : cbs[i].w

Init ==
  /\ cbs = <<>>
  /\ open = NoOpen
  /\ completed = 0
  /\ wait = 0
  /\ waitFull = 0
  /\ reads = 0
  /\ stalled = FALSE
  /\ vouch = TRUE
  /\ torn = FALSE /\ missed = FALSE /\ gfxWait = FALSE
  /\ shadowDiff = FALSE /\ saved = FALSE /\ overFull = FALSE

Idle == wait = 0
Room(n) == Len(cbs) + n <= N

\* A commit through `commit_native` with a vouched proof.
CommitRec(lane, w, p, c, g) ==
  [lane |-> lane, w |-> w \/ c, p |-> Take(p, c), g |-> g]

\* The open buffer commits (an idle flush, must_close, a name switch).
CommitOpenRec == CommitRec("D", open.w, open.p, open.c, open.g)

SubmitD(k) ==
  /\ Idle /\ Room(1)
  /\ open' = [w |-> open.w \/ (TrueW(k) /\ k # "Carry"),
              p |-> IF Mut = "MutOpenForgets" THEN Cls(k) ELSE open.p \/ Cls(k),
              c |-> open.c \/ k = "Carry", g |-> open.g /\ k = "Gfx", used |-> TRUE]
  /\ UNCHANGED <<cbs, completed, wait, waitFull, reads, stalled, vouch,
                 torn, missed, gfxWait, shadowDiff, saved, overFull>>

\* An encoder-budget split inside a submission of kind `k`: its writing
\* ops land before the split (`first`) or after it.
SubmitSplit(k, first) ==
  /\ Idle /\ Room(1) /\ OpW(k)
  /\ LET pw == Cls(k)
         before == [lane |-> "D", w |-> open.w \/ (first /\ TrueW(k)),
                    p |-> Take(open.p \/ pw, open.c), g |-> FALSE]
     IN /\ cbs' = Append(cbs, before)
        /\ vouch' = (open.p \/ pw)
  /\ open' = [w |-> ~first /\ TrueW(k),
              p |-> IF Mut = "MutSplitForgets" THEN FALSE ELSE Cls(k),
              c |-> FALSE, g |-> FALSE, used |-> TRUE]
  /\ UNCHANGED <<completed, wait, waitFull, reads, stalled,
                 torn, missed, gfxWait, shadowDiff, saved, overFull>>

CommitOpen ==
  /\ Idle /\ open.used /\ Room(1)
  /\ cbs' = Append(cbs, CommitOpenRec)
  /\ vouch' = open.p
  /\ open' = NoOpen
  /\ UNCHANGED <<completed, wait, waitFull, reads, stalled,
                 torn, missed, gfxWait, shadowDiff, saved, overFull>>

\* A compute-lane submission: the open direct buffer commits first.
SubmitC ==
  /\ Idle /\ ~open.used /\ Room(1)
  /\ cbs' = Append(cbs, [lane |-> "C", w |-> TRUE, p |-> TRUE, g |-> FALSE])
  /\ vouch' = TRUE
  /\ UNCHANGED <<open, completed, wait, waitFull, reads, stalled,
                 torn, missed, gfxWait, shadowDiff, saved, overFull>>

\* `write_after`: a deferred CPU write rides on committed buffer `i`, still
\* pending (refused while a buffer is open). MutForgetAttach does not
\* promote it to a producer.
PostCommitAttach(i) ==
  /\ Idle /\ ~open.used /\ i > completed
  /\ cbs' = [cbs EXCEPT ![i].w = TRUE, ![i].g = FALSE,
                        ![i].p = @ \/ Mut # "MutForgetAttach"]
  /\ UNCHANGED <<open, completed, wait, waitFull, reads, stalled, vouch,
                 torn, missed, gfxWait, shadowDiff, saved, overFull>>

\* A present (or splash, side commit): nothing vouched. Under
\* MutStaleVouch the previous commit's proof is reused.
Present ==
  /\ Idle /\ ~open.used /\ Room(1)
  /\ LET p == CASE Mut = "MutUnprovenSafe" -> FALSE
                [] Mut = "MutStaleVouch" -> vouch
                [] OTHER -> TRUE
     IN cbs' = Append(cbs, [lane |-> "D", w |-> TRUE, p |-> p, g |-> FALSE])
  /\ vouch' = TRUE
  /\ UNCHANGED <<open, completed, wait, waitFull, reads, stalled,
                 torn, missed, gfxWait, shadowDiff, saved, overFull>>

Complete ==
  /\ completed < Len(cbs) /\ ~stalled
  /\ completed' = completed + 1
  /\ UNCHANGED <<cbs, open, wait, waitFull, reads, stalled, vouch,
                 torn, missed, gfxWait, shadowDiff, saved, overFull>>

Stall ==
  /\ Fault /\ ~stalled /\ completed < Len(cbs)
  /\ stalled' = TRUE
  /\ UNCHANGED <<cbs, open, completed, wait, waitFull, reads, vouch,
                 torn, missed, gfxWait, shadowDiff, saved, overFull>>

\* The RT op's settle begins (the open buffer holds the RT op: not committed).
Read ==
  /\ Idle /\ reads < R
  /\ LET t == Chosen
         full == FullTarget
         tg == Targeted
     IN /\ missed' = (missed \/ \E i \in Running : cbs[i].w /\ i > t)
        /\ gfxWait' = (gfxWait \/ (t \in Serials /\ cbs[t].lane = "D" /\ cbs[t].g))
        /\ shadowDiff' = (shadowDiff \/ (Mode = "Shadow" /\ t # full))
        /\ overFull' = (overFull \/ tg > full)
        /\ saved' = (saved \/ (Mode = "On" /\ t < full))
        /\ IF t = 0
           THEN /\ torn' = (torn \/ TornNow)
                /\ reads' = reads + 1
                /\ UNCHANGED <<wait, waitFull>>
           ELSE /\ wait' = t /\ waitFull' = full
                /\ UNCHANGED <<torn, reads>>
  /\ UNCHANGED <<cbs, open, completed, stalled, vouch>>

\* The bounded wait ends: the target completed, the read happens.
Settled ==
  /\ wait # 0 /\ completed >= wait
  /\ torn' = (torn \/ TornNow)
  /\ reads' = reads + 1
  /\ wait' = 0 /\ waitFull' = 0
  /\ UNCHANGED <<cbs, open, completed, stalled, vouch,
                 missed, gfxWait, shadowDiff, saved, overFull>>

\* The bounded wait gives up on a stalled GPU: TimedOut, nothing is read
\* (MutTimeoutReads reads anyway).
TimedOut ==
  /\ wait # 0 /\ completed < wait /\ stalled
  /\ torn' = (torn \/ (Mut = "MutTimeoutReads" /\ TornNow))
  /\ reads' = reads + 1
  /\ wait' = 0 /\ waitFull' = 0
  /\ UNCHANGED <<cbs, open, completed, stalled, vouch,
                 missed, gfxWait, shadowDiff, saved, overFull>>

Done == Idle /\ UNCHANGED vars

Next ==
  \/ \E k \in Kinds : SubmitD(k)
  \/ \E k \in Kinds, f \in BOOLEAN : SubmitSplit(k, f)
  \/ CommitOpen \/ SubmitC \/ Present
  \/ \E i \in Serials : PostCommitAttach(i)
  \/ Complete \/ Stall
  \/ Read \/ Settled \/ TimedOut
  \/ Done

Spec == Init /\ [][Next]_vars

NoTornRead == ~torn
NoMissedProducer == ~missed
TargetWithinFull == ~overFull
ShadowWaitsFull == ~shadowDiff
NoWaitOnPureGfx == ~gfxWait
NeverSaves == ~saved
====
"""

SAFETY = ["NoTornRead", "NoMissedProducer", "TargetWithinFull", "ShadowWaitsFull"]
ALL = SAFETY + ["NoWaitOnPureGfx", "NeverSaves"]
MODES = ["Off", "Shadow", "On"]

# (name, what it breaks, modes it runs in)
MUTATIONS = [
    ("MutNoSettle", "the read waits for nothing", ["On"]),
    ("MutComputeOnly", "W12-169a: only compute-lane buffers count; a direct producer an encoder split committed tears the read", ["On"]),
    ("MutForgetCopy", "a buffer copy, value-write blit or readback is not a producer", ["On"]),
    ("MutForgetUavDraw", "a draw whose shaders store is not a producer", ["On"]),
    ("MutForgetAlias", "an image store into a typed buffer view (aliased backing) is not a producer", ["On"]),
    ("MutForgetUnknown", "an RT build, MetalFX or skin fill (memory the op list does not name) is not a producer", ["On"]),
    ("MutForgetDirectDispatch", "a dispatch kept on the direct lane is not a producer", ["On"]),
    ("MutForgetCarry", "value writes, writebacks or readbacks a commit carries do not count", ["On"]),
    ("MutUnprovenSafe", "a commit with no proof (present, splash) counts as graphics-only", ["On"]),
    ("MutStaleVouch", "the proof is not consumed: a later unproven commit reuses it", ["On"]),
    ("MutSplitForgets", "after an encoder split the new buffer forgets the submission's writes", ["On"]),
    ("MutOpenForgets", "resuming the open buffer drops the proof of earlier submissions", ["On"]),
    ("MutTimeoutReads", "the read happens after the bounded wait gave up", ["On"]),
    ("MutWaitOpenBuffer", "the open buffer's reserved serial counts as a producer: the settle waits for itself", ["On"]),
    ("MutShadowTargets", "shadow waits for the targeted serial instead of keeping the full settle", ["Shadow"]),
    ("MutForgetAttach", "a CPU write attached to a committed graphics-only buffer does not promote it to a producer", ["On"]),
    ("MutAllWrite", "every direct buffer counts as a producer: graphics-only tails are waited for again", ["On"]),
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


def run(jar, work, mut, mode, fault, invariants, n=4, r=2):
    tag = f"{mut}_{mode}_{'fault' if fault else 'ok'}_{'_'.join(invariants) if len(invariants) == 1 else 'all'}"
    cfg = work / f"{tag}.cfg"
    flag = lambda b: "TRUE" if b else "FALSE"
    cfg.write_text(f'CONSTANTS Mut = "{mut}"\nMode = "{mode}"\nFault = {flag(fault)}\nN = {n}\nR = {r}\n'
                   "SPECIFICATION Spec\n" + "".join(f"INVARIANT {inv}\n" for inv in invariants))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4",
         "-metadir", str(work / f"states_{tag}"), "-config", str(cfg), "RtTargetedSettle.tla"],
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
    work = pathlib.Path(tempfile.mkdtemp(prefix="rt-targeted-settle-"))
    (work / "RtTargetedSettle.tla").write_text(SPEC)
    failed = False
    if not args.only or args.only == "Base":
        for mode in MODES:
            for fault in (False, True):
                label = f"{mode}{'+fault' if fault else ''}"
                # Safety, plus NoWaitOnPureGfx outside Off.
                checked = SAFETY + (["NoWaitOnPureGfx"] if mode == "On" else [])
                killed_by, clean, distinct, text = run(jar, work, "Base", mode, fault, checked)
                ok = clean and killed_by is None
                print(f"{'Base':24} {label:13} {'PASS' if ok else 'FAIL':8} {distinct}")
                if not ok:
                    failed = True
                    print(text[-4000:])
            # Witnesses: the full settle waits on graphics-only tails; the
            # targeted one waits less than the full one somewhere.
            for inv, want in (("NoWaitOnPureGfx", mode != "On"), ("NeverSaves", mode == "On")):
                if not want:
                    continue
                killed_by, clean, _, text = run(jar, work, "Base", mode, False, [inv])
                ok = killed_by == inv
                print(f"{'Base witness':24} {mode:13} {'PASS' if ok else 'FAIL':8} {inv} broken as expected" if ok
                      else f"{'Base witness':24} {mode:13} FAIL     {inv} not broken")
                failed |= not ok
    survived = 0
    for mut, what, modes in MUTATIONS:
        if args.only and args.only != mut:
            continue
        kills = []
        for mode in modes:
            for fault in (False, True):
                checked = SAFETY + (["NoWaitOnPureGfx"] if mode == "On" else [])
                killed_by, clean, _, text = run(jar, work, mut, mode, fault, checked)
                label = f"{mode}{'+fault' if fault else ''}"
                if killed_by:
                    kills.append(f"{label}:{killed_by}")
                elif not clean:
                    failed = True
                    print(f"{mut}: TLC did not finish on {label}\n{text[-4000:]}")
        verdict = "KILLED" if kills else "SURVIVED"
        survived += not kills
        print(f"{mut:24} {verdict:8} {', '.join(kills) or '-'}  ({what})")
    failed |= survived != 0
    if not args.only:
        print(f"mutations: {len(MUTATIONS) - survived}/{len(MUTATIONS)} killed")
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
