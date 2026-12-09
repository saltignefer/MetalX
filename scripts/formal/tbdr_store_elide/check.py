#!/usr/bin/env python3
"""TLC models of VICTORY_METAL_TBDR_STORE_ELIDE (metal_tbdr_store_elide.rs)
and VICTORY_METAL_TBDR_TRIM_COLOR (metal_tbdr_trim_color.rs, Loopy's
TrimColor, #5969 L7-A).

Writes the TLA+ modules and one config per run into a scratch directory
(TMPDIR) and runs TLC on each. The asset policy admits no .tla or .cfg file
in the repository, so the specs live here as text.

Every model state is one submission tail: a sequence of N ops (op alphabet
below) and a plane p. The planner operators mirror the Rust scans
(`store_verdict`, `load_undefined`); the semantics run the ops on a memory of
six planes with aliasing and record every value any op may observe.

  StoreSafe: if the planner finds p's store dead, running the ops after a
             pass that stored p and after one that left p (and the bytes of
             every alias of p) as garbage observes the same values, the
             submission end's read of every plane included.
  LoadSafe:  if the planner finds p undefined after the ops, the memory of
             p after them is the discard's undefined value.

The base run must find no error; each mutation must be killed (violated).

TrimColor (TRIM_SPEC): one render pass, C color slots and K draws; the
planner `trim_color_mask` drops the unwritten, uncleared slots of a pass
whose draws all have trimmed twins. TrimSafe: the trimmed pass is valid for
Metal and every draw read, slot memory and resolve destination equals the
whole pass's. Runs are named `trim_*`; witnesses (`trim_wit_*`) must be
violated: the trims they rule out are reachable.

Usage: check.py [--n N] [--c C] [--k K] [--jar tla2tools.jar] [--only NAME]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---- MODULE StoreElide ----
EXTENDS Naturals, Sequences, TLC
CONSTANTS N, Mut

\* Planes: texture t, resource r, mip l, plane pl (0 color/depth, 1 stencil).
\* x/xs: depth and stencil of one subresource; y: another mip of it;
\* v: another texture (a view) of its resource; w: another resource (a
\* wrapper) of its texture; z: unrelated.
Planes == {"x", "xs", "y", "v", "w", "z"}
P(n) == CASE n = "x"  -> [t |-> 1, r |-> 1, l |-> "m0", pl |-> 0]
          [] n = "xs" -> [t |-> 1, r |-> 1, l |-> "m0", pl |-> 1]
          [] n = "y"  -> [t |-> 1, r |-> 1, l |-> "m1", pl |-> 0]
          [] n = "v"  -> [t |-> 2, r |-> 1, l |-> "m0", pl |-> 0]
          [] n = "w"  -> [t |-> 1, r |-> 2, l |-> "m0", pl |-> 0]
          [] n = "z"  -> [t |-> 3, r |-> 3, l |-> "m0", pl |-> 0]

\* Plane::touches: the same plane, or one that may share its memory.
Touches(a, b) == a = b \/ ((P(a).t = P(b).t) # (P(a).r = P(b).r))
\* DiscardScope::covers.
Covers(s, n) == s.t = P(n).t /\ s.r = P(n).r /\ (s.sub = "all" \/ s.sub = P(n).l)

Ops ==
    {[k |-> "order"], [k |-> "other"]}
    \cup {[k |-> "draw", a |-> a, w |-> w] : a \in {"x", "v", "z"}, w \in BOOLEAN}
    \cup {[k |-> "adraw", a |-> a] : a \in {"x", "v", "z"}}
    \cup {[k |-> "clear", c |-> {q}, kp |-> {}] : q \in Planes}
    \cup {[k |-> "clear", c |-> {"x"}, kp |-> {"xs"}], [k |-> "clear", c |-> {"xs"}, kp |-> {"x"}]}
    \cup {[k |-> "clear", c |-> {}, kp |-> {q}] : q \in {"x", "v", "z"}}
    \cup {[k |-> "discard", t |-> 1, r |-> 1, sub |-> s] : s \in {"all", "m0", "m1"}}
    \cup {[k |-> "discard", t |-> 2, r |-> 1, sub |-> "all"], [k |-> "discard", t |-> 1, r |-> 2, sub |-> "all"]}

\* ---- The planner (metal_tbdr_store_elide.rs), with the mutation points ----
TouchesM(a, b) == IF Mut = "M4_alias_is_other" THEN a = b ELSE Touches(a, b)
CoversM(s, n) == IF Mut = "M6_discard_ignores_mip" THEN s.t = P(n).t /\ s.r = P(n).r ELSE Covers(s, n)
ClearedM(o, n) == IF Mut = "M10_clear_ignores_plane"
                  THEN \E q \in o.c : P(q).t = P(n).t /\ P(q).r = P(n).r /\ P(q).l = P(n).l
                  ELSE n \in o.c

RECURSIVE StoreDead(_, _, _)
StoreDead(ops, i, n) ==
    IF i > Len(ops) THEN Mut = "M5_end_is_dead"
    ELSE LET o == ops[i] IN
    CASE o.k = "discard" -> CoversM(o, n) \/ StoreDead(ops, i + 1, n)
      [] o.k = "order" -> StoreDead(ops, i + 1, n)
      [] o.k = "clear" ->
            IF ClearedM(o, n) \/ (Mut = "M3_partial_clear_overwrites" /\ n \in o.kp) THEN TRUE
            ELSE IF \E q \in o.c \cup o.kp : TouchesM(q, n) THEN FALSE
            ELSE StoreDead(ops, i + 1, n)
      [] o.k = "adraw" ->
            IF TouchesM(o.a, n) /\ Mut # "M9_attachment_draw_passes" THEN FALSE ELSE StoreDead(ops, i + 1, n)
      [] o.k = "draw" ->
            IF Mut = "M1_draw_passes" \/ (Mut = "M1b_unbound_draw_passes" /\ ~TouchesM(o.a, n))
            THEN StoreDead(ops, i + 1, n) ELSE FALSE
      [] o.k = "other" -> IF Mut = "M2_other_passes" THEN StoreDead(ops, i + 1, n) ELSE FALSE

\* load_undefined: the newest op before the load that decides.
RECURSIVE LoadUndef(_, _, _)
LoadUndef(ops, i, n) ==
    IF i = 0 THEN FALSE
    ELSE LET o == ops[i] IN
    CASE o.k = "discard" -> IF CoversM(o, n) THEN TRUE ELSE LoadUndef(ops, i - 1, n)
      [] o.k = "order" -> LoadUndef(ops, i - 1, n)
      [] o.k = "clear" ->
            IF \E q \in o.c \cup o.kp : TouchesM(q, n) /\ Mut # "L3_clear_passes" THEN FALSE ELSE LoadUndef(ops, i - 1, n)
      [] o.k = "adraw" -> IF TouchesM(o.a, n) THEN FALSE ELSE LoadUndef(ops, i - 1, n)
      [] o.k = "draw" ->
            IF (o.w /\ Mut # "L1_memory_writer_passes") \/ TouchesM(o.a, n) THEN FALSE ELSE LoadUndef(ops, i - 1, n)
      [] o.k = "other" -> IF Mut = "L2_other_passes" THEN LoadUndef(ops, i - 1, n) ELSE FALSE

\* ---- The semantics ----
\* Memory is a set of regions. Two distinct planes share a region exactly
\* when they touch (the worst case the planner's rule allows): x, xs and y
\* each share one region with the view v and one with the wrapper w.
Regions == {"rx", "rxv", "rxw", "rs", "rsv", "rsw", "ry", "ryv", "ryw", "rv", "rw", "rz"}
R(n) == CASE n = "x"  -> {"rx", "rxv", "rxw"}
          [] n = "xs" -> {"rs", "rsv", "rsw"}
          [] n = "y"  -> {"ry", "ryv", "ryw"}
          [] n = "v"  -> {"rv", "rxv", "rsv", "ryv"}
          [] n = "w"  -> {"rw", "rxw", "rsw", "ryw"}
          [] n = "z"  -> {"rz"}
RS(S) == UNION {R(n) : n \in S}
\* The overlap really is Plane::touches.
OverlapIsTouch == \A a, b \in Planes : (R(a) \cap R(b) # {}) <=> Touches(a, b)

\* Values are sequences of strings, so TLC compares any two.
Undef == <<"undef">>
Mix(v, i) == Append(v, "mix" \o ToString(i))
Restrict(m, S) == [g \in S |-> m[g]]

\* [m |-> memory after, ob |-> the bytes the op may observe].
Step(m, o, i) ==
    CASE o.k = "order" ->
            \* A1 (assumption check): a barrier that read all memory.
            [m |-> m, ob |-> IF Mut = "A1_order_reads" THEN m ELSE <<>>]
      [] o.k = "other" -> [m |-> [g \in Regions |-> Mix(m[g], i)], ob |-> m]
      \* Its shaders may sample any texture; it blends into (reads) its
      \* attachment, and with memory writes may write anything.
      [] o.k = "draw" -> [m |-> [g \in Regions |-> IF o.w \/ g \in R(o.a) THEN Mix(m[g], i) ELSE m[g]], ob |-> m]
      [] o.k = "adraw" -> [m |-> [g \in Regions |-> IF g \in R(o.a) THEN Mix(m[g], i) ELSE m[g]],
                           ob |-> Restrict(m, R(o.a))]
      \* A cleared plane is written whole without a read; a kept one is loaded and stored.
      [] o.k = "clear" -> [m |-> [g \in Regions |-> IF g \in RS(o.c) THEN <<"clr" \o ToString(i)>> ELSE m[g]],
                           ob |-> Restrict(m, RS(o.kp))]
      [] o.k = "discard" -> [m |-> [g \in Regions |-> IF \E q \in Planes : Covers(o, q) /\ g \in R(q) THEN Undef ELSE m[g]],
                             ob |-> <<>>]

RECURSIVE Run(_, _, _)
\* The observations of ops[i..], then of the submission's end (all memory:
\* present, readback, the next submission).
Run(ops, i, m) ==
    IF i > Len(ops) THEN <<m>>
    ELSE LET s == Step(m, ops[i], i) IN <<s.ob>> \o Run(ops, i + 1, s.m)

RECURSIVE Final(_, _, _)
Final(ops, i, m) == IF i > Len(ops) THEN m ELSE Final(ops, i + 1, Step(m, ops[i], i).m)

\* A pass ended with p in its tiles: its store wrote p's regions, or left
\* them as they were before the pass (garbage to the guest).
After(n, v) == [g \in Regions |-> IF g \in R(n) THEN <<v>> ELSE <<"init " \o g>>]
Start == [g \in Regions |-> <<"init " \o g>>]

VARIABLES ops, p
Init == ops \in [1..N -> Ops] /\ p \in {"x", "xs", "v"}
Next == UNCHANGED <<ops, p>>
Spec == Init /\ [][Next]_<<ops, p>>

StoreSafe == StoreDead(ops, 1, p) => Run(ops, 1, After(p, "stored")) = Run(ops, 1, After(p, "garbage"))
LoadSafe == LoadUndef(ops, Len(ops), p) => \A g \in R(p) : Final(ops, 1, Start)[g] = Undef
====
"""

TRIM_SPEC = r"""
------------------------------ MODULE TrimColor ------------------------------
(* L7-A VICTORY_METAL_TBDR_TRIM_COLOR (Resy compute-rest-and-l7-ab-prep.md §2.3).
   One render pass at 3000bdeb's encode point (metal_render.rs:7124 colour
   loop, :7158 omit_depth, :7169 inline_resolve). A state is one pass:
     bound   colour slots first_draw.targets binds, fmt their pixel formats;
     depth   a D/S attachment is bound; dclear a clear is folded into it;
     clears  colour slots with a folded clear (LoadActionClear);
     draws   1..K draws, each: w = pso.color_writes, dt = touches depth,
             tw = trimmed twin in the gate for this draw ("none" | "exact" |
             "foreign": keyed (pipeline, mask) but built for other formats),
             rd = slots the fragment reads back (framebuffer fetch);
     dtwin   the depthless twin of every draw is ready (OMIT_UNUSED_DS);
     res     slot of a ResolveUnread+Resolve right after the pass (0 = none).
   Planner: trim_color_mask(bound, written, folded, has_depth, twins_ready),
   all-or-nothing as in §2.3. A trimmed slot is pushed as None: no load, no
   store, its memory keeps the bytes it had before the pass.
   TrimSafe: the trimmed pass is valid for Metal (>=1 attachment, every draw's
   PSO formats = the pass's formats, 0 for an absent slot) and every observed
   value (draw reads, memory after, resolve destination) equals the untrimmed
   pass's.
   Mut ("none" = design):
     FoldedClear     a folded clear does not stop the trim;
     WrittenSlot     pso.color_writes is not looked at;
     LastAttachment  no ">= 1 attachment left" check;
     ForeignTwin     readiness = a twin for the mask exists, any formats;
     NoTwin          twin readiness not checked (draw keeps the full PSO);
     DepthBeforeOmit has_depth = depth bound, before omit_depth_attachment;
     ReadyFirstDraw  twin readiness checked for the first draw only;
     WrittenFirstDraw written = first draw's color_writes only;
     ResolveOnTrimmed inline_resolve folds into a trimmed slot (re-creates the
                     descriptor instead of `pass.colors[slot].as_mut()?`);
     A_Fetch         assumption check: a draw reads a slot it does not write. *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Mut, C, K

Slots == 1..C
Fmts == {1, 2}
TwinKinds == {"none", "exact", "foreign"}
ReadSets == IF Mut = "A_Fetch" THEN SUBSET Slots ELSE {{}}
Draw == [w : SUBSET Slots, dt : BOOLEAN, tw : TwinKinds, rd : ReadSets]
Min(S) == CHOOSE x \in S : \A y \in S : x <= y

VARIABLES bound, fmt, depth, dclear, clears, draws, dtwin, res
vars == <<bound, fmt, depth, dclear, clears, draws, dtwin, res>>

Init == /\ bound \in SUBSET Slots
        /\ fmt \in [Slots -> Fmts]
        /\ depth \in BOOLEAN
        /\ bound # {} \/ depth
        /\ dclear \in (IF depth THEN BOOLEAN ELSE {FALSE})
        /\ clears \in SUBSET bound
        /\ draws \in UNION {[1..n -> Draw] : n \in 1..K}
        /\ dtwin \in BOOLEAN
        /\ res \in {0} \cup bound

Next == UNCHANGED vars
Spec == Init /\ [][Next]_vars

Ds == DOMAIN draws

\* ---- Planner, with the mutation points ----
\* omit_depth_attachment(enabled, colors = bound before the trim, clears, draws).
OmitDepth == depth /\ bound # {} /\ ~dclear /\ dtwin /\ \A i \in Ds : ~draws[i].dt
DepthLeft == depth /\ ~OmitDepth
HasDepthM == IF Mut = "DepthBeforeOmit" THEN depth ELSE DepthLeft
Written == UNION {draws[i].w : i \in Ds}
WrittenM == CASE Mut = "WrittenSlot" -> {}
              [] Mut = "WrittenFirstDraw" -> draws[1].w
              [] OTHER -> Written
ClearsM == IF Mut = "FoldedClear" THEN {} ELSE clears
Cand == {s \in bound : s \notin WrittenM /\ s \notin ClearsM}
LeavesOne(m) == (bound \ m) # {} \/ HasDepthM
TwinReady(i) == CASE Mut = "ForeignTwin" -> draws[i].tw # "none"
                  [] Mut = "NoTwin" -> TRUE
                  [] Mut = "ReadyFirstDraw" -> i # 1 \/ draws[i].tw = "exact"
                  [] OTHER -> draws[i].tw = "exact"
Mask == IF /\ Cand # {}
           /\ (Mut = "LastAttachment" \/ LeavesOne(Cand))
           /\ \A i \in Ds : TwinReady(i)
        THEN Cand ELSE {}

\* ---- Encode ----
Attached(m) == bound \ m
PassFmt(m) == [s \in Slots |-> IF s \in Attached(m) THEN fmt[s] ELSE 0]
\* live_variant keyed on bound colours (pipelines.rs:48, apply_bound_formats).
FullPso == [s \in Slots |-> IF s \in bound THEN fmt[s] ELSE 0]
\* A twin built for another format set of the same pipeline and mask.
Foreign(m) == [s \in Slots |-> IF s \in Attached(m) THEN 3 - fmt[s] ELSE 0]
PsoFmt(i, m) ==
  IF m = {} \/ draws[i].tw = "none" THEN FullPso
  ELSE IF draws[i].tw = "exact" THEN PassFmt(m) ELSE Foreign(m)
Valid(m) == /\ Attached(m) # {} \/ DepthLeft
            /\ \A i \in Ds : PsoFmt(i, m) = PassFmt(m)

\* ---- Semantics ----
Undef == "undef"
ToStr(i) == IF i = 1 THEN "1" ELSE IF i = 2 THEN "2" ELSE "3"
Tile0(m) == [s \in bound |-> IF s \in m THEN Undef ELSE IF s \in clears THEN "clr" ELSE "old"]
RECURSIVE Shade(_, _, _)
\* <<tile after draws i.., observations of draws i..>>
Shade(m, i, tile) ==
  IF i > Len(draws) THEN <<tile, <<>>>>
  ELSE LET d == draws[i]
           ob == [s \in d.rd |-> IF s \in Attached(m) THEN tile[s] ELSE Undef]
           t2 == [s \in bound |-> IF s \in d.w \cap Attached(m) THEN "d" \o ToStr(i) ELSE tile[s]]
           rest == Shade(m, i + 1, t2)
       IN <<rest[1], <<ob>> \o rest[2]>>
Mem(m) == LET tile == Shade(m, 1, Tile0(m))[1]
          IN [s \in bound |-> IF s \in m THEN "old" ELSE tile[s]]
\* inline_resolve: folded only when pass.colors[res] is Some (merge_plan.rs:31);
\* otherwise the Resolve op runs after the pass and reads memory.
Inlined(m) == res # 0 /\ (res \in Attached(m) \/ Mut = "ResolveOnTrimmed")
Dst(m) == IF res = 0 THEN "none"
          ELSE IF Inlined(m) THEN Shade(m, 1, Tile0(m))[1][res]
          ELSE Mem(m)[res]
Obs(m) == <<Shade(m, 1, Tile0(m))[2], Mem(m), Dst(m)>>

\* ---- Properties ----
BaseValid == Valid({})
TrimSafe == Valid(Mask) /\ Obs(Mask) = Obs({})
\* Witnesses, expected to FAIL.
NeverTrims == Mask = {}
NeverTrimsAllColours == ~(Mask = bound /\ bound # {})
NeverTrimsResolveSource == res \notin Mask
=============================================================================
"""

# Each run: (name, invariant, expect violation). The base run checks both.
RUNS = [
    ("base", None, False),
    ("M1_draw_passes", "StoreSafe", True),
    ("M1b_unbound_draw_passes", "StoreSafe", True),
    ("M2_other_passes", "StoreSafe", True),
    ("M3_partial_clear_overwrites", "StoreSafe", True),
    ("M4_alias_is_other", "StoreSafe", True),
    ("M5_end_is_dead", "StoreSafe", True),
    ("M6_discard_ignores_mip", "StoreSafe", True),
    ("M9_attachment_draw_passes", "StoreSafe", True),
    ("M10_clear_ignores_plane", "StoreSafe", True),
    ("A1_order_reads", "StoreSafe", True),
    ("L1_memory_writer_passes", "LoadSafe", True),
    ("L2_other_passes", "LoadSafe", True),
    ("L3_clear_passes", "LoadSafe", True),
    ("M4_alias_is_other", "LoadSafe", True),
    ("M6_discard_ignores_mip", "LoadSafe", True),
]


# TrimColor runs: (name, Mut, invariants, expect violation). Loopy's table.
TRIM_RUNS = [
    ("trim_design", "none", ["BaseValid", "TrimSafe"], False),
    ("trim_FoldedClear", "FoldedClear", ["TrimSafe"], True),
    ("trim_WrittenSlot", "WrittenSlot", ["TrimSafe"], True),
    ("trim_LastAttachment", "LastAttachment", ["TrimSafe"], True),
    ("trim_ForeignTwin", "ForeignTwin", ["TrimSafe"], True),
    ("trim_NoTwin", "NoTwin", ["TrimSafe"], True),
    ("trim_DepthBeforeOmit", "DepthBeforeOmit", ["TrimSafe"], True),
    ("trim_ReadyFirstDraw", "ReadyFirstDraw", ["TrimSafe"], True),
    ("trim_WrittenFirstDraw", "WrittenFirstDraw", ["TrimSafe"], True),
    ("trim_ResolveOnTrimmed", "ResolveOnTrimmed", ["TrimSafe"], True),
    ("trim_A_Fetch", "A_Fetch", ["TrimSafe"], True),
    ("trim_wit_never_trims", "none", ["NeverTrims"], True),
    ("trim_wit_all_colours", "none", ["NeverTrimsAllColours"], True),
    ("trim_wit_resolve_source", "none", ["NeverTrimsResolveSource"], True),
]


def find_jar(arg):
    if arg:
        return arg
    if os.environ.get("TLA2TOOLS_JAR"):
        return os.environ["TLA2TOOLS_JAR"]
    for root in ("/work", os.path.expanduser("~")):
        for path in pathlib.Path(root).glob("**/tla2tools*.jar"):
            return str(path)
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def run(jar, work, name, invariant, n):
    cfg = work / f"{name}_{invariant or 'all'}.cfg"
    invariants = [invariant] if invariant else ["OverlapIsTouch", "StoreSafe", "LoadSafe"]
    cfg.write_text(f'CONSTANTS N = {n}\nMut = "{name}"\nSPECIFICATION Spec\n'
                   + "".join(f"INVARIANT {inv}\n" for inv in invariants))
    states = work / f"states_{name}_{invariant or 'all'}"
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4", "-deadlock",
         "-metadir", str(states), "-config", str(cfg), "StoreElide.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    violated = "is violated" in text
    clean = "No error has been found" in text
    distinct = next((line for line in text.splitlines() if "distinct states found" in line), "")
    return violated, clean, distinct, text


def run_trim(jar, work, name, mut, invariants, c, k):
    cfg = work / f"{name}.cfg"
    cfg.write_text(f'SPECIFICATION Spec\nCONSTANTS Mut = "{mut}"\nC = {c}\nK = {k}\n'
                   + "".join(f"INVARIANT {inv}\n" for inv in invariants))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4", "-deadlock",
         "-metadir", str(work / f"states_{name}"), "-config", str(cfg), "TrimColor.tla"],
        cwd=work, capture_output=True, text=True, timeout=3600)
    text = out.stdout + out.stderr
    violated = "is violated" in text
    clean = "No error has been found" in text
    distinct = next((line for line in text.splitlines() if "distinct states found" in line), "")
    return violated, clean, distinct, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=4, help="ops per submission tail (base run)")
    parser.add_argument("--mutant-n", type=int, default=3, help="ops per tail for the mutants")
    parser.add_argument("--c", type=int, default=3, help="TrimColor color slots (design run)")
    parser.add_argument("--mutant-c", type=int, default=2, help="TrimColor color slots for mutants and witnesses")
    parser.add_argument("--k", type=int, default=2, help="TrimColor draws per pass")
    parser.add_argument("--jar")
    parser.add_argument("--only")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="tbdr-store-elide-"))
    (work / "StoreElide.tla").write_text(SPEC)
    (work / "TrimColor.tla").write_text(TRIM_SPEC)
    failed = False
    for name, invariant, expect_violation in RUNS:
        if args.only and args.only != name:
            continue
        n = args.mutant_n if expect_violation else args.n
        violated, clean, distinct, text = run(jar, work, name, invariant, n)
        ok = violated if expect_violation else (clean and not violated)
        verdict = ("KILLED" if violated else "SURVIVED") if expect_violation else ("PASS" if ok else "FAIL")
        print(f"{name:32} {invariant or 'Overlap+Store+Load':18} N={n} {verdict:8} {distinct.strip()}")
        if not ok:
            failed = True
            print(text[-3000:])
    for name, mut, invariants, expect_violation in TRIM_RUNS:
        if args.only and args.only != name:
            continue
        c = args.mutant_c if expect_violation else args.c
        violated, clean, distinct, text = run_trim(jar, work, name, mut, invariants, c, args.k)
        ok = violated if expect_violation else (clean and not violated)
        verdict = ("KILLED" if violated else "SURVIVED") if expect_violation else ("PASS" if ok else "FAIL")
        print(f"{name:32} {' '.join(invariants):18} C={c} K={args.k} {verdict:8} {distinct.strip()}")
        if not ok:
            failed = True
            print(text[-3000:])
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
