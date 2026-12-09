#!/usr/bin/env python3
"""TLC model of VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS (W12-194,
crates/victory-gpu/src/backend/metal_render/uav_in_pass.rs and the run
planner in metal_render/merge_plan.rs, metal_submit_plan.rs
`enclose_readonly_draws_refusing_into`).

Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each. The asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text.

A state is one submission: N ops from the alphabet below, restricted to the
traces a D3D12 title may record (`Legal`: every conflicting pair of accesses
has a barrier that names the resource between them). Two executions:

  Seq:   the D3D12 meaning, op by op, every write visible at once.
  Metal: the planner's order (runs of read-only draws of one target set
         merged across the gap barriers it may cross; one barrier hoisted
         before the run and repeated after it), executed as Metal does:
         consecutive draws of one target set share a render pass whose
         color and depth attachments live in tile memory (loaded at the
         start, stored at the end); a shader reads the stored (DRAM) value
         of any texture; a sample of the depth attachment in a pass that
         writes it is undefined (Apple GPUs, either order); a shader store
         to a buffer or image becomes visible only past the next barrier.

  Same:  both executions observe the same value at every op (every read by
         a draw, copy or readback) and leave the same memory (the
         submission's end: present, readback, the next submission).

This covers RAW, WAR and WAW across vertex/fragment stages (one draw does
all its stages), buffer UAVs, image UAVs of a sibling mip, render targets,
the depth-stencil attachment and its alias views, copies and readbacks.
Lost writes show as a differing final memory.

`base` (lever off) and `lifted` (lever on) must pass, `base` also never
merging across a barrier that names an attachment (`NoNamedMerge`);
`W1_lever_reaches` must find the lever's merge (a witness); every mutation
must be killed. `A1_color_contract` drops the one title contract the lever
relies on beyond the base rule (no draw samples the color subresource it
renders to) and must be violated.

Usage: check.py [--n N] [--mutant-n N] [--jar tla2tools.jar] [--only NAME]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---- MODULE UavInPass ----
EXTENDS Naturals, Sequences, TLC
CONSTANTS N, Mut, Lift, Alpha
\* ops: the submission; lb: the op that opens its second command list (0: one list).
VARIABLES ops, lb

\* Draw kinds. Every draw but "dX" renders (blends) into color attachment A
\* (subresource 0) with depth-stencil attachment Z; "dX" renders elsewhere.
\* wd: writes Z's depth plane. sd: samples Z's depth plane directly
\* ("direct") or through another view of its resource ("wrapper").
\* wU / rU: stores to / loads buffer U. wM / sM: image store to / sample of
\* mip 1 of A's resource (M). sT: samples T, a resource placed over A's
\* memory (an alias). sA: samples A subresource 0 (only under
\* A1_color_contract). xA: "dX" samples A. ws: writes Z's stencil plane
\* (S) through a view whose depth is read-only, so it may sample depth
\* ("dWS", W12-194b). rf: its list set stencil reference 7 before it ("dR").
Dr(k, wd, sd, wU, rU, wM, sM, sT, sA) ==
    [k |-> k, wd |-> wd, sd |-> sd, wU |-> wU, rU |-> rU, wM |-> wM, sM |-> sM, sT |-> sT, sA |-> sA,
     ws |-> FALSE, rf |-> FALSE]
D0 == Dr("d0", FALSE, "no", FALSE, FALSE, FALSE, FALSE, FALSE, FALSE)
DW == Dr("dW", TRUE, "no", FALSE, FALSE, FALSE, FALSE, FALSE, FALSE)
DS == Dr("dS", FALSE, "direct", FALSE, FALSE, FALSE, FALSE, FALSE, FALSE)
\* Alpha "core": the full alphabet in one list. Alpha "lists": a few kinds
\* in two command lists (a boundary before op lb) with stencil reference.
Draws ==
    IF Alpha = "lists" THEN {D0, DW, DS, [D0 EXCEPT !.k = "dR", !.rf = TRUE]}
    ELSE {
    D0, DW, DS,
    Dr("dSW", FALSE, "wrapper", FALSE, FALSE, FALSE, FALSE, FALSE, FALSE),
    Dr("dU",  FALSE, "no",      TRUE,  FALSE, FALSE, FALSE, FALSE, FALSE),
    Dr("dRU", FALSE, "no",      FALSE, TRUE,  FALSE, FALSE, FALSE, FALSE),
    Dr("dM",  FALSE, "no",      FALSE, FALSE, TRUE,  FALSE, FALSE, FALSE),
    Dr("dSM", FALSE, "no",      FALSE, FALSE, FALSE, TRUE,  FALSE, FALSE),
    Dr("dT",  FALSE, "no",      FALSE, FALSE, FALSE, FALSE, TRUE,  FALSE),
    Dr("dX",  FALSE, "no",      FALSE, FALSE, FALSE, FALSE, FALSE, FALSE),
    [DS EXCEPT !.k = "dWS", !.ws = TRUE]}
    \cup (IF Mut = "A1_color_contract" THEN {Dr("dA", FALSE, "no", FALSE, FALSE, FALSE, FALSE, FALSE, TRUE)} ELSE {})
\* Barriers: transitions or UAV barriers naming A's resource, Z's resource or
\* U; a UAV barrier naming no resource ("bAny"); a batch naming A's
\* resource with a UAV barrier naming none ("bAU", W12-194b); an aliasing
\* barrier, list join or console sync ("bW", BarrierScope::all).
Barriers == {[k |-> b] : b \in IF Alpha = "lists" THEN {"bA", "bZ", "bAny"} ELSE {"bA", "bZ", "bU", "bAny", "bAU", "bW"}}
\* Other ops: a copy or readback of A; a dispatch or copy writing U.
Others == IF Alpha = "lists" THEN {[k |-> "cA"]} ELSE {[k |-> "cA"], [k |-> "cU"]}
Ops == Draws \cup Barriers \cup Others

IsDraw(o) == o.k \in {"d0", "dW", "dS", "dSW", "dU", "dRU", "dM", "dSM", "dT", "dX", "dA", "dWS", "dR"}
IsBar(o) == o.k \in {"bA", "bZ", "bU", "bAny", "bAU", "bW"}
\* Renders into A and Z.
OnA(o) == IsDraw(o) /\ o.k # "dX"
Samples(o) == IsDraw(o) /\ o.sd # "no"

\* ---- The title's contract (D3D12): a barrier naming the resource between
\* every two conflicting accesses ----
WritesZ(o) == IsDraw(o) /\ o.wd
ReadsZ(o) == Samples(o)
WritesA(o) == OnA(o)
\* Reads of A's contents outside the pass that renders it.
ReadsA(o) == o.k \in {"dX", "cA"} \/ (IsDraw(o) /\ o.sA)
WritesU(o) == (IsDraw(o) /\ o.wU) \/ o.k = "cU"
ReadsU(o) == IsDraw(o) /\ o.rU
WritesM(o) == IsDraw(o) /\ o.wM
ReadsM(o) == IsDraw(o) /\ o.sM
ReadsT(o) == IsDraw(o) /\ o.sT
Names(b, r) == b.k = "bW" \/ CASE r = "A" -> b.k \in {"bA", "bAU"}
                                [] r = "Z" -> b.k = "bZ"
                                [] r = "U" -> b.k \in {"bU", "bAny", "bAU"}
                                [] r = "M" -> b.k \in {"bA", "bAU"}
                                [] r = "T" -> FALSE
Conflict(a, b, r) ==
    CASE r = "Z" -> (WritesZ(a) /\ ReadsZ(b)) \/ (ReadsZ(a) /\ WritesZ(b))
      [] r = "A" -> (WritesA(a) /\ ReadsA(b)) \/ (ReadsA(a) /\ WritesA(b))
      [] r = "U" -> (WritesU(a) /\ (ReadsU(b) \/ WritesU(b))) \/ (ReadsU(a) /\ WritesU(b))
      [] r = "M" -> (WritesM(a) /\ (ReadsM(b) \/ WritesM(b))) \/ (ReadsM(a) /\ WritesM(b))
      [] r = "T" -> (WritesA(a) /\ ReadsT(b)) \/ (ReadsT(a) /\ WritesA(b))
Ordered(s, i, j, r) == \E m \in (i + 1)..(j - 1) : IsBar(s[m]) /\ Names(s[m], r)
\* A draw that samples its own color subresource is illegal; A1 lets it do
\* so after a barrier naming A, as a title that broke the contract would.
SelfLegal(o) == ~(IsDraw(o) /\ o.sA) \/ Mut = "A1_color_contract"
Legal(s) ==
    /\ \A i \in 1..N : SelfLegal(s[i])
    /\ \A i, j \in 1..N : i < j => \A r \in {"A", "Z", "U", "M", "T"} : Conflict(s[i], s[j], r) => Ordered(s, i, j, r)
    \* A1: dA reads A as left by earlier draws of the same target set.
    /\ \A i, j \in 1..N : (i < j /\ OnA(s[i]) /\ IsDraw(s[j]) /\ s[j].sA) => Ordered(s, i, j, "A")

\* The command list of op i: a boundary opens list 1 at op lb (0: none).
List(i) == IF lb # 0 /\ i >= lb THEN 1 ELSE 0

\* ---- The planner (enclose_readonly_draws_refusing_into + merge_plan) ----
ReadOnly(o) == OnA(o)
    /\ (~o.wU \/ Mut = "M4_member_buffer_writer")
    /\ (~o.wM \/ Mut = "M14_member_image_writer")
RunHead(o) == IF Mut = "M12_writer_head" THEN OnA(o) ELSE OnA(o) /\ ~o.wU /\ ~o.wM
SamplesM(o) == CASE Mut = "M10_wrapper_not_sample" -> o.sd = "direct"
                [] Mut = "M19_excuse_stencil_sampler" -> Samples(o) /\ ~o.ws
                [] OTHER -> Samples(o)
\* MergeDraw::writes_depth: depth or stencil of the attachment.
WritesDS(o) == o.wd \/ o.ws
\* RunDepth after the head (and, M13, nothing else).
Rec(st, o) == [wrote |-> st.wrote \/ WritesDS(o), sampled |-> st.sampled \/ SamplesM(o)]
\* barrier_merge_in_run: a read-only member of the head's targets, no depth
\* writer with a sampler of the attachment in one run, either order.
Joins(st, o) ==
    /\ OnA(o)
    /\ ReadOnly(o)
    /\ CASE Mut = "M2_no_depth_rule" -> TRUE
         [] Mut = "M3_one_way_depth_rule" -> ~(SamplesM(o) /\ st.wrote)
         [] OTHER -> ~(SamplesM(o) /\ st.wrote) /\ ~(WritesDS(o) /\ st.sampled)
\* The crossing rule: the base rule crosses barriers naming no attachment
\* of a read-only run; the lever also crosses those naming one, unless the
\* barrier names no resource in particular.
Crosses(o, lift) ==
    \/ o.k \in {"bU", "bAny"}
    \/ (lift /\ o.k \in {"bA", "bZ"})
    \/ (lift /\ Mut = "M16_mixed_lifted" /\ o.k = "bAU")
    \/ (Mut = "M1_lift_whole" /\ o.k = "bW")
    \/ (Mut = "M5_cross_other" /\ o.k = "cA")
IsGap(o) == IsBar(o) \/ (Mut = "M5_cross_other" /\ o.k = "cA")

RECURSIVE FirstNonGap(_, _)
FirstNonGap(s, j) == IF j > N THEN j ELSE IF IsGap(s[j]) THEN FirstNonGap(s, j + 1) ELSE j

RECURSIVE Ext(_, _, _, _, _, _)
\* [end |-> the op after the run, draws |-> its draws, marker |-> 0 or the
\* first barrier of its last crossed gap].
Ext(s, j, st, draws, marker, lift) ==
    IF j > N THEN [end |-> j, draws |-> draws, marker |-> marker]
    ELSE IF Joins(st, s[j]) THEN Ext(s, j + 1, IF Mut = "M13_head_only" THEN st ELSE Rec(st, s[j]), Append(draws, j), marker, lift)
    ELSE LET g == FirstNonGap(s, j) IN
         IF g = j \/ g > N \/ ~Joins(st, s[g]) \/ ~(\A b \in j..(g - 1) : Crosses(s[b], lift))
         THEN [end |-> j, draws |-> draws, marker |-> marker]
         ELSE Ext(s, g + 1, IF Mut = "M13_head_only" THEN st ELSE Rec(st, s[g]), Append(draws, g), j, lift)

\* A gap between draws a < b of a run that a barrier naming an attachment
\* separates.
LiftedGap(s, a, b) == \E m \in (a + 1)..(b - 1) : s[m].k \in {"bA", "bZ", "bAU"}
\* uav_in_pass (scan_gaps): a run with a lifted gap stays in one list from
\* its head to its last draw, since the barrier it hoists lands before the
\* head. The lever lifts a run whole or not at all (`approved`): a run it
\* refuses is the base rule's. M20 checks the lifted gaps alone.
RunListOk(s, r) == CASE Mut = "M18_no_list_rule" -> TRUE
    [] Mut = "M20_gap_list_rule" ->
        \A x \in 1..(Len(r.draws) - 1) : LET a == r.draws[x]  b == r.draws[x + 1] IN
            LiftedGap(s, a, b) => \A m \in a..b : List(m) = List(a)
    [] OTHER ->
        (\E x \in 1..(Len(r.draws) - 1) : LiftedGap(s, r.draws[x], r.draws[x + 1]))
            => \A m \in r.draws[1]..r.draws[Len(r.draws)] : List(m) = List(r.draws[1])

HeadState(o) == IF Mut = "M15_head_not_recorded" THEN [wrote |-> FALSE, sampled |-> FALSE]
                ELSE Rec([wrote |-> FALSE, sampled |-> FALSE], o)

RECURSIVE Range(_, _)
Range(i, j) == IF i >= j THEN <<>> ELSE <<i>> \o Range(i + 1, j)

RECURSIVE Plan(_, _)
Plan(s, i) ==
    IF i > N THEN <<>>
    ELSE IF ~RunHead(s[i]) THEN <<i>> \o Plan(s, i + 1)
    ELSE LET lifted == Ext(s, i + 1, HeadState(s[i]), <<i>>, 0, Lift)
             r == IF RunListOk(s, lifted) THEN lifted ELSE Ext(s, i + 1, HeadState(s[i]), <<i>>, 0, FALSE) IN
         IF r.marker = 0 THEN Range(i, r.end) \o Plan(s, r.end)
         ELSE IF Mut = "M6_marker_after_only" THEN r.draws \o <<r.marker>> \o Plan(s, r.end)
         ELSE IF Mut = "M9_drop_marker" THEN r.draws \o Plan(s, r.end)
         ELSE <<r.marker>> \o r.draws \o <<r.marker>> \o Plan(s, r.end)

\* ---- Executions ----
\* Memory: A, Z (attachments), M, U; T is A's memory. Values are
\* sequences of writer ids (a blend or depth test reads the old value).
Init0 == [A |-> <<"A0">>, Z |-> <<"Z0">>, S |-> <<"S0">>, M |-> <<"M0">>, U |-> <<"U0">>]
NoObs == [i \in 1..N |-> <<>>]

\* What op i observes, given the memory a shader or copy reads (rd), the
\* depth value its sample returns (z) and the stencil reference it tests
\* against (ref).
Obs(o, rd, z, ref) ==
    <<IF Samples(o) THEN z ELSE <<>>,
      IF ReadsU(o) THEN rd.U ELSE <<>>,
      IF ReadsM(o) THEN rd.M ELSE <<>>,
      IF ReadsT(o) \/ ReadsA(o) THEN rd.A ELSE <<>>,
      IF IsDraw(o) THEN ref ELSE 0>>

\* A draw records stencil reference 7 if its list set it before it, else
\* none: the list default 0.
SetsRef(s, i) == \E j \in 1..i : List(j) = List(i) /\ IsDraw(s[j]) /\ s[j].rf

\* Shader and copy writes to memory (not attachments).
W(i) == "w" \o ToString(i)
Writes(m, o, i) == [m EXCEPT !.U = IF WritesU(o) THEN <<W(i)>> ELSE @, !.M = IF WritesM(o) THEN <<W(i)>> ELSE @]

RECURSIVE SeqRun(_, _, _, _)
SeqRun(s, i, m, ob) ==
    IF i > N THEN [m |-> m, ob |-> ob]
    ELSE LET o == s[i]
             ob2 == IF IsBar(o) THEN ob ELSE [ob EXCEPT ![i] = Obs(o, m, m.Z, IF SetsRef(s, i) THEN 7 ELSE 0)]
             m1 == Writes(m, o, i)
             m2 == [m1 EXCEPT !.A = IF OnA(o) THEN Append(@, W(i)) ELSE @, !.Z = IF WritesZ(o) THEN Append(@, W(i)) ELSE @,
                              !.S = IF IsDraw(o) /\ o.ws THEN Append(@, W(i)) ELSE @]
         IN SeqRun(s, i + 1, m2, ob2)

\* Metal: p is the planned order; e = [mem, vis, tA, tZ, tS, ref, ob]. mem
\* holds every write; vis what shaders and copies see (shader writes become
\* visible at a barrier); tA/tZ/tS the tiles of the open pass; ref its
\* encoder's stencil reference (0 in a new encoder). A draw that records
\* none sets 0 (list_dynamic_state); M17 keeps the encoder's.
InPass(s, p, k) == k >= 1 /\ k <= Len(p) /\ OnA(s[p[k]])
RECURSIVE PassEnd(_, _, _)
PassEnd(s, p, k) == IF InPass(s, p, k + 1) THEN PassEnd(s, p, k + 1) ELSE k
RECURSIVE PassStart(_, _, _)
PassStart(s, p, k) == IF InPass(s, p, k - 1) THEN PassStart(s, p, k - 1) ELSE k
PassWritesZ(s, p, k) == \E q \in PassStart(s, p, k)..PassEnd(s, p, k) : WritesZ(s[p[q]])

RECURSIVE Run(_, _, _, _)
Run(s, p, k, e) ==
    IF k > Len(p) THEN e
    ELSE LET i == p[k]
             o == s[i]
             start == OnA(o) /\ ~InPass(s, p, k - 1)
             finish == OnA(o) /\ ~InPass(s, p, k + 1)
             tA == IF start THEN e.mem.A ELSE e.tA
             tZ == IF start THEN e.mem.Z ELSE e.tZ
             tS == IF start THEN e.mem.S ELSE e.tS
             ref == IF SetsRef(s, i) THEN 7 ELSE IF Mut = "M17_no_reset" /\ ~start THEN e.ref ELSE 0
             \* A shader reads stored memory: A and Z as last stored.
             rd == [A |-> e.mem.A, Z |-> e.mem.Z, M |-> e.vis.M, U |-> e.vis.U]
             z == IF OnA(o) /\ PassWritesZ(s, p, k) THEN <<"undef">> ELSE e.mem.Z
             ob == IF IsBar(o) THEN e.ob ELSE [e.ob EXCEPT ![i] = Obs(o, rd, z, ref)]
             tA2 == IF OnA(o) THEN Append(tA, W(i)) ELSE tA
             tZ2 == IF WritesZ(o) THEN Append(tZ, W(i)) ELSE tZ
             tS2 == IF IsDraw(o) /\ o.ws THEN Append(tS, W(i)) ELSE tS
             mem1 == Writes(e.mem, o, i)
             mem2 == IF finish THEN [mem1 EXCEPT !.A = tA2, !.Z = tZ2, !.S = tS2] ELSE mem1
             vis == IF IsBar(o) THEN mem2 ELSE e.vis
         IN Run(s, p, k + 1, [mem |-> mem2, vis |-> vis, tA |-> tA2, tZ |-> tZ2, tS |-> tS2,
                              ref |-> IF OnA(o) THEN ref ELSE e.ref, ob |-> ob])

Init == ops \in [1..N -> Ops] /\ lb \in (IF Alpha = "lists" THEN 0..N ELSE {0}) /\ Legal(ops)
Next == UNCHANGED <<ops, lb>>
Spec == Init /\ [][Next]_<<ops, lb>>

Same ==
    LET seq == SeqRun(ops, 1, Init0, NoObs)
        met == Run(ops, Plan(ops, 1), 1, [mem |-> Init0, vis |-> Init0, tA |-> <<>>, tZ |-> <<>>, tS |-> <<>>, ref |-> 0, ob |-> NoObs])
    IN seq.ob = met.ob /\ seq.m = met.mem
\* The plan drops only barriers and keeps every other op once.
Kept == LET p == Plan(ops, 1) IN
    \A i \in 1..N : ~IsBar(ops[i]) => Cardinality({k \in 1..Len(p) : p[k] = i}) = 1
\* Two draws adjacent in the plan that a barrier naming an attachment
\* separated: the lever's merge. The base rule never makes one
\* (`base` checks it); the lever must reach one (`W1_lever_reaches`).
\* Two draws adjacent in the plan that a barrier of kinds `ks` separated.
MergedAcross(ks, pair(_, _)) == LET p == Plan(ops, 1) IN
    \E k \in 1..(Len(p) - 1) : OnA(ops[p[k]]) /\ OnA(ops[p[k + 1]]) /\ p[k] < p[k + 1]
        /\ pair(p[k], p[k + 1]) /\ \E b \in (p[k] + 1)..(p[k + 1] - 1) : ops[b].k \in ks
AnyPair(a, b) == TRUE
NoNamedMerge == ~MergedAcross({"bA", "bZ", "bAU"}, AnyPair)
\* The lever never lifts a batch with a UAV barrier naming no resource.
NoMixedLift == ~MergedAcross({"bAU"}, AnyPair)
\* Nor a gap that spans a command-list boundary.
OtherList(a, b) == \E m \in a..b : List(m) # List(a)
NoListLift == ~MergedAcross({"bA", "bZ", "bAU"}, OtherList)
\* A barrier naming an attachment never moves past a draw of another list
\* (only the lever moves one: hoisted before its head, or kept after its run).
Named(o) == o.k \in {"bA", "bZ", "bAU"}
NoListHoist == LET p == Plan(ops, 1) IN
    ~\E k, l \in 1..Len(p) : k < l /\ List(p[k]) # List(p[l])
        /\ ((Named(ops[p[k]]) /\ IsDraw(ops[p[l]]) /\ p[l] < p[k])
            \/ (IsDraw(ops[p[k]]) /\ Named(ops[p[l]]) /\ p[k] > p[l]))
\* The lever never merges a draw writing stencil and sampling depth with
\* another draw (W2_stencil_run_reaches must find one).
StencilPair(a, b) == ops[a].ws \/ ops[b].ws
NoStencilRun == ~MergedAcross({"bA", "bZ"}, StencilPair)
====
"""

# (name, Lift, expect violation, alphabet, invariants[, N]): a run without
# its own N runs at --n if it must pass, else at --mutant-n. M5 needs five
# ops: a copy of A between two draws of the run is legal only with a
# barrier naming A on each side (d bA cA bA d).
SOUND = ["Same", "Kept"]
RUNS = [
    ("base", False, False, "core", SOUND + ["NoNamedMerge"]),
    ("lifted", True, False, "core", SOUND + ["NoMixedLift"]),
    ("base_lists", False, False, "lists", SOUND + ["NoNamedMerge", "NoListHoist"]),
    ("lifted_lists", True, False, "lists", SOUND + ["NoListLift", "NoListHoist"]),
    ("W1_lever_reaches", True, True, "core", ["NoNamedMerge"]),
    ("W2_stencil_run_reaches", True, True, "core", ["NoStencilRun"]),
    ("M1_lift_whole", True, True, "core", SOUND),
    ("M2_no_depth_rule", True, True, "core", SOUND),
    ("M3_one_way_depth_rule", True, True, "core", SOUND),
    ("M4_member_buffer_writer", True, True, "core", SOUND),
    ("M5_cross_other", True, True, "core", SOUND, 5),
    ("M6_marker_after_only", True, True, "core", SOUND),
    ("M9_drop_marker", True, True, "core", SOUND),
    ("M10_wrapper_not_sample", True, True, "core", SOUND),
    ("M12_writer_head", True, True, "core", SOUND),
    ("M13_head_only", True, True, "core", SOUND),
    ("M14_member_image_writer", True, True, "core", SOUND),
    ("M15_head_not_recorded", True, True, "core", SOUND),
    ("M16_mixed_lifted", True, True, "core", SOUND + ["NoMixedLift"]),
    ("M17_no_reset", True, True, "lists", SOUND),
    ("M18_no_list_rule", True, True, "lists", SOUND + ["NoListLift"]),
    ("M19_excuse_stencil_sampler", True, True, "core", SOUND),
    ("M20_gap_list_rule", True, True, "lists", SOUND + ["NoListHoist"]),
    ("A1_color_contract", True, True, "core", SOUND),
]


def find_jar(arg):
    for path in (arg, os.environ.get("TLA2TOOLS_JAR"), os.path.expanduser("~/formal/tla2tools.jar")):
        if path and os.path.exists(path):
            return path
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def run(jar, work, name, lift, n, alpha, invariants):
    cfg = work / f"{name}.cfg"
    cfg.write_text(f'CONSTANTS N = {n}\nMut = "{name}"\nLift = {"TRUE" if lift else "FALSE"}\nAlpha = "{alpha}"\n'
                   'SPECIFICATION Spec\n' + "".join(f"INVARIANT {inv}\n" for inv in invariants))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4", "-deadlock",
         "-metadir", str(work / f"states_{name}"), "-config", str(cfg), "UavInPass.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    violated = "is violated" in text
    clean = "No error has been found" in text
    distinct = next((line for line in text.splitlines() if "distinct states found" in line), "")
    return violated, clean, distinct, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5, help="ops per submission (base and lifted)")
    parser.add_argument("--mutant-n", type=int, default=4, help="ops per submission for the mutants")
    parser.add_argument("--jar")
    parser.add_argument("--only")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="tbdr-uav-color-diet-"))
    (work / "UavInPass.tla").write_text(SPEC.replace("EXTENDS Naturals, Sequences, TLC",
                                                     "EXTENDS Naturals, Sequences, FiniteSets, TLC"))
    failed = False
    killed = 0
    mutants = 0
    for name, lift, expect_violation, alpha, invariants, *own_n in RUNS:
        if args.only and args.only != name:
            continue
        n = own_n[0] if own_n else args.mutant_n if expect_violation else args.n
        violated, clean, distinct, text = run(jar, work, name, lift, n, alpha, invariants)
        ok = violated if expect_violation else (clean and not violated)
        if expect_violation and name.startswith(("M", "A")):
            mutants += 1
            killed += violated
        hit, miss = ("REACHED", "UNREACHED") if name.startswith("W") else ("KILLED", "SURVIVED")
        verdict = (hit if violated else miss) if expect_violation else ("PASS" if ok else "FAIL")
        broken = next((line.strip() for line in text.splitlines() if "is violated" in line), "")
        print(f"{name:28} {alpha:5} lift={str(lift):5} N={n} {verdict:9} {broken or distinct.strip()}", flush=True)
        if not ok:
            failed = True
            print(text[-3000:])
    print(f"mutants killed: {killed}/{mutants}")
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
