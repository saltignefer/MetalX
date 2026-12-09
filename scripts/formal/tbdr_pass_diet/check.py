#!/usr/bin/env python3
"""TLC model of VICTORY_METAL_TBDR_PASS_DIET (metal_render/pass_diet.rs).

Writes the TLA+ module and one config per run into a scratch directory
(TMPDIR) and runs TLC on each. The asset policy admits no .tla or .cfg file
in the repository, so the spec lives here as text.

Every model state is one submission tail: a sequence of N ops and a plane p
whose store the pass before the tail would make. The planner operator
mirrors `store_verdict` with `draw_blind`/`slots_blind` folded into a draw's
sight; the semantics run the ops on a memory of regions with aliasing and
record every byte any op may observe (shader samples, attachment loads,
memory-writing shaders, dispatches/copies/resolves, and the submission end:
present, readback, the next submission).

  StoreSafe: if the planner finds p's store dead, running the ops after a
             pass that stored p and after one that left p (and every
             alias of p) as garbage observes the same values everywhere,
             the final memory included: no read sees a lost write (RAW),
             no later write is reordered (WAW) and the end state matches.
  RefAgrees: the scan's verdict implies the effect-based reference's
             (`reference_dead`), the shadow mode's mismatch check.

The base run must find no error; each mutation must be killed (violated).

Usage: check.py [--n N] [--mutant-n N] [--jar tla2tools.jar] [--only NAME]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

SPEC = r"""
---- MODULE PassDiet ----
EXTENDS Naturals, Sequences, TLC
CONSTANTS N, Mut

\* Planes: texture t, resource r, mip l, plane pl (0 depth, 1 stencil).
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

Touches(a, b) == a = b \/ ((P(a).t = P(b).t) # (P(a).r = P(b).r))
Covers(s, n) == s.t = P(n).t /\ s.r = P(n).r /\ (s.sub = "all" \/ s.sub = P(n).l)

\* draw:  unknown sight (may sample any texture).
\* sdraw: exact sight; s is the one view its complete slot lists reach
\*        ("none": no view heap or no image slot).
Ops ==
    {[k |-> "order"], [k |-> "other"]}
    \cup {[k |-> "draw", a |-> a, w |-> w] : a \in {"x", "v", "z"}, w \in BOOLEAN}
    \cup {[k |-> "sdraw", a |-> a, w |-> w, s |-> s] : a \in {"x", "v", "z"}, w \in BOOLEAN, s \in {"none", "x", "v", "w", "z"}}
    \cup {[k |-> "clear", c |-> {q}, kp |-> {}] : q \in Planes}
    \cup {[k |-> "clear", c |-> {"x"}, kp |-> {"xs"}], [k |-> "clear", c |-> {"xs"}, kp |-> {"x"}]}
    \cup {[k |-> "clear", c |-> {}, kp |-> {q}] : q \in {"x", "v", "z"}}
    \cup {[k |-> "discard", t |-> 1, r |-> 1, sub |-> s] : s \in {"all", "m0", "m1"}}
    \cup {[k |-> "discard", t |-> 2, r |-> 1, sub |-> "all"], [k |-> "discard", t |-> 1, r |-> 2, sub |-> "all"]}

\* ---- The planner (pass_diet.rs), with the mutation points ----
TouchesM(a, b) == IF Mut = "D12_attach_alias_ignored" THEN a = b ELSE Touches(a, b)
CoversM(s, n) == IF Mut = "D10_discard_ignores_mip" THEN s.t = P(n).t /\ s.r = P(n).r ELSE Covers(s, n)
ClearedM(o, n) == IF Mut = "D11_clear_ignores_plane"
                  THEN \E q \in o.c : P(q).t = P(n).t /\ P(q).r = P(n).r /\ P(q).l = P(n).l
                  ELSE n \in o.c
\* AttachmentDepth::named_by: the view's texture or its guest resource.
NamedBy(s, n) ==
    /\ s # "none"
    /\ CASE Mut = "D4_named_exact" -> s = n
         [] Mut = "D5_named_texture_only" -> P(s).t = P(n).t
         [] Mut = "D6_named_resource_only" -> P(s).r = P(n).r
         [] OTHER -> P(s).t = P(n).t \/ P(s).r = P(n).r
Blind(o, n) == ~NamedBy(o.s, n)

RECURSIVE StoreDead(_, _, _)
StoreDead(ops, i, n) ==
    IF i > Len(ops) THEN Mut = "D8_end_is_dead"
    ELSE LET o == ops[i] IN
    CASE o.k = "discard" -> CoversM(o, n) \/ StoreDead(ops, i + 1, n)
      [] o.k = "order" -> StoreDead(ops, i + 1, n)
      [] o.k = "clear" ->
            IF ClearedM(o, n) \/ (Mut = "D9_partial_clear_overwrites" /\ n \in o.kp) THEN TRUE
            ELSE IF \E q \in o.c \cup o.kp : Touches(q, n) THEN FALSE
            ELSE StoreDead(ops, i + 1, n)
      [] o.k = "sdraw" ->
            IF (o.w /\ Mut # "D1_writer_passes")
               \/ (TouchesM(o.a, n) /\ Mut # "D2_attached_passes")
               \/ ~Blind(o, n)
            THEN FALSE ELSE StoreDead(ops, i + 1, n)
      [] o.k = "draw" ->
            IF Mut = "D3_unknown_sight_passes" /\ ~o.w /\ ~Touches(o.a, n)
            THEN StoreDead(ops, i + 1, n) ELSE FALSE
      [] o.k = "other" -> IF Mut = "D7_other_passes" THEN StoreDead(ops, i + 1, n) ELSE FALSE

\* reference_dead: per-op effects, written apart from the scan.
RECURSIVE RefDead(_, _, _)
RefDead(ops, i, n) ==
    IF i > Len(ops) THEN FALSE
    ELSE LET o == ops[i] IN
    LET any(S) == \E q \in S : Touches(q, n) IN
    CASE o.k = "discard" -> IF Covers(o, n) THEN TRUE ELSE RefDead(ops, i + 1, n)
      [] o.k = "order" -> RefDead(ops, i + 1, n)
      [] o.k = "clear" -> IF any(o.kp) THEN FALSE ELSE IF n \in o.c THEN TRUE
                          ELSE IF any(o.c) THEN FALSE ELSE RefDead(ops, i + 1, n)
      [] o.k = "sdraw" -> IF o.w \/ Touches(o.a, n) \/ (o.s # "none" /\ (P(o.s).t = P(n).t \/ P(o.s).r = P(n).r))
                          THEN FALSE ELSE RefDead(ops, i + 1, n)
      [] o.k \in {"draw", "other"} -> FALSE

\* ---- The semantics ----
\* Two distinct planes share a region exactly when they touch.
Regions == {"rx", "rxv", "rxw", "rs", "rsv", "rsw", "ry", "ryv", "ryw", "rv", "rw", "rz"}
R(n) == CASE n = "x"  -> {"rx", "rxv", "rxw"}
          [] n = "xs" -> {"rs", "rsv", "rsw"}
          [] n = "y"  -> {"ry", "ryv", "ryw"}
          [] n = "v"  -> {"rv", "rxv", "rsv", "ryv"}
          [] n = "w"  -> {"rw", "rxw", "rsw", "ryw"}
          [] n = "z"  -> {"rz"}
RS(S) == UNION {R(n) : n \in S}
OverlapIsTouch == \A a, b \in Planes : (R(a) \cap R(b) # {}) <=> Touches(a, b)

Undef == <<"undef">>
Mix(v, i) == Append(v, "mix" \o ToString(i))
Restrict(m, S) == [g \in S |-> m[g]]
\* What a view samples: the subresource it names. A view of the texture or
\* resource may name any mip or plane of it, so "x" also reaches xs and y.
Sees(s) == IF s = "none" THEN {}
           ELSE IF s \in {"x", "xs", "y"} THEN RS({"x", "xs", "y"}) ELSE R(s)

Step(m, o, i) ==
    CASE o.k = "order" ->
            [m |-> m, ob |-> IF Mut = "A1_order_reads" THEN m ELSE <<>>]
      [] o.k = "other" -> [m |-> [g \in Regions |-> Mix(m[g], i)], ob |-> m]
      [] o.k = "draw" -> [m |-> [g \in Regions |-> IF o.w \/ g \in R(o.a) THEN Mix(m[g], i) ELSE m[g]], ob |-> m]
      \* A memory writer may read anything; otherwise it loads its attachment
      \* and samples what its sight reaches (A2: a "none" sight samples all).
      [] o.k = "sdraw" ->
            [m |-> [g \in Regions |-> IF o.w \/ g \in R(o.a) THEN Mix(m[g], i) ELSE m[g]],
             ob |-> IF o.w \/ (Mut = "A2_none_samples" /\ o.s = "none") THEN m
                    ELSE Restrict(m, R(o.a) \cup Sees(o.s))]
      [] o.k = "clear" -> [m |-> [g \in Regions |-> IF g \in RS(o.c) THEN <<"clr" \o ToString(i)>> ELSE m[g]],
                           ob |-> Restrict(m, RS(o.kp))]
      [] o.k = "discard" -> [m |-> [g \in Regions |-> IF \E q \in Planes : Covers(o, q) /\ g \in R(q) THEN Undef ELSE m[g]],
                             ob |-> <<>>]

RECURSIVE Run(_, _, _)
Run(ops, i, m) ==
    IF i > Len(ops) THEN <<m>>
    ELSE LET s == Step(m, ops[i], i) IN <<s.ob>> \o Run(ops, i + 1, s.m)

After(n, v) == [g \in Regions |-> IF g \in R(n) THEN <<v>> ELSE <<"init " \o g>>]

VARIABLES ops, p
Init == ops \in [1..N -> Ops] /\ p \in {"x", "xs", "v"}
Next == UNCHANGED <<ops, p>>
Spec == Init /\ [][Next]_<<ops, p>>

StoreSafe == StoreDead(ops, 1, p) => Run(ops, 1, After(p, "stored")) = Run(ops, 1, After(p, "garbage"))
RefAgrees == StoreDead(ops, 1, p) => RefDead(ops, 1, p)
====
"""

# Each run: (name, invariant, expect violation). The base run checks all.
RUNS = [
    ("base", None, False),
    ("D1_writer_passes", "StoreSafe", True),
    ("D2_attached_passes", "StoreSafe", True),
    ("D3_unknown_sight_passes", "StoreSafe", True),
    ("D4_named_exact", "StoreSafe", True),
    ("D5_named_texture_only", "StoreSafe", True),
    ("D6_named_resource_only", "StoreSafe", True),
    ("D7_other_passes", "StoreSafe", True),
    ("D8_end_is_dead", "StoreSafe", True),
    ("D9_partial_clear_overwrites", "StoreSafe", True),
    ("D10_discard_ignores_mip", "StoreSafe", True),
    ("D11_clear_ignores_plane", "StoreSafe", True),
    ("D12_attach_alias_ignored", "StoreSafe", True),
    ("A1_order_reads", "StoreSafe", True),
    ("A2_none_samples", "StoreSafe", True),
    # The shadow mode's reference catches the scan's own mutations.
    ("D1_writer_passes", "RefAgrees", True),
    ("D3_unknown_sight_passes", "RefAgrees", True),
    ("D4_named_exact", "RefAgrees", True),
]


def find_jar(arg):
    if arg:
        return arg
    if os.environ.get("TLA2TOOLS_JAR"):
        return os.environ["TLA2TOOLS_JAR"]
    for path in (os.path.expanduser("~/.local/share/tla/tla2tools.jar"), os.path.expanduser("~/formal/tla2tools.jar")):
        if os.path.exists(path):
            return path
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def run(jar, work, name, invariant, n):
    cfg = work / f"{name}_{invariant or 'all'}.cfg"
    invariants = [invariant] if invariant else ["OverlapIsTouch", "StoreSafe", "RefAgrees"]
    cfg.write_text(f'CONSTANTS N = {n}\nMut = "{name}"\nSPECIFICATION Spec\n'
                   + "".join(f"INVARIANT {inv}\n" for inv in invariants))
    states = work / f"states_{name}_{invariant or 'all'}"
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", "4", "-deadlock",
         "-metadir", str(states), "-config", str(cfg), "PassDiet.tla"],
        cwd=work, capture_output=True, text=True)
    text = out.stdout + out.stderr
    violated = "is violated" in text
    clean = "No error has been found" in text
    distinct = next((line for line in text.splitlines() if "distinct states found" in line), "")
    return violated, clean, distinct, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3, help="ops per submission tail (base run)")
    parser.add_argument("--mutant-n", type=int, default=3, help="ops per tail for the mutants")
    parser.add_argument("--jar")
    parser.add_argument("--only")
    args = parser.parse_args()
    jar = find_jar(args.jar)
    work = pathlib.Path(tempfile.mkdtemp(prefix="tbdr-pass-diet-"))
    (work / "PassDiet.tla").write_text(SPEC)
    failed = False
    killed = 0
    mutants = 0
    for name, invariant, expect_violation in RUNS:
        if args.only and args.only != name:
            continue
        n = args.mutant_n if expect_violation else args.n
        violated, clean, distinct, text = run(jar, work, name, invariant, n)
        ok = violated if expect_violation else (clean and not violated)
        if expect_violation:
            mutants += 1
            killed += int(violated)
        verdict = ("KILLED" if violated else "SURVIVED") if expect_violation else ("PASS" if ok else "FAIL")
        print(f"{name:30} {invariant or 'Overlap+Store+Ref':18} N={n} {verdict:8} {distinct.strip()}", flush=True)
        if not ok:
            failed = True
            print(text[-3000:])
    print(f"mutants killed: {killed}/{mutants}")
    print(f"scratch: {work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
