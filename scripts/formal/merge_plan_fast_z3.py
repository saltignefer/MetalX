#!/usr/bin/env python3
"""W12-148: VICTORY_METAL_MERGE_PLAN_FAST, proved with Z3.

The merge plan's writer gap census asks, draw by draw, whether a draw's
depth access joins the pass's depth batch. The reference is a silent
`DepthBatch` (`LeanMerge::Off`, `extend_merged`); the fast path is a
`DepthJoinProbe`, which keeps only the batch's shadow writes. Subresources
are bits of a K-bit set. One step of each, from related states:

reference (extend_merged), with its window of merged parts:
  disj   = the read part was merged and its recorded `disjoint_at` is the
           current number of writes;
  wseen  = the (write part, attachment) pair is in the window of writes;
  refuse iff (!disj and N & W) or (E & W);
  else W' = W | (S & ~C) unless wseen, else W.
probe (DepthJoinProbe::try_extend), with its set of merged write parts:
  pseen  = the (write part, attachment) pair was merged this pass;
  refuse iff W != 0 and ((N & W) or (E & W));   (probe_overlaps: N & W)
  else W' = W | (S & ~C) unless pseen, else W.

N native reads, E extra native reads, S shadow writes, C the attachment's
subresources, W the shadow writes held.

Invariants of the reference (checked inductive below):
  I1  disj  -> N & W == 0     (recorded when found disjoint; writes only grow,
                               so the same count is the same set: lemma L1)
  I2  wseen -> S & ~C <= W    (the pair's writes were added; W only grows)
and of the probe, the same argument over its unbounded set:
  I3  pseen -> S & ~C <= W

Proved (unsat = holds for every K-bit state):
  L1   W <= W' and popcount(W) == popcount(W')  ->  W == W'
  EQ   I1, I2 and I3 -> same decision and same W'
  P1   I1 is re-established for the part just merged: if the step leaves the
       count unchanged (records disjoint_at = |W|), N & W' == 0
  P2   I2 holds for the pair just added, and survives any later growth
  OVL  probe_overlaps: the walk over writes within [min N, max N], searched
       in N, finds a shared key iff N & W != 0

Mutations (each must give a counterexample, sat):
  noCover        the probe keeps the attachment's own writes (S, not S & ~C)
  noExtra        the probe skips the extra native reads
  noNative       the probe skips the native reads
  disjNoSize     the reference trusts disjoint_at without the count (I1 dropped)
  windowNoWrites the reference's window skips a pair whose writes are not held
                 (I2 dropped)
  resetOnRefuse  the probe clears W on a refusal
  ovlNoRange     probe_overlaps searches writes outside [min N, max N] only
  probeSeenNoWrites the probe skips a pair whose writes are not held (I3 dropped)
"""
import sys

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Int, Not, Or, Solver, ZeroExt, sat, unsat

K = 12


def popcount(x):
    return sum(ZeroExt(8, Extract(i, i, x)) for i in range(K))


def bit(x, i):
    return Extract(i, i, x) == 1


def subset(a, b):
    return a & ~b == 0


ZERO = BitVecVal(0, K)


def reference(W, N, E, S, C, disj, wseen):
    refuse = Or(And(Not(disj), N & W != 0), E & W != 0)
    W2 = If(wseen, W, W | (S & ~C))
    return refuse, If(refuse, W, W2)


def probe(W, N, E, S, C, pseen, mut=None):
    native = ZERO if mut == "noNative" else N
    extra = ZERO if mut == "noExtra" else E
    refuse = And(W != 0, Or(native & W != 0, extra & W != 0))
    added = S if mut == "noCover" else S & ~C
    after = If(refuse, ZERO if mut == "resetOnRefuse" else W, If(pseen, W, W | added))
    return refuse, after


def check(name, claim, expect_holds=True):
    """A proof passes only on `unsat` (no counterexample), a mutation only on
    `sat` (a counterexample found): `unknown` fails both."""
    s = Solver()
    s.add(Not(claim))
    r = s.check()
    ok = r == (unsat if expect_holds else sat)
    verdict = "holds" if r == unsat else "counterexample" if r == sat else f"undecided ({r})"
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {verdict}")
    return ok


def main():
    W, W2, N, E, S, C = (BitVec(n, K) for n in ("W", "W2", "N", "E", "S", "C"))
    disj, wseen, pseen = Bool("disj"), Bool("wseen"), Bool("pseen")
    I1 = Implies(disj, N & W == 0)
    I2 = Implies(wseen, subset(S & ~C, W))
    I3 = Implies(pseen, subset(S & ~C, W))
    results = []

    results.append(check("L1 same count of a superset is the same set",
                         Implies(And(subset(W, W2), popcount(W) == popcount(W2)), W == W2)))

    rr, rw = reference(W, N, E, S, C, disj, wseen)
    pr, pw = probe(W, N, E, S, C, pseen)
    results.append(check("EQ same decision and writes under I1, I2, I3", Implies(And(I1, I2, I3), And(rr == pr, rw == pw))))

    # P1: accepted, count unchanged (disjoint_at recorded) -> N & W' == 0.
    results.append(check("P1 disjoint_at recorded only when disjoint",
                         Implies(And(I1, Not(rr), popcount(rw) == popcount(W)), rw & N == 0)))
    # P2: the pair's writes are in W' after an accepted step, and in any superset.
    results.append(check("P2 window writes stay held",
                         Implies(And(I2, Not(rr), subset(rw, W2)), subset(S & ~C, W2))))

    # OVL: the indexed walk of probe_overlaps.
    lo, hi = Int("lo"), Int("hi")
    in_n = [bit(N, i) for i in range(K)]
    bounds = [N != 0, lo >= 0, hi < K, lo <= hi]
    bounds += [Implies(in_n[i], And(lo <= i, i <= hi)) for i in range(K)]
    bounds += [Or([And(lo == i, in_n[i]) for i in range(K)]), Or([And(hi == i, in_n[i]) for i in range(K)])]
    walk = Or([And(bit(W, i), lo <= i, i <= hi, in_n[i]) for i in range(K)])
    results.append(check("OVL indexed walk finds every shared key", Implies(And(bounds), walk == (N & W != 0))))

    # Mutations: each must be refuted.
    for mut in ("noCover", "noExtra", "noNative", "resetOnRefuse"):
        mr, mw = probe(W, N, E, S, C, pseen, mut)
        claim = Implies(And(I1, I2, I3), And(rr == mr, rw == mw))
        results.append(check(f"mutation {mut}", claim, expect_holds=False))
    # disjNoSize: trusting disj without I1.
    results.append(check("mutation disjNoSize", Implies(And(I2, I3), And(rr == pr, rw == pw)), expect_holds=False))
    # windowNoWrites: the window's skip without I2.
    results.append(check("mutation windowNoWrites", Implies(And(I1, I3), And(rr == pr, rw == pw)), expect_holds=False))
    # probeSeenNoWrites: the probe's skip without I3.
    results.append(check("mutation probeSeenNoWrites", Implies(And(I1, I2), And(rr == pr, rw == pw)), expect_holds=False))
    walk_bad = Or([And(bit(W, i), Or(lo > i, i > hi), in_n[i]) for i in range(K)])
    results.append(check("mutation ovlNoRange", Implies(And(bounds), walk_bad == (N & W != 0)), expect_holds=False))

    passed = sum(results)
    print(f"{passed}/{len(results)} checks as expected (5 proofs, {len(results) - 5} mutations killed)")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
