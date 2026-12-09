#!/usr/bin/env python3
"""Z3 bounded model of VICTORY_METAL_DEPTH_BLIT_DIET (W12-171,
`crates/victory-gpu/src/backend/metal_depth_blit_diet.rs`) over the depth
native/shadow synchronization (`metal_texture/depth_sync.rs`).

One depth texture with two subresources (mip 0 and mip 1, the alias case),
each with a depth plane and a stencil plane: four keys. Each key holds the
native bytes, the shadow bytes, the freshness (Native, Shadow, Both), the
fallback mark (none, waiting for an exit, due) and a ghost `latest`, the
last value any writer produced. A value is an integer; a partial write over
stale bytes yields BAD, so a later reader of it fails.

Every op of an N-step trace is symbolic:
  pass      a render pass on one attachment subresource: per plane clear,
            test, write; `other` (a non-draw op in the pass, read as using
            both planes); a native shader read of any key (SRV of the
            native texture); `capture`, a diagnostic capture armed for the
            pass (the local-light trace: it reads each loaded plane of the
            native attachment between the sync and the pass, its
            `material-depth` and `material-stencil` regions). Before it the
            planner asks the attachment's
            loaded planes and the shader reads native-fresh, less what the
            diet drops. Then: clears, tests (read), shader reads (read),
            partial writes; after it the cleared or written planes are
            Native (`native_depth_written`).
  nread     a native reader: SRV of the native view, CPU readback, copy or
            resolve source, upscale, present.
  sread     a shadow reader: SRV through the shadow plane, compute raw or
            typed buffer read.
  uav       a shadow write through a resolved slot (asks the shadow fresh,
            partial write, the shadow becomes the fresh side).
  fallback  a write through an unresolved slot that may or may not happen
            (`mark_fallback` with `exact`), real only in UNORDERED_ACCESS.
  clear     a full native clear of one plane.
  enter     the texture moves into UNORDERED_ACCESS.
  exit      the texture leaves it (`DepthExits::exit`: waiting marks turn due).
D3D12 rules are preconditions: shader writes only inside UNORDERED_ACCESS,
native accesses only outside it.

Two runs see the same trace and initial state: Off (every request) and On
(the diet drops its candidates).
  Safe:      every read in the On run observes its key's latest bytes.
  NoExtra:   the On run makes no more copies than the Off run.
  NoMismatch: no candidate plane is cleared or written by its pass (the
            runtime `mismatch` check).
The base model must hold all three (unsat); every mutation must break the
property named with it (sat).

Scope: the capture reader stands for the light trace, the one diagnostic
that reads native depth or stencil bytes of the pass attachment before the
pass; the guard refuses every candidate while one is armed. The other
frame probes are not modeled: they read depth only through an op's own
synced inputs. Scene writers copy a pass's SRV inputs after that pass's
depth sync (a draw that samples a plane natively keeps its request,
`depth_access.reads_natively`; compute, copy and upscale sync first). The
sky probe's `sky_depth` is a CS_SkyMain SRV captured after the dispatch's
`compute_read` sync. The depth-index trace reads a CBV word. A depth-only format has no
plane 1; the runtime never counts one (`Attachment::has_stencil`), which
only changes the census, so the model keeps two planes per subresource.

usage: check.py [--n N] [--only NAME]
"""
import argparse
import sys

from z3 import And, Bool, BoolVal, If, Implies, Int, IntVal, Not, Or, Solver, Sum, sat, unsat

KEYS = [(s, p) for s in range(2) for p in range(2)]  # (subresource, plane)
NATIVE, SHADOW, BOTH = 0, 1, 2
NONE, WAITING, DUE = 0, 1, 2
BAD = -1
KINDS = ["pass", "nread", "sread", "uav", "fallback", "clear", "enter", "exit"]


class Op:
    def __init__(self, t):
        b = lambda name: Bool(f"{name}_{t}")
        self.kind = Int(f"kind_{t}")
        self.sub = Int(f"sub_{t}")
        self.plane = Int(f"plane_{t}")
        self.clear = [b(f"clear{p}") for p in range(2)]
        self.test = [b(f"test{p}") for p in range(2)]
        self.write = [b(f"write{p}") for p in range(2)]
        self.other = b("other")
        self.capture = b("capture")
        self.shader = {k: b(f"shader{k[0]}{k[1]}") for k in KEYS}
        self.real = b("real")

    def is_(self, name):
        return self.kind == KINDS.index(name)

    def at(self, k):
        return And(self.sub == k[0], self.plane == k[1])

    def domain(self):
        return And(self.kind >= 0, self.kind < len(KINDS), Or(self.sub == 0, self.sub == 1), Or(self.plane == 0, self.plane == 1))


class Run:
    """One run's state; `diet` drops the candidates."""

    def __init__(self, init, diet, mut, tag):
        self.nat, self.sh, self.fr, self.wait, self.latest = (dict(x) for x in init[:5])
        self.uav = init[5]
        self.diet, self.mut, self.tag = diet, mut, tag
        self.copies = []
        self.bad = []
        self.mismatch = []
        self.defs = []

    def snap(self, t):
        """Names the state after step `t`, keeping every term linear in N."""
        for name in ("nat", "sh", "fr", "wait", "latest"):
            state = getattr(self, name)
            for k in KEYS:
                fresh = Int(f"{self.tag}_{name}{k[0]}{k[1]}_{t}")
                self.defs.append(fresh == state[k])
                state[k] = fresh
        uav = Bool(f"{self.tag}_uav_{t}")
        self.defs.append(uav == self.uav)
        self.uav = uav

    def needs_native(self, k):
        due = BoolVal(False) if self.mut == "M8_no_deferred_due" else And(self.fr[k] == BOTH, self.wait[k] == DUE)
        return Or(self.fr[k] == SHADOW, due)

    def needs_shadow(self, k):
        if self.mut == "M12_shadow_read_no_copy":
            return BoolVal(False)
        return self.fr[k] == NATIVE

    def request(self, k, to_native, when):
        """A copy of `k` toward one side, if `when` and it needs one."""
        need = And(when, self.needs_native(k) if to_native else self.needs_shadow(k))
        self.copies.append(If(need, 1, 0))
        if to_native:
            self.nat[k] = If(need, self.sh[k], self.nat[k])
        else:
            self.sh[k] = If(need, self.nat[k], self.sh[k])
        self.fr[k] = If(need, BOTH, self.fr[k])
        self.wait[k] = If(need, NONE, self.wait[k])

    def read(self, when, value, k):
        self.bad.append(And(when, value != self.latest[k]))

    def partial(self, value, k, new):
        return If(value == self.latest[k], new, BAD)

    def step(self, op, t):
        new = IntVal(t + 1)
        m = self.mut
        # ---- pass ----
        on = op.is_("pass")
        for s in range(2):
            here = And(on, op.sub == s)
            att = {p: (s, p) for p in range(2)}
            used = []
            for p in range(2):
                test = BoolVal(False) if m == "M1_ignore_test" else op.test[p]
                write = BoolVal(False) if m == "M2_ignore_write" else op.write[p]
                other = BoolVal(False) if m == "M6_ignore_other_ops" else op.other
                used.append(Or(test, write, other))
            if m == "M3_stencil_uses_depth":
                used[1] = used[0]
            loads = [Not(op.clear[p]) for p in range(2)]
            guard = BoolVal(True) if m == "M13_capture_ignored" else Not(op.capture)
            cand = [And(loads[p], Not(used[p]), guard) for p in range(2)]
            dropped = [And(cand[p], BoolVal(self.diet)) for p in range(2)]
            for p in range(2):
                self.mismatch.append(And(here, cand[p], Or(op.write[p], op.clear[p])))
            # The planner's native requests: shader reads, then the loaded planes.
            for k in KEYS:
                ask = op.shader[k]
                if m == "M4_drop_shader_native" and k in att.values():
                    ask = And(ask, Not(dropped[k[1]]))
                if m == "M7_drop_whole_texture" and k not in att.values():
                    ask = And(ask, Not(dropped[k[1]]))
                self.request(k, True, And(here, ask))
            for p in range(2):
                self.request(att[p], True, And(here, loads[p], Not(dropped[p])))
                if m == "M11_drop_demotes_both":
                    k = att[p]
                    self.fr[k] = If(And(here, dropped[p], self.fr[k] == BOTH), SHADOW, self.fr[k])
            # A capture armed for the pass reads the loaded native planes.
            for p in range(2):
                self.read(And(here, op.capture, loads[p]), self.nat[att[p]], att[p])
            # The pass runs.
            for p in range(2):
                k = att[p]
                self.nat[k] = If(And(here, op.clear[p]), new, self.nat[k])
                self.latest[k] = If(And(here, op.clear[p]), new, self.latest[k])
                self.read(And(here, Or(op.test[p], op.other)), self.nat[k], k)
            for k in KEYS:
                self.read(And(here, op.shader[k]), self.nat[k], k)
            for p in range(2):
                k = att[p]
                w = And(here, op.write[p])
                self.nat[k] = If(w, self.partial(self.nat[k], k, new), self.nat[k])
                self.latest[k] = If(w, new, self.latest[k])
                marked = Or(op.clear[p], op.write[p])
                if m == "M5_skip_marks_native":
                    marked = Or(marked, dropped[p])
                self.fr[k] = If(And(here, marked), NATIVE, self.fr[k])
                self.wait[k] = If(And(here, marked), NONE, self.wait[k])
        # ---- single-key ops ----
        for k in KEYS:
            at = op.at(k)
            nread = And(op.is_("nread"), at)
            self.request(k, True, nread)
            self.read(nread, self.nat[k], k)
            sread = And(op.is_("sread"), at)
            self.request(k, False, sread)
            self.read(sread, self.sh[k], k)
            uav = And(op.is_("uav"), at)
            self.request(k, False, uav)
            self.sh[k] = If(uav, self.partial(self.sh[k], k, new), self.sh[k])
            self.latest[k] = If(uav, new, self.latest[k])
            if m != "M9_uav_keeps_freshness":
                self.fr[k] = If(uav, SHADOW, self.fr[k])
            self.wait[k] = If(uav, NONE, self.wait[k])
            fb = And(op.is_("fallback"), at)
            self.request(k, False, fb)
            due = And(self.fr[k] == BOTH, self.wait[k] == DUE)
            defer = And(fb, self.fr[k] == BOTH, Not(due))
            mark = And(fb, Or(self.fr[k] == NATIVE, due))
            real = And(fb, op.real)
            self.sh[k] = If(real, self.partial(self.sh[k], k, new), self.sh[k])
            self.latest[k] = If(real, new, self.latest[k])
            self.wait[k] = If(And(defer, self.wait[k] == NONE), WAITING, If(mark, NONE, self.wait[k]))
            self.fr[k] = If(mark, SHADOW, self.fr[k])
            cl = And(op.is_("clear"), at)
            self.nat[k] = If(cl, new, self.nat[k])
            self.latest[k] = If(cl, new, self.latest[k])
            if m != "M10_clear_keeps_freshness":
                self.fr[k] = If(cl, NATIVE, self.fr[k])
            self.wait[k] = If(cl, NONE, self.wait[k])
            self.wait[k] = If(And(op.is_("exit"), self.wait[k] == WAITING), DUE, self.wait[k])
        self.uav = If(op.is_("enter"), True, If(op.is_("exit"), False, self.uav))


def preconditions(op, uav):
    native = Or(op.is_("pass"), op.is_("nread"), op.is_("clear"))
    shader_write = Or(op.is_("uav"), op.is_("fallback"))
    return And(op.domain(), Implies(native, Not(uav)), Implies(shader_write, uav),
               Implies(op.is_("enter"), Not(uav)), Implies(op.is_("exit"), uav))


def build(n, mut):
    init_fr = {k: Int(f"fr0_{k[0]}{k[1]}") for k in KEYS}
    uav0 = Bool("uav0")
    nat = {k: If(init_fr[k] == SHADOW, IntVal(-2), IntVal(0)) for k in KEYS}
    sh = {k: If(init_fr[k] == NATIVE, IntVal(-2), IntVal(0)) for k in KEYS}
    wait = {k: IntVal(NONE) for k in KEYS}
    latest = {k: IntVal(0) for k in KEYS}
    init = (nat, sh, init_fr, wait, latest, uav0)
    off, on = Run(init, False, mut, "off"), Run(init, True, mut, "on")
    pre = [And(f >= 0, f <= 2) for f in init_fr.values()]
    for t in range(n):
        op = Op(t)
        pre.append(preconditions(op, on.uav))
        off.step(op, t)
        on.step(op, t)
        off.snap(t)
        on.snap(t)
    return And(pre + off.defs + on.defs), off, on


PROPERTIES = {
    "Safe": lambda off, on: Or(on.bad),
    "NoExtra": lambda off, on: Sum(on.copies) > Sum(off.copies),
    "NoMismatch": lambda off, on: Or(on.mismatch),
}

RUNS = [
    ("base", None),
    ("M1_ignore_test", "Safe"),
    ("M2_ignore_write", "Safe"),
    ("M3_stencil_uses_depth", "Safe"),
    ("M4_drop_shader_native", "Safe"),
    ("M5_skip_marks_native", "Safe"),
    ("M6_ignore_other_ops", "Safe"),
    ("M7_drop_whole_texture", "Safe"),
    ("M8_no_deferred_due", "Safe"),
    ("M9_uav_keeps_freshness", "Safe"),
    ("M10_clear_keeps_freshness", "Safe"),
    ("M11_drop_demotes_both", "NoExtra"),
    ("M12_shadow_read_no_copy", "Safe"),
    ("M13_capture_ignored", "Safe"),
]


def check(n, name, expect):
    mut = None if name == "base" else name
    pre, off, on = build(n, mut)
    broken = []
    for prop, violated in PROPERTIES.items():
        s = Solver()
        s.add(pre, violated(off, on))
        r = s.check()
        if r == sat:
            broken.append(prop)
        elif r != unsat:
            return False, f"{prop}: solver {r}"
    if expect is None:
        return not broken, "holds" if not broken else "breaks " + ",".join(broken)
    return expect in broken, ("breaks " + ",".join(broken)) if broken else "holds"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, default=4, help="trace length (default 4: enter, fallback, exit, pass)")
    parser.add_argument("--only", help="run one model by name")
    args = parser.parse_args()
    failed = 0
    for name, expect in RUNS:
        if args.only and name != args.only:
            continue
        ok, verdict = check(args.n, name, expect)
        failed += not ok
        want = "breaks " + expect if expect else "holds"
        print(f"{'ok  ' if ok else 'FAIL'} {name:<28} {verdict:<28} expected {want}", flush=True)
    print(f"n={args.n} {'all ok' if not failed else f'{failed} failed'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
