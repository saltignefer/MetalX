#!/usr/bin/env python3
"""Checks VICTORY_SHADER_DIRECT_MSL_LEAN=1 (msl::Options::lean, crates/victory-shader/src/msl/lean.rs).

Part 1, scoped declarations (`lean::scope`). A model of the planner over structured programs of
the printer's statement forms (`if`/`else`, `while (true)`, `do { } while (false)`, `switch`
with `case`/`default` labels, `{ }` blocks, `break`, `continue`, `return`, plain statements
that read variables and assign at most one) chooses, per variable, the scope its declaration
goes in and whether the declaration is its one assignment (`const`). For every program of a
seeded random sample, and every execution of it up to a step bound (each condition taken each
way, each `switch` to each label or none), the program run with the chosen declarations is
compared with the program run with every declaration at the top of the function:

  S1  every read of every variable sees the same value (a fresh value per executed
      assignment; a declaration reached gives an indeterminate value no assignment equals);
  S2  no variable declared inside a loop body (or any scope) is read with a value assigned
      before the latest entry of that scope: none is live across a loop's back edge or
      across its scope's entry;
  S3  every occurrence is in the declaration's scope (and after it, for a `const`), and no
      declaration is between a `switch`'s labels.

Part 2, the lean buffer helpers (`BUFFERS_WIDE`, `BUFFERS_U32`), by Z3 over every size, offset
and `full` bit (32-bit and 64-bit offsets): each lane of lean `vm_cld`, `vm_cld4` and `vm_ld4`
equals the plain helper's, and every address the lean one reads is the zero row or a whole
dword inside the view (a null view, address 0 and size 0, is never read; a device read past
the view never happens). Heap CBV sizes are not assumed 16-byte multiples: the host clamps
views to their resource (`descriptor::raw_view`), so a row can straddle a view's end; the
check shows such a row and that the tail keeps it exact.

Lean vm_cld's bound is read from lean.rs (vm_fits's and vm_bfits's comparisons, vm_cld's width
through vm_cat), not shared with the plain model: mutant `cld_lt` makes its `<=` a `<`.

Part 3, source pins: the helper lines modelled here are the ones in lean.rs (vm_cld's body
included) and abi.rs (the plain vm_cld it is compared with), and ops.rs bounds every SRV texel
load in every form: Metal reads an out-of-bounds texel of a format without alpha as
(0, 0, 0, 1) and a D3D component mapping can route that 1 into any channel, where D3D reads 0.

Every rule is then broken one at a time (`--mutations`); each mutant must be caught.

`--rust` also runs the Rust planner (`cargo test -p victory-shader --lib
lean_tests::scope_corpus_from_env -- --ignored`) on the sample and checks its output by S1-S3;
with `--mutations` it also breaks lean.rs itself (`RUST_MUTANTS`, written to the checkout for one
run and restored) and each such mutant must be caught there.

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/direct_msl_lean/check.py --mutations
"""

from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LEAN_RS = REPO / "crates/victory-shader/src/msl/lean.rs"
OPS_RS = REPO / "crates/victory-shader/src/msl/ops.rs"
ABI_RS = REPO / "crates/victory-shader/src/msl/abi.rs"

# ---------------------------------------------------------------------------------------------
# Part 1: programs
# ---------------------------------------------------------------------------------------------
# Statements (lists are statement lists, each a `{ }` scope):
#   ("set", v, reads)      `v = f(reads);`
#   ("use", reads)         `x = f(reads);`
#   ("if", reads, then, other_or_None)
#   ("loop", body)         `while (true) { body }`
#   ("once", body)         `do { body } while (false);`
#   ("switch", reads, items)   items: ("label", default) or statements
#   ("block", body)
#   ("break",), ("continue",), ("return",)
#   ("jump", n)            `vm_j = <n>u; break;` (the printer's multi-level jump)
#   ("setj", n)            `vm_j = <n>u;` alone (a `case` that sets it and falls through)
#   ("dispatch", t, cont)  `if (vm_j != 0u) { if (vm_j == <t>u) { vm_j = 0u; [continue;] } break; }`

VARS = ["v1", "v2", "v3"]


def gen_program(rng: random.Random, depth=0, budget=None, in_loop=False, in_breakable=False):
    if budget is None:
        budget = [rng.randint(4, 14)]
    out = []
    n = rng.randint(1, 4)
    for _ in range(n):
        if budget[0] <= 0:
            break
        budget[0] -= 1
        r = rng.random()
        reads = rng.sample(VARS, rng.randint(0, 2))
        if r < 0.32:
            out.append(("set", rng.choice(VARS), reads))
        elif r < 0.45:
            out.append(("use", reads or [rng.choice(VARS)]))
        elif r < 0.60 and depth < 3:
            then = gen_program(rng, depth + 1, budget, in_loop, in_breakable)
            other = gen_program(rng, depth + 1, budget, in_loop, in_breakable) if rng.random() < 0.5 else None
            out.append(("if", reads[:1], then, other))
        elif r < 0.70 and depth < 3:
            body = gen_program(rng, depth + 1, budget, True, True)
            body.append(("if", [], [("break",)], None))
            out.append(("loop", body))
            if rng.random() < 0.4 and in_breakable:
                out.append(("dispatch", rng.randint(1, 3), in_loop and rng.random() < 0.3))
        elif r < 0.78 and depth < 3:
            out.append(("once", gen_program(rng, depth + 1, budget, True, True)))
            if rng.random() < 0.5 and in_breakable:
                out.append(("dispatch", rng.randint(1, 3), in_loop and rng.random() < 0.3))
        elif r < 0.83 and depth < 3:
            items = []
            for k in range(rng.randint(1, 3)):
                items.append(("label", k == 2))
                items.extend(gen_program(rng, depth + 1, budget, in_loop, True))
                if rng.random() < 0.6:
                    items.append(("break",))
            out.append(("switch", reads[:1], items))
        elif r < 0.88 and depth < 3:
            out.append(("block", gen_program(rng, depth + 1, budget, in_loop, in_breakable)))
        elif r < 0.93 and in_breakable:
            if rng.random() < 0.5:
                out.append(("if", reads[:1], [("jump", rng.randint(1, 3))], None))
            else:
                out.append(("if", [], [("break",)], None))
        elif r < 0.96 and in_loop:
            out.append(("if", [], [("continue",)], None))
        elif r < 0.98:
            out.append(("if", [], [("return",)], None))
        else:
            out.append(("set", rng.choice(VARS), reads))
    return out


# ---- the program as an indexed tree: scopes, statement ids, occurrences ----------------------


class Tree:
    """Statement ids in text order; scope 0 is the function body."""

    def __init__(self, prog):
        self.scope_parent = [None]
        self.scope_depth = [0]
        self.scope_owner = [None]
        self.scope_placeable = [True]
        self.stmt_scope = []
        self.occ = {}  # var -> list of (stmt id, kind 'r'/'w') in text order
        self.writes = {}  # var -> [stmt ids]
        self.prog = self.index(prog, 0)

    def new_scope(self, parent, owner, placeable=True):
        self.scope_parent.append(parent)
        self.scope_depth.append(self.scope_depth[parent] + 1)
        self.scope_owner.append(owner)
        self.scope_placeable.append(placeable)
        return len(self.scope_parent) - 1

    def note(self, sid, v, kind):
        self.occ.setdefault(v, []).append((sid, kind))
        if kind == "w":
            self.writes.setdefault(v, []).append(sid)

    def index(self, seq, scope):
        """Returns (scope, [(sid, stmt')])."""
        out = []
        for s in seq:
            sid = len(self.stmt_scope)
            self.stmt_scope.append(scope)
            k = s[0]
            if k == "set":
                for v in s[2]:
                    self.note(sid, v, "r")
                self.note(sid, s[1], "w")
                out.append((sid, s))
            elif k == "use":
                for v in s[1]:
                    self.note(sid, v, "r")
                out.append((sid, s))
            elif k == "if":
                for v in s[1]:
                    self.note(sid, v, "r")
                then = self.index(s[2], self.new_scope(scope, sid))
                other = self.index(s[3], self.new_scope(scope, sid)) if s[3] is not None else None
                out.append((sid, ("if", s[1], then, other)))
            elif k in ("loop", "once", "block"):
                out.append((sid, (k, self.index(s[1], self.new_scope(scope, sid)))))
            elif k == "switch":
                for v in s[1]:
                    self.note(sid, v, "r")
                body = self.new_scope(scope, sid, placeable=False)
                items = []
                for it in s[2]:
                    if it[0] == "label":
                        lid = len(self.stmt_scope)
                        self.stmt_scope.append(body)
                        items.append((lid, it))
                    else:
                        items.extend(self.index([it], body)[1])
                out.append((sid, ("switch", s[1], (body, items))))
            else:
                out.append((sid, s))
        return (scope, out)

    def lca(self, a, b):
        while self.scope_depth[a] > self.scope_depth[b]:
            a = self.scope_parent[a]
        while self.scope_depth[b] > self.scope_depth[a]:
            b = self.scope_parent[b]
        while a != b:
            a, b = self.scope_parent[a], self.scope_parent[b]
        return a

    def within(self, scope, outer):
        while scope is not None:
            if scope == outer:
                return True
            scope = self.scope_parent[scope]
        return False

    def child_of(self, sid, scope):
        """The statement of `scope` that holds statement `sid`."""
        while self.stmt_scope[sid] != scope:
            sid = self.scope_owner[self.stmt_scope[sid]]
        return sid


# ---- the planner model (lean.rs `scope`, `Da`) ----------------------------------------------


def plan(tree: Tree, m: set):
    """{var: (scope, at statement, const)}; a var not in it stays at the top."""
    k = {v: -1 for v in VARS}
    need = {v: 10**9 for v in VARS}
    targets = []  # dicts: depth, entry(k copy), exits(list of dicts or None), looping, once
    state = {"reach": True}

    def since(entry, depth):
        # Before the construct every k is at most `depth - 1`: what is at least `depth` was
        # assigned since its body's entry.
        return {v for v in VARS if k[v] >= depth}

    def meet(a, b):
        if a is None:
            return b
        return (a | b) if "if_union" in m else (a & b)

    def exit_to(t):
        here = since(t["entry"], t["depth"] + 1)
        t["exits"] = meet(t["exits"], here)

    def after(entry, depth, exits):
        k.update(entry)
        if exits is None:
            state["reach"] = False
        else:
            state["reach"] = True
            for v in exits:
                k[v] = depth

    def seq(s, depth):
        for sid, st in s[1]:
            node(sid, st, depth)

    def read(vs):
        for v in vs:
            need[v] = min(need[v], k[v])

    def node(sid, st, depth):
        if not state["reach"]:
            return
        kind = st[0]
        if kind == "set":
            read(st[2])
            k[st[1]] = depth
        elif kind == "use":
            read(st[1])
        elif kind == "return":
            state["reach"] = False
        elif kind == "block":
            entry = dict(k)
            seq(st[1], depth + 1)
            if state["reach"]:
                for v in VARS:
                    if k[v] > depth:
                        k[v] = depth
        elif kind == "if":
            read(st[1])
            entry = dict(k)
            seq(st[2], depth + 1)
            a = since(entry, depth + 1) if state["reach"] else None
            k.update(entry)
            state["reach"] = True
            if st[3] is not None:
                seq(st[3], depth + 1)
                b = since(entry, depth + 1) if state["reach"] else None
                k.update(entry)
            else:
                b = None if "if_no_else_unreachable" in m else set()
            if a is None and b is None:
                joined = None
            elif a is None or b is None:
                joined = a if b is None else b
            else:
                joined = meet(a, b)
            after(entry, depth, joined)
        elif kind in ("loop", "once"):
            entry = dict(k)
            t = {"depth": depth, "entry": entry, "exits": None, "looping": True, "once": kind == "once"}
            targets.append(t)
            if "loop_backedge" in m and kind == "loop":
                # Unsound: a run's assignments are taken as made since the next run's entry
                # (a first pass reads nothing; the second starts from its end state).
                saved = dict(need)
                seq(st[1], depth + 1)
                end = dict(k) if state["reach"] else dict(entry)
                need.update(saved)
                k.update(entry)
                for v in VARS:
                    if end[v] >= depth + 1:
                        k[v] = depth + 1
                state["reach"] = True
                t["exits"] = None
            seq(st[1], depth + 1)
            if kind == "once" and state["reach"] and "once_no_fallthrough" not in m:
                exit_to(t)
            if "break_ignored" in m and kind == "loop":
                t["exits"] = since(entry, depth + 1)
            targets.pop()
            after(entry, depth, t["exits"])
        elif kind == "switch":
            read(st[1])
            entry = dict(k)
            t = {"depth": depth, "entry": entry, "exits": None, "looping": False, "once": False}
            targets.append(t)
            state["reach"] = False
            default = False
            for lid, it in st[2][1]:
                if it[0] == "label":
                    default |= it[1]
                    if "switch_no_reset" not in m:
                        k.update(entry)
                    state["reach"] = True
                    continue
                node(lid, it, depth + 1)
            if state["reach"]:
                exit_to(t)
            if not default:
                t["exits"] = meet(t["exits"], set())
            targets.pop()
            after(entry, depth, t["exits"])
        elif kind == "break" or kind == "jump":
            exit_to(targets[0] if "break_outer" in m else targets[-1])
            state["reach"] = False
        elif kind == "dispatch":
            # (The model does not follow `vm_j`: every way the hand-off may go.)
            exit_to(targets[-1])
            if st[2]:
                t = next(t for t in reversed(targets) if t["looping"])
                if t["once"]:
                    exit_to(t)
        elif kind == "continue":
            t = next(t for t in reversed(targets) if t["looping"])
            if t["once"] and "continue_once_ignored" not in m:
                exit_to(t)
            state["reach"] = False

    seq(tree.prog, 0)

    out = {}
    for v, occs in tree.occ.items():
        if need[v] < 0 and "no_da" not in m:
            continue
        sids = [s for s, _ in occs]
        if "lca_first" in m:
            s = tree.stmt_scope[sids[0]]
        else:
            s = tree.stmt_scope[sids[0]]
            for x in sids[1:]:
                s = tree.lca(s, tree.stmt_scope[x])
        if "no_da" not in m:
            # (With every read assigned on every path from the function's entry, `need` is
            # never below the scope that holds all occurrences: what is assigned in a scope is
            # read there or after it. The rise is kept as lean.rs keeps it.)
            while tree.scope_depth[s] > need[v]:
                s = tree.scope_parent[s]
        if "switch_placeable" not in m:
            while not tree.scope_placeable[s]:
                s = tree.scope_parent[s]
        first = sids[0]
        n = tree.child_of(first, s) if tree.within(tree.stmt_scope[first], s) else first
        writes = tree.writes.get(v, [])
        single = len(writes) == 1 or "const_multi" in m
        const = single and writes and writes[0] == n and first == n
        out[v] = (s, n, const)
    return out


# ---- execution ------------------------------------------------------------------------------

UNDEF = ("undef",)
POISON = ("poison",)


class Stop(Exception):
    pass


class Out(Exception):
    def __init__(self, kind, target=None):
        self.kind, self.target = kind, target


def run(tree: Tree, decls, choices, fuel=60):
    """Runs `tree` with the top layout (decls None) or `decls`; returns the read trace and the
    S2 violations. `choices` is the list of branch decisions to take (extended by the caller)."""
    env = {v: UNDEF for v in VARS}
    env["vm_j"] = 0
    born = {v: None for v in VARS}  # the scope instance a value was assigned in
    inst = {}  # scope -> current instance counter
    counter = [0]
    trace = []
    s2 = []
    pos = [0]
    steps = [0]
    by_stmt = {}
    for v, (s, n, const) in (decls or {}).items():
        by_stmt.setdefault(n, []).append((v, const))
    scope_vars = {}
    for v, (s, n, const) in (decls or {}).items():
        scope_vars.setdefault(s, []).append(v)

    def choose(n):
        if pos[0] >= len(choices):
            raise Stop(("more", n))
        c = choices[pos[0]]
        pos[0] += 1
        return c

    def tick():
        steps[0] += 1
        if steps[0] > fuel:
            raise Stop(("fuel",))

    def enter(scope):
        inst[scope] = inst.get(scope, 0) + 1
        for v in scope_vars.get(scope, []):
            env[v] = POISON

    def rd(v):
        trace.append((v, env[v]))
        if decls and v in decls:
            s = decls[v][0]
            if born[v] is not None and born[v] != (s, inst.get(s)):
                s2.append(v)

    def seq(sc, items):
        enter(sc)
        for sid, st in items:
            exec_(sid, st)

    def exec_(sid, st):
        tick()
        for v, const in by_stmt.get(sid, []):
            if not const:
                env[v] = POISON
                born[v] = None
        kind = st[0]
        if kind == "set":
            for v in st[2]:
                rd(v)
            counter[0] += 1
            env[st[1]] = ("val", sid, counter[0])
            if decls and st[1] in decls:
                s = decls[st[1]][0]
                born[st[1]] = (s, inst.get(s))
        elif kind == "use":
            for v in st[1]:
                rd(v)
        elif kind == "return":
            raise Out("return")
        elif kind == "jump":
            env["vm_j"] = st[1]
            raise Out("break")
        elif kind == "setj":
            env["vm_j"] = st[1]
        elif kind == "dispatch":
            if env["vm_j"] != 0:
                if env["vm_j"] == st[1]:
                    env["vm_j"] = 0
                    if st[2]:
                        raise Out("continue")
                raise Out("break")
        elif kind == "break":
            raise Out("break")
        elif kind == "continue":
            raise Out("continue")
        elif kind == "block":
            seq(*st[1])
        elif kind == "if":
            for v in st[1]:
                rd(v)
            if choose(2) == 0:
                seq(*st[2])
            elif st[3] is not None:
                seq(*st[3])
        elif kind == "loop":
            while True:
                tick()
                try:
                    seq(*st[1])
                except Out as o:
                    if o.kind == "break":
                        break
                    if o.kind == "continue":
                        continue
                    raise
        elif kind == "once":
            try:
                seq(*st[1])
            except Out as o:
                if o.kind not in ("break", "continue"):
                    raise
        elif kind == "switch":
            for v in st[1]:
                rd(v)
            sc, items = st[2]
            labels = [i for i, (_, it) in enumerate(items) if it[0] == "label"]
            default = [i for i in labels if items[i][1][1]]
            c = choose(len(labels) + 1)
            start = labels[c] if c < len(labels) else (default[0] if default else None)
            enter(sc)
            if start is not None:
                try:
                    for sid2, it in items[start:]:
                        if it[0] == "label":
                            continue
                        exec_(sid2, it)
                except Out as o:
                    if o.kind != "break":
                        raise

    try:
        seq(*tree.prog)
    except Out as o:
        assert o.kind == "return", o.kind
    return trace, s2


def paths(tree, fuel=60, limit=400):
    """Every choice sequence of a complete run (bounded)."""
    done = []
    stack = [[]]
    while stack and len(done) < limit:
        ch = stack.pop()
        try:
            run(tree, None, ch, fuel)
            done.append(ch)
        except Stop as s:
            if s.args[0][0] == "more":
                for c in range(s.args[0][1]):
                    stack.append(ch + [c])
            # fuel: the run is cut; its prefix is checked by longer-fuel siblings only
    return done


def static_checks(tree: Tree, decls):
    errors = []
    for v, (s, n, const) in decls.items():
        if not tree.scope_placeable[s]:
            errors.append(f"{v}: declared between a switch's labels")
        for sid, _ in tree.occ[v]:
            if not tree.within(tree.stmt_scope[sid], s):
                errors.append(f"{v}: occurrence {sid} outside its scope")
            if sid < n:
                errors.append(f"{v}: occurrence {sid} before its declaration at {n}")
        if const and len(tree.writes.get(v, [])) != 1:
            errors.append(f"{v}: const with {len(tree.writes.get(v, []))} assignments")
    return errors


def check_program(prog, m, fuel=60):
    tree = Tree(prog)
    decls = plan(tree, m)
    errs = static_checks(tree, decls)
    if errs:
        return errs[0]
    for ch in paths(tree, fuel):
        top, _ = run(tree, None, ch, fuel)
        lean, s2 = run(tree, decls, ch, fuel)
        if top != lean:
            return f"S1: reads differ on path {ch}: {top} vs {lean}"
        if s2:
            return f"S2: {s2[0]} read across its scope's entry on path {ch}"
    return None


def sample(seed, n):
    rng = random.Random(seed)
    return [gen_program(rng) for _ in range(n)]


# Hand-written programs each mutant must fail on (the random sample usually finds them too).
P = {
    "carried": [("set", "v1", []), ("loop", [("use", ["v1"]), ("set", "v1", ["v1"]), ("if", [], [("break",)], None)])],
    "one_arm": [("loop", [("if", [], [("set", "v1", [])], None), ("use", ["v1"]), ("if", [], [("break",)], None)])],
    "break_meet": [("loop", [("once", [("if", [], [("break",)], None), ("set", "v1", [])]), ("use", ["v1"]), ("if", [], [("break",)], None)])],
    "loop_break": [("set", "v1", []), ("loop", [("if", [], [("break",)], None), ("set", "v1", ["v1"])]), ("use", ["v1"])],
    "loop_exit": [("loop", [("if", [], [("break",)], None), ("set", "v1", [])]), ("use", ["v1"])],
    "switch_share": [("loop", [("switch", [], [("label", False), ("set", "v1", []), ("break",), ("label", False), ("use", ["v1"]), ("break",)]), ("if", [], [("break",)], None)])],
    "continue_once": [("loop", [("once", [("if", [], [("continue",)], None), ("set", "v1", [])]), ("use", ["v1"]), ("if", [], [("break",)], None)])],
    "two_sets": [("block", [("set", "v1", []), ("use", ["v1"]), ("set", "v1", ["v1"]), ("use", ["v1"])])],
    "switch_only": [("switch", [], [("label", False), ("set", "v1", []), ("use", ["v1"]), ("break",)])],
    "lca": [("if", [], [("set", "v1", [])], [("set", "v1", [])]), ("use", ["v1"])],
    "siblings": [("loop", [("block", [("set", "v1", [])]), ("block", [("use", ["v1"])]), ("if", [], [("break",)], None)])],
    # A `case` sets `vm_j` and falls through to `default` (review of W12-227, cases.py): the
    # hand-off after the `do` must see `vm_j` 7, so `v1` is not assigned on every way to its
    # read and keeps the value of the run before.
    "switch_fall_j": [("loop", [
        ("once", [
            ("switch", [], [("label", False), ("setj", 7), ("label", True), ("break",)]),
            ("dispatch", 7, False),
            ("set", "v1", []),
        ]),
        ("use", ["v1"]),
        ("if", [], [("break",)], None),
    ])],
}

MUTANTS = [
    "no_da",
    "loop_backedge",
    "if_union",
    "break_ignored",
    "switch_no_reset",
    "continue_once_ignored",
    "const_multi",
    "switch_placeable",
    "lca_first",
    "if_no_else_unreachable",
    "break_outer",
    "once_no_fallthrough",
]


def scope_part(m, seed, n):
    for name, prog in P.items():
        err = check_program(prog, m)
        if err:
            return f"{name}: {err}"
    for i, prog in enumerate(sample(seed, n)):
        err = check_program(prog, m)
        if err:
            return f"random #{i}: {err}"
    return None


# ---- the Rust planner on the same programs --------------------------------------------------


def render(prog):
    """The program as the printer's text (one statement a line)."""
    out = []
    cond = [0]

    def c(reads):
        cond[0] += 1
        return f"c{cond[0]}({', '.join(reads)})" if reads else f"c{cond[0]}()"

    def seq(s):
        for st in s:
            k = st[0]
            if k == "set":
                out.append(f"{st[1]} = f({', '.join(st[2])});")
            elif k == "use":
                out.append(f"x = g({', '.join(st[1])});")
            elif k == "if":
                out.append(f"if ({c(st[1])}) {{")
                seq(st[2])
                if st[3] is not None:
                    out.append("} else {")
                    seq(st[3])
                out.append("}")
            elif k == "loop":
                out.append("while (true) {")
                seq(st[1])
                out.append("}")
            elif k == "once":
                out.append("do {")
                seq(st[1])
                out.append("} while (false);")
            elif k == "block":
                out.append("{")
                seq(st[1])
                out.append("}")
            elif k == "switch":
                out.append(f"switch ({c(st[1])}) {{")
                n = 0
                for it in st[2]:
                    if it[0] == "label":
                        out.append("default:" if it[1] else f"case {n}u:")
                        n += 1
                    else:
                        seq([it])
                out.append("}")
            elif k == "jump":
                out.append(f"vm_j = {st[1]}u; break;")
            elif k == "setj":
                out.append(f"vm_j = {st[1]}u;")
            elif k == "dispatch":
                cont = "continue; " if st[2] else ""
                out.append(f"if (vm_j != 0u) {{ if (vm_j == {st[1]}u) {{ vm_j = 0u; {cont}}} break; }}")
            else:
                out.append(f"{k};")

    seq(prog)
    return "\n".join(out) + "\n"


def parse_rust_output(text):
    """The Rust planner's output: (program, decls) in the model's terms, re-parsed from text.
    A declaration line `uint a, b;` or `const uint v = ...;` is placed on the next statement."""
    lines = [l for l in text.split("\n") if l]
    pos = [0]
    pending = []
    decl_at = {}

    def stmt_list(until):
        items = []
        while pos[0] < len(lines):
            l = lines[pos[0]]
            if l in until:
                return items, l
            pos[0] += 1
            m = re.fullmatch(r"uint ((?:v\d+\{\}, )*v\d+\{\});", l)
            if m:
                pending.extend(x[:-2] for x in m.group(1).split(", "))
                continue
            const = None
            cm = re.fullmatch(r"const uint (v\d+) = (.*)", l)
            if cm:
                const = cm.group(1)
                l = f"{cm.group(1)} = {cm.group(2)}"
            here = [(v, False) for v in pending] + ([(const, True)] if const else [])
            pending.clear()
            st = one(l)
            if here:
                decl_at[id(st)] = here
            items.append(st)
        return items, None

    def reads_of(text):
        return re.findall(r"\bv\d+\b", text)

    def one(l):
        m = re.fullmatch(r"if \(vm_j != 0u\) \{ if \(vm_j == (\d+)u\) \{ vm_j = 0u; (continue; )?\} break; \}", l)
        if m:
            return ("dispatch", int(m.group(1)), bool(m.group(2)))
        m = re.fullmatch(r"vm_j = (\d+)u; break;", l)
        if m:
            return ("jump", int(m.group(1)))
        m = re.fullmatch(r"vm_j = (\d+)u;", l)
        if m:
            return ("setj", int(m.group(1)))
        if l.startswith("if ("):
            then, end = stmt_list({"}", "} else {"})
            pos[0] += 1
            other = None
            if end == "} else {":
                other, _ = stmt_list({"}"})
                pos[0] += 1
            return ("if", reads_of(l), then, other)
        if l == "while (true) {":
            body, _ = stmt_list({"}"})
            pos[0] += 1
            return ("loop", body)
        if l == "do {":
            body, _ = stmt_list({"} while (false);"})
            pos[0] += 1
            return ("once", body)
        if l == "{":
            body, _ = stmt_list({"}"})
            pos[0] += 1
            return ("block", body)
        if l.startswith("switch ("):
            items = []
            while lines[pos[0]] != "}":
                ll = lines[pos[0]]
                if ll.startswith("case ") or ll == "default:":
                    pos[0] += 1
                    items.append(("label", ll == "default:"))
                    continue
                got, _ = stmt_list({"}"} | {x for x in lines if x.startswith("case ") or x == "default:"})
                items.extend(got)
            pos[0] += 1
            return ("switch", reads_of(l), items)
        if l in ("break;", "continue;", "return;"):
            return (l[:-1],)
        m = re.fullmatch(r"(v\d+) = f\((.*)\);", l)
        if m:
            return ("set", m.group(1), reads_of(m.group(2)))
        m = re.fullmatch(r"x = g\((.*)\);", l)
        assert m, l
        return ("use", reads_of(m.group(1)))

    prog, _ = stmt_list(set())
    return prog, decl_at


# Mutants of lean.rs itself, applied to the checkout for one `cargo test` run and then undone
# (`--rust --mutations`): (the text, what it becomes).
RUST_MUTANTS = {
    # A `case` label resets `vm_j` to the switch's, ignoring a fall-through that set it.
    "rust_switch_j_reset": (
        "                        self.j = match fall {\n"
        "                            Some(fall) if fall != j => None,\n"
        "                            _ => j,\n"
        "                        };\n",
        "                        let _ = fall;\n                        self.j = j;\n",
    ),
}


def rust_part(seed, n, mutant=None):
    progs = sample(seed, n) + list(P.values())
    original = LEAN_RS.read_text()
    if mutant is not None:
        old, new = RUST_MUTANTS[mutant]
        if original.count(old) != 1:
            return f"mutant {mutant}: its text is not in lean.rs once"
        LEAN_RS.write_text(original.replace(old, new))
    try:
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in.txt", Path(d) / "out.txt"
            src.write_text("\0".join(render(p) for p in progs))
            env = dict(os.environ, VICTORY_LEAN_SCOPE_IN=str(src), VICTORY_LEAN_SCOPE_OUT=str(dst))
            cmd = ["cargo", "test", "-q", "-p", "victory-shader", "--lib", "lean_tests::scope_corpus_from_env", "--", "--ignored"]
            r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                return f"cargo test failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
            outs = dst.read_text().split("\0")
    finally:
        if mutant is not None:
            LEAN_RS.write_text(original)
    for i, (prog, text) in enumerate(zip(progs, outs)):
        if text == "<none>":
            return f"program {i}: the Rust planner gave up"
        got, decl_at = parse_rust_output(text)
        tree = Tree(prog)
        # Map the Rust declarations onto the model's statement ids, by re-indexing the
        # re-parsed program (same shape: declarations are not statements).
        tree2 = Tree(got)
        if tree2.stmt_scope != tree.stmt_scope:
            return f"program {i}: the Rust output changed the statements"
        decls = {}
        ids = {}

        def walk(seq_a, seq_b):
            for (sid, sa), sb in zip(seq_a[1], [x for x in seq_b]):
                ids[id(sb)] = sid
                for sub_a, sub_b in subs(sa, sb):
                    walk(sub_a, sub_b)

        def subs(sa, sb):
            k = sa[0]
            if k == "if":
                yield sa[2], sb[2]
                if sa[3] is not None:
                    yield sa[3], sb[3]
            elif k in ("loop", "once", "block"):
                yield sa[1], sb[1]
            elif k == "switch":
                body, items = sa[2]
                yield (body, [x for x in items if x[1][0] != "label"]), [x for x in sb[2] if x[0] != "label"]

        walk(tree.prog, got)
        for key, here in decl_at.items():
            sid = ids[key]
            for v, const in here:
                decls[v] = (tree.stmt_scope[sid], sid, const)
        errs = static_checks(tree, decls)
        if errs:
            return f"program {i}: {errs[0]}\n{text}"
        for ch in paths(tree):
            top, _ = run(tree, None, ch)
            lean, s2 = run(tree, decls, ch)
            if top != lean or s2:
                return f"program {i}: S1/S2 fail on path {ch}\n{render(prog)}--- rust ---\n{text}"
    return None


# ---------------------------------------------------------------------------------------------
# Part 2: the buffer helpers (Z3)
# ---------------------------------------------------------------------------------------------


# The comparison operators of lean.rs's `vm_fits` (each offset width) and `vm_bfits` (a full
# U32 view), which lean `vm_cld` reaches through `vm_cat`: read from the source, not assumed.
FITS_RE = {
    64: re.compile(r"static inline bool vm_fits\(ulong size, ulong off, ulong n\) \{ return size (>=|>) n && off (<=|<) size - n; \}"),
    32: re.compile(r"static inline bool vm_fits\(uint size, uint off, uint n\) \{ return size (>=|>) n && off (<=|<) size - n; \}"),
}
BFITS_RE = re.compile(r"static inline bool vm_bfits\(bool full, uint size, uint off, uint n\) \{ return full \? off (<=|<) 0xffffffffu - \(n - 1u\) : vm_fits\(size, off, n\); \}")
CLD_RE = {
    64: re.compile(r"static inline uint vm_cld\(VCBuf b, ulong off\) \{\n    return \*\(constant uint\*\)vm_cat\(b, off, (\d+)ul\);\n\}"),
    32: re.compile(r"static inline uint vm_cld\(VCBuf b, uint off\) \{\n    return \*\(constant uint\*\)vm_cat\(b, off, (\d+)u\);\n\}"),
}
CAT_RE = {
    64: "    return vm_fits(b.size, off, n) ? b.p + off : (constant uchar*)&vm_zero_u4;",
    32: "    return vm_bfits(b.full, b.size, off, n) ? b.p + off : (constant uchar*)&vm_zero_u4;",
}


def lean_text(m):
    """lean.rs as read, with the source mutants of `m` applied."""
    lean = LEAN_RS.read_text()
    if "pin_drift" in m:
        lean = lean.replace("y ? q + 4ul : q", "q + 4ul")
    if "pin_cld_zero" in m:
        lean = lean.replace("    return *(constant uint*)vm_cat(b, off, 4ul);", "    return 0u;")
        lean = lean.replace("    return *(constant uint*)vm_cat(b, off, 4u);", "    return 0u;")
    if "cld_lt" in m:
        # Lean vm_cld's bound, `off <= size - n` in vm_fits (both widths), made strict.
        lean = lean.replace("&& off <= size - n; }", "&& off < size - n; }")
    return lean


def helpers_part(m):
    import z3

    errors = []
    lean_src = lean_text(m)
    ops = {">=": z3.UGE, ">": z3.UGT, "<=": z3.ULE, "<": z3.ULT}
    for width in (32, 64):
        bv = lambda x: z3.BitVecVal(x, width)
        size, off = z3.BitVecs("size off", width)
        full = z3.Bool("full")
        maxv = bv((1 << width) - 1)
        mem = z3.Function(f"mem{width}", z3.BitVecSort(width), z3.BitVecSort(32))
        Z = z3.BitVecVal(0, 32)

        def fits(n):
            n = bv(n)
            plain = z3.And(z3.UGE(size, n), z3.ULE(off, size - n))
            if width == 32:
                # vm_bfits: a full (root) view holds [off, off + n) when off + n - 1 does not wrap.
                return z3.If(full, z3.ULE(off, maxv - (n - 1)), plain)
            return plain

        # The plain helpers (abi.rs): the U32 tail tests `vm_bfits` per lane; the wide one
        # `off >= size` and then `rem = size - off >= 4k + 4`.
        def plain_lane(k, whole_n):
            whole = fits(whole_n)
            if width == 32:
                lane_in = fits(4 * (k + 1))
            else:
                lane_in = z3.And(z3.ULT(off, size), z3.UGE(size - off, bv(4 * (k + 1))))
            tail = z3.If(lane_in, mem(off + bv(4 * k)), Z) if k < 3 else Z
            return z3.If(whole, mem(off + bv(4 * k)), tail)

        reads = []  # (guard, address) of every lean read, for safety

        def view_ok(addr):
            """A whole dword inside the view: [addr, addr + 4) within [0, size), no wrap."""
            if width == 32:
                return z3.If(full, z3.ULE(addr, maxv - 3), z3.And(z3.UGE(size, bv(4)), z3.ULE(addr, size - bv(4))))
            return z3.And(z3.UGE(size, bv(4)), z3.ULE(addr, size - bv(4)))

        # Lean vm_cld4: one packed read at vm_cat(off, 16) (the zero row unless whole), the tail
        # lanes at vm_cat-style selects.
        whole = fits(16)
        zero = z3.Bool("zero_row")  # a read of the zero row: value 0
        lean_cld4 = []
        for k in range(4):
            packed = z3.If(whole, mem(off + bv(4 * k)), Z)
            if k < 3:
                n = 4 * (k + 1) if "cld4_wrong_fit" not in m else 4
                c = fits(n)
                tail = z3.If(c, mem(off + bv(4 * k)), Z)
                reads.append((z3.And(z3.Not(whole), c), off + bv(4 * k)))
            else:
                tail = Z
            lean = z3.If(whole, packed, tail) if "cld4_whole_only" not in m else packed
            lean_cld4.append(lean)
            reads.append((whole, off + bv(4 * k)))
        for k in range(4):
            s = z3.Solver()
            s.add(lean_cld4[k] != plain_lane(k, 16))
            if width == 32:
                s.add(z3.Implies(full, size == maxv))
            if s.check() == z3.sat:
                errors.append(f"vm_cld4 lane {k} ({width}-bit offsets) differs: {s.model()}")
                break
        # Lean vm_cld: one read at vm_cat(off, n), the view's dword or the zero row's, with n
        # and vm_cat's bound (vm_fits, and vm_bfits for a full U32 view) read from lean.rs.
        fits_m = FITS_RE[width].search(lean_src)
        cld_m = CLD_RE[width].search(lean_src)
        bfits_m = BFITS_RE.search(lean_src) if width == 32 else None
        if not fits_m or not cld_m or CAT_RE[width] not in lean_src or (width == 32 and not bfits_m):
            errors.append(f"lean.rs: vm_cld ({width}-bit offsets) is not vm_cat over vm_fits as modelled")
            continue
        size_op, off_op = ops[fits_m.group(1)], ops[fits_m.group(2)]

        def lean_fits(n):
            n = bv(n)
            plain = z3.And(size_op(size, n), off_op(off, size - n))
            if width == 32:
                return z3.If(full, ops[bfits_m.group(1)](off, maxv - (n - 1)), plain)
            return plain

        cld_n = int(cld_m.group(1))
        lean_cld = z3.If(lean_fits(cld_n), mem(off), Z) if "cld_zero" not in m else Z
        # The plain vm_cld (abi.rs): `vm_in(b.size, off)` (wide) or `vm_bin(b.full, b.size, off)`
        # (U32) ? the view's dword : 0.
        plain_cld = z3.If(fits(4), mem(off), Z)
        s = z3.Solver()
        s.add(lean_cld != plain_cld)
        if width == 32:
            s.add(z3.Implies(full, size == maxv))
        if s.check() == z3.sat:
            errors.append(f"vm_cld ({width}-bit offsets) differs: {s.model()}")
        reads.append((lean_fits(cld_n), off))
        # Lean vm_ld4 (device): whole -> packed; else !fits4 -> 0; else every lane reads inside.
        f4, f8, f12 = fits(4), fits(8), fits(12)
        a_y = z3.If(f8, off + bv(4), off) if "ld4_unselected" not in m else off + bv(4)
        a_z = z3.If(f12, off + bv(8), off)
        lean_ld4 = [
            z3.If(whole, mem(off), z3.If(f4, mem(off), Z)),
            z3.If(whole, mem(off + bv(4)), z3.If(f4, z3.If(f8, mem(a_y), Z), Z)),
            z3.If(whole, mem(off + bv(8)), z3.If(f4, z3.If(f12 if "ld4_keep_wrong" not in m else f4, mem(a_z), Z), Z)),
            z3.If(whole, mem(off + bv(12)), Z),
        ]
        for k in range(4):
            s = z3.Solver()
            s.add(lean_ld4[k] != plain_lane(k, 16))
            if width == 32:
                s.add(z3.Implies(full, size == maxv))
            if s.check() == z3.sat:
                errors.append(f"vm_ld4 lane {k} ({width}-bit offsets) differs: {s.model()}")
                break
        ld4_reads = [(whole, off + bv(4 * k)) for k in range(4)]
        ld4_reads += [(z3.And(z3.Not(whole), f4), off), (z3.And(z3.Not(whole), f4), a_y), (z3.And(z3.Not(whole), f4), a_z)]
        for guard, addr in reads + ld4_reads:
            s = z3.Solver()
            if width == 32:
                s.add(z3.Implies(full, size == maxv))
            s.add(guard, z3.Not(view_ok(addr)))
            if s.check() == z3.sat:
                errors.append(f"a lean read ({width}-bit) leaves its view at {addr}: {s.model()}")
                break
        # The D3D 256-byte CBV alignment would make the tail unreachable, but host views are
        # clamped: a 16-byte row at a 16-byte offset can straddle a clamped view's end.
        if width == 32:
            s = z3.Solver()
            s.add(z3.Not(full), off & bv(15) == bv(0), z3.ULT(off, size), z3.Not(whole))
            if s.check() != z3.sat:
                errors.append("no straddling row: the tail would be dead")
            s = z3.Solver()
            s.add(z3.Not(full), off & bv(15) == bv(0), size & bv(15) == bv(0), z3.ULT(off, size), z3.Not(whole))
            if s.check() != z3.unsat:
                errors.append("an aligned view still straddles")
    return errors


# The SRV texel bounds `ops.rs` keeps in every form (D3D reads 0 out of bounds; Metal reads
# (0, 0, 0, 1) for a format without alpha, which a component mapping can route to any channel).
SRV_BOUNDS = (
    "            if !h.uav {\n"
    "                inside.push(\"vm_l < vm_t.get_num_mip_levels()\".to_string());\n"
    "                inside.extend(texel_bounds(h.kind, \"vm_l\"));\n"
    "            } else if reads_alpha {\n"
)


def pins_part(m):
    lean = lean_text(m)
    ops = OPS_RS.read_text()
    abi = ABI_RS.read_text()
    errors = []
    pins = [
        "    return vm_fits(b.size, off, n) ? b.p + off : (constant uchar*)&vm_zero_u4;",
        "    return vm_bfits(b.full, b.size, off, n) ? b.p + off : (constant uchar*)&vm_zero_u4;",
        "    return vm_fits(b.size, off, 16ul) ? v : vm_cld4_tail(b, off);",
        "    return vm_bfits(b.full, b.size, off, 16u) ? v : vm_cld4_tail(b, off);",
        "                 *(constant uint*)(vm_fits(b.size, off, 8ul) ? b.p + off + 4ul : z),",
        "                 *(constant uint*)(vm_bfits(b.full, b.size, off, 12u) ? b.p + off + 8u : z),",
        "    if (!vm_in(b.size, off)) return uint4(0u);",
        "    if (!vm_bin(b.full, b.size, off)) return uint4(0u);",
        "    uint ly = *(device const uint*)(y ? q + 4ul : q);",
        "    uint lz = *(device const uint*)(z ? q + 8u : q);",
        "    return uint4(*(device const uint*)q, y ? ly : 0u, z ? lz : 0u, 0u);",
        "constant uint4 vm_zero_u4 = uint4(0u);",
        # vm_cld, wide and U32: one load at vm_cat's address.
        "static inline uint vm_cld(VCBuf b, ulong off) {\n    return *(constant uint*)vm_cat(b, off, 4ul);\n}",
        "static inline uint vm_cld(VCBuf b, uint off) {\n    return *(constant uint*)vm_cat(b, off, 4u);\n}",
    ]
    plain_pins = [
        "static inline uint vm_cld(VCBuf b, ulong off) {\n    return vm_in(b.size, off) ? *(constant uint*)(b.p + off) : 0u;\n}",
        "static inline uint vm_cld(VCBuf b, uint off) {\n    return vm_bin(b.full, b.size, off) ? *(constant uint*)(b.p + off) : 0u;\n}",
    ]
    if "srv_unguarded" in m:
        ops = ops.replace(SRV_BOUNDS, SRV_BOUNDS.replace("            if !h.uav {\n", "            if !h.uav && !self.lean {\n"))
    for p in pins:
        if p not in lean:
            errors.append(f"lean.rs lost a modelled line: {p.strip()}")
    for p in plain_pins:
        if p not in abi:
            errors.append(f"abi.rs lost a modelled line: {p.strip()}")
    if ops.count(SRV_BOUNDS) != 1 or "!self.lean" in ops or "self.lean {" in ops.split("fn texture_load", 1)[1].split("\n    fn ", 1)[0]:
        errors.append("ops.rs: an SRV texel load is not bounds-checked in every form")
    return errors


# ---------------------------------------------------------------------------------------------


def check(m, seed, n, rust=False):
    errs = []
    e = scope_part(m, seed, n)
    if e:
        errs.append("scope: " + e)
    errs += helpers_part(m)
    errs += pins_part(m)
    rust_mutants = [mu for mu in m if mu in RUST_MUTANTS]
    if rust and (not m or rust_mutants):
        e = rust_part(seed, n, rust_mutants[0] if rust_mutants else None)
        if e:
            errs.append("rust: " + e)
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", action="store_true")
    ap.add_argument("--rust", action="store_true", help="also run the Rust planner on the sample")
    ap.add_argument("--seed", type=int, default=227)
    ap.add_argument("--programs", type=int, default=3000)
    a = ap.parse_args()
    errs = check(set(), a.seed, a.programs, a.rust)
    if errs:
        print("FAIL")
        for e in errs:
            print("  " + e)
        return 1
    print(f"PASS: {a.programs + len(P)} programs (S1 reads, S2 scope entries, S3 placement), buffer helpers (32/64-bit), pins"
          + (", Rust planner" if a.rust else ""))
    if a.mutations:
        mutants = MUTANTS + [
            "cld4_wrong_fit", "cld4_whole_only", "cld_zero", "ld4_unselected", "ld4_keep_wrong",
            "pin_drift", "pin_cld_zero", "srv_unguarded", "cld_lt",
        ]
        if a.rust:
            mutants += list(RUST_MUTANTS)
        missed = []
        for mu in mutants:
            errs = check({mu}, a.seed, a.programs, a.rust)
            print(f"  mutant {mu}: {'caught: ' + errs[0][:110] if errs else 'MISSED'}")
            if not errs:
                missed.append(mu)
        if missed:
            print(f"FAIL: {len(missed)} mutant(s) missed")
            return 1
        print(f"PASS: {len(mutants)}/{len(mutants)} mutants caught")
    return 0


if __name__ == "__main__":
    sys.exit(main())
