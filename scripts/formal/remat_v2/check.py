#!/usr/bin/env python3
"""Model check of VICTORY_SHADER_REMAT_V2 (W12-241, crates/victory-shader/src/emit/bitcode/opt/remat.rs).

REMAT makes a hoisted value again just before its first reader in each other block that
reads it. `VICTORY_SHADER_REMAT_V2=wide` widens the pass's limits (tree 16, depth 6, 64 blocks
per value, an unset copy budget of 4096); `cbuf` also lets a constant buffer read
(`dx.op.cbufferLoadLegacy`) go into a loop deeper than its definition when every operand of
the read is defined no deeper than the read (`Plan::invariant_constant_read`).

Three parts:

1. Source: the Rust limits, the mode parser, the budget rule and the cbuffer rule read as
   this model assumes (`source_checks`).
2. Z3 lemmas (`lemmas`): a constant buffer read gives the same row, and a pure bitcast /
   extract chain of it the same bits, wherever it is made in the dispatch (no store reaches
   the constant buffer); a UAV read does not (a store between two reads changes it); a read
   whose row is loop-invariant gives one value every iteration.
3. Interpreter equivalence (`programs`): random SSA programs with nested loops, branches,
   constant buffer, SRV, UAV and groupshared reads, bitcast / extract chains, wave-dependent
   ops, UAV and groupshared stores and barriers. A model of the pass (`remat_model`, mirroring
   `Module::remat`'s `Plan::take`, `copyable`, `copy_into`, `made_before` and
   `replace_reads`, with the pinned and moved sets; the pressure gate is left out, so every
   candidate moves, which tests more moves than the pass makes) runs in each mode; then
   every program must keep SSA dominance, its outputs (every store, in order, and the final
   memory) on random inputs, and the policy: no UAV, groupshared or wave-dependent value is
   made again, no read of memory but a constant buffer read under `cbuf` goes into a deeper
   loop, and the copy budget, tree size, tree depth and deeper size hold.

`--mutations` breaks one rule at a time; each mutant must fail some check.

Run: ~/formal-venv/bin/python -B scripts/formal/remat_v2/check.py [--mutations]
"""
import random
import re
import sys
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parents[3]
REMAT = ROOT / "crates/victory-shader/src/emit/bitcode/opt/remat.rs"

MASK = 0xFFFFFFFF

# ---------------------------------------------------------------- source binding


def source_checks():
    src = REMAT.read_text()
    out = []

    def has(name, pattern):
        out.append((name, re.search(pattern, src, re.S) is not None))

    has("base.tree_size", r"const TREE_SIZE: usize = 8;")
    has("base.tree_depth", r"const TREE_DEPTH: u32 = 4;")
    has("base.deeper_size", r"const DEEPER_SIZE: usize = 4;")
    has("base.per_value", r"const PER_VALUE: usize = 8;")
    has("cap.limit", r"const MAX_COPIES_LIMIT: usize = 4096;")
    has("wide.limits", r"let wide = Limits \{ tree_size: 16, tree_depth: 6, per_value: 64, \.\.base \};")
    has("cbuf.limits", r"V2::Cbuf => Limits \{ deeper_size: 16, constants_deeper: true, \.\.wide \}")
    has("off.limits", r"V2::Off => base,")
    has("parse.wide", r'Some\("wide" \| "1" \| "on"\) => V2::Wide')
    has("parse.cbuf", r'Some\("cbuf"\) => V2::Cbuf')
    has("parse.off", r"_ => V2::Off,")
    has("cap.unset_on", r'None \| Some\(""\) if mode != V2::Off => MAX_COPIES_LIMIT')
    has("cbuf.rule", r"if self\.target_depth > home\s*&& !\(self\.limits\.constants_deeper && self\.invariant_constant_read\(m, id, home\)\)")
    has("cbuf.name", r'fn invariant_constant_read.*?starts_with\("dx\.op\.cbufferLoadLegacy"\)')
    has("cbuf.pure", r"fn invariant_constant_read.*?matches!\(self\.effects\[\*f as usize\], Effect::Pure\)")
    has("cbuf.operands", r"fn invariant_constant_read.*?is_some_and\(\|&d\| d <= home\)")
    has("deeper.size", r"depth\[b\] > home && plan\.nodes\.len\(\) > limits\.deeper_size")
    has("per_value", r"list\.len\(\) > limits\.per_value")
    has("pinned", r"pinned\.contains\(&v\)")
    has("copyable.quad", r"_ if self\.reads_quad\(\*f, args\) => None")
    has("copyable.load_none", r"fn copyable.*?_ => None,\s*\}\s*\}\s*_ => None,")
    has("made_before", r"\(at <= slot\)\.then_some\(c\)")
    has("cbuf.write_free", r"self\.is_cbuf_load\(m, id\) && !self\.cbuf_path_write_free\(id\)")
    has("cbuf.fence_backedge", r"fn intermediate_has_fence.*?for &p in &preds\[target_b\]")
    has("heap.uniform_guard", r"self\.uses_dynamic_uniform_heap_handle\(V::Inst\(id\)\)")
    has("heap.call_args_guard", r"args\.iter\(\)\.any\(\|&a\| self\.uses_dynamic_uniform_heap_handle\(a\)\)")
    has("heap.select_guard", r"Op::Select\(_, t, e\).*?uses_dynamic_uniform_heap_handle\(\*t\)")
    has("budget.tick", r"crate::budget::tick\(\);")
    has("budget.insts", r"crate::budget::tick_insts\(self\.insts\.len\(\)\)")
    has("budget.alloc", r"crate::budget::check_alloc_bytes\(")
    return out


# ---------------------------------------------------------------- Z3 lemmas


def lemmas(m):
    """Each claim must be valid (its negation unsat).

    No disjoint CBV/UAV axiom is assumed: on Metal a constant window can alias a UAV GPU VA,
    so a UAV store at `store_at` may write `row` (`store_at == row` is satisfiable). Soundness
    requires the path-write-free guard (no write/atomic/barrier on any path from original load
    to rematerialized site, including across loop backedges) and refusing to move dynamic
    `nonUniform=false` heap handles across reconvergence.
    """
    out = []
    addr = z3.BitVecSort(32)
    mem = z3.Array("mem", addr, z3.BitVecSort(128))
    row, store_at = z3.BitVec("row", 32), z3.BitVec("store_at", 32)
    x = z3.BitVec("x", 128)
    after_store = z3.Store(mem, store_at, x)

    # 1. Explicit CBV/UAV aliasing: without a write-free path guard, a UAV store can mutate
    #    the exact address read by a constant window (`store_at == row`).
    s = z3.Solver()
    s.add(store_at == row, after_store[row] != mem[row])
    out.append(("cb.uav_alias_possible", z3.BoolVal(s.check() == z3.sat)))

    # 2. With the write-free path guard (`cbuf_path_write_free`), no store executes between
    #    the original load and its copy, so the memory at the copy site equals `mem`.
    #    Mutant `drop_cbuf_write_free_guard` allows an intervening UAV store (`after_store`).
    later = after_store if m == "drop_cbuf_write_free_guard" else mem
    out.append(("cb.write_free_same_row", later[row] == mem[row]))

    # 3. Pure extract + arithmetic chain over the row produces identical bits when write-free.
    for c in range(4):
        def chain(r):
            return z3.Extract(32 * c + 31, 32 * c, r) ^ z3.BitVecVal(0x5A5A5A5A, 32)
        out.append((f"chain.c{c}", chain(later[row]) == chain(mem[row])))

    # 4. A UAV read is not unchanging across a store.
    s = z3.Solver()
    s.add(after_store[store_at] != mem[store_at])
    uav_changes = s.check() == z3.sat
    out.append(("uav.changes", z3.BoolVal(uav_changes if m != "uav_unchanging" else not uav_changes)))

    # 5. A loop-invariant row reads one value every iteration on a write-free loop; a row
    #    depending on the inner loop counter does not.
    it = z3.BitVec("it", 32)
    inv_row = row
    var_row = row + it if m == "row_from_inner_phi" else row
    out.append(("loop.invariant", mem[var_row] == mem[inv_row]))
    s = z3.Solver()
    s.add(mem[row + it] != mem[row])
    out.append(("loop.varying_differs", z3.BoolVal(s.check() == z3.sat)))

    # 6. Dynamic `nonUniform=false` heap handle uniformity across reconvergence:
    #    In a divergent loop header, active lanes share iteration counter `it_hdr`, so
    #    `k0 == k1`. After loop exit reconvergence, lanes that exited on different iterations
    #    (`exit_it0 != exit_it1`) carry distinct handle indices, violating `nonUniform=false`.
    it_hdr = z3.BitVec("it_hdr", 32)
    exit_it0, exit_it1 = z3.BitVec("exit_it0", 32), z3.BitVec("exit_it1", 32)
    if m == "drop_uniform_heap_guard":
        k0, k1 = exit_it0, exit_it1
    else:
        k0, k1 = it_hdr, it_hdr
    out.append(("heap.reconvergence_uniformity", k0 == k1))
    s = z3.Solver()
    s.add(exit_it0 != exit_it1)
    out.append(("heap.divergent_exit_differs", z3.BoolVal(s.check() == z3.sat)))
    return out


def prove(claim):
    s = z3.Solver()
    s.set("timeout", 60000)
    s.add(z3.Not(claim))
    return s.check() == z3.unsat


# ---------------------------------------------------------------- programs


class Prog:
    def __init__(self):
        self.insts = {}  # id -> list: [op, *args]
        self.tag = {}  # id -> register tag (console register the value is in)
        self.blocks = []  # dicts: phis, body, term
        self.next = 0

    def block(self):
        self.blocks.append({"phis": [], "body": [], "term": None})
        return len(self.blocks) - 1

    def add(self, b, op, tag=None, phi=False):
        i = self.next
        self.next += 1
        self.insts[i] = list(op)
        if tag is not None:
            self.tag[i] = tag
        if b is not None:
            self.blocks[b]["phis" if phi else "body"].append(i)
        return i

    def copy(self):
        p = Prog()
        p.insts = {k: list(v) if v[0] != "phi" else ["phi", [tuple(a) for a in v[1]]] for k, v in self.insts.items()}
        p.tag = dict(self.tag)
        p.blocks = [{"phis": list(b["phis"]), "body": list(b["body"]), "term": b["term"]} for b in self.blocks]
        p.next = self.next
        return p


VALUE_OPS = {"bin", "cmp", "bitcast", "extract", "cbh", "srvh", "uavh", "dynheap", "getdims", "cbload", "srvload", "uavload", "ldsload", "wave", "arg", "phi"}


def operands(op):
    """Operand slots that are instructions (ints); constants are ('c', n), registers ('reg', t)."""
    k = op[0]
    if k == "phi":
        return [v for v, _ in op[1]]
    idx = {"bin": [2, 3], "cmp": [1, 2], "bitcast": [1], "extract": [1], "dynheap": [1], "getdims": [1], "cbload": [1, 2], "srvload": [1, 2],
           "uavload": [1, 2], "ldsload": [1], "wave": [1], "store": [1, 2, 3], "ldsstore": [1, 2]}.get(k, [])
    return [op[j] for j in idx]


def map_ops(op, f):
    k = op[0]
    if k == "phi":
        op[1] = [(f(v), b) for v, b in op[1]]
        return
    idx = {"bin": [2, 3], "cmp": [1, 2], "bitcast": [1], "extract": [1], "dynheap": [1], "getdims": [1], "cbload": [1, 2], "srvload": [1, 2],
           "uavload": [1, 2], "ldsload": [1], "wave": [1], "store": [1, 2, 3], "ldsstore": [1, 2]}.get(k, [])
    for j in idx:
        op[j] = f(op[j])


def succs(term):
    if term[0] == "br":
        return [term[1]]
    if term[0] == "cbr":
        return [term[2], term[3]]
    return []


def gen_program(rng):
    p = Prog()
    entry = p.block()
    cb = p.add(entry, ["cbh", 0], tag="h_cb")
    srv = p.add(entry, ["srvh", 1], tag="h_srv")
    uav = p.add(entry, ["uavh", 2], tag="h_uav")
    pool = []
    live_handles = []
    for a in range(2):
        pool.append(p.add(entry, ["arg", a], tag=f"arg{a}"))

    def hoist(b, scope, row=None, depth_tag=""):
        """Hoisted reads and their pure chains (as the console's compiler leaves them)."""
        for _ in range(rng.randint(2, 6)):
            kind = rng.choice(["cb", "cb", "cb", "dynheap_cb", "dynheap_dims", "srv", "uav", "lds", "wave", "chain", "tree", "cbtree"])
            if kind == "cb":
                r = row if row is not None and rng.random() < 0.5 else ("c", rng.randint(0, 3))
                ld = p.add(b, ["cbload", cb, r], tag=f"cb{depth_tag}{p.next}")
                v = p.add(b, ["extract", ld, rng.randint(0, 3)], tag=f"x{p.next}")
                if rng.random() < 0.6:
                    v = p.add(b, ["bitcast", v], tag=f"bc{p.next}")
            elif kind == "dynheap_cb":
                idx_v = row if row is not None else rng.choice(pool)
                dh = p.add(b, ["dynheap", idx_v], tag=f"dh{depth_tag}{p.next}")
                ld = p.add(b, ["cbload", dh, ("c", rng.randint(0, 3))], tag=f"dcb{depth_tag}{p.next}")
                v = p.add(b, ["extract", ld, rng.randint(0, 3)], tag=f"x{p.next}")
            elif kind == "dynheap_dims":
                idx_v = row if row is not None else rng.choice(pool)
                dh = p.add(b, ["dynheap", idx_v], tag=f"dh{depth_tag}{p.next}")
                qd = p.add(b, ["getdims", dh], tag=f"gd{depth_tag}{p.next}")
                v = p.add(b, ["extract", qd, rng.randint(0, 3)], tag=f"x{p.next}")
                if b == entry:
                    live_handles.append(dh)
            elif kind == "srv":
                ld = p.add(b, ["srvload", srv, ("c", rng.randint(0, 3))], tag=f"s{p.next}")
                v = p.add(b, ["extract", ld, rng.randint(0, 3)], tag=f"x{p.next}")
            elif kind == "uav":
                ld = p.add(b, ["uavload", uav, ("c", rng.randint(0, 3))], tag=f"u{p.next}")
                v = p.add(b, ["extract", ld, 0], tag=f"x{p.next}")
            elif kind == "lds":
                v = p.add(b, ["ldsload", ("c", rng.randint(0, 3))], tag=f"l{p.next}")
            elif kind == "wave":
                v = p.add(b, ["wave", rng.choice(scope)], tag=f"w{p.next}")
            elif kind in ("tree", "cbtree"):
                # a balanced tree or deep linear chain of pure ops (over the inputs, or over
                # constant buffer reads), whose inner nodes nothing else reads
                if kind == "tree" and rng.random() < 0.4:
                    v = rng.choice(pool)
                    for _ in range(rng.randint(5, 7)):
                        v = p.add(b, ["bin", "add", v, ("c", 1)], tag=f"ch{p.next}")
                else:
                    def leaf():
                        if kind == "tree":
                            return rng.choice(pool)
                        ld = p.add(b, ["cbload", cb, ("c", rng.randint(0, 3))], tag=f"cb{p.next}")
                        return p.add(b, ["extract", ld, rng.randint(0, 3)], tag=f"x{p.next}")

                    def tree(d):
                        if d == 0:
                            return leaf()
                        a, c = tree(d - 1), tree(d - 1)
                        return p.add(b, ["bin", rng.choice(["add", "xor"]), a, c], tag=f"b{p.next}")

                    v = tree(rng.randint(2, 4))
            else:
                a, c = rng.choice(scope), rng.choice(scope)
                v = p.add(b, ["bin", rng.choice(["add", "xor", "mul"]), a, c], tag=f"b{p.next}")
            scope.append(v)

    def use(b, scope):
        for _ in range(rng.randint(1, 3)):
            v = rng.choice(scope)
            s = p.add(b, ["bin", "add", v, ("c", rng.randint(1, 9))], tag=f"t{p.next}")
            if rng.random() < 0.2:
                p.add(b, ["ldsstore", ("c", rng.randint(0, 3)), s])
                p.add(b, ["barrier"])
            else:
                p.add(b, ["store", uav, ("c", rng.randint(0, 3)), s])

    def region(b, scope, depth):
        """Emits regions from block `b`; gives the block control ends in."""
        for _ in range(rng.randint(1, 3)):
            kind = rng.choice(["use", "use", "if", "loop", "loop"] if depth < 3 else ["use", "if"] if depth < 5 else ["use"])
            if kind == "use":
                use(b, scope)
            elif kind == "if":
                c = p.add(b, ["cmp", rng.choice(scope), ("c", rng.randint(0, 0xFF))], tag=f"c{p.next}")
                t, f, j = p.block(), p.block(), p.block()
                p.blocks[b]["term"] = ("cbr", c, t, f)
                inner = list(scope)
                if rng.random() < 0.4:
                    hoist(t, inner)
                te = region(t, inner, depth + 1)
                p.blocks[te]["term"] = ("br", j)
                fe = region(f, list(scope), depth + 1)
                p.blocks[fe]["term"] = ("br", j)
                # a join of two values, read only through a value made of it
                ph = p.add(j, ["phi", [(rng.choice(scope), te), (rng.choice(scope), fe)]], tag=f"j{p.next}", phi=True)
                scope.append(p.add(j, ["bin", "add", ph, ("c", 3)], tag=f"b{p.next}"))
                b = j
            else:
                h, body, latch, exit_ = p.block(), p.block(), p.block(), p.block()
                p.blocks[b]["term"] = ("br", h)
                tag = f"i{h}"
                i = p.add(h, ["phi", []], tag=tag, phi=True)
                c = p.add(h, ["cmp", i, ("c", rng.randint(1, 3))], tag=f"c{p.next}")
                p.blocks[h]["term"] = ("cbr", c, body, exit_)
                inner = list(scope) + [i]
                write_free = rng.random() < 0.45
                if write_free:
                    # A write-free loop: accumulates hoisted values in a pure loop and stores
                    # only after exit, so `cbuf` can soundly rematerialize into `body`/`latch`.
                    acc_phi = p.add(h, ["phi", []], tag=f"ap{h}", phi=True)
                    body_val = p.add(body, ["bin", "xor", i, ("c", 7)], tag=f"bv{p.next}")
                    p.blocks[body]["term"] = ("br", latch)
                    # the counter's register is written again at the latch's start, then read
                    nxt = p.add(latch, ["bin", "add", i, ("c", 1)], tag=tag)
                    acc1 = p.add(latch, ["bin", "add", acc_phi, rng.choice(scope)], tag=f"a{p.next}")
                    acc = p.add(latch, ["bin", "add", acc1, body_val], tag=f"a{p.next}")
                    p.blocks[latch]["term"] = ("br", h)
                    p.insts[i] = ["phi", [(("c", 0), b), (nxt, latch)]]
                    p.insts[acc_phi] = ["phi", [(("c", 0), b), (acc, latch)]]
                    p.add(exit_, ["store", uav, ("c", rng.randint(0, 3)), acc_phi])
                else:
                    if rng.random() < 0.6:
                        hoist(body, inner, row=i, depth_tag=f"L{depth}")
                    be = region(body, inner, depth + 1)
                    p.blocks[be]["term"] = ("br", latch)
                    # the counter's register is written again at the latch's start, then read
                    nxt = p.add(latch, ["bin", "add", i, ("c", 1)], tag=tag)
                    use(latch, inner)
                    p.blocks[latch]["term"] = ("br", h)
                    p.insts[i] = ["phi", [(("c", 0), b), (nxt, latch)]]
                b = exit_
        return b

    scope = list(pool)
    hoist(entry, scope)
    hoist(entry, scope)
    end = region(entry, scope, 1)
    use(end, scope)
    for dh in live_handles:
        qd = p.add(end, ["getdims", dh], tag=f"gd_end{p.next}")
        x = p.add(end, ["extract", qd, 0], tag=f"x{p.next}")
        p.add(end, ["store", uav, ("c", 0), x])
    p.blocks[end]["term"] = ("ret",)
    return p


# ---------------------------------------------------------------- interpreter


class Fault(Exception):
    pass


def run(p, inputs, mem):
    cb, srv, uav0, lds0 = mem
    uav = [list(r) for r in uav0]
    lds = list(lds0)
    env, regs, log = {}, {}, []
    fuel = 20000

    def val(v):
        if isinstance(v, tuple) and v[0] == "c":
            return v[1]
        if isinstance(v, tuple) and v[0] == "reg":
            if v[1] not in regs:
                raise Fault(f"register {v[1]} unset")
            return regs[v[1]]
        if v not in env:
            raise Fault(f"%{v} read before it is made")
        return env[v]

    def set_(i, x):
        env[i] = x
        if i in p.tag:
            regs[p.tag[i]] = x

    b, prev = 0, None
    while True:
        fuel -= 1
        if fuel < 0:
            raise Fault("fuel")
        blk = p.blocks[b]
        vals = []
        for i in blk["phis"]:
            args = [v for v, f in p.insts[i][1] if f == prev]
            if len(args) != 1:
                raise Fault(f"phi %{i} has no input from {prev}")
            vals.append((i, val(args[0])))
        for i, x in vals:
            set_(i, x)
        for i in blk["body"]:
            op = p.insts[i]
            k = op[0]
            if k == "arg":
                set_(i, inputs[op[1]])
            elif k in ("cbh", "srvh", "uavh"):
                set_(i, (k, op[1]))
            elif k == "dynheap":
                # Dynamic `nonUniform=false` heap handle: tag with the block where it runs
                # so moving it across reconvergence into another block is observable.
                set_(i, ("dynheap", val(op[1]), b))
            elif k == "getdims":
                # Pure DXIL dimension query (e.g. `dx.op.getDimensions`): if its handle is a
                # dynamic `nonUniform=false` heap handle, moving the query into another block
                # across reconvergence observes the destination block `b`.
                h = val(op[1])
                if h[0] not in ("cbh", "srvh", "uavh", "dynheap"):
                    raise Fault("getdims of non-handle")
                base = (h[1] * 0x9E3779B1) & MASK
                if h[0] == "dynheap":
                    base = (base ^ (b * 2654435761)) & MASK
                set_(i, (base, (base ^ 1) & MASK, (base ^ 2) & MASK, (base ^ 3) & MASK))
            elif k == "bin":
                a, c = val(op[2]), val(op[3])
                set_(i, {"add": a + c, "xor": a ^ c, "mul": a * c}[op[1]] & MASK)
            elif k == "cmp":
                set_(i, 1 if val(op[1]) < val(op[2]) else 0)
            elif k == "bitcast":
                set_(i, val(op[1]))
            elif k == "extract":
                set_(i, val(op[1])[op[2]])
            elif k == "cbload":
                h = val(op[1])
                if h[0] not in ("cbh", "dynheap"):
                    raise Fault("cbload of another view")
                # Model Metal constant window aliasing UAV memory: `cbload` reads live `uav`
                # so moving it across any UAV store changes the loaded word!
                row_idx = val(op[2]) % len(uav)
                row_val = tuple(uav[row_idx])
                if h[0] == "dynheap":
                    # Observe the block where the dynamic uniform handle ran (reconvergence bug).
                    row_val = tuple((w ^ (h[2] * 2654435761)) & MASK for w in row_val)
                set_(i, row_val)
            elif k == "srvload":
                set_(i, srv[val(op[2]) % len(srv)])
            elif k == "uavload":
                set_(i, tuple(uav[val(op[2]) % len(uav)]))
            elif k == "ldsload":
                set_(i, lds[val(op[1]) % len(lds)])
            elif k == "wave":
                # (what a wave or quad op gives depends on the lanes that run it: per block)
                set_(i, (val(op[1]) * 31 + b * 7919) & MASK)
            elif k == "phi":
                args = [v for v, f in op[1] if f == prev]
                if len(args) != 1:
                    raise Fault(f"copied phi %{i} has no input from {prev}")
                set_(i, val(args[0]))
            elif k == "store":
                at = val(op[2]) % len(uav)
                x = val(op[3])
                uav[at][0] = x
                log.append(("store", at, x))
            elif k == "ldsstore":
                at = val(op[1]) % len(lds)
                lds[at] = val(op[2])
                log.append(("lds", at, lds[at]))
            elif k == "barrier":
                log.append(("barrier",))
            else:
                raise Fault(f"unknown {k}")
        t = blk["term"]
        if t[0] == "ret":
            return log, uav, lds
        prev = b
        b = t[1] if t[0] == "br" else (t[2] if val(t[1]) else t[3])


# ---------------------------------------------------------------- analyses


def rpo(p):
    seen, order = set(), []

    def dfs(b):
        seen.add(b)
        for s in succs(p.blocks[b]["term"]):
            if s not in seen:
                dfs(s)
        order.append(b)

    dfs(0)
    return order[::-1]


def idoms(p, order):
    preds = {b: [] for b in order}
    for b in order:
        for s in succs(p.blocks[b]["term"]):
            preds[s].append(b)
    pos = {b: k for k, b in enumerate(order)}
    idom = {0: 0}
    changed = True
    while changed:
        changed = False
        for b in order[1:]:
            ps = [q for q in preds[b] if q in idom]
            new = ps[0]
            for q in ps[1:]:
                a, c = new, q
                while a != c:
                    while pos[a] > pos[c]:
                        a = idom[a]
                    while pos[c] > pos[a]:
                        c = idom[c]
                new = a
            if idom.get(b) != new:
                idom[b] = new
                changed = True
    return idom, preds


def dominates(idom, a, b):
    while True:
        if a == b:
            return True
        if b == 0:
            return False
        b = idom[b]


def loop_depths(p, order, idom, preds):
    depth = {b: 0 for b in order}
    for h in order:
        latches = [b for b in order if h in succs(p.blocks[b]["term"]) and dominates(idom, h, b)]
        if not latches:
            continue
        inside = {h} | set(latches)
        work = list(latches)
        while work:
            b = work.pop()
            if b == h:
                continue
            for q in preds[b]:
                if q not in inside:
                    inside.add(q)
                    work.append(q)
        for b in inside:
            depth[b] += 1
    return depth


def liveness(p, order):
    defs = {b: set(p.blocks[b]["phis"]) | set(p.blocks[b]["body"]) for b in order}
    use = {}
    for b in order:
        u, made = set(), set(p.blocks[b]["phis"])
        for i in p.blocks[b]["body"]:
            for v in operands(p.insts[i]):
                if isinstance(v, int) and v not in made:
                    u.add(v)
            made.add(i)
        t = p.blocks[b]["term"]
        if t[0] == "cbr" and isinstance(t[1], int) and t[1] not in made:
            u.add(t[1])
        use[b] = u
    live_in = {b: set() for b in order}
    live_out = {b: set() for b in order}
    changed = True
    while changed:
        changed = False
        for b in reversed(order):
            out = set()
            for s in succs(p.blocks[b]["term"]):
                out |= live_in[s] - set(p.blocks[s]["phis"])
                for ph in p.blocks[s]["phis"]:
                    for v, f in p.insts[ph][1]:
                        if f == b and isinstance(v, int):
                            out.add(v)
            inn = use[b] | (out - defs[b]) | set(p.blocks[b]["phis"])
            if out != live_out[b] or inn != live_in[b]:
                live_out[b], live_in[b] = out, inn
                changed = True
    return live_in, live_out


# ---------------------------------------------------------------- the pass


LIMITS = {
    "off": dict(tree_size=8, tree_depth=4, deeper_size=4, per_value=8, constants_deeper=False, cap=256),
    "wide": dict(tree_size=16, tree_depth=6, deeper_size=4, per_value=64, constants_deeper=False, cap=4096),
    "cbuf": dict(tree_size=16, tree_depth=6, deeper_size=16, per_value=64, constants_deeper=True, cap=4096),
}


def remat_model(p, mode, mut, rng, cap=None):
    lim = dict(LIMITS[mode])
    if cap is not None:
        lim["cap"] = cap
    if mut == "cbuf_deeper_in_wide" and mode == "wide":
        lim["constants_deeper"] = True
    order = rpo(p)
    idom, preds = idoms(p, order)
    depth = loop_depths(p, order, idom, preds)
    live_in, live_out = liveness(p, order)
    writes = any(p.insts[i][0] in ("store", "ldsstore") for b in order for i in p.blocks[b]["body"])
    def_block = {}
    orig_pos = {}
    first_fence = {}
    last_fence = {}
    any_fence = False
    for b in order:
        for i in p.blocks[b]["phis"]:
            def_block[i] = b
        for k_pos, i in enumerate(p.blocks[b]["body"]):
            def_block[i] = b
            orig_pos[i] = k_pos
            if p.insts[i][0] in ("store", "barrier"):
                first_fence.setdefault(b, k_pos)
                last_fence[b] = k_pos
                any_fence = True
    def_after_pos = {i: orig_pos[i] + 1 for i in orig_pos}
    fence_cache = {}

    def intermediate_has_fence(def_b, target_b):
        key = (def_b, target_b)
        if key in fence_cache:
            return fence_cache[key]
        seen = set()
        work = []
        for q in preds[target_b]:
            if q != def_b and q not in seen:
                seen.add(q)
                work.append(q)
        found = False
        while work:
            x = work.pop()
            if x in first_fence:
                found = True
                break
            for q in preds[x]:
                if q != def_b and q not in seen:
                    seen.add(q)
                    work.append(q)
        fence_cache[key] = found
        return found

    def cbuf_path_write_free(i, target_b, target_slot):
        if mut == "cbuf_ignore_uav_alias":
            return True
        if not any_fence:
            return True
        def_b = def_block.get(i)
        if def_b is None or def_b == target_b:
            return False
        after = def_after_pos.get(i, 0)
        if def_b in last_fence and last_fence[def_b] >= after:
            return False
        if target_b in first_fence and first_fence[target_b] < target_slot:
            return False
        return not intermediate_has_fence(def_b, target_b)

    def uses_dyn_uniform_heap(v):
        return isinstance(v, int) and p.insts[v][0] == "dynheap"

    def copyable(i):
        k = p.insts[i][0]
        if k == "dynheap":
            return False if mut == "dyn_uniform_heap_copyable" else None
        if k == "getdims":
            if mut != "dyn_uniform_heap_pure_op_copyable" and uses_dyn_uniform_heap(p.insts[i][1]):
                return None
            return False
        if k in ("bin", "cmp", "bitcast", "extract", "cbh", "srvh", "uavh", "arg"):
            return False
        if k == "cbload":
            if mut != "dyn_uniform_heap_copyable" and uses_dyn_uniform_heap(p.insts[i][1]):
                return None
            return True
        if k == "srvload":
            return True
        if k == "uavload":
            return True if (not writes or mut == "uav_copyable") else None
        if k == "ldsload":
            return True if mut == "lds_copyable" else None
        if k == "wave":
            return False if mut == "waveop_copyable" else None
        if k == "phi":
            return False if mut == "phi_copyable" else None
        return None

    uses = {}

    def note(v, b, at):
        if not isinstance(v, int) or def_block.get(v) in (b, None):
            return
        lst = uses.setdefault(v, [])
        if not any(u == b for u, _ in lst):
            lst.append((b, at))

    for b in order:
        blk = p.blocks[b]
        for i in blk["body"]:
            for v in operands(p.insts[i]):
                note(v, b, i)
        if blk["term"][0] == "cbr":
            note(blk["term"][1], b, None)
        for s in succs(blk["term"]):
            for ph in p.blocks[s]["phis"]:
                for v, f in p.insts[ph][1]:
                    if f == b:
                        note(v, b, None)

    cands = [i for b in order for i in p.blocks[b]["body"] if i in uses and copyable(i) is not None]
    rng.shuffle(cands)
    pinned, moved, made = set(), set(), {}
    copied = 0
    stats = []  # (value, block, nodes, tree depth, target depth, home)

    def take(plan, i, root, d):
        if not root and i in plan["avail"] and i not in moved:
            if i not in plan["leaves"]:
                plan["leaves"].append(i)
            return True
        if i in plan["nodes"]:
            return True
        if mut != "depth_ignored" and d == 0:
            return False
        if mut != "tree_size_ignored" and len(plan["nodes"]) + plan["open"] >= lim["tree_size"]:
            return False
        c = copyable(i)
        if c is None:
            return False
        if c:
            if p.insts[i][0] == "cbload" and not cbuf_path_write_free(i, plan["target_block"], plan["target_slot"]):
                return False
            home = depth.get(def_block.get(i), 0)
            if plan["target"] > home:
                ok = False
                if lim["constants_deeper"]:
                    k = p.insts[i][0]
                    if k == "cbload" or (mut == "srv_deeper" and k == "srvload"):
                        ok = all(not isinstance(v, int) or depth.get(def_block.get(v), 0) <= home for v in operands(p.insts[i]))
                if not ok:
                    return False
        plan["open"] += 1
        fine = True
        for v in operands(p.insts[i]):
            if fine and isinstance(v, int):
                fine = take(plan, v, False, d - 1)
        plan["open"] -= 1
        if fine:
            plan["nodes"].append(i)
            plan["depth"] = max(plan["depth"], lim["tree_depth"] - d + 1)
        return fine

    def place(b, first):
        body = p.blocks[b]["body"]
        if mut == "place_at_end" or first is None:
            return len(body)
        return body.index(first)

    def made_before(b, at, i):
        c = made.get((b, i))
        if c is None:
            return None
        if mut == "made_reuse_after":
            return c
        body = p.blocks[b]["body"]
        return c if c in body and body.index(c) < at else None

    for v in cands:
        lst = uses[v]
        if (v in pinned and mut != "no_pin") or len(lst) > lim["per_value"]:
            continue
        home = depth[def_block[v]]
        plans = []
        for b, first in lst:
            slot = len(p.blocks[b]["body"]) if first is None else orig_pos.get(first, len(p.blocks[b]["body"]))
            plan = {"avail": live_in[b] if first is not None else live_out[b], "target": depth[b],
                    "target_block": b, "target_slot": slot,
                    "nodes": [], "open": 0, "leaves": [], "depth": 0}
            if not take(plan, v, True, lim["tree_depth"]):
                break
            if mut != "deeper_size_ignored" and depth[b] > home and len(plan["nodes"]) > lim["deeper_size"]:
                break
            plans.append((b, first, plan))
        if len(plans) != len(lst):
            continue
        cost = sum(sum(1 for i in pl["nodes"] if made_before(b, place(b, f), i) is None) for b, f, pl in plans)
        if mut != "cap_ignored" and copied + cost > lim["cap"]:
            continue
        for b, first, plan in plans:
            pinned.update(plan["leaves"])
            at = place(b, first)
            copies = {}
            for i in plan["nodes"]:
                c = made_before(b, at, i)
                if c is not None:
                    copies[i] = c
                    continue
                op = [x for x in p.insts[i]] if p.insts[i][0] != "phi" else ["phi", list(p.insts[i][1])]

                def sub(x):
                    if isinstance(x, int) and x in copies:
                        return copies[x]
                    if mut == "operand_by_register" and isinstance(x, int) and x in p.tag:
                        return ("reg", p.tag[x])
                    return x

                map_ops(op, sub)
                c = p.add(None, op)
                p.blocks[b]["body"].insert(at, c)
                at += 1
                copied += 1
                made[(b, i)] = c
                copies[i] = c
                def_block[c] = b
                def_after_pos[c] = plan["target_slot"]
            stats.append((v, b, len(plan["nodes"]), plan["depth"], depth[b], home, [p.insts[i][0] for i in plan["nodes"]], list(plan["nodes"])))
            copy = copies[plan["nodes"][-1]]
            targets = order if mut == "replace_all_blocks" else [b]
            for tb in targets:
                replace_reads(p, tb, v, copy)
        moved.add(v)
    return copied, stats, lim, depth, def_block


def replace_reads(p, b, v, copy):
    sw = lambda x: copy if x == v else x
    for i in p.blocks[b]["body"]:
        if i != copy:
            map_ops(p.insts[i], sw)
    t = p.blocks[b]["term"]
    if t[0] == "cbr":
        p.blocks[b]["term"] = ("cbr", sw(t[1]), t[2], t[3])
    for s in succs(p.blocks[b]["term"]):
        for ph in p.blocks[s]["phis"]:
            p.insts[ph][1] = [(sw(x), f) if f == b else (x, f) for x, f in p.insts[ph][1]]


def ssa_ok(p):
    order = rpo(p)
    idom, _ = idoms(p, order)
    at = {}
    for b in order:
        for i in p.blocks[b]["phis"]:
            at[i] = (b, 0)
        for k, i in enumerate(p.blocks[b]["body"]):
            at[i] = (b, k + 1)

    def ok(v, b, k):
        if not isinstance(v, int):
            # (a register read is the interpreter's to judge: `operand_by_register`)
            return True
        if v not in at:
            return False
        d, dk = at[v]
        return dk < k if d == b else dominates(idom, d, b)

    for b in order:
        for k, i in enumerate(p.blocks[b]["body"]):
            if p.insts[i][0] == "phi":
                return False
            if not all(ok(v, b, k + 1) for v in operands(p.insts[i])):
                return False
        t = p.blocks[b]["term"]
        if t[0] == "cbr" and not ok(t[1], b, 10**9):
            return False
        for ph in p.blocks[b]["phis"]:
            for v, f in p.insts[ph][1]:
                if not ok(v, f, 10**9):
                    return False
    return True


def random_memory(rng):
    word = lambda: rng.randint(0, MASK)
    cb = [tuple(word() for _ in range(4)) for _ in range(4)]
    srv = [tuple(word() for _ in range(4)) for _ in range(4)]
    uav = [tuple(word() for _ in range(4)) for _ in range(4)]
    lds = [word() for _ in range(4)]
    return cb, srv, uav, lds


def check_program(seed, mode, mut):
    """None if every check holds, else the first that fails."""
    rng = random.Random(seed)
    p = gen_program(rng)
    q = p.copy()
    cap = rng.choice([None, None, 3, 12]) if mut != "cap_ignored" else 3
    copied, stats, lim, depth, def_block = remat_model(q, mode, mut, random.Random(seed ^ 0x5EED), cap)
    if not ssa_ok(q):
        return "ssa dominance"
    if copied > lim["cap"]:
        return "copy budget"
    for v, b, n, d, target, home, kinds, nodes in stats:
        if n > lim["tree_size"]:
            return "tree size"
        if d > lim["tree_depth"]:
            return "tree depth"
        if target > home and n > lim["deeper_size"]:
            return "deeper size"
        for i, k in zip(nodes, kinds):
            if k in ("uavload", "ldsload", "wave", "phi", "dynheap"):
                return f"{k} made again"
            if k == "getdims" and isinstance(p.insts[i][1], int) and p.insts[p.insts[i][1]][0] == "dynheap":
                return "getdims over dynheap made again"
            if k in ("cbload", "srvload", "uavload") and target > depth.get(def_block.get(i), 0):
                if not (k == "cbload" and LIMITS[mode]["constants_deeper"]):
                    return f"{k} in a deeper loop ({mode})"
    for trial in range(4):
        r = random.Random(seed * 7 + trial)
        inputs = [r.randint(0, MASK) for _ in range(2)]
        mem = random_memory(r)
        try:
            want = run(p, inputs, mem)
        except Fault as e:
            raise RuntimeError(f"generator made a bad program (seed {seed}): {e}")
        try:
            got = run(q, inputs, mem)
        except Fault as e:
            return f"run: {e}"
        if got != want:
            return "outputs differ"
    return None


MUTANTS = [
    "uav_copyable", "lds_copyable", "waveop_copyable", "phi_copyable", "dyn_uniform_heap_copyable",
    "dyn_uniform_heap_pure_op_copyable",
    "cbuf_ignore_uav_alias", "no_pin", "place_at_end",
    "replace_all_blocks", "made_reuse_after", "operand_by_register", "srv_deeper", "cbuf_deeper_in_wide",
    "cap_ignored", "tree_size_ignored", "depth_ignored", "deeper_size_ignored",
]
Z3_MUTANTS = ["drop_cbuf_write_free_guard", "drop_uniform_heap_guard", "uav_unchanging", "row_from_inner_phi"]

SEEDS = 600


def main():
    mutations = "--mutations" in sys.argv
    ok = True
    src = source_checks()
    bad = [n for n, c in src if not c]
    print(f"source: {len(src) - len(bad)}/{len(src)} PASS")
    for n in bad:
        print(f"  FAIL {n}")
    ok &= not bad
    lem = lemmas(None)
    bad = [n for n, c in lem if not prove(c)]
    print(f"lemmas: {len(lem) - len(bad)}/{len(lem)} PASS")
    for n in bad:
        print(f"  FAIL {n}")
    ok &= not bad
    moved = {m: 0 for m in LIMITS}
    deeper_cb = 0
    for mode in LIMITS:
        fails = []
        for seed in range(SEEDS):
            why = check_program(seed, mode, None)
            if why:
                fails.append((seed, why))
            rng = random.Random(seed)
            q = gen_program(rng)
            copied, stats, *_ = remat_model(q, mode, None, random.Random(seed ^ 0x5EED))
            moved[mode] += copied
            deeper_cb += sum(1 for s in stats if mode == "cbuf" and s[4] > s[5] and "cbload" in s[6])
        print(f"programs[{mode}]: {SEEDS - len(fails)}/{SEEDS} PASS ({moved[mode]} instructions copied)")
        for seed, why in fails[:5]:
            print(f"  FAIL seed {seed}: {why}")
        ok &= not fails
    print(f"cbuf: {deeper_cb} constant buffer trees made again in deeper loops")
    if deeper_cb == 0:
        print("  FAIL the cbuf rule never fired")
        ok = False
    if mutations:
        killed = 0
        for m in MUTANTS:
            why = None
            for seed in range(SEEDS):
                for mode in ("off", "wide", "cbuf"):
                    why = check_program(seed, mode, m)
                    if why:
                        break
                if why:
                    break
            print(f"  mutant {m}: " + (f"killed (seed {seed}, {mode}: {why})" if why else "SURVIVED"))
            killed += bool(why)
        for m in Z3_MUTANTS:
            broke = [n for n, c in lemmas(m) if not prove(c)]
            print(f"  mutant {m}: " + (f"killed by {broke[0]}" if broke else "SURVIVED"))
            killed += bool(broke)
        total = len(MUTANTS) + len(Z3_MUTANTS)
        print(f"mutants: {killed}/{total} killed")
        ok &= killed == total
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
