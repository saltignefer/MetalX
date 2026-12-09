#!/usr/bin/env python3
"""Z3 proof that VICTORY_METAL_BRIDGE_ENCODE_FAST drops only sends that change nothing.

Model of native/victorymetal/src/unix/encode_filter.h. The filter keeps, per
encoder slot, a known bit and a shadow value. The invariant is

    Inv:  known(slot)  =>  shadow(slot) == encoder(slot)

and a send is dropped only when the encoder already holds the sent value.
Both are checked inductively, for every command kind, from an arbitrary
pre-state satisfying Inv, with every operand symbolic:

- Init: a fresh filter (nothing known) satisfies Inv, whatever the encoder holds.
- Step: Inv before a command => Inv after it, with the fast encoder taking only
  the kept sends and the reference encoder taking all of them.
- Lossless: for every dropped send, encoder state after the full send equals
  the state without it, so fast and reference encoders stay equal.

Buffer slots hold (object, offset, bytes?). Vertex, mesh and object tables
are modelled both separately and as one shared table (Metal may do either);
the filter's aliasing rule must hold in both. Scalar state (pipeline,
depth-stencil, raster fields, viewport, scissor, blend, stencil) is
bit-exact.

Residency: a later useResource:usage:stages: reconfigures the resource, so
the encoder is modelled three ways and the filter must be right in each:
the latest call replaces the resource's declaration; it sets the usage of
only the stages it names; or every call's triple joins a set. The filter
keeps one entry per resource and drops only a repeat of that resource's
latest (usage, stages). Proved inductively and by a bounded run from an
empty filter.

Every rule is then broken one at a time (mutants); each must produce a
counterexample.

Run: ~/formal-venv/bin/python scripts/formal/bridge_encode_filter/check.py
"""
import sys

import z3

V = z3.BitVecSort(64)

# Command kinds over one buffer slot of one stage (render: vertex/mesh/object
# alias group; fragment and compute behave as a group of one).
KINDS = [
    "bind",          # set*Buffer:offset:atIndex:  (object, offset)
    "offset",        # set*BufferOffset:atIndex:   (offset)
    "bytes",         # set*Bytes at this slot
    "alias_bind",    # a bind of the same index in another stage of the alias group
    "alias_offset",  # an offset of the same index in another stage of the alias group
    "icb",           # executeCommandsInBuffer / unknown command
    "other",         # a command on another slot, a draw, a barrier, a fence
]


def slot_step(kind, mut, shared, pre, cmd):
    """One command on one slot. pre: (known, s_obj, s_off, e_obj, e_off, e_bytes).
    Returns (post, sent, dropped_ok) where dropped_ok holds when a dropped send
    leaves the reference encoder's slot as it was."""
    known, s_obj, s_off, e_obj, e_off, e_bytes = pre
    obj, off, any_obj, any_off = cmd
    F = z3.BoolVal(False)
    T = z3.BoolVal(True)
    if kind == "bind":
        same = z3.And(known, s_obj == obj, s_off == off) if "bind_object_only" not in mut else z3.And(known, s_obj == obj)
        sent = z3.Not(same)
        # The reference encoder takes it; the fast one only when sent.
        ref = (obj, off, F)
        fast = (z3.If(sent, obj, e_obj), z3.If(sent, off, e_off), z3.If(sent, F, e_bytes))
        post = (T, obj, off)
        return post, ref, fast
    if kind == "offset":
        if "offset_unknown_drops" in mut:
            same = z3.Or(z3.Not(known), s_off == off)
        else:
            same = z3.And(known, s_off == off)
        sent = z3.Not(same)
        ref = (e_obj, off, e_bytes)
        fast = (e_obj, z3.If(sent, off, e_off), e_bytes)
        post = (known, s_obj, z3.If(sent, off, s_off))
        return post, ref, fast
    if kind == "bytes":
        ref = (z3.BitVecVal(0, 64), z3.BitVecVal(0, 64), T)
        post = (known if "bytes_kept" in mut else F, s_obj, s_off)
        return post, ref, ref
    if kind in ("alias_bind", "alias_offset"):
        # Another stage of the alias group writes the same index. Separate
        # tables: this slot is untouched. Shared: it is overwritten.
        if shared:
            if kind == "alias_bind":
                ref = (any_obj, any_off, F)
            else:
                ref = (e_obj, any_off, e_bytes)
        else:
            ref = (e_obj, e_off, e_bytes)
        post = (known if "no_alias" in mut else F, s_obj, s_off)
        return post, ref, ref
    if kind == "icb":
        ref = (any_obj, any_off, z3.Bool("icb_bytes"))
        post = (known if "icb_kept" in mut else F, s_obj, s_off)
        return post, ref, ref
    ref = (e_obj, e_off, e_bytes)
    return (known, s_obj, s_off), ref, ref


def check_slots(mut, shared):
    """Inductive step over every kind. Returns the first failing kind."""
    for kind in KINDS:
        known = z3.Bool("known")
        s_obj, s_off, e_obj, e_off = z3.BitVecs("s_obj s_off e_obj e_off", 64)
        e_bytes = z3.Bool("e_bytes")
        obj, off, any_obj, any_off = z3.BitVecs("obj off any_obj any_off", 64)
        pre = (known, s_obj, s_off, e_obj, e_off, e_bytes)
        inv_pre = z3.Implies(known, z3.And(s_obj == e_obj, s_off == e_off, z3.Not(e_bytes)))
        (k2, so2, sf2), ref, fast = slot_step(kind, mut, shared, pre, (obj, off, any_obj, any_off))
        # The fast and reference encoders started equal (induction on the
        # chain); they must end equal, and the filter's shadow must hold.
        same_after = z3.And(ref[0] == fast[0], ref[1] == fast[1], ref[2] == fast[2])
        inv_post = z3.Implies(k2, z3.And(so2 == ref[0], sf2 == ref[1], z3.Not(ref[2])))
        s = z3.Solver()
        s.add(inv_pre, z3.Not(z3.And(same_after, inv_post)))
        if s.check() == z3.sat:
            return kind
    return None


def check_init(mut):
    known0 = z3.BoolVal("start_known" in mut)
    s_obj, e_obj = z3.BitVecs("s0 e0", 64)
    s = z3.Solver()
    s.add(z3.Not(z3.Implies(known0, s_obj == e_obj)))
    return s.check() == z3.unsat


def check_scalar(mut):
    """vm_ef_scalar: drop iff known and bit-equal. Floats are compared as
    bits, so -0.0 and +0.0, and NaN payloads, stay distinct."""
    known = z3.Bool("k")
    shadow, enc, value = z3.BitVecs("sh enc val", 32)
    s = z3.Solver()
    if "scalar_float_eq" in mut:
        # C `==` on the floats: fpEQ, under which -0.0 == +0.0 and NaN != NaN.
        # Operands are kept off NaN, so a counterexample is the signed zero.
        fs, fv = z3.fpBVToFP(shadow, z3.Float32()), z3.fpBVToFP(value, z3.Float32())
        same = z3.And(known, z3.fpEQ(fs, fv))
        s.add(z3.Not(z3.fpIsNaN(fs)), z3.Not(z3.fpIsNaN(fv)))
    else:
        same = z3.And(known, shadow == value)
    sent = z3.Not(same)
    ref = value
    fast = z3.If(sent, value, enc)
    s.add(z3.Implies(known, shadow == enc), fast != ref)
    return s.check() == z3.unsat


USE_N = 3  # table entries (VM_EF_USES in the header; the rules do not depend on it)
U32 = z3.BitVecSort(32)
SEMANTICS = ("replace", "per_stage", "union")


def use_filter(mut, table, count, r, u, st):
    """vm_ef_use. table: [(resource, usage, stages)], count: Int. Returns
    (sent, table', count')."""
    n = len(table)
    if "use_permanent_set" in mut:
        # 15f74f5b: every triple seen is remembered for good.
        hit = z3.Or(*[z3.And(i < count, e[0] == r, e[1] == u, e[2] == st) for i, e in enumerate(table)])
        sent = z3.Not(hit)
        new = [tuple(z3.If(z3.And(sent, count == i), x, y) for x, y in zip((r, u, st), e))
               for i, e in enumerate(table)]
        return sent, new, z3.If(z3.And(sent, count < n), count + 1, count)
    first, seen = [], z3.BoolVal(False)
    for i, e in enumerate(table):
        m = z3.And(i < count, e[0] == r, z3.Not(seen))
        first.append(m)
        seen = z3.Or(seen, m)
    found = seen
    if "use_resource_only" in mut:
        drop = found
    else:
        drop = z3.Or(*[z3.And(first[i], e[1] == u, e[2] == st) for i, e in enumerate(table)])
    sent = z3.Not(drop)
    overwrite = "use_no_overwrite" not in mut
    new = []
    for i, e in enumerate(table):
        put = z3.Or(z3.And(first[i], z3.BoolVal(overwrite)), z3.And(z3.Not(found), count == i))
        new.append(tuple(z3.If(put, x, y) for x, y in zip((r, u, st), e)))
    return sent, new, z3.If(z3.And(z3.Not(found), count < n), count + 1, count)


def affects(st, b):
    """Stage b (0..31 a render stage bit, 32 compute) is named by stages st."""
    return z3.If(st == 0, b == 32, z3.And(z3.ULT(b, 32), z3.Extract(0, 0, z3.LShR(st, b)) == 1))


class Encoder:
    """Residency of one encoder under one semantics, as z3 terms."""

    def __init__(self, sem, name):
        self.sem = sem
        if sem == "replace":
            self.du = z3.Function(f"{name}_u", V, U32)
            self.ds = z3.Function(f"{name}_s", V, U32)
            self.calls = []
        elif sem == "per_stage":
            self.d = z3.Function(f"{name}_d", V, U32, U32)
            self.calls = []
        else:
            self.inset = z3.Function(f"{name}_in", V, U32, U32, z3.BoolSort())
            self.calls = []

    def use(self, r, u, st, sent):
        """The call (r, u, st) made when sent holds."""
        self.calls.append((r, u, st, sent))

    # Post-state readers, the calls applied in order.
    def replace_at(self, q):
        u, s_ = self.du(q), self.ds(q)
        for r, cu, cs, sent in self.calls:
            hit = z3.And(sent, q == r)
            u, s_ = z3.If(hit, cu, u), z3.If(hit, cs, s_)
        return u, s_

    def stage_at(self, q, b):
        v = self.d(q, b)
        for r, cu, cs, sent in self.calls:
            v = z3.If(z3.And(sent, q == r, affects(cs, b)), cu, v)
        return v

    def member(self, q, u, st):
        m = self.inset(q, u, st)
        for r, cu, cs, sent in self.calls:
            m = z3.Or(m, z3.And(sent, q == r, cu == u, cs == st))
        return m


def holds(sem, enc, entry, b):
    """Table entry agrees with the encoder (stage reading at stage b)."""
    r, u, st = entry
    if sem == "replace":
        eu, es = enc.replace_at(r)
        return z3.And(eu == u, es == st)
    if sem == "per_stage":
        return z3.Implies(affects(st, b), enc.stage_at(r, b) == u)
    return enc.member(r, u, st)


def same(sem, a, c, q, qu, qs, b):
    """Two encoders agree at probe (q, qu, qs, b)."""
    if sem == "replace":
        return z3.And(*[x == y for x, y in zip(a.replace_at(q), c.replace_at(q))])
    if sem == "per_stage":
        return a.stage_at(q, b) == c.stage_at(q, b)
    return a.member(q, qu, qs) == c.member(q, qu, qs)


def fresh_table(tag):
    return [(z3.BitVec(f"{tag}r{i}", 64), z3.BitVec(f"{tag}u{i}", 32), z3.BitVec(f"{tag}s{i}", 32))
            for i in range(USE_N)]


def check_residency_step(mut, sem):
    """Inv: entries name distinct resources, each agrees with the encoder.
    Inv before one call => after it Inv holds and fast == reference."""
    table, count = fresh_table("t"), z3.Int("count")
    r, u, st = z3.BitVec("r", 64), z3.BitVec("u", 32), z3.BitVec("st", 32)
    b, b_post = z3.BitVec("b", 32), z3.BitVec("b_post", 32)
    q, qu, qs = z3.BitVec("q", 64), z3.BitVec("qu", 32), z3.BitVec("qs", 32)
    pre = Encoder(sem, "pre")
    distinct = [z3.Implies(z3.And(i < count, j < count), table[i][0] != table[j][0])
                for i in range(USE_N) for j in range(i)]
    # Inv before, instantiated at the stages the goal reads (sound: fewer
    # assumptions than the quantified invariant).
    inv_pre = [z3.Implies(i < count, holds(sem, pre, e, bb)) for i, e in enumerate(table) for bb in (b, b_post)]
    sent, table2, count2 = use_filter(mut, table, count, r, u, st)
    ref, fast = Encoder(sem, "pre"), Encoder(sem, "pre")
    ref.use(r, u, st, z3.BoolVal(True))
    fast.use(r, u, st, sent)
    distinct2 = [z3.Implies(z3.And(i < count2, j < count2), table2[i][0] != table2[j][0])
                 for i in range(USE_N) for j in range(i)]
    inv_post = [z3.Implies(i < count2, holds(sem, ref, e, b_post)) for i, e in enumerate(table2)]
    s = z3.Solver()
    s.add(count >= 0, count <= USE_N, *distinct, *inv_pre)
    s.add(z3.Not(z3.And(same(sem, ref, fast, q, qu, qs, b), *distinct2, *inv_post)))
    return s.check() == z3.unsat


def check_residency_run(mut, sem, length=3):
    """Bounded: from an empty filter and any encoder state, `length` calls
    leave the fast and reference encoders equal."""
    table, count = fresh_table("t"), z3.IntVal(0)
    ref, fast = Encoder(sem, "pre"), Encoder(sem, "pre")
    for k in range(length):
        r, u, st = z3.BitVec(f"r{k}", 64), z3.BitVec(f"u{k}", 32), z3.BitVec(f"st{k}", 32)
        sent, table, count = use_filter(mut, table, count, r, u, st)
        ref.use(r, u, st, z3.BoolVal(True))
        fast.use(r, u, st, sent)
    q, qu, qs, b = z3.BitVec("q", 64), z3.BitVec("qu", 32), z3.BitVec("qs", 32), z3.BitVec("b", 32)
    s = z3.Solver()
    s.add(z3.Not(same(sem, ref, fast, q, qu, qs, b)))
    return s.check() == z3.unsat


def check_residency_regression(mut):
    """Read|Write, Read, Read|Write on one resource and stage: all three sent."""
    table, count = fresh_table("t"), z3.IntVal(0)
    r, st = z3.BitVecVal(5, 64), z3.BitVecVal(2, 32)
    sends = []
    for u in (3, 1, 3):
        sent, table, count = use_filter(mut, table, count, r, z3.BitVecVal(u, 32), st)
        sends.append(sent)
    s = z3.Solver()
    s.add(z3.Not(z3.And(*sends)))
    return s.check() == z3.unsat


def check_residency(mut):
    fails = [f"step:{sem}" for sem in SEMANTICS if not check_residency_step(mut, sem)]
    fails += [f"run:{sem}" for sem in SEMANTICS if not check_residency_run(mut, sem)]
    if not check_residency_regression(mut):
        fails.append("rw-r-rw")
    return fails


MUTANTS = [
    "bind_object_only",
    "offset_unknown_drops",
    "bytes_kept",
    "no_alias",
    "icb_kept",
    "start_known",
    "scalar_float_eq",
    "use_resource_only",
    "use_permanent_set",
    "use_no_overwrite",
]


def verdict(mut):
    fails = []
    if not check_init(mut):
        fails.append("init")
    for shared in (False, True):
        k = check_slots(mut, shared)
        if k:
            fails.append(f"slot:{k}:{'shared' if shared else 'separate'}")
    if not check_scalar(mut):
        fails.append("scalar")
    fails += [f"residency:{f}" for f in check_residency(mut)]
    return fails


def main():
    base = verdict(set())
    if base:
        print("FAIL: the filter itself is unsound:", base)
        return 1
    print("PROVED: init, step (separate and shared vertex/mesh/object tables), scalar, "
          "residency (step and bounded run under replace, per-stage and union useResource, Read|Write->Read->Read|Write)")
    survived = 0
    for m in MUTANTS:
        fails = verdict({m})
        print(f"mutant {m}: {'killed by ' + ', '.join(fails) if fails else 'SURVIVED'}")
        survived += not fails
    if survived:
        print(f"FAIL: {survived} mutant(s) survived")
        return 1
    print(f"all {len(MUTANTS)} mutants killed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
