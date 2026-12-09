#!/usr/bin/env python3
"""Proof for `VICTORY_SHADER_WAVE32_LDS_V2` (W12-220): the compact exchange banks
(crates/victory-shader/src/emit/bitcode/xcl_banks/compact.rs) keep every host wave meeting the
same barriers and every exchange read seeing the value a 64-lane console wave reads.

A console wave64 program split into two host waves of 32 exchanges values between them:
each lane stores its half's value, the halves meet (publication), every lane reads the dword
of lane `i` and of lane `32 + i` (batch member `i`), and the halves meet again (completion).
`bitcode::xcl_banks` removes a completion when every path from its reads to the next write of
their scratch crosses another meeting, giving consecutive exchanges different banks. With the
switch, bank `k` is `2m` dwords past the exchange's own 64 (`m` = MEMBERS), and a group of
`n <= m` exchanges stores through

    t = index - base;  moved = first + k*2m + (t >> 5)*m + (t & 31)
    store at select((t & 31) < n, moved, index);  member i of half h read at first + k*2m + h*m + i

Groups of more than `m` stay in the exchange's own dwords; a compact group's store counts as a
write of those too (its lanes that do not publish keep their own dword there).

A. Addresses (Z3, 32-bit words, every lane, bank, group size, member): the compact store is
   one writer per dword (injective over the 64 lanes); member `i` of half `h` is read where
   lane `32h + i` stored, and that lane publishes; a compact bank's dwords are written by no
   other bank's store, and the non-publishing lanes write only the exchange's own dwords; the
   banks lie between the title's LDS (below `base`) and the words past them (wave counter).
B. Rendezvous (Z3): with a meeting (group barrier, shared-memory fence) at position `b`
   between two accesses at `p < b < q` of the same straight-line code, every schedule of the
   two host waves runs the access at `p` of either before the one at `q` of the other; with
   none between, some schedule runs them the other way. So a read is the console's exactly
   when every write of its dword by the other host wave is separated from it by a meeting.
C. Uniform rendezvous: the certificate removes barrier instructions, never adds or moves
   them; the two host waves of a console wave take the branches around exchanges together
   (the scheduled form's wave-wide branches, uniform trip counts), so they meet the same
   barrier sequence. Z3: two waves running `for (i = 0; i < n; i++) { exchange }` with `n`
   uniform meet as often; a lane-dependent `n` makes one wait alone (the mutant).
D. Memory order (bounded, exhaustive over the generated programs): a Python model of the
   certificate (`Plan::walk`, `needed`, the colouring and the fixed point, as in
   `xcl_banks.rs`) banks random CFGs of exchanges (straight runs, batches of 1..m+2,
   title stores, loops, diamonds); every path (loops unrolled 1..3 times) is then checked with
   B's criterion over all 64 lanes' accesses: each read's dword is written by the other host
   wave only across a meeting, and the read returns the value of the console's last write.

`--mutations` breaks each condition in turn; every mutant must be caught (a counterexample).

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python scripts/formal/wave32_lds_v2/check.py [--mutations]
"""
import pathlib
import random
import re
import sys

import z3

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = (ROOT / "crates/victory-shader/src/emit/bitcode/xcl_banks/compact.rs").read_text()


def const(name):
    m = re.search(rf"pub\(crate\) const {name}: u32 = (\d+);", SRC)
    assert m, f"{name} not found in compact.rs"
    return int(m.group(1))


OWN, COUNT, MEMBERS = const("OWN"), const("COUNT"), const("MEMBERS")
assert OWN == 64 and MEMBERS & (MEMBERS - 1) == 0
assert "moved = m.select(b, publishes, moved, index)" in SRC
assert "m.cmp(b, pred::IULT, lane, n)" in SRC
assert "banks.base + OWN" in SRC
BASE = 128  # where `Lower` puts the exchange past a title's LDS (any multiple of 64 will do)

RESULTS = []


def record(kind, name, ok):
    RESULTS.append((kind, name, ok))
    print(f"{'PASS' if ok else 'FAIL'} {kind:6} {name}")


def unsat(claims):
    s = z3.Solver()
    s.add(*claims)
    return s.check() == z3.unsat


# ---- A: addresses ---------------------------------------------------------------------

W = 32
BV = lambda v: z3.BitVecVal(v, W)  # noqa: E731


def layout(mut=None):
    """(store index(lane, bank, n), read index(half, member, bank), bank start(k), stride)."""
    m = MEMBERS
    stride = m if mut == "narrow_stride" else 2 * m
    first = BASE if mut == "no_own" else BASE + OWN

    def start(k):
        return BV(first) + k * BV(stride)

    def moved(t, k):
        upper = z3.LShR(t, 5) << BV(m.bit_length() - 1)
        lane = t & BV(31)
        return start(k) + upper + lane

    def store(lane, k, n):
        index = BV(BASE) + lane
        t = index - BV(BASE)
        if mut == "every_lane":
            return moved(t, k)
        bound = z3.ULE(t & BV(31), n) if mut == "le_bound" else z3.ULT(t & BV(31), n)
        return z3.If(bound, moved(t, k), index)

    def read(h, i, k):
        t = BV(32) * h + i
        if mut == "read_no_half":
            return start(k) + (t & BV(31))
        return moved(t, k)

    return store, read, start, stride


def check_addresses(mut=None):
    store, read, start, stride = layout(mut)
    l1, l2, k, k2, n, h, i = (z3.BitVec(x, W) for x in ("l1", "l2", "k", "k2", "n", "h", "i"))
    lane_ok = lambda l: z3.ULT(l, 64)  # noqa: E731
    bank_ok = lambda b: z3.ULT(b, COUNT)  # noqa: E731
    n_ok = z3.And(z3.UGE(n, 1), z3.ULE(n, MEMBERS))
    end = BV(BASE + OWN) + COUNT * BV(2 * MEMBERS)
    bad = []
    # one writer per dword
    bad.append(z3.And(lane_ok(l1), lane_ok(l2), l1 != l2, bank_ok(k), n_ok, store(l1, k, n) == store(l2, k, n)))
    # a read of member i < n of half h is where lane 32h + i stored, and that lane publishes
    member = z3.And(z3.ULT(h, 2), z3.ULT(i, n), bank_ok(k), n_ok)
    bad.append(z3.And(member, read(h, i, k) != store(BV(32) * h + i, k, n)))
    # another bank's store (any lane, any size) never writes this bank's read dwords
    n2 = z3.BitVec("n2", W)
    bad.append(z3.And(member, bank_ok(k2), k2 != k, lane_ok(l1),
                      z3.And(z3.UGE(n2, 1), z3.ULE(n2, MEMBERS)),
                      store(l1, k2, n2) == read(h, i, k)))
    # the lanes that do not publish stay in the exchange's own dwords, the others in the banks
    bad.append(z3.And(lane_ok(l1), bank_ok(k), z3.UGE(n2, 1), z3.ULE(n2, MEMBERS),
                      z3.UGE(store(l1, k, n2), BV(BASE + OWN)), z3.UGE(l1 & BV(31), n2)))
    bad.append(z3.And(lane_ok(l1), bank_ok(k), z3.UGE(n2, 1), z3.ULE(n2, MEMBERS),
                      z3.ULT(l1 & BV(31), n2), z3.ULT(store(l1, k, n2), BV(BASE + OWN))))
    # every bank word lies in [base + 64, end): past the title and the exchange, before the counter
    bad.append(z3.And(member, z3.Or(z3.ULT(read(h, i, k), BV(BASE + OWN)), z3.UGE(read(h, i, k), end))))
    bad.append(z3.And(lane_ok(l1), bank_ok(k), n_ok, z3.Or(z3.ULT(store(l1, k, n), BV(BASE)), z3.UGE(store(l1, k, n), end))))
    return unsat([z3.Or(*bad)])


# ---- B: rendezvous ----------------------------------------------------------------------

def check_rendezvous(barrier_between=True, fence_only=False):
    """Two host waves X, Y run positions 0..3 (0: access p, 1: maybe a meeting, 2: access q).
    Proved: Y's access at q never runs before X's at p (X's write is seen by Y's read)."""
    t = {(w, pos): z3.Int(f"t_{w}_{pos}") for w in "XY" for pos in range(3)}
    c = []
    for w in "XY":
        c += [t[(w, 0)] < t[(w, 1)], t[(w, 1)] < t[(w, 2)]]
    if barrier_between and not fence_only:
        # a group barrier: nobody passes it before both arrive
        c += [t[(a, 0)] < t[(b, 2)] for a in "XY" for b in "XY"]
        c += [t[("X", 1)] == t[("Y", 1)]]
    # (a fence-only barrier orders each wave's own accesses, not the other's: no constraint)
    c.append(t[("Y", 2)] < t[("X", 0)])  # the read before the other wave's write
    return unsat(c)


# ---- C: uniform rendezvous ---------------------------------------------------------------

def check_uniform(lane_dependent=False):
    """Barrier meetings of the two host waves of one console wave over a loop of exchanges."""
    U = z3.Function("trip", z3.BitVecSort(16), z3.BitVecSort(8))  # a scalar op of uniform inputs
    uniform, own = z3.BitVec("uniform", 16), [z3.BitVec(f"own{w}", 16) for w in range(2)]
    trips = [U(own[w]) if lane_dependent else U(uniform) for w in range(2)]
    per_round = z3.BitVec("barriers_per_round", 8)  # the same instructions in both (removal is static)
    meets = [trips[w] * per_round for w in range(2)]
    return unsat([meets[0] != meets[1], per_round != 0])


# ---- D: the certificate and memory order on generated programs ---------------------------

class Prog:
    """A CFG of blocks; each block a list of ops:
    ('x', g): exchange group g's store (members[g] exchanges), publication, reads, completion
    ('t',):   a title LDS store below the exchange (outside the banks)
    ('b',):   a title meeting (s_barrier: mode 9)
    succ[b]: successor blocks (loops: a back edge)."""

    def __init__(self, blocks, succ, members):
        self.blocks, self.succ, self.members = blocks, succ, members


def certificate(prog, compact=True, mut=None):
    """`xcl_banks::bank_exchanges` as a model: returns (bank per group, completions kept)."""
    groups = len(prog.members)
    count = COUNT
    slots = count + (1 if compact else 0)
    R = count
    bank = [0] * groups

    def oversize(g):
        return compact and prog.members[g] > MEMBERS

    def writes(g, b):
        if mut == "own_not_written":
            return bank[g] == b
        return bank[g] == b or (compact and b == R)

    def walk(block, st, kept, need):
        pending, writer, published = st
        pending = [set(p) for p in pending]
        writer, published = list(writer), list(published)
        for op in prog.blocks[block]:
            if op[0] == "b":
                pending = [set() for _ in range(slots)]
                published = [True] * slots
            elif op[0] == "x":
                g = op[1]
                for b in range(slots):
                    if writes(g, b):
                        for x in pending[b]:
                            need.add((x, g))
                        pending[b] = set()
                        writer[b] = g
                        published[b] = False
                # publication
                pending = [set() for _ in range(slots)]
                published = [True] * slots
                b = bank[g]
                if writer[b] != g or not published[b]:
                    return None
                pending[b].add(g)
                # completion
                if g in kept:
                    pending = [set() for _ in range(slots)]
                    published = [True] * slots
        return pending, writer, published

    def join(a, b):
        if a is None:
            return b
        pa, wa, ua = a
        pb, wb, ub = b
        return ([pa[i] | pb[i] for i in range(slots)],
                [wa[i] if wa[i] == wb[i] else "unknown" for i in range(slots)],
                [ua[i] and ub[i] for i in range(slots)])

    def needed(kept):
        n = len(prog.blocks)
        incoming = [None] * n
        incoming[0] = ([set() for _ in range(slots)], [None] * slots, [True] * slots)
        queue = [0]
        while queue:
            blk = queue.pop(0)
            out = walk(blk, incoming[blk], kept, set())
            if out is None:
                return None
            back = mut == "no_back_edges"
            for to in prog.succ[blk]:
                if back and to <= blk:
                    continue
                new = join(incoming[to], out)
                if new != incoming[to]:
                    incoming[to] = new
                    queue.append(to)
        need = set()
        for blk in range(n):
            if incoming[blk] is not None and walk(blk, incoming[blk], kept, need) is None:
                return None
        return need

    kept = set()
    pairs = needed(kept)
    if pairs is None:
        return None
    nxt = [[] for _ in range(groups)]
    for x, g in pairs:
        if x != g:
            nxt[x].append(g)
            nxt[g].append(x)
    colour = [None] * groups
    for start in range(groups):
        if colour[start] is not None:
            continue
        queue, queued = [start], {start}
        while queue:
            g = queue.pop(0)
            taken = {colour[h] for h in nxt[g] if colour[h] is not None}
            if oversize(g):
                colour[g] = R
            else:
                colour[g] = next((c for c in range(count) if c not in taken), 0)
            for h in nxt[g]:
                if colour[h] is None and h not in queued:
                    queued.add(h)
                    queue.append(h)
    for g in range(groups):
        bank[g] = colour[g]
    for x, g in pairs:
        if mut == "trust_colouring":
            continue
        if writes(g, bank[x]):
            kept.add(x)
    if mut != "trust_colouring":
        while True:
            need = needed(kept)
            if need is None:
                return None
            xs = {x for x, _ in need}
            if xs <= kept:
                break
            kept |= xs
    return bank, kept


def paths(prog, limit=3):
    """Every block path from block 0 to an exit, loops taken 1..limit times."""
    out = []

    def go(blk, path, visits):
        path = path + [blk]
        if not prog.succ[blk]:
            out.append(path)
            return
        for to in prog.succ[blk]:
            if visits.get(to, 0) >= limit:
                continue
            v = dict(visits)
            v[to] = v.get(to, 0) + 1
            go(to, path, v)

    go(0, [], {0: 1})
    return out


def accesses(prog, path, bank, kept, compact=True, mut=None):
    """The unrolled program as events: ('w', lane, dword, value) / ('r', lane, dword, want) /
    ('meet',). `want`: the value a 64-lane console wave reads (the exchange's own half value)."""
    store, read, start, stride = concrete_layout(mut)
    events = []
    serial = 0
    for blk in path:
        for op in prog.blocks[blk]:
            if op[0] == "b":
                events.append(("meet",))
            elif op[0] == "t":
                events += [("w", lane, 0, -1) for lane in range(64)]
            elif op[0] == "x":
                g = op[1]
                n = prog.members[g]
                serial += 1
                value = lambda i, h: serial * 1000 + i * 64 + 32 * h  # noqa: E731
                compact_g = compact and n <= MEMBERS
                for lane in range(64):
                    h, i = lane >> 5, lane & 31
                    # the batch pass: lane i of each half publishes member i (others: member 0)
                    v = value(i if i < n else 0, h)
                    d = store(lane, bank[g], n) if compact_g else BASE + lane
                    events.append(("w", lane, d, v))
                events.append(("meet",))
                for lane in range(64):
                    for i in range(n):
                        for h in range(2):
                            d = read(h, i, bank[g]) if compact_g else BASE + 32 * h + i
                            events.append(("r", lane, d, value(i, h)))
                if g in kept and mut != "kept_ignored":
                    events.append(("meet",))
    return events


def concrete_layout(mut=None):
    m = MEMBERS
    stride = m if mut == "narrow_stride" else 2 * m
    first = BASE if mut == "no_own" else BASE + OWN

    def moved(t, k):
        return first + k * stride + (t >> 5) * m + (t & 31)

    def store(lane, k, n):
        t = lane
        if mut == "every_lane":
            return moved(t, k)
        if mut == "le_bound":
            return moved(t, k) if (t & 31) <= n else BASE + lane
        return moved(t, k) if (t & 31) < n else BASE + lane

    def read(h, i, k):
        t = 32 * h + i
        if mut == "read_no_half":
            return first + k * stride + (t & 31)
        return moved(t, k)

    return store, read, None, stride


def race_free_and_exact(events):
    """B's criterion, exactly: a write and a read (or two writes) of one dword by the two host
    waves are ordered only by a meeting between them; by one host wave, by program order. A
    read must have no write of its dword by the other host wave in its own segment (between the
    same two meetings), a single latest write among those ordered before it, and that write's
    value must be the console's (the 64-lane wave's program-order last write)."""
    seg = 0
    writes = {}  # dword -> [(half, segment, index, value)]
    for at, e in enumerate(events):
        if e[0] == "meet":
            seg += 1
            continue
        if e[0] == "w":
            _, lane, d, v = e
            writes.setdefault(d, []).append((lane >> 5, seg, at, v))
            continue
        _, lane, d, want = e
        half = lane >> 5
        before = []
        for (wh, ws, wi, wv) in writes.get(d, []):
            if wh != half and ws == seg:
                return False, f"lane {lane} reads dword {d}, which the other host wave writes between the same meetings"
            if (wh == half and wi < at) or (wh != half and ws < seg):
                before.append((wh, ws, wi, wv))
        # (a write of the other host wave later in the same segment is caught when appended:
        # check the writes recorded after this read too, below)
        if not before:
            return False, f"lane {lane} reads dword {d} before any write"
        latest = [w for w in before if not any(
            (o[0] == w[0] and o[2] > w[2]) or (o[0] != w[0] and o[1] > w[1]) for o in before)]
        if len(latest) != 1:
            return False, f"lane {lane} reads dword {d} after unordered writes of both host waves"
        if latest[0][3] != want:
            return False, f"lane {lane} reads {latest[0][3]} at dword {d}, the console {want}"
    # writes after a read of the other host wave in the same segment
    seg = 0
    read_by = {}
    for e in events:
        if e[0] == "meet":
            seg += 1
            read_by = {}
        elif e[0] == "r":
            read_by.setdefault(e[2], set()).add(e[1] >> 5)
        elif read_by.get(e[2], set()) - {e[1] >> 5}:
            return False, f"lane {e[1]} overwrites dword {e[2]} the other host wave reads between the same meetings"
    return True, ""


def gen(rng):
    sizes = [1, 1, 2, 2, 3, MEMBERS, MEMBERS + 1, MEMBERS + 2]
    shape = rng.choice(["line", "loop", "diamond", "loop_line"])
    members = []

    def block(k):
        ops = []
        for _ in range(k):
            r = rng.random()
            if r < 0.15:
                ops.append(("t",))
            elif r < 0.25:
                ops.append(("b",))
            else:
                members.append(rng.choice(sizes))
                ops.append(("x", len(members) - 1))
        return ops

    if shape == "line":
        return Prog([block(rng.randint(1, 6))], [[]], members)
    if shape == "loop":
        return Prog([block(rng.randint(0, 2)), block(rng.randint(1, 3)), block(rng.randint(0, 2))],
                    [[1], [1, 2], []], members)
    if shape == "loop_line":
        return Prog([block(rng.randint(1, 3)), block(rng.randint(1, 2)), block(rng.randint(1, 3))],
                    [[1], [1, 2], []], members)
    return Prog([block(rng.randint(0, 2)), block(rng.randint(1, 2)), block(rng.randint(1, 2)), block(rng.randint(0, 2))],
                [[1, 2], [3], [3], []], members)


def check_programs(mut=None, count=600, seed=220):
    rng = random.Random(seed)
    checked = removed = 0
    for _ in range(count):
        prog = gen(rng)
        if not prog.members:
            continue
        cert = certificate(prog, True, mut)
        if cert is None:
            continue
        bank, kept = cert
        removed += len(prog.members) - len(kept)
        for path in paths(prog):
            ok, why = race_free_and_exact(accesses(prog, path, bank, kept, True, mut))
            checked += 1
            if not ok:
                return False, f"{why} (program {prog.blocks}, members {prog.members}, banks {bank}, kept {sorted(kept)})"
    return True, f"{checked} paths, {removed} completions removed"


def main():
    mutations = "--mutations" in sys.argv[1:]
    record("PROOF", "A: compact store one writer per dword, reads where their lane published, banks disjoint", check_addresses())
    record("PROOF", "B: a meeting between orders the two host waves' accesses", check_rendezvous())
    record("PROOF", "C: host waves of one console wave meet the same barriers", check_uniform())
    ok, info = check_programs()
    record("PROOF", f"D: certificate + compact layout race-free and console-exact ({info})", ok)
    if not ok:
        print("   ", info)
    if mutations:
        for mut, what in [
            ("every_lane", "every lane stores in the bank (no publishing select)"),
            ("le_bound", "the publishing bound `<=` instead of `<`"),
            ("narrow_stride", "banks of m dwords instead of 2m"),
            ("no_own", "banks start at the exchange's own dwords"),
            ("read_no_half", "the upper half read at the lower half's dword"),
        ]:
            record("MUTANT", f"A: {what}", not check_addresses(mut))
        record("MUTANT", "B: no meeting between the write and the read", not check_rendezvous(barrier_between=False))
        record("MUTANT", "B: a fence-only barrier (mode 8) taken for a meeting", not check_rendezvous(fence_only=True))
        record("MUTANT", "C: a lane-dependent trip count around exchanges", not check_uniform(lane_dependent=True))
        for mut, what in [
            ("own_not_written", "a compact store not counted as a write of the exchange's own dwords"),
            ("kept_ignored", "the rewrite drops the completions the certificate keeps"),
            ("trust_colouring", "completions removed on the colouring alone (no certificate)"),
            ("no_back_edges", "the certificate ignores back edges"),
            ("every_lane", "every lane stores in the bank"),
            ("le_bound", "the publishing bound `<=`"),
            ("narrow_stride", "banks of m dwords"),
            ("no_own", "banks over the exchange's own dwords"),
            ("read_no_half", "the upper half read at the lower half's dword"),
        ]:
            ok, info = check_programs(mut)
            record("MUTANT", f"D: {what}", not ok)
            if not ok:
                print("    caught:", info[:200])
    proofs = [r for r in RESULTS if r[0] == "PROOF"]
    mutants = [r for r in RESULTS if r[0] == "MUTANT"]
    print(f"\n{sum(r[2] for r in proofs)}/{len(proofs)} PASS" + (f", {sum(r[2] for r in mutants)}/{len(mutants)} mutants KILLED" if mutations else ""))
    sys.exit(0 if all(r[2] for r in RESULTS) else 1)


if __name__ == "__main__":
    main()
