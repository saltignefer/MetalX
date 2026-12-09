"""W12-158: Z3 model of the lazy hazard-wave index (`VICTORY_METAL_ENCODE_LOOP_FAST`).

`HazardWave` (metal_ccs_hazards.rs) keeps its wave as a list of accesses and, under F1
(`VICTORY_METAL_FAST_COMPUTE_PLAN`), an index over it (`fast_wave::WaveIndex`) built
join by join. The lazy wave scans until the list holds `T` accesses, then indexes the
list in order (`fast_wave::index_of`, into the index a barrier left in `spare`) and
from there joins through the index. Modeled for every sequence of N joins and barriers
over symbolic accesses (8-bit ranges, three kinds, an indirect flag), every threshold
T in 1..N, and symbolic queries (range and keep predicate) before each join:

- P1 membership: once indexed, the lazy index holds exactly the eager index's
  (range, position) pairs, in the main and the indirect ranges, and each key's
  positions (join dedup) are the list positions of that key.
- P2 query: the lowest kept position overlapping a query (`WaveIndex::first`, the
  conflict pair the planner and its diagnostics name) and whether any indirect one
  does (`wave_indirect_conflict`) are the scan's, through the lazy index or the scan
  before it, and the eager index's.
- P3 barrier: a barrier empties the wave; the kept index's stale pairs never answer
  (index_of clears it first).
- P4 dedup: a join finds the same existing access (first of its key) by index and by
  scan, so both lists and both indirect flags evolve alike. The indexed lookup reads
  the lazy index's own key buckets (`WaveIndex::keys`), which only `index_of`'s
  rebuild loop and `join_indexed`'s appends fill; it never reads the list's presence.
- P5 keys: once indexed, the key buckets hold exactly the list's positions.

Each mutant below must break a property (its negation SAT).
Run: ~/formal-venv/bin/python scripts/formal/encode_loop_lazy_index.py
"""
from z3 import And, BitVec, Bool, BoolVal, If, Int, IntVal, Not, Or, Solver, sat, unsat

N = 7  # joins (and barriers) per trace
W = 8  # bits per address


def overlaps(s1, l1, s2, l2):
    # [s, s+l) with l >= 1, no wrap (ZeroExt keeps sums exact).
    from z3 import ZeroExt, UGT
    e1 = ZeroExt(1, s1) + ZeroExt(1, l1)
    e2 = ZeroExt(1, s2) + ZeroExt(1, l2)
    return And(UGT(e1, ZeroExt(1, s2)), UGT(e2, ZeroExt(1, s1)))


def first_pos(cands):
    """Lowest i with cands[i] true, N when none."""
    r = IntVal(N)
    for i in reversed(range(N)):
        r = If(cands[i], IntVal(i), r)
    return r


def last_pos(cands):
    r = IntVal(N)
    for i in range(N):
        r = If(cands[i], IntVal(i), r)
    return r


def check(mutant):
    s = Solver()
    T = Int("T")
    s.add(T >= 1, T <= N)
    # The list: present, start, len, kind, indirect; positions 0..N-1.
    present = [BoolVal(False)] * N
    start = [BitVec(f"s0_{i}", W) for i in range(N)]
    length = [BitVec(f"l0_{i}", W) for i in range(N)]
    kind = [Int(f"k0_{i}") for i in range(N)]
    ind = [BoolVal(False)] * N
    cnt = IntVal(0)
    # Eager index membership (main, indirect).
    em = [BoolVal(False)] * N
    ei = [BoolVal(False)] * N
    # Lazy: indexed?, membership (stale bits survive a barrier in `spare`).
    on = BoolVal(False)
    lm = [Bool(f"stale_m_{i}") for i in range(N)]
    li = [Bool(f"stale_i_{i}") for i in range(N)]
    # Lazy key buckets: position i is filed under the key of its access (an
    # access's key never changes once appended). Stale bits survive in `spare`.
    lk = [Bool(f"stale_k_{i}") for i in range(N)]
    # `rebuild_omits_key`: the rebuild loop skips the key of one position.
    skip = Int("skip_key")
    bad = []
    for step in range(N):
        # A barrier before this join (title barrier or a planned one).
        barrier = Bool(f"barrier_{step}")
        present = [And(p, Not(barrier)) for p in present]
        ind = [And(x, Not(barrier)) for x in ind]
        cnt = If(barrier, IntVal(0), cnt)
        em = [And(x, Not(barrier)) for x in em]
        ei = [And(x, Not(barrier)) for x in ei]
        on = And(on, Not(barrier))
        # (the lazy index moves to `spare` uncleared: lm/li keep their bits)

        # Queries before the join: a range and a keep predicate per position.
        qs, ql = BitVec(f"qs_{step}", W), BitVec(f"ql_{step}", W)
        s.add(ql != 0)
        keep = [Bool(f"keep_{step}_{i}") for i in range(N)]
        hit = [overlaps(start[i], length[i], qs, ql) for i in range(N)]
        scan_first = first_pos([And(present[i], hit[i], keep[i]) for i in range(N)])
        eager_first = first_pos([And(em[i], hit[i], keep[i]) for i in range(N)])
        pick = last_pos if mutant == "query_visit_order" else first_pos
        lazy_idx_first = pick([And(lm[i], hit[i], keep[i]) for i in range(N)])
        lazy_first = If(on, lazy_idx_first, scan_first)
        scan_any = Or([And(present[i], ind[i], hit[i], keep[i]) for i in range(N)])
        eager_any = Or([And(ei[i], hit[i], keep[i]) for i in range(N)])
        lazy_any = If(on, Or([And(li[i], hit[i], keep[i]) for i in range(N)]), scan_any)
        bad += [scan_first != eager_first, scan_first != lazy_first, scan_any != eager_any, scan_any != lazy_any]

        # The join of the next access: dedup by key (start, len, kind).
        ns, nl, nk, nind = BitVec(f"ns_{step}", W), BitVec(f"nl_{step}", W), Int(f"nk_{step}"), Bool(f"ni_{step}")
        # Kinds: 0 read, 1 write, 2 and 3 atomics of two maps. The index key
        # (`fast_wave::key`) has the kind without its map: 2 and 3 share it,
        # and a hit compares the map too.
        s.add(nl != 0, nk >= 0, nk <= 3)
        cls = lambda k: If(k >= 2, IntVal(2), k)
        same = [And(present[i], start[i] == ns, length[i] == nl, kind[i] == nk) for i in range(N)]
        keyed = [And(present[i], start[i] == ns, length[i] == nl, cls(kind[i]) == cls(nk)) for i in range(N)]
        found = first_pos(same)
        # P4: the index finds the first equal access among its key's
        # positions; the lazy one before indexing scans, after it the same.
        # `join_indexed`: the positions filed under the key, the first whose
        # access is equal (map included). Read from the buckets alone.
        bucket = [And(lk[i], start[i] == ns, length[i] == nl, cls(kind[i]) == cls(nk)) for i in range(N)]
        by_key = first_pos([And(bucket[i], kind[i] == nk) for i in range(N)])
        if mutant == "dedup_key_only":
            by_key = first_pos(bucket)
        found_lazy = If(on, by_key, found)
        bad.append(found != found_lazy)
        is_hit = found < N
        new_present, new_start, new_len, new_kind, new_ind = [], [], [], [], []
        new_em, new_ei, new_lm, new_li, new_lk = [], [], [], [], []
        for i in range(N):
            app = And(Not(is_hit), cnt == i)
            new_present.append(Or(present[i], app))
            new_start.append(If(app, ns, start[i]))
            new_len.append(If(app, nl, length[i]))
            new_kind.append(If(app, nk, kind[i]))
            upgrade = And(is_hit, found == i, nind)
            new_ind.append(Or(ind[i], upgrade, And(app, nind)))
            new_em.append(Or(em[i], app))
            new_ei.append(Or(ei[i], upgrade, And(app, nind)))
            # Lazy, indexed: join_indexed's adds.
            up_l = upgrade if mutant != "indexed_join_skips_upgrade" else BoolVal(False)
            new_lm.append(If(on, Or(lm[i], app), lm[i]))
            new_li.append(If(on, Or(li[i], up_l, And(app, nind)), li[i]))
            new_lk.append(If(on, Or(lk[i], app), lk[i]))
        present, start, length, kind, ind = new_present, new_start, new_len, new_kind, new_ind
        em, ei = new_em, new_ei
        lm, li, lk = new_lm, new_li, new_lk
        cnt = If(is_hit, cnt, cnt + 1)
        # Lazy, not yet indexed: index the list once it holds T.
        build = And(Not(on), cnt >= T)
        if mutant == "build_before_threshold":
            build = And(Not(on), cnt >= T - 1)
        # `fast_wave::index_of`: clear the kept index, then `add` each list
        # position in order (`accesses.iter().enumerate()`): its ranges, its
        # indirect ranges when indirect, and its key bucket.
        keep_stale = mutant == "spare_not_cleared"
        rebuilt_m = [lm[i] if keep_stale else BoolVal(False) for i in range(N)]
        rebuilt_i = [li[i] if keep_stale else BoolVal(False) for i in range(N)]
        rebuilt_k = [lk[i] if keep_stale else BoolVal(False) for i in range(N)]
        for pos in range(N):
            listed = IntVal(pos) < cnt
            added = And(listed, IntVal(pos) < cnt - 1) if mutant == "rebuild_drops_last" else listed
            rebuilt_m[pos] = Or(rebuilt_m[pos], added)
            if mutant != "rebuild_skips_indirect":
                rebuilt_i[pos] = Or(rebuilt_i[pos], And(listed, ind[pos]))
            key_added = And(listed, IntVal(pos) != skip) if mutant == "rebuild_omits_key" else listed
            rebuilt_k[pos] = Or(rebuilt_k[pos], key_added)
        lm = [If(build, rebuilt_m[i], lm[i]) for i in range(N)]
        li = [If(build, rebuilt_i[i], li[i]) for i in range(N)]
        lk = [If(build, rebuilt_k[i], lk[i]) for i in range(N)]
        on = Or(on, build)
        # P1: once indexed, the lazy membership is the eager one; index exactly from T.
        bad += [And(on, lm[i] != em[i]) for i in range(N)]
        bad += [And(on, li[i] != ei[i]) for i in range(N)]
        # P5: once indexed, the key buckets file exactly the listed positions.
        bad += [And(on, lk[i] != present[i]) for i in range(N)]
        # Indexed only from T on (the Rust test asserts `index.is_some() == len >= T`).
        bad.append(And(on, cnt < T))
        bad.append(And(Not(on), cnt >= T))
    s.add(Or(bad))
    return s.check()


MUTANTS = [
    "rebuild_skips_indirect",
    "rebuild_drops_last",
    "spare_not_cleared",
    "query_visit_order",
    "indexed_join_skips_upgrade",
    "dedup_key_only",
    "build_before_threshold",
    "rebuild_omits_key",
]

if __name__ == "__main__":
    ok = True
    base = check(None)
    print(f"model (N={N}, T in 1..{N}): properties P1-P5 {'HOLD' if base == unsat else 'FAIL: ' + str(base)}")
    ok &= base == unsat
    for m in MUTANTS:
        r = check(m)
        killed = r == sat
        ok &= killed
        print(f"mutant {m:<28} {'killed' if killed else 'SURVIVED: ' + str(r)}")
    raise SystemExit(0 if ok else 1)
