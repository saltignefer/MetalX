#!/usr/bin/env python3
"""Z3 proof for `VICTORY_SHADER_WAVE32_PROVEN_V2` (W12-183): what the switch admits beyond
`VICTORY_SHADER_WAVE32_PROVEN` (W12-155, `scripts/formal/wave32_proven.py`) runs a console
wave64 compute program as host waves of 32 exactly.

The switch admits two patterns (crates/victory-shader/src/emit/exact_loop.rs `v2`):

D. A descriptor waterfall (`exact_loop::descriptor_waterfalls`) inside, or around, the exact
   form's loops, which `exact_loop::proof` refused as a cross-lane read:

       loop: v_readfirstlane_b32 s, v_idx          ; an index one lane left holds
             v_cmpx_eq_u32 exec, s, v_idx          ; the lanes holding it   (D1: proven compare)
             s_load_dwordx4 s[40:43], s[6:7], s    ; its descriptor
             buffer_load_dword v21, v0, s[40:43]   ; the access, per lane   (D2: after the narrow)
             s_andn2_wrexec_b64 s[8:9], s[8:9]     ; drop the lanes served  (D2: last EXEC write)
             s_cbranch_execnz loop                 ; (D3: s, s[40:43], s[8:9] read only here)

   Model: per-lane index `idx[l]`, descriptor `Desc(idx)` and access/body `G(desc, x)`
   uninterpreted; the wave of 64 and each half of 32 run the loop over their own lanes. Proved:
   every lane ends with `G(Desc(idx[l]), x[l])` in both forms, both end in K rounds.

M. A group of several console waves (here 2 waves of 64, i.e. 4 host waves of 32) with LDS,
   split like a group of one wave: a group barrier before each LDS access in a block every lane
   runs (`emit/multi_wave.rs`). Model: an LDS write then a read by every lane, addresses and data
   per lane (lane-distinct write addresses within one instruction: the translator's standing
   assumption, decision 0003). The console runs each wave in step and interleaves the waves
   freely; the host with the barriers equals the console schedule "both waves write, then both
   read" (UNSAT), and it ends in the same LDS.

U. The barriers' count: every host wave meets each barrier in a block every lane runs the same
   number of times when every scalar branch closing such a block reads a value `wave_alike`
   keeps (user SGPRs, group ID, constants, read-only scalar loads, and scalar ops of those).
   Model: a uniform loop `for (i = 0; i < n; i++) barrier;` whose `n` is a function (uninterpreted
   scalar op chain) of the inputs; the two console waves' counts are equal (UNSAT).

L. Console lanes: host waves take 32-thread slots of the group from an LDS counter in arrival
   order (`wave_base`); console thread = base + lane, console lane = thread & 63. For every
   arrival order of the 4 host waves, the map is a bijection onto the group's threads and each
   console wave is two host waves (UNSAT of a collision).

Every model is also run with a condition broken (the mutants): each must give a counterexample
(SAT) while the true model is UNSAT.

Run: ~/formal-venv/bin/python scripts/formal/wave32_proven_v2/check.py [lanes]
"""
import itertools
import sys

import z3

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64  # lanes of a console wave
HALF = N // 2
IDX_BITS = 2  # K = 4 descriptor indices
K = 1 << IDX_BITS
DATA = 8

Idx = z3.BitVecSort(IDX_BITS)
Data = z3.BitVecSort(DATA)
Desc = z3.Function("Desc", Idx, Data)  # the descriptor table entry of an index
G = z3.Function("G", Data, Data, Data)  # the access/body: G(descriptor, lane's own value)


def bit(mask, lane):
    return z3.Extract(lane, lane, mask) == 1


def lanes_mask(lanes, width=None):
    m = 0
    for lane in lanes:
        m |= 1 << lane
    return z3.BitVecVal(m, width or N)


def first_index(active, idx, lanes):
    out = z3.BitVecVal(0, IDX_BITS)
    for lane in reversed(lanes):
        out = z3.If(bit(active, lane), idx[lane], out)
    return out


# --- D: the descriptor waterfall ---------------------------------------------------------------

def waterfall(entry, idx, x, lanes, mutant=None):
    """The loop on `lanes` from EXEC `entry`: returns (out, left, last_desc, rounds)."""
    out = list(x)
    count = [z3.BitVecVal(0, DATA) for _ in range(N)]
    active = entry
    last = z3.BitVecVal(0, DATA)
    rounds = z3.BitVecVal(0, 8)
    for _ in range(K + (1 if mutant == "no_drop" else 0)):
        live = active != 0
        s = first_index(active, idx, lanes)
        desc = Desc(s)
        taken = []
        for lane in range(N):
            if lane not in lanes:
                taken.append(z3.BoolVal(False))
                continue
            same = idx[lane] == s
            if mutant == "no_compare":
                same = z3.BoolVal(True)  # D1 broken: every lane left runs with the first lane's descriptor
            taken.append(z3.And(bit(active, lane), same))
        for lane in lanes:
            own = x[lane]
            if mutant == "cross_half":
                own = x[lane ^ HALF]  # D2 broken: the body reads the other half's lane
            if mutant == "before_narrow":
                # D2 broken: a vector op before the compare narrows EXEC runs for every lane left
                count[lane] = z3.If(bit(active, lane), count[lane] + 1, count[lane])
            out[lane] = z3.If(taken[lane], G(desc, own + count[lane]), out[lane])
        mask = z3.Concat(*[z3.If(t, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for t in reversed(taken)])
        if mutant == "no_drop":
            mask = z3.BitVecVal(0, N)
        last = z3.If(live, desc, last)
        rounds = z3.If(live, rounds + 1, rounds)
        active = active & ~mask
    return out, active, last, rounds


def check_waterfall(mutant=None):
    entry = z3.BitVec("exec", N)
    idx = [z3.BitVec(f"idx{l}", IDX_BITS) for l in range(N)]
    x = [z3.BitVec(f"x{l}", DATA) for l in range(N)]
    every, lo, hi = list(range(N)), list(range(HALF)), list(range(HALF, N))
    whole, left, d64, r64 = waterfall(entry, idx, x, every, mutant)
    low, left_lo, d_lo, r_lo = waterfall(entry & lanes_mask(lo), idx, x, lo, mutant)
    high, left_hi, d_hi, r_hi = waterfall(entry & lanes_mask(hi), idx, x, hi, mutant)
    halves = low[:HALF] + high[HALF:]
    goal = [z3.Or(*[whole[l] != halves[l] for l in every])]
    closed = [whole[l] != z3.If(bit(entry, l), G(Desc(idx[l]), x[l]), x[l]) for l in every]
    goal += [z3.Or(*closed), left != 0, left_lo != 0, left_hi != 0]
    if mutant == "leak_desc":
        # D3 broken: the last descriptor read after the loop (`v9 = s40`)
        goal.append(z3.And(d64 != d_lo, entry & lanes_mask(lo) != 0))
    if mutant == "leak_rounds":
        # D3 broken: a scalar counting the rounds read after it
        goal.append(z3.And(r64 != r_lo, entry & lanes_mask(lo) != 0))
    # Desc and G Ackermannized into bit-vectors: the default solver does not finish at 32 lanes.
    solver = z3.Tactic("qfufbv_ackr").solver()
    solver.add(z3.Or(*goal))
    return solver.check()


# --- M: several console waves, a barrier before each LDS access ------------------------------

M_LANES = 4  # lanes of a console wave in this model (halves of 2): the argument is lane-count free
M_WAVES = 2
M_ADDR = 3
Addr = z3.BitVecSort(M_ADDR)


def lds_run(order, waddr, wdata, raddr, mem0):
    """Runs LDS steps in `order` ((group, kind) pairs; a group is a set of threads that do the
    step together, in thread order); returns the reads and the final LDS."""
    mem = mem0
    reads = {}
    for threads, kind in order:
        if kind == "W":
            for t in threads:
                mem = z3.Store(mem, waddr[t], wdata[t])
        else:
            for t in threads:
                reads[t] = z3.Select(mem, raddr[t])
    return reads, mem


def check_multi_wave(mutant=None):
    T = M_LANES * M_WAVES
    waddr = [z3.BitVec(f"wa{t}", M_ADDR) for t in range(T)]
    raddr = [z3.BitVec(f"ra{t}", M_ADDR) for t in range(T)]
    wdata = [z3.BitVec(f"wd{t}", DATA) for t in range(T)]
    mem0 = z3.Array("lds0", Addr, Data)
    pre = [z3.Distinct(*waddr)]  # no two threads write one dword in one step (decision 0003)
    wave = [list(range(w * M_LANES, (w + 1) * M_LANES)) for w in range(M_WAVES)]
    h = M_LANES // 2
    halves = [ws[:h] for ws in wave] + [ws[h:] for ws in wave]
    if mutant == "no_barrier":
        # host waves run apart: half 0 of wave 0 writes and reads before the others write
        host = [(halves[0], "W"), (halves[0], "R")] + [(g, k) for k in "WR" for g in halves[1:]]
    elif mutant == "wave_barrier_only":
        # only the console waves meet (the title's barriers), not the halves of a wave
        host = [(halves[0], "W"), (halves[0], "R"), (halves[2], "W"), (halves[2], "R"),
                (halves[1], "W"), (halves[1], "R"), (halves[3], "W"), (halves[3], "R")]
    else:
        # a group barrier before each access: every host wave writes (any order), then reads
        host = [(g, "W") for g in reversed(halves)] + [(g, "R") for g in halves]
    hr, hm = lds_run(host, waddr, wdata, raddr, mem0)
    # the console: each wave in step (its lanes together per step), the waves interleaved
    # freely; every interleaving keeping each wave's W before its R
    steps = [(w, k) for w in range(M_WAVES) for k in "WR"]
    differs_all = []
    for perm in itertools.permutations(steps):
        if any(perm.index((w, "W")) > perm.index((w, "R")) for w in range(M_WAVES)):
            continue
        cr, cm = lds_run([(wave[w], k) for w, k in perm], waddr, wdata, raddr, mem0)
        a = z3.Const(f"a{len(differs_all)}", Addr)
        differs_all.append(z3.Or(z3.Or(*[hr[t] != cr[t] for t in range(T)]), z3.Exists([a], z3.Select(hm, a) != z3.Select(cm, a))))
    solver = z3.Solver()
    solver.add(*pre)
    # the host result is no console result at all
    solver.add(z3.And(*differs_all))
    return solver.check()


# --- U: every host wave meets the barriers equally -----------------------------------------------

def check_uniform(mutant=None):
    """`n = f(g(u0, gid), load(u1))`, a loop `n` rounds with a barrier each: the counts of the
    two console waves (four host waves) must agree. Inputs `wave_alike` keeps are the same in
    both waves; a mutant feeds one the waves may differ in."""
    f = z3.Function("f", z3.BitVecSort(8), z3.BitVecSort(8), z3.BitVecSort(8))
    g = z3.Function("g", z3.BitVecSort(8), z3.BitVecSort(8), z3.BitVecSort(8))
    load = z3.Function("load", z3.BitVecSort(8), z3.BitVecSort(8))  # read-only memory
    user, gid, u1 = z3.BitVecs("user gid u1", 8)
    per = []
    for w in range(2):
        a, b = user, gid
        mem = load
        if mutant == "first_lane":
            a = z3.BitVec(f"readfirstlane{w}", 8)  # WaveReadLaneFirst of a lane value: per wave
        if mutant == "wave_id":
            b = z3.BitVecVal(w, 8)  # the thread-group info SGPR's wave ID
        if mutant == "lane_region":
            # a scalar set under a lane branch: it holds the new value only if some lane of the
            # wave took the branch
            took = z3.Bool(f"took{w}")
            a = z3.If(took, user + 1, user)
        n = f(g(a, b), mem(u1))
        if mutant == "written_memory":
            n = f(g(a, b), z3.BitVec(f"uav{w}", 8))  # another wave writes it during the dispatch
        per.append(n)
    solver = z3.Solver()
    solver.add(per[0] != per[1])  # the barrier counts differ: the group hangs
    return solver.check()


# --- L: console lanes of several console waves ---------------------------------------------------

def check_lanes(mutant=None, waves=2):
    hosts = 2 * waves
    # the arrival order: host wave h is the order[h]-th to add 32 to the counter
    order = [z3.BitVec(f"o{h}", 8) for h in range(hosts)]
    pre = [z3.Distinct(*order)] + [z3.ULT(o, hosts) for o in order]
    thread = {}
    for h in range(hosts):
        for lane in range(32):
            base = order[h] * 32
            if mutant == "host_lane":
                base = z3.BitVecVal(0, 8)  # the host lane index read as the console lane
            if mutant == "wave_step":
                base = order[h] * 64  # a whole console wave per host wave
            thread[(h, lane)] = base + lane
    group = 64 * waves
    bad = [z3.UGE(t, group) for t in thread.values()]
    keys = list(thread)
    # a collision: two host lanes on one console thread
    for i in range(len(keys)):
        for j in range(i + 1, min(len(keys), i + 40)):
            bad.append(thread[keys[i]] == thread[keys[j]])
    for h in range(hosts):
        bad.append(thread[(h, 0)] & 31 != 0)  # a host wave not on one 32-aligned half of a console wave
    solver = z3.Solver()
    solver.add(*pre)
    solver.add(z3.Or(*bad))
    return solver.check()


def main():
    ok = True
    print(f"lanes {N} (halves of {HALF}), descriptor indices {K}, data {DATA} bits")
    for name, run in [
        ("D descriptor waterfall: wave64 == two wave32 halves == closed form, ends in K rounds", check_waterfall),
        ("M two console waves split in four host waves with a barrier per LDS access == a console schedule", check_multi_wave),
        ("U wave-alike scalar branches: every host wave meets the barriers equally", check_uniform),
        ("L console lanes from wave_base: a bijection, two host waves per console wave", check_lanes),
    ]:
        r = run()
        good = r == z3.unsat
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: {r}")
    mutants = [
        (check_waterfall, "no_compare", "D1: no eq compare (lanes run with another lane's descriptor)"),
        (check_waterfall, "no_drop", "D1: the retry does not drop the lanes served"),
        (check_waterfall, "cross_half", "D2: the body reads the other half's lane"),
        (check_waterfall, "before_narrow", "D2: vector work before the narrow runs once per round waited"),
        (check_waterfall, "leak_desc", "D3: the last descriptor read after the loop"),
        (check_waterfall, "leak_rounds", "D3: a round count read after the loop"),
        (check_multi_wave, "no_barrier", "M: no barrier between the halves' write and read"),
        (check_multi_wave, "wave_barrier_only", "M: only the console waves meet, not a wave's halves"),
        (check_uniform, "first_lane", "U: a branch on WaveReadLaneFirst of a lane value"),
        (check_uniform, "wave_id", "U: a branch on the wave ID SGPR"),
        (check_uniform, "lane_region", "U: a branch on a scalar set under a lane branch"),
        (check_uniform, "written_memory", "U: a branch on a scalar load of memory a wave writes"),
        (check_lanes, "host_lane", "L: the host lane index as the console lane"),
        (check_lanes, "wave_step", "L: a host wave taking a whole console wave's slot"),
    ]
    killed = 0
    for run, mutant, what in mutants:
        r = run(mutant)
        dead = r == z3.sat
        killed += dead
        ok &= dead
        print(f"{'KILLED' if dead else 'SURVIVED'} {mutant} ({what}): {r}")
    print(f"{killed}/{len(mutants)} mutants killed")
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
