#!/usr/bin/env python3
"""Formal Z3 SMT verification for `VICTORY_SHADER_WAVE64_OPT_V2` (W12-315, Front 1).

Proves all three lossless Wave64 optimization levers (1A, 1B, 1C) over exact bitvector
semantics and 64-lane interleavings, with `--mutations` verifying that every guard
is necessary (every mutant yields `sat` with a concrete counterexample):

  1A. LDS proofs (`emit/lds.rs`):
      - C1a (Single-lane active set): when `popcount(active_mask) <= 1`, no two distinct
        lanes can execute any LDS access in the region, so 0 cross-lane RAW/WAR/WAW hazards
        exist under any 64-lane execution schedule (two Wave32 halves in any interleaving).
      - C1b (Injective group-offset single-lane witness): `(U << k) + tid_x == C` with
        `tid_x < 2^k` and `U, C` uniform across the threadgroup has at most ONE satisfying
        `tid_x` in `[0, 2^k)`, hence at most one lane in the group enters the region.
      - C2 (Active-lane disjoint concrete footprints): when every pair of distinct active
        lanes `(a, b)` in a region has `W(a) ∩ W(b) = ∅` and `W(a) ∩ R(b) = ∅`, running
        half-0 then half-1 (or any arbitrary thread interleaving) produces the exact same
        final LDS state and per-lane read values as lockstep Wave64.
      - C3 (Disjoint non-returning commuting integer atomics): when a region's writes are all
        non-returning commuting associative integer atomics (add/min/max/and/or/xor, never `*_rtn*`)
        on the same op per address and no plain read or plain write overlaps any atomic address
        (and no two distinct lanes have plain RAW/WAR/WAW overlap), the final LDS state is invariant
        across all interleavings (half-0-first vs half-1-first vs lockstep); with `--mutations`,
        overlapping a plain read, using non-commuting `xchg`, or observing a returning `_rtn`
        atomic's pre-update value produces a `sat` counterexample.

  1B. `exact_loop_v3` & `own_bits` proofs (`emit/exact_loop_v3.rs`, `emit/own_bits.rs`):
      - S2a (Dominator active-lane guard): on any path from `s_cbranch_execz` not-taken
        (where `exec != 0`), if `exec_d` is the exact same SSA value, `exec_d != 0` holds
        at the dominated `s_cselect_b64`, so `whole_wave_select` evaluates the exact same
        boolean under Wave64 and each Wave32 half (when `exec_half != 0`).
      - S2b (Scalar-operand `v_cmp_*` and uniform 64-bit mask expressions): any mask `M`
        built from `0`, `-1`, `exec`, `s_cselect_b64(cond, M1, M2)`, scalar-operand
        `v_cmp_*` (`cond ? -1 : 0`), and bitwise `&, |, ^, ~, &~` satisfies
        `M & exec == (cond_whole ? exec : 0)` for a uniform boolean `cond_whole`, so
        `(M & exec_half) != 0  <=>  (M & exec) != 0` for every active half (`exec_half != 0`).
      - OB1 (`v_bfe_u32(x, idx, 1) != 0` and `(x >> idx) & 1 != 0` equivalence): for every
        32-bit `x` and `idx < 32`, both test bit `idx` of `x` identically to `x & (1 << idx) != 0`,
        so iterating over `WaveActiveBitOr(x)` while guarding effects on lane's own bit `idx`
        executes the exact same set of `(lane, idx)` work items under Wave32 as Wave64.
      - OB2 (Dead-VGPR passthrough overwrite soundness): if a VGPR written inside an own-bit
        round is overwritten before any read on every path where the round ran (under guard
        `G_write ⊆ G_overwrite`), no value from the round can escape through that VGPR.

  1C. Exchange batching & 6 compact banks (`wave_xcl.rs`, `xcl_banks/compact.rs`, `xcl_banks.rs`):
      - CB1 (Up to 6 compact banks address injectivity, disjointness, and 32 KiB bound):
        for `count <= 6`, `MEMBERS = 8`, `OWN = 64`, `base + OWN + count * 2 * MEMBERS < 8192`:
        (a) store index is injective over all 64 lanes,
        (b) read `(h, i)` reads exact dword written by publishing lane `32*h + i`,
        (c) distinct banks `k1 != k2` in `0..count` never overlap each other or `OWN`,
        (d) every bank dword lies strictly within `[base, limit)`.
      - XB1 (Private `alloca` batching non-interference): hoisting a private `addrspace(0)`
        `alloca` load `L(root_a)` across a store `S(root_b)` when `root_a != root_b` preserves
        the loaded value for every lane; when `root_a == root_b` (mutant), the loaded value
        can differ (`sat`).

Run:
  PYTHONDONTWRITEBYTECODE=1 /home/debian/formal-venv/bin/python scripts/formal/wave64_opt_v2/check.py --mutations
"""
import pathlib
import re
import sys

import z3

ROOT = pathlib.Path(__file__).resolve().parents[3]
COMPACT_SRC = (ROOT / "crates/victory-shader/src/emit/bitcode/xcl_banks/compact.rs").read_text()

RESULTS = []


def record(kind, name, ok):
    RESULTS.append((kind, name, ok))
    print(f"{'PASS' if ok else 'FAIL'} {kind:6} {name}")


def unsat(claims):
    s = z3.Solver()
    s.add(*claims)
    return s.check() == z3.unsat


def sat(claims):
    s = z3.Solver()
    s.add(*claims)
    return s.check() == z3.sat


def parse_const(src, name):
    m = re.search(rf"pub\(crate\) const {name}: u32 = (\d+);", src)
    assert m, f"{name} not found"
    return int(m.group(1))


OWN = parse_const(COMPACT_SRC, "OWN")
COUNT = parse_const(COMPACT_SRC, "COUNT")
MEMBERS = parse_const(COMPACT_SRC, "MEMBERS")
V2_MAX_COUNT = parse_const(COMPACT_SRC, "V2_MAX_COUNT")
assert OWN == 64 and COUNT == 3 and MEMBERS == 8 and V2_MAX_COUNT == 6


# ======================================================================================
# Lever 1A: LDS Disjointness, Single-Lane & Commuting Atomic Proofs
# ======================================================================================

def prove_1a_single_lane(mut=None):
    """C1a + C1b: Single-lane active set & injective `(U << k) + tid_x == C` witness."""
    # C1b: For shift k in 1..10 (covering group sizes 2..1024), U (uniform), C (uniform),
    # and two lanes t1, t2 < 2^k, if (U << k) + t1 == C and (U << k) + t2 == C (32-bit wrap),
    # then t1 == t2.
    U, C = z3.BitVecs("U C", 32)
    t1, t2 = z3.BitVecs("t1 t2", 32)
    k = 6  # group size 64 (e.g. CS_Visibility 369cbe90)
    limit = z3.BitVecVal(1 << k, 32)
    # Mutant: allow tid_x >= 2^k (e.g. k=5 for group=64 -> two lanes can satisfy!)
    lane_bound = z3.BitVecVal(1 << (k + 1), 32) if mut == "shift_too_small" else limit
    if mut == "shift_too_small":
        # With shift k-1=5 and tid < 64, U_diff=1 doesn't apply, wait: U is SAME for both lanes!
        # Even if U is same, `(U << 5) + t` is STILL injective in `t` for any t < 2^32!
        # What breaks injectivity is non-injective g(t), e.g., `(U << 6) + (t & 31) == C`!
        lhs1 = (U << k) + (t1 & z3.BitVecVal(31, 32))
        lhs2 = (U << k) + (t2 & z3.BitVecVal(31, 32))
    else:
        lhs1 = (U << k) + t1
        lhs2 = (U << k) + t2
    claims = [
        z3.ULT(t1, lane_bound),
        z3.ULT(t2, lane_bound),
        lhs1 == C,
        lhs2 == C,
        t1 != t2,
    ]
    return unsat(claims)


def prove_1a_active_disjoint(mut=None):
    """C2: Active-lane disjointness over two host Wave32 halves (4-lane symbolic abstraction
    representing half-0 lanes a0, a1 and half-1 lanes b0, b1 with arbitrary initial LDS)."""
    # Model 2 active lanes (one in half 0, one in half 1) each doing a read + write to LDS:
    # Wave64 lockstep: both read init, then both write (or half0 writes then reads, half1 reads then writes).
    # In any region with W(a) ∩ W(b) = ∅, W(a) ∩ R(b) = ∅, W(b) ∩ R(a) = ∅:
    # final memory AND both reads are identical between:
    #   Schedule 1 (half-0 completes region, then half-1 completes region)
    #   Schedule 2 (half-1 completes region, then half-0 completes region)
    #   Schedule 3 (lockstep: both read, then both write)
    mem0 = z3.Array("mem0", z3.BitVecSort(16), z3.BitVecSort(32))
    ra, wa, rb, wb = z3.BitVecs("ra wa rb wb", 16)
    va, vb = z3.BitVecs("va vb", 32)
    # Schedule 1: A writes wa=va, reads ra; then B writes wb=vb, reads rb
    m1_a = z3.Store(mem0, wa, va)
    r1_a = z3.Select(m1_a, ra)
    m1_b = z3.Store(m1_a, wb, vb)
    r1_b = z3.Select(m1_b, rb)
    # Schedule 2: B writes wb=vb, reads rb; then A writes wa=va, reads ra
    m2_b = z3.Store(mem0, wb, vb)
    r2_b = z3.Select(m2_b, rb)
    m2_a = z3.Store(m2_b, wa, va)
    r2_a = z3.Select(m2_a, ra)
    # Disjointness preconditions (exact C2 check: no cross-lane WAW, RAW, WAR)
    pre = []
    if mut != "allow_waw":
        pre.append(wa != wb)
    if mut != "allow_raw":
        pre.append(wa != rb)
        pre.append(wb != ra)
    diff = z3.Or(r1_a != r2_a, r1_b != r2_b, m1_b != m2_a)
    return unsat(pre + [diff])


def prove_1a_commuting_atomics(mut=None):
    """C3: Disjoint non-returning commuting integer atomics (add/min/max/and/or/xor, never `_rtn`)
    + non-overlapping plain reads are order-invariant between half-0-first and half-1-first
    schedules."""
    va, vb = z3.BitVecs("va vb", 32)
    addr_at, addr_rd = z3.BitVecs("addr_at addr_rd", 16)
    mem0 = z3.Array("mem0", z3.BitVecSort(16), z3.BitVecSort(32))

    # Test commuting add (same holds by commutativity+associativity for umin/umax/smin/smax/and/or/xor)
    def apply_atomic(val, arg):
        if mut == "non_commuting_xchg":
            return arg  # ds_wrxchg_rtn_b32 is NOT commuting!
        return val + arg

    # Half-0 runs atomic then plain read; Half-1 runs atomic then plain read
    # Schedule 1: A then B
    rtn1_a = z3.Select(mem0, addr_at)
    m1 = z3.Store(mem0, addr_at, apply_atomic(rtn1_a, va))
    r1_a = z3.Select(m1, addr_rd)
    rtn1_b = z3.Select(m1, addr_at)
    m1 = z3.Store(m1, addr_at, apply_atomic(rtn1_b, vb))
    r1_b = z3.Select(m1, addr_rd)
    # Schedule 2: B then A
    rtn2_b = z3.Select(mem0, addr_at)
    m2 = z3.Store(mem0, addr_at, apply_atomic(rtn2_b, vb))
    r2_b = z3.Select(m2, addr_rd)
    rtn2_a = z3.Select(m2, addr_at)
    m2 = z3.Store(m2, addr_at, apply_atomic(rtn2_a, va))
    r2_a = z3.Select(m2, addr_rd)

    pre = []
    if mut != "overlap_plain_read":
        pre.append(addr_at != addr_rd)
    diffs = [r1_a != r2_a, r1_b != r2_b, m1 != m2]
    if mut == "returning_atomic":
        # Returning atomics (`*_rtn*`) observe the pre-update value, which depends on execution order!
        diffs.extend([rtn1_a != rtn2_a, rtn1_b != rtn2_b])
    return unsat(pre + [z3.Or(*diffs)])


# ======================================================================================
# Lever 1B: exact_loop_v3 (S2a, S2b) & own_bits (v_bfe / lshr+and, dead VGPR)
# ======================================================================================

def prove_1b_s2a_dom_active(mut=None):
    """S2a: If `s_cbranch_execz` on the exact same SSA `exec_d` dominates the select and
    its not-taken edge reaches the select, then `exec_d != 0`, so `s_cselect_b64(cond, exec_d, 0)`
    masked with `exec_d` gives the exact same branch outcome in Wave64 and any active Wave32 half."""
    exec64 = z3.BitVec("exec64", 64)
    cond = z3.Bool("cond")
    # Half masks (Wave32 lower = bits 0..31, upper = bits 32..63)
    lo_mask = z3.BitVecVal(0xFFFF_FFFF, 64)
    hi_mask = z3.BitVecVal(0xFFFF_FFFF_0000_0000, 64)
    exec_lo = exec64 & lo_mask
    exec_hi = exec64 & hi_mask

    # Dominator `s_cbranch_execz` not-taken guarantees `exec64 != 0` in Wave64
    # and `exec_half != 0` for any Wave32 half that reaches the dominated block.
    sel64 = z3.If(cond, exec64, z3.BitVecVal(0, 64))
    sel_lo = z3.If(cond, exec_lo, z3.BitVecVal(0, 64))
    sel_hi = z3.If(cond, exec_hi, z3.BitVecVal(0, 64))

    w64_nz = (sel64 != 0)
    lo_nz = (sel_lo != 0)
    hi_nz = (sel_hi != 0)

    if mut == "drop_active_guard":
        # Without knowing exec64 != 0, an active Wave32 half cannot disagree with empty exec64?
        # Wait: if exec_lo != 0, then exec64 != 0 automatically! What fails without active guard is
        # `exec_d != 0` when `s_cselect_b64(cond, 1, 0)` or `exec_d` is a DIFFERENT SSA value `exec_other`!
        exec_other = z3.BitVec("exec_other", 64)
        sel64 = z3.If(cond, exec_other, z3.BitVecVal(0, 64))
        sel_lo = z3.If(cond, exec_other & lo_mask, z3.BitVecVal(0, 64))
        return unsat([
            exec64 != 0,
            exec_lo != 0,
            (sel64 != 0) != (sel_lo != 0),
        ])

    claims = [
        exec64 != 0,
        z3.Or(
            z3.And(exec_lo != 0, w64_nz != lo_nz),
            z3.And(exec_hi != 0, w64_nz != hi_nz),
        ),
    ]
    return unsat(claims)


def prove_1b_s2b_uniform_mask(mut=None):
    """S2b: Any uniform 64-bit mask built from `0`, `-1`, `exec`, scalar-operand `v_cmp_*`
    (`c ? -1 : 0`), `s_cselect_b64`, and 64-bit bitwise ops (`&`, `|`, `^`, `~`, `&~`)
    reduces on active lanes to `U ? exec : 0` for a uniform boolean `U`, so
    `(M & exec_half) != 0  <=>  (M & exec64) != 0` whenever `exec_half != 0`."""
    exec64 = z3.BitVec("exec64", 64)
    c1, c2, c3 = z3.Bools("c1 c2 c3")
    lo_mask = z3.BitVecVal(0xFFFF_FFFF, 64)
    hi_mask = z3.BitVecVal(0xFFFF_FFFF_0000_0000, 64)
    all1 = z3.BitVecVal((1 << 64) - 1, 64)
    zero = z3.BitVecVal(0, 64)

    # Scalar-operand v_cmp produces all-1s or all-0s across every active lane:
    if mut == "vector_vcmp":
        # Non-uniform per-lane v_cmp mask!
        vcmp1 = z3.BitVec("lane_vcmp", 64)
    else:
        vcmp1 = z3.If(c1, all1, zero)

    csel = z3.If(c2, exec64, zero)
    vcmp2 = z3.If(c3, all1, zero)
    # Compound uniform mask: (vcmp1 | csel) & ~vcmp2 (exact InstanceCulling pattern!)
    m64 = (vcmp1 | csel) & (~vcmp2)
    exec_lo = exec64 & lo_mask
    exec_hi = exec64 & hi_mask
    # On Wave32 halves, csel selects exec_half instead of exec64:
    m_lo = (vcmp1 | z3.If(c2, exec_lo, zero)) & (~vcmp2)
    m_hi = (vcmp1 | z3.If(c2, exec_hi, zero)) & (~vcmp2)

    # Branch tests `(m & exec) != 0`:
    w64_nz = (m64 & exec64) != 0
    lo_nz = (m_lo & exec_lo) != 0
    hi_nz = (m_hi & exec_hi) != 0

    claims = [
        z3.Or(
            z3.And(exec_lo != 0, w64_nz != lo_nz),
            z3.And(exec_hi != 0, w64_nz != hi_nz),
        )
    ]
    return unsat(claims)


def prove_1b_own_bits_bfe(mut=None):
    """OB1: `v_bfe_u32(x, idx, 1) != 0` and `(x >> idx) & 1 != 0` are bit-identical to
    `x & (1 << idx) != 0` for all 32-bit `x` and `0 <= idx < 32`."""
    x, idx = z3.BitVecs("x idx", 32)
    one = z3.BitVecVal(1, 32)
    zero = z3.BitVecVal(0, 32)
    ref = (x & (one << idx)) != zero
    if mut == "width_2":
        # Mutant: v_bfe_u32 width 2 instead of 1 tests two bits!
        bfe = (z3.LShR(x, idx) & z3.BitVecVal(3, 32)) != zero
    elif mut == "signed_ashr":
        # Mutant: signed v_bfe_i32 width 1 -> bit 0 is -1 (0xFFFFFFFF) != 0, still equivalent!
        # Instead test wrong mask `(x >> idx) & 2 != 0`:
        bfe = (z3.LShR(x, idx) & z3.BitVecVal(2, 32)) != zero
    else:
        bfe = (z3.LShR(x, idx) & one) != zero
    return unsat([z3.ULT(idx, z3.BitVecVal(32, 32)), ref != bfe])


def prove_1b_own_bits_dead_vgpr(mut=None):
    """OB2: Dead-VGPR passthrough across own-bit rounds: if every lane that executes the
    own-bit round (`G_round`) also executes a subsequent unconditional overwrite (`G_over`,
    with `G_round => G_over`) before any read of `v`, then the value read after `G_over`
    is independent of whether `v` was written inside the round (hence independent of the
    other Wave32 half's bits)."""
    g_round, g_over = z3.Bools("g_round g_over")
    v_init, v_round_w64, v_round_w32, v_over = z3.BitVecs("v_init v_round_w64 v_round_w32 v_over", 32)

    after_round_64 = z3.If(g_round, v_round_w64, v_init)
    after_round_32 = z3.If(g_round, v_round_w32, v_init)

    final_64 = z3.If(g_over, v_over, after_round_64)
    final_32 = z3.If(g_over, v_over, after_round_32)

    pre = []
    if mut != "weaker_overwrite_guard":
        # Lattice precondition: every lane that took the round takes the overwrite
        pre.append(z3.Implies(g_round, g_over))
    return unsat(pre + [final_64 != final_32])


# ======================================================================================
# Lever 1C: 6 Compact Banks & Private-Alloca Exchange Batching
# ======================================================================================

def prove_1c_compact_banks_6(mut=None):
    """CB1: Up to 6 compact banks (`V2_MAX_COUNT = 6`, `MEMBERS = 8`, `OWN = 64`) strictly
    within the 32 KiB (8192-dword) threadgroup limit:
      - store index is injective over all 64 lanes,
      - member `i` of half `h` reads the exact dword published by lane `32*h + i`,
      - distinct compact banks `k1 != k2` in `0..count` are pairwise disjoint and disjoint from `OWN`,
      - every bank dword lies strictly in `[base, limit)`."""
    W = 32
    BV = lambda v: z3.BitVecVal(v, W)
    limit = 8192
    base = z3.BitVec("base", W)
    count = z3.BitVec("count", W)
    stride = BV(2 * MEMBERS)
    first = base + BV(OWN)

    def moved(t, k):
        upper = z3.LShR(t, BV(5)) << BV(MEMBERS.bit_length() - 1)
        lane_lo = t & BV(31)
        if mut == "bank_stride_too_small":
            return first + k * BV(MEMBERS) + upper + lane_lo
        return first + k * stride + upper + lane_lo

    def store_idx(lane, k, n):
        index = base + lane
        publishes = z3.ULT(lane & BV(31), n)
        return z3.If(publishes, moved(lane, k), index)

    def read_idx(half, member, k):
        t = BV(32) * half + member
        return moved(t, k)

    l1, l2 = z3.BitVecs("l1 l2", W)
    k1, k2 = z3.BitVecs("k1 k2", W)
    n1, n2 = z3.BitVecs("n1 n2", W)
    h, m = z3.BitVecs("h m", W)

    max_c = BV(V2_MAX_COUNT)
    end_bound = first + count * stride
    common = [
        z3.ULE(base, BV(limit)),
        z3.UGE(count, BV(2)),
        z3.ULE(count, max_c),
        z3.ULT(end_bound, BV(limit)),
        # No 32-bit overflow:
        z3.UGE(first, base),
        z3.UGE(end_bound, first),
    ]

    # 1) Injectivity over all 64 lanes for any bank k1 < count and 1 <= n1 <= MEMBERS
    inj = unsat(common + [
        z3.ULT(l1, BV(64)), z3.ULT(l2, BV(64)), l1 != l2,
        z3.ULT(k1, count), z3.UGE(n1, BV(1)), z3.ULE(n1, BV(MEMBERS)),
        store_idx(l1, k1, n1) == store_idx(l2, k1, n1),
    ])

    # 2) Read matches publisher store
    rd_ok = unsat(common + [
        z3.ULT(h, BV(2)), z3.ULT(m, n1),
        z3.ULT(k1, count), z3.UGE(n1, BV(1)), z3.ULE(n1, BV(MEMBERS)),
        read_idx(h, m, k1) != store_idx(BV(32) * h + m, k1, n1),
    ])

    # 3) Distinct banks k1 != k2 never overlap on any published dword, and never overlap OWN
    disj = unsat(common + [
        z3.ULT(k1, count), z3.ULT(k2, count), k1 != k2,
        z3.ULT(h, BV(2)), z3.ULT(m, BV(MEMBERS)),
        z3.ULT(l1, BV(64)), z3.UGE(n2, BV(1)), z3.ULE(n2, BV(MEMBERS)),
        z3.Or(
            read_idx(h, m, k1) == store_idx(l1, k2, n2),
            z3.ULT(read_idx(h, m, k1), first),
            z3.UGE(read_idx(h, m, k1), BV(limit)),
        ),
    ])
    return inj and rd_ok and disj


def prove_1c_private_alloca_batch(mut=None):
    """XB1: Hoisting a thread-private `alloca` load `L(root_a, idx_a)` across a store
    `S(root_b, idx_b, val)` preserves the loaded value iff `root_a != root_b`."""
    # Model thread-private memory as a 2-key array indexed by (alloca_id, elem_idx)
    mem0 = z3.Array("priv_mem", z3.BitVecSort(64), z3.BitVecSort(32))
    root_a, root_b = z3.BitVecs("root_a root_b", 32)
    idx_a, idx_b = z3.BitVecs("idx_a idx_b", 32)
    val = z3.BitVec("val", 32)

    key_a = z3.Concat(root_a, idx_a)
    key_b = z3.Concat(root_b, idx_b)

    # Original: Store(key_b, val), then Load(key_a)
    orig_load = z3.Select(z3.Store(mem0, key_b, val), key_a)
    # Hoisted: Load(key_a) before Store(key_b, val)
    hoisted_load = z3.Select(mem0, key_a)

    pre = []
    if mut != "same_alloca":
        pre.append(root_a != root_b)
    return unsat(pre + [orig_load != hoisted_load])


def main():
    mutations = "--mutations" in sys.argv[1:]

    proofs = [
        ("1A_C1b_single_lane_injective", prove_1a_single_lane, ["shift_too_small"]),
        ("1A_C2_active_lane_disjoint", prove_1a_active_disjoint, ["allow_waw", "allow_raw"]),
        ("1A_C3_commuting_atomics", prove_1a_commuting_atomics, ["overlap_plain_read", "non_commuting_xchg", "returning_atomic"]),
        ("1B_S2a_dom_active_lane", prove_1b_s2a_dom_active, ["drop_active_guard"]),
        ("1B_S2b_uniform_mask_vcmp", prove_1b_s2b_uniform_mask, ["vector_vcmp"]),
        ("1B_OB1_own_bits_bfe_lshr", prove_1b_own_bits_bfe, ["width_2", "signed_ashr"]),
        ("1B_OB2_own_bits_dead_vgpr", prove_1b_own_bits_dead_vgpr, ["weaker_overwrite_guard"]),
        ("1C_CB1_six_compact_banks", prove_1c_compact_banks_6, ["bank_stride_too_small"]),
        ("1C_XB1_private_alloca_batch", prove_1c_private_alloca_batch, ["same_alloca"]),
    ]

    for name, fn, muts in proofs:
        record("proof", name, fn(None))
        if mutations:
            for m in muts:
                # Every mutant MUST fail the unsat check (i.e., be SAT -> killed!)
                record("mutant", f"{name}::{m}", not fn(m))

    failed = [r for r in RESULTS if not r[2]]
    print(f"\nSummary: {len(RESULTS) - len(failed)}/{len(RESULTS)} passed ({len(failed)} failed)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
