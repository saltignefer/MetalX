#!/usr/bin/env python3
"""
Code-coupled formal verification suite for VICTORY_SHADER_PS_OPT_V1 (W12-317, Front 3).

Covers:
1. Z3 bit-vector proofs & counterexamples for Part 3A (`emit/lower/loop_bound.rs`):
   - Case 1a: `m & (m - 1)` terminates in <= 32 iterations for every 32-bit `m`.
   - Case 1b (P0-1): `m ^ (1 << (ff1(m) & 31))` and `m & ~(1 << (ff1(m) & 31))` equal `m & (m - 1)`
     for every `m != 0`; at `m == 0`, `xor` + `m != bit` terminates in 2 steps and `andn2` +
     `m_next != 0` terminates in 1 step, whereas `andn2` + `m != bit` is proven (SAT counterexample)
     to stay at `m == 0` forever (both 32-bit and 64-bit)!
   - Case 1d (P0-3): 64-bit `s_ff1_i32_b64` + `s_xor_b64`/`s_andn2_b64` strictly decrements
     popcount (<= 64 trips), plus SAT counterexamples proving swapped/duplicated `(lo, hi)` halves
     on `s_xor_b64` or `s_lshl_b64` fail to decrease popcount and can loop forever!
   - Case 1c & P1-1: `m >> k` (`1 <= k <= 31`) reaches 0 in <= 32 trips, PLUS SAT counterexample
     proving mixing popcount-clearing (`m & (m - 1)`) and right-shift (`m >> 1`) across back-edges
     exceeds 32 trips (62 steps from `0xFFFF_FFFF`), AND `PreTest` off-by-1 (`32`/`64` back-edges
     exceed `limit=32`/`64`; `33 <= limit` / `65 <= limit` guarantees `back_edges < limit`).
   - Case 2a & P1-1: Monotone increasing `i + k` (`1 <= k <= 128`), clamped dynamic bounds,
     symbolic offset bounds `init + delta`, exact divisible `i != C`, multi-backedge global bound
     `ceil((max_strict_b - init_lo) / min_k) + max_extra <= limit` (UNSAT proof over arbitrary
     interleaved edge steps) + SAT counterexample for mismatched multi-backedge bounds (`k=1 < 128`
     + `k=128 < 16384`).
   - Case 2b & P0-2: Monotone decreasing `i - k` (`1 <= k <= 128`) under signed `i > 0` / `i >= 0`
     and single-backedge unsigned `i > 0` / `i != 0`, plus SAT counterexample proving multi-backedge
     unsigned `Ugt` (`k=1` + `k=2`, `init=4`) underflows to `u32::MAX` into an infinite loop!
   - Nested budget (P1-1): SAT counterexample proving `outer=64, inner=32` exceeds pixel
     `back_edge_budget = 1024`, plus UNSAT proof that `outer * (1 + sum(child)) <= 1024` bounds
     total cumulative nested back-edges within `1024`.
2. Z3 proofs & counterexamples for Part 3B (`emit/bitcode/opt/spill_shrink.rs`):
   - Intra-block SSA def-before-use preservation under downward-closed cluster relocation.
   - `Hoist (B)` SSA preservation including non-register `Op::Alloca` operands (P1-2): SAT
     counterexample when skipping non-register operands, UNSAT proof when scanning all `V::Inst(q)`.
   - Fence-bracket equivalence: `fence_prefix[target] == fence_prefix[p + 1]` guarantees zero
     intervening stores/atomics/barriers/discards, preserving memory state and active quad-lane masks.
   - Non-tautological model of peak-pressure register-count reduction step (3B.3): exact backward
     liveness profile over a multi-instruction block showing `gain = freed - added > 0` strictly
     reduces pressure at `k_peak`, plus SAT counterexample showing half-register rounding or a
     secondary peak can tie `max_live`, proving why whole-module `after.max.div_ceil(2) < before.max.div_ceil(2)`
     is strictly required.
3. Source pin checks for Parts 3A, 3B, 3C, and launcher `runtime.rs` (P0-4).
4. Code-coupled real-source `cargo test` mutant testing (24 mutants across `loop_bound.rs`,
   `spill_shrink.rs`, `fragment.rs`, and `ops.rs` in an isolated `tempfile.TemporaryDirectory()`):
   builds `victory-shader` once, asserts baseline PASS + 24/24 mutants KILLED (100%).

Run:
  PYTHONDONTWRITEBYTECODE=1 /home/debian/formal-venv/bin/python3 -B scripts/formal/ps_opt_v1/check.py
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import List

import z3

REPO = pathlib.Path(__file__).resolve().parents[3]
REL_LOOP = "crates/victory-shader/src/emit/lower/loop_bound.rs"
REL_SHRINK = "crates/victory-shader/src/emit/bitcode/opt/spill_shrink.rs"
REL_FRAG = "crates/victory-shader/src/msl/fragment.rs"
REL_OPS = "crates/victory-shader/src/msl/ops.rs"
REL_MOD = "crates/victory-shader/src/emit/mod.rs"
REL_RUNTIME = "launcher/macos/src/runtime.rs"


def prove_unsat(name: str, solver: z3.Solver) -> None:
    res = solver.check()
    if res != z3.unsat:
        model = solver.model() if res == z3.sat else None
        raise AssertionError(f"[FAIL] {name}: expected unsat, got {res} (model={model})")


def prove_sat(name: str, solver: z3.Solver) -> z3.ModelRef:
    res = solver.check()
    if res != z3.sat:
        raise AssertionError(f"[FAIL] {name}: expected sat counterexample, got {res}")
    return solver.model()


def bv_popcount(x: z3.BitVecRef, bits: int) -> z3.BitVecRef:
    acc = z3.BitVecVal(0, 8)
    for i in range(bits):
        acc = acc + z3.ZeroExt(7, z3.Extract(i, i, x))
    return acc


def bv_ff1(x: z3.BitVecRef, bits: int) -> z3.BitVecRef:
    """Exact RDNA `s_ff1_i32_b32` / `s_ff1_i32_b64`: lowest set bit index, or -1 if x == 0."""
    res = z3.BitVecVal((1 << 32) - 1, 32)
    for i in range(bits - 1, -1, -1):
        bit = z3.Extract(i, i, x)
        res = z3.If(bit == z3.BitVecVal(1, 1), z3.BitVecVal(i, 32), res)
    return res


# =============================================================================
# 1. Z3 Proofs for Part 3A (Static Trip-Bound Proof for Pixel Loop-Guard Elision)
# =============================================================================

def verify_z3_part_3a() -> None:
    # --- Case 1a: m & (m - 1) ---
    m32 = z3.BitVec("m32", 32)
    m_next = m32 & (m32 - z3.BitVecVal(1, 32))
    s = z3.Solver()
    s.add(m32 != 0)
    s.add(bv_popcount(m_next, 32) != bv_popcount(m32, 32) - z3.BitVecVal(1, 8))
    prove_unsat("3A.1a: popcount(m & (m - 1)) == popcount(m) - 1 for all m != 0", s)

    s = z3.Solver()
    s.add(m32 == 0)
    s.add(m_next != 0)
    prove_unsat("3A.1a: m == 0 exits immediately on first step", s)

    # --- Case 1b (32-bit & P0-1): m ^ (1 << (ff1(m) & 31)) vs m & ~(1 << (ff1(m) & 31)) ---
    ff1_32 = bv_ff1(m32, 32)
    lowbit_32 = z3.BitVecVal(1, 32) << (ff1_32 & z3.BitVecVal(31, 32))
    xor_next = m32 ^ lowbit_32
    andn2_next = m32 & (~lowbit_32)

    s = z3.Solver()
    s.add(m32 != 0)
    s.add(z3.Or(xor_next != m_next, andn2_next != m_next))
    prove_unsat("3A.1b: xor/andn2 with (1 << (ff1(m) & 31)) equals m & (m - 1) for all m != 0", s)

    # 1cd9bc63 exit idiom: for m != 0, (m == lowbit) <=> (m ^ lowbit == 0).
    s = z3.Solver()
    s.add(m32 != 0)
    s.add((m32 == lowbit_32) != (xor_next == z3.BitVecVal(0, 32)))
    prove_unsat("3A.1b: (m == lowbit) <=> ((m ^ lowbit) == 0) for all m != 0", s)

    # m == 0 edge case (P0-1):
    # - `andn2` with `m_next != 0` exits in 1 step;
    # - `xor` with `m != lowbit` exits in 2 steps (`0 -> 1<<31 -> exit`);
    # - `andn2` with `m != lowbit` is a FIXED POINT at m == 0 (`0 != 1<<31` stays TRUE -> infinite loop!).
    s = z3.Solver()
    s.add(m32 == 0)
    xor_step2_bit = z3.BitVecVal(1, 32) << (bv_ff1(xor_next, 32) & z3.BitVecVal(31, 32))
    s.add(z3.Or(andn2_next != 0, xor_next != xor_step2_bit))
    prove_unsat("3A.1b-p0-1: m == 0 exits in 1 step for andn2(ne0) and 2 steps for xor(m!=bit)", s)

    s = z3.Solver()
    s.add(m32 == 0)
    s.add(m32 != lowbit_32, andn2_next == m32)
    prove_sat("3A.1b-p0-1-cex32: 32-bit s_andn2_b32 + (m != bit) is an infinite fixed point at m == 0", s)

    # --- Case 1d (64-bit, P0-1 & P0-3): s_ff1_i32_b64 + s_xor_b64 / s_andn2_b64 ---
    m64 = z3.BitVec("m64", 64)
    ff1_64 = bv_ff1(m64, 64)
    sh64 = z3.ZeroExt(32, ff1_64 & z3.BitVecVal(63, 32))
    lowbit_64 = z3.BitVecVal(1, 64) << sh64
    m64_next_and = m64 & (m64 - z3.BitVecVal(1, 64))
    m64_next_xor = m64 ^ lowbit_64
    m64_next_andn2 = m64 & (~lowbit_64)

    s = z3.Solver()
    s.add(m64 != 0)
    s.add(
        z3.Or(
            bv_popcount(m64_next_and, 64) != bv_popcount(m64, 64) - z3.BitVecVal(1, 8),
            m64_next_xor != m64_next_and,
            m64_next_andn2 != m64_next_and,
        )
    )
    prove_unsat("3A.1d: 64-bit bit-clearing strictly decrements popcount (<= 64 trips)", s)

    # P0-1 64-bit counterexample: `s_andn2_b64` + `m != bit` loops forever at m == 0!
    s = z3.Solver()
    s.add(m64 == 0)
    s.add(m64 != lowbit_64, m64_next_andn2 == m64)
    prove_sat("3A.1d-p0-1-cex64: 64-bit s_andn2_b64 + (m != bit) is an infinite fixed point at m == 0", s)

    # P0-3 counterexamples: swapped or duplicated (lo, hi) halves fail to decrease popcount!
    # 1) Duplicated high half on `s_xor_b64`: `Concat(hi_x, hi_x)` has an exact non-zero fixed point
    #    (e.g. `m64 = 0x0000_0001_0000_0001` -> clears bit 0 -> `hi_x = 1` -> `Concat(1, 1) == m64`!).
    lo_x = z3.Extract(31, 0, m64_next_xor)
    hi_x = z3.Extract(63, 32, m64_next_xor)
    dup_hi = z3.Concat(hi_x, hi_x)
    s = z3.Solver()
    s.add(m64 != 0, dup_hi == m64)
    prove_sat("3A.1d-p0-3-cex-dup-hi: duplicated 64-bit xor high-half has non-zero fixed point", s)

    # 2) Duplicated low half on `s_xor_b64`: `Concat(lo_x, lo_x)` can INCREASE popcount!
    dup_lo = z3.Concat(lo_x, lo_x)
    s = z3.Solver()
    s.add(m64 != 0, z3.UGT(bv_popcount(dup_lo, 64), bv_popcount(m64, 64)))
    prove_sat("3A.1d-p0-3-cex-dup-lo: duplicated 64-bit xor low-half increases popcount", s)

    # 3) Swapped halves on `s_lshl_b64` bitmask: `Concat(lo_b, hi_b)` creates a 2-cycle infinite
    #    oscillation `(0, 1) <-> (1, 1)` that never terminates!
    lo_b = z3.Extract(31, 0, lowbit_64)
    hi_b = z3.Extract(63, 32, lowbit_64)
    swapped_bit = z3.Concat(lo_b, hi_b)
    bad_xor1 = m64 ^ swapped_bit
    ff1_bad1 = bv_ff1(bad_xor1, 64)
    lowbit_bad1 = z3.BitVecVal(1, 64) << z3.ZeroExt(32, ff1_bad1 & z3.BitVecVal(63, 32))
    swapped_bit2 = z3.Concat(z3.Extract(31, 0, lowbit_bad1), z3.Extract(63, 32, lowbit_bad1))
    bad_xor2 = bad_xor1 ^ swapped_bit2
    s = z3.Solver()
    s.add(m64 != 0, bad_xor1 != 0, bad_xor2 == m64)
    prove_sat("3A.1d-p0-3-cex-swap-lshl: swapped 64-bit lshl halves form a 2-cycle infinite loop", s)

    # --- Case 1c & P1-1: m >> k (1 <= k <= 31), mixing BitPop+BitShift, and PreTest off-by-1 ---
    k_sh = z3.BitVec("k_sh", 32)
    s = z3.Solver()
    s.add(m32 != 0, z3.UGE(k_sh, 1), z3.ULE(k_sh, 31))
    s.add(z3.UGE(z3.LShR(m32, k_sh), m32))
    prove_unsat("3A.1c: LShR(m, k) < m for all m != 0, 1 <= k <= 31", s)

    cur = m32
    for _ in range(32):
        cur = z3.LShR(cur, k_sh)
    s = z3.Solver()
    s.add(z3.UGE(k_sh, 1), z3.ULE(k_sh, 31), cur != 0)
    prove_unsat("3A.1c: 32 steps of LShR(m, k) always reach 0", s)

    # P1-1 counterexample: alternating BitPop (`m & (m - 1)`) and BitShift (`m >> 1`) stays non-zero
    # after 33 steps (exceeds 32)!
    s = z3.Solver()
    mix_m = z3.BitVecVal(0xFFFF_FFFF, 32)
    for step_i in range(33):
        if step_i % 2 == 0:
            mix_m = mix_m & (mix_m - z3.BitVecVal(1, 32))
        else:
            mix_m = z3.LShR(mix_m, 1)
    s.add(mix_m != 0)
    prove_sat("3A.1c-p1-1-cex-mix: alternating BitPop + BitShift remains non-zero after 33 steps (> 32)", s)

    # P1-1 PreTest off-by-1 counterexample & proof:
    # In `while (m != 0) { m &= m - 1; }`, starting at `m = 0xFFFF_FFFF`, the 32nd back-edge runs
    # (`next == 32 >= limit=32` triggers abort in guarded code!), whereas `limit >= 33` never aborts.
    s = z3.Solver()
    be32 = bv_popcount(m32, 32)  # exact number of back-edges taken by PreTest `m & (m - 1)`
    s.add(z3.UGE(be32, z3.BitVecVal(32, 8)))
    prove_sat("3A.1-p1-1-cex-pretest32: 32-bit PreTest bit-clear executes 32 back-edges (aborts at limit=32)", s)

    s = z3.Solver()
    s.add(z3.UGE(be32, z3.BitVecVal(33, 8)))
    prove_unsat("3A.1-p1-1-pretest32: 32-bit PreTest bit-clear always executes < 33 back-edges", s)

    be64 = bv_popcount(m64, 64)
    s = z3.Solver()
    s.add(z3.UGE(be64, z3.BitVecVal(64, 8)))
    prove_sat("3A.1-p1-1-cex-pretest64: 64-bit PreTest bit-clear executes 64 back-edges (aborts at limit=64)", s)

    s = z3.Solver()
    s.add(z3.UGE(be64, z3.BitVecVal(65, 8)))
    prove_unsat("3A.1-p1-1-pretest64: 64-bit PreTest bit-clear always executes < 65 back-edges", s)

    # --- Case 2a: Monotone increasing i + k (1 <= k <= 128), non-wrapping unsigned ---
    init = z3.BitVec("init", 64)
    bound = z3.BitVec("bound", 64)
    step = z3.BitVec("step", 64)
    trips = z3.BitVec("trips", 64)
    limit = z3.BitVec("limit", 64)
    u32_max = z3.BitVecVal(0xFFFF_FFFF, 64)

    n_var = z3.BitVec("n", 64)
    s = z3.Solver()
    s.add(z3.ULE(init, u32_max), z3.ULE(bound, u32_max))
    s.add(z3.UGE(step, 1), z3.ULE(step, 128))
    s.add(z3.UGE(limit, 1), z3.ULE(limit, 128))
    s.add(z3.ULE(init + step, u32_max), z3.ULE(bound + step, u32_max))
    span = z3.If(z3.UGT(bound, init), bound - init, z3.BitVecVal(0, 64))
    ceil_trips = z3.If(span == 0, z3.BitVecVal(0, 64), z3.UDiv(span + step - 1, step))
    s.add(trips == ceil_trips, z3.ULE(trips, limit))
    wrap_bad = z3.And(z3.ULE(n_var, trips), z3.UGT(init + n_var * step, u32_max))
    no_exit = z3.ULT(init + trips * step, bound)
    s.add(z3.Or(wrap_bad, no_exit))
    prove_unsat("3A.2a-i: non-wrapping unsigned i < bound exits within <= limit steps", s)

    # P1-1 multi-backedge Mode::Inc:
    # 1) Counterexample: edge1 (k=1, < 128) + edge2 (k=128, < 16384) takes 127 + 127 = 254 > 128 trips!
    s = z3.Solver()
    t1 = z3.BitVec("t1", 64)
    t2 = z3.BitVec("t2", 64)
    s.add(t1 == 127, t2 == 127)
    s.add(z3.ULT(t1 * 1, 128))  # 127 steps of edge1 stay < 128
    s.add(z3.ULT(t1 * 1 + t2 * 128, 16384))  # 127 more steps of edge2 stay < 16384
    s.add(z3.UGT(t1 + t2, 128))
    prove_sat("3A.2a-p1-1-cex-multi: alternating k=1 (<128) + k=128 (<16384) exceeds 128 trips", s)

    # 2) UNSAT proof of `combine_inc_multi_bounds`:
    #    For ANY execution taking `n` steps with edge steps `k_j in [min_k, max_k]` and continuing
    #    while `i < max_strict_b`, with `init + max_k <= u32_max` and `max_b_hi + max_k <= u32_max`,
    #    total steps `n` NEVER wraps and ALWAYS exits within `ceil((max_strict_b - init) / min_k)`!
    min_k = z3.BitVec("min_k", 64)
    max_k = z3.BitVec("max_k", 64)
    sum_k = z3.BitVec("sum_k", 64)
    max_b = z3.BitVec("max_b", 64)
    n_steps = z3.BitVec("n_steps", 64)
    s = z3.Solver()
    s.add(z3.ULE(init, u32_max), z3.ULE(max_b, u32_max))
    s.add(z3.UGE(min_k, 1), z3.ULE(min_k, max_k), z3.ULE(max_k, 128))
    s.add(z3.ULE(init + max_k, u32_max), z3.ULE(max_b + max_k, u32_max))
    mspan = z3.If(z3.UGT(max_b, init), max_b - init, z3.BitVecVal(0, 64))
    mtrips = z3.If(mspan == 0, z3.BitVecVal(0, 64), z3.UDiv(mspan + min_k - 1, min_k))
    s.add(z3.ULE(mtrips, 128))
    # Any `n_steps == mtrips` sequence of steps in `[min_k, max_k]` has total delta `sum_k`
    # satisfying `mtrips * min_k <= sum_k <= mtrips * max_k`.
    s.add(n_steps == mtrips)
    s.add(z3.UGE(sum_k, n_steps * min_k), z3.ULE(sum_k, n_steps * max_k))
    # Prior state before last step was `< max_b`, so `init + prev_sum < max_b`, hence
    # `init + sum_k < max_b + max_k <= u32_max` (no wrap!) AND `init + sum_k >= init + mtrips * min_k >= max_b`!
    prev_sum = z3.BitVec("prev_sum", 64)
    s.add(z3.UGE(sum_k, prev_sum), z3.ULE(sum_k - prev_sum, max_k))
    s.add(z3.Implies(n_steps > 0, z3.ULT(init + prev_sum, max_b)))
    s.add(z3.Or(z3.UGT(init + sum_k, u32_max), z3.ULT(init + sum_k, max_b)))
    prove_unsat("3A.2a-p1-1: combine_inc_multi_bounds bounds every interleaved multi-backedge Inc execution", s)

    # Clamped dynamic bound: B = min_u32(dyn, C) with C <= 128 -> B <= 128 for all dyn.
    dyn = z3.BitVec("dyn", 32)
    c_cap = z3.BitVec("c_cap", 32)
    b_clamped = z3.If(z3.ULT(dyn, c_cap), dyn, c_cap)
    s = z3.Solver()
    s.add(z3.ULE(c_cap, 128), z3.UGT(b_clamped, 128))
    prove_unsat("3A.2a-clamped: min_u32(dyn, C) <= 128 for all dyn: u32", s)

    # Symbolic offset bound: B = init + delta (non-wrapping) with ceil(delta / k) <= limit.
    delta = z3.BitVec("delta", 64)
    s = z3.Solver()
    s.add(z3.ULE(init, u32_max), z3.ULE(delta, u32_max))
    s.add(z3.UGE(step, 1), z3.ULE(step, 128), z3.ULE(limit, 128))
    s.add(z3.ULE(init + delta + step, u32_max))
    sym_trips = z3.If(delta == 0, z3.BitVecVal(0, 64), z3.UDiv(delta + step - 1, step))
    s.add(z3.ULE(sym_trips, limit))
    s.add(z3.Or(z3.UGT(init + sym_trips * step, u32_max), z3.ULT(init + sym_trips * step, init + delta)))
    prove_unsat("3A.2a-ii: symbolic bound init + delta terminates without wrap in <= limit steps", s)

    # Exact constant `i != C` with divisibility `(C - init) % k == 0` -> hits C in exact (C - init) / k steps.
    s = z3.Solver()
    s.add(z3.ULE(init, bound), z3.ULE(bound, u32_max))
    s.add(z3.UGE(step, 1), z3.ULE(step, 128), z3.ULE(limit, 128))
    s.add(z3.URem(bound - init, step) == 0)
    exact_t = z3.UDiv(bound - init, step)
    s.add(z3.ULE(exact_t, limit))
    s.add(init + exact_t * step != bound)
    prove_unsat("3A.2a-neq: exact divisible i != C terminates in (C - init) / k steps", s)

    # Counterexample 1: non-divisible `i = 0; i += 2; i != 5` NEVER hits 5 within 128 steps!
    s = z3.Solver()
    i_cex = z3.BitVecVal(0, 32)
    conds = []
    for _ in range(129):
        conds.append(i_cex != z3.BitVecVal(5, 32))
        i_cex = i_cex + z3.BitVecVal(2, 32)
    s.add(*conds)
    prove_sat("3A.2a-cex1: non-divisible i += 2; i != 5 never exits in <= 128 steps", s)

    # Counterexample 2: wrapping unsigned `i < u32::MAX` with k = 2 wraps from 0xFFFF_FFFE to 0!
    i0 = z3.BitVec("i0", 32)
    s = z3.Solver()
    s.add(z3.ULT(i0, z3.BitVecVal(0xFFFF_FFFF, 32)))
    s.add(z3.ULT(i0 + z3.BitVecVal(2, 32), i0))
    prove_sat("3A.2a-cex2: unsigned i < u32::MAX with k=2 wraps around 2^32", s)

    # --- Case 2b & P0-2: Monotone decreasing i - k (1 <= k <= 128) ---
    init_s = z3.BitVec("init_s", 64)
    smax = z3.BitVecVal(0x7FFF_FFFF, 64)
    s = z3.Solver()
    s.add(z3.ULE(init_s, smax), z3.UGE(step, 1), z3.ULE(step, 128), z3.ULE(limit, 128))
    dec_trips = z3.If(init_s == 0, z3.BitVecVal(0, 64), z3.UDiv(init_s + step - 1, step))
    s.add(z3.ULE(dec_trips, limit))
    final_s = init_s - dec_trips * step
    final_32 = z3.Extract(31, 0, final_s)
    s.add(final_32 > z3.BitVecVal(0, 32))
    prove_unsat("3A.2b: signed decreasing i > 0 terminates in <= limit steps without underflow", s)

    # Counterexample 3: unsigned `i = 5; i -= 2; i != 0` underflows to 0xFFFF_FFFF!
    s = z3.Solver()
    d0 = z3.BitVecVal(5, 32)
    d1 = d0 - z3.BitVecVal(2, 32)
    d2 = d1 - z3.BitVecVal(2, 32)
    d3 = d2 - z3.BitVecVal(2, 32)
    s.add(d0 != 0, d1 != 0, d2 != 0, d3 == z3.BitVecVal(0xFFFF_FFFF, 32))
    prove_sat("3A.2b-cex3: non-divisible unsigned i -= 2; i != 0 underflows to u32::MAX", s)

    # P0-2 counterexample: multi-backedge `Mode::Dec` with `Ugt` (`init=4`, edge1 `k=1`, edge2 `k=2`)
    # underflows to `0xFFFF_FFFF >u 0`!
    s = z3.Solver()
    u0 = z3.BitVecVal(4, 32)
    u1 = u0 - z3.BitVecVal(1, 32)  # edge1 (k=1): 3 >u 0
    u2 = u1 - z3.BitVecVal(2, 32)  # edge2 (k=2): 1 >u 0
    u3 = u2 - z3.BitVecVal(2, 32)  # edge2 (k=2): 0xFFFF_FFFF >u 0 -> infinite loop!
    s.add(z3.UGT(u1, 0), z3.UGT(u2, 0), z3.UGT(u3, 0), u3 == z3.BitVecVal(0xFFFF_FFFF, 32))
    prove_sat("3A.2b-p0-2-cex: multi-backedge Dec Ugt (k=1 + k=2, init=4) underflows to u32::MAX", s)

    # --- Nested cumulative pixel back_edge_budget = 1024 (P1-1) ---
    outer_t = z3.Int("outer_t")
    child1_t = z3.Int("child1_t")
    child2_t = z3.Int("child2_t")
    # Counterexample: outer=64 (<=128) wrapping inner=32 (<=128) executes 64 * 32 = 2048 > 1024!
    s = z3.Solver()
    s.add(outer_t == 64, child1_t == 32, outer_t <= 128, child1_t <= 128)
    s.add(outer_t * (1 + child1_t) > 1024)
    prove_sat("3A.nested-p1-1-cex: outer=64 * inner=32 exceeds pixel back_edge_budget=1024", s)

    # UNSAT proof: if `outer_t * (1 + child1_t + child2_t) <= 1024` (with `outer_t >= 1`, children >= 0),
    # actual worst-case back-edges `(outer_t - 1) + outer_t * (child1_t + child2_t) < 1024`!
    s = z3.Solver()
    s.add(outer_t >= 1, child1_t >= 0, child2_t >= 0)
    s.add(outer_t * (1 + child1_t + child2_t) <= 1024)
    actual_back_edges = (outer_t - 1) + outer_t * (child1_t + child2_t)
    s.add(actual_back_edges >= 1024)
    prove_unsat("3A.nested-p1-1: outer*(1 + sum(child)) <= 1024 guarantees actual nested back-edges < 1024", s)

    print("[PASS] Part 3A Z3 proofs: 15 theorems UNSAT + 11 counterexamples SAT")


# =============================================================================
# 2. Z3 Proofs for Part 3B (Intra-Block Register-Pressure Sinking & Hoisting)
# =============================================================================

def verify_z3_part_3b() -> None:
    # --- 2.1 SSA def-before-use preservation under intra-block cluster sink ---
    N = 8
    in_c = [z3.Bool(f"in_c_{i}") for i in range(N)]
    target = z3.Int("target")
    u_idx = z3.Int("u_idx")
    v_idx = z3.Int("v_idx")

    kept_before = [
        z3.Sum([z3.If(z3.And(j < target, z3.Not(in_c[j])), 1, 0) for j in range(i)])
        for i in range(N + 1)
    ]
    c_before = [
        z3.Sum([z3.If(z3.And(j < target, in_c[j]), 1, 0) for j in range(i)])
        for i in range(N + 1)
    ]
    total_kept_lt_target = z3.Sum([z3.If(z3.And(j < target, z3.Not(in_c[j])), 1, 0) for j in range(N)])
    new_pos = [
        z3.If(
            i >= target,
            i,
            z3.If(z3.Not(in_c[i]), kept_before[i], total_kept_lt_target + c_before[i]),
        )
        for i in range(N)
    ]

    def lookup(arr, idx):
        res = arr[0]
        for i in range(1, len(arr)):
            res = z3.If(idx == i, arr[i], res)
        return res

    s = z3.Solver()
    s.add(target >= 1, target <= N)
    for i in range(N):
        s.add(z3.Implies(i >= target, z3.Not(in_c[i])))
    s.add(u_idx >= 0, u_idx < v_idx, v_idx < N)
    s.add(z3.Implies(z3.And(lookup(in_c, u_idx), v_idx < target), lookup(in_c, v_idx)))
    s.add(lookup(new_pos, u_idx) >= lookup(new_pos, v_idx))
    prove_unsat("3B.1: downward-closed intra-block cluster sink preserves SSA def-before-use", s)

    # --- 2.1b Hoist (B) SSA preservation including non-register Op::Alloca operands (P1-2) ---
    # Model hoisting `cand` from `k_cand` to `hoist_to < k_cand`:
    #   new_pos(cand) = hoist_to
    #   new_pos(i) = i + 1 if hoist_to <= i < k_cand else i
    # Prove: if EVERY SSA operand `q` of `cand` (register OR non-register `Op::Alloca`) satisfies
    # `q < hoist_to` (because `latest_def = max(q + 1)` over all `V::Inst(q)`), then EVERY SSA edge
    # `(u -> v)` in the block still satisfies `new_pos(u) < new_pos(v)`.
    k_cand = z3.Int("k_cand")
    hoist_to = z3.Int("hoist_to")
    q_alloca = z3.Int("q_alloca")
    hoist_pos = [
        z3.If(
            i == k_cand,
            hoist_to,
            z3.If(z3.And(i >= hoist_to, i < k_cand), i + 1, i),
        )
        for i in range(N)
    ]
    # Counterexample (P1-2): ignoring `Op::Alloca` at `q_alloca` with `hoist_to <= q_alloca < k_cand`
    # places `cand` BEFORE `q_alloca` (violating SSA dominance)!
    s = z3.Solver()
    s.add(hoist_to >= 0, hoist_to <= q_alloca, q_alloca < k_cand, k_cand < N)
    s.add(lookup(hoist_pos, q_alloca) >= lookup(hoist_pos, k_cand))
    prove_sat("3B.1b-p1-2-cex: Hoist (B) ignoring Op::Alloca operand violates SSA def-before-use", s)

    # UNSAT proof: scanning ALL `V::Inst(q)` enforces `q < hoist_to` for every operand of `cand`,
    # preserving ALL SSA edges `(u -> v)` in the block (both into `cand`, out of `cand`, and other).
    s = z3.Solver()
    s.add(hoist_to >= 0, hoist_to < k_cand, k_cand < N)
    s.add(u_idx >= 0, u_idx < v_idx, v_idx < N)
    # Every operand of `k_cand` (including `Op::Alloca`) precedes `hoist_to`:
    s.add(z3.Implies(v_idx == k_cand, u_idx < hoist_to))
    s.add(lookup(hoist_pos, u_idx) >= lookup(hoist_pos, v_idx))
    prove_unsat("3B.1b-p1-2: Hoist (B) scanning all V::Inst operands preserves SSA def-before-use", s)

    # --- 2.2 Fence-bracket equivalence for Read (CBV / SRV textureLoad / sample) ---
    mem = [z3.BitVec(f"mem_{t}", 32) for t in range(N + 1)]
    active = [z3.BitVec(f"act_{t}", 4) for t in range(N + 1)]
    is_fence = [z3.Bool(f"fence_{t}") for t in range(N)]
    fp = [z3.IntVal(0)]
    for t in range(N):
        fp.append(fp[-1] + z3.If(is_fence[t], 1, 0))

    p_pos = z3.Int("p_pos")
    tgt = z3.Int("tgt")

    s = z3.Solver()
    for t in range(N):
        s.add(z3.Implies(z3.Not(is_fence[t]), z3.And(mem[t + 1] == mem[t], active[t + 1] == active[t])))
    s.add(p_pos >= 0, p_pos < tgt, tgt <= N)
    s.add(z3.Not(lookup(is_fence, p_pos)))
    s.add(lookup(fp, tgt) == lookup(fp, p_pos + 1))
    s.add(z3.Or(lookup(mem, tgt) != lookup(mem, p_pos), lookup(active, tgt) != lookup(active, p_pos)))
    prove_unsat("3B.2: fence-bracket invariant preserves memory state and active quad-lane mask", s)

    s = z3.Solver()
    for t in range(N):
        s.add(z3.Implies(z3.Not(is_fence[t]), z3.And(mem[t + 1] == mem[t], active[t + 1] == active[t])))
    s.add(p_pos >= 0, p_pos < tgt, tgt <= N, z3.Not(lookup(is_fence, p_pos)))
    s.add(z3.Or(lookup(mem, tgt) != lookup(mem, p_pos), lookup(active, tgt) != lookup(active, p_pos)))
    prove_sat("3B.2-cex: crossing a fence (store/discard) changes observed read/quad state", s)

    # --- 2.3 Non-tautological model of peak-pressure register-count reduction step (P1-4) ---
    # Model a 5-instruction block with exact backward liveness:
    #   inst 0: `p` (pure producer, width `h_p in {1, 2, 4}`, operand `x` live-in of width `h_x in {1, 2, 4}`)
    #   inst 1: `a` (width `h_a`, live across inst 2 -> peak is right before inst 2)
    #   inst 2: `use_a` (consumes `a`, peak point `k_peak = 2`)
    #   inst 3: `use_p` (consumes `p`, after peak)
    #   inst 4: `sink_out` (consumes `use_a` and `use_p`, live-out width `h_out`)
    # Compare exact backward-liveness peak halves BEFORE vs AFTER sinking `p` from pos 0 to pos 3
    # (just before `use_p`):
    #   - Before:
    #       live before inst 2 (`k_peak`): {p, a} (plus `x` if `x` is also live at `use_p`!)
    #       Let `x_live_at_peak` be whether `x` is already live at `k_peak` (used elsewhere >= k_peak).
    #   - After sinking `p` to pos 3 (immediately before `use_p`):
    #       At pos 1 (originally pos 2, `use_a`): `p` is NO LONGER live, while `x` IS live.
    #       So delta_halves_at_peak = -(h_p) + (0 if x_live_at_peak else h_x) = -(freed - added) = -gain!
    h_p = z3.Int("h_p")
    h_x = z3.Int("h_x")
    h_a = z3.Int("h_a")
    h_ua = z3.Int("h_ua")
    x_live_elsewhere = z3.Bool("x_live_elsewhere")

    # Exact live-halves immediately before each instruction in the original order [p, a, use_a, use_p]:
    #   before 0 (p):     {x}
    #   before 1 (a):     {p} U ({x} if x_live_elsewhere)
    #   before 2 (use_a): {p, a} U ({x} if x_live_elsewhere)     <-- k_peak when a >= ua
    #   before 3 (use_p): {p, ua} U ({x} if x_live_elsewhere)
    x_add = z3.If(x_live_elsewhere, h_x, 0)
    live_before_0 = h_x
    live_before_1 = h_p + x_add
    live_before_2 = h_p + h_a + x_add
    live_before_3 = h_p + h_ua + x_add

    # Exact live-halves after sinking `p` past `a` and `use_a` to [a, use_a, p, use_p]:
    #   before 0 (a):     {x}
    #   before 1 (use_a): {x, a}
    #   before 2 (p):     {x, ua}
    #   before 3 (use_p): {p, ua} U ({x} if x_live_elsewhere)
    live_after_0 = h_x
    live_after_1 = h_x + h_a
    live_after_2 = h_x + h_ua
    live_after_3 = h_p + h_ua + x_add

    freed = h_p
    added = z3.If(x_live_elsewhere, 0, h_x)
    gain = freed - added

    def z3_max(xs):
        m = xs[0]
        for v in xs[1:]:
            m = z3.If(v > m, v, m)
        return m

    peak_before = z3_max([live_before_0, live_before_1, live_before_2, live_before_3])
    peak_after = z3_max([live_after_0, live_after_1, live_after_2, live_after_3])

    # Theorem 3B.3a (UNSAT): The gain formula `gain = freed - added` equals the exact reduction in
    # live halves at `k_peak` (`live_after_1 == live_before_2 - gain`), AND when `h_a > h_ua`
    # (unique peak at `use_a`), `gain > 0` STRICTLY reduces `peak_after < peak_before`!
    s = z3.Solver()
    s.add(h_p >= 1, h_p <= 8, h_x >= 1, h_x <= 8, h_a >= 1, h_a <= 64, h_ua >= 1, h_ua <= 64)
    s.add(gain > 0)
    # Unique peak at `use_a` with `h_a >= h_ua + 1` (and `h_p + h_a >= h_x + 1`):
    s.add(h_a > h_ua)
    s.add(live_before_2 > live_before_0)
    s.add(z3.Or(live_after_1 != live_before_2 - gain, peak_after >= peak_before))
    prove_unsat("3B.3a: positive sink gain strictly reduces peak_halves when k_peak is unique", s)

    # Counterexample 3B.3b (SAT): When `gain == 1` (1 half-register drop) and `peak_before` is even,
    # OR when a secondary point (`live_before_3`) ties `peak_before`, whole-register `ceil(peak / 2)`
    # does NOT drop (`(peak_after + 1) / 2 == (peak_before + 1) / 2`) — proving why the global
    # whole-register acceptance guard `regs_after < regs_before` is necessary!
    regs_before = (peak_before + 1) / 2
    regs_after = (peak_after + 1) / 2
    s = z3.Solver()
    s.add(h_p >= 1, h_p <= 8, h_x >= 1, h_x <= 8, h_a >= 1, h_a <= 64, h_ua >= 1, h_ua <= 64)
    s.add(gain > 0, peak_after < peak_before, regs_after == regs_before)
    prove_sat("3B.3b-cex: 1-half drop from even peak_halves leaves whole-register ceil(peak/2) tied", s)

    print("[PASS] Part 3B Z3 proofs: 4 theorems UNSAT + 3 counterexamples SAT")


# =============================================================================
# 3. Source Pin Checks (Parts 3A, 3B, 3C, and Launcher Runtime)
# =============================================================================

PINS = {
    REL_LOOP: [
        "const PIXEL_BACK_EDGE_BUDGET: u32 = 1 << 10;",
        "if !proven.contains_key(&h2) {",
        "let extra_eq_bit = (name != \"s_andn2_b32\").then_some(bv);",
        "inst.name() != \"s_andn2_b64\"",
        "|| (Some(bl), Some(bh)) != (inst.write(Reg::S(*code)), inst.write(Reg::S(*code + 1)))",
        "|| (Some(bit_pair.0), Some(bit_pair.1))",
        "let bc_trips = 32u32 + u32::from(matches!(kind, CondKind::PreTest));",
        "let edge_trips = 64u32 + u32::from(matches!(kind, CondKind::PreTest));",
        "&& p_blk != h",
        "&& (cb - ci).is_multiple_of(k)",
    ],
    REL_SHRINK: [
        "const PS_OPT_GATE: u32 = 96;",
        "if regs_after >= regs_before {",
        ".is_some_and(|w| w & 0x1000 == 0);",
        "if kd == Kind::Read && fence_prefix[k_peak + 1] != fence_prefix[k + 1] {",
        "if fence_prefix[k_peak + 1] != fence_prefix[rpos + 1] {",
        "for_each_operand(&self.insts[cand as usize].op, |v| {",
    ],
    REL_FRAG: [
        "let ext_outputs = FRAGMENT_PS_OPT_V1.get();",
        'io.out.push_str("    float depth [[depth(less)]];\\n");',
        'io.out.push_str("    float depth [[depth(greater)]];\\n");',
        'io.out.push_str("    uint sample_mask [[sample_mask]];\\n");',
        's.push_str("    vm_out.sample_mask = 0xffffffffu;\\n");',
        's.push_str("    vm_out.depth = vm_pos.z;\\n");',
        "if pos || conservative_depth {",
        "if io.outputs.iter().any(|o| matches!(o, Slot::Depth | Slot::DepthLess | Slot::DepthGreater)) {",
        "if io.outputs.contains(&Slot::Coverage) {",
    ],
    REL_OPS: [
        'Slot::DepthLess => format!("fmin(as_type<float>({bits}), vm_pos.z)"),',
        'Slot::DepthGreater => format!("fmax(as_type<float>({bits}), vm_pos.z)"),',
    ],
    REL_RUNTIME: [
        '!RUNTIME_ONLY_LEVERS.contains(&name),',
        'fn ps_opt_v1_stamps_warm_cache_as_off_unless_on()',
    ],
}


def verify_source_pins() -> None:
    missing: List[str] = []
    for rel, needles in PINS.items():
        text = (REPO / rel).read_text(encoding="utf-8")
        for needle in needles:
            if needle not in text:
                missing.append(f"{rel}: missing pinned line: {needle}")
    # Also verify P0-4 directly: `VICTORY_SHADER_PS_OPT_V1` must NOT appear inside RUNTIME_ONLY_LEVERS!
    rt_txt = (REPO / REL_RUNTIME).read_text(encoding="utf-8")
    rt_start = rt_txt.index("const RUNTIME_ONLY_LEVERS:")
    rt_end = rt_txt.index("];", rt_start)
    if '"VICTORY_SHADER_PS_OPT_V1"' in rt_txt[rt_start:rt_end]:
        missing.append(f"{REL_RUNTIME}: VICTORY_SHADER_PS_OPT_V1 must NOT be in RUNTIME_ONLY_LEVERS")
    if missing:
        raise AssertionError("Source pin check failed:\n" + "\n".join(missing))
    total = sum(len(v) for v in PINS.values()) + 1
    print(f"[PASS] Source pins verified ({total}/{total} pins across Parts 3A/3B/3C + runtime.rs)")


# =============================================================================
# 4. Real-Source `cargo test` Mutant Testing (Parts 3A, 3B, 3C)
# =============================================================================

@dataclass(frozen=True)
class SourceMutant:
    id: str
    rel_path: str
    needle: str
    switched: str


MUTANTS: List[SourceMutant] = [
    # Part 3A (`loop_bound.rs`)
    SourceMutant(
        "M01_3a_ignore_nested_unprovable",
        REL_LOOP,
        "                if !proven.contains_key(&h2) {",
        "                if !crate::emit::ps_opt_mut(\"M01_3a_ignore_nested_unprovable\") && !proven.contains_key(&h2) {",
    ),
    SourceMutant(
        "M02_3a_ignore_small_bitclear_limit",
        REL_LOOP,
        "            if self.max_limit >= bc_trips\n                && let Some(bc_kind) = self.match_bitclear_32(h, iv, back_v, &cmps, kind)",
        "            if (crate::emit::ps_opt_mut(\"M02_3a_ignore_small_bitclear_limit\") || self.max_limit >= bc_trips)\n                && let Some(bc_kind) = self.match_bitclear_32(h, iv, back_v, &cmps, kind)",
    ),
    SourceMutant(
        "M03_3a_allow_over_limit_inc",
        REL_LOOP,
        "            if trips <= u64::from(limit) {\n                let t = (trips as u32).max(1);\n                best = Some(best.map_or(t, |cur| cur.min(t)));\n            }\n        };\n        for c in cmps {\n            let lhs = self.peel_src(c.lhs);\n            let rhs = self.peel_src(c.rhs);\n            // Identify",
        "            if crate::emit::ps_opt_mut(\"M03_3a_allow_over_limit_inc\") || trips <= u64::from(limit) {\n                let t = (trips as u32).max(1);\n                best = Some(best.map_or(t, |cur| cur.min(t)));\n            }\n        };\n        for c in cmps {\n            let lhs = self.peel_src(c.lhs);\n            let rhs = self.peel_src(c.rhs);\n            // Identify",
    ),
    SourceMutant(
        "M04_3a_ignore_neq_divisibility",
        REL_LOOP,
        "                            && (cb - ci).is_multiple_of(k)\n                            && (cb - ci) / k + extra <= limit",
        "                            && (crate::emit::ps_opt_mut(\"M04_3a_ignore_neq_divisibility\") || (cb - ci).is_multiple_of(k))\n                            && (cb - ci) / k + extra <= limit",
    ),
    SourceMutant(
        "M05_3a_break_bitclear_and",
        REL_LOOP,
        "                if self.is_minus_one_of(sv, mv) && check_nonzero_exit(mv, None) {",
        "                if !crate::emit::ps_opt_mut(\"M05_3a_break_bitclear_and\") && self.is_minus_one_of(sv, mv) && check_nonzero_exit(mv, None) {",
    ),
    SourceMutant(
        "M06_3a_break_bitclear_xor",
        REL_LOOP,
        "                if self.is_lowest_bit_of(bv, mv) && check_nonzero_exit(mv, extra_eq_bit) {",
        "                if !crate::emit::ps_opt_mut(\"M06_3a_break_bitclear_xor\") && self.is_lowest_bit_of(bv, mv) && check_nonzero_exit(mv, extra_eq_bit) {",
    ),
    SourceMutant(
        "M13_3a_p0_1_andn2_32_ne_bit",
        REL_LOOP,
        "                let extra_eq_bit = (name != \"s_andn2_b32\").then_some(bv);",
        "                let extra_eq_bit = (crate::emit::ps_opt_mut(\"M13_3a_p0_1_andn2_32_ne_bit\") || name != \"s_andn2_b32\").then_some(bv);",
    ),
    SourceMutant(
        "M14_3a_p0_1_andn2_64_ne_bit",
        REL_LOOP,
        "                                inst.name() != \"s_andn2_b64\"",
        "                                (crate::emit::ps_opt_mut(\"M14_3a_p0_1_andn2_64_ne_bit\") || inst.name() != \"s_andn2_b64\")",
    ),
    SourceMutant(
        "M15_3a_p0_2_multi_dec_ugt",
        REL_LOOP,
        "            let inclusive = match op {\n                CmpOp::Sgt => false,\n                CmpOp::Sge => true,\n                _ => continue,\n            };",
        "            let inclusive = match op {\n                CmpOp::Sgt => false,\n                CmpOp::Sge => true,\n                CmpOp::Ugt if crate::emit::ps_opt_mut(\"M15_3a_p0_2_multi_dec_ugt\") => false,\n                _ => continue,\n            };",
    ),
    SourceMutant(
        "M16_3a_p0_3_64bit_xor_role",
        REL_LOOP,
        "            if src.len() != 2\n                || (Some(bl), Some(bh)) != (inst.write(Reg::S(*code)), inst.write(Reg::S(*code + 1)))",
        "            if src.len() != 2\n                || (!crate::emit::ps_opt_mut(\"M16_3a_p0_3_64bit_xor_role\") && (Some(bl), Some(bh)) != (inst.write(Reg::S(*code)), inst.write(Reg::S(*code + 1))))",
    ),
    SourceMutant(
        "M17_3a_p0_3_64bit_lshl_role",
        REL_LOOP,
        "            || (Some(bit_pair.0), Some(bit_pair.1))\n                != (inst.write(Reg::S(*code)), inst.write(Reg::S(*code + 1)))",
        "            || (!crate::emit::ps_opt_mut(\"M17_3a_p0_3_64bit_lshl_role\") && (Some(bit_pair.0), Some(bit_pair.1)) != (inst.write(Reg::S(*code)), inst.write(Reg::S(*code + 1))))",
    ),
    SourceMutant(
        "M18_3a_p1_1_multi_inc_min_k",
        REL_LOOP,
        "        let trips = span.div_ceil(u64::from(min_k)) + u64::from(max_extra);",
        "        let eff_k = if crate::emit::ps_opt_mut(\"M18_3a_p1_1_multi_inc_min_k\") { max_k } else { min_k };\n        let trips = span.div_ceil(u64::from(eff_k)) + u64::from(max_extra);",
    ),
    SourceMutant(
        "M19_3a_p1_1_mix_bitpop_shift",
        REL_LOOP,
        "                    BitClearKind::Shift => Mode::BitShift,",
        "                    BitClearKind::Shift => if crate::emit::ps_opt_mut(\"M19_3a_p1_1_mix_bitpop_shift\") { Mode::BitPop } else { Mode::BitShift },",
    ),
    SourceMutant(
        "M20_3a_p1_1_pretest_off_by_one",
        REL_LOOP,
        "            let bc_trips = 32u32 + u32::from(matches!(kind, CondKind::PreTest));",
        "            let bc_trips = 32u32 + if crate::emit::ps_opt_mut(\"M20_3a_p1_1_pretest_off_by_one\") { 0 } else { u32::from(matches!(kind, CondKind::PreTest)) };",
    ),
    SourceMutant(
        "M21_3a_p1_1_nested_budget_1024",
        REL_LOOP,
        "            (cum <= PIXEL_BACK_EDGE_BUDGET).then_some(cum)",
        "            (crate::emit::ps_opt_mut(\"M21_3a_p1_1_nested_budget_1024\") || cum <= PIXEL_BACK_EDGE_BUDGET).then_some(cum)",
    ),
    # Part 3B (`spill_shrink.rs`)
    SourceMutant(
        "M07_3b_ignore_fence_a0",
        REL_SHRINK,
        "                if kd == Kind::Read && fence_prefix[k_peak + 1] != fence_prefix[k + 1] {",
        "                if !crate::emit::ps_opt_mut(\"M07_3b_ignore_fence_a0\") && kd == Kind::Read && fence_prefix[k_peak + 1] != fence_prefix[k + 1] {",
    ),
    SourceMutant(
        "M08_3b_ignore_fence_a",
        REL_SHRINK,
        "                    if fence_prefix[k_peak + 1] != fence_prefix[rpos + 1] {",
        "                    if !crate::emit::ps_opt_mut(\"M08_3b_ignore_fence_a\") && fence_prefix[k_peak + 1] != fence_prefix[rpos + 1] {",
    ),
    SourceMutant(
        "M09_3b_weaken_strict_monotonic",
        REL_SHRINK,
        "        if regs_after >= regs_before {",
        "        if (crate::emit::ps_opt_mut(\"M09_3b_weaken_strict_monotonic\") && regs_after > regs_before) || (!crate::emit::ps_opt_mut(\"M09_3b_weaken_strict_monotonic\") && regs_after >= regs_before) {",
    ),
    SourceMutant(
        "M10_3b_allow_uav_read_sink",
        REL_SHRINK,
        "                            .is_some_and(|w| w & 0x1000 == 0);",
        "                            .is_some_and(|w| crate::emit::ps_opt_mut(\"M10_3b_allow_uav_read_sink\") || w & 0x1000 == 0);",
    ),
    SourceMutant(
        "M22_3b_p1_2_hoist_ignore_alloca",
        REL_SHRINK,
        "                for_each_operand(&self.insts[cand as usize].op, |v| {\n                    if let V::Inst(q) = v",
        "                for_each_operand(&self.insts[cand as usize].op, |v| {\n                    if let V::Inst(q) = v && (!crate::emit::ps_opt_mut(\"M22_3b_p1_2_hoist_ignore_alloca\") || self.register(v).is_some())",
    ),
    # Part 3C (`fragment.rs` & `ops.rs`)
    SourceMutant(
        "M11_3c_allow_early_depth_with_conservative",
        REL_FRAG,
        "        if io.outputs.iter().any(|o| matches!(o, Slot::Depth | Slot::DepthLess | Slot::DepthGreater)) {",
        "        if !crate::emit::ps_opt_mut(\"M11_3c_allow_early_depth_with_conservative\") && io.outputs.iter().any(|o| matches!(o, Slot::Depth | Slot::DepthLess | Slot::DepthGreater)) {",
    ),
    SourceMutant(
        "M12_3c_enable_when_off",
        REL_FRAG,
        "    let ext_outputs = FRAGMENT_PS_OPT_V1.get();",
        "    let ext_outputs = crate::emit::ps_opt_mut(\"M12_3c_enable_when_off\") || FRAGMENT_PS_OPT_V1.get();",
    ),
    SourceMutant(
        "M23_3c_p1_3_nopos_conservative_depth",
        REL_FRAG,
        "    if pos || conservative_depth {",
        "    if pos || (!crate::emit::ps_opt_mut(\"M23_3c_p1_3_nopos_conservative_depth\") && conservative_depth) {",
    ),
    SourceMutant(
        "M24_3c_p1_3_unclamped_depth_less",
        REL_OPS,
        '            Slot::DepthLess => format!("fmin(as_type<float>({bits}), vm_pos.z)"),',
        '            Slot::DepthLess => if crate::emit::ps_opt_mut("M24_3c_p1_3_unclamped_depth_less") { format!("as_type<float>({bits})") } else { format!("fmin(as_type<float>({bits}), vm_pos.z)") },',
    ),
]


def verify_real_source_mutants() -> None:
    tmp_base = pathlib.Path(os.environ.get("TMPDIR", "/work/tmp"))
    tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="w12-317-mut-", dir=tmp_base) as td:
        work = pathlib.Path(td) / "repo"
        work.mkdir()
        shutil.copy2(REPO / "Cargo.toml", work / "Cargo.toml")
        shutil.copy2(REPO / "Cargo.lock", work / "Cargo.lock")
        if (REPO / "rust-toolchain.toml").exists():
            shutil.copy2(REPO / "rust-toolchain.toml", work / "rust-toolchain.toml")
        for child in REPO.iterdir():
            if child.name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "crates", "target", ".git"):
                continue
            (work / child.name).symlink_to(child)
        (work / "crates").mkdir()
        for crate in (REPO / "crates").iterdir():
            if crate.name == "victory-shader":
                shutil.copytree(crate, work / "crates" / "victory-shader")
            else:
                (work / "crates" / crate.name).symlink_to(crate)

        # Inject `pub(crate) fn ps_opt_mut(id: &str) -> bool` into temp copy's emit/mod.rs.
        mod_path = work / REL_MOD
        mod_txt = mod_path.read_text(encoding="utf-8")
        anchor = "pub fn ps_opt_v1_for("
        assert mod_txt.count(anchor) == 1, f"anchor `{anchor}` count={mod_txt.count(anchor)} in {REL_MOD}"
        helper = (
            "pub(crate) fn ps_opt_mut(id: &str) -> bool {\n"
            "    std::env::var(\"PS_OPT_MUTANT\").is_ok_and(|v| v == id)\n"
            "}\n\n"
        )
        mod_path.write_text(mod_txt.replace(anchor, helper + anchor, 1), encoding="utf-8")

        # Apply all real-source mutants.
        for m in MUTANTS:
            p = work / m.rel_path
            txt = p.read_text(encoding="utf-8")
            assert txt.count(m.needle) == 1, f"Mutant {m.id}: anchor count={txt.count(m.needle)} in {m.rel_path}"
            txt = txt.replace(m.needle, m.switched, 1)
            # For M07/M08, also neutralize the secondary fence guard inside the sink block so the
            # single mutant actually lets a read cross the discard fence!
            if m.id == "M07_3b_ignore_fence_a0":
                guard2 = "                        let fence_ok = comp_pos.iter().all(|&p| {"
                assert txt.count(guard2) == 1, "M07 secondary guard anchor not unique"
                txt = txt.replace(
                    guard2,
                    "                        let fence_ok = crate::emit::ps_opt_mut(\"M07_3b_ignore_fence_a0\") || comp_pos.iter().all(|&p| {",
                    1,
                )
                clamp2 = "                        if kind_of[&body[p]] == Kind::Read {"
                assert txt.count(clamp2) == 1, "M07 clamp anchor not unique"
                txt = txt.replace(
                    clamp2,
                    "                        if !crate::emit::ps_opt_mut(\"M07_3b_ignore_fence_a0\") && kind_of[&body[p]] == Kind::Read {",
                    1,
                )
            elif m.id == "M08_3b_ignore_fence_a":
                guard3 = "                        let fence_ok = sorted.iter().all(|g| {"
                assert txt.count(guard3) == 1, "M08 secondary guard anchor not unique"
                txt = txt.replace(
                    guard3,
                    "                        let fence_ok = crate::emit::ps_opt_mut(\"M08_3b_ignore_fence_a\") || sorted.iter().all(|g| {",
                    1,
                )
                clamp3 = "                if rkind == Kind::Read {\n                    if !crate::emit::ps_opt_mut(\"M08_3b_ignore_fence_a\") && fence_prefix[k_peak + 1] != fence_prefix[rpos + 1] {"
                assert txt.count(clamp3) == 1, "M08 clamp anchor not unique"
                txt = txt.replace(
                    clamp3,
                    "                if !crate::emit::ps_opt_mut(\"M08_3b_ignore_fence_a\") && rkind == Kind::Read {\n                    if fence_prefix[k_peak + 1] != fence_prefix[rpos + 1] {",
                    1,
                )
            p.write_text(txt, encoding="utf-8")

        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(pathlib.Path(td) / "target")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PS_OPT_MUTANT", None)
        build = subprocess.run(
            ["cargo", "test", "--locked", "-p", "victory-shader", "--lib", "--no-run", "--message-format=json-render-diagnostics"],
            cwd=work, env=env, capture_output=True, text=True,
        )
        if build.returncode != 0:
            raise AssertionError(f"Mutant harness build failed:\n{build.stdout}\n{build.stderr}")

        # Cargo names the test binary in its artifact message; since Rust 1.100
        # it lives under target/debug/build/<pkg>/<hash>/out, not deps/.
        bins = [
            pathlib.Path(msg["executable"])
            for msg in map(json.loads, filter(None, build.stdout.splitlines()))
            if msg.get("reason") == "compiler-artifact"
            and msg.get("target", {}).get("name") == "victory_shader"
            and msg.get("profile", {}).get("test")
            and msg.get("executable")
        ]
        assert len(bins) == 1, f"Expected one victory_shader test binary, cargo named {bins}"
        test_bin = bins[0]

        # 1. Baseline MUST PASS!
        base = subprocess.run(
            [str(test_bin), "ps_opt_"],
            cwd=work, env=env, capture_output=True, text=True,
        )
        if base.returncode != 0:
            raise AssertionError(f"Baseline ps_opt_ tests FAILED:\n{base.stdout}\n{base.stderr}")

        # 2. Every single real-source mutant MUST FAIL!
        killed = 0
        survived: List[str] = []
        for m in MUTANTS:
            menv = env.copy()
            menv["PS_OPT_MUTANT"] = m.id
            r = subprocess.run(
                [str(test_bin), "ps_opt_"],
                cwd=work, env=menv, capture_output=True, text=True,
            )
            if r.returncode == 0:
                survived.append(m.id)
            else:
                killed += 1
        if survived:
            raise AssertionError(f"Mutants SURVIVED real `cargo test` ({len(survived)}/{len(MUTANTS)}): {survived}")

        print(f"[PASS] Real-source `cargo test` mutants: {killed}/{len(MUTANTS)} killed (100%, temp workspace cleaned)")


def main() -> int:
    verify_z3_part_3a()
    verify_z3_part_3b()
    verify_source_pins()
    verify_real_source_mutants()
    print("[PASS] ALL W12-317 (VICTORY_SHADER_PS_OPT_V1) formal verification gates passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
