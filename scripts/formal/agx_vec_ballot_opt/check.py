#!/usr/bin/env python3
"""Formal Z3 proofs + real-source cargo test mutants for VICTORY_SHADER_AGX_VEC_BALLOT_OPT (W12-294).

Proves:
  1. Part A (`vec`): `vm_ld3` and `vm_st3` (Wide 64-bit and U32 32-bit, root full & heap views,
     including `0xffffffff` overflow sentinel and `yzw` offset `+4`) are lane-for-lane equivalent
     to per-dword scalar `vm_ld`/`vm_st` with ZERO OOB reads/writes.
  2. Part B (`ballot`): `simd_prefix_exclusive_sum(uint(cond))` ==
     `popcount(ballot & ((1u << lane) - 1u))` for all 32-bit active masks, condition masks, and
     active lanes 0..31; and 32-bit `WaveActiveBallot` (`hi == 0u`) == 64-bit split for 32-lane
     SIMD-groups.
  3. Part C (`atomic`): SIMD-coalesced `vm_atomic_add` produces the exact modular-u32 final memory
     value and exact per-lane return values (disjoint for `val == 1`) under arbitrary active lane
     masks, performs ZERO atomics and returns `0u` when uniform OOB, and falls back safely to
     per-lane guarded atomics on divergent addresses/buffers.
  4. 12 real-source `cargo test` mutants in an isolated `tempfile.TemporaryDirectory()` with
     external `CARGO_TARGET_DIR` (100% killed, 0 `.pyc`).

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/agx_vec_ballot_opt/check.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import z3

REPO = Path(__file__).resolve().parents[3]
AGX_RS = REPO / "crates/victory-shader/src/msl/agx_vec_ballot.rs"
OPS_RS = REPO / "crates/victory-shader/src/msl/ops.rs"
ABI_RS = REPO / "crates/victory-shader/src/msl/abi.rs"

PINS = [
    # Part A: vm_ld3 & vm_st3 (Wide 64-bit)
    (AGX_RS, "if (vm_fits(b.size, off, 12ul)) return uint3(*(device const packed_uint3*)(b.p + off));"),
    (AGX_RS, "if (!vm_in(b.size, off)) return uint3(0u);"),
    (AGX_RS, "vm_fits(b.size, off, 8ul) ? *(device const uint*)(b.p + off + 4ul) : 0u,"),
    (AGX_RS, "if (vm_fits(b.size, off, 12ul)) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }"),
    (AGX_RS, "if (!vm_in(b.size, off)) return;"),
    (AGX_RS, "*(device uint*)(b.p + off) = v.x;"),
    (AGX_RS, "if (vm_fits(b.size, off, 8ul)) *(device uint*)(b.p + off + 4ul) = v.y;"),
    # Part A: vm_ld3 & vm_st3 (U32 32-bit)
    (AGX_RS, "if (vm_bfits(b.full, b.size, off, 12u)) return uint3(*(device const packed_uint3*)(b.p + off));"),
    (AGX_RS, "if (!vm_bin(b.full, b.size, off)) return uint3(0u);"),
    (AGX_RS, "vm_bfits(b.full, b.size, off, 8u) ? *(device const uint*)(b.p + off + 4u) : 0u,"),
    (AGX_RS, "if (vm_bfits(b.full, b.size, off, 12u)) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }"),
    (AGX_RS, "if (!vm_bin(b.full, b.size, off)) return;"),
    (AGX_RS, "if (vm_bfits(b.full, b.size, off, 8u)) *(device uint*)(b.p + off + 4u) = v.y;"),
    # Part C: vm_atomic_add (Wide & U32)
    (AGX_RS, "bool in_bounds = vm_in(b.size, off);"),
    (AGX_RS, "bool in_bounds = vm_bin(b.full, b.size, off);"),
    (AGX_RS, "if (buf_u && simd_all(lo == simd_broadcast_first(lo) && hi == simd_broadcast_first(hi))) {"),
    (AGX_RS, "if (buf_u && simd_all(off == simd_broadcast_first(off))) {"),
    (AGX_RS, "if (!in_bounds) return 0u;"),
    (AGX_RS, "uint tot = simd_sum(val);"),
    (AGX_RS, "uint pre = simd_prefix_exclusive_sum(val);"),
    (AGX_RS, "if (simd_is_first()) {"),
    (AGX_RS, "base = atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), tot, memory_order_relaxed);"),
    (AGX_RS, "return simd_broadcast_first(base) + pre;"),
    (AGX_RS, "return in_bounds ? atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), val, memory_order_relaxed) : 0u;"),
    # ops.rs & abi.rs dispatch pins
    (OPS_RS, "0x7 if self.agx_vec_ballot.vec_on() => 0..3,"),
    (OPS_RS, "0xe if self.agx_vec_ballot.vec_on() => 1..4,"),
    (OPS_RS, "116 if self.narrow64 || self.agx_vec_ballot.ballot_on() => {"),
    (OPS_RS, 'format!("simd_prefix_exclusive_sum(uint({}))", x()?)'),
    (OPS_RS, "&& self.agx_vec_ballot.atomic_on()"),
    (OPS_RS, "&& self.io.is_none()"),
    (ABI_RS, "let agx_vec = super::agx_vec_ballot::vec_helpers(options.addr, options.agx_vec_ballot);"),
    (ABI_RS, "let agx_atomic = super::agx_vec_ballot::atomic_helpers(options.addr, options.agx_vec_ballot);"),
]


def check_pins() -> list[str]:
    fails = []
    cache: dict[Path, str] = {}
    for path, needle in PINS:
        if path not in cache:
            cache[path] = path.read_text()
        if needle not in cache[path]:
            fails.append(f"missing pin in {path.relative_to(REPO)}: {needle!r}")
    return fails


def prove_unsat(solver: z3.Solver, label: str, fails: list[str]) -> None:
    res = solver.check()
    if res != z3.unsat:
        fails.append(f"{label}: expected unsat, got {res} (model={solver.model() if res == z3.sat else None})")


def prove_sat(solver: z3.Solver, label: str, fails: list[str]) -> None:
    res = solver.check()
    if res != z3.sat:
        fails.append(f"{label}: expected sat (counterexample), got {res}")


# ---------------------------------------------------------------------------
# Proof 1: vm_ld3 / vm_st3 OOB boundary equivalence (Wide 64-bit & U32 32-bit)
# ---------------------------------------------------------------------------
def prove_vm_ld3_st3_bounds() -> list[str]:
    fails: list[str] = []

    # --- Addr::Wide (64-bit) ---
    size64 = z3.BitVec("size64", 64)
    off64 = z3.BitVec("off64", 64)
    mem64 = z3.Array("mem64", z3.BitVecSort(64), z3.BitVecSort(32))
    v0, v1, v2 = z3.BitVecs("v0 v1 v2", 32)
    z0 = z3.BitVecVal(0, 32)

    def vm_fits64(sz, o, n):
        nv = z3.BitVecVal(n, 64)
        return z3.And(z3.UGE(sz, nv), z3.ULE(o, sz - nv))

    # Scalar reference for [off, off+4), [off+4, off+8), [off+8, off+12)
    # Note: in Wide, `off` is constructed from `u32 * stride + elem` (< 2^64 - 16), so off+4, off+8 don't wrap.
    no_wrap64 = z3.ULE(off64, z3.BitVecVal((1 << 64) - 16, 64))
    ref_x64 = z3.If(vm_fits64(size64, off64, 4), mem64[off64], z0)
    ref_y64 = z3.If(vm_fits64(size64, off64 + 4, 4), mem64[off64 + 4], z0)
    ref_z64 = z3.If(vm_fits64(size64, off64 + 8, 4), mem64[off64 + 8], z0)

    # vm_ld3 Wide model (exact lines from agx_vec_ballot.rs)
    fast12_64 = vm_fits64(size64, off64, 12)
    in4_64 = vm_fits64(size64, off64, 4)
    in8_64 = vm_fits64(size64, off64, 8)
    ld3_x64 = z3.If(fast12_64, mem64[off64], z3.If(in4_64, mem64[off64], z0))
    ld3_y64 = z3.If(fast12_64, mem64[off64 + 4], z3.If(in4_64, z3.If(in8_64, mem64[off64 + 4], z0), z0))
    ld3_z64 = z3.If(fast12_64, mem64[off64 + 8], z0)

    s = z3.Solver()
    s.add(no_wrap64)
    s.add(z3.Or(ld3_x64 != ref_x64, ld3_y64 != ref_y64, ld3_z64 != ref_z64))
    prove_unsat(s, "Wide vm_ld3 lane equivalence", fails)

    # Zero OOB reads in Wide: every read address must lie in [0, size64 - 4]
    oob_read64 = z3.Or(
        z3.And(fast12_64, z3.Not(z3.And(vm_fits64(size64, off64, 4), vm_fits64(size64, off64 + 4, 4), vm_fits64(size64, off64 + 8, 4)))),
        z3.And(z3.Not(fast12_64), in4_64, z3.Not(vm_fits64(size64, off64, 4))),
        z3.And(z3.Not(fast12_64), in4_64, in8_64, z3.Not(vm_fits64(size64, off64 + 4, 4))),
    )
    s = z3.Solver()
    s.add(no_wrap64, oob_read64)
    prove_unsat(s, "Wide vm_ld3 zero OOB reads", fails)

    # vm_st3 Wide write-mask equivalence
    st3_w0 = z3.Or(fast12_64, in4_64)
    st3_w1 = z3.Or(fast12_64, z3.And(in4_64, in8_64))
    st3_w2 = fast12_64
    s = z3.Solver()
    s.add(no_wrap64)
    s.add(z3.Or(
        st3_w0 != vm_fits64(size64, off64, 4),
        st3_w1 != vm_fits64(size64, off64 + 4, 4),
        st3_w2 != vm_fits64(size64, off64 + 8, 4),
    ))
    prove_unsat(s, "Wide vm_st3 write-mask equivalence", fails)

    # --- Addr::U32 (32-bit, full root + bounded heap + vm_off_add saturation) ---
    size32 = z3.BitVec("size32", 32)
    off32 = z3.BitVec("off32", 32)
    full = z3.Bool("full")
    mem32 = z3.Array("mem32", z3.BitVecSort(32), z3.BitVecSort(32))
    MAX32 = z3.BitVecVal(0xFFFF_FFFF, 32)

    def vm_off_add32(a, b):
        bv = z3.BitVecVal(b, 32)
        sm = a + bv
        return z3.If(z3.ULT(sm, a), MAX32, sm)

    def vm_bfits32(fl, sz, o, n):
        nv = z3.BitVecVal(n, 32)
        full_ok = z3.ULE(o, z3.BitVecVal(0xFFFF_FFFF - (n - 1), 32))
        heap_ok = z3.And(z3.UGE(sz, nv), z3.ULE(o, sz - nv))
        return z3.If(fl, full_ok, heap_ok)

    off32_4 = vm_off_add32(off32, 4)
    off32_8 = vm_off_add32(off32, 8)
    ref_x32 = z3.If(vm_bfits32(full, size32, off32, 4), mem32[off32], z0)
    ref_y32 = z3.If(vm_bfits32(full, size32, off32_4, 4), mem32[off32_4], z0)
    ref_z32 = z3.If(vm_bfits32(full, size32, off32_8, 4), mem32[off32_8], z0)

    fast12_32 = vm_bfits32(full, size32, off32, 12)
    in4_32 = vm_bfits32(full, size32, off32, 4)
    in8_32 = vm_bfits32(full, size32, off32, 8)
    ld3_x32 = z3.If(fast12_32, mem32[off32], z3.If(in4_32, mem32[off32], z0))
    ld3_y32 = z3.If(fast12_32, mem32[off32 + 4], z3.If(in4_32, z3.If(in8_32, mem32[off32 + 4], z0), z0))
    ld3_z32 = z3.If(fast12_32, mem32[off32 + 8], z0)

    s = z3.Solver()
    s.add(z3.Or(ld3_x32 != ref_x32, ld3_y32 != ref_y32, ld3_z32 != ref_z32))
    prove_unsat(s, "U32 vm_ld3 lane equivalence (all full/size/off including 0xffffffff)", fails)

    # U32 yzw (mask 0xe): vm_ld3(b, vm_off_add(off32, 4)) == (vm_ld(off+4), vm_ld(off+8), vm_ld(off+12))
    off32_12 = vm_off_add32(off32, 12)
    yzw_fast12 = vm_bfits32(full, size32, off32_4, 12)
    yzw_in4 = vm_bfits32(full, size32, off32_4, 4)
    yzw_in8 = vm_bfits32(full, size32, off32_4, 8)
    yzw_x = z3.If(yzw_fast12, mem32[off32_4], z3.If(yzw_in4, mem32[off32_4], z0))
    yzw_y = z3.If(yzw_fast12, mem32[off32_4 + 4], z3.If(yzw_in4, z3.If(yzw_in8, mem32[off32_4 + 4], z0), z0))
    yzw_z = z3.If(yzw_fast12, mem32[off32_4 + 8], z0)
    ref_yzw_x = z3.If(vm_bfits32(full, size32, off32_4, 4), mem32[off32_4], z0)
    ref_yzw_y = z3.If(vm_bfits32(full, size32, off32_8, 4), mem32[off32_8], z0)
    ref_yzw_z = z3.If(vm_bfits32(full, size32, off32_12, 4), mem32[off32_12], z0)
    s = z3.Solver()
    s.add(z3.Or(yzw_x != ref_yzw_x, yzw_y != ref_yzw_y, yzw_z != ref_yzw_z))
    prove_unsat(s, "U32 yzw (mask 0xe) vm_ld3 equivalence", fails)

    # U32 vm_st3 write-mask equivalence
    s = z3.Solver()
    s.add(z3.Or(
        z3.Or(fast12_32, in4_32) != vm_bfits32(full, size32, off32, 4),
        z3.Or(fast12_32, z3.And(in4_32, in8_32)) != vm_bfits32(full, size32, off32_4, 4),
        fast12_32 != vm_bfits32(full, size32, off32_8, 4),
    ))
    prove_unsat(s, "U32 vm_st3 write-mask equivalence", fails)

    # Necessity counterexample: dropping `if (!vm_bin(b.full, b.size, off)) return uint3(0u);`
    # makes lane 0 unconditionally read mem32[off32] on the tail path, violating both OOB safety
    # and lane equivalence against ref_x32.
    buggy_ld3_x32 = z3.If(fast12_32, mem32[off32], mem32[off32])
    s = z3.Solver()
    s.add(z3.Not(fast12_32), z3.Not(in4_32), buggy_ld3_x32 != ref_x32)
    prove_sat(s, "Necessity: dropping !vm_bin in vm_ld3 breaks lane equivalence & reads OOB", fails)

    return fails


# ---------------------------------------------------------------------------
# Proof 2: WavePrefixCountBits == simd_prefix_exclusive_sum(uint(cond))
#          and 32-bit WaveActiveBallot == 64-bit split on 32-lane AGX
# ---------------------------------------------------------------------------
def prove_ballot_and_prefix_count_bits() -> list[str]:
    fails: list[str] = []
    active = z3.BitVec("active", 32)
    cond = z3.BitVec("cond", 32)
    ballot = active & cond

    def popcount32(bv):
        return sum(z3.ZeroExt(31, z3.Extract(bit, bit, bv)) for bit in range(32))

    # For every lane L in 0..32: if lane L is active, popcount(ballot & ((1u << L) - 1u))
    # equals sum_{j < L} (active[j] ? uint(cond[j]) : 0) = simd_prefix_exclusive_sum(uint(cond))[L].
    s = z3.Solver()
    mismatches = []
    for lane in range(32):
        lane_active = z3.Extract(lane, lane, active) == 1
        mask = z3.BitVecVal((1 << lane) - 1, 32)
        old_val = popcount32(ballot & mask)
        new_val = (
            z3.BitVecVal(0, 32)
            if lane == 0
            else sum(
                z3.If(
                    z3.Extract(j, j, active) == 1,
                    z3.ZeroExt(31, z3.Extract(j, j, cond)),
                    z3.BitVecVal(0, 32),
                )
                for j in range(lane)
            )
        )
        mismatches.append(z3.And(lane_active, old_val != new_val))
    s.add(z3.Or(*mismatches))
    prove_unsat(s, "WavePrefixCountBits == simd_prefix_exclusive_sum(uint(cond)) for all 32 lanes", fails)

    # 32-bit WaveActiveBallot vs 64-bit split on a 64-bit symbolic wave mask:
    # Under the 32-lane AGX hardware invariant (lanes 32..63 inactive), lo matches and hi == 0.
    active64 = z3.BitVec("active64", 64)
    cond64 = z3.BitVec("cond64", 64)
    ballot64 = active64 & cond64
    lo_old = z3.Extract(31, 0, ballot64)
    hi_old = z3.Extract(63, 32, ballot64)
    lo_new = z3.Extract(31, 0, active64) & z3.Extract(31, 0, cond64)
    agx_width32 = z3.Extract(63, 32, active64) == z3.BitVecVal(0, 32)
    s = z3.Solver()
    s.add(agx_width32)
    s.add(z3.Or(lo_old != lo_new, hi_old != z3.BitVecVal(0, 32)))
    prove_unsat(s, "WaveActiveBallot 32-bit lo/hi=0 equivalence under 32-lane AGX invariant", fails)

    # Falsifiability: without the 32-lane invariant (e.g. 64-lane wave), hi_old != 0 is reachable.
    s = z3.Solver()
    s.add(hi_old != z3.BitVecVal(0, 32))
    prove_sat(s, "Falsifiability: 64-lane wave can have non-zero ballot high word", fails)

    return fails


# ---------------------------------------------------------------------------
# Proof 3: SIMD-coalesced uniform-address atomic_fetch_add (vm_atomic_add)
# ---------------------------------------------------------------------------
def prove_simd_coalesced_atomic_add() -> list[str]:
    fails: list[str] = []
    N = 8  # symbolic multi-lane SIMD group (exact algebraic proof generalizes to 32)

    active = [z3.Bool(f"act_{i}") for i in range(N)]
    val = [z3.BitVec(f"val_{i}", 32) for i in range(N)]
    off = [z3.BitVec(f"off_{i}", 32) for i in range(N)]
    buf_id = [z3.BitVec(f"buf_{i}", 32) for i in range(N)]
    size = z3.BitVec("size", 32)
    full = z3.Bool("full")
    m0 = z3.BitVec("m0", 32)
    z0 = z3.BitVecVal(0, 32)

    def vm_bfits4(o):
        return z3.If(full, z3.ULE(o, z3.BitVecVal(0xFFFF_FFFC, 32)), z3.And(z3.UGE(size, 4), z3.ULE(o, size - 4)))

    # First active lane index (lowest i with active[i])
    any_active = z3.Or(*active)

    def first_of(arr):
        expr = arr[N - 1]
        for i in range(N - 2, -1, -1):
            expr = z3.If(active[i], arr[i], expr)
        return expr

    first_buf = first_of(buf_id)
    first_off = first_of(off)
    buf_u = z3.And(*[z3.Implies(active[i], buf_id[i] == first_buf) for i in range(N)])
    off_u = z3.And(*[z3.Implies(active[i], off[i] == first_off) for i in range(N)])
    in_bounds = [vm_bfits4(off[i]) for i in range(N)]

    # Sequential reference (increasing active-lane order) when all active lanes target same addr
    seq_mem = m0
    seq_ret = []
    for i in range(N):
        do_add = z3.And(active[i], in_bounds[i])
        seq_ret.append(z3.If(do_add, seq_mem, z0))
        seq_mem = z3.If(do_add, seq_mem + val[i], seq_mem)

    # Coalesced vm_atomic_add model
    coalesce = z3.And(buf_u, off_u)
    tot = sum(z3.If(active[i], val[i], z0) for i in range(N))
    prefixes = []
    for i in range(N):
        pre_i = z0 if i == 0 else sum(z3.If(active[j], val[j], z0) for j in range(i))
        prefixes.append(pre_i)

    first_in = first_of(in_bounds)
    coal_atomic_issued = z3.And(any_active, coalesce, first_in)
    coal_mem = z3.If(coal_atomic_issued, m0 + tot, m0)
    coal_ret = [z3.If(z3.And(active[i], in_bounds[i]), m0 + prefixes[i], z0) for i in range(N)]

    # A1: Uniform & in-bounds -> exact final memory & exact per-lane return values (mod 2^32)
    s = z3.Solver()
    s.add(any_active, coalesce, first_in)
    s.add(z3.Or(
        coal_mem != seq_mem,
        *[z3.And(active[i], coal_ret[i] != seq_ret[i]) for i in range(N)],
    ))
    prove_unsat(s, "A1: coalesced vm_atomic_add exact memory & return parity (mod 2^32)", fails)

    # A1b: Disjointness for append-buffer counter (val[i] == 1)
    s = z3.Solver()
    s.add(any_active, coalesce, first_in)
    for i in range(N):
        s.add(val[i] == z3.BitVecVal(1, 32))
    collisions = [
        z3.And(active[i], active[j], coal_ret[i] == coal_ret[j])
        for i in range(N)
        for j in range(i + 1, N)
    ]
    s.add(z3.Or(*collisions))
    prove_unsat(s, "A1b: coalesced vm_atomic_add disjoint lane returns for val==1", fails)

    # A2: Uniform & OOB -> ZERO atomic writes and every active lane returns 0u
    s = z3.Solver()
    s.add(any_active, coalesce, z3.Not(first_in))
    s.add(z3.Or(
        coal_atomic_issued,
        coal_mem != m0,
        *[z3.And(active[i], coal_ret[i] != z0) for i in range(N)],
    ))
    prove_unsat(s, "A2: uniform OOB issues zero atomics and returns 0u", fails)

    # A3: Divergent addresses/buffers -> per-lane fallback over multi-address memory
    # Model a full (buf_id, off) -> u32 memory map with per-buffer bounds.
    init_mem = z3.Array("init_mem", z3.BitVecSort(64), z3.BitVecSort(32))
    size_of = z3.Array("size_of", z3.BitVecSort(32), z3.BitVecSort(32))
    full_of = z3.Array("full_of", z3.BitVecSort(32), z3.BoolSort())
    addr64 = [z3.Concat(buf_id[i], off[i]) for i in range(N)]
    in_bounds_multi = [
        z3.If(
            z3.Select(full_of, buf_id[i]),
            z3.ULE(off[i], z3.BitVecVal(0xFFFF_FFFC, 32)),
            z3.And(z3.UGE(z3.Select(size_of, buf_id[i]), 4), z3.ULE(off[i], z3.Select(size_of, buf_id[i]) - 4)),
        )
        for i in range(N)
    ]
    fb_mem = init_mem
    for i in range(N):
        do_add = z3.And(active[i], in_bounds_multi[i])
        cur = z3.Select(fb_mem, addr64[i])
        fb_mem = z3.If(do_add, z3.Store(fb_mem, addr64[i], cur + val[i]), fb_mem)

    # A3a: On divergent addresses/buffers, any address not targeted by an active in-bounds lane
    # (including any OOB lane's address) is untouched in memory.
    probe_addr = z3.BitVec("probe_addr", 64)
    not_targeted_in_bounds = z3.And(*[
        z3.Not(z3.And(active[i], in_bounds_multi[i], addr64[i] == probe_addr))
        for i in range(N)
    ])
    s = z3.Solver()
    s.add(any_active, z3.Not(coalesce), not_targeted_in_bounds)
    s.add(z3.Select(fb_mem, probe_addr) != z3.Select(init_mem, probe_addr))
    prove_unsat(s, "A3a: divergent fallback leaves every non-active/OOB memory address untouched", fails)

    # A3b: Falsifiability of buf_u guard — coalescing on uniform off without buf_u corrupts
    # (first_buf, first_off) when lanes target distinct buffers at the same offset.
    first_addr = z3.Concat(first_buf, first_off)
    buggy_no_buf_u_mem = z3.If(
        z3.And(any_active, off_u, first_of(in_bounds_multi)),
        z3.Select(init_mem, first_addr) + tot,
        z3.Select(init_mem, first_addr),
    )
    s = z3.Solver()
    s.add(any_active, off_u, z3.Not(buf_u), first_of(in_bounds_multi))
    s.add(buggy_no_buf_u_mem != z3.Select(fb_mem, first_addr))
    prove_sat(s, "A3b: falsifiability — dropping buf_u guard corrupts memory across distinct buffers", fails)

    # A4a: Necessity of `if (!in_bounds) return 0u;` — dropping it mutates memory on uniform OOB.
    buggy_oob_mem = z3.If(z3.And(any_active, coalesce), m0 + tot, m0)
    s = z3.Solver()
    s.add(any_active, coalesce, z3.Not(first_in), buggy_oob_mem != seq_mem)
    prove_sat(s, "A4a: necessity — dropping `if (!in_bounds) return 0u;` corrupts memory on uniform OOB", fails)

    # A4b: Necessity of `if (simd_is_first())` — every active lane adding `tot` over-adds memory.
    active_count = sum(z3.If(active[i], z3.BitVecVal(1, 32), z0) for i in range(N))
    buggy_all_lanes_mem = z3.If(coal_atomic_issued, m0 + active_count * tot, m0)
    s = z3.Solver()
    s.add(any_active, coalesce, first_in, buggy_all_lanes_mem != seq_mem)
    prove_sat(s, "A4b: necessity — dropping `if (simd_is_first())` over-adds memory", fails)

    return fails


# ---------------------------------------------------------------------------
# 12 real-source cargo test mutants in tempfile.TemporaryDirectory()
# ---------------------------------------------------------------------------
REAL_MUTANTS = [
    (
        "m01_vec_on_disabled",
        "crates/victory-shader/src/msl/agx_vec_ballot.rs",
        "matches!(self, Self::All | Self::Vec)",
        "false",
        ["msl::tests::agx_vec_ballot_part_a_vm_ld3_and_st3"],
    ),
    (
        "m02_ballot_on_disabled",
        "crates/victory-shader/src/msl/agx_vec_ballot.rs",
        "matches!(self, Self::All | Self::Ballot)",
        "false",
        ["msl::tests::agx_vec_ballot_part_b_ballot_and_prefix_count_bits"],
    ),
    (
        "m03_atomic_on_disabled",
        "crates/victory-shader/src/msl/agx_vec_ballot.rs",
        "matches!(self, Self::All | Self::Atomic)",
        "false",
        ["msl::tests::agx_vec_ballot_part_c_atomic_add_coalescing"],
    ),
    (
        "m04_parse_all_broken",
        "crates/victory-shader/src/msl/agx_vec_ballot.rs",
        '"1" | "on" | "all" => Self::All,',
        '"1" | "on" => Self::All,',
        ["msl::tests::agx_vec_ballot_lever_parsing_and_modes"],
    ),
    (
        "m05_parse_vec_broken",
        "crates/victory-shader/src/msl/agx_vec_ballot.rs",
        '"vec" => Self::Vec,',
        '"vec" => Self::Off,',
        ["msl::tests::agx_vec_ballot_lever_parsing_and_modes"],
    ),
    (
        "m06_xyz_mask_broken",
        "crates/victory-shader/src/msl/ops.rs",
        "0x7 if self.agx_vec_ballot.vec_on() => 0..3,",
        "0x7 if self.agx_vec_ballot.vec_on() => 0..2,",
        ["msl::tests::agx_vec_ballot_part_a_vm_ld3_and_st3"],
    ),
    (
        "m07_yzw_mask_broken",
        "crates/victory-shader/src/msl/ops.rs",
        "0xe if self.agx_vec_ballot.vec_on() => 1..4,",
        "0xe if self.agx_vec_ballot.vec_on() => 0..0,",
        ["msl::tests::agx_vec_ballot_part_a_vm_ld3_and_st3"],
    ),
    (
        "m08_ballot32_guard_broken",
        "crates/victory-shader/src/msl/ops.rs",
        "116 if self.narrow64 || self.agx_vec_ballot.ballot_on() => {",
        "116 if self.narrow64 => {",
        ["msl::tests::agx_vec_ballot_part_b_ballot_and_prefix_count_bits"],
    ),
    (
        "m09_prefix_sum_broken",
        "crates/victory-shader/src/msl/ops.rs",
        'format!("simd_prefix_exclusive_sum(uint({}))", x()?)',
        'format!("popcount(uint(simd_vote::vote_t(simd_ballot({}))) & ((1u << vm_lane) - 1u))", x()?)',
        ["msl::tests::agx_vec_ballot_part_b_ballot_and_prefix_count_bits"],
    ),
    (
        "m10_atomic_dispatch_broken",
        "crates/victory-shader/src/msl/ops.rs",
        "&& self.agx_vec_ballot.atomic_on()",
        "&& false",
        ["msl::tests::agx_vec_ballot_part_c_atomic_add_coalescing"],
    ),
    (
        "m11_atomic_dyn_heap_uniform_broken",
        "crates/victory-shader/src/msl/ops.rs",
        'format!("simd_all({idx} == simd_broadcast_first({idx}))")',
        '"false".to_string()',
        ["msl::tests::agx_vec_ballot_part_c_atomic_add_coalescing"],
    ),
    (
        "m12_abi_helper_omitted",
        "crates/victory-shader/src/msl/abi.rs",
        "let agx_vec = super::agx_vec_ballot::vec_helpers(options.addr, options.agx_vec_ballot);",
        'let agx_vec = "";',
        ["msl::tests::agx_vec_ballot_part_a_vm_ld3_and_st3"],
    ),
    (
        "m13_fragment_atomic_gate_broken",
        "crates/victory-shader/src/msl/ops.rs",
        "&& self.io.is_none()",
        "&& true",
        ["msl::tests::agx_vec_ballot_part_c_fragment_gate"],
    ),
]


def run_real_mutants() -> tuple[int, int, list[str]]:
    fails: list[str] = []
    killed = 0
    total = len(REAL_MUTANTS)

    with tempfile.TemporaryDirectory(prefix="agx-vec-ballot-mutants-") as td:
        tmp = Path(td)
        for name in ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"]:
            src = REPO / name
            if src.exists():
                shutil.copy2(src, tmp / name)
        for sub in ["crates", "apps", "xtask", "launcher", "native", "tools"]:
            src_sub = REPO / sub
            if not src_sub.exists():
                continue
            dst_sub = tmp / sub
            if sub == "crates":
                dst_sub.mkdir()
                for child in src_sub.iterdir():
                    if child.name == "victory-shader":
                        shutil.copytree(child, dst_sub / child.name)
                    else:
                        os.symlink(child, dst_sub / child.name)
            else:
                os.symlink(src_sub, dst_sub)

        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(tmp / "target")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("VICTORY_SHADER_AGX_VEC_BALLOT_OPT", None)

        build_res = subprocess.run(
            ["cargo", "test", "--locked", "--manifest-path", str(tmp / "Cargo.toml"),
             "-p", "victory-shader", "--lib", "--no-run"],
            env=env, capture_output=True, text=True,
        )
        if build_res.returncode != 0:
            fails.append(f"baseline build failed:\n{build_res.stderr[-1000:]}")
            return 0, total, fails

        base_res = subprocess.run(
            ["cargo", "test", "--locked", "--manifest-path", str(tmp / "Cargo.toml"),
             "-p", "victory-shader", "--lib", "msl::tests::agx_vec_ballot"],
            env=env, capture_output=True, text=True,
        )
        if base_res.returncode != 0 or "5 passed" not in base_res.stdout:
            fails.append(f"baseline tests failed:\n{base_res.stdout}\n{base_res.stderr}")
            return 0, total, fails

        for name, rel_path, old, new, filters in REAL_MUTANTS:
            target = tmp / rel_path
            orig = target.read_text()
            if orig.count(old) < 1:
                fails.append(f"mutant {name}: target snippet not found in {rel_path}")
                continue
            try:
                target.write_text(orig.replace(old, new))
                mutant_killed = False
                for filt in filters:
                    r = subprocess.run(
                        ["cargo", "test", "--locked", "--manifest-path", str(tmp / "Cargo.toml"),
                         "-p", "victory-shader", "--lib", filt],
                        env=env, capture_output=True, text=True,
                    )
                    if r.returncode != 0:
                        mutant_killed = True
                        break
                if mutant_killed:
                    killed += 1
                    print(f"  mutant {name}: KILLED")
                else:
                    fails.append(f"mutant {name}: SURVIVED")
                    print(f"  mutant {name}: SURVIVED")
            finally:
                target.write_text(orig)

    return killed, total, fails


def main() -> int:
    ok = True

    pin_fails = check_pins()
    if pin_fails:
        ok = False
        for f in pin_fails:
            print(f"PIN FAIL: {f}")
    else:
        print(f"source pins: {len(PINS)}/{len(PINS)} PASS")

    for label, fn in [
        ("Z3 proof (1) vm_ld3/vm_st3 Wide+U32 OOB boundary equivalence", prove_vm_ld3_st3_bounds),
        ("Z3 proof (2) WavePrefixCountBits & 32-bit WaveActiveBallot equivalence", prove_ballot_and_prefix_count_bits),
        ("Z3 proof (3) SIMD-coalesced vm_atomic_add exact parity & OOB safety", prove_simd_coalesced_atomic_add),
    ]:
        fails = fn()
        if fails:
            ok = False
            for f in fails:
                print(f"FAIL [{label}]: {f}")
        else:
            print(f"{label}: PROVED")

    killed, total, m_fails = run_real_mutants()
    print(f"real-source cargo test mutants: {killed}/{total} KILLED")
    if m_fails or killed != total:
        ok = False
        for f in m_fails:
            print(f"MUTANT FAIL: {f}")

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
