#!/usr/bin/env python3
"""Code-coupled Z3 formal proof + real-source cargo test mutant suite for W12-284
(`VICTORY_SHADER_AGX_SPILL_UNIFORM`: AGX Rank #1 spill coloring & hot-slot promotion +
Rank #2 uniform-base `UReg64` bounds).

Z3 proofs (non-tautological):
  1. Interference-graph coloring & bit-exact memory equivalence:
     - Computes symbolic backwards liveness across a 4-step trace with arbitrary stores/loads
       across mixed `i32`/`f32` slots, builds the conflict relation from live-at-store edges,
       and proves that simulating the colored shared memory produces the exact same 32-bit
       value on every defined load as uncolored per-slot memory.
     - Witness check: dropping cross-type conflicts yields a concrete clobber counterexample.
  2. Uniform-base `vm_crow` & BV32/BV64 constant-row folding:
     - `vm_crow` (Wide BV64 & U32 BV32): `off < lim ? *(b.p + off) : 0` is bit-exact with
       `vm_cld4` for all aligned CBV sizes (`size & 12 == 0` or root/full), all 32-bit rows,
       and never dereferences `b.p` on null views (`size == 0`) or U32 wraparound (`off > 0xfffffff0`).
     - Constant-row folding: Wide `u64::from(r.wrapping_mul(16))` matches `ulong(uint(r * 16))`
       and U32 `r < (1<<28) ? r*16 : 0xffffffff` matches `vm_off_mad(r, 16, 0)` for all BV32 `r`.
     - Witness check: swapping Wide wrap vs U32 saturate yields concrete counterexamples (`r = 1<<28`).

Real-source mutants:
  - Copies the workspace manifest + `crates/victory-shader` into `tempfile.TemporaryDirectory()`
    (NEVER mutating repo files!), applies 14 targeted real-source mutants across
    `wave_spills.rs`, `wave_schedule.rs`, `agx_uniform.rs`, `ops.rs`, and `emit/mod.rs`,
    and verifies ALL 14 are killed by `cargo test`!

Run:
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/agx_spill_uniform/check.py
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
WAVE_SPILLS_RS = REPO / "crates/victory-shader/src/emit/bitcode/wave_spills.rs"
WAVE_SCHEDULE_RS = REPO / "crates/victory-shader/src/emit/bitcode/wave_schedule.rs"
AGX_UNIFORM_RS = REPO / "crates/victory-shader/src/msl/agx_uniform.rs"
ABI_RS = REPO / "crates/victory-shader/src/msl/abi.rs"
OPS_RS = REPO / "crates/victory-shader/src/msl/ops.rs"
EMIT_MOD_RS = REPO / "crates/victory-shader/src/emit/mod.rs"


# ---------------------------------------------------------------------------------------------
# Part 1: Source pins (couple proofs directly to real Rust sources)
# ---------------------------------------------------------------------------------------------

PINS = [
    (WAVE_SPILLS_RS, "enum ColorClass"),
    (WAVE_SPILLS_RS, "let mut seen = FxHashSet::default();"),
    (WAVE_SPILLS_RS, "loop_blocks.extend(seen);"),
    (WAVE_SPILLS_RS, "if classes[i] == classes[j] && conflicts[i].insert(j)"),
    (WAVE_SPILLS_RS, "let cast_id = self.append_inst(Inst {"),
    (WAVE_SPILLS_RS, "let load_id = self.append_inst(Inst {"),
    (WAVE_SPILLS_RS, "let w = if loop_blocks.contains(&b) { 4u64 } else { 1u64 };"),
    (WAVE_SPILLS_RS, "for &k in &ranked[max..]"),
    (WAVE_SCHEDULE_RS, "let agx_spill = crate::emit::agx_spill_uniform().spill();"),
    (AGX_UNIFORM_RS, "return off < (b.size & ~15ul) ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);"),
    (AGX_UNIFORM_RS, "uint lim = b.full ? 0xfffffff1u : (b.size & ~15u);"),
    (AGX_UNIFORM_RS, "return off < lim ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);"),
    (ABI_RS, "const BUFFERS_WIDE: &str = prelude_buffers_wide!();"),
    (ABI_RS, "const BUFFERS_U32: &str = prelude_buffers_u32!();"),
    (OPS_RS, "if r < (1 << 28)"),
    (OPS_RS, 'format!("{}ul", u64::from(r.wrapping_mul(16)))'),
    (EMIT_MOD_RS, 'Some("1" | "on" | "all") => Self::All,'),
    (EMIT_MOD_RS, 'Some("spill") => Self::Spill,'),
    (EMIT_MOD_RS, 'Some("uniform") => Self::Uniform,'),
]


def check_pins() -> list[str]:
    fails = []
    for path, needle in PINS:
        text = path.read_text()
        if needle not in text:
            fails.append(f"missing pin in {path.relative_to(REPO)}: {needle!r}")
    # Assert zero ternary pointer selects in agx_uniform.rs code (excluding //! doc comments)
    agx_code = "\n".join(
        line for line in AGX_UNIFORM_RS.read_text().splitlines()
        if not line.lstrip().startswith("//!")
    )
    for forbidden in ["? b.p + off :", "vm_row_zero", "vm_zero_u4", "? q + 4"]:
        if forbidden in agx_code:
            fails.append(f"forbidden ternary pointer select in agx_uniform.rs: {forbidden!r}")
    return fails


# ---------------------------------------------------------------------------------------------
# Part 2: Non-tautological Z3 Proofs
# ---------------------------------------------------------------------------------------------

def prove_coloring_memory_equivalence() -> list[str]:
    """Z3 proof (i): Symbolic liveness + conflict-graph coloring preserves bit-exact memory
    semantics across mixed i32/f32 slots; dropping cross-type conflicts is falsifiable."""
    fails = []

    # 3 logical slots (arbitrary i32/f32 types), 4 execution steps.
    # Each step either stores a symbolic BV32 to one slot or loads from one slot.
    n_slots = 3
    n_steps = 4
    is_f32 = [z3.Bool(f"is_f32_{i}") for i in range(n_slots)]
    is_store = [z3.Bool(f"is_store_{t}") for t in range(n_steps)]
    slot_at = [z3.Int(f"slot_{t}") for t in range(n_steps)]
    val_at = [z3.BitVec(f"val_{t}", 32) for t in range(n_steps)]
    color = [z3.Int(f"color_{i}") for i in range(n_slots)]

    # Backwards liveness: live_before[t][s] = (load s at t) || (live_after[t][s] && !(store s at t))
    live_after = [[z3.BoolVal(False) for _ in range(n_slots)] for _ in range(n_steps)]
    live_before = [[z3.BoolVal(False) for _ in range(n_slots)] for _ in range(n_steps)]
    for t in reversed(range(n_steps)):
        for s in range(n_slots):
            live_after[t][s] = live_before[t + 1][s] if t + 1 < n_steps else z3.BoolVal(False)
            is_st = z3.And(is_store[t], slot_at[t] == s)
            is_ld = z3.And(z3.Not(is_store[t]), slot_at[t] == s)
            live_before[t][s] = z3.Or(is_ld, z3.And(live_after[t][s], z3.Not(is_st)))

    # Conflict relation constructed by wave_spills.rs:
    # At every store to slot i, for every j live after the store (j != i), add conflict(i, j).
    def conflict(i: int, j: int, cross_type: bool) -> z3.BoolRef:
        same_cls = z3.BoolVal(True) if cross_type else (is_f32[i] == is_f32[j])
        edges = []
        for t in range(n_steps):
            edges.append(z3.And(is_store[t], slot_at[t] == i, live_after[t][j]))
            edges.append(z3.And(is_store[t], slot_at[t] == j, live_after[t][i]))
        return z3.And(same_cls, z3.Or(*edges))

    # Forward simulation of uncolored per-slot memory vs colored shared memory (BV32 bitcast).
    orig_mem = [z3.BitVecVal(0, 32) for _ in range(n_slots)]
    orig_init = [z3.BoolVal(False) for _ in range(n_slots)]
    col_mem = z3.Array("col_mem_0", z3.IntSort(), z3.BitVecSort(32))

    mismatch_terms = []
    for t in range(n_steps):
        # On a load of slot s that was previously initialized, compare orig_mem[s] vs col_mem[color[s]].
        for s in range(n_slots):
            ld_s = z3.And(z3.Not(is_store[t]), slot_at[t] == s, orig_init[s])
            mismatch_terms.append(z3.And(ld_s, z3.Select(col_mem, color[s]) != orig_mem[s]))
        # Update memories on store
        next_orig_mem = []
        next_orig_init = []
        for s in range(n_slots):
            st_s = z3.And(is_store[t], slot_at[t] == s)
            next_orig_mem.append(z3.If(st_s, val_at[t], orig_mem[s]))
            next_orig_init.append(z3.Or(orig_init[s], st_s))
        orig_mem = next_orig_mem
        orig_init = next_orig_init
        # Colored store writes to color[slot_at[t]]
        c_target = z3.If(slot_at[t] == 0, color[0], z3.If(slot_at[t] == 1, color[1], color[2]))
        col_mem = z3.If(is_store[t], z3.Store(col_mem, c_target, val_at[t]), col_mem)

    base_constraints = (
        [z3.And(0 <= slot_at[t], slot_at[t] < n_slots) for t in range(n_steps)]
        + [z3.And(0 <= color[i], color[i] < n_slots) for i in range(n_slots)]
    )

    # (1a) With ColorClass::Bits32 (cross_type=True): NO defined load can ever observe a wrong bit pattern.
    s_ok = z3.Solver()
    s_ok.add(*base_constraints)
    for i in range(n_slots):
        for j in range(i + 1, n_slots):
            s_ok.add(z3.Implies(conflict(i, j, cross_type=True), color[i] != color[j]))
    s_ok.add(z3.Or(*mismatch_terms))
    if s_ok.check() != z3.unsat:
        fails.append(f"coloring memory equivalence failed: {s_ok.model()}")

    # (1b) Negative witness: dropping cross-type conflict check (cross_type=False) ALLOWS clobbering!
    s_bad = z3.Solver()
    s_bad.add(*base_constraints)
    for i in range(n_slots):
        for j in range(i + 1, n_slots):
            s_bad.add(z3.Implies(conflict(i, j, cross_type=False), color[i] != color[j]))
    s_bad.add(z3.Or(*mismatch_terms))
    if s_bad.check() != z3.sat:
        fails.append("negative witness failed: dropping cross-type conflicts should be falsifiable")

    return fails


def prove_uniform_base_bounds_and_row_fold() -> list[str]:
    """Z3 proof (ii): Uniform-base `vm_crow` and BV32/BV64 constant-row folding are bit-exact,
    and wrap/saturate confusion is falsifiable."""
    fails = []

    row32 = z3.BitVec("row32", 32)

    # --- (2a) Constant-row folding: Wide (BV64 wrap) vs U32 (BV32 saturate) ---
    # Wide dynamic path: `uint vm_o = row * 16u; ulong(vm_o)` -> ZeroExt(32, row32 * 16)
    wide_dyn = z3.ZeroExt(32, row32 * z3.BitVecVal(16, 32))
    # Wide folded path: `u64::from(r.wrapping_mul(16))`
    wide_fold = z3.ZeroExt(32, row32 * z3.BitVecVal(16, 32))
    # U32 dynamic path: `vm_off_mad(row, 16u, 0u)` = mulhi(row, 16) != 0 ? 0xffffffff : vm_off_add(row * 16, 0)
    prod64 = z3.ZeroExt(32, row32) * z3.BitVecVal(16, 64)
    mulhi = z3.Extract(63, 32, prod64)
    u32_mul_lo = row32 * z3.BitVecVal(16, 32)
    u32_add_0 = u32_mul_lo + z3.BitVecVal(0, 32)
    u32_off_add = z3.If(z3.ULT(u32_add_0, u32_mul_lo), z3.BitVecVal(0xFFFF_FFFF, 32), u32_add_0)
    u32_dyn = z3.If(mulhi != 0, z3.BitVecVal(0xFFFF_FFFF, 32), u32_off_add)
    # U32 folded path: `r < (1 << 28) ? r * 16 : 0xffffffff`
    u32_fold = z3.If(z3.ULT(row32, z3.BitVecVal(1 << 28, 32)), u32_mul_lo, z3.BitVecVal(0xFFFF_FFFF, 32))

    s_fold = z3.Solver()
    s_fold.add(z3.Or(wide_dyn != wide_fold, u32_dyn != u32_fold))
    if s_fold.check() != z3.unsat:
        fails.append(f"constant CBV row fold mismatch: {s_fold.model()}")

    # Negative witness: using wrapping in U32 mode fails at r = 1 << 28
    s_fold_bad = z3.Solver()
    s_fold_bad.add(u32_dyn != u32_mul_lo)
    if s_fold_bad.check() != z3.sat:
        fails.append("negative witness failed: U32 wrap vs saturate must disagree for r >= 2^28")

    # --- (2b) vm_crow Wide (64-bit) equivalence with vm_cld4 ---
    size64 = z3.BitVec("size64", 64)
    off64 = z3.BitVec("off64", 64)
    mem64 = z3.Array("mem64", z3.BitVecSort(64), z3.BitVecSort(32))

    lim64 = size64 & ~z3.BitVecVal(15, 64)
    in_bounds64 = z3.ULT(off64, lim64)
    crow64 = [z3.If(in_bounds64, z3.Select(mem64, off64 + 4 * k), z3.BitVecVal(0, 32)) for k in range(4)]

    def fits64(sz, o, n):
        return z3.And(z3.UGE(sz, z3.BitVecVal(n, 64)), z3.ULE(o, sz - z3.BitVecVal(n, 64)))

    valid_cbv64 = z3.Or(
        size64 == z3.BitVecVal((1 << 64) - 1, 64),  # root CBV (~0ul)
        z3.And(z3.ULT(size64, z3.BitVecVal(1 << 32, 64)), (size64 & z3.BitVecVal(12, 64)) == 0),
    )
    ref_cld4_64 = [
        z3.If(fits64(size64, off64, 4 * (k + 1)), z3.Select(mem64, off64 + 4 * k), z3.BitVecVal(0, 32))
        for k in range(4)
    ]

    s64 = z3.Solver()
    s64.add(valid_cbv64, off64 == wide_fold)
    s64.add(z3.Or(*[crow64[k] != ref_cld4_64[k] for k in range(4)]))
    if s64.check() != z3.unsat:
        fails.append(f"vm_crow Wide equivalence failed: {s64.model()}")

    s_null64 = z3.Solver()
    s_null64.add(size64 == 0, in_bounds64)
    if s_null64.check() != z3.unsat:
        fails.append(f"vm_crow Wide null view dereferenced: {s_null64.model()}")

    # --- (2c) vm_crow U32 (32-bit) equivalence with vm_cld4 ---
    size32 = z3.BitVec("size32", 32)
    off32 = z3.BitVec("off32", 32)
    full = z3.Bool("full")
    mem32 = z3.Array("mem32", z3.BitVecSort(32), z3.BitVecSort(32))

    lim32 = z3.If(full, z3.BitVecVal(0xFFFF_FFF1, 32), size32 & ~z3.BitVecVal(15, 32))
    in_bounds32 = z3.ULT(off32, lim32)
    crow32 = [z3.If(in_bounds32, z3.Select(mem32, off32 + 4 * k), z3.BitVecVal(0, 32)) for k in range(4)]

    def bfits32(fl, sz, o, n):
        return z3.If(
            fl,
            z3.ULE(o, z3.BitVecVal(0xFFFF_FFFF - (n - 1), 32)),
            z3.And(z3.UGE(sz, z3.BitVecVal(n, 32)), z3.ULE(o, sz - z3.BitVecVal(n, 32))),
        )

    valid_cbv32 = z3.Or(full, (size32 & z3.BitVecVal(12, 32)) == 0)
    ref_cld4_32 = [
        z3.If(bfits32(full, size32, off32, 4 * (k + 1)), z3.Select(mem32, off32 + 4 * k), z3.BitVecVal(0, 32))
        for k in range(4)
    ]

    s32 = z3.Solver()
    s32.add(valid_cbv32, off32 == u32_fold)
    s32.add(z3.Or(*[crow32[k] != ref_cld4_32[k] for k in range(4)]))
    if s32.check() != z3.unsat:
        fails.append(f"vm_crow U32 equivalence failed: {s32.model()}")

    s_null32 = z3.Solver()
    s_null32.add(z3.Not(full), size32 == 0, in_bounds32)
    if s_null32.check() != z3.unsat:
        fails.append(f"vm_crow U32 null view dereferenced: {s_null32.model()}")

    s_wrap32 = z3.Solver()
    s_wrap32.add(z3.UGT(off32, z3.BitVecVal(0xFFFF_FFF0, 32)), in_bounds32)
    if s_wrap32.check() != z3.unsat:
        fails.append(f"vm_crow U32 wraparound dereferenced: {s_wrap32.model()}")

    return fails


# ---------------------------------------------------------------------------------------------
# Part 3: 14 Real-Source `cargo test` Mutants (isolated tempfile.TemporaryDirectory, NEVER mutating repo!)
# ---------------------------------------------------------------------------------------------

BASELINE_FILTERS = [
    "wave_spills",
    "wave_schedule_forwards_agx_spill",
    "u32_addressing_prints_no_wide_offsets",
    "agx_uniform_const_row_fold_corners",
    "agx_spill_uniform_modes_and_keys",
]

REAL_MUTANTS = [
    (
        "m01_disable_bits32_unification",
        "crates/victory-shader/src/emit/bitcode/wave_spills.rs",
        "ColorClass::Bits32\n                } else {",
        "ColorClass::Exact(ty)\n                } else {",
        ["wave_spills"],
    ),
    (
        "m02_drop_cross_type_conflict_check",
        "crates/victory-shader/src/emit/bitcode/wave_spills.rs",
        "if classes[i] == classes[j] && conflicts[i].insert(j)",
        "if types[i] == types[j] && conflicts[i].insert(j)",
        ["wave_spills"],
    ),
    (
        "m03_store_without_bitcast",
        "crates/victory-shader/src/emit/bitcode/wave_spills.rs",
        "self.insts[id as usize].op = Op::Store(rep, V::Inst(cast_id));",
        "self.insts[id as usize].op = Op::Store(rep, val);",
        ["wave_spills"],
    ),
    (
        "m04_load_wrong_type_no_bitcast",
        "crates/victory-shader/src/emit/bitcode/wave_spills.rs",
        "self.insts[id as usize].op =\n                                    Op::Cast(Cast::Bitcast, V::Inst(load_id));",
        "self.insts[id as usize].op = Op::Load(rep);",
        ["wave_spills"],
    ),
    (
        "m05_loop_weight_4_to_1",
        "crates/victory-shader/src/emit/bitcode/wave_spills.rs",
        "let w = if loop_blocks.contains(&b) { 4u64 } else { 1u64 };",
        "let w = if loop_blocks.contains(&b) { 1u64 } else { 1u64 };",
        ["wave_spills"],
    ),
    (
        "m06_nested_loop_shared_seen_bug",
        "crates/victory-shader/src/emit/bitcode/wave_spills.rs",
        "let mut seen = FxHashSet::default();\n        seen.insert(header);\n        if seen.insert(latch) {",
        "let seen = &mut loop_blocks;\n        seen.insert(header);\n        if seen.insert(latch) {",
        ["wave_spills"],
    ),
    (
        "m07_drop_hot_slot_promotion_cliff",
        "crates/victory-shader/src/emit/bitcode/wave_spills.rs",
        "for &k in &ranked[max..] {",
        "for &k in &ranked[0..] {",
        ["wave_spills"],
    ),
    (
        "m08_promote_coldest_instead_of_hottest",
        "crates/victory-shader/src/emit/bitcode/wave_spills.rs",
        "(std::cmp::Reverse(score[k]), live_blocks[k], all_reps[k])",
        "(score[k], live_blocks[k], all_reps[k])",
        ["wave_spills"],
    ),
    (
        "m09_wave_schedule_drops_agx_spill",
        "crates/victory-shader/src/emit/bitcode/wave_schedule.rs",
        "let agx_spill = crate::emit::agx_spill_uniform().spill();",
        "let agx_spill = false;",
        ["wave_schedule_forwards_agx_spill"],
    ),
    (
        "m10_reintroduce_vm_row_zero_in_agx_uniform",
        "crates/victory-shader/src/msl/agx_uniform.rs",
        "return off < (b.size & ~15ul) ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);",
        "constant uint4 vm_row_zero = uint4(0u); return uint4(*(constant packed_uint4*)(off < (b.size & ~15ul) ? b.p + off : (constant uchar*)&vm_row_zero));",
        ["u32_addressing_prints_no_wide_offsets"],
    ),
    (
        "m11_u32_row_fold_wrap_instead_of_saturate",
        "crates/victory-shader/src/msl/ops.rs",
        'if r < (1 << 28) {\n                        format!("{}u", r * 16)\n                    } else {\n                        "0xffffffffu".to_string()\n                    }',
        'format!("{}u", r.wrapping_mul(16))',
        ["agx_uniform_const_row_fold_corners"],
    ),
    (
        "m12_wide_row_fold_saturate_instead_of_wrap",
        "crates/victory-shader/src/msl/ops.rs",
        'format!("{}ul", u64::from(r.wrapping_mul(16)))',
        'if r < (1 << 28) { format!("{}ul", u64::from(r * 16)) } else { "4294967295ul".to_string() }',
        ["agx_uniform_const_row_fold_corners"],
    ),
    (
        "m13_parse_spill_as_off",
        "crates/victory-shader/src/emit/mod.rs",
        'Some("spill") => Self::Spill,',
        'Some("spill") => Self::Off,',
        ["agx_spill_uniform_modes_and_keys"],
    ),
    (
        "m14_parse_uniform_as_all",
        "crates/victory-shader/src/emit/mod.rs",
        'Some("uniform") => Self::Uniform,',
        'Some("uniform") => Self::All,',
        ["agx_spill_uniform_modes_and_keys"],
    ),
]


def run_real_mutants() -> tuple[int, int, list[str]]:
    """Copy workspace manifest + victory-shader crate into a TemporaryDirectory and kill all mutants."""
    fails = []
    killed = 0
    total = len(REAL_MUTANTS)

    with tempfile.TemporaryDirectory(prefix="agx-spill-uniform-mutants-", dir="/work/tmp") as td:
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
        env.pop("VICTORY_SHADER_AGX_SPILL_UNIFORM", None)

        build_res = subprocess.run(
            ["cargo", "test", "--locked", "--manifest-path", str(tmp / "Cargo.toml"),
             "-p", "victory-shader", "--lib", "--no-run"],
            env=env, capture_output=True, text=True,
        )
        if build_res.returncode != 0:
            fails.append(f"baseline build failed:\n{build_res.stderr[-1000:]}")
            return 0, total, fails

        for filt in BASELINE_FILTERS:
            r = subprocess.run(
                ["cargo", "test", "--locked", "--manifest-path", str(tmp / "Cargo.toml"),
                 "-p", "victory-shader", "--lib", filt],
                env=env, capture_output=True, text=True,
            )
            if r.returncode != 0 or "0 passed" in r.stdout:
                fails.append(f"baseline test {filt!r} failed:\n{r.stdout}\n{r.stderr}")
                return 0, total, fails

        for name, rel_path, old, new, filters in REAL_MUTANTS:
            target = tmp / rel_path
            orig = target.read_text()
            if orig.count(old) != 1:
                fails.append(f"mutant {name}: target snippet count={orig.count(old)} in {rel_path}")
                continue
            try:
                target.write_text(orig.replace(old, new, 1))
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
        ("Z3 proof (i) symbolic liveness + i32/f32 coloring memory equivalence", prove_coloring_memory_equivalence),
        ("Z3 proof (ii) uniform-base vm_crow & BV32/BV64 constant-row folding", prove_uniform_base_bounds_and_row_fold),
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
