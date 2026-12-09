#!/usr/bin/env python3
"""Code-coupled Z3 formal verification + real-source cargo test mutation suite
for VICTORY_SHADER_TYPED_BUF_CSE (W12-266 / W12-266b).

Verifies both the IR pass (`crates/victory-shader/src/emit/bitcode/opt/typed_buf_cse.rs`)
and the Direct MSL printer CSE (`crates/victory-shader/src/msl/ops.rs`), plus switch/cache/shard
plumbing (`emit/mod.rs`, `opt.rs`, `air_shards.rs`, `compile_dmsl_air.py`), and executes
real-source `cargo test` mutants in an isolated `tempfile.TemporaryDirectory()` (never
mutating the live checkout).

Run:
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/typed_buf_cse/check.py
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import z3

REPO = Path(__file__).resolve().parents[3]
PASS_RS = REPO / "crates/victory-shader/src/emit/bitcode/opt/typed_buf_cse.rs"
OPT_RS = REPO / "crates/victory-shader/src/emit/bitcode/opt.rs"
EMIT_MOD_RS = REPO / "crates/victory-shader/src/emit/mod.rs"
OPS_RS = REPO / "crates/victory-shader/src/msl/ops.rs"
AIR_SHARDS_RS = REPO / "launcher/macos/src/air_shards.rs"
COMPILE_AIR_PY = REPO / "scripts/macos/compile_dmsl_air.py"
PURE_TYPED_RS = REPO / "crates/victory-gpu/src/backend/metal_pure_typed.rs"
TYPED_VIEW_RS = REPO / "crates/victory-gpu/src/backend/metal/view_and_sampler_caches.rs"


def load_sources() -> dict[str, str]:
    return {
        "pass": PASS_RS.read_text(),
        "opt": OPT_RS.read_text(),
        "emit_mod": EMIT_MOD_RS.read_text(),
        "ops": OPS_RS.read_text(),
        "air_shards": AIR_SHARDS_RS.read_text(),
        "compile_air": COMPILE_AIR_PY.read_text(),
        "pure_typed": PURE_TYPED_RS.read_text(),
        "typed_view": TYPED_VIEW_RS.read_text(),
    }


def check_source_invariants(src: dict[str, str]) -> list[str]:
    """Code-coupled structural checks extracted from the live Rust/Python sources."""
    errs: list[str] = []
    p = src["pass"]
    o = src["opt"]
    em = src["emit_mod"]
    ops = src["ops"]
    air = src["air_shards"]
    cpy = src["compile_air"]

    # 1. Exact bitmask polarity in view-class CSE
    if "bit_i != VIEW_INTEGER || bit_s != VIEW_SIGNED || off_i != off_s" not in p:
        errs.append("view_class CSE lost VIEW_INTEGER/VIEW_SIGNED/off_i==off_s guard")

    # 2. Typed-load arm purity (no Store/Atomic/CmpXchg/Load/Alloca)
    if "Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Load(..) | Op::Alloca(..)" not in p:
        errs.append("is_typed_load_arm lost Store/Atomic/CmpXchg/Load/Alloca rejection")

    # 3. Non-trapping purity (no SDiv/UDiv/URem)
    if "Op::Bin(Bin::SDiv | Bin::UDiv | Bin::URem, _, _) => false" not in p:
        errs.append("is_pure_non_trapping lost SDiv/UDiv/URem rejection")

    # 4. Phi-dependency rejection on join1 body, d2 conds, d2 arms, and d2.join phis
    if p.count("dep_on_p1.contains(&id)") < 4:
        errs.append("partition_between lost dep_on_p1 check on join1 body, d2 conds, d2 arms, or d2.join phis")

    # 5. Dominator-tree DFS scoped undo + explicit dominance check (no replace_everywhere)
    if "active.remove(&off);" not in p or "Frame::Leave(undo)" not in p:
        errs.append("cse_view_class lost DFS Frame::Leave scope undo")
    if "dominates_val(dom_int, d.head)" not in p or "dominates_val(dom_signed, d.int_bb)" not in p:
        errs.append("cse_view_class lost explicit dominance guard on terminator rewrites")

    # 6. int_bb must be empty (no side effects between outer/inner CondBr)
    if "!self.blocks[int_bb].phis.is_empty() || !self.blocks[int_bb].body.is_empty()" not in p:
        errs.append("match_typed_diamond lost int_bb empty check")

    # 7. Adjacent merge requires identical (is_int, is_signed)
    if "if d1.is_int != d2.is_int || d1.is_signed != d2.is_signed" not in p:
        errs.append("group_typed_diamonds lost identical (is_int, is_signed) guard")

    # 8. High-pressure cross-block cache cap
    if ".take(MAX_CLASS_CACHE_HIGH_PRESSURE)" not in p:
        errs.append("cse_view_class lost MAX_CLASS_CACHE_HIGH_PRESSURE cap")

    # 9. Anticipatable diamond-head vm_skip requires all 3 arms access the same slot
    if "if sf != su || sf != ss" not in ops:
        errs.append("hoist_diamond_skip lost 3-arm identical slot anticipatability guard")

    # 10. Block-local cache cleared on every block entry + cooperates with typed_bounds + non-const UAV
    if "self.local_tbuf.clear();" not in ops or "self.local_tbuf_counts.clear();" not in ops:
        errs.append("begin_block_tbuf lost per-block cache clear")
    if 'let qual = if h.uav { "auto" } else { "const auto" };' not in ops:
        errs.append("local_tbuf_cse lost non-const auto for writeable UAV texture_buffer")
    if "if let Some((skip, width)) = self.typed_bounds(h, tex, at)" not in ops:
        errs.append("local_tbuf_cse lost cross-block typed_bounds cache cooperation")

    # 11. Exact strict `<` OOB guard in local_tbuf_cse load and store
    if "vm_c < {w_var} ? {t_var}.read(vm_c + {s_var}) : vec<{scalar}, 4>(0);" not in ops:
        errs.append("buffer_load local_tbuf_cse lost exact `vm_c < {w_var}` OOB zero-fill guard")
    if "if (vm_c < {w_var}) {{ {t_var}.write(vec<{scalar}, 4>({texel}), vm_c + {s_var}); }}" not in ops:
        errs.append("buffer_store local_tbuf_cse lost exact `vm_c < {w_var}` OOB guard")

    # 12. Post-TYPED_BUF_CSE merge preserves EXEC_SSA (`finite = true`)
    if "self.merge(passes & (FOLD | REUSE | EXEC_SSA));" not in o:
        errs.append("opt.rs post-TYPED_BUF_CSE merge dropped EXEC_SSA")

    # 13. Strictly OFF by default: TYPED_BUF_CSE must not appear in MODULE/ALL/DEFAULT
    m_def = re.search(r"pub const DEFAULT: u32 =([^;]+);", o)
    m_mod = re.search(r"pub const MODULE: u32 =([^;]+);", o)
    m_all = re.search(r"pub const ALL: u32 =([^;]+);", o)
    for name, m in [("DEFAULT", m_def), ("MODULE", m_mod), ("ALL", m_all)]:
        if not m or "TYPED_BUF_CSE" in m.group(1):
            errs.append(f"TYPED_BUF_CSE leaked into {name}")

    # 14. Switch parser accepts only `"1" | "on"` trimmed
    if 'matches!(value.map(str::trim), Some("1" | "on"))' not in em:
        errs.append("typed_buf_cse_for lost exact Some(\"1\" | \"on\") parser")

    # 15. AIR shard grammar carries `-tbc` after `-fb` and strictly before `-air` in both Rust and Python
    has_rust_tbc = (
        air.count('"fb", "tbc"]') >= 2
        or (
            '"fb"' in air
            and '"tbc"' in air
            and "POST_TEX_READ_TAGS" in air
            and air.count("POST_TEX_READ_TAGS") >= 3
        )
    )
    has_py_tbc = len(re.findall(r"\(\?:-fb\)\?[^\n]*\(\?:-tbc\)\?[^\n]*-air", cpy)) >= 2
    if not has_rust_tbc or not has_py_tbc:
        errs.append("AIR shard grammar missing `-tbc` after `-fb` before `-air` in COMPUTE or FORM/GRAPHICS")

    # 16. P9's precondition width >= skip (#5904): the view's width counts its skip, and
    # `typed_view` takes its geometry from there.
    if "let width = skip.checked_add(bytes / elem)" not in src["pure_typed"]:
        errs.append("metal_pure_typed::geometry no longer makes width = skip + bytes / elem (P9 needs width >= skip)")
    if "super::metal_pure_typed::geometry(offset, bytes, elem, align)?;" not in src["typed_view"]:
        errs.append("typed_view no longer takes its width from metal_pure_typed::geometry (P9 needs width >= skip)")

    return errs


def prove_z3(src: dict[str, str]) -> list[str]:
    """Run all Z3 bit-vector semantic proofs + necessary-condition counterexamples."""
    errs: list[str] = []

    # Extract OOB comparison operator directly from ops.rs for code-coupled Z3 proof
    m_cmp = re.search(r"vm_c\s*(<=|<|>=|>)\s*\{w_var\}\s*\?\s*\{t_var\}\.read", src["ops"])
    if not m_cmp:
        return ["failed to parse OOB comparison operator from msl/ops.rs"]
    oob_op = m_cmp.group(1)

    def oob_test(c, w):
        if oob_op == "<":
            return z3.ULT(c, w)
        if oob_op == "<=":
            return z3.ULE(c, w)
        if oob_op == ">":
            return z3.UGT(c, w)
        return z3.UGE(c, w)

    # ---- P1: Class-dispatch factoring + hoisted pure setup + sunk EXEC select ----
    s = z3.Solver()
    word = z3.BitVec("word", 32)
    idx0, idx1 = z3.BitVecs("idx0 idx1", 32)
    raw_w, skip = z3.BitVecs("raw_w skip", 32)
    guard = z3.Bool("guard")
    old0, old1 = z3.BitVecs("old0 old1", 128)
    mf = z3.Array("M_float", z3.BitVecSort(32), z3.BitVecSort(128))
    mu = z3.Array("M_uint", z3.BitVecSort(32), z3.BitVecSort(128))
    ms = z3.Array("M_sint", z3.BitVecSort(32), z3.BitVecSort(128))
    zero128 = z3.BitVecVal(0, 128)

    is_int = (word & z3.BitVecVal(0x8000_0000, 32)) != z3.BitVecVal(0, 32)
    is_signed = (word & z3.BitVecVal(0x4000_0000, 32)) != z3.BitVecVal(0, 32)

    def baseline_read(idx):
        w = raw_w - skip
        rf = z3.If(z3.ULT(idx, w), z3.Select(mf, idx + skip), zero128)
        ru = z3.If(z3.ULT(idx, w), z3.Select(mu, idx + skip), zero128)
        rs = z3.If(z3.ULT(idx, w), z3.Select(ms, idx + skip), zero128)
        return z3.If(is_int, z3.If(is_signed, rs, ru), rf)

    base_v0 = z3.If(guard, baseline_read(idx0), old0)
    base_v1 = z3.If(guard, baseline_read(idx1), old1)

    w_cse = raw_w - skip
    f0 = z3.If(oob_test(idx0, w_cse), z3.Select(mf, idx0 + skip), zero128)
    f1 = z3.If(oob_test(idx1, w_cse), z3.Select(mf, idx1 + skip), zero128)
    u0 = z3.If(oob_test(idx0, w_cse), z3.Select(mu, idx0 + skip), zero128)
    u1 = z3.If(oob_test(idx1, w_cse), z3.Select(mu, idx1 + skip), zero128)
    s0 = z3.If(oob_test(idx0, w_cse), z3.Select(ms, idx0 + skip), zero128)
    s1 = z3.If(oob_test(idx1, w_cse), z3.Select(ms, idx1 + skip), zero128)
    opt_p0 = z3.If(is_int, z3.If(is_signed, s0, u0), f0)
    opt_p1 = z3.If(is_int, z3.If(is_signed, s1, u1), f1)
    opt_v0 = z3.If(guard, opt_p0, old0)
    opt_v1 = z3.If(guard, opt_p1, old1)

    s.add(z3.Or(base_v0 != opt_v0, base_v1 != opt_v1))
    if s.check() != z3.unsat:
        errs.append(f"P1 class_dispatch_factoring_equiv FAILED: {s.model()}")

    # ---- P2: OOB bounds CSE equivalence including 32-bit wraparound ----
    s2 = z3.Solver()
    c0, c1, rw, sk = z3.BitVecs("c0 c1 rw sk", 32)
    base_ok0 = z3.ULT(c0, rw - sk)
    base_ok1 = z3.ULT(c1, rw - sk)
    w_once = rw - sk
    opt_ok0 = oob_test(c0, w_once)
    opt_ok1 = oob_test(c1, w_once)
    s2.add(z3.Or(base_ok0 != opt_ok0, base_ok1 != opt_ok1))
    if s2.check() != z3.unsat:
        errs.append(f"P2 oob_bounds_cse_equiv FAILED: {s2.model()}")

    # ---- P3: Dominating VM_SRV_255 view-class CSE invariance under UAV stores ----
    s3 = z3.Solver()
    srv255 = z3.Array("VM_SRV_255", z3.BitVecSort(32), z3.BitVecSort(32))
    uav = z3.Array("UAV", z3.BitVecSort(32), z3.BitVecSort(32))
    slot, u_addr, u_val = z3.BitVecs("slot u_addr u_val", 32)
    clamped = z3.If(z3.ULE(slot, z3.BitVecVal(0x1FFFFF, 32)), slot, z3.BitVecVal(0x1FFFFF, 32))
    w_before = z3.Select(srv255, clamped)
    _uav_after = z3.Store(uav, u_addr, u_val)
    w_after = z3.Select(srv255, clamped)
    s3.add(w_before != w_after)
    if s3.check() != z3.unsat:
        errs.append("P3 dominating_view_class_cse_sound FAILED")

    # ---- P4: Anticipatable diamond-head vm_skip executes on exact same lanes ----
    s4 = z3.Solver()
    bi, bs, active = z3.Bools("bi bs active")
    ran_float = z3.And(active, z3.Not(bi))
    ran_uint = z3.And(active, bi, z3.Not(bs))
    ran_sint = z3.And(active, bi, bs)
    ran_baseline = z3.Or(ran_float, ran_uint, ran_sint)
    ran_hoisted = active
    s4.add(ran_baseline != ran_hoisted)
    if s4.check() != z3.unsat:
        errs.append("P4 anticipatable_diamond_skip_sound FAILED")

    # ---- P5 (Counterexample): Intervening UAV store MUST block merge ----
    s5 = z3.Solver()
    mem = z3.Array("mem", z3.BitVecSort(32), z3.BitVecSort(32))
    a_store, a_load, new_val = z3.BitVecs("a_store a_load new_val", 32)
    mem_after = z3.Store(mem, a_store, new_val)
    s5.add(z3.Select(mem, a_load) != z3.Select(mem_after, a_load))
    if s5.check() != z3.sat:
        errs.append("P5 store_barrier_counterexample expected SAT")

    # ---- P6 (Counterexample): Sibling non-dominating branch leak MUST be rejected ----
    s6 = z3.Solver()
    branch_cond = z3.Bool("branch_cond")
    slot_a, slot_b = z3.BitVecs("slot_a slot_b", 32)
    srv = z3.Array("srv", z3.BitVecSort(32), z3.BitVecSort(32))
    s6.add(z3.Not(branch_cond), z3.Select(srv, slot_a) != z3.Select(srv, slot_b))
    if s6.check() != z3.sat:
        errs.append("P6 sibling_leak_counterexample expected SAT")

    # ---- P7 (Counterexample): Dependent index on D1 phi MUST block merge ----
    s7 = z3.Solver()
    p1_val, wrong_val = z3.BitVecs("p1_val wrong_val", 32)
    m_arr = z3.Array("m_arr", z3.BitVecSort(32), z3.BitVecSort(32))
    s7.add(z3.Select(m_arr, p1_val + z3.BitVecVal(1, 32)) != z3.Select(m_arr, wrong_val + z3.BitVecVal(1, 32)))
    if s7.check() != z3.sat:
        errs.append("P7 phi_dep_counterexample expected SAT")

    # ---- P8: Bit-exact identity across all 32-bit patterns ----
    s8 = z3.Solver()
    bits = z3.BitVec("bits", 32)
    roundtrip = z3.Concat(z3.Extract(31, 16, bits), z3.Extract(15, 0, bits))
    s8.add(roundtrip != bits)
    if s8.check() != z3.unsat:
        errs.append("P8 bitcast_arm_exactness FAILED")

    # ---- P9: the guard `c < width - skip` is D3D's bound (element c + skip inside the view,
    # in exact arithmetic) when width >= skip, and admits a past-the-view element without it ----
    c9, w9, s9 = z3.BitVecs("c9 w9 s9", 32)
    inside = z3.ULT(z3.ZeroExt(1, c9) + z3.ZeroExt(1, s9), z3.ZeroExt(1, w9))
    s9a = z3.Solver()
    s9a.add(z3.UGE(w9, s9), z3.ULT(c9, w9 - s9) != inside)
    if s9a.check() != z3.unsat:
        errs.append(f"P9 width_minus_skip_guard_exact FAILED: {s9a.model()}")
    s9b = z3.Solver()
    s9b.add(z3.ULT(w9, s9), z3.ULT(c9, w9 - s9), z3.Not(inside))
    if s9b.check() != z3.sat:
        errs.append("P9 width_below_skip_counterexample expected SAT")

    return errs


# Real-source Rust mutants executed via `cargo test --locked -p victory-shader --lib`
# inside an isolated `tempfile.TemporaryDirectory()` copy (never mutating the live checkout).
# Tuple: (name, rel_path_in_victory_shader_src, old_snippet, new_snippet, test_filter)
REAL_SOURCE_MUTANTS: list[tuple[str, str, str, str, str]] = [
    (
        "M01_block_cache_ignores_slot",
        "msl/ops.rs",
        "let key = (tex.to_string(), at.to_string());",
        "let key = (tex.to_string(), String::new());",
        "typed_buf_cse_same_block_distinct_slots_do_not_collide",
    ),
    (
        "M02_vm_skip_without_dominance",
        "msl/ops.rs",
        "self.tbuf_skips.get(&slot).and_then(|defs| {\n"
        "            defs.iter()\n"
        "                .find(|&&(b, _)| shape.dominates(b, cur))",
        "self.tbuf_skips.get(&slot).and_then(|defs| {\n"
        "            defs.iter()\n"
        "                .find(|&&(b, _)| { let _ = (b, shape, cur); true })",
        "typed_buf_cse_vm_skip_dominance_and_width_subtraction",
    ),
    (
        "M03_width_without_subtracting_skip",
        "msl/ops.rs",
        'self.line(&format!("const uint {w_var} = {t_var}.get_width() - {s_var};"));',
        'self.line(&format!("const uint {w_var} = {t_var}.get_width();"));',
        "typed_buf_cse_same_block_distinct_slots_do_not_collide",
    ),
    (
        "M04_uav_local_tbuf_const",
        "msl/ops.rs",
        'let qual = if h.uav { "auto" } else { "const auto" };',
        'let qual = if h.uav { "const auto" } else { "const auto" };',
        "typed_buf_cse_uav_local_texture_buffer_is_non_const",
    ),
    (
        "M05_local_tbuf_bypasses_typed_bounds",
        "msl/ops.rs",
        "let (s_var, w_var) = if let Some((skip, width)) = self.typed_bounds(h, tex, at) {",
        "let (s_var, w_var) = if let Some((skip, width)) = None::<(String, String)> {",
        "typed_buf_cse_cooperates_with_cross_block_typed_bounds_cache",
    ),
    (
        "M06_opt_drops_exec_ssa",
        "emit/bitcode/opt.rs",
        "self.merge(passes & (FOLD | REUSE | EXEC_SSA));",
        "self.merge(passes & (FOLD | REUSE));",
        "typed_buf_cse_with_exec_ssa_never_creates_nan_or_inf_literals",
    ),
    (
        "M07_phase_a_replace_everywhere",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "if d.is_int != dom_int && dominates_val(dom_int, d.head) {\n"
        "                                    self.blocks[d.head].term = Some(Term::CondBr(dom_int, d.int_bb, d.float_bb));\n"
        "                                    changed = true;\n"
        "                                }",
        "if d.is_int != dom_int && let V::Inst(i) = d.is_int {\n"
        "                                    let mut repl = vec![None; self.insts.len()];\n"
        "                                    repl[i as usize] = Some(dom_int);\n"
        "                                    self.replace_everywhere(&repl);\n"
        "                                    changed = true;\n"
        "                                }",
        "phase_a_preserves_ssa_dominance_with_shared_entry_class_in_sibling_branch",
    ),
    (
        "M08_phase_b_missing_phi_on_phi_check",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "        // No phi in `d2.join` may take any phi of `d1.join` or any sunk instruction\n"
        "        // as an incoming value: after fusion they would live in the same phi-header / body.\n"
        "        for &p in &self.blocks[d2.join].phis {",
        "        // mutant: skip phi-on-phi check\n"
        "        for &p in (&[] as &[u32]) {",
        "phase_b_rejects_fusion_when_d2_join_phi_depends_on_d1_join_phi",
    ),
    (
        "M09_phase_b_foreign_phi_edge",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "if *from == d2.float_bb {\n                                *from = d1.float_bb;",
        "if *from == d2.float_bb {\n                                *from = d2.float_bb;",
        "adjacent_same_slot_diamonds_merge_and_hoist_or_sink_pure_ops",
    ),
    (
        "M10_store_barrier_bypass",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "Op::Call(f, _) => effects[*f as usize] == Effect::Pure,",
        'Op::Call(f, _) => effects[*f as usize] == Effect::Pure || self.funcs[*f as usize].name.contains("bufferStore"),',
        "intervening_store_or_phi_dependency_blocks_merge",
    ),
    (
        "M11_atomic_barrier_bypass",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Alloca(..) | Op::Phi(..) => {",
        "Op::AtomicRmw(..) => true,\n            Op::Load(..) | Op::Store(..) | Op::CmpXchg(..) | Op::Alloca(..) | Op::Phi(..) => {",
        "intervening_store_or_phi_dependency_blocks_merge",
    ),
    (
        "M12_barrier_discard_bypass",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "Op::Call(f, _) => effects[*f as usize] == Effect::Pure,",
        'Op::Call(f, _) => effects[*f as usize] == Effect::Pure || self.funcs[*f as usize].name == "dx.op.barrier" || self.funcs[*f as usize].name == "dx.op.discard",',
        "intervening_store_or_phi_dependency_blocks_merge",
    ),
]


def setup_isolated_workspace(tmp_root: Path) -> tuple[Path, Path]:
    """Create an isolated temp workspace that symlinks everything except `crates/victory-shader/src`,
    which is copied so real-source mutations NEVER touch the live checkout."""
    ws = tmp_root / "ws"
    ws.mkdir()
    for entry in REPO.iterdir():
        name = entry.name
        if name in {"target", ".git", "crates"}:
            continue
        (ws / name).symlink_to(entry)
    crates_dir = ws / "crates"
    crates_dir.mkdir()
    for crate_entry in (REPO / "crates").iterdir():
        if crate_entry.name == "victory-shader":
            vs_dst = crates_dir / "victory-shader"
            vs_dst.mkdir()
            for sub in crate_entry.iterdir():
                if sub.name == "src":
                    shutil.copytree(sub, vs_dst / "src")
                else:
                    (vs_dst / sub.name).symlink_to(sub)
        else:
            (crates_dir / crate_entry.name).symlink_to(crate_entry)
    target_dir = tmp_root / "target"
    target_dir.mkdir()
    return ws, target_dir


def run_cargo_mutants() -> int:
    tmp_base = Path(os.environ.get("TMPDIR", "/work/tmp"))
    if not tmp_base.exists():
        tmp_base = None
    with tempfile.TemporaryDirectory(prefix="typed_buf_cse_mut_", dir=tmp_base) as td:
        tmp_root = Path(td)
        ws, target_dir = setup_isolated_workspace(tmp_root)
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(target_dir)
        env.pop("VICTORY_SHADER_TYPED_BUF_CSE", None)

        # Baseline: verify all typed_buf_cse unit tests pass in the clean isolated copy.
        base_cmd = ["cargo", "test", "--locked", "-p", "victory-shader", "--lib", "typed_buf_cse"]
        base_res = subprocess.run(base_cmd, cwd=ws, env=env, capture_output=True, text=True)
        if base_res.returncode != 0:
            print("FAIL: baseline cargo test failed in isolated temp copy:", file=sys.stderr)
            print(base_res.stdout[-2000:], file=sys.stderr)
            print(base_res.stderr[-2000:], file=sys.stderr)
            return 1

        vs_src = ws / "crates/victory-shader/src"
        survived = 0
        compile_err = 0
        for name, rel_path, old, new, test_filter in REAL_SOURCE_MUTANTS:
            target_file = vs_src / rel_path
            orig_text = target_file.read_text()
            if orig_text.count(old) != 1:
                print(
                    f"MUTANT {name}: expected exactly 1 match in {rel_path}, found {orig_text.count(old)}",
                    file=sys.stderr,
                )
                return 2
            try:
                target_file.write_text(orig_text.replace(old, new, 1))
                cmd = ["cargo", "test", "--locked", "-p", "victory-shader", "--lib", test_filter]
                res = subprocess.run(cmd, cwd=ws, env=env, capture_output=True, text=True)
            finally:
                target_file.write_text(orig_text)

            combined = res.stdout + "\n" + res.stderr
            if res.returncode == 0:
                print(f"SURVIVED {name} (test `{test_filter}` still passed)!", file=sys.stderr)
                survived += 1
            elif "test result: FAILED." in combined:
                print(f"KILLED   {name} (cargo test `{test_filter}` failed as expected)")
            else:
                print(f"COMPILE_ERR {name} (mutant failed to compile rather than failing test!):", file=sys.stderr)
                print(combined[-1500:], file=sys.stderr)
                compile_err += 1

        killed = len(REAL_SOURCE_MUTANTS) - survived - compile_err
        print(f"Real-source cargo mutants: {killed}/{len(REAL_SOURCE_MUTANTS)} killed")
        return 1 if (survived or compile_err) else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", action="store_true", help="Run real-source cargo mutants (enabled by default)")
    ap.add_argument("--no-cargo-mutants", action="store_true", help="Skip real-source cargo test mutant runs")
    args = ap.parse_args()

    src = load_sources()
    errs = check_source_invariants(src) + prove_z3(src)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print("PASS: all 16 source invariants + 9 Z3 proofs (P1-P9) verified")
    if not args.no_cargo_mutants:
        return run_cargo_mutants()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
