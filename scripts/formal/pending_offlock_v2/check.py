#!/usr/bin/env python3
"""W12-260 VICTORY_METAL_PENDING_OFFLOCK_V2: code-coupled Z3 formal proof +
real-source mutant kill harness.

Reads the REAL Rust source files from `--root` (default: repo root), strips
comments before parsing, extracts exact guard/revalidation/elision/deferral
predicates and ordering invariants from Rust code (no hardcoded placeholders),
encodes them into Z3, proves 6 soundness & completeness theorems, and runs
real-source mutants in a scratch directory (`--run-mutants`).

Usage:
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B \
      scripts/formal/pending_offlock_v2/check.py
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B \
      scripts/formal/pending_offlock_v2/check.py --run-mutants /work/tmp/w12-260-mutants
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

import z3


REL_FILES = {
    "v2": "crates/victory-gpu/src/backend/metal_pending_offlock_v2.rs",
    "view_same": "crates/victory-gpu/src/backend/metal_view_same.rs",
    "metal": "crates/victory-gpu/src/backend/metal.rs",
    "retire": "crates/victory-gpu/src/backend/metal_retire.rs",
    "texture": "crates/victory-gpu/src/backend/metal_texture.rs",
    "format_view": "crates/victory-gpu/src/backend/metal_texture/format_view.rs",
    "pure_slots": "crates/victory-gpu/src/backend/metal/pure_slots.rs",
}


def strip_rust_comments(src: str) -> str:
    """Strip // and /* ... */ comments while preserving string literals and newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    in_str = False
    block_depth = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        elif in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == '"':
                in_str = False
                i += 1
            else:
                i += 1
        else:
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
            elif ch == "/" and nxt == "/":
                i += 2
                while i < n and src[i] != "\n":
                    i += 1
            elif ch == "/" and nxt == "*":
                block_depth = 1
                i += 2
            else:
                out.append(ch)
                i += 1
    return "".join(out)


# `metal.rs` and the modules scripts/refactor/split_metal_rs.py moved out of it.
METAL_PARTS = [
    "crates/victory-gpu/src/backend/metal.rs",
    "crates/victory-gpu/src/backend/metal/boundary.rs",
    "crates/victory-gpu/src/backend/metal/descriptor_sync.rs",
    "crates/victory-gpu/src/backend/metal/heaps_and_pins.rs",
    "crates/victory-gpu/src/backend/metal/pso_and_archives.rs",
    "crates/victory-gpu/src/backend/metal/residency_and_retire.rs",
    "crates/victory-gpu/src/backend/metal/slot_fast_paths.rs",
    "crates/victory-gpu/src/backend/metal/view_and_sampler_caches.rs",
]


def read_metal(root):
    return "\n".join(open(f"{root}/{p}", encoding="utf-8").read() for p in METAL_PARTS)


def read_code(root: Path, key: str) -> str:
    p = root / REL_FILES[key]
    if not p.exists():
        raise RuntimeError(f"missing source file: {p}")
    return strip_rust_comments(read_metal(root) if key == "metal" else p.read_text(encoding="utf-8"))


def extract_fn_body(src: str, fn_name: str) -> str:
    m = re.search(rf"\bfn\s+{re.escape(fn_name)}\b[^{{]*\{{", src)
    if not m:
        raise RuntimeError(f"function `{fn_name}` not found")
    i = m.end()
    depth = 1
    while i < len(src) and depth > 0:
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    return src[m.end() : i - 1]


def z3_unsat(solver: z3.Solver, name: str) -> None:
    res = solver.check()
    if res != z3.unsat:
        model = solver.model() if res == z3.sat else None
        raise AssertionError(f"{name} FAILED (expected unsat, got {res}, counterexample={model})")


def verify_repo(root: Path, quiet: bool = False) -> list[str]:
    v2_src = read_code(root, "v2")
    vs_src = read_code(root, "view_same")
    metal_src = read_code(root, "metal")
    retire_src = read_code(root, "retire")
    tex_src = read_code(root, "texture")
    fv_src = read_code(root, "format_view")
    pure_src = read_code(root, "pure_slots")

    passed: list[str] = []

    # ------------------------------------------------------------------
    # Theorem 1: Off-lock pending texture revalidation soundness & ordering
    # ------------------------------------------------------------------
    body_val = extract_fn_body(v2_src, "validate_offlock_pre")
    m_if = re.search(r"if\s+([^{]+)\{\s*OfflockValidation::Valid", body_val, re.S)
    if not m_if:
        raise AssertionError("T1: could not extract `if ... { OfflockValidation::Valid }` from validate_offlock_pre")
    cond_str = m_if.group(1)

    requeued, key_matches, record_live, remap_seq_matches, tex_gen_holds = z3.Bools(
        "requeued key_matches record_live remap_seq_matches tex_gen_holds"
    )
    atom_map = {
        "!requeued": z3.Not(requeued),
        "requeued": requeued,
        "key_matches": key_matches,
        "record_live": record_live,
        "remap_seq_matches": remap_seq_matches,
        "tex_gen_holds": tex_gen_holds,
    }
    raw_terms = [t.strip() for t in cond_str.split("&&")]
    extracted_terms = []
    for t in raw_terms:
        if t not in atom_map:
            raise AssertionError(f"T1: unrecognized term `{t}` in validate_offlock_pre")
        extracted_terms.append(atom_map[t])
    code_valid = z3.And(*extracted_terms)

    s = z3.Solver()
    any_race = z3.Or(
        requeued,
        z3.Not(key_matches),
        z3.Not(record_live),
        z3.Not(remap_seq_matches),
        z3.Not(tex_gen_holds),
    )
    s.add(any_race, code_valid)
    z3_unsat(s, "T1_OfflockRaceSoundness")

    # Verify call-site wiring in pending_before_lock and boundary_slots:
    body_pre = extract_fn_body(metal_src, "pending_before_lock")
    pos_remap = body_pre.find("self.texture_remap_seq.load(Ordering::Acquire)")
    pos_snap = body_pre.find("snapshot_texture_gen(resource)")
    pos_enc = body_pre.find("self.encode_slot_indexed(")
    if pos_remap < 0 or pos_snap < 0 or pos_enc < 0 or not (pos_enc < pos_remap and pos_enc < pos_snap):
        raise AssertionError("T1: remap_seq and tex_gen must be captured AFTER encode_slot_indexed in pending_before_lock")

    body_bs = extract_fn_body(metal_src, "boundary_slots")
    if not re.search(
        r"validate_offlock_pre\(\s*is_requeued\s*,\s*key_matches\s*,\s*record_live\s*,\s*remap_ok\s*,\s*gen_ok\s*,?\s*\)",
        body_bs,
    ):
        raise AssertionError("T1: boundary_slots must pass real (is_requeued, key_matches, record_live, remap_ok, gen_ok) to validate_offlock_pre")
    if not re.search(r"if\s+verdict\s*==\s*super::metal_pending_offlock_v2::OfflockValidation::Valid", body_bs):
        raise AssertionError("T1: boundary_slots must branch on validate_offlock_pre verdict == Valid")
    # Mode::Shadow (and Mode::On) must NOT invoke pending_before_lock when hsu == Off.
    if not re.search(
        r"hsu\s*==\s*super::metal_hs_unlocked::Mode::Off\s*&&\s*!po2\.stages_offlock\(\)",
        body_bs,
    ):
        raise AssertionError("T1: boundary_slots must keep Mode::Shadow and Mode::On off pending_before_lock")
    passed.append("T1_OfflockRaceSoundness")

    # ------------------------------------------------------------------
    # Theorem 2: No-op alias refresh heap_epoch elision soundness & ordering
    # ------------------------------------------------------------------
    body_alias = extract_fn_body(v2_src, "should_bump_alias_epoch")
    m_on = re.search(r"Mode::On\s*\|\s*Mode::Stage\s*=>\s*([^,\n}]+)", body_alias)
    m_off = re.search(r"Mode::Off\s*\|\s*Mode::Shadow\s*=>\s*([^,\n}]+)", body_alias)
    if not m_on or not m_off:
        raise AssertionError("T2: could not extract match arms from should_bump_alias_epoch")
    on_expr_str = m_on.group(1).strip()
    off_expr_str = m_off.group(1).strip()

    invalidated, rewritten = z3.Ints("invalidated rewritten")
    alias_atoms = {
        "invalidated != 0": invalidated != 0,
        "rewritten != 0": rewritten != 0,
        "invalidated > 0": invalidated > 0,
        "rewritten > 0": rewritten > 0,
        "true": z3.BoolVal(True),
        "false": z3.BoolVal(False),
    }
    on_parts = [p.strip() for p in on_expr_str.split("||")]
    for p in on_parts:
        if p not in alias_atoms:
            raise AssertionError(f"T2: unrecognized term `{p}` in Mode::On arm")
    code_bump_on = z3.Or(*[alias_atoms[p] for p in on_parts])
    if off_expr_str not in alias_atoms:
        raise AssertionError(f"T2: unrecognized term `{off_expr_str}` in Mode::Off|Shadow arm")
    code_bump_off = alias_atoms[off_expr_str]

    s = z3.Solver()
    s.add(invalidated >= 0, rewritten >= 0)
    s.add(
        z3.Or(
            z3.And(z3.Or(invalidated > 0, rewritten > 0), z3.Not(code_bump_on)),
            z3.And(invalidated == 0, rewritten == 0, code_bump_on),
            z3.Not(code_bump_off),
        )
    )
    z3_unsat(s, "T2_NoopAliasEpochSoundness")

    body_refresh = extract_fn_body(metal_src, "refresh_texture_aliases_locked")
    pos_cell_rewrite = body_refresh.find("self.refresh_record_cell(")
    pos_rewritten_bump = body_refresh.find("should_bump_alias_epoch(po2, invalidated, rewritten)")
    pos_off_bump = body_refresh.find("po2 == super::metal_pending_offlock_v2::Mode::Off")
    pos_inv = body_refresh.find("encoded.invalidate(&ids, &targets)")
    if pos_cell_rewrite < 0 or pos_rewritten_bump < 0 or not (pos_rewritten_bump < pos_cell_rewrite):
        raise AssertionError("T2: heap_epoch bump on rewritten > 0 must precede first refresh_record_cell")
    if pos_off_bump < 0 or pos_inv < 0 or not (pos_off_bump < pos_inv):
        raise AssertionError("T2: Mode::Off heap_epoch bump must remain before encoded.invalidate")
    passed.append("T2_NoopAliasEpochSoundness")

    # ------------------------------------------------------------------
    # Theorem 3: Per-texture generation linearizability, isolation & overflow
    # ------------------------------------------------------------------
    body_snap = extract_fn_body(v2_src, "snapshot")
    has_snap_odd = bool(re.search(r"b1\s*&\s*1\s*!=\s*0", body_snap))
    snap_loads = list(re.finditer(r"self\.bulk_gen\.load\(Ordering::(?:Acquire|SeqCst)\)", body_snap))
    has_snap_two_loads = len(snap_loads) >= 2 and bool(re.search(r"if\s+b1\s*==\s*b2", body_snap))
    if not has_snap_odd or not has_snap_two_loads:
        raise AssertionError("T3: PerTextureGen::snapshot must reject odd bulk_gen and re-verify b1 == b2 after shard read")

    body_holds = extract_fn_body(v2_src, "holds")
    has_bulk_zero_odd = bool(re.search(r"stamp\.bulk\s*==\s*0\s*\|\|\s*\(stamp\.bulk\s*&\s*1\)\s*!=\s*0", body_holds))
    has_bulk_eq = len(re.findall(r"self\.bulk_gen\.load\(Ordering::(?:Acquire|SeqCst)\)\s*(?:==|!=)\s*stamp\.bulk", body_holds)) >= 2
    has_gen_eq = bool(re.search(r"seq\s*==\s*stamp\.seq", body_holds))

    body_bulk = extract_fn_body(v2_src, "bulk_invalidate")
    bulk_adds = [m.start() for m in re.finditer(r"self\.bulk_gen\.fetch_add\(1,\s*Ordering::SeqCst\)", body_bulk)]
    pos_clear = body_bulk.find(".clear()")
    if len(bulk_adds) < 2 or pos_clear < 0 or not (bulk_adds[0] < pos_clear < bulk_adds[1]):
        raise AssertionError("T3: bulk_invalidate must bracket shard clear with odd/even SeqCst bulk_gen bumps")
    pos_writer = body_bulk.find("self.bulk_writer.lock()")
    if pos_writer < 0 or pos_writer > bulk_adds[0]:
        raise AssertionError("T3: bulk_invalidate must hold bulk_writer before its odd bump (overlapping calls make bulk_gen even mid-clear)")

    body_bump = extract_fn_body(v2_src, "bump")
    if "Self::SHARD_CAP" not in body_bump or "self.bulk_invalidate()" not in body_bump:
        raise AssertionError("T3: PerTextureGen::bump must call bulk_invalidate() on SHARD_CAP overflow")

    body_retire_tc = extract_fn_body(retire_src, "texture_changed")
    if "is_enabled_or_shadow()" not in body_retire_tc or "bump_texture_gen(key)" not in body_retire_tc:
        raise AssertionError("T3: metal_retire::texture_changed must call bump_texture_gen(key) gated on is_enabled_or_shadow()")

    body_cta_insert = extract_fn_body(tex_src, "insert")
    if "is_enabled_or_shadow()" not in body_cta_insert or "bump_texture_gen(at as usize)" not in body_cta_insert:
        raise AssertionError("T3: ChangedTextureAddresses::insert must call bump_texture_gen gated on is_enabled_or_shadow()")

    key_a, key_b = z3.Ints("key_a key_b")
    bulk0, bulk1 = z3.Ints("bulk0 bulk1")
    gen_a0, gen_a1, gen_b0 = z3.Ints("gen_a0 gen_a1 gen_b0")

    def code_holds_fn(saved_bulk, cur_bulk, saved_gen, cur_gen):
        conds = []
        if has_bulk_zero_odd:
            conds.append(z3.And(saved_bulk != 0, (saved_bulk % 2) == 0))
        if has_bulk_eq:
            conds.append(cur_bulk == saved_bulk)
        if has_gen_eq:
            conds.append(cur_gen == saved_gen)
        return z3.And(*conds) if conds else z3.BoolVal(True)

    s = z3.Solver()
    s.add(key_a != key_b, bulk0 == 2, bulk1 == 4, gen_a0 == 10, gen_a1 == 11, gen_b0 == 20)
    holds_a_after_bump = code_holds_fn(bulk0, bulk0, gen_a0, gen_a1)
    holds_b_after_a_bump = code_holds_fn(bulk0, bulk0, gen_b0, gen_b0)
    holds_a_after_bulk = code_holds_fn(bulk0, bulk1, gen_a0, gen_a0)
    holds_b_after_bulk = code_holds_fn(bulk0, bulk1, gen_b0, gen_b0)
    holds_odd_bulk = code_holds_fn(z3.IntVal(3), z3.IntVal(3), gen_a0, gen_a0)
    s.add(
        z3.Or(
            holds_a_after_bump,
            z3.Not(holds_b_after_a_bump),
            holds_a_after_bulk,
            holds_b_after_bulk,
            holds_odd_bulk,
        )
    )
    z3_unsat(s, "T3_PerTexGenIsolationAndBulk")
    passed.append("T3_PerTexGenIsolationAndBulk")

    # ------------------------------------------------------------------
    # Theorem 4: ViewGuard::holds_detailed_v2 soundness & BufferPool exclusion
    # ------------------------------------------------------------------
    # L1c: the decision lives in `metal_view_same::ordinary_decision`, which
    # `try_predict_view_same` calls; it excludes a pool buffer guard (the guard's
    # own flag or the heap's pool tables, as `effective_guard_kind`) before any hit.
    body_predict = extract_fn_body(metal_src, "try_predict_view_same")
    body_decision = extract_fn_body(vs_src, "ordinary_decision")
    if not re.search(r"ordinary_decision\(", body_predict) or not re.search(
        r"if\s+matches!\(cached\.guard,\s*ViewGuard::Buffer\s*\{\s*is_pool,\s*\.\.\s*\}\s*if\s+is_pool\s*\|\|\s*state\.pool\)\s*\{"
        r"\s*return\s+Err\(MissReason::PoolExcluded\);\s*\}",
        body_decision,
    ):
        raise AssertionError("T4: try_predict_view_same must unconditionally exclude GuardKind::BufferPool")

    body_v2_guard = extract_fn_body(vs_src, "holds_detailed_v2")
    has_pool_excl = bool(re.search(r"if\s+is_pool\s*\{\s*return\s+Err\(MissReason::PoolExcluded\);\s*\}", body_v2_guard))
    has_range_mem = bool(re.search(r"env\.range_memory\(check_at,\s*check_len\)\s*!=\s*memory", body_v2_guard))
    has_buf_bytes = bool(re.search(r"env\.buffer_bytes\(r\)\s*!=\s*Some\(\(data,\s*width\)\)", body_v2_guard))
    has_map_ver = len(re.findall(r"env\.mapping_version\(check_at,\s*check_len\)", body_v2_guard)) >= 2
    has_tex_res_gen = bool(re.search(r"!env\.texture_gen_holds\(resource_key,\s*resource_gen\)", body_v2_guard))
    has_tex_alias_gen = bool(re.search(r"alias_exact\.is_some_and\(\|\(addr,\s*stamp\)\|\s*!env\.texture_gen_holds\(addr,\s*stamp\)\)", body_v2_guard))

    is_pool, range_mem_ok, buf_ok, map_ok = z3.Bools("is_pool range_mem_ok buf_ok map_ok")
    buf_guard_terms = []
    if has_pool_excl:
        buf_guard_terms.append(z3.Not(is_pool))
    if has_range_mem:
        buf_guard_terms.append(range_mem_ok)
    if has_buf_bytes:
        buf_guard_terms.append(buf_ok)
    if has_map_ver:
        buf_guard_terms.append(map_ok)
    code_buf_ok = z3.And(*buf_guard_terms) if buf_guard_terms else z3.BoolVal(True)

    s = z3.Solver()
    s.add(
        z3.Or(is_pool, z3.Not(range_mem_ok), z3.Not(buf_ok), z3.Not(map_ok)),
        code_buf_ok,
    )
    z3_unsat(s, "T4a_BufferAndPoolExclusionSoundness")

    has_alias, res_gen_ok, alias_gen_ok = z3.Bools("has_alias res_gen_ok alias_gen_ok")
    tex_guard_terms = []
    if has_tex_res_gen:
        tex_guard_terms.append(res_gen_ok)
    if has_tex_alias_gen:
        tex_guard_terms.append(z3.Implies(has_alias, alias_gen_ok))
    code_tex_ok = z3.And(*tex_guard_terms) if tex_guard_terms else z3.BoolVal(True)

    s = z3.Solver()
    s.add(z3.Or(z3.Not(res_gen_ok), z3.And(has_alias, z3.Not(alias_gen_ok))), code_tex_ok)
    z3_unsat(s, "T4b_TextureGuardSoundness")
    passed.append("T4_ViewGuardV2Soundness")

    # ------------------------------------------------------------------
    # Theorem 5: P1-1 PFV LateCopy::Defer in prepass + upload order + telemetry
    # ------------------------------------------------------------------
    if not re.search(
        r"self\.encode_slot_indexed\(\s*view\s*,\s*uploads\s*,\s*&mut\s+SlotGuest::default\(\)\s*,\s*None\s*,\s*true\s*\)",
        body_pre,
    ):
        raise AssertionError("T5: pending_before_lock must pass defer_format_upgrade=true to encode_slot_indexed")

    body_up = extract_fn_body(tex_src, "upgrade_texture_format_views")
    if "let defer_boundary = defer_format_upgrade || !heaps_absent;" not in body_up:
        raise AssertionError("T5: upgrade_texture_format_views must compute defer_boundary = defer_format_upgrade || !heaps_absent")
    if "format_view::late_copy(defer_boundary, need_blit) == format_view::LateCopy::Defer" not in body_up:
        raise AssertionError("T5: upgrade_texture_format_views must call late_copy(defer_boundary, need_blit)")

    body_lc = extract_fn_body(fv_src, "late_copy")
    has_lc_defer = bool(re.search(r"if\s+defer_boundary\s*&&\s*gpu_copy\s*\{\s*LateCopy::Defer\s*\}", body_lc))
    defer_boundary, gpu_copy = z3.Bools("defer_boundary gpu_copy")
    code_defers = z3.And(defer_boundary, gpu_copy) if has_lc_defer else z3.BoolVal(False)
    s = z3.Solver()
    s.add(defer_boundary, gpu_copy, z3.Not(code_defers))
    z3_unsat(s, "T5a_OfflockPrepassNeverLateCopyNow")

    if "uploads.finish()" not in body_pre:
        raise AssertionError("T5: pending_before_lock missing uploads.finish() before returning")
    pos_pre = body_bs.find("self.pending_before_lock(")
    pos_lock = body_bs.find("self.lock_heaps_at_boundary()")
    if pos_pre < 0 or pos_lock < 0 or not (pos_pre < pos_lock):
        raise AssertionError("T5: pending_before_lock must execute strictly before lock_heaps_at_boundary")

    body_pv2 = extract_fn_body(pure_src, "pending_v2_slot")
    pos_looked = body_pv2.find("v2.tally.looked(kind)")
    pos_refused = body_pv2.find("v2.refused.get(&key)")
    if pos_looked < 0 or pos_refused < 0 or not (pos_looked < pos_refused):
        raise AssertionError("T5: HS_PENDING_V2 v2.tally.looked(kind) must precede v2.refused.get(&key)")
    passed.append("T5_DeferFormatUpgradeAndUploadOrder")

    # ------------------------------------------------------------------
    # Theorem 6: Off-lock staging completeness & ViewPlan::Recreate skip
    # ------------------------------------------------------------------
    body_stage = extract_fn_body(v2_src, "texture_needs_offlock_stage")
    has_recreate_skip = bool(re.search(r"if\s+needs_format_recreate\s*\{\s*return\s+false;\s*\}", body_stage))
    has_uncached = bool(re.search(r"if\s+!cached\s*\{\s*return\s+true;\s*\}", body_stage))
    has_dirty_regrow = bool(re.search(r"has_title_memory\s*&&\s*\(dirty\s*\|\|\s*has_regrow_src\)", body_stage))
    has_finer_mip = bool(re.search(r"requested_first_mip\s*<\s*alloc_first_mip", body_stage))

    cached, has_mem, dirty, regrow_src, needs_recreate = z3.Bools(
        "cached has_mem dirty regrow_src needs_recreate"
    )
    req_mip, alloc_mip = z3.Ints("req_mip alloc_mip")
    stage_disj = []
    if has_uncached:
        stage_disj.append(z3.Not(cached))
    if has_dirty_regrow:
        stage_disj.append(z3.And(has_mem, z3.Or(dirty, regrow_src)))
    if has_finer_mip:
        stage_disj.append(req_mip < alloc_mip)
    raw_stage = z3.Or(*stage_disj) if stage_disj else z3.BoolVal(False)
    code_stage = z3.And(z3.Not(needs_recreate), raw_stage) if has_recreate_skip else raw_stage

    must_stage = z3.And(
        z3.Not(needs_recreate),
        z3.Or(
            z3.Not(cached),
            z3.And(has_mem, z3.Or(dirty, regrow_src)),
            req_mip < alloc_mip,
        ),
    )
    s = z3.Solver()
    s.add(
        req_mip >= 0,
        alloc_mip >= 0,
        z3.Or(
            z3.And(must_stage, z3.Not(code_stage)),
            z3.And(needs_recreate, code_stage),
        ),
    )
    z3_unsat(s, "T6_OfflockStageCompletenessAndRecreateSkip")

    body_would = extract_fn_body(tex_src, "view_needs_format_recreate")
    if "format_view::ViewPlan::Recreate" not in body_would:
        raise AssertionError("T6: view_needs_format_recreate must check format_view::ViewPlan::Recreate")
    passed.append("T6_OfflockStageCompletenessAndRecreateSkip")

    if not quiet:
        for t in passed:
            print(f"[PASS] {t}")
    return passed


MUTANTS = [
    (
        "M01_drop_requeued_check",
        "v2",
        "if !requeued && key_matches && record_live && remap_seq_matches && tex_gen_holds {",
        "if key_matches && record_live && remap_seq_matches && tex_gen_holds {",
    ),
    (
        "M02_drop_key_matches_check",
        "v2",
        "if !requeued && key_matches && record_live && remap_seq_matches && tex_gen_holds {",
        "if !requeued && record_live && remap_seq_matches && tex_gen_holds {",
    ),
    (
        "M03_drop_record_live_check",
        "v2",
        "if !requeued && key_matches && record_live && remap_seq_matches && tex_gen_holds {",
        "if !requeued && key_matches && remap_seq_matches && tex_gen_holds {",
    ),
    (
        "M04_drop_remap_seq_check",
        "v2",
        "if !requeued && key_matches && record_live && remap_seq_matches && tex_gen_holds {",
        "if !requeued && key_matches && record_live && tex_gen_holds {",
    ),
    (
        "M05_drop_tex_gen_check",
        "v2",
        "if !requeued && key_matches && record_live && remap_seq_matches && tex_gen_holds {",
        "if !requeued && key_matches && record_live && remap_seq_matches {",
    ),
    (
        "M06_drop_rewritten_alias_bump",
        "v2",
        "Mode::On | Mode::Stage => invalidated != 0 || rewritten != 0,",
        "Mode::On | Mode::Stage => invalidated != 0,",
    ),
    (
        "M07_drop_invalidated_alias_bump",
        "v2",
        "Mode::On | Mode::Stage => invalidated != 0 || rewritten != 0,",
        "Mode::On | Mode::Stage => rewritten != 0,",
    ),
    (
        "M08_drop_finer_mip_regrow_stage",
        "v2",
        "    requested_first_mip < alloc_first_mip\n}",
        "    false\n}",
    ),
    (
        "M09_drop_format_recreate_skip",
        "v2",
        "    if needs_format_recreate {\n        return false;\n    }",
        "    let _ = needs_format_recreate;",
    ),
    (
        "M10_drop_bulk_gen_in_holds",
        "v2",
        "seq == stamp.seq && self.bulk_gen.load(Ordering::Acquire) == stamp.bulk",
        "seq == stamp.seq",
    ),
    (
        "M11_drop_second_bulk_read_in_snapshot",
        "v2",
        "let b2 = self.bulk_gen.load(Ordering::Acquire);\n            if b1 == b2 {",
        "let b2 = b1;\n            if b1 == b2 {",
    ),
    (
        "M12_drop_shard_overflow_bulk_invalidate",
        "v2",
        "        if overflow {\n            self.bulk_invalidate();",
        "        if overflow {\n            // mutant: skipped bulk_invalidate",
    ),
    (
        "M13_drop_bulk_invalidate_odd_bump",
        "v2",
        "let _start = self.bulk_gen.fetch_add(1, Ordering::SeqCst);",
        "let _start = 0u64;",
    ),
    (
        "M21_drop_bulk_writer_serialization",
        "v2",
        "let _writer = self.bulk_writer.lock().unwrap_or_else(|e| e.into_inner());",
        "let _writer = ();",
    ),
    (
        "M14_bypass_pool_excluded_in_v2",
        "view_same",
        "if is_pool {\n                    return Err(MissReason::PoolExcluded);\n                }",
        "if false {\n                    return Err(MissReason::PoolExcluded);\n                }",
    ),
    (
        "M15_drop_alias_exact_tex_guard",
        "view_same",
        "|| alias_exact.is_some_and(|(addr, stamp)| !env.texture_gen_holds(addr, stamp))",
        "|| false",
    ),
    (
        "M16_drop_retire_bump_texture_gen_in_comment",
        "retire",
        "super::metal_pending_offlock_v2::bump_texture_gen(key);",
        "// super::metal_pending_offlock_v2::bump_texture_gen(key);",
    ),
    (
        "M17_prepass_defer_format_upgrade_false",
        "metal",
        "self.encode_slot_indexed(view, uploads, &mut SlotGuest::default(), None, true);",
        "self.encode_slot_indexed(view, uploads, &mut SlotGuest::default(), None, false);",
    ),
    (
        "M18_hardcode_requeued_false",
        "metal",
        "let verdict = super::metal_pending_offlock_v2::validate_offlock_pre(\n                                            is_requeued,",
        "let verdict = super::metal_pending_offlock_v2::validate_offlock_pre(\n                                            false,",
    ),
    (
        "M19_upgrade_ignores_defer_format_upgrade",
        "texture",
        "let defer_boundary = defer_format_upgrade || !heaps_absent;",
        "let defer_boundary = !heaps_absent;",
    ),
    (
        "M20_rebreak_hs_pending_v2_looked_order",
        "pure_slots",
        "v2.tally.looked(kind);\n        if let Some(&why) = v2.refused.get(&key) {\n            v2.tally.refused(why);\n            return PendingV2Slot::General;\n        }",
        "if let Some(&why) = v2.refused.get(&key) {\n            v2.tally.refused(why);\n            return PendingV2Slot::General;\n        }\n        v2.tally.looked(kind);",
    ),
]


def run_mutants(root: Path, scratch: Path) -> int:
    if scratch.exists():
        shutil.rmtree(scratch)
    for rel in [*REL_FILES.values(), *METAL_PARTS[1:]]:
        dst = scratch / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)

    killed = 0
    survived = 0
    print(f"Running {len(MUTANTS)} real-source mutants in {scratch} ...")
    for name, file_key, target, replacement in MUTANTS:
        dst = scratch / REL_FILES[file_key]
        if file_key == "metal":
            dst = next(scratch / p for p in METAL_PARTS if target in (scratch / p).read_text(encoding="utf-8"))
        orig = dst.read_text(encoding="utf-8")
        if target not in orig:
            raise RuntimeError(f"mutant {name}: target snippet not found in {dst}")
        dst.write_text(orig.replace(target, replacement, 1), encoding="utf-8")
        try:
            verify_repo(scratch, quiet=True)
            survived += 1
            print(f"  [SURVIVED] {name}")
        except AssertionError as exc:
            killed += 1
            print(f"  [KILLED]   {name} -> {exc}")
        finally:
            dst.write_text(orig, encoding="utf-8")

    print(f"Mutant summary: {killed}/{len(MUTANTS)} killed, {survived} survived")
    return 0 if survived == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--run-mutants", type=Path, default=None)
    args = ap.parse_args()

    verify_repo(args.root, quiet=args.quiet)
    if args.run_mutants is not None:
        return run_mutants(args.root, args.run_mutants)
    return 0


if __name__ == "__main__":
    sys.exit(main())
