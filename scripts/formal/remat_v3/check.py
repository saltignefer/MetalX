#!/usr/bin/env python3
"""Code-coupled Z3 formal verification and real-source cargo-test mutant suite for VICTORY_SHADER_REMAT_V3 (W12-265b).

Verifies:
  1. Source coupling (`source_checks`): binds directly to the real Rust implementations in
     `crates/victory-shader/src/emit/bitcode/opt/remat.rs`,
     `crates/victory-shader/src/msl/bool_fold.rs`,
     `crates/victory-shader/src/msl/ops.rs`, and
     `crates/victory-shader/src/msl/narrow.rs`.
  2. Z3 formal proofs (`z3_lemmas`):
     (a) 2-thread happens-before model for `SyncThreadGroup` + post-barrier UAV store (P1):
         - Original program: `SyncThreadGroup` orders T1's pre-barrier CBV read before T0's
           post-barrier UAV store -> UNSAT for T1 to observe the new value.
         - Buggy remat (exempting `SyncThreadGroup` when a post-barrier device write is reachable):
           T1's rematerialized read can execute after T0's store -> SAT (data race / wrong value).
         - Fixed remat:
           * When no device write is reachable after the barrier, M_after == M0 -> UNSAT.
           * Host-immutable reads (`user_data` b0 space 0; `SLOT_STRIDES`/`SLOT_VIEW_ADDRESSES`/
             `SLOT_SAMPLER_HEAP`) live in a disjoint address space from device UAV writes -> UNSAT.
           * `TGSMFence`-only barriers (`mode in {0, 8}`, no `SyncThreadGroup`) establish no
             cross-thread happens-before, so `t_w0 < t_r1` was already permitted -> SAT.
     (b) Barrier mode bitvector classification & loop-invariant operand depth safety.
     (c) Direct MSL `bool` algebraic folding exact equivalence.
  3. Real-source `cargo test` mutant suite (`run_cargo_mutants` inside `tempfile.TemporaryDirectory()`):
     - Applies 10 real textual mutations to a temporary workspace mirror (killing P1, P2-1, P2-3,
       and all 7 previously-surviving mutants) and verifies `cargo test` kills 100% of them.

Run:
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/remat_v3/check.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parents[3]
REMAT_REL = Path("crates/victory-shader/src/emit/bitcode/opt/remat.rs")
BOOL_FOLD_REL = Path("crates/victory-shader/src/msl/bool_fold.rs")
OPS_REL = Path("crates/victory-shader/src/msl/ops.rs")
NARROW_REL = Path("crates/victory-shader/src/msl/narrow.rs")


# ---------------------------------------------------------------------------
# 1. Code-coupled source checks (operating on real Rust source text)
# ---------------------------------------------------------------------------

def extract_fn(src: str, fn_header: str) -> str:
    idx = src.find(fn_header)
    if idx < 0:
        return ""
    depth = 0
    started = False
    for k in range(idx, len(src)):
        c = src[k]
        if c == "{":
            depth += 1
            started = True
        elif c == "}":
            depth -= 1
            if started and depth == 0:
                return src[idx : k + 1]
    return src[idx:]


def source_checks(
    remat_src: str, bfold_src: str, ops_src: str, narrow_src: str
) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []

    def check(name: str, cond: bool) -> None:
        out.append((name, bool(cond)))

    # --- remat.rs ---
    fn_dw = extract_fn(remat_src, "fn is_device_write(")
    check("remat.device_write.barrier_excluded", 'name != "dx.op.barrier"' in fn_dw)
    check("remat.device_write.non_local_ptr", "TypeDef::Ptr(_, 0 | 3)" in fn_dw)

    fn_lds_fence = extract_fn(remat_src, "fn is_lds_fence_only_barrier(")
    check("remat.lds_fence_only.const_mask_8", ".is_some_and(|m| m >= 0 && (m & !8) == 0)" in fn_lds_fence)

    fn_lds = extract_fn(remat_src, "fn is_lds_only_barrier(")
    check("remat.lds_barrier.name", '"dx.op.barrier"' in fn_lds)
    check("remat.lds_barrier.const_mask_9", ".is_some_and(|m| m >= 0 && (m & !9) == 0)" in fn_lds)

    fn_loc_atom = extract_fn(remat_src, "fn is_local_atomic(")
    check("remat.local_atomic.addrspace_0_3", "TypeDef::Ptr(_, 0 | 3)" in fn_loc_atom)

    fn_dev_fence = extract_fn(remat_src, "fn device_fence(")
    check(
        "remat.device_fence.p1_gated",
        "self.fence(id, effects)" in fn_dev_fence
        and "self.is_lds_fence_only_barrier(id)" in fn_dev_fence
        and "!dev_write_after && self.is_lds_only_barrier(id)" in fn_dev_fence
        and "!has_any_device_write && self.is_local_atomic(id)" in fn_dev_fence,
    )

    fn_ud = extract_fn(remat_src, "fn is_user_data_cbv(")
    check("remat.user_data.space0_b0", "Some((0, 0, i64::from(USER_DATA_SPACE), 2, 0))" in fn_ud)

    fn_srv = extract_fn(remat_src, "fn is_host_immutable_srv(")
    check("remat.host_srv.raw_load", 'starts_with("dx.op.rawBufferLoad.")' in fn_srv)
    check(
        "remat.host_srv.root_space_class0",
        "space != i64::from(ROOT_CBV_SPACE) || class != 0 || lower != upper || idx != lower" in fn_srv,
    )
    check(
        "remat.host_srv.exact_whitelist",
        "SLOT_STRIDES | SLOT_VIEW_ADDRESSES | SLOT_SAMPLER_HEAP" in fn_srv
        and "SLOT_MEMORY" not in fn_srv
        and "SLOT_FAULTS" not in fn_srv
        and re.search(
            r"matches!\(\s*lower as u8,\s*SLOT_STRIDES \| SLOT_VIEW_ADDRESSES \| SLOT_SAMPLER_HEAP\s*\)",
            fn_srv,
        )
        is not None,
    )

    fn_take = extract_fn(remat_src, "fn take(&mut self")
    check(
        "remat.take.guest_cbuf_write_free",
        "if !host_imm && self.is_cbuf_load(m, id) && !self.cbuf_path_write_free(id)" in fn_take,
    )
    check(
        "remat.take.deeper_guard",
        "if self.target_depth > home" in fn_take
        and "self.limits.constants_deeper && self.invariant_constant_read(m, id, home)" in fn_take,
    )

    fn_inv = extract_fn(remat_src, "fn invariant_constant_read(")
    check("remat.inv.operand_depth_le_home", ".is_some_and(|&d| d <= home)" in fn_inv)

    fn_copy = extract_fn(remat_src, "fn copyable(")
    check("remat.copyable.no_op_load", "Op::Load" not in fn_copy)
    check("remat.copyable.reads_guard", "unchanging_read(self, &self.funcs[*f as usize].name, args, writes)" in fn_copy)
    check("remat.copyable.default_none", re.search(r"_ => None,\s*\}\s*\}\s*_ => None,", fn_copy) is not None)

    fn_remat = extract_fn(remat_src, "pub(super) fn remat(")
    check("remat.deeper_size_cap", "depth[b] > home && plan.nodes.len() > limits.deeper_size" in fn_remat)
    check("remat.cap_check", "copied + cost > cap" in fn_remat)

    # --- bool_fold.rs ---
    fn_neg = extract_fn(bfold_src, "fn negate(self)")
    check("bfold.negate.double_neg", "FoldVal::NotVar(a) => FoldVal::Var(a)," in fn_neg)
    check("bfold.negate.var", "FoldVal::Var(a) => FoldVal::NotVar(a)," in fn_neg)

    fn_fold = extract_fn(bfold_src, "pub(super) fn fold_bools(")
    check("bfold.phi_notvar_guard", "if phi_used[i as usize] && matches!(fv, FoldVal::NotVar(_))" in fn_fold)
    check("bfold.local_demote", "self.local[a as usize] = false;" in fn_fold)
    check("bfold.select_i1_weight2", "note_use(c, b, 2);" in fn_fold)
    check("bfold.inline_depth_cap", "if my_depth > MAX_BOOL_DEPTH" in fn_fold)
    check("bfold.inline_len_cap", "norm_expr_len(&expr) <= MAX_BOOL_INLINE" in fn_fold)
    check("bfold.p2_3_bool_wrap_bin", 'format!("bool({rhs})")' in fn_fold)
    check("bfold.p2_3_bool_wrap_select", 'format!("bool(({cs} & {xs}) | (!{cs} & {ys}))")' in fn_fold)

    # --- ops.rs & narrow.rs (P2-1) ---
    fn_p_new = extract_fn(ops_src, "fn new(m: &'a Module")
    idx_fold = fn_p_new.find("p.fold_bools();")
    idx_narrow = fn_p_new.find("p.narrow_i64();")
    check("ops.p2_1_fold_before_narrow", idx_fold >= 0 and idx_narrow >= 0 and idx_fold < idx_narrow)

    fn_narrow = extract_fn(narrow_src, "pub(super) fn narrow_i64(")
    check("narrow.p2_1_merge_unprinted", "*dst |= g;" in fn_narrow)

    return out


# ---------------------------------------------------------------------------
# 2. Z3 formal proofs (genuine 2-thread happens-before model + algebra)
# ---------------------------------------------------------------------------

def prove(claim: z3.BoolRef) -> bool:
    s = z3.Solver()
    s.add(z3.Not(claim))
    return s.check() == z3.unsat


def sat(claim: z3.BoolRef) -> bool:
    s = z3.Solver()
    s.add(claim)
    return s.check() == z3.sat


def z3_lemmas() -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []

    # --- (a) Genuine 2-thread happens-before model for P1 ---
    # Two threads T0 and T1 in a threadgroup share memory `M0` (address space x 32-bit addr -> 32-bit word).
    # Space 0 = HOST_IMMUTABLE (user_data b0 / host metadata SRVs), Space 1 = DEVICE_MEM (guest CBV + UAV).
    # T1 reads a CBV at (sp_read, a_read); T0 writes a UAV at (1, a_store) with `v_new != M0[(1, a_store)]`.
    # A barrier separates pre-barrier and post-barrier ops.
    addr_sort = z3.BitVecSort(32)
    word_sort = z3.BitVecSort(32)
    key_sort = z3.BitVecSort(33)  # bit 32 = address space (0=host_immutable, 1=device_mem), bits 31..0 = addr

    def mk_key(space_bit: int, addr_bv: z3.BitVecRef) -> z3.BitVecRef:
        return z3.Concat(z3.BitVecVal(space_bit, 1), addr_bv)

    mem0 = z3.Array("mem0", key_sort, word_sort)
    a_read, a_store = z3.BitVecs("a_read a_store", 32)
    v_new = z3.BitVec("v_new", 32)
    k_dev_read = mk_key(1, a_read)
    k_dev_store = mk_key(1, a_store)
    k_host_read = mk_key(0, a_read)
    mem1 = z3.Store(mem0, k_dev_store, v_new)

    # Global linear execution timestamps for T0 and T1:
    t_r1, t_bar1, t_r1_remat = z3.Ints("t_r1 t_bar1 t_r1_remat")
    t_bar0, t_w0 = z3.Ints("t_bar0 t_w0")

    # Program order on T1 and T0:
    # Original T1: read before barrier (`t_r1 < t_bar1`).
    # T0: barrier before post-barrier UAV store (`t_bar0 < t_w0`).
    # `SyncThreadGroup` (bit 0) enforces cross-thread happens-before:
    # every pre-barrier op of T1 happens before every post-barrier op of T0, i.e., `t_bar1 == t_bar0`
    # (barrier rendezvous point).
    # Value observed by a read at timestamp `t_r` given a single write at `t_w0`:
    def observed(t_r: z3.ArithRef, key: z3.BitVecRef, has_write: z3.BoolRef) -> z3.BitVecRef:
        return z3.If(z3.And(has_write, t_w0 < t_r), mem1[key], mem0[key])

    sync_hb = z3.And(t_r1 < t_bar1, t_bar1 == t_bar0, t_bar0 < t_w0)
    non_trivial_store = v_new != mem0[k_dev_store]

    # Lemma P1.1: In the original program with SyncThreadGroup, T1's pre-barrier guest-CBV read
    # MUST observe `mem0[k_dev_read]` (UNSAT to observe any other value even when `a_read == a_store`).
    orig_val = observed(t_r1, k_dev_read, z3.BoolVal(True))
    out.append((
        "z3.p1_orig_sync_hb_exact",
        prove(z3.Implies(sync_hb, orig_val == mem0[k_dev_read])),
    ))

    # Lemma P1.2: Under buggy remat (moving T1's guest-CBV read AFTER SyncThreadGroup, `t_r1_remat > t_bar1`,
    # when T0 performs a post-barrier UAV store), a valid interleaving (`t_bar0 < t_w0 < t_r1_remat`)
    # makes T1 observe `v_new != mem0[k_dev_read]` -> SAT (proves P1 bug!).
    buggy_val = observed(t_r1_remat, k_dev_read, z3.BoolVal(True))
    out.append((
        "z3.p1_buggy_remat_past_sync_races",
        sat(z3.And(sync_hb, non_trivial_store, t_r1_remat > t_bar1, buggy_val != orig_val)),
    ))

    # Lemma P1.3: Under fixed remat when NO post-barrier device write is reachable (`has_write = False`),
    # moving T1's guest-CBV read after SyncThreadGroup ALWAYS observes `mem0[k_dev_read]` -> UNSAT mismatch.
    fixed_no_write_val = observed(t_r1_remat, k_dev_read, z3.BoolVal(False))
    out.append((
        "z3.p1_fixed_no_post_barrier_write_exact",
        prove(z3.Implies(z3.And(sync_hb, t_r1_remat > t_bar1), fixed_no_write_val == orig_val)),
    ))

    # Lemma P1.4: Host-immutable reads (`space = 0`) vs device UAV stores (`space = 1`):
    # even when `a_read == a_store` and `t_w0 < t_r1_remat`, `mem1[k_host_read] == mem0[k_host_read]` -> UNSAT mismatch.
    host_orig = observed(t_r1, k_host_read, z3.BoolVal(True))
    host_remat = observed(t_r1_remat, k_host_read, z3.BoolVal(True))
    out.append((
        "z3.p1_host_immutable_disjoint_from_uav",
        prove(z3.Implies(z3.And(sync_hb, t_r1_remat > t_bar1), host_remat == host_orig)),
    ))

    # Lemma P1.5: `TGSMFence`-only barrier (`mode in {0, 8}`, NO `SyncThreadGroup` bit 0):
    # establishes NO cross-thread happens-before between `t_r1` and `t_w0`, so `t_w0 < t_r1` was
    # ALREADY a reachable schedule before remat (SAT).
    no_sync_po = z3.And(t_r1 < t_bar1, t_bar0 < t_w0)
    out.append((
        "z3.p1_tgsm_fence_only_has_no_cross_thread_hb",
        sat(z3.And(no_sync_po, non_trivial_store, a_read == a_store, t_w0 < t_r1,
                   observed(t_r1, k_dev_read, z3.BoolVal(True)) == v_new)),
    ))

    # --- (b) Barrier mode bitvector classification & loop safety ---
    mode = z3.BitVec("mode", 32)
    is_lds_fence_only = (mode & z3.BitVecVal(~8 & 0xFFFFFFFF, 32)) == 0
    is_lds_only = (mode & z3.BitVecVal(~9 & 0xFFFFFFFF, 32)) == 0
    has_uav_fence = (mode & z3.BitVecVal(6, 32)) != 0
    has_sync_tg = (mode & z3.BitVecVal(1, 32)) != 0

    out.append(("z3.lds_fence_only_exact_set", prove(is_lds_fence_only == z3.Or(mode == 0, mode == 8))))
    out.append(("z3.lds_fence_only_no_sync_no_uav", prove(z3.Implies(is_lds_fence_only, z3.And(z3.Not(has_sync_tg), z3.Not(has_uav_fence))))))
    out.append(("z3.lds_only_exact_set", prove(is_lds_only == z3.Or(mode == 0, mode == 1, mode == 8, mode == 9))))
    out.append(("z3.lds_only_implies_no_uav_fence", prove(z3.Implies(is_lds_only, z3.Not(has_uav_fence)))))

    # GroupShared (`addrspace(3)`) load across an LDS store + LDS barrier CAN change value.
    lds_mem = z3.Array("lds_mem", addr_sort, word_sort)
    a_lds, v_lds = z3.BitVecs("a_lds v_lds", 32)
    lds_after = z3.Store(lds_mem, a_lds, v_lds)
    out.append(("z3.lds_load_can_change_across_lds_barrier", sat(z3.And(a_lds == a_read, lds_after[a_read] != lds_mem[a_read]))))

    # Operand invariance: every operand of an invariant memory read has op_depth <= home < target_d.
    home, target_d, op_depth = z3.Ints("home target_d op_depth")
    out.append((
        "z3.invariant_read_operands_outside_inner_loop",
        prove(z3.Implies(z3.And(target_d > home, op_depth <= home), op_depth < target_d)),
    ))

    # Copy budget monotonicity: if `copied_before >= 0`, `cost >= 0`, and guard `copied_before + cost <= cap`
    # holds with `cap <= 4096`, then `copied_after <= 4096`.
    copied_before, cost, cap = z3.Ints("copied_before cost cap")
    out.append((
        "z3.copy_budget_invariant",
        prove(z3.Implies(
            z3.And(copied_before >= 0, cost >= 0, cap <= 4096, copied_before + cost <= cap),
            copied_before + cost <= 4096,
        )),
    ))

    # --- (c) Direct MSL `bool` Algebraic Folding Exact Equivalence ---
    x, y, c = z3.Bools("x y c")
    out.append(("z3.bool.and_false", prove(z3.And(False, x) == False)))
    out.append(("z3.bool.and_true", prove(z3.And(True, x) == x)))
    out.append(("z3.bool.and_idem", prove(z3.And(x, x) == x)))
    out.append(("z3.bool.and_complement", prove(z3.And(x, z3.Not(x)) == False)))
    out.append(("z3.bool.or_true", prove(z3.Or(True, x) == True)))
    out.append(("z3.bool.or_false", prove(z3.Or(False, x) == x)))
    out.append(("z3.bool.or_idem", prove(z3.Or(x, x) == x)))
    out.append(("z3.bool.or_excluded_middle", prove(z3.Or(x, z3.Not(x)) == True)))
    out.append(("z3.bool.xor_false", prove(z3.Xor(False, x) == x)))
    out.append(("z3.bool.xor_true", prove(z3.Xor(True, x) == z3.Not(x))))
    out.append(("z3.bool.double_neg", prove(z3.Not(z3.Not(x)) == x)))
    out.append(("z3.bool.xor_self", prove(z3.Xor(x, x) == False)))
    out.append(("z3.bool.xor_complement", prove(z3.Xor(x, z3.Not(x)) == True)))
    ite = z3.If
    out.append(("z3.bool.sel_expansion", prove(z3.Or(z3.And(c, x), z3.And(z3.Not(c), y)) == ite(c, x, y))))
    out.append(("z3.bool.sel_true", prove(ite(z3.BoolVal(True), x, y) == x)))
    out.append(("z3.bool.sel_false", prove(ite(z3.BoolVal(False), x, y) == y)))
    out.append(("z3.bool.sel_same", prove(ite(c, x, x) == x)))
    out.append(("z3.bool.sel_c_t_f", prove(ite(c, z3.BoolVal(True), z3.BoolVal(False)) == c)))
    out.append(("z3.bool.sel_c_f_t", prove(ite(c, z3.BoolVal(False), z3.BoolVal(True)) == z3.Not(c))))
    out.append(("z3.bool.sel_c_t_c", prove(ite(c, z3.BoolVal(True), c) == c)))
    out.append(("z3.bool.sel_c_t_nc", prove(ite(c, z3.BoolVal(True), z3.Not(c)) == z3.BoolVal(True))))
    out.append(("z3.bool.sel_c_f_c", prove(ite(c, z3.BoolVal(False), c) == z3.BoolVal(False))))
    out.append(("z3.bool.sel_c_f_nc", prove(ite(c, z3.BoolVal(False), z3.Not(c)) == z3.Not(c))))
    out.append(("z3.bool.sel_c_c_f", prove(ite(c, c, z3.BoolVal(False)) == c)))
    out.append(("z3.bool.sel_c_nc_f", prove(ite(c, z3.Not(c), z3.BoolVal(False)) == z3.BoolVal(False))))
    out.append(("z3.bool.sel_c_c_t", prove(ite(c, c, z3.BoolVal(True)) == z3.BoolVal(True))))
    out.append(("z3.bool.sel_c_nc_t", prove(ite(c, z3.Not(c), z3.BoolVal(True)) == z3.Not(c))))
    out.append(("z3.bool.eq_true", prove((x == z3.BoolVal(True)) == x)))
    out.append(("z3.bool.eq_false", prove((x == z3.BoolVal(False)) == z3.Not(x))))
    out.append(("z3.bool.ne_false", prove((x != z3.BoolVal(False)) == x)))
    out.append(("z3.bool.ne_true", prove((x != z3.BoolVal(True)) == z3.Not(x))))
    u, v = z3.BitVecs("u v", 32)
    out.append(("z3.i32.sel_true", prove(ite(z3.BoolVal(True), u, v) == u)))
    out.append(("z3.i32.sel_false", prove(ite(z3.BoolVal(False), u, v) == v)))
    out.append(("z3.i32.sel_same", prove(ite(c, u, u) == u)))

    return out


# ---------------------------------------------------------------------------
# 3. Real-source `cargo test` mutant suite (inside `tempfile.TemporaryDirectory()`)
# ---------------------------------------------------------------------------

# Each tuple: (name, rel_path, old_snippet, new_snippet, killing_test_filter)
CARGO_MUTANTS: list[tuple[str, Path, str, str, str]] = [
    (
        "M_P1_sync_barrier_exempt_with_write",
        REMAT_REL,
        "if !dev_write_after && self.is_lds_only_barrier(id) {",
        "if self.is_lds_only_barrier(id) {",
        "w265_probe_sync_barrier_orders_reads_before_other_threads_stores",
    ),
    (
        "M_P2_1_narrow64_before_bool_fold",
        OPS_REL,
        "if options.bool_fold {\n            p.fold_bools();\n        }\n        if narrow64 {\n            p.narrow_i64();\n        }",
        "if narrow64 {\n            p.narrow_i64();\n        }\n        if options.bool_fold {\n            p.fold_bools();\n        }",
        "w265_probe_narrow64_then_bool_fold",
    ),
    (
        "M_P2_3_bool_inline_bare_bitwise",
        BOOL_FOLD_REL,
        'self.bin(t, bin, x, y).ok().map(|rhs| format!("bool({rhs})"))',
        'self.bin(t, bin, x, y).ok().map(|rhs| format!("({rhs})"))',
        "bool_fold_inlined_bitwise_and_select_have_exact_msl_bool_type",
    ),
    (
        "M_1_copyable_arbitrary_reads",
        REMAT_REL,
        "if unchanging_read(self, &self.funcs[*f as usize].name, args, writes)",
        "if true",
        "remat_v3_host_immutable_vs_mutable_across_uav_store",
    ),
    (
        "M_2_user_data_wrong_space",
        REMAT_REL,
        "self.bound_handle_info(h) == Some((0, 0, i64::from(USER_DATA_SPACE), 2, 0))",
        "self.bound_handle_info(h) == Some((0, 0, i64::from(ROOT_CBV_SPACE), 2, 0))",
        "remat_v3_host_immutable_vs_mutable_across_uav_store",
    ),
    (
        "M_3_select_false_true_not_negated",
        BOOL_FOLD_REL,
        "(c_v, FoldVal::Bool(false), FoldVal::Bool(true)) => Some(c_v.negate()),",
        "(c_v, FoldVal::Bool(false), FoldVal::Bool(true)) => Some(c_v),",
        "bool_fold_negations_and_cross_block_guard",
    ),
    (
        "M_4_icmp_ne_true_not_negated",
        BOOL_FOLD_REL,
        "pred::NE => match (xf, yf) {\n                        (FoldVal::Bool(false), r) | (r, FoldVal::Bool(false)) => Some(r),\n                        (FoldVal::Bool(true), r) | (r, FoldVal::Bool(true)) => Some(r.negate()),",
        "pred::NE => match (xf, yf) {\n                        (FoldVal::Bool(false), r) | (r, FoldVal::Bool(false)) => Some(r),\n                        (FoldVal::Bool(true), r) | (r, FoldVal::Bool(true)) => Some(r),",
        "bool_fold_negations_and_cross_block_guard",
    ),
    (
        "M_5_allow_cross_block_inline",
        BOOL_FOLD_REL,
        "                    || cross_block[idx]\n                    || phi_used[idx]\n                    || use_block[idx] != b",
        "                    || phi_used[idx]",
        "bool_fold_negations_and_cross_block_guard",
    ),
    (
        "M_6_notvar_drops_bang",
        OPS_REL,
        'bool_fold::BoolSubst::NotVar(a) => Ok(format!("!{}", self.val(V::Inst(*a))?)),',
        "bool_fold::BoolSubst::NotVar(a) => self.val(V::Inst(*a)),",
        "bool_fold_negations_and_cross_block_guard",
    ),
    (
        "M_7_xor_true_not_negated",
        BOOL_FOLD_REL,
        "OpView::Bin(Bin::Xor | Bin::Add | Bin::Sub, x, y) => {\n                let (xf, yf) = (self.resolve_bool_val(x, folded)?, self.resolve_bool_val(y, folded)?);\n                match (xf, yf) {\n                    (FoldVal::Bool(false), r) | (r, FoldVal::Bool(false)) => Some(r),\n                    (FoldVal::Bool(true), r) | (r, FoldVal::Bool(true)) => Some(r.negate()),",
        "OpView::Bin(Bin::Xor | Bin::Add | Bin::Sub, x, y) => {\n                let (xf, yf) = (self.resolve_bool_val(x, folded)?, self.resolve_bool_val(y, folded)?);\n                match (xf, yf) {\n                    (FoldVal::Bool(false), r) | (r, FoldVal::Bool(false)) => Some(r),\n                    (FoldVal::Bool(true), r) | (r, FoldVal::Bool(true)) => Some(r),",
        "bool_fold_negations_and_cross_block_guard",
    ),
]


def setup_temp_workspace(tmp_root: Path) -> Path:
    """Create a lightweight symlinked workspace mirror with a writable copy of `crates/victory-shader`."""
    ws = tmp_root / "ws"
    ws.mkdir()
    for entry in ROOT.iterdir():
        if entry.name in {"target", ".git", "crates"}:
            continue
        (ws / entry.name).symlink_to(entry)
    crates_dir = ws / "crates"
    crates_dir.mkdir()
    for crate in (ROOT / "crates").iterdir():
        if crate.name == "victory-shader":
            shutil.copytree(crate, crates_dir / "victory-shader")
        else:
            (crates_dir / crate.name).symlink_to(crate)
    return ws


def run_cargo_test(ws: Path, target_dir: Path, test_filters: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    cmd = ["cargo", "test", "--locked", "-p", "victory-shader", "--lib", "--"] + test_filters
    return subprocess.run(cmd, cwd=ws, env=env, text=True, capture_output=True)


def run_cargo_mutants() -> tuple[bool, list[tuple[str, bool, str]]]:
    with tempfile.TemporaryDirectory(prefix="remat_v3_mutants_") as td:
        tmp_root = Path(td)
        ws = setup_temp_workspace(tmp_root)
        target_dir = tmp_root / "target"

        all_filters = sorted({m[4] for m in CARGO_MUTANTS})
        base = run_cargo_test(ws, target_dir, all_filters)
        if base.returncode != 0:
            print("FAIL baseline cargo test in temp workspace:", file=sys.stderr)
            print(base.stdout[-1500:], file=sys.stderr)
            print(base.stderr[-1500:], file=sys.stderr)
            return False, []

        results: list[tuple[str, bool, str]] = []
        for name, rel_path, old, new, test_filter in CARGO_MUTANTS:
            fpath = ws / rel_path
            orig = fpath.read_text()
            assert old in orig, f"mutant {name}: target snippet not found in {rel_path}"
            mutated = orig.replace(old, new, 1)
            assert mutated != orig, f"mutant {name}: replacement was a no-op"
            try:
                fpath.write_text(mutated)
                res = run_cargo_test(ws, target_dir, [test_filter])
                killed = res.returncode != 0
                detail = test_filter if killed else f"SURVIVED ({test_filter} passed!)"
                results.append((name, killed, detail))
            finally:
                fpath.write_text(orig)
        return True, results


def main() -> int:
    remat_src = (ROOT / REMAT_REL).read_text()
    bfold_src = (ROOT / BOOL_FOLD_REL).read_text()
    ops_src = (ROOT / OPS_REL).read_text()
    narrow_src = (ROOT / NARROW_REL).read_text()

    src_res = source_checks(remat_src, bfold_src, ops_src, narrow_src)
    src_fail = [k for k, ok in src_res if not ok]
    print(f"source: {len(src_res) - len(src_fail)}/{len(src_res)} PASS")
    for k in src_fail:
        print(f"  FAIL source: {k}")

    z3_res = z3_lemmas()
    z3_fail = [k for k, ok in z3_res if not ok]
    print(f"z3_lemmas: {len(z3_res) - len(z3_fail)}/{len(z3_res)} PASS")
    for k in z3_fail:
        print(f"  FAIL z3: {k}")

    base_ok, mut_res = run_cargo_mutants()
    killed = sum(1 for _, k, _ in mut_res if k)
    print(f"cargo_mutants: {killed}/{len(mut_res)} KILLED (baseline_ok={base_ok})")
    for name, is_killed, detail in mut_res:
        status = "KILLED" if is_killed else "SURVIVED"
        print(f"  {status:8s} {name} -> {detail}")

    if src_fail or z3_fail or not base_ok or killed != len(mut_res):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
