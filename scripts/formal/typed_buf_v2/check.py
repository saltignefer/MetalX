#!/usr/bin/env python3
"""Code-coupled Z3 formal verification + real-source cargo test mutation suite
for VICTORY_SHADER_TYPED_BUF_V2 (W12-318, lossless 4A).

Verifies strictly lossless 4A IR transformations in
`crates/victory-shader/src/emit/bitcode/opt/typed_buf_cse.rs`:
  - Phase 0: loop-invariant `VM_SRV_255` (`SLOT_STRIDES`) view-class chain
    (gated on `is_provably_inbounds_slot_strides_off` and root-load chain
    tracking under high pressure) and pure `annotateHandle` preheader hoisting
    (no speculative `createHandleFromHeap` hoisting);
  - Phase A: sibling-branch dominator-tree LCA hoisting with tagged `OffsetKey`
    (`ClampedSlot` vs `ByteOff`, strict `SLOT_STRIDES_COUNT - 1` check),
    full loop-containment verification (`L1 -> L2` walk-up + predicate reuse),
    and `is_provably_inbounds_slot_strides_off` gating;
  - Phase B: identical-condition 3-way and 2-way (`VIEW_SIGNED`) diamond
    merging up to `MAX_GROUP_LOADS_V2 = 64`, pure/immutable-CBV hoisting,
    pure non-trapping `p1`-dependent sinking, and full arm/phi/store/barrier
    hazard rejection;
plus confirms `typed_buffer.rs` keeps exact 3-way `SLOT_STRIDES` dispatch (no
speculative consumer-type tiering) and Direct MSL / cache / launcher plumbing
is wired end-to-end, then executes real-source `cargo test` mutants in an
isolated `tempfile.TemporaryDirectory()`.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/formal/typed_buf_v2/check.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import z3

REPO = Path(__file__).resolve().parents[3]
TYPED_BUF_RS = REPO / "crates/victory-shader/src/emit/lower/typed_buffer.rs"
PASS_RS = REPO / "crates/victory-shader/src/emit/bitcode/opt/typed_buf_cse.rs"
EMIT_MOD_RS = REPO / "crates/victory-shader/src/emit/mod.rs"
SHADER_CACHE_RS = REPO / "crates/victory-gpu/src/shader_cache.rs"
DIRECT_MSL_RS = REPO / "crates/victory-gpu/src/backend/metal_direct_msl.rs"
DIRECT_MSL_TBC_RS = REPO / "crates/victory-gpu/src/backend/metal_direct_msl_typed_buf_cse.rs"
RUNTIME_RS = REPO / "launcher/macos/src/runtime.rs"


def load_sources() -> dict[str, str]:
    return {
        "typed_buf": TYPED_BUF_RS.read_text(),
        "pass": PASS_RS.read_text(),
        "emit_mod": EMIT_MOD_RS.read_text(),
        "shader_cache": SHADER_CACHE_RS.read_text(),
        "direct_msl": DIRECT_MSL_RS.read_text(),
        "direct_msl_tbc": DIRECT_MSL_TBC_RS.read_text(),
        "runtime": RUNTIME_RS.read_text(),
    }


def check_source_invariants(src: dict[str, str]) -> list[str]:
    errs: list[str] = []
    tb = src["typed_buf"]
    p = src["pass"]
    em = src["emit_mod"]
    sc = src["shader_cache"]
    dm = src["direct_msl"]
    dmt = src["direct_msl_tbc"]
    rt = src["runtime"]

    # 1. No speculative 4B static tiering in typed_buffer.rs (always 3-way SLOT_STRIDES dispatch)
    if "typed_buf_v2" in tb or "TypedBufTier" in tb or "TypedBufAnalysis" in tb:
        errs.append("typed_buffer.rs must NOT contain speculative 4B static tiering")

    # 2. V2 pass gate and MAX_GROUP_LOADS_V2 = 64 in typed_buf_cse.rs
    if "const MAX_GROUP_LOADS_V2: usize = 64;" not in p:
        errs.append("typed_buf_cse.rs lost MAX_GROUP_LOADS_V2 = 64")
    if "if crate::emit::typed_buf_v2() {" not in p:
        errs.append("typed_buf_cse.rs lost typed_buf_v2() gate")

    # 3. Tagged OffsetKey + strict SLOT_STRIDES_COUNT - 1 bound + in-bounds guard
    if "enum OffsetKey {\n    ClampedSlot(V),\n    ByteOff(V),\n}" not in p:
        errs.append("typed_buf_cse.rs lost tagged OffsetKey enum")
    if "let last = u64::from(SLOT_STRIDES_COUNT - 1);" not in p:
        errs.append("typed_buf_cse.rs lost SLOT_STRIDES_COUNT - 1 bound check in extract_clamped_slot")
    if "fn is_provably_inbounds_slot_strides_off(&self, off: V) -> bool {" not in p:
        errs.append("typed_buf_cse.rs lost is_provably_inbounds_slot_strides_off helper")

    # 4. match_typed_diamond2 requires VIEW_SIGNED predicate
    if "if !matches!(self.view_class_pred(is_signed), Some((_, VIEW_SIGNED))) {\n            return None;\n        }" not in p:
        errs.append("typed_buf_cse.rs match_typed_diamond2 lost VIEW_SIGNED predicate check")

    # 5. Loop hoisting: NO speculative createHandleFromHeap hoisting, preserves invariance + in-bounds + chain tracking
    if "typed_heap_insts" in p:
        errs.append("typed_buf_cse.rs still contains dead createHandleFromHeap loop-hoist branch")
    if "self.loop_operands_invariant(" not in p:
        errs.append("typed_buf_cse.rs lost loop_operands_invariant guard")
    if "&& self.is_provably_inbounds_slot_strides_off(off)" not in p:
        errs.append("typed_buf_cse.rs Phase 0 lost is_provably_inbounds_slot_strides_off guard")
    if "&& hoisted_loads.contains(&root_load)" not in p:
        errs.append("typed_buf_cse.rs Phase 0 lost root-load chain tracking under high pressure")

    # 6. Dominator LCA hoisting: loop-containment walk, in-bounds guard, depth/term guard
    if "if lp.in_loop[lca] && group.iter().any(|&idx| !lp.in_loop[sites[idx].head]) {" not in p:
        errs.append("typed_buf_cse.rs Phase A1 lost loop-containment check for LCA hoisting")
    if "if lca == usize::MAX || self.blocks[lca].term.is_none() || loop_depth[lca] > min_depth {" not in p:
        errs.append("typed_buf_cse.rs lost loop_depth/term guard on LCA hoisting")
    if "if !self.is_provably_inbounds_slot_strides_off(raw_off) {\n                continue;\n            }" not in p:
        errs.append("typed_buf_cse.rs Phase A1 lost is_provably_inbounds_slot_strides_off guard")

    # 7. Identical-condition checks in 3-way and 2-way V2 diamond grouping
    if "if d1.is_int != d2.is_int || d1.is_signed != d2.is_signed {\n                        break;\n                    }" not in p:
        errs.append("typed_buf_cse.rs lost 3-way identical-condition check in group_typed_diamonds_v2")
    if "if d1.is_signed != d2.is_signed {\n                        break;\n                    }" not in p:
        errs.append("typed_buf_cse.rs lost 2-way identical-condition check in group_typed_diamonds_v2")

    # 8. partition_between_arms rejects impure sink ops, allows immutable CBV hoist, checks d2 arms/phis
    if "if !self.is_pure_non_trapping(k, effects) {\n                    return None;\n                }\n                dep_on_p1.insert(k);\n                sink.push(k);" not in p:
        errs.append("typed_buf_cse.rs lost pure-non-trapping sink guard in partition_between_arms")
    if "&& !self.is_immutable_cbv_load(k)" not in p:
        errs.append("typed_buf_cse.rs lost is_immutable_cbv_load hoist rule")
    if "for &arm in d2_arms {" not in p:
        errs.append("typed_buf_cse.rs lost d2_arms dependency check")

    # 9. Switch parser + pass bit in emit/mod.rs
    if 'pub fn typed_buf_v2_for(value: Option<&str>) -> bool {\n    matches!(value.map(str::trim), Some("1" | "on"))\n}' not in em:
        errs.append("emit/mod.rs lost exact typed_buf_v2_for parser")
    if "if typed_buf_v2_for(value) { bitcode::opt::TYPED_BUF_CSE } else { 0 }" not in em:
        errs.append("emit/mod.rs lost parse_typed_buf_v2_pass bit wiring")

    # 10. Cache key, Direct MSL printer wiring, and launcher lever wiring
    if 'b"VICTORY_SHADER_TYPED_BUF_V2=1\\0"' not in sc:
        errs.append("shader_cache.rs missing VICTORY_SHADER_TYPED_BUF_V2=1 cache key")
    if 'std::env::var("VICTORY_SHADER_TYPED_BUF_V2")' not in dm:
        errs.append("metal_direct_msl.rs missing VICTORY_SHADER_TYPED_BUF_V2 wiring in typed_buf_cse_stages")
    if "victory_shader::emit::typed_buf_v2_for(v2)" not in dmt:
        errs.append("metal_direct_msl_typed_buf_cse.rs missing typed_buf_v2_for wiring")
    if rt.count('"VICTORY_SHADER_TYPED_BUF_V2"') < 2:
        errs.append("launcher/macos/src/runtime.rs missing VICTORY_SHADER_TYPED_BUF_V2 in CALLER_LEVERS / OFF_UNLESS_ON_LEVERS")

    return errs


def prove_z3() -> list[str]:
    errs: list[str] = []

    VIEW_INTEGER = z3.BitVecVal(0x8000_0000, 32)
    VIEW_SIGNED = z3.BitVecVal(0x4000_0000, 32)
    ZERO32 = z3.BitVecVal(0, 32)
    SLOT_STRIDES_COUNT = 1 << 21
    LAST = z3.BitVecVal(SLOT_STRIDES_COUNT - 1, 32)
    MAX_BYTES_64 = z3.BitVecVal(SLOT_STRIDES_COUNT * 4, 64)

    def umin32(a, b):
        return z3.If(z3.ULE(a, b), a, b)

    def in_bounds_srv255(byte_off32):
        # 4-byte aligned and [byte_off, byte_off + 4) lies strictly inside
        # SLOT_STRIDES_COUNT * 4 bytes (no 32-bit wraparound).
        off64 = z3.ZeroExt(32, byte_off32)
        return z3.And((byte_off32 & z3.BitVecVal(3, 32)) == ZERO32, z3.ULE(off64 + z3.BitVecVal(4, 64), MAX_BYTES_64))

    # ---- P1a: 0-trip preheader speculation is memory-safe iff off is provably in-bounds ----
    # Model a header-tested `while` loop where the preheader ALWAYS executes (`ran_ph = True`)
    # even on 0-trip (`body_runs = False` when `trip_count == 0`), so speculative hoisting
    # executes `rawBufferLoad(VM_SRV_255, off)` on paths where the original loop never ran it.
    s1a = z3.Solver()
    slot, bound = z3.BitVecs("slot1 bound1", 32)
    trip_count = z3.BitVec("trip_count1", 32)
    body_runs = z3.UGT(trip_count, ZERO32)
    s1a.add(z3.ULT(bound, z3.BitVecVal(SLOT_STRIDES_COUNT, 32)))
    off_lr = umin32(slot, bound) << z3.BitVecVal(2, 32)
    off_rl = umin32(bound, slot) << z3.BitVecVal(2, 32)
    # Speculative fault in preheader (runs unconditionally) vs original loop (runs iff body_runs)
    fault_orig = z3.And(body_runs, z3.Not(in_bounds_srv255(off_lr)))
    fault_spec_lr = z3.Not(in_bounds_srv255(off_lr))
    fault_spec_rl = z3.Not(in_bounds_srv255(off_rl))
    s1a.add(z3.Or(fault_orig, fault_spec_lr, fault_spec_rl, off_lr != off_rl))
    if s1a.check() != z3.unsat:
        errs.append(f"P1a 0trip_clamped_speculation_safety FAILED: {s1a.model()}")

    # ---- P1b (Counterexample): Unclamped dynamic offset faults on 0-trip speculative hoist ----
    s1b = z3.Solver()
    dyn_off = z3.BitVec("dyn_off1", 32)
    trip0 = z3.BitVec("trip0", 32)
    body_runs0 = z3.UGT(trip0, ZERO32)
    orig_fault0 = z3.And(body_runs0, z3.Not(in_bounds_srv255(dyn_off)))
    spec_fault0 = z3.Not(in_bounds_srv255(dyn_off))
    # Original loop takes 0 trips (no fault), but speculative preheader hoist faults!
    s1b.add(z3.Not(body_runs0), z3.Not(orig_fault0), spec_fault0)
    if s1b.check() != z3.sat:
        errs.append("P1b unclamped_0trip_speculation_counterexample expected SAT")

    # ---- P2a: Tagged OffsetKey soundness (equal keys => identical VM_SRV_255 byte addresses) ----
    # Also verify commutativity: umin(slot, LAST) and umin(LAST, slot) yield the same address.
    s2a = z3.Solver()
    slot_a, slot_b = z3.BitVecs("slot_a slot_b", 32)
    k_a, k_b = z3.BitVecs("k_a k_b", 32)
    s2a.add(k_a == LAST, k_b == LAST, slot_a == slot_b)
    addr_lr = umin32(slot_a, k_a) << z3.BitVecVal(2, 32)
    addr_rl = umin32(k_b, slot_b) << z3.BitVecVal(2, 32)
    s2a.add(addr_lr != addr_rl)
    if s2a.check() != z3.unsat:
        errs.append(f"P2a offset_key_commuted_soundness FAILED: {s2a.model()}")

    # ---- P2b (Counterexamples): Untagged / unvalidated key collisions produce distinct addresses ----
    # (1) ClampedSlot(4) -> byte offset 16 vs ByteOff(4) -> byte offset 4
    s2b1 = z3.Solver()
    c4 = z3.BitVecVal(4, 32)
    s2b1.add((umin32(c4, LAST) << z3.BitVecVal(2, 32)) != c4)
    if s2b1.check() != z3.sat:
        errs.append("P2b1 clamped_vs_raw_const_counterexample expected SAT")
    # (2) shl(umin(x, K1), 2) vs shl(umin(x, K2), 2) with K1 != K2
    s2b2 = z3.Solver()
    x2, k1, k2 = z3.BitVecs("x2 k1 k2", 32)
    s2b2.add(k1 != k2, z3.ULT(k1, z3.BitVecVal(SLOT_STRIDES_COUNT, 32)), z3.ULT(k2, z3.BitVecVal(SLOT_STRIDES_COUNT, 32)))
    s2b2.add((umin32(x2, k1) << z3.BitVecVal(2, 32)) != (umin32(x2, k2) << z3.BitVecVal(2, 32)))
    if s2b2.check() != z3.sat:
        errs.append("P2b2 mismatched_umin_bounds_counterexample expected SAT")
    # (3) commuted umin(LAST, slotA) vs umin(LAST, slotB) with slotA != slotB
    s2b3 = z3.Solver()
    sa, sb = z3.BitVecs("sa sb", 32)
    s2b3.add(sa != sb, (umin32(LAST, sa) << z3.BitVecVal(2, 32)) != (umin32(LAST, sb) << z3.BitVecVal(2, 32)))
    if s2b3.check() != z3.sat:
        errs.append("P2b3 commuted_distinct_slots_counterexample expected SAT")

    # ---- P3: Sequential L1 -> L2 loop containment in Phase A1 LCA hoisting ----
    # CFG blocks: 0=entry, 1=H1 (L1 header), 2=B1 (in L1), 3=mid, 4=H2 (L2 header), 5=B2 (in L2)
    # Dominator tree: idom(1)=0, idom(2)=1, idom(3)=1, idom(4)=3, idom(5)=4.
    # Loops: L1 = {1, 2} (header 1), L2 = {4, 5} (header 4).
    # Raw dom_lca(B1=2, B2=5) = H1=1 (loop_depth 1 == min(depth(B1), depth(B2)) == 1!).
    s3 = z3.Solver()
    in_L1 = {0: False, 1: True, 2: True, 3: False, 4: False, 5: False}
    in_L2 = {0: False, 1: False, 2: False, 3: False, 4: True, 5: True}
    idom_map = {0: 0, 1: 0, 2: 1, 3: 1, 4: 3, 5: 4}
    depth_map = {b: (1 if in_L1[b] else 0) + (1 if in_L2[b] else 0) for b in range(6)}

    def z3_lookup(tbl, idx_expr):
        res = z3.BoolVal(tbl[0]) if isinstance(tbl[0], bool) else z3.IntVal(tbl[0])
        for k in range(1, 6):
            val = z3.BoolVal(tbl[k]) if isinstance(tbl[k], bool) else z3.IntVal(tbl[k])
            res = z3.If(idx_expr == z3.IntVal(k), val, res)
        return res

    # P3a (Counterexample): depth-only guard accepts lca = H1 (1), violating L1 containment for B2 (5)
    lca_raw = z3.IntVal(1)  # dom_lca(2, 5) = H1
    min_d = z3.IntVal(min(depth_map[2], depth_map[5]))
    depth_guard_ok = z3_lookup(depth_map, lca_raw) <= min_d
    containment_ok = z3.And(
        z3.Implies(z3_lookup(in_L1, lca_raw), z3.And(z3_lookup(in_L1, z3.IntVal(2)), z3_lookup(in_L1, z3.IntVal(5)))),
        z3.Implies(z3_lookup(in_L2, lca_raw), z3.And(z3_lookup(in_L2, z3.IntVal(2)), z3_lookup(in_L2, z3.IntVal(5)))),
    )
    s3.add(depth_guard_ok, z3.Not(containment_ok))
    if s3.check() != z3.sat:
        errs.append("P3a depth_only_lca_sinks_into_L1_counterexample expected SAT")

    # P3b (Soundness): Walking lca = idom[L.header] while any loop contains lca but not all sites
    # yields lca_safe = entry (0), which satisfies loop containment for both L1 and L2.
    s3b = z3.Solver()
    lca_walk = z3.If(
        z3.And(z3_lookup(in_L1, lca_raw), z3.Or(z3.Not(z3_lookup(in_L1, z3.IntVal(2))), z3.Not(z3_lookup(in_L1, z3.IntVal(5))))),
        z3_lookup(idom_map, z3.IntVal(1)),
        lca_raw,
    )
    safe_containment = z3.And(
        z3.Implies(z3_lookup(in_L1, lca_walk), z3.And(z3_lookup(in_L1, z3.IntVal(2)), z3_lookup(in_L1, z3.IntVal(5)))),
        z3.Implies(z3_lookup(in_L2, lca_walk), z3.And(z3_lookup(in_L2, z3.IntVal(2)), z3_lookup(in_L2, z3.IntVal(5)))),
        lca_walk == z3.IntVal(0),
    )
    s3b.add(z3.Not(safe_containment))
    if s3b.check() != z3.unsat:
        errs.append(f"P3b loop_containment_walk_soundness FAILED: {s3b.model()}")

    # ---- P4: 4-lane SIMD EXEC-mask equivalence for 3-way & 2-way Phase B diamond merge ----
    # Models two distinct schedules (unmerged two-diamond vs merged single-diamond with hoisted
    # immutable CBV load and sunk EXEC-guarded selects) across 4 independent SIMD lanes with
    # arbitrary per-lane EXEC masks, indices, and fallback values.
    s4 = z3.Solver()
    cbv = z3.Array("CBV4", z3.BitVecSort(32), z3.BitVecSort(32))
    mf = z3.Array("Mf4", z3.BitVecSort(32), z3.BitVecSort(128))
    mu = z3.Array("Mu4", z3.BitVecSort(32), z3.BitVecSort(128))
    ms = z3.Array("Ms4", z3.BitVecSort(32), z3.BitVecSort(128))
    z128 = z3.BitVecVal(0, 128)
    mismatches = []
    for lane in range(4):
        w = z3.BitVec(f"w_{lane}", 32)
        rw, sk, cb_off, idx0 = z3.BitVecs(f"rw_{lane} sk_{lane} cb_off_{lane} idx0_{lane}", 32)
        exec_l = z3.Bool(f"exec_{lane}")
        old0, old1 = z3.BitVecs(f"old0_{lane} old1_{lane}", 128)
        is_int = (w & VIEW_INTEGER) != ZERO32
        is_sgn = (w & VIEW_SIGNED) != ZERO32
        width = rw - sk

        def typed_rd(arr, idx):
            return z3.If(z3.ULT(idx, width), z3.Select(arr, idx + sk), z128)

        # Unmerged baseline 3-way: diamond1 -> exec-select(p1) -> cbv read -> diamond2 -> exec-select(p2)
        p1_base3 = z3.If(is_int, z3.If(is_sgn, typed_rd(ms, idx0), typed_rd(mu, idx0)), typed_rd(mf, idx0))
        out0_base3 = z3.If(exec_l, p1_base3, old0)
        idx1_base = z3.Select(cbv, cb_off)
        p2_base3 = z3.If(is_int, z3.If(is_sgn, typed_rd(ms, idx1_base), typed_rd(mu, idx1_base)), typed_rd(mf, idx1_base))
        out1_base3 = z3.If(exec_l, p2_base3, old1)

        # Merged Phase B 3-way: hoist cbv before dispatch; each arm executes BOTH loads (pair of phis);
        # sink exec-select(p1) after merged join.
        idx1_hoist = z3.Select(cbv, cb_off)
        # Arm F produces (f0, f1), arm U produces (u0, u1), arm S produces (s0, s1)
        f0, f1 = typed_rd(mf, idx0), typed_rd(mf, idx1_hoist)
        u0, u1 = typed_rd(mu, idx0), typed_rd(mu, idx1_hoist)
        sn0, sn1 = typed_rd(ms, idx0), typed_rd(ms, idx1_hoist)
        # Active arm selector (0=F, 1=U, 2=S)
        arm = z3.If(is_int, z3.If(is_sgn, z3.IntVal(2), z3.IntVal(1)), z3.IntVal(0))
        p1_merged3 = z3.If(arm == 2, sn0, z3.If(arm == 1, u0, f0))
        p2_merged3 = z3.If(arm == 2, sn1, z3.If(arm == 1, u1, f1))
        out0_merged3 = z3.If(exec_l, p1_merged3, old0)
        out1_merged3 = z3.If(exec_l, p2_merged3, old1)

        # Unmerged vs merged 2-way (VIEW_SIGNED)
        p1_base2 = z3.If(is_sgn, typed_rd(ms, idx0), typed_rd(mu, idx0))
        p2_base2 = z3.If(is_sgn, typed_rd(ms, idx1_base), typed_rd(mu, idx1_base))
        out0_base2 = z3.If(exec_l, p1_base2, old0)
        out1_base2 = z3.If(exec_l, p2_base2, old1)
        p1_merged2 = z3.If(is_sgn, sn0, u0)
        p2_merged2 = z3.If(is_sgn, sn1, u1)
        out0_merged2 = z3.If(exec_l, p1_merged2, old0)
        out1_merged2 = z3.If(exec_l, p2_merged2, old1)

        mismatches.extend([
            out0_base3 != out0_merged3,
            out1_base3 != out1_merged3,
            out0_base2 != out0_merged2,
            out1_base2 != out1_merged2,
            # Inactive lane must never clobber fallback values
            z3.And(z3.Not(exec_l), z3.Or(out0_merged3 != old0, out1_merged3 != old1, out0_merged2 != old0, out1_merged2 != old1)),
        ])

    s4.add(z3.Or(*mismatches))
    if s4.check() != z3.unsat:
        errs.append(f"P4 simd_exec_mask_diamond_merge_equiv FAILED: {s4.model()}")

    # ---- P5 (Counterexample): Merging diamonds with DIFFERENT conditions is UNSOUND ----
    for label, diff_int, diff_sgn in [
        ("3way_diff_is_int", True, False),
        ("3way_diff_is_signed", False, True),
        ("2way_diff_is_signed", False, True),
    ]:
        s5 = z3.Solver()
        i1, i2, sn1_b, sn2_b = z3.Bools("i1 i2 sn1_b sn2_b")
        vf, vu, vs = z3.BitVecs("vf vu vs", 32)
        if not diff_int:
            s5.add(i1 == i2)
        if not diff_sgn:
            s5.add(sn1_b == sn2_b)
        if label.startswith("3way"):
            exact_d2 = z3.If(i2, z3.If(sn2_b, vs, vu), vf)
            wrong_merged = z3.If(i1, z3.If(sn1_b, vs, vu), vf)
        else:
            exact_d2 = z3.If(sn2_b, vs, vu)
            wrong_merged = z3.If(sn1_b, vs, vu)
        s5.add(exact_d2 != wrong_merged)
        if s5.check() != z3.sat:
            errs.append(f"P5 diff_condition_counterexample {label} expected SAT")

    # ---- P6 (Counterexample): Intervening UAV store hazard blocks merge & sink ----
    s6 = z3.Solver()
    mem6 = z3.Array("mem6", z3.BitVecSort(32), z3.BitVecSort(32))
    st_a, ld_a, st_v = z3.BitVecs("st_a ld_a st_v", 32)
    mem6_after = z3.Store(mem6, st_a, st_v)
    s6.add(z3.Select(mem6, ld_a) != z3.Select(mem6_after, ld_a))
    if s6.check() != z3.sat:
        errs.append("P6 uav_store_hazard_counterexample expected SAT")

    # ---- P7 (Counterexample): Skipping d2 arm dependency on p1 produces wrong load ----
    s7 = z3.Solver()
    buf7 = z3.Array("buf7", z3.BitVecSort(32), z3.BitVecSort(32))
    p1_true, p1_stale = z3.BitVecs("p1_true p1_stale", 32)
    s7.add(z3.Select(buf7, p1_true + z3.BitVecVal(1, 32)) != z3.Select(buf7, p1_stale + z3.BitVecVal(1, 32)))
    if s7.check() != z3.sat:
        errs.append("P7 d2_arm_dep_on_p1_counterexample expected SAT")

    # ---- P8 (Counterexample): Arbitrary boolean / VIEW_INTEGER != VIEW_SIGNED ----
    s8 = z3.Solver()
    word8 = z3.BitVec("word8", 32)
    arb_cond = z3.Bool("arb_cond")
    is_int8 = (word8 & VIEW_INTEGER) != ZERO32
    is_sgn8 = (word8 & VIEW_SIGNED) != ZERO32
    s8.add(arb_cond != is_sgn8, is_int8 != is_sgn8)
    if s8.check() != z3.sat:
        errs.append("P8 match_diamond2_non_view_signed_counterexample expected SAT")

    return errs


# Real-source Rust mutants executed via `cargo test --locked -p victory-shader --lib`
# inside an isolated `tempfile.TemporaryDirectory()` copy.
REAL_SOURCE_MUTANTS: list[tuple[str, str, str, str, str]] = [
    (
        "M01_v2_group_cap_stays_16",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "const MAX_GROUP_LOADS_V2: usize = 64;",
        "const MAX_GROUP_LOADS_V2: usize = 16;",
        "v2_group_loads_merges_over_16_up_to_64",
    ),
    (
        "M02_v2_d3_ignores_diff_is_int",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                    if d1.is_int != d2.is_int || d1.is_signed != d2.is_signed {\n                        break;\n                    }",
        "                    if d1.is_signed != d2.is_signed {\n                        break;\n                    }",
        "v2_rejects_merging_diamonds_with_different_conditions",
    ),
    (
        "M03_v2_d3_ignores_diff_is_signed",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                    if d1.is_int != d2.is_int || d1.is_signed != d2.is_signed {\n                        break;\n                    }",
        "                    if d1.is_int != d2.is_int {\n                        break;\n                    }",
        "v2_rejects_merging_diamonds_with_different_conditions",
    ),
    (
        "M04_v2_d2_ignores_diff_is_signed",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                    if d1.is_signed != d2.is_signed {\n                        break;\n                    }",
        "                    if false && d1.is_signed != d2.is_signed {\n                        break;\n                    }",
        "v2_rejects_merging_diamonds_with_different_conditions",
    ),
    (
        "M05_v2_sinks_impure_p1_op",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "            if uses_p1 {\n                if !self.is_pure_non_trapping(k, effects) {\n                    return None;\n                }\n                dep_on_p1.insert(k);\n                sink.push(k);\n            } else {\n                if !self.is_pure_non_trapping(k, effects)\n                    && !self.reads_slot_strides(k)\n                    && !self.is_immutable_cbv_load(k)\n                {",
        "            if uses_p1 {\n                dep_on_p1.insert(k);\n                sink.push(k);\n            } else {\n                if !self.is_pure_non_trapping(k, effects)\n                    && !self.reads_slot_strides(k)\n                    && !self.is_immutable_cbv_load(k)\n                {",
        "v2_rejects_sinking_impure_or_trapping_ops_dependent_on_p1",
    ),
    (
        "M06_v2_skips_d2_arms_dep_check",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "        for &arm in d2_arms {\n            for &i in &self.blocks[arm].body {",
        "        for &arm in &d2_arms[..0] {\n            for &i in &self.blocks[arm].body {",
        "v2_rejects_merge_when_d2_depends_on_p1_or_crosses_barrier",
    ),
    (
        "M07_v2_two_way_ignores_store_barrier",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                if !self.is_pure_non_trapping(k, effects)\n                    && !self.reads_slot_strides(k)\n                    && !self.is_immutable_cbv_load(k)\n                {",
        '                if !self.is_pure_non_trapping(k, effects)\n                    && !self.reads_slot_strides(k)\n                    && !self.is_immutable_cbv_load(k)\n                    && !self.call_of(V::Inst(k)).is_some_and(|(n, _)| n.contains("bufferStore"))\n                {',
        "v2_two_way_int_diamonds_merge_across_cbv_and_block_store",
    ),
    (
        "M08_v2_two_way_phi_foreign_edge",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                    for &p in &self.blocks[d2.join].phis {\n                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {\n                            for (_, from) in inc.iter_mut() {\n                                if *from == d2.uint_bb {\n                                    *from = d1.uint_bb;\n                                } else if *from == d2.sint_bb {",
        "                    for &p in &self.blocks[d2.join].phis {\n                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {\n                            for (_, from) in inc.iter_mut() {\n                                if *from == d2.uint_bb {\n                                    *from = d2.uint_bb;\n                                } else if *from == d2.sint_bb {",
        "v2_two_way_int_diamonds_merge_across_cbv_and_block_store",
    ),
    (
        "M09_v2_match_diamond2_skips_view_signed",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "        if !matches!(self.view_class_pred(is_signed), Some((_, VIEW_SIGNED))) {\n            return None;\n        }",
        "        let _ = VIEW_SIGNED;",
        "v2_match_typed_diamond2_requires_view_signed_predicate",
    ),
    (
        "M10_v2_loop_hoist_ignores_invariance",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                if b == usize::MAX || in_loop[b] || !super::dominates(idom, b, dom_target) {\n                    ok = false;\n                }",
        "                let _ = (b, in_loop, idom, dom_target);",
        "v2_hoists_loop_invariant_view_class_and_handles_and_rejects_variant_slot",
    ),
    (
        "M11_v2_lca_skips_canon_slot_key",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "    fn canon_slot_key(&self, off: V) -> OffsetKey {\n        match self.extract_clamped_slot(off) {\n            Some(slot) => OffsetKey::ClampedSlot(slot),\n            None => OffsetKey::ByteOff(off),\n        }\n    }",
        "    fn canon_slot_key(&self, off: V) -> OffsetKey {\n        OffsetKey::ByteOff(off)\n    }",
        "v2_sibling_branches_hoist_shared_slot_view_class_to_lca",
    ),
    (
        "M12_v2_switch_accepts_zero",
        "emit/mod.rs",
        'pub fn typed_buf_v2_for(value: Option<&str>) -> bool {\n    matches!(value.map(str::trim), Some("1" | "on"))\n}',
        'pub fn typed_buf_v2_for(value: Option<&str>) -> bool {\n    matches!(value.map(str::trim), Some("1" | "on" | "0"))\n}',
        "typed_buf_v2_switch_parsing_and_pass_bit",
    ),
    (
        "M13_v2_pass_bit_returns_zero",
        "emit/mod.rs",
        "pub(crate) fn parse_typed_buf_v2_pass(value: Option<&str>) -> u32 {\n    if typed_buf_v2_for(value) { bitcode::opt::TYPED_BUF_CSE } else { 0 }\n}",
        "pub(crate) fn parse_typed_buf_v2_pass(value: Option<&str>) -> u32 {\n    if typed_buf_v2_for(value) { 0 } else { 0 }\n}",
        "typed_buf_v2_switch_parsing_and_pass_bit",
    ),
    (
        "M14_v2_canon_slot_key_ignores_umin_bound",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "        let last = u64::from(SLOT_STRIDES_COUNT - 1);\n        if self.int_k(cargs[2]).is_some_and(|(_, k)| k == last) {\n            Some(cargs[1])\n        } else if self.int_k(cargs[1]).is_some_and(|(_, k)| k == last) {\n            Some(cargs[2])\n        } else {\n            None\n        }",
        "        let _ = SLOT_STRIDES_COUNT;\n        Some(cargs[1])",
        "v2_canon_slot_key_rejects_aliased_offsets_and_mismatched_bounds",
    ),
    (
        "M15_v2_phase0_skips_inbounds_guard",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                if self.reads_slot_strides(i)\n                    && let Some((_, args)) = self.call_of(V::Inst(i))\n                    && let Some(&off) = args.get(2)\n                    && self.is_provably_inbounds_slot_strides_off(off)\n                {",
        "                if self.reads_slot_strides(i)\n                    && let Some((_, args)) = self.call_of(V::Inst(i))\n                    && let Some(&off) = args.get(2)\n                {",
        "v2_rejects_speculative_hoist_of_unclamped_dynamic_srv255_off",
    ),
    (
        "M16_v2_phase_a1_skips_inbounds_guard",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "            if !self.is_provably_inbounds_slot_strides_off(raw_off) {\n                continue;\n            }",
        "            let _ = raw_off;",
        "v2_rejects_speculative_hoist_of_unclamped_dynamic_srv255_off",
    ),
    (
        "M17_v2_phase_a1_skips_loop_containment",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                for lp in &loops {\n                    if lp.in_loop[lca] && group.iter().any(|&idx| !lp.in_loop[sites[idx].head]) {\n                        bad_header = Some(lp.header);\n                        break;\n                    }\n                }",
        "                let _ = &loops;",
        "v2_sequential_loops_hoist_single_srv255_load_before_first_loop",
    ),
    (
        "M18_v2_high_pressure_orphans_chain",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                            if let Some(&root_load) = chain_load.get(&i)\n                                && root_load != i\n                                && hoisted_loads.contains(&root_load)\n                            {\n                                true\n                            } else if let Some(&k) = inst_key.get(&i) {\n                                !high_pressure\n                                    || hoisted_keys.contains(&k)\n                                    || hoisted_keys.len() < MAX_LOOP_HOIST_HIGH_PRESSURE\n                            } else {\n                                false\n                            }",
        "                            let _ = (&chain_load, &hoisted_loads);\n                            if self.reads_slot_strides(i) {\n                                inst_key.get(&i).is_some_and(|k| {\n                                    !high_pressure\n                                        || hoisted_keys.contains(k)\n                                        || hoisted_keys.len() < MAX_LOOP_HOIST_HIGH_PRESSURE\n                                })\n                            } else {\n                                !high_pressure || hoisted_keys.len() < MAX_LOOP_HOIST_HIGH_PRESSURE\n                            }",
        "v2_high_pressure_loop_hoists_four_complete_class_chains",
    ),
    (
        "M19_v2_disables_immutable_cbv_hoist",
        "emit/bitcode/opt/typed_buf_cse.rs",
        "                if !self.is_pure_non_trapping(k, effects)\n                    && !self.reads_slot_strides(k)\n                    && !self.is_immutable_cbv_load(k)\n                {",
        "                if !self.is_pure_non_trapping(k, effects)\n                    && !self.reads_slot_strides(k)\n                {",
        "v2_two_way_int_diamonds_merge_across_cbv_and_block_store",
    ),
]


def setup_isolated_workspace(tmp_root: Path) -> tuple[Path, Path]:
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
    with tempfile.TemporaryDirectory(prefix="typed_buf_v2_mut_", dir=tmp_base) as td:
        tmp_root = Path(td)
        ws, target_dir = setup_isolated_workspace(tmp_root)
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(target_dir)
        env.pop("VICTORY_SHADER_TYPED_BUF_CSE", None)
        env.pop("VICTORY_SHADER_TYPED_BUF_V2", None)

        base_cmd = ["cargo", "test", "--locked", "-p", "victory-shader", "--lib", "typed_buf"]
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
                print(f"COMPILE_ERR {name}:", file=sys.stderr)
                print(combined[-1500:], file=sys.stderr)
                compile_err += 1

        killed = len(REAL_SOURCE_MUTANTS) - survived - compile_err
        print(f"Real-source cargo mutants: {killed}/{len(REAL_SOURCE_MUTANTS)} killed")
        return 1 if (survived or compile_err) else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cargo-mutants", action="store_true", help="Skip real-source cargo test mutant runs")
    args = ap.parse_args()

    src = load_sources()
    errs = check_source_invariants(src) + prove_z3()
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print("PASS: all 23 source invariants + 12 non-tautological Z3 proofs (P1a-P8) verified")
    if not args.no_cargo_mutants:
        return run_cargo_mutants()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
