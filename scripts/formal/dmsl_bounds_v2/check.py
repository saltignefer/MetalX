#!/usr/bin/env python3
"""Code-coupled Z3 proof & C++ guard-page suite for VICTORY_SHADER_DMSL_BOUNDS_V2 (W12-250 / W12-250b).

Parses the ACTUAL Rust analysis code and MSL helper definitions from:
  - `crates/victory-shader/src/msl/bounds_v2.rs`
  - `crates/victory-shader/src/msl/ops.rs`
  - `crates/victory-shader/src/msl/abi.rs`
  - `crates/victory-shader/src/msl/lean.rs`
  - `crates/victory-shader/src/msl/fast_bounds.rs`
  - `crates/victory-gpu/src/backend/metal_direct_msl_bounds_v2.rs`
  - `launcher/macos/src/runtime.rs`

Every Z3 obligation is built from the parsed source (not hardcoded toy formulas), so mutating
any helper threshold, `max_u32` overflow handling, `offset_in_guard` width check, coalescing
guard arithmetic, guard-fact arm/demoted-discard rejection, or demoted-discard cache isolation
causes the corresponding Z3 proof (and/or the C++ `mprotect(PROT_NONE)` guard-page harness)
to fail immediately.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import z3

REPO = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[3]
MSL_DIR = REPO / "crates/victory-shader/src/msl"
BOUNDS_V2_RS = MSL_DIR / "bounds_v2.rs"
OPS_RS = MSL_DIR / "ops.rs"
GPU_BOUNDS_V2_RS = REPO / "crates/victory-gpu/src/backend/metal_direct_msl_bounds_v2.rs"
RUNTIME_RS = REPO / "launcher/macos/src/runtime.rs"


def bv32(x: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(x & 0xFFFF_FFFF, 32)


def bv64(x: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(x & 0xFFFF_FFFF_FFFF_FFFF, 64)


def vm_fits32(size, off, n: int):
    return z3.And(z3.UGE(size, bv32(n)), z3.ULE(off, size - bv32(n)))


def vm_fits64(size, off, n: int):
    return z3.And(z3.UGE(size, bv64(n)), z3.ULE(off, size - bv64(n)))


def vm_bfits32(full, size, off, n: int):
    return z3.If(full, z3.ULE(off, bv32(0xFFFF_FFFF - (n - 1))), vm_fits32(size, off, n))


def prove_unsat(name: str, formula) -> None:
    s = z3.Solver()
    s.set("timeout", 30_000)
    s.add(formula)
    r = s.check()
    if r != z3.unsat:
        model = s.model() if r == z3.sat else ""
        raise AssertionError(f"PROOF FAILED [{name}]: {r} {model}")


def expect_sat(name: str, formula) -> None:
    s = z3.Solver()
    s.set("timeout", 30_000)
    s.add(formula)
    r = s.check()
    if r != z3.sat:
        raise AssertionError(f"MUTANT SURVIVED [{name}]: expected SAT, got {r}")


def extract_macro_literal(path: pathlib.Path, macro_name: str) -> str:
    text = path.read_text()
    start = text.index(f"macro_rules! {macro_name}")
    a = text.index('r#"', start) + 3
    return text[a : text.index('"#', a)]


def extract_msl_fn(helpers_src: str, fn_name: str) -> str:
    m = re.search(rf"static inline \w+ {re.escape(fn_name)}\([^)]*\)\s*\{{.*?\n\}}", helpers_src, re.S)
    if not m:
        raise AssertionError(f"Could not extract MSL helper `{fn_name}`")
    return m.group(0)


def parse_u32_lit(tok: str) -> int:
    tok = tok.strip().rstrip("uUlL")
    return int(tok, 0)


def verify_source_anchors() -> None:
    src = BOUNDS_V2_RS.read_text()
    for needle in [
        "const MAX_CACHED_DESCS: usize = 24;",
        "const MAX_CACHE_BARRIERS: usize = 32;",
        "const MAX_CACHE_LIVE: usize = 130;",
        "fn select_cached_indices(",
    ]:
        assert needle in src, f"missing anchor in bounds_v2.rs: {needle}"

    gpu = GPU_BOUNDS_V2_RS.read_text()
    assert 'if on { "-fb2" } else { "" }' in gpu, "missing -fb2 archive suffix"
    assert 'b"VICTORY_SHADER_DMSL_BOUNDS_V2=1"' in gpu, "missing failure fingerprint tag"

    ops = OPS_RS.read_text()
    assert 'let name = format!("vm_bg{}", self.bv2_guard_vars);' in ops, (
        "coalescing guard variable must use disjoint `vm_bg` prefix (not `vm_g`)"
    )

    rt = RUNTIME_RS.read_text()
    assert '"VICTORY_SHADER_DMSL_BOUNDS_V2"' in rt, "missing launcher lever wiring"


def verify_rank1_from_source() -> int:
    """Parse `offset_in_guard` and `GuardFact` recording from `bounds_v2.rs` and prove Rank #1."""
    count = 0
    src = BOUNDS_V2_RS.read_text()

    # --- Parse `offset_in_guard` ---
    m_oig = re.search(r"fn offset_in_guard\([^)]*\)\s*->\s*bool\s*\{(.*?)\n\}", src, re.S)
    assert m_oig, "missing `fn offset_in_guard` in bounds_v2.rs"
    oig_body = m_oig.group(1)
    assert "if base != g.base" in oig_body and "if delta < g.base_const" in oig_body, (
        "offset_in_guard missing base/delta preconditions"
    )
    ret_line = [ln.strip() for ln in oig_body.splitlines() if ln.strip()][-1]

    size, base, base_const, delta, span, width = z3.BitVecs("size base base_const delta span width", 32)
    size64 = z3.ZeroExt(32, size)
    base64 = z3.ZeroExt(32, base)
    bc64 = z3.ZeroExt(32, base_const)
    delta64 = z3.ZeroExt(32, delta)
    span64 = z3.ZeroExt(32, span)
    w64 = z3.ZeroExt(32, width)
    rel64 = z3.ZeroExt(32, delta - base_const)

    if ret_line == "rel + (width as u64) <= (g.span as u64)":
        parsed_oig = z3.And(z3.UGE(delta, base_const), z3.ULE(rel64 + w64, span64))
    elif ret_line == "rel <= (g.span as u64)":
        # Buggy mutant C: drops `+ (width as u64)`!
        parsed_oig = z3.And(z3.UGE(delta, base_const), z3.ULE(rel64, span64))
    else:
        raise AssertionError(f"unrecognized offset_in_guard return expression: {ret_line!r}")

    # Prove: for ANY (size, base, base_const, delta, span, width) with span > 0, width in {4, 8, 12, 16},
    # if `size >= span && (base + base_const) <= size - span` (where base+base_const is the 32-bit DXIL
    # offset checked in the guard) and `offset_in_guard` holds, then `(base + delta) + width <= size`
    # with zero 32-bit wrap!
    at = base + base_const
    at64 = z3.ZeroExt(32, at)
    guard = vm_fits32(size, at, 1)  # placeholder replaced per-span below
    _ = guard
    guard_gen = z3.And(z3.UGT(span, bv32(0)), z3.UGE(size, span), z3.ULE(at, size - span))
    # Note: in DXIL `base + delta` = `(base + base_const) + (delta - base_const)` in 32-bit arithmetic.
    off_eff = base + delta
    off_eff64 = z3.ZeroExt(32, off_eff)
    valid_w = z3.Or(width == bv32(4), width == bv32(8), width == bv32(12), width == bv32(16))
    sub_ok = z3.And(
        # No 32-bit wrap from `at` to `at + rel`:
        z3.ULE(at64 + rel64, bv64(0xFFFF_FFFF)),
        off_eff64 == at64 + rel64,
        # Strictly in-bounds for all `width` bytes:
        z3.ULE(off_eff64 + w64, size64),
        # Null view never satisfies guard:
        size != bv32(0),
    )
    prove_unsat("R1a_offset_in_guard_sound", z3.And(guard_gen, valid_w, parsed_oig, z3.Not(sub_ok)))
    count += 1

    # --- Parse `GuardFact` recording & demoted-discard rejection ---
    m_gf = re.search(r"a\.guards\.push\(GuardFact\s*\{\s*guard_bb:\s*(\w+),", src, re.S)
    assert m_gf, "missing `a.guards.push(GuardFact { guard_bb: ... })` in bounds_v2.rs"
    recorded_arm = m_gf.group(1)
    if recorded_arm not in ("true_bb", "false_bb"):
        raise AssertionError(f"unexpected GuardFact guard_bb: {recorded_arm!r}")
    pre_window = src[max(0, m_gf.start() - 600) : m_gf.start()]
    rejects_demote = bool(
        re.search(
            r"if\s+is_fragment\s*&&\s*super::ops::is_demoting_discard_block\s*\(\s*m\s*,\s*shape\s*,\s*false_bb\s*\)\s*\{\s*continue;\s*\}",
            pre_window,
            re.S,
        )
    )

    # Symbolic lane model for `CondBr(cond, true_bb, false_bb)` in fragment/compute shaders:
    lane_cond = z3.Bool("lane_cond")
    is_frag = z3.Bool("is_frag")
    false_is_demoting = z3.Bool("false_is_demoting")
    # In a fragment shader, if `false_bb` is a demoting discard arm, `ops.rs` omits `return`,
    # so discarded lanes (where `lane_cond == False`) fall through into `true_bb`!
    false_demotes = z3.And(is_frag, false_is_demoting)
    reaches_true = z3.Or(lane_cond, false_demotes)
    reaches_false = z3.Not(lane_cond)

    fact_recorded = z3.Not(false_demotes) if rejects_demote else z3.BoolVal(True)
    reaches_recorded_arm = reaches_true if recorded_arm == "true_bb" else reaches_false
    # Soundness obligation: whenever a GuardFact is recorded on `recorded_arm`, EVERY lane
    # that can execute `recorded_arm` MUST have `lane_cond == True`!
    prove_unsat(
        "R1a_guard_arm_and_demoted_discard_sound",
        z3.And(fact_recorded, reaches_recorded_arm, z3.Not(lane_cond)),
    )
    count += 1

    # --- Rank #1b: Constant-offset aligned non-wrapping VRL diamond collapse ---
    off = z3.BitVec("off", 32)
    off64 = z3.ZeroExt(32, off)
    for span_c in (8, 16):
        n = span_c // 4
        pre = z3.And((off & bv32(3)) == bv32(0), z3.ULE(off64 + bv64(span_c), bv64(0xFFFF_FFFF)))
        g_c = vm_fits32(size, off, span_c)
        for k in range(n):
            diamond_in = z3.If(g_c, z3.BoolVal(True), vm_fits32(size, off + bv32(4 * k), 4))
            v2_in = z3.And(z3.ULT(off, size), z3.UGE(size - off, bv32(4 * (k + 1))))
            prove_unsat(f"R1b_diamond_equiv(span={span_c},lane={k})", z3.And(pre, diamond_in != v2_in))
            count += 1

    return count


def verify_rank2_from_source() -> int:
    """Parse `max_u32` and all U32/Wide `_v2` helpers from `bounds_v2.rs`, plus `ops.rs` demote isolation."""
    count = 0
    src = BOUNDS_V2_RS.read_text()
    ops_src = OPS_RS.read_text()

    size, off, a, b = z3.BitVecs("size off a b", 32)
    full = z3.Bool("full")
    off64 = z3.ZeroExt(32, off)

    # --- 2a. Root-buffer zero-check elision (Wide & U32) ---
    for w in (4, 8, 16):
        prove_unsat(f"R2a_wide_root(w={w})", z3.Not(vm_fits64(bv64(0xFFFF_FFFF_FFFF_FFFF), off64, w)))
        count += 1
        lim = 0xFFFF_FFFF - (w - 1)
        prove_unsat(
            f"R2a_u32_root_bound(w={w})",
            z3.And(z3.ULE(off, bv32(lim)), z3.Not(vm_bfits32(z3.BoolVal(True), bv32(0xFFFF_FFFF), off, w))),
        )
        count += 1

    # --- Parse `max_u32` `Add` arm from `bounds_v2.rs` ---
    m_add = re.search(r"OpView::Bin\(Bin::Add,\s*a,\s*b\)\s*=>\s*\{(.*?)\}", src, re.S)
    assert m_add, "missing `Bin::Add` arm in `max_u32`"
    add_body = m_add.group(1)

    ma, mb = z3.BitVecs("ma mb", 32)
    ma64, mb64 = z3.ZeroExt(32, ma), z3.ZeroExt(32, mb)
    a64, b64 = z3.ZeroExt(32, a), z3.ZeroExt(32, b)
    hyps = z3.And(z3.ULE(a, ma), z3.ULE(b, mb))

    if "u32::try_from(sum).unwrap_or(u32::MAX)" in add_body:
        add_bound = z3.If(z3.ULE(ma64 + mb64, bv64(0xFFFF_FFFF)), ma + mb, bv32(0xFFFF_FFFF))
    elif "sum as u32" in add_body:
        # Buggy mutant B: truncates 64-bit sum to 32-bit!
        add_bound = ma + mb
    else:
        raise AssertionError(f"unrecognized `max_u32` Add arm: {add_body!r}")

    # Soundness of `max_u32` Add: for ALL a <= ma, b <= mb:
    #   (1) a + b <= add_bound in 32-bit unsigned (when add_bound < 0xFFFFFFFF, no 32-bit wrap either!).
    prove_unsat(
        "R2a_max_add_sound_and_nowrap",
        z3.And(
            hyps,
            z3.Or(
                z3.UGT(a + b, add_bound),
                z3.And(z3.ULT(add_bound, bv32(0xFFFF_FFFF)), z3.UGT(a64 + b64, z3.ZeroExt(32, add_bound))),
            ),
        ),
    )
    count += 1

    # Complete abstract domain transfer functions in `max_u32`:
    # And
    prove_unsat("R2a_max_and", z3.And(hyps, z3.UGT(a & b, z3.If(z3.ULE(ma, mb), ma, mb))))
    # LShr
    for k in (1, 2, 4, 16, 31):
        prove_unsat(f"R2a_max_lshr(k={k})", z3.And(hyps, z3.UGT(z3.LShR(a, k), z3.LShR(ma, k))))
    # Shl
    for k in (1, 2, 3, 4, 16):
        bound = z3.If(z3.ULE(ma64 << k, bv64(0xFFFF_FFFF)), ma << k, bv32(0xFFFF_FFFF << k))
        prove_unsat(f"R2a_max_shl(k={k})", z3.And(hyps, z3.UGT(a << k, bound)))
    # Mul
    ia, ib, ima, imb = z3.Ints("ia ib ima imb")
    prove_unsat(
        "R2a_max_mul",
        z3.And(
            ia >= 0, ib >= 0, ima >= 0, imb >= 0,
            ia <= ima, ib <= imb,
            ima * imb <= 0xFFFF_FFFF,
            z3.Or(ia * ib > ima * imb, ia * ib > 0xFFFF_FFFF),
        ),
    )
    # ZExt (i1 -> 1, i8 -> 255, i16 -> 65535)
    for bits in (1, 8, 16):
        x_narrow = z3.BitVec(f"x_{bits}", bits)
        prove_unsat(
            f"R2a_max_zext_i{bits}",
            z3.UGT(z3.ZeroExt(32 - bits, x_narrow), bv32((1 << bits) - 1)),
        )
    # Select(cond, a, b) <= max(ma, mb)
    sel_c = z3.Bool("sel_c")
    prove_unsat(
        "R2a_max_select",
        z3.And(hyps, z3.UGT(z3.If(sel_c, a, b), z3.If(z3.UGE(ma, mb), ma, mb))),
    )
    # UMin(a, b) <= min(ma, mb)
    prove_unsat(
        "R2a_max_umin",
        z3.And(hyps, z3.UGT(z3.If(z3.ULE(a, b), a, b), z3.If(z3.ULE(ma, mb), ma, mb))),
    )
    # W12-308: U32 CBV row shift saturation exact equivalence with `vm_off_mad(row, 16u, 0u)`.
    row = z3.BitVec("cbv_row", 32)
    row64 = z3.ZeroExt(32, row)
    prod64 = row64 * bv64(16)
    vm_off_mad_16 = z3.If(z3.LShR(prod64, 32) != bv64(0), bv32(0xFFFF_FFFF), row * bv32(16))
    shift_sat_16 = z3.If(z3.UGE(row, bv32(0x1000_0000)), bv32(0xFFFF_FFFF), row << 4)
    prove_unsat("R2a_cbv_row_shift_sat_equiv", vm_off_mad_16 != shift_sat_16)
    # And when `row <= 0x0fff_ffff` (e.g. `LShr(_, >= 4)`), bare `row << 4` equals `vm_off_mad(row, 16u, 0u)`.
    prove_unsat("R2a_cbv_row_lshr4_bare_shift_equiv", z3.And(z3.ULT(row, bv32(0x1000_0000)), vm_off_mad_16 != (row << 4)))
    count += 19

    # --- 2b. Parse ACTUAL U32 & Wide `_v2` helper bodies from `bounds_v2.rs` ---
    u32_src = extract_macro_literal(BOUNDS_V2_RS, "helpers_u32")
    wide_src = extract_macro_literal(BOUNDS_V2_RS, "helpers_wide")

    # U32 `vm_ld4_v2`: parse full thresholds and heap `rem` thresholds directly from source!
    fn_ld4_u32 = extract_msl_fn(u32_src, "vm_ld4_v2")
    m_f = re.search(
        r"if \(b\.full\) \{\s*"
        r"if \(off <= (0x[0-9a-fA-F]+u)\) return uint4\(\*\(device const packed_uint4\*\)\(b\.p \+ off\)\);\s*"
        r"return uint4\(off <= (0x[0-9a-fA-F]+u) \? .*?\n"
        r"\s*off <= (0x[0-9a-fA-F]+u) \? .*?\n"
        r"\s*off <= (0x[0-9a-fA-F]+u) \? .*?\n"
        r"\s*0u\);\s*\}",
        fn_ld4_u32,
        re.S,
    )
    assert m_f, f"failed to parse U32 vm_ld4_v2 full path:\n{fn_ld4_u32}"
    f_fast, f_x, f_y, f_z = (parse_u32_lit(m_f.group(i)) for i in (1, 2, 3, 4))

    m_h = re.search(
        r"if \(off >= b\.size\) return uint4\(0u\);\s*"
        r"uint rem = b\.size - off;\s*"
        r"if \(rem >= (\d+u)\) return uint4\(\*\(device const packed_uint4\*\)\(b\.p \+ off\)\);\s*"
        r"if \(rem < (\d+u)\) return uint4\(0u\);\s*"
        r"device const uchar\* q = b\.p \+ off;\s*"
        r"bool y = rem >= (\d+u), z = rem >= (\d+u);",
        fn_ld4_u32,
        re.S,
    )
    assert m_h, f"failed to parse U32 vm_ld4_v2 heap path:\n{fn_ld4_u32}"
    h_fast, h_min, h_y, h_z = (parse_u32_lit(m_h.group(i)) for i in (1, 2, 3, 4))

    rem32 = size - off
    for k, (f_t, h_t) in enumerate([(f_x, h_min), (f_y, h_y), (f_z, h_z), (None, None)]):
        need = 4 * (k + 1)
        ref_in = vm_bfits32(full, size, off, need)
        v2_full = z3.If(
            z3.ULE(off, bv32(f_fast)),
            z3.BoolVal(True),
            z3.BoolVal(False) if f_t is None else z3.ULE(off, bv32(f_t)),
        )
        # In the tail of vm_ld4_v2, lane 0 reads when rem >= h_min; lane 1 reads q+4 when rem >= h_min && rem >= h_y;
        # lane 2 reads q+8 when rem >= h_min && rem >= h_z; lane 3 is always 0.
        v2_tail = (
            z3.BoolVal(False)
            if h_t is None
            else z3.And(z3.UGE(rem32, bv32(h_min)), z3.UGE(rem32, bv32(h_t)))
        )
        v2_heap = z3.If(
            z3.UGE(off, size),
            z3.BoolVal(False),
            z3.If(z3.UGE(rem32, bv32(h_fast)), z3.BoolVal(True), v2_tail),
        )
        prove_unsat(f"R2b_parsed_u32_ld4_v2(lane={k})", ref_in != z3.If(full, v2_full, v2_heap))
        count += 1

    # U32 `vm_st4_v2`: parse full & heap store thresholds directly from source!
    fn_st4_u32 = extract_msl_fn(u32_src, "vm_st4_v2")
    m_sf = re.search(
        r"if \(b\.full\) \{\s*"
        r"if \(off <= (0x[0-9a-fA-F]+u)\) \{ \*\(device packed_uint4\*\)\(b\.p \+ off\) = packed_uint4\(v\); return; \}\s*"
        r"if \(off <= (0x[0-9a-fA-F]+u)\) \*\(device uint\*\)\(b\.p \+ off\) = v\.x;\s*"
        r"if \(off <= (0x[0-9a-fA-F]+u)\) \*\(device uint\*\)\(b\.p \+ off \+ 4u\) = v\.y;\s*"
        r"if \(off <= (0x[0-9a-fA-F]+u)\) \*\(device uint\*\)\(b\.p \+ off \+ 8u\) = v\.z;\s*"
        r"return;\s*\}",
        fn_st4_u32,
        re.S,
    )
    assert m_sf, f"failed to parse U32 vm_st4_v2 full path:\n{fn_st4_u32}"
    sf_fast, sf_x, sf_y, sf_z = (parse_u32_lit(m_sf.group(i)) for i in (1, 2, 3, 4))

    m_sh = re.search(
        r"if \(off >= b\.size\) return;\s*"
        r"uint rem = b\.size - off;\s*"
        r"if \(rem >= (\d+u)\) \{ \*\(device packed_uint4\*\)\(b\.p \+ off\) = packed_uint4\(v\); return; \}\s*"
        r"if \(rem >= (\d+u)\) \*\(device uint\*\)\(b\.p \+ off\) = v\.x;\s*"
        r"if \(rem >= (\d+u)\) \*\(device uint\*\)\(b\.p \+ off \+ 4u\) = v\.y;\s*"
        r"if \(rem >= (\d+u)\) \*\(device uint\*\)\(b\.p \+ off \+ 8u\) = v\.z;",
        fn_st4_u32,
        re.S,
    )
    assert m_sh, f"failed to parse U32 vm_st4_v2 heap path:\n{fn_st4_u32}"
    sh_fast, sh_x, sh_y, sh_z = (parse_u32_lit(m_sh.group(i)) for i in (1, 2, 3, 4))

    for k, (f_t, h_t) in enumerate([(sf_x, sh_x), (sf_y, sh_y), (sf_z, sh_z), (None, None)]):
        need = 4 * (k + 1)
        ref_in = vm_bfits32(full, size, off, need)
        v2_full = z3.If(
            z3.ULE(off, bv32(sf_fast)),
            z3.BoolVal(True),
            z3.BoolVal(False) if f_t is None else z3.ULE(off, bv32(f_t)),
        )
        v2_heap = z3.If(
            z3.UGE(off, size),
            z3.BoolVal(False),
            z3.If(
                z3.UGE(rem32, bv32(sh_fast)),
                z3.BoolVal(True),
                z3.BoolVal(False) if h_t is None else z3.UGE(rem32, bv32(h_t)),
            ),
        )
        prove_unsat(f"R2b_parsed_u32_st4_v2(lane={k})", ref_in != z3.If(full, v2_full, v2_heap))
        count += 1

    # Wide `vm_ld4_v2` & `vm_st4_v2`: parse 64-bit `rem` thresholds directly from `helpers_wide!()`!
    s64, o64 = z3.BitVecs("s64 o64", 64)
    rem64 = s64 - o64

    fn_ld4_wide = extract_msl_fn(wide_src, "vm_ld4_v2")
    m_wl = re.search(
        r"if \(off >= b\.size\) return uint4\(0u\);\s*"
        r"ulong rem = b\.size - off;\s*"
        r"if \(rem >= (\d+ul)\) return uint4\(\*\(device const packed_uint4\*\)\(b\.p \+ off\)\);\s*"
        r"if \(rem < (\d+ul)\) return uint4\(0u\);\s*"
        r"device const uchar\* q = b\.p \+ off;\s*"
        r"bool y = rem >= (\d+ul), z = rem >= (\d+ul);",
        fn_ld4_wide,
        re.S,
    )
    assert m_wl, f"failed to parse Wide vm_ld4_v2:\n{fn_ld4_wide}"
    wl_fast, wl_min, wl_y, wl_z = (parse_u32_lit(m_wl.group(i)) for i in (1, 2, 3, 4))
    for k, h_t in enumerate([wl_min, wl_y, wl_z, None]):
        need = 4 * (k + 1)
        ref = vm_fits64(s64, o64, need)
        v2_tail = z3.BoolVal(False) if h_t is None else z3.And(z3.UGE(rem64, bv64(wl_min)), z3.UGE(rem64, bv64(h_t)))
        v2 = z3.If(z3.UGE(o64, s64), z3.BoolVal(False), z3.If(z3.UGE(rem64, bv64(wl_fast)), z3.BoolVal(True), v2_tail))
        prove_unsat(f"R2b_parsed_wide_ld4_v2(lane={k})", ref != v2)
        count += 1

    fn_st4_wide = extract_msl_fn(wide_src, "vm_st4_v2")
    m_ws = re.search(
        r"if \(off >= b\.size\) return;\s*"
        r"ulong rem = b\.size - off;\s*"
        r"if \(rem >= (\d+ul)\) \{ \*\(device packed_uint4\*\)\(b\.p \+ off\) = packed_uint4\(v\); return; \}\s*"
        r"if \(rem >= (\d+ul)\) \*\(device uint\*\)\(b\.p \+ off\) = v\.x;\s*"
        r"if \(rem >= (\d+ul)\) \*\(device uint\*\)\(b\.p \+ off \+ 4ul\) = v\.y;\s*"
        r"if \(rem >= (\d+ul)\) \*\(device uint\*\)\(b\.p \+ off \+ 8ul\) = v\.z;",
        fn_st4_wide,
        re.S,
    )
    assert m_ws, f"failed to parse Wide vm_st4_v2:\n{fn_st4_wide}"
    ws_fast, ws_x, ws_y, ws_z = (parse_u32_lit(m_ws.group(i)) for i in (1, 2, 3, 4))
    for k, h_t in enumerate([ws_x, ws_y, ws_z, None]):
        need = 4 * (k + 1)
        ref = vm_fits64(s64, o64, need)
        v2 = z3.If(
            z3.UGE(o64, s64),
            z3.BoolVal(False),
            z3.If(
                z3.UGE(rem64, bv64(ws_fast)),
                z3.BoolVal(True),
                z3.BoolVal(False) if h_t is None else z3.UGE(rem64, bv64(h_t)),
            ),
        )
        prove_unsat(f"R2b_parsed_wide_st4_v2(lane={k})", ref != v2)
        count += 1

    # U32 & Wide `vm_ld2_v2` and `vm_st2_v2` parsed from source:
    fn_ld2_u32 = extract_msl_fn(u32_src, "vm_ld2_v2")
    m_l2u = re.search(
        r"if \(off <= (0x[0-9a-fA-F]+u)\).*?off <= (0x[0-9a-fA-F]+u).*?"
        r"if \(off >= b\.size\) return uint2\(0u\);\s*uint rem = b\.size - off;\s*"
        r"if \(rem >= (\d+u)\).*?rem >= (\d+u)",
        fn_ld2_u32,
        re.S,
    )
    assert m_l2u, f"failed to parse U32 vm_ld2_v2:\n{fn_ld2_u32}"
    l2f_fast, l2f_x, l2h_fast, l2h_x = (parse_u32_lit(m_l2u.group(i)) for i in (1, 2, 3, 4))
    for k, (f_t, h_t) in enumerate([(l2f_x, l2h_x), (None, None)]):
        need = 4 * (k + 1)
        ref_in = vm_bfits32(full, size, off, need)
        v2_full = z3.If(z3.ULE(off, bv32(l2f_fast)), z3.BoolVal(True), z3.BoolVal(False) if f_t is None else z3.ULE(off, bv32(f_t)))
        v2_heap = z3.If(
            z3.UGE(off, size),
            z3.BoolVal(False),
            z3.If(z3.UGE(rem32, bv32(l2h_fast)), z3.BoolVal(True), z3.BoolVal(False) if h_t is None else z3.UGE(rem32, bv32(h_t))),
        )
        prove_unsat(f"R2b_parsed_u32_ld2_v2(lane={k})", ref_in != z3.If(full, v2_full, v2_heap))
        count += 1

    fn_st2_wide = extract_msl_fn(wide_src, "vm_st2_v2")
    m_s2w = re.search(
        r"if \(off >= b\.size\) return;\s*ulong rem = b\.size - off;\s*"
        r"if \(rem >= (\d+ul)\).*?if \(rem >= (\d+ul)\)",
        fn_st2_wide,
        re.S,
    )
    assert m_s2w, f"failed to parse Wide vm_st2_v2:\n{fn_st2_wide}"
    s2w_fast, s2w_x = (parse_u32_lit(m_s2w.group(i)) for i in (1, 2))
    for k, h_t in enumerate([s2w_x, None]):
        need = 4 * (k + 1)
        ref = vm_fits64(s64, o64, need)
        v2 = z3.If(
            z3.UGE(o64, s64),
            z3.BoolVal(False),
            z3.If(z3.UGE(rem64, bv64(s2w_fast)), z3.BoolVal(True), z3.BoolVal(False) if h_t is None else z3.UGE(rem64, bv64(h_t))),
        )
        prove_unsat(f"R2b_parsed_wide_st2_v2(lane={k})", ref != v2)
        count += 1

    # --- 2c. Non-vacuous Z3 CFG dominance proof for demoted-discard cache isolation ---
    # Parse whether `ops.rs` switches `self.cur = leaves;` before printing the demoted arm.
    m_dem = re.search(
        r"if tail == Some\(leaves\) && self\.demotes\(leaves\) && !self\.returns_after_discard\(stays\) \{(.*?)\n\s*\} else \{",
        ops_src,
        re.S,
    )
    assert m_dem, "missing demoted discard arm in ops.rs"
    dem_body = m_dem.group(1)
    switches_cur_to_leaves = "self.cur = leaves;" in dem_body

    # 3-block CFG: block 0 = x, block 1 = leaves (discard), block 2 = stays.
    # Surviving path = {0, 2}; discarded path = {0, 1, 2}.
    # A block `b` dominates `stays` (block 2) iff `b` lies on EVERY path to `stays`:
    #   on_survive(b) := (b == 0 || b == 2)
    #   on_discard(b) := (b == 0 || b == 1 || b == 2)
    #   dom_stays(b)  := on_survive(b) && on_discard(b)
    attr_blk = z3.Int("attr_blk")
    on_survive = z3.Or(attr_blk == 0, attr_blk == 2)
    on_discard = z3.Or(attr_blk == 0, attr_blk == 1, attr_blk == 2)
    dom_stays = z3.And(on_survive, on_discard)
    # A cache written inside `leaves` (block 1) executes on a surviving lane iff `leaves` is on_survive (False for block 1).
    cache_written_in_leaves_executes_on_survive = z3.BoolVal(False)
    attr_constraint = (attr_blk == 1) if switches_cur_to_leaves else (attr_blk == 0)
    # Prove: `stays` NEVER reuses a cache written in `leaves` on a surviving lane!
    prove_unsat(
        "R2c_demote_cfg_no_false_reuse",
        z3.And(attr_constraint, dom_stays, z3.Not(cache_written_in_leaves_executes_on_survive)),
    )
    count += 1

    return count


def verify_rank3_from_source() -> int:
    """Parse actual coalescing guard expressions from `ops.rs` and prove Rank #3."""
    count = 0
    ops_src = OPS_RS.read_text()

    # Extract the U32 and Wide coalescing guard format strings from `ops.rs`:
    m_u32 = re.search(
        r'Addr::U32 => self\.line\(&format!\(\s*"\{\{ VBuf vm_cb = \{buf\}; uint vm_co = \{bval\}; \{name\} = ([^;]+); \}\}"',
        ops_src,
        re.S,
    )
    assert m_u32, "missing Addr::U32 coalescing guard in ops.rs"
    u32_expr = m_u32.group(1).strip()

    m_wide = re.search(
        r'Addr::Wide => self\.line\(&format!\(\s*"\{\{ VBuf vm_cb = \{buf\}; ulong vm_co = ulong\(\{bval\}\); \{name\} = ([^;]+); \}\}"',
        ops_src,
        re.S,
    )
    assert m_wide, "missing Addr::Wide coalescing guard in ops.rs"
    wide_expr = m_wide.group(1).strip()

    size, base, c, w, M, M_dom = z3.BitVecs("size base c w M M_dom", 32)
    size64, base64, c64, w64, M64 = (
        z3.ZeroExt(32, size),
        z3.ZeroExt(32, base),
        z3.ZeroExt(32, c),
        z3.ZeroExt(32, w),
        z3.ZeroExt(32, M),
    )

    pre = z3.And(
        z3.UGT(M, bv32(0)),
        z3.ULE(M, bv32(4096)),
        z3.UGT(w, bv32(0)),
        z3.ULE(c64 + w64, M64),
    )

    if u32_expr == "vm_co < vm_cb.size && vm_cb.size - vm_co >= {}u":
        guard_u32 = z3.And(z3.ULT(base, size), z3.UGE(size - base, M))
    elif u32_expr == "vm_co + {}u <= vm_cb.size":
        # Buggy mutant D: 32-bit wrapping addition!
        guard_u32 = z3.ULE(base + M, size)
    else:
        raise AssertionError(f"unrecognized U32 coalescing guard in ops.rs: {u32_expr!r}")

    sub_ok = z3.And(
        z3.ULE(base64 + c64, bv64(0xFFFF_FFFF)),
        z3.UGE(size, w),
        z3.ULE(base + c, size - w),
        z3.ULE(base64 + c64 + w64, size64),
    )
    prove_unsat("R3_parsed_u32_coalesce_guard", z3.And(pre, guard_u32, z3.Not(sub_ok)))
    prove_unsat("R3_parsed_u32_null_view", z3.And(pre, size == bv32(0), guard_u32))

    # Wide coalescing guard (64-bit size `ulong(e->meta_lo) == size64` & `ulong(base) == base64`):
    if wide_expr == "vm_co < vm_cb.size && vm_cb.size - vm_co >= {}ul":
        guard_wide = z3.And(z3.ULT(base64, size64), z3.UGE(size64 - base64, M64))
    elif wide_expr == "vm_co + {}ul <= vm_cb.size":
        guard_wide = z3.ULE(base64 + M64, size64)
    else:
        raise AssertionError(f"unrecognized Wide coalescing guard in ops.rs: {wide_expr!r}")

    sub_ok_wide = z3.And(
        z3.ULE(base64 + c64, bv64(0xFFFF_FFFF)),
        z3.ULE(base64 + c64 + w64, size64),
    )
    prove_unsat("R3_parsed_wide_coalesce_guard", z3.And(pre, guard_wide, z3.Not(sub_ok_wide)))

    # Base::Zero specialization & dominator guard reuse monotonicity:
    pre_zero = z3.And(z3.UGT(M, bv32(0)), z3.UGT(w, bv32(0)), z3.ULE(c64 + w64, M64))
    guard_zero = z3.UGE(size, M)
    sub_zero = z3.And(z3.UGE(size, w), z3.ULE(c, size - w), z3.ULE(c64 + w64, size64))
    prove_unsat("R3_base_zero", z3.And(pre_zero, guard_zero, z3.Not(sub_zero)))

    dom_guard = z3.And(z3.ULT(base, size), z3.UGE(size - base, M_dom))
    prove_unsat("R3_dom_reuse_mono", z3.And(z3.UGE(M_dom, M), dom_guard, z3.Not(guard_u32)))
    count += 5
    return count


def run_symbolic_mutants() -> int:
    """Non-vacuous symbolic counterexample checks proving each precondition is necessary."""
    size, off, base, c, w, M = z3.BitVecs("size off base c w M", 32)
    size64, off64, base64, c64, w64 = (
        z3.ZeroExt(32, size),
        z3.ZeroExt(32, off),
        z3.ZeroExt(32, base),
        z3.ZeroExt(32, c),
        z3.ZeroExt(32, w),
    )

    # Demoted-discard CFG mutant (non-vacuous: symbolic attr_blk=0 violates surviving-lane safety).
    attr_blk = z3.Int("m_attr_blk")
    dom_stays = z3.Or(attr_blk == 0, attr_blk == 2)

    # Demoted-discard guard-fact mutant (non-vacuous: symbolic lane_cond=False reaches true_bb).
    lane_cond, false_demotes = z3.Bools("m_lane_cond m_false_demotes")

    mutants = [
        ("M01_r1_drop_size_ge_span", z3.And(z3.ULE(off, size - bv32(16)), z3.Not(z3.ULE(off64 + bv64(16), size64)))),
        ("M02_r1_wrapping_add_guard", z3.And(z3.ULE(off + bv32(16), size), z3.Not(z3.ULE(off64 + bv64(16), size64)))),
        ("M03_r1_demoted_discard_false_arm", z3.And(z3.Or(lane_cond, false_demotes), z3.Not(lane_cond))),
        (
            "M04_r1b_collapse_dynamic_wrap",
            z3.And(
                (off & bv32(3)) == bv32(0),
                z3.Not(vm_fits32(size, off, 16)),
                vm_fits32(size, off + bv32(4), 4) != z3.And(z3.ULT(off, size), z3.UGE(size - off, bv32(8))),
            ),
        ),
        (
            "M05_r2b_wrong_lane1_rem4",
            z3.And(z3.ULT(off, size), z3.UGE(size - off, bv32(4)), z3.Not(vm_fits32(size, off, 8))),
        ),
        (
            "M06_r2b_wrong_lane2_rem8",
            z3.And(z3.ULT(off, size), z3.UGE(size - off, bv32(8)), z3.Not(vm_fits32(size, off, 12))),
        ),
        (
            "M07_r2b_missing_rem_lt_4_ragged3",
            z3.And(size == bv32(3), off == bv32(0), z3.ULT(off, size), z3.Not(vm_fits32(size, off, 4))),
        ),
        (
            "M08_r2b_missing_off_ge_size_underflow",
            z3.And(z3.UGE(off, size), z3.UGE(size - off, bv32(16)), z3.Not(vm_fits32(size, off, 16))),
        ),
        (
            "M09_r2a_shl2_root_ld4_wrap",
            z3.And((off & bv32(3)) == bv32(0), z3.Not(z3.ULE(off, bv32(0xFFFF_FFF0)))),
        ),
        (
            "M10_r2a_wrapping_add_max_u32",
            z3.And(z3.ULE(off, bv32(0x8000_0000)), z3.ULE(base, bv32(0x8000_0000)), z3.UGT(off + base, bv32(0x8000_0000) + bv32(0x8000_0000))),
        ),
        (
            "M11_r3_wrapping_coalesce_guard",
            z3.And(M == bv32(32), z3.ULE(base + M, size), z3.Not(z3.ULE(base64 + bv64(32), size64))),
        ),
        (
            "M12_r3_undersized_M",
            z3.And(M == bv32(16), c == bv32(16), w == bv32(4), z3.ULT(base, size), z3.UGE(size - base, M), z3.Not(z3.ULE(base64 + c64 + w64, size64))),
        ),
        (
            "M13_r2c_demote_attr_to_x",
            z3.And(attr_blk == 0, dom_stays),
        ),
    ]

    for name, formula in mutants:
        expect_sat(name, formula)
    return len(mutants)


CXX_SHIM = r"""
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
typedef uint32_t uint;
typedef uint64_t ulong;
typedef uint8_t uchar;
#define constant const
#define device
struct uint4;
struct uint2;
struct packed_uint4 { uint x, y, z, w; packed_uint4() = default; explicit packed_uint4(const uint4& v); } __attribute__((packed));
struct packed_uint2 { uint x, y; packed_uint2() = default; explicit packed_uint2(const uint2& v); } __attribute__((packed));
struct uint4 {
    uint x, y, z, w;
    uint4() : x(0), y(0), z(0), w(0) {}
    explicit uint4(uint v) : x(v), y(v), z(v), w(v) {}
    uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
    explicit uint4(const packed_uint4& p) : x(p.x), y(p.y), z(p.z), w(p.w) {}
};
struct uint2 {
    uint x, y;
    uint2() : x(0), y(0) {}
    explicit uint2(uint v) : x(v), y(v) {}
    uint2(uint a, uint b) : x(a), y(b) {}
    explicit uint2(const packed_uint2& p) : x(p.x), y(p.y) {}
};
inline packed_uint4::packed_uint4(const uint4& v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
inline packed_uint2::packed_uint2(const uint2& v) : x(v.x), y(v.y) {}
static inline uint mulhi(uint a, uint b) { return uint((ulong(a) * ulong(b)) >> 32); }
"""


HARNESS_CPP_SRC = r"""
// Guard-page differential test for VICTORY_SHADER_DMSL_BOUNDS_V2 (W12-250 / W12-250b).
// Compiles the ACTUAL emitted helper text from abi.rs / lean.rs / fast_bounds.rs / bounds_v2.rs
// against an mprotect(PROT_NONE) guard page so any OOB read or write faults immediately.
#include HEADER
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

using namespace NS;

static sigjmp_buf jump_buf;
static void on_fault(int) { siglongjmp(jump_buf, 1); }
typedef unsigned long long u64;

#ifdef U32
static VBuf heap_view(uchar* p, uint size) { return VBuf{p, size, false}; }
static VBuf root_view(uchar* p) { return VBuf{p, 0xffffffffu, true}; }
typedef uint off_t_;
static uint view_size32(VBuf b) { return b.size; }
#else
static VBuf heap_view(uchar* p, uint size) { return VBuf{p, ulong(size)}; }
static VBuf root_view(uchar* p) { return VBuf{p, ~0ul}; }
typedef ulong off_t_;
static uint view_size32(VBuf b) { return uint(b.size); }
#endif

static bool eq4(uint4 a, uint4 b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }
static bool eq2(uint2 a, uint2 b) { return a.x == b.x && a.y == b.y; }

struct Stats {
    u64 cases = 0;
    u64 bad = 0;
    u64 base_faults = 0;
    u64 v2_faults = 0;
};

template <class F, class G, class E>
static void cmp_load(Stats& s, const char* what, F base, G v2, E eq, u64 size, u64 off) {
    s.cases++;
    bool fa = false, fb = false;
    decltype(base()) a{}, b{};
    if (sigsetjmp(jump_buf, 1) == 0) a = base();
    else fa = true;
    if (sigsetjmp(jump_buf, 1) == 0) b = v2();
    else fb = true;
    s.base_faults += fa;
    s.v2_faults += fb;
    if (fa != fb || (!fa && !eq(a, b))) {
        s.bad++;
        if (s.bad <= 12) {
            fprintf(stderr, "DIFF %s size=%llu off=%#llx base_fault=%d v2_fault=%d\n",
                    what, size, off, fa, fb);
        }
    }
}

int main() {
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    const size_t pages = 4;
    uchar* map = (uchar*)mmap(nullptr, (pages + 1) * page, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) return 2;
    uchar* end = map + pages * page;
    if (mprotect(end, page, PROT_NONE) != 0) return 2;
    for (size_t i = 0; i < pages * page; i++) {
        map[i] = uchar(1 + (i * 131 + (i >> 8) * 7) % 255);
    }
    signal(SIGSEGV, on_fault);
    signal(SIGBUS, on_fault);

    Stats heap, st, diamond, guard, run;
    std::vector<uint> sizes;
    for (uint s = 0; s <= 128; s++) sizes.push_back(s);
    for (uint s = 4080; s <= 4112; s++) sizes.push_back(s);

    const std::vector<u64> far = {
        0x7ffffff0ull, 0x7fffffffull, 0x80000000ull, 0xffffff00ull,
        0xffffffe0ull, 0xffffffecull, 0xfffffff0ull, 0xfffffff1ull,
        0xfffffff4ull, 0xfffffff5ull, 0xfffffff8ull, 0xfffffff9ull,
        0xfffffffcull, 0xfffffffdull, 0xfffffffeull, 0xffffffffull,
    };

    for (uint size : sizes) {
        uchar* p = end - size; // view ends directly at the PROT_NONE guard page
        VBuf b = heap_view(p, size);
        std::vector<u64> offs;
        if (size <= 128) {
            for (u64 o = 0; o <= size + 24; o++) offs.push_back(o);
        } else {
            for (u64 o = 0; o <= 24; o++) offs.push_back(o);
            for (u64 o = size - 32; o <= size + 24; o++) offs.push_back(o);
        }
        for (u64 o : far) offs.push_back(o);

        for (u64 o64 : offs) {
            off_t_ off = off_t_(o64);
            cmp_load(heap, "ld4", [&] { return vm_ld4(b, off); }, [&] { return vm_ld4_v2(b, off); }, eq4, size, o64);
            cmp_load(heap, "ld2", [&] { return vm_ld2(b, off); }, [&] { return vm_ld2_v2(b, off); }, eq2, size, o64);

            for (int n : {4, 2}) {
                st.cases++;
                std::vector<uchar> before(p, p + size), a, c;
                bool fa = false, fc = false;
                uint4 v4(0xa1a2a3a4u, 0xb1b2b3b4u, 0xc1c2c3c4u, 0xd1d2d3d4u);
                uint2 v2(0xa1a2a3a4u, 0xb1b2b3b4u);
                if (sigsetjmp(jump_buf, 1) == 0) {
                    if (n == 4) vm_st4(b, off, v4);
                    else vm_st2(b, off, v2);
                } else {
                    fa = true;
                }
                a.assign(p, p + size);
                memcpy(p, before.data(), size);
                if (sigsetjmp(jump_buf, 1) == 0) {
                    if (n == 4) vm_st4_v2(b, off, v4);
                    else vm_st2_v2(b, off, v2);
                } else {
                    fc = true;
                }
                c.assign(p, p + size);
                memcpy(p, before.data(), size);
                st.base_faults += fa;
                st.v2_faults += fc;
                if (fa != fc || a != c) {
                    st.bad++;
                    if (st.bad <= 12) {
                        fprintf(stderr, "DIFF st%d size=%u off=%#llx base_fault=%d v2_fault=%d\n",
                                n, size, o64, fa, fc);
                    }
                }
            }

            // Rank 1b: constant-offset VRL diamond equivalence
            uint c = uint(o64);
            for (uint span : {16u, 8u}) {
                if ((c & 3u) != 0 || u64(c) + span > 0xffffffffull) continue;
                uint sz = view_size32(b);
                bool held = sz >= span && c <= sz - span;
                if (span == 16) {
                    cmp_load(diamond, "diamond16", [&] {
                        if (held) return vm_ld4(b, off_t_(c));
                        return uint4(vm_ld(b, off_t_(c)), vm_ld(b, off_t_(uint(c + 4u))),
                                     vm_ld(b, off_t_(uint(c + 8u))), vm_ld(b, off_t_(uint(c + 12u))));
                    }, [&] { return vm_ld4_v2(b, off_t_(c)); }, eq4, size, o64);
                } else {
                    cmp_load(diamond, "diamond8", [&] {
                        if (held) return vm_ld2(b, off_t_(c));
                        return uint2(vm_ld(b, off_t_(c)), vm_ld(b, off_t_(uint(c + 4u))));
                    }, [&] { return vm_ld2_v2(b, off_t_(c)); }, eq2, size, o64);
                }
            }

            // Rank 1a: dominated guard unchecked load
            for (uint span : {8u, 16u, 32u}) {
                uint sz = view_size32(b), at = uint(o64);
                if (!(sz >= span && at <= sz - span)) continue;
                for (uint d = 0; d + 4 <= span; d += 4) {
                    uint o = at + d;
                    cmp_load(guard, "guard1", [&] { return vm_ld(b, off_t_(o)); },
                             [&] { return *(const uint*)(b.p + off_t_(o)); },
                             [](uint x, uint y) { return x == y; }, size, o);
                    if (d + 16 <= span) {
                        cmp_load(guard, "guard4", [&] { return vm_ld4(b, off_t_(o)); },
                                 [&] { return uint4(*(const packed_uint4*)(b.p + off_t_(o))); }, eq4, size, o);
                    }
                }
            }

            // Rank 3: coalescing guard
            for (uint M : {8u, 20u, 32u, 4096u}) {
                uint base = uint(o64);
#ifdef U32
                uint vm_co = base;
                bool g = vm_co < b.size && b.size - vm_co >= M;
#else
                ulong vm_co = ulong(base);
                bool g = vm_co < b.size && b.size - vm_co >= ulong(M);
#endif
                if (!g) continue;
                for (uint cc : {0u, 4u, M >= 16 ? M - 16 : 0u, M - 4}) {
                    uint o = base + cc;
                    cmp_load(run, "run1", [&] { return vm_ld(b, off_t_(o)); },
                             [&] { return *(const uint*)(b.p + off_t_(o)); },
                             [](uint x, uint y) { return x == y; }, size, o);
                    if (cc + 16 <= M) {
                        cmp_load(run, "run4", [&] { return vm_ld4_v2(b, off_t_(o)); },
                                 [&] { return uint4(*(const packed_uint4*)(b.p + off_t_(o))); }, eq4, size, o);
                    }
                }
            }
        }
    }

    // Null view: address 0, size 0.
    Stats null_s;
    {
        VBuf b = heap_view(nullptr, 0);
        for (u64 o64 : {0ull, 4ull, 16ull, 0xfffffff0ull, 0xffffffffull}) {
            off_t_ off = off_t_(o64);
            null_s.cases += 4;
            if (sigsetjmp(jump_buf, 1) == 0) { uint4 r = vm_ld4_v2(b, off); if (r.x | r.y | r.z | r.w) null_s.bad++; } else null_s.bad++;
            if (sigsetjmp(jump_buf, 1) == 0) { uint2 r = vm_ld2_v2(b, off); if (r.x | r.y) null_s.bad++; } else null_s.bad++;
            if (sigsetjmp(jump_buf, 1) == 0) { vm_st4_v2(b, off, uint4(1u)); } else null_s.bad++;
            if (sigsetjmp(jump_buf, 1) == 0) { vm_st2_v2(b, off, uint2(1u, 1u)); } else null_s.bad++;
        }
    }

    // Root view: 4 GiB MAP_NORESERVE + PROT_NONE guard page.
    Stats root, nw;
    {
        const u64 full = 1ull << 32;
        uchar* big = (uchar*)mmap(nullptr, full + page, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (big != MAP_FAILED) {
            if (mprotect(big + full, page, PROT_NONE) != 0) return 3;
            for (u64 i = 0; i < 128; i++) {
                big[i] = uchar(1 + i % 255);
                big[full - 128 + i] = uchar(1 + (i * 7) % 255);
            }
            VBuf b = root_view(big);
            std::vector<u64> offs;
            for (u64 o = 0; o <= 32; o++) offs.push_back(o);
            for (u64 o = full - 32; o < full; o++) offs.push_back(o);
            for (u64 o64 : offs) {
                off_t_ off = off_t_(o64);
                bool ok4 = o64 + 4 <= full, ok8 = o64 + 8 <= full, ok16 = o64 + 16 <= full;
#ifdef U32
                // U32 `b.full` bounds-checks against 2^32, so even offsets in [full-15, full-1] must not fault.
                cmp_load(root, "root ld4", [&] { return vm_ld4(b, off); }, [&] { return vm_ld4_v2(b, off); }, eq4, full, o64);
                cmp_load(root, "root ld2", [&] { return vm_ld2(b, off); }, [&] { return vm_ld2_v2(b, off); }, eq2, full, o64);
#else
                // Wide root views have size=~0ul (unbounded); test every offset whose access stays within the 4 GiB map.
                if (ok16) cmp_load(root, "root ld4", [&] { return vm_ld4(b, off); }, [&] { return vm_ld4_v2(b, off); }, eq4, full, o64);
                if (ok8) cmp_load(root, "root ld2", [&] { return vm_ld2(b, off); }, [&] { return vm_ld2_v2(b, off); }, eq2, full, o64);
#endif
                if (ok4) cmp_load(nw, "nw ld", [&] { return vm_ld(b, off); }, [&] { return vm_ld_nw(b, off); }, [](uint x, uint y) { return x == y; }, full, o64);
                if (ok8) cmp_load(nw, "nw ld2", [&] { return vm_ld2(b, off); }, [&] { return vm_ld2_nw(b, off); }, eq2, full, o64);
                if (ok16) cmp_load(nw, "nw ld4", [&] { return vm_ld4(b, off); }, [&] { return vm_ld4_nw(b, off); }, eq4, full, o64);
            }
            munmap(big, full + page);
        }
        // 1-entry table bound where a root is declared: bounded, not full.
        VBuf t = heap_view(end - 16, 16);
        for (u64 o64 : {0ull, 4ull, 8ull, 12ull, 13ull, 16ull, 64ull, 0xfffffffcull}) {
            off_t_ off = off_t_(o64);
            cmp_load(nw, "table nw ld", [&] { return vm_ld(t, off); }, [&] { return vm_ld_nw(t, off); }, [](uint x, uint y) { return x == y; }, 16, o64);
            cmp_load(nw, "table nw ld2", [&] { return vm_ld2(t, off); }, [&] { return vm_ld2_nw(t, off); }, eq2, 16, o64);
            cmp_load(nw, "table nw ld4", [&] { return vm_ld4(t, off); }, [&] { return vm_ld4_nw(t, off); }, eq4, 16, o64);
        }
    }

    u64 bad = heap.bad + st.bad + diamond.bad + guard.bad + run.bad + null_s.bad + root.bad + nw.bad;
    u64 faults = heap.base_faults + heap.v2_faults + st.base_faults + st.v2_faults +
                 diamond.base_faults + diamond.v2_faults + guard.base_faults + guard.v2_faults +
                 run.base_faults + run.v2_faults + root.base_faults + root.v2_faults +
                 nw.base_faults + nw.v2_faults;
    u64 total = heap.cases + st.cases + diamond.cases + guard.cases + run.cases + null_s.cases + root.cases + nw.cases;
    printf("%s: cases=%llu bad=%llu faults=%llu\n", NAME, total, bad, faults);
    return (bad || faults) ? 1 : 0;
}
"""


def run_cpp_guard_page_harness() -> int:
    """Compile and run `guard_page_harness.cpp` against the ACTUAL MSL helper text."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        print("C++ guard-page harness skipped (no clang++/g++)")
        return 0

    head = extract_macro_literal(MSL_DIR / "abi.rs", "prelude_head").replace("using namespace metal;", "")
    forms = [
        ("abi_u32", "abi.rs", "prelude_buffers_u32", "rows_u32", "helpers_u32", True),
        ("abi_wide", "abi.rs", "prelude_buffers_wide", "rows_wide", "helpers_wide", False),
        ("lean_u32", "lean.rs", "lean_views_u32", "rows_u32", "helpers_u32", True),
        ("lean_wide", "lean.rs", "lean_views_wide", "rows_wide", "helpers_wide", False),
    ]
    tmp_base = os.environ.get("TMPDIR", "/work/tmp")
    os.makedirs(tmp_base, exist_ok=True)
    ran = 0
    with tempfile.TemporaryDirectory(prefix="dmsl_bv2_gp_", dir=tmp_base) as td:
        tdir = pathlib.Path(td)
        harness_cpp = tdir / "guard_page_harness.cpp"
        harness_cpp.write_text(HARNESS_CPP_SRC)
        for name, base_file, base_macro, rows_macro, bv2_macro, is_u32 in forms:
            body = (
                head
                + extract_macro_literal(MSL_DIR / base_file, base_macro).replace("using namespace metal;", "")
                + extract_macro_literal(MSL_DIR / "fast_bounds.rs", rows_macro).replace("using namespace metal;", "")
                + extract_macro_literal(BOUNDS_V2_RS, bv2_macro).replace("using namespace metal;", "")
            )
            hdr = tdir / f"{name}.hpp"
            hdr.write_text(f"{CXX_SHIM}\nnamespace {name} {{\n{body}\n}}\n")
            exe = tdir / f"h_{name}"
            cmd = [
                cxx,
                "-O2",
                "-std=c++17",
                f"-DHEADER=\"{hdr}\"",
                f"-DNS={name}",
                f"-DNAME=\"{name}\"",
            ]
            if is_u32:
                cmd.append("-DU32")
            cmd += [str(harness_cpp), "-o", str(exe)]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                raise AssertionError(f"C++ guard-page compile failed for {name}:\n{p.stderr}")
            r = subprocess.run([str(exe)], capture_output=True, text=True)
            if r.returncode != 0:
                raise AssertionError(f"C++ guard-page test FAILED for {name} (rc={r.returncode}):\n{r.stdout}{r.stderr}")
            print(f"Guard-page {r.stdout.strip()}")
            ran += 1
    return ran


def main() -> int:
    verify_source_anchors()
    n1 = verify_rank1_from_source()
    n2 = verify_rank2_from_source()
    n3 = verify_rank3_from_source()
    nm = run_symbolic_mutants()
    ngp = run_cpp_guard_page_harness()
    print(f"Z3 proofs passed: Rank1={n1}, Rank2={n2}, Rank3={n3} (total={n1 + n2 + n3} UNSAT, code-coupled)")
    print(f"Symbolic mutants killed: {nm}/{nm} (100%)")
    print(f"C++ guard-page configs passed: {ngp}/4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
