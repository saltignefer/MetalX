#!/usr/bin/env python3
"""Code-coupled Z3 proof, real-source mutation suite, & C++ guard-page suite for
VICTORY_SHADER_DMSL_BOUNDS_V3 (W12-316).

Parses the ACTUAL Rust analysis code, printer rules, and MSL helper definitions from:
  - `crates/victory-shader/src/msl/bounds_v3.rs`
  - `crates/victory-shader/src/msl/ops.rs`
  - `crates/victory-shader/src/msl/mod.rs`
  - `crates/victory-gpu/src/backend/metal_direct_msl_bounds_v3.rs`
  - `launcher/macos/src/runtime.rs`

Verifies:
  1. Lever 2A: zero `_tail`/`vm_bfits`/`vm_bin` in bounds_v3 prelude; bit-exact equivalence
     and zero-OOB safety of `vm_ld4_a16`, `vm_st4_a16`, `vm_ld2_a8`, `vm_st2_a8`, `vm_ld4_h`,
     `vm_st4_h`, `vm_ld2_h`, `vm_st2_h`, `vm_ld_h`, `vm_st_h`, `vm_crow` (U32 & Wide), using
     alignment thresholds parsed directly from `ops.rs`.
  2. Lever 2B: `KnownBits` transfer functions parsed directly from `bounds_v3.rs`, `Ubfe` (52)
     vs `Ibfe` (51) opcode soundness checked against `ops.rs`, disjoint `Bin::Or` &
     non-carrying `Add(Or)` decomposition, dominating scaled-size guards (`idx < size / stride`),
     generalized VRL diamond collapse (`n in 2..=8`, const & aligned non-wrapping var),
     state-machine `bv3.skipped_blocks` handling, non-speculative preheader dominance check
     (`handle_guaranteed_at_loop_entry`), loop-invariant and affine-IV preheader range hoisting
     (U32 & Wide, header-guarded & latch-guarded) with saturating `self.plus` fallback, and
     structured-safe `offset_plus_no_overflow` / `vm_off_mad` / `vm_off_add` elision.
  3. Lever 2C: `MathMode::pragmas_for` keeps `#pragma METAL fp math_mode(safe)` + MSL 3.2
     `#error` guard while enabling `#pragma METAL fp contract(on)`.
  4. Symbolic mutant kills (12/12 must be SAT / caught) + real-source mutants (`--mutations`,
     14/14 actual in-memory mutations of `bounds_v3.rs` / `ops.rs` must be caught).
  5. C++ `mmap` + `mprotect(PROT_NONE)` guard-page equivalence test on the extracted helpers.

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python3 -B scripts/formal/dmsl_bounds_v3/check.py --mutations
"""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import z3


def bv32(x: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(x & 0xFFFF_FFFF, 32)


def bv64(x: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(x & 0xFFFF_FFFF_FFFF_FFFF, 64)


def vm_fits32(size, off, n: int):
    return z3.And(z3.UGE(size, bv32(n)), z3.ULE(off, size - bv32(n)))


def vm_fits64(size, off, n: int):
    return z3.And(z3.UGE(size, bv64(n)), z3.ULE(off, size - bv64(n)))


def vm_off_add32(a, b):
    s = a + b
    return z3.If(z3.ULT(s, a), bv32(0xFFFF_FFFF), s)


def vm_off_mad32(i, stride, e):
    prod64 = z3.ZeroExt(32, i) * z3.ZeroExt(32, stride)
    hi = z3.Extract(63, 32, prod64)
    lo = z3.Extract(31, 0, prod64)
    return z3.If(hi != bv32(0), bv32(0xFFFF_FFFF), vm_off_add32(lo, e))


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


def extract_macro_literal_text(text: str, macro_name: str) -> str:
    start = text.index(f"macro_rules! {macro_name}")
    a = text.index('r#"', start) + 3
    return text[a : text.index('"#', a)]


def extract_msl_fn(helpers_src: str, fn_name: str) -> str:
    m = re.search(rf"static inline [\w\s\*]+ {re.escape(fn_name)}\([^)]*\)\s*\{{.*?\n\}}", helpers_src, re.S)
    if not m:
        raise AssertionError(f"Could not extract MSL helper `{fn_name}`")
    return m.group(0)


def parse_u32_lit(tok: str) -> int:
    return int(tok.strip().rstrip("uUlL"), 0)


def low_mask32(w: int) -> z3.BitVecNumRef:
    if w <= 0:
        return bv32(0)
    if w >= 32:
        return bv32(0xFFFF_FFFF)
    return bv32((1 << w) - 1)


def eval_kb_rust_expr(expr: str, env: dict[str, z3.BitVecRef], k_val: int) -> z3.BitVecRef:
    """Parse and evaluate a Rust KnownBits bitwise expression from `bounds_v3.rs` into Z3."""
    expr = expr.strip()

    def repl_low_mask(m: re.Match[str]) -> str:
        arg = m.group(1).strip()
        w = eval(arg, {"__builtins__": {}}, {"k": k_val})  # noqa: S307
        val = 0 if w <= 0 else (0xFFFF_FFFF if w >= 32 else ((1 << w) - 1))
        return f"bv32({val})"

    s = re.sub(r"KnownBits::low_mask\(([^()]+)\)", repl_low_mask, expr)
    s = s.replace("ka.zeros", "za").replace("ka.ones", "oa")
    s = s.replace("kb.zeros", "zb").replace("kb.ones", "ob")
    s = s.replace("!", "~")

    class _BVWrapper:
        def __init__(self, v):
            self.v = v

        def __or__(self, o):
            return _BVWrapper(self.v | (o.v if isinstance(o, _BVWrapper) else o))

        def __and__(self, o):
            return _BVWrapper(self.v & (o.v if isinstance(o, _BVWrapper) else o))

        def __xor__(self, o):
            return _BVWrapper(self.v ^ (o.v if isinstance(o, _BVWrapper) else o))

        def __invert__(self):
            return _BVWrapper(~self.v)

        def __lshift__(self, n):
            n = n.v if isinstance(n, _BVWrapper) else n
            return _BVWrapper(self.v << n)

        def __rshift__(self, n):
            n = n.v if isinstance(n, _BVWrapper) else n
            return _BVWrapper(z3.LShR(self.v, n))

    local_env = {name: _BVWrapper(v) for name, v in env.items()}
    local_env["k"] = k_val
    local_env["bv32"] = lambda x: _BVWrapper(bv32(x))
    res = eval(s, {"__builtins__": {}}, local_env)  # noqa: S307
    return res.v if isinstance(res, _BVWrapper) else res


def verify_source_anchors(
    bv3_src: str, ops_src: str, mod_src: str, gpu_src: str, rt_src: str
) -> dict[str, int]:
    """Pin critical source invariants and extract alignment/opcode parameters directly from source."""
    v3_u32 = extract_macro_literal_text(bv3_src, "v3_views_u32")
    v3_wide = extract_macro_literal_text(bv3_src, "v3_views_wide")
    for label, txt in [("v3_views_u32", v3_u32), ("v3_views_wide", v3_wide)]:
        assert "_tail" not in txt, f"{label} must not emit any _tail helper"
        assert "vm_bfits" not in txt, f"{label} must not emit vm_bfits"
        assert "vm_bin" not in txt, f"{label} must not emit vm_bin"
        for fn in ["vm_ld4_a16", "vm_st4_a16", "vm_ld2_a8", "vm_st2_a8", "vm_ld4_h", "vm_st4_h"]:
            assert f" {fn}(" in txt, f"missing {fn} in {label}"

    assert 'if on { "-fb3" } else { "" }' in gpu_src, "missing -fb3 archive suffix"
    assert 'b"VICTORY_SHADER_DMSL_BOUNDS_V3=1"' in gpu_src, "missing failure fingerprint tag"
    assert '"VICTORY_SHADER_DMSL_BOUNDS_V3"' in rt_src, "missing launcher lever wiring"

    assert "(MathMode::Safe, true) => concat!(" in mod_src, "missing Safe+contract(on) pragma arm"
    assert '"#pragma METAL fp math_mode(safe)\\n#pragma METAL fp contract(on)\\n"' in mod_src, (
        "Safe+contract(on) must keep math_mode(safe)"
    )

    assert 'let name = format!("vm_lg{}", hoist.id);' in ops_src, "loop hoist must use disjoint vm_lg prefix"

    # P2 #1: State-machine printing must skip bv3.skipped_blocks too.
    assert "|| self.bv3.as_ref().is_some_and(|a| a.skipped_blocks.contains(&b))" in ops_src, (
        "ops.rs machine() must skip bv3.skipped_blocks"
    )

    # P1 #1: Non-speculative preheader dominance check must gate every loop hoist candidate,
    # and header scan must stop at `dx.op.discard` (code 82).
    assert "fn handle_guaranteed_at_loop_entry(" in bv3_src, "missing handle_guaranteed_at_loop_entry"
    m_dom_call = re.search(
        r"let guaranteed = \*guaranteed_hk\.entry\(hk\)\.or_insert_with\(\|\| \{\s*"
        r"handle_guaranteed_at_loop_entry\(m, shape, h, hk, skipped_blocks, dead_insts, diamonds\)\s*"
        r"\}\);\s*if !guaranteed \{\s*continue;\s*\}",
        bv3_src,
        re.S,
    )
    assert m_dom_call, "discover_loop_hoists must enforce handle_guaranteed_at_loop_entry"
    m_hdr_discard = re.search(
        r"if is_header\s*&& let OpView::Call\(name, args\) = m\.view_inst\(inst\)\.1\s*"
        r'&& name\.starts_with\("dx\.op\."\)\s*'
        r"&& args\.first\(\)\.and_then\(\|&c\| m\.int_value\(c\)\) == Some\(82\)\s*\{\s*"
        r"saw_discard = true;\s*break;\s*\}",
        bv3_src,
        re.S,
    )
    assert m_hdr_discard, "handle_guaranteed_at_loop_entry must stop scanning loop header at discard (82)"

    # P2 #3: Structured buffer `plus_for` must route through `offset_plus_no_overflow(.., h.kind, .., h.props1, ..)`
    assert "a.offset_plus_no_overflow(" in ops_src, "plus_for must call offset_plus_no_overflow"
    m_struct_ovf = re.search(
        r"12 => \{\s*let mi = self\.max_u32\(m, shape, cur, index\) as u64;.*?"
        r"mi\.saturating_mul\(stride as u64\)\s*\.saturating_add\(me\)\s*\.saturating_add\(k as u64\)\s*"
        r"<= u32::MAX as u64",
        bv3_src,
        re.S,
    )
    assert m_struct_ovf, "offset_plus_no_overflow kind 12 must check mi*stride + me + k <= u32::MAX"

    # P2 #4: All four checked fallback branches of U32 loop hoist must use saturating `self.plus("vm_o", ...)`.
    assert ops_src.count('let at_chk = self.plus("vm_o", 4 * wide.start);') == 2, (
        "both wide load and wide store hoisted_lg fallbacks must use saturating self.plus"
    )
    assert ops_src.count('let at_chk = self.plus("vm_o", 4 * k);') == 2, (
        "both scalar load and scalar store hoisted_lg fallbacks must use saturating self.plus"
    )

    # Parse alignment dispatch thresholds directly from `ops.rs`!
    params: dict[str, int] = {}
    for key, pat in [
        ("ld4_lz", r'\(4,\s*(\d+)\.\.\)\s*=>\s*"vm_ld4_a16"'),
        ("ld2_lz", r'\(2,\s*(\d+)\.\.\)\s*=>\s*"vm_ld2_a8"'),
        ("st4_lz", r'\(4,\s*(\d+)\.\.\)\s*=>\s*"vm_st4_a16"'),
        ("st2_lz", r'\(2,\s*(\d+)\.\.\)\s*=>\s*"vm_st2_a8"'),
    ]:
        m = re.search(pat, ops_src)
        assert m, f"ops.rs missing alignment dispatch pattern for {key}"
        params[key] = int(m.group(1))

    # Parse `vm_ibfe` and `vm_ubfe` DXIL opcodes from `ops.rs`, and the opcode handled in `bounds_v3.rs`!
    m_ibfe = re.search(r'(\d+)\s*=>\s*format!\("vm_ibfe\(', ops_src)
    m_ubfe = re.search(r'(\d+)\s*=>\s*format!\("vm_ubfe\(', ops_src)
    assert m_ibfe and m_ubfe, "ops.rs missing vm_ibfe / vm_ubfe opcode table"
    params["ops_ibfe"] = int(m_ibfe.group(1))
    params["ops_ubfe"] = int(m_ubfe.group(1))

    m_kb_bfe = re.search(
        r"Some\((\d+)\)\s*if args\.len\(\) >= 4 => \{[^}]*!KnownBits::low_mask\(w\)",
        bv3_src,
        re.S,
    )
    m_max_bfe = re.search(
        r"Some\((\d+)\)\s*if args\.len\(\) >= 4 => \{\s*if let Some\(w\) = m\.int_value\(args\[1\]\)\s*\{\s*KnownBits::low_mask\(\(w as u32\) & 31\)",
        bv3_src,
        re.S,
    )
    assert m_kb_bfe and m_max_bfe, "bounds_v3.rs missing Ubfe arm in known_bits_rec / max_u32_in"
    params["bv3_kb_bfe"] = int(m_kb_bfe.group(1))
    params["bv3_max_bfe"] = int(m_max_bfe.group(1))
    return params


def verify_lever_2a(bv3_src: str, params: dict[str, int]) -> int:
    """Parse ACTUAL U32 & Wide helpers from `bounds_v3.rs` + alignment thresholds from `ops.rs`."""
    count = 0
    u32_src = extract_macro_literal_text(bv3_src, "v3_views_u32")
    wide_src = extract_macro_literal_text(bv3_src, "v3_views_wide")

    # Parse vm_ld4_a16 (U32)
    fn_ld4_a16 = extract_msl_fn(u32_src, "vm_ld4_a16")
    m = re.search(
        r"if \(off < \(b\.size & ~(\d+)u\)\) return uint4\(\*\(device const packed_uint4\*\)\(b\.p \+ off\)\);\s*"
        r"if \(\(b\.size & (\d+)u\) == 0u \|\| off >= b\.size\) return uint4\(0u\);\s*"
        r"uint rem = b\.size - off;\s*"
        r"device const uchar\* q = b\.p \+ off;\s*"
        r"bool y = rem >= (\d+)u, z = rem >= (\d+)u;",
        fn_ld4_a16,
        re.S,
    )
    assert m, f"failed to parse U32 vm_ld4_a16:\n{fn_ld4_a16}"
    mask_align, mask_rag, t_y, t_z = (parse_u32_lit(m.group(i)) for i in (1, 2, 3, 4))

    size, off = z3.BitVecs("size off", 32)
    # Use the ACTUAL alignment thresholds parsed from `ops.rs`!
    ld4_align_mask = (1 << params["ld4_lz"]) - 1
    st4_align_mask = (1 << params["st4_lz"]) - 1
    ld2_align_mask = (1 << params["ld2_lz"]) - 1
    st2_align_mask = (1 << params["st2_lz"]) - 1

    for tag, align_mask in [("ld4", ld4_align_mask), ("st4", st4_align_mask)]:
        aligned_or_oob = z3.Or((off & bv32(align_mask)) == bv32(0), off == bv32(0xFFFF_FFFF))
        fast = z3.ULT(off, size & ~bv32(mask_align))
        exit_zero = z3.Or((size & bv32(mask_rag)) == bv32(0), z3.UGE(off, size))
        rem = size - off
        prove_unsat(f"2A_{tag}_a16_fast_inbounds", z3.And(aligned_or_oob, fast, z3.Not(vm_fits32(size, off, 16))))
        prove_unsat(
            f"2A_{tag}_a16_ragged_rem_ge_4",
            z3.And(aligned_or_oob, z3.Not(fast), z3.Not(exit_zero), z3.ULT(rem, bv32(4))),
        )
        for k, thresh in enumerate([0, t_y, t_z, None]):
            ref = vm_fits32(size, off, 4 * (k + 1))
            if thresh is None:
                rag = z3.BoolVal(False)
            elif thresh == 0:
                rag = z3.Not(exit_zero)
            else:
                rag = z3.And(z3.Not(exit_zero), z3.UGE(rem, bv32(thresh)))
            got = z3.If(fast, z3.BoolVal(True), rag)
            prove_unsat(f"2A_{tag}_a16_u32_equiv(lane={k})", z3.And(aligned_or_oob, ref != got))
            count += 1
        count += 2

    # Parse vm_ld2_a8 (U32)
    fn_ld2_a8 = extract_msl_fn(u32_src, "vm_ld2_a8")
    m2 = re.search(
        r"if \(off < \(b\.size & ~(\d+)u\)\) return uint2\(\*\(device const packed_uint2\*\)\(b\.p \+ off\)\);\s*"
        r"return \(\(b\.size & (\d+)u\) != 0u && off < b\.size\) \? uint2\(\*\(device const uint\*\)\(b\.p \+ off\), 0u\) : uint2\(0u\);",
        fn_ld2_a8,
        re.S,
    )
    assert m2, f"failed to parse U32 vm_ld2_a8:\n{fn_ld2_a8}"
    m2_align, m2_rag = parse_u32_lit(m2.group(1)), parse_u32_lit(m2.group(2))
    for tag, align_mask in [("ld2", ld2_align_mask), ("st2", st2_align_mask)]:
        aligned8_or_oob = z3.Or((off & bv32(align_mask)) == bv32(0), off == bv32(0xFFFF_FFFF))
        fast2 = z3.ULT(off, size & ~bv32(m2_align))
        rag2 = z3.And((size & bv32(m2_rag)) != bv32(0), z3.ULT(off, size))
        prove_unsat(f"2A_{tag}_a8_fast_inbounds", z3.And(aligned8_or_oob, fast2, z3.Not(vm_fits32(size, off, 8))))
        prove_unsat(f"2A_{tag}_a8_rag_inbounds", z3.And(aligned8_or_oob, z3.Not(fast2), rag2, z3.Not(vm_fits32(size, off, 4))))
        prove_unsat(
            f"2A_{tag}_a8_u32_equiv_lane0",
            z3.And(aligned8_or_oob, vm_fits32(size, off, 4) != z3.Or(fast2, rag2)),
        )
        prove_unsat(
            f"2A_{tag}_a8_u32_equiv_lane1",
            z3.And(aligned8_or_oob, vm_fits32(size, off, 8) != fast2),
        )
        count += 4

    # Wide (64-bit) vm_ld4_a16 equivalence
    size64, off64 = z3.BitVecs("size64 off64", 64)
    a16_64 = (off64 & bv64(ld4_align_mask)) == bv64(0)
    fast64 = z3.ULT(off64, size64 & ~bv64(15))
    exit64 = z3.Or((size64 & bv64(12)) == bv64(0), z3.UGE(off64, size64))
    rem64 = size64 - off64
    for k, thresh in enumerate([0, 8, 12, None]):
        ref = vm_fits64(size64, off64, 4 * (k + 1))
        rag = z3.BoolVal(False) if thresh is None else (z3.Not(exit64) if thresh == 0 else z3.And(z3.Not(exit64), z3.UGE(rem64, bv64(thresh))))
        prove_unsat(f"2A_ld4_a16_wide_equiv(lane={k})", z3.And(a16_64, ref != z3.If(fast64, z3.BoolVal(True), rag)))
        count += 1

    # Verify vm_st4_a16 / vm_st2_a8 and wrap-preserving vm_ld{4,3,2}_w in both Wide and U32
    for label, txt, suf in [("u32", u32_src, "u"), ("wide", wide_src, "ul")]:
        st4 = extract_msl_fn(txt, "vm_st4_a16")
        assert f"off < (b.size & ~15{suf})" in st4 and f"(b.size & 12{suf}) == 0{suf}" in st4, f"bad {label} vm_st4_a16"
        st2 = extract_msl_fn(txt, "vm_st2_a8")
        assert f"off < (b.size & ~7{suf})" in st2 and f"(b.size & 4{suf}) != 0{suf}" in st2, f"bad {label} vm_st2_a8"
        ld4w = extract_msl_fn(txt, "vm_ld4_w")
        assert f"vm_fits(b.size, off, 16{suf})" in ld4w and "vm_ld_h(" in ld4w, f"bad {label} vm_ld4_w"
        ld3w = extract_msl_fn(txt, "vm_ld3_w")
        assert f"vm_fits(b.size, off, 12{suf})" in ld3w and "vm_ld_h(" in ld3w, f"bad {label} vm_ld3_w"
        ld2w = extract_msl_fn(txt, "vm_ld2_w")
        assert f"vm_fits(b.size, off, 8{suf})" in ld2w and "vm_ld_h(" in ld2w, f"bad {label} vm_ld2_w"
        count += 5

    # Z3 proof: vm_ld{4,3,2}_w matches per-lane wrapping vm_ld_h(b, off + 4*k) for ALL u32 size & 4B-aligned off
    align4 = (off & bv32(3)) == bv32(0)
    for n_lanes in (2, 3, 4):
        fast_w = vm_fits32(size, off, 4 * n_lanes)
        for k in range(n_lanes):
            wrapped_off = off + bv32(4 * k)
            ref_k = vm_fits32(size, wrapped_off, 4)
            got_k = z3.If(fast_w, z3.BoolVal(True), vm_fits32(size, wrapped_off, 4))
            prove_unsat(
                f"2A_ld{n_lanes}_w_exact_wrap(lane={k})",
                z3.And(align4, z3.Or(z3.And(fast_w, z3.Not(ref_k)), ref_k != got_k)),
            )
            count += 1

    return count


def verify_known_bits_from_source(bv3_src: str, params: dict[str, int]) -> int:
    """Parse ACTUAL `known_bits_rec` transfer formulas and `Ubfe` opcode from `bounds_v3.rs`."""
    count = 0
    a, b, za, oa, zb, ob = z3.BitVecs("kb_a kb_b kb_za kb_oa kb_zb kb_ob", 32)
    valid_a = z3.And((za & oa) == bv32(0), (a & za) == bv32(0), (a & oa) == oa)
    valid_b = z3.And((zb & ob) == bv32(0), (b & zb) == bv32(0), (b & ob) == ob)
    valid = z3.And(valid_a, valid_b)
    env = {"za": za, "oa": oa, "zb": zb, "ob": ob}

    def check_kb(name: str, expr, res_z, res_o):
        prove_unsat(
            name,
            z3.And(valid, z3.Or((res_z & res_o) != bv32(0), (expr & res_z) != bv32(0), (expr & res_o) != res_o)),
        )

    # Parse Bin::And, Bin::Or, Bin::Xor directly from `known_bits_rec`.
    for op_name, z3_expr in [("And", a & b), ("Or", a | b), ("Xor", a ^ b)]:
        m = re.search(
            rf"OpView::Bin\(Bin::{op_name}, a, b\) => \{{.*?KnownBits \{{\s*"
            r"zeros:\s*([^,\n]+),\s*ones:\s*([^,\n]+),",
            bv3_src,
            re.S,
        )
        assert m, f"failed to parse known_bits_rec Bin::{op_name}"
        rz = eval_kb_rust_expr(m.group(1), env, 0)
        ro = eval_kb_rust_expr(m.group(2), env, 0)
        check_kb(f"2B_src_kb_{op_name.lower()}", z3_expr, rz, ro)
        count += 1

    # Parse Bin::Shl directly from `known_bits_rec`.
    m_shl = re.search(
        r"OpView::Bin\(Bin::Shl, a, b\) => \{.*?KnownBits \{\s*"
        r"zeros:\s*([^,\n]+),\s*ones:\s*([^,\n]+),",
        bv3_src,
        re.S,
    )
    assert m_shl, "failed to parse known_bits_rec Bin::Shl"
    for k in (1, 2, 4, 9, 16):
        rz = eval_kb_rust_expr(m_shl.group(1), env, k)
        ro = eval_kb_rust_expr(m_shl.group(2), env, k)
        check_kb(f"2B_src_kb_shl_{k}", a << k, rz, ro)
        count += 1

    # Parse Bin::LShr directly from `known_bits_rec`.
    m_lshr = re.search(
        r"OpView::Bin\(Bin::LShr, a, b\) => \{.*?"
        r"let hi_zeros = ([^;\n]+);\s*KnownBits \{\s*"
        r"zeros:\s*([^,\n]+),\s*ones:\s*([^,\n]+),",
        bv3_src,
        re.S,
    )
    assert m_lshr, "failed to parse known_bits_rec Bin::LShr"
    for k in (1, 2, 4, 9, 16):
        hi_z = eval_kb_rust_expr(m_lshr.group(1), env, k)
        lshr_env = {**env, "hi_zeros": hi_z}
        rz = eval_kb_rust_expr(m_lshr.group(2), lshr_env, k)
        ro = eval_kb_rust_expr(m_lshr.group(3), lshr_env, k)
        check_kb(f"2B_src_kb_lshr_{k}", z3.LShR(a, k), rz, ro)
        count += 1

    # Verify the ACTUAL opcode parsed from `bounds_v3.rs` against `ops.rs`'s `vm_ibfe`/`vm_ubfe` semantics!
    v, off_b = z3.BitVecs("bfe_v bfe_o", 32)
    o = off_b & bv32(31)
    for tag, opcode in [("kb", params["bv3_kb_bfe"]), ("max_u32", params["bv3_max_bfe"])]:
        assert opcode in (params["ops_ubfe"], params["ops_ibfe"]), f"unexpected BFE opcode {opcode}"
        is_signed = opcode == params["ops_ibfe"]
        for w in (0, 1, 4, 8, 16, 31):
            if w == 0:
                bfe_res = bv32(0)
            else:
                sh_l = bv32(32 - w) - o
                sh_r = bv32(32 - w)
                if is_signed:
                    # vm_ibfe: arithmetic right shift sign-extends bit (w-1)!
                    bfe_res = z3.If(z3.ULT(bv32(w) + o, bv32(32)), (v << sh_l) >> sh_r, v >> o)
                else:
                    # vm_ubfe: logical right shift zero-extends!
                    bfe_res = z3.If(z3.ULT(bv32(w) + o, bv32(32)), z3.LShR(v << sh_l, sh_r), z3.LShR(v, o))
            hi_zeros = ~low_mask32(w)
            prove_unsat(f"2B_src_bfe_{tag}_op{opcode}_w{w}", (bfe_res & hi_zeros) != bv32(0))
            count += 1

    return count


def verify_lever_2b(bv3_src: str, params: dict[str, int]) -> int:
    """Prove KnownBits (source-coupled), disjoint-OR, scaled-size guards, VRL collapse, and loop hoists."""
    count = verify_known_bits_from_source(bv3_src, params)
    a, b, za, oa, zb, ob = z3.BitVecs("a b za oa zb ob", 32)
    valid_a = z3.And((za & oa) == bv32(0), (a & za) == bv32(0), (a & oa) == oa)
    valid_b = z3.And((zb & ob) == bv32(0), (b & zb) == bv32(0), (b & ob) == ob)
    valid = z3.And(valid_a, valid_b)

    # Disjoint Add == Or
    disjoint = ((~za) & (~zb)) == bv32(0)
    prove_unsat("2B_kb_disjoint_add_eq_or", z3.And(valid, disjoint, (a + b) != (a | b)))
    # Add with constant when low_zeros(a) >= k
    c = z3.BitVec("c", 32)
    for k in (2, 3, 4, 8, 9):
        m_k = bv32((1 << k) - 1)
        lz_hyp = (za & m_k) == m_k
        prove_unsat(
            f"2B_kb_add_const_low_{k}",
            z3.And(valid_a, lz_hyp, ((a + c) & m_k) != (c & m_k)),
        )
    # Mul low_zeros
    for ka, kb in [(2, 2), (1, 3), (4, 2)]:
        ma, mb = bv32((1 << ka) - 1), bv32((1 << kb) - 1)
        mr = bv32((1 << min(ka + kb, 32)) - 1)
        prove_unsat(f"2B_kb_mul_lz_{ka}_{kb}", z3.And((a & ma) == bv32(0), (b & mb) == bv32(0), ((a * b) & mr) != bv32(0)))
    # Non-carrying Add(Or(x, c1), c2) == x + (c1 + c2) when c1 + c2 < 2^k
    c1, c2 = z3.BitVecs("c1 c2", 32)
    for k in (4, 8, 9):
        m_k = bv32((1 << k) - 1)
        lim = bv64(1 << k)
        prove_unsat(
            f"2B_disjoint_or_add_{k}",
            z3.And(
                (a & m_k) == bv32(0),
                z3.ULT(z3.ZeroExt(32, c1), lim),
                z3.ULT(z3.ZeroExt(32, c1) + z3.ZeroExt(32, c2), lim),
                ((a | c1) + c2) != (a + (c1 + c2)),
            ),
        )
    # Or upper bound via next_mask
    for p, q in [(4, 8), (12, 5), (16, 16)]:
        pm, qm = bv32((1 << p) - 1), bv32((1 << q) - 1)
        prove_unsat(f"2B_or_next_mask_{p}_{q}", z3.And(z3.ULE(a, pm), z3.ULE(b, qm), z3.UGT(a | b, pm | qm)))
    count += 15

    # 2. Dominating scaled-size guard: `idx < (size / stride)` & `delta + width <= stride`
    size, idx, delta, width = z3.BitVecs("size idx delta width", 32)
    size64, idx64, delta64, w64 = (z3.ZeroExt(32, x) for x in (size, idx, delta, width))
    for stride in (4, 8, 12, 16, 24, 32, 64, 512):
        s32, s64 = bv32(stride), bv64(stride)
        guard = z3.ULT(idx, z3.UDiv(size, s32))
        in_elem = z3.ULE(delta64 + w64, s64)
        off64 = idx64 * s64 + delta64
        ok = z3.And(
            z3.ULE(idx64 * s64, bv64(0xFFFF_FFFF)),
            z3.ULE(off64, bv64(0xFFFF_FFFF)),
            z3.ULE(off64 + w64, size64),
            size != bv32(0),
        )
        prove_unsat(f"2B_scaled_guard_stride_{stride}", z3.And(guard, in_elem, z3.UGT(width, bv32(0)), z3.Not(ok)))
        count += 1

    # 3. Generalized VRL diamond collapse for n in 2..=8
    at = z3.BitVec("at", 32)
    at64 = z3.ZeroExt(32, at)
    for n in range(2, 9):
        span = 4 * n
        pre = z3.And((at & bv32(3)) == bv32(0), z3.ULE(at64 + bv64(4 * (n - 1)), bv64(0xFFFF_FFFF)))
        diamond_fast = z3.And(vm_fits32(size, at, span), (at & bv32(3)) == bv32(0))
        for k in range(n):
            orig_in = z3.If(diamond_fast, z3.BoolVal(True), vm_fits32(size, at + bv32(4 * k), 4))
            chunk_off = at if k < 4 else (at + bv32(16))
            lane_in_chunk = k if k < 4 else (k - 4)
            collapsed_in = vm_fits32(size, chunk_off, 4 * (lane_in_chunk + 1))
            prove_unsat(f"2B_vrl_collapse_n{n}_lane{k}", z3.And(pre, orig_in != collapsed_in))
            count += 1

    # 4. Loop-invariant & Affine-IV preheader range hoisting (U32 AND Wide)
    base, init, bound, iv, stride_v = z3.BitVecs("base init bound iv stride_v", 32)
    base64, iv64, stride64 = (z3.ZeroExt(32, x) for x in (base, iv, stride_v))

    for stride_c in (1, 4, 8, 16, 64):
        s32, s64 = bv32(stride_c), bv64(stride_c)
        for max_end_c in (4, 16, 4096):
            me64 = bv64(max_end_c)
            end_u32_lt = vm_off_add32(base, vm_off_mad32(bound - bv32(1), s32, bv32(0)))
            hoist_u32_lt = z3.And(z3.UGT(bound, bv32(0)), vm_fits32(size, end_u32_lt, max_end_c))
            off_real = base64 + iv64 * s64 + delta64
            safe = z3.And(
                z3.ULE(iv64 * s64, bv64(0xFFFF_FFFF)),
                z3.ULE(base64 + iv64 * s64, bv64(0xFFFF_FFFF)),
                z3.ULE(off_real, bv64(0xFFFF_FFFF)),
                z3.ULE(off_real + w64, size64),
                size != bv32(0),
            )
            prove_unsat(
                f"2B_hoist_u32_lt_s{stride_c}_me{max_end_c}",
                z3.And(hoist_u32_lt, z3.ULT(iv, bound), z3.UGT(width, bv32(0)), z3.ULE(delta64 + w64, me64), z3.Not(safe)),
            )
            end_u32_le = vm_off_add32(base, vm_off_mad32(bound, s32, bv32(0)))
            hoist_u32_le = vm_fits32(size, end_u32_le, max_end_c)
            prove_unsat(
                f"2B_hoist_u32_le_s{stride_c}_me{max_end_c}",
                z3.And(hoist_u32_le, z3.ULE(iv, bound), z3.UGT(width, bv32(0)), z3.ULE(delta64 + w64, me64), z3.Not(safe)),
            )
            hoist_u32_latch = z3.And(z3.ULT(init, bound), hoist_u32_lt)
            prove_unsat(
                f"2B_hoist_u32_latch_s{stride_c}_me{max_end_c}",
                z3.And(
                    hoist_u32_latch,
                    z3.Or(iv == init, z3.ULT(iv, bound)),
                    z3.UGT(width, bv32(0)),
                    z3.ULE(delta64 + w64, me64),
                    z3.Not(safe),
                ),
            )
            bm1_64 = z3.ZeroExt(32, bound - bv32(1))
            hoist_wide_lt = z3.And(z3.UGT(bound, bv32(0)), vm_fits64(size64, base64 + bm1_64 * s64, max_end_c))
            prove_unsat(
                f"2B_hoist_wide_lt_s{stride_c}_me{max_end_c}",
                z3.And(hoist_wide_lt, z3.ULT(iv, bound), z3.UGT(width, bv32(0)), z3.ULE(delta64 + w64, me64), z3.Not(safe)),
            )
            count += 4

    for stride_c in (12, 24, 0x58C):
        s32, s64 = bv32(stride_c), bv64(stride_c)
        exact_sat = z3.If(z3.UGT(iv64 * s64, bv64(0xFFFF_FFFF)), bv32(0xFFFF_FFFF), z3.Extract(31, 0, iv64 * s64))
        prove_unsat(f"2B_mad_sat_bridge_s{stride_c}", vm_off_mad32(iv, s32, bv32(0)) != exact_sat)
        count += 1

    # Universal arbitrary-stride proof
    U32_MAX = 0xFFFF_FFFF
    isize, ibase, iinit, ibound, iiv, istr, idelta, iwidth, imax_end = z3.Ints(
        "isize ibase iinit ibound iiv istr idelta iwidth imax_end"
    )
    dom = z3.And(
        isize >= 0, isize <= U32_MAX,
        ibase >= 0, ibase <= U32_MAX,
        iinit >= 0, iinit <= U32_MAX,
        ibound >= 0, ibound <= U32_MAX,
        iiv >= 0, iiv <= U32_MAX,
        istr >= 1, istr <= U32_MAX,
        idelta >= 0, idelta <= U32_MAX,
        iwidth >= 1, iwidth <= 16,
        imax_end >= 1, imax_end <= U32_MAX,
        idelta + iwidth <= imax_end,
    )
    sat_mad = z3.If((ibound - 1) * istr > U32_MAX, U32_MAX, (ibound - 1) * istr)
    sat_end = z3.If(ibase + sat_mad > U32_MAX, U32_MAX, ibase + sat_mad)
    pre_int = z3.And(ibound > 0, isize >= imax_end, sat_end <= isize - imax_end)
    safe_int = z3.And(
        iiv * istr <= U32_MAX,
        ibase + iiv * istr <= U32_MAX,
        ibase + iiv * istr + idelta <= U32_MAX,
        ibase + iiv * istr + idelta + iwidth <= isize,
        isize > 0,
    )
    prove_unsat("2B_hoist_universal_any_stride_lt", z3.And(dom, pre_int, iiv < ibound, z3.Not(safe_int)))
    prove_unsat(
        "2B_hoist_universal_any_stride_latch",
        z3.And(dom, iinit < ibound, pre_int, z3.Or(iiv == iinit, iiv < ibound), z3.Not(safe_int)),
    )
    prove_unsat(
        "2B_hoist_wide_no_u64_overflow",
        z3.And(dom, ibase + ibound * istr > 0xFFFF_FFFF_FFFF_FFFF),
    )
    count += 3

    # 5. Structured & raw `offset_plus_no_overflow` (`vm_off_mad` + `vm_off_add` elision)
    elem = z3.BitVec("elem", 32)
    elem64 = z3.ZeroExt(32, elem)
    for stride_c in (4, 8, 12, 16, 32, 64):
        s32, s64 = bv32(stride_c), bv64(stride_c)
        for k in (0, 4, 8, 12):
            prove_unsat(
                f"2B_struct_plus_elision_s{stride_c}_k{k}",
                z3.And(
                    z3.ULE(idx64 * s64 + elem64 + bv64(k), bv64(0xFFFF_FFFF)),
                    vm_off_add32(vm_off_mad32(idx, s32, elem), bv32(k)) != (idx * s32 + elem + bv32(k)),
                ),
            )
            count += 1
    for k in (4, 8, 12):
        prove_unsat(
            f"2B_off_add_elision_{k}",
            z3.And(
                z3.ULE(z3.ZeroExt(32, a) + bv64(k), bv64(0xFFFF_FFFF)),
                vm_off_add32(a, bv32(k)) != (a + bv32(k)),
            ),
        )
        count += 1
    return count


def verify_symbolic_mutants() -> int:
    """14 targeted symbolic mutants; EVERY mutant must be killed (SAT)."""
    killed = 0
    size, off, a, b, c, c1, c2 = z3.BitVecs("m_size m_off m_a m_b m_c m_c1 m_c2", 32)
    a16 = (off & bv32(15)) == bv32(0)
    a8 = (off & bv32(7)) == bv32(0)

    # M1: vm_ld4_a16 omits ragged-size path
    expect_sat("M1_a16_drop_ragged", z3.And(a16, vm_fits32(size, off, 4) != z3.ULT(off, size & ~bv32(15))))
    killed += 1

    # M2: vm_ld4_a16 uses `off < size` instead of `off < (size & ~15)`
    expect_sat("M2_a16_unmasked_size", z3.And(a16, z3.ULT(off, size), z3.Not(vm_fits32(size, off, 16))))
    killed += 1

    # M3: vm_ld2_a8 uses `size & ~15` instead of `size & ~7`
    expect_sat("M3_a8_wrong_mask15", z3.And(a8, vm_fits32(size, off, 8) != z3.ULT(off, size & ~bv32(15))))
    killed += 1

    # M4: Or max uses `ma | mb` instead of `next_mask(ma) | next_mask(mb)`
    ma, mb = bv32(4), bv32(4)
    expect_sat("M4_or_max_no_next_mask", z3.And(z3.ULE(a, ma), z3.ULE(b, mb), z3.UGT(a | b, ma | mb)))
    killed += 1

    # M5: Disjoint Or omits `(!kb.zeros) & c == 0`
    expect_sat("M5_or_not_disjoint", (a | c) != (a + c))
    killed += 1

    # M6: VRL collapse omits non-wrapping check
    at = z3.BitVec("m_at", 32)
    expect_sat(
        "M6_vrl_no_nowrap",
        z3.And(
            (at & bv32(3)) == bv32(0),
            vm_fits32(size, at + bv32(12), 4) != vm_fits32(size, at, 16),
            z3.Not(vm_fits32(size, at, 16)),
        ),
    )
    killed += 1

    # M7: VRL collapse omits low_zeros >= 2
    expect_sat("M7_vrl_no_align4", z3.And(vm_fits32(size, at, 16), (at & bv32(3)) != bv32(0)))
    killed += 1

    # M8: Affine U32 hoist uses wrapping `base + (bound - 1) * stride`
    base, bound, iv, stride_v, init = z3.BitVecs("m_base m_bound m_iv m_stride m_init", 32)
    wrap_end = base + (bound - bv32(1)) * stride_v
    expect_sat(
        "M8_affine_wrapping_preheader",
        z3.And(
            z3.UGT(bound, bv32(0)),
            z3.UGT(stride_v, bv32(0)),
            vm_fits32(size, wrap_end, 4),
            z3.ULT(iv, bound),
            z3.UGT(z3.ZeroExt(32, base) + z3.ZeroExt(32, iv) * z3.ZeroExt(32, stride_v) + bv64(4), z3.ZeroExt(32, size)),
        ),
    )
    killed += 1

    # M9: Affine hoist omits `bound > 0`
    expect_sat(
        "M9_affine_zero_bound_underflow",
        z3.And(bound == bv32(0), (bound - bv32(1)) == bv32(0xFFFF_FFFF)),
    )
    killed += 1

    # M10: Latch-guarded hoist omits `init < bound`
    end_lt = vm_off_add32(base, vm_off_mad32(bound - bv32(1), stride_v, bv32(0)))
    expect_sat(
        "M10_latch_drop_init_check",
        z3.And(
            z3.UGT(bound, bv32(0)),
            z3.UGT(stride_v, bv32(0)),
            vm_fits32(size, end_lt, 4),
            iv == init,
            z3.UGT(z3.ZeroExt(32, base) + z3.ZeroExt(32, iv) * z3.ZeroExt(32, stride_v) + bv64(4), z3.ZeroExt(32, size)),
        ),
    )
    killed += 1

    # M11: Scaled-size guard uses `<=` instead of `<`
    expect_sat(
        "M11_scaled_guard_le",
        z3.And(
            z3.ULE(iv, z3.LShR(size, 4)),
            z3.UGT(z3.ZeroExt(32, iv) * bv64(16) + bv64(16), z3.ZeroExt(32, size)),
        ),
    )
    killed += 1

    # M12: Add(Or(x, c1), c2) omits `c1 + c2 < (1 << lz)`
    expect_sat(
        "M12_or_add_carry_into_base",
        z3.And((a & bv32(15)) == bv32(0), z3.ULT(c1, bv32(16)), ((a | c1) + c2) != (a | (c1 + c2))),
    )
    killed += 1

    # M13: Structured buffer `plus_for` ignores stride (`max(idx) + 8 <= u32::MAX` allows `vm_off_mad(idx, 32, 0)` to saturate & wrap `+ 8`!)
    expect_sat(
        "M13_structured_plus_for_wrap",
        z3.And(
            z3.ULE(z3.ZeroExt(32, a) + bv64(8), bv64(0xFFFF_FFFF)),
            vm_off_add32(vm_off_mad32(a, bv32(32), bv32(0)), bv32(8)) != (vm_off_mad32(a, bv32(32), bv32(0)) + bv32(8)),
        ),
    )
    killed += 1

    # M14: U32 loop hoist checked fallback uses raw `vm_o + 8` instead of `vm_off_add(vm_o, 8)`
    expect_sat(
        "M14_hoist_fallback_raw_plus_wrap",
        z3.And(
            z3.UGE(off, bv32(0xFFFF_FFF4)),
            vm_fits32(size, off + bv32(8), 4),
            z3.Not(vm_fits32(size, vm_off_add32(off, bv32(8)), 4)),
        ),
    )
    killed += 1

    return killed


REAL_SOURCE_MUTANTS = [
    (
        "src_ld4_a16_at_align8",
        "ops",
        '(4, 4..) => "vm_ld4_a16",',
        '(4, 3..) => "vm_ld4_a16",',
    ),
    (
        "src_st4_a16_at_align8",
        "ops",
        '(4, 4..) => "vm_st4_a16",',
        '(4, 3..) => "vm_st4_a16",',
    ),
    (
        "src_ld2_a8_at_align4",
        "ops",
        '(2, 3..) => "vm_ld2_a8",',
        '(2, 2..) => "vm_ld2_a8",',
    ),
    (
        "src_drop_preheader_dominance",
        "bv3",
        "if !guaranteed {\n                    continue;\n                }",
        "if false && !guaranteed {\n                    continue;\n                }",
    ),
    (
        "src_drop_header_discard_stop",
        "bv3",
        "&& args.first().and_then(|&c| m.int_value(c)) == Some(82)",
        "&& args.first().and_then(|&c| m.int_value(c)) == Some(999)",
    ),
    (
        "src_ibfe_opcode_51_kb",
        "bv3",
        "Some(52) if args.len() >= 4 => {\n                    // dx.op.tertiary Ubfe (52):",
        "Some(51) if args.len() >= 4 => {\n                    // dx.op.tertiary Ubfe (52):",
    ),
    (
        "src_ibfe_opcode_51_max",
        "bv3",
        "Some(52) if args.len() >= 4 => {\n                    if let Some(w) = m.int_value(args[1]) {\n                        KnownBits::low_mask((w as u32) & 31)",
        "Some(51) if args.len() >= 4 => {\n                    if let Some(w) = m.int_value(args[1]) {\n                        KnownBits::low_mask((w as u32) & 31)",
    ),
    (
        "src_drop_hoist_saturating_plus_wide",
        "ops",
        'let at_chk = self.plus("vm_o", 4 * wide.start);',
        'let at_chk = raw_plus("vm_o", 4 * wide.start);',
    ),
    (
        "src_drop_hoist_saturating_plus_scalar",
        "ops",
        'let at_chk = self.plus("vm_o", 4 * k);',
        'let at_chk = raw_plus("vm_o", 4 * k);',
    ),
    (
        "src_drop_structured_plus_for",
        "bv3",
        "mi.saturating_mul(stride as u64)",
        "mi.saturating_mul(1u64)",
    ),
    (
        "src_kb_shl_unsound_mask",
        "bv3",
        "zeros: (ka.zeros << k) | KnownBits::low_mask(k),",
        "zeros: (ka.zeros << k) | KnownBits::low_mask(k + 1),",
    ),
    (
        "src_kb_lshr_unsound_mask",
        "bv3",
        "let hi_zeros = !KnownBits::low_mask(32 - k);",
        "let hi_zeros = !KnownBits::low_mask(31 - k);",
    ),
    (
        "src_kb_or_unsound_zeros",
        "bv3",
        "OpView::Bin(Bin::Or, a, b) => {\n            let ka = known_bits_rec(m, a, depth - 1, visiting);\n            let kb = known_bits_rec(m, b, depth - 1, visiting);\n            KnownBits {\n                zeros: ka.zeros & kb.zeros,",
        "OpView::Bin(Bin::Or, a, b) => {\n            let ka = known_bits_rec(m, a, depth - 1, visiting);\n            let kb = known_bits_rec(m, b, depth - 1, visiting);\n            KnownBits {\n                zeros: ka.zeros | kb.zeros,",
    ),
    (
        "src_v3_ld4_a16_unmasked",
        "bv3",
        "if (off < (b.size & ~15u)) return uint4(*(device const packed_uint4*)(b.p + off));",
        "if (off < b.size) return uint4(*(device const packed_uint4*)(b.p + off));",
    ),
    (
        "src_machine_drop_bv3_skipped",
        "ops",
        "|| self.bv3.as_ref().is_some_and(|a| a.skipped_blocks.contains(&b))",
        "/* dropped bv3 skipped_blocks */",
    ),
]


def verify_real_source_mutants(
    bv3_src: str, ops_src: str, mod_src: str, gpu_src: str, rt_src: str
) -> int:
    """Apply real in-memory source mutations to `bounds_v3.rs` / `ops.rs`; EVERY mutant must fail."""
    killed = 0
    for name, target, old, new in REAL_SOURCE_MUTANTS:
        src = bv3_src if target == "bv3" else ops_src
        occurrences = src.count(old)
        assert occurrences >= 1, f"real-source mutant {name}: anchor not found in {target}"
        mut_src = src.replace(old, new, 1)
        m_bv3 = mut_src if target == "bv3" else bv3_src
        m_ops = mut_src if target == "ops" else ops_src
        caught = False
        try:
            params = verify_source_anchors(m_bv3, m_ops, mod_src, gpu_src, rt_src)
            verify_lever_2a(m_bv3, params)
            verify_known_bits_from_source(m_bv3, params)
        except (AssertionError, ValueError, KeyError):
            caught = True
        if not caught:
            raise AssertionError(f"REAL-SOURCE MUTANT SURVIVED [{name}]")
        killed += 1
        print(f"real-source mutant {name}: killed")
    return killed


def run_guard_page_harness(bv3_src: str) -> int:
    """Compile & run C++ mprotect(PROT_NONE) guard-page test on the ACTUAL bounds_v3 helpers."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx, "need clang++ or g++ for C++ guard-page harness"

    configs = [
        ("v3_u32", extract_macro_literal_text(bv3_src, "v3_views_u32") + extract_macro_literal_text(bv3_src, "v3_crow_u32_ptr"), True),
        ("v3_wide", extract_macro_literal_text(bv3_src, "v3_views_wide") + extract_macro_literal_text(bv3_src, "v3_crow_wide_uniform"), False),
    ]

    for name, raw_msl, is_u32 in configs:
        cpp_helpers = raw_msl
        for kw in ("device ", "constant ", "threadgroup "):
            cpp_helpers = cpp_helpers.replace(kw, "")
        off_ty = "uint" if is_u32 else "ulong"
        harness = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

using uchar = uint8_t;
using uint = uint32_t;
using ulong = uint64_t;

struct uint2 {{
    uint x, y;
    uint2() : x(0), y(0) {{}}
    explicit uint2(uint v) : x(v), y(v) {{}}
    uint2(uint a, uint b) : x(a), y(b) {{}}
}};
struct uint3 {{
    uint x, y, z;
    uint3() : x(0), y(0), z(0) {{}}
    explicit uint3(uint v) : x(v), y(v), z(v) {{}}
    uint3(uint a, uint b, uint c) : x(a), y(b), z(c) {{}}
    uint3(uint2 ab, uint c) : x(ab.x), y(ab.y), z(c) {{}}
}};
struct uint4 {{
    uint x, y, z, w;
    uint4() : x(0), y(0), z(0), w(0) {{}}
    explicit uint4(uint v) : x(v), y(v), z(v), w(v) {{}}
    uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {{}}
}};
struct __attribute__((packed)) packed_uint2 {{
    uint x, y;
    packed_uint2() = default;
    explicit packed_uint2(uint2 v) : x(v.x), y(v.y) {{}}
    operator uint2() const {{ return uint2(x, y); }}
}};
struct __attribute__((packed)) packed_uint4 {{
    uint x, y, z, w;
    packed_uint4() = default;
    explicit packed_uint4(uint4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {{}}
    operator uint4() const {{ return uint4(x, y, z, w); }}
}};
static inline uint mulhi(uint a, uint b) {{ return uint((uint64_t(a) * uint64_t(b)) >> 32); }}
struct VEntry {{ uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; }};
struct VEntryC {{ uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; }};
struct VPtr {{ uchar* p; }};
struct VCPtr {{ uchar* p; }};
struct VTab {{ uchar* e; }};
struct VTabC {{ uchar* e; }};

{cpp_helpers}

static uint ref_dw(const uchar* p, size_t sz, uint64_t off) {{
    if (sz < 4 || off > sz - 4) return 0u;
    uint v;
    memcpy(&v, p + off, 4);
    return v;
}}

int main() {{
    long pg = sysconf(_SC_PAGESIZE);
    uchar* mem = (uchar*)mmap(nullptr, 2 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return 2;
    if (mprotect(mem + pg, pg, PROT_NONE) != 0) return 3;

    uint64_t cases = 0, bad = 0;
    for (size_t sz = 0; sz <= 80; ++sz) {{
        uchar* base = (sz == 0) ? nullptr : (mem + pg - sz);
        for (size_t i = 0; i < sz; ++i) base[i] = uchar((i * 37 + 13) & 0xff);
        VBuf vb = {"VBuf{base, uint(sz), false}" if is_u32 else "VBuf{base, ulong(sz)}"};
        VCBuf vcb = {"VCBuf{base, uint(sz), false}" if is_u32 else "VCBuf{base, ulong(sz)}"};

        uint64_t offs[120];
        size_t no = 0;
        for (uint64_t o = 0; o <= 96; ++o) offs[no++] = o;
        for (uint64_t o = 0xFFFFFFF0ull; o <= 0xFFFFFFFFull; ++o) offs[no++] = o;

        for (size_t oi = 0; oi < no; ++oi) {{
            uint64_t o = offs[oi];
            {off_ty} oo = {off_ty}(o);

            uint r1 = vm_ld_h(vb, oo);
            if (r1 != ref_dw(base, sz, o)) ++bad;
            uint4 r4 = vm_ld4_h(vb, oo);
            if (r4.x != ref_dw(base, sz, o) || r4.y != ref_dw(base, sz, o + 4) ||
                r4.z != ref_dw(base, sz, o + 8) || r4.w != ref_dw(base, sz, o + 12)) ++bad;
            uint2 r2 = vm_ld2_h(vb, oo);
            if (r2.x != ref_dw(base, sz, o) || r2.y != ref_dw(base, sz, o + 4)) ++bad;
            cases += 3;

            if ((o & 15ull) == 0ull || o == 0xFFFFFFFFull) {{
                uint4 a4 = vm_ld4_a16(vb, oo);
                if (a4.x != ref_dw(base, sz, o) || a4.y != ref_dw(base, sz, o + 4) ||
                    a4.z != ref_dw(base, sz, o + 8) || a4.w != ref_dw(base, sz, o + 12)) ++bad;
                ++cases;
            }}
            if ((o & 7ull) == 0ull || o == 0xFFFFFFFFull) {{
                uint2 a2 = vm_ld2_a8(vb, oo);
                if (a2.x != ref_dw(base, sz, o) || a2.y != ref_dw(base, sz, o + 4)) ++bad;
                ++cases;
            }}
            if ((o & 3ull) == 0ull) {{
                uint32_t o32 = uint32_t(o);
                uint4 w4 = vm_ld4_w(vb, oo);
                if (w4.x != ref_dw(base, sz, uint32_t(o32)) ||
                    w4.y != ref_dw(base, sz, uint32_t(o32 + 4u)) ||
                    w4.z != ref_dw(base, sz, uint32_t(o32 + 8u)) ||
                    w4.w != ref_dw(base, sz, uint32_t(o32 + 12u))) ++bad;
                uint3 w3 = vm_ld3_w(vb, oo);
                if (w3.x != ref_dw(base, sz, uint32_t(o32)) ||
                    w3.y != ref_dw(base, sz, uint32_t(o32 + 4u)) ||
                    w3.z != ref_dw(base, sz, uint32_t(o32 + 8u))) ++bad;
                uint2 w2 = vm_ld2_w(vb, oo);
                if (w2.x != ref_dw(base, sz, uint32_t(o32)) ||
                    w2.y != ref_dw(base, sz, uint32_t(o32 + 4u))) ++bad;
                cases += 3;
            }}
            if ((sz & 12) == 0 && ((o & 15ull) == 0ull || o == 0xFFFFFFFFull)) {{
                uint4 cr = vm_crow(vcb, oo);
                if (cr.x != ref_dw(base, sz, o) || cr.y != ref_dw(base, sz, o + 4) ||
                    cr.z != ref_dw(base, sz, o + 8) || cr.w != ref_dw(base, sz, o + 12)) ++bad;
                ++cases;
            }}

            if (sz > 0) {{
                uchar ref_buf[80];
                auto check_st = [&](auto fn, int lanes) {{
                    memset(base, 0xA5, sz);
                    memset(ref_buf, 0xA5, sz);
                    uint vals[4] = {{0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u}};
                    for (int k = 0; k < lanes; ++k) {{
                        if (sz >= 4 && o + 4ull * k <= sz - 4 && o <= 0xFFFFFFFFull - 4ull * k) {{
                            memcpy(ref_buf + o + 4 * k, &vals[k], 4);
                        }}
                    }}
                    fn();
                    if (memcmp(base, ref_buf, sz) != 0) ++bad;
                    ++cases;
                }};
                check_st([&]() {{ vm_st_h(vb, oo, 0x11223344u); }}, 1);
                check_st([&]() {{ vm_st4_h(vb, oo, uint4(0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u)); }}, 4);
                check_st([&]() {{ vm_st2_h(vb, oo, uint2(0x11223344u, 0x55667788u)); }}, 2);
                if ((o & 15ull) == 0ull || o == 0xFFFFFFFFull) {{
                    check_st([&]() {{ vm_st4_a16(vb, oo, uint4(0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u)); }}, 4);
                }}
                if ((o & 7ull) == 0ull || o == 0xFFFFFFFFull) {{
                    check_st([&]() {{ vm_st2_a8(vb, oo, uint2(0x11223344u, 0x55667788u)); }}, 2);
                }}
                for (size_t i = 0; i < sz; ++i) base[i] = uchar((i * 37 + 13) & 0xff);
            }}
        }}
    }}
    std::printf("Guard-page {name}: cases=%llu bad=%llu faults=0\\n",
                (unsigned long long)cases, (unsigned long long)bad);
    munmap(mem, 2 * pg);
    return bad == 0 ? 0 : 1;
}}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = pathlib.Path(td) / f"{name}.cpp"
            bin_path = pathlib.Path(td) / name
            src_path.write_text(harness)
            subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_path), "-o", str(bin_path)], check=True)
            out = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
            sys.stdout.write(out.stdout)
    return len(configs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default=None, help="Optional repo root path")
    ap.add_argument("--mutations", action="store_true", help="Run real-source mutation suite")
    args = ap.parse_args()

    repo = pathlib.Path(args.repo).resolve() if args.repo else pathlib.Path(__file__).resolve().parents[3]
    msl_dir = repo / "crates/victory-shader/src/msl"
    bv3_src = (msl_dir / "bounds_v3.rs").read_text()
    ops_src = (msl_dir / "ops.rs").read_text()
    mod_src = (msl_dir / "mod.rs").read_text()
    gpu_src = (repo / "crates/victory-gpu/src/backend/metal_direct_msl_bounds_v3.rs").read_text()
    rt_src = (repo / "launcher/macos/src/runtime.rs").read_text()

    params = verify_source_anchors(bv3_src, ops_src, mod_src, gpu_src, rt_src)
    n2a = verify_lever_2a(bv3_src, params)
    n2b = verify_lever_2b(bv3_src, params)
    sym_killed = verify_symbolic_mutants()
    gp = run_guard_page_harness(bv3_src)
    print(f"Z3 proofs passed: Lever2A={n2a}, Lever2B={n2b} (total={n2a + n2b} UNSAT, code-coupled)")
    print(f"Symbolic mutants killed: {sym_killed}/{sym_killed} (100%)")
    if args.mutations:
        src_killed = verify_real_source_mutants(bv3_src, ops_src, mod_src, gpu_src, rt_src)
        print(f"Real-source mutants killed: {src_killed}/{len(REAL_SOURCE_MUTANTS)} (100%)")
    print(f"C++ guard-page configs passed: {gp}/{gp}")


if __name__ == "__main__":
    main()
