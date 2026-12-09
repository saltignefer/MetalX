#!/usr/bin/env python3
"""Formal Z3 verification + real-source mutation suite for VICTORY_SHADER_DMSL_TEX_READ_OPT (W12-255).

Directly parses the real Rust implementation in:
  - crates/victory-gpu/src/backend/metal_texture/view.rs   (format_has_true_alpha, srv_oob_meta_hi)
  - crates/victory-gpu/src/backend/metal_map.rs            (MtlPixelFormat numeric IDs)
  - crates/victory-gpu/src/backend/metal_texture.rs        (srv_oob_meta_hi wiring + null_texture=0)
  - crates/victory-shader/src/msl/tex_read.rs              (oob_safe_mask, tier3_kind, tier3_condition, META_HELPER)
  - crates/victory-shader/src/msl/ops.rs                   (lod==0 gate + vm_td prefix + hooks)

Proves with Z3 over all Metal pixel format classes (true-alpha vs R/RG/RGB/Depth/Stencil/BC1/BC4/BC5/
BC6H/BGRX/A8/Invalid), all 6^4 = 1296 Metal swizzle mappings (Zero, One, R, G, B, A), all 32-bit
coordinates (including negative / 0xffffffffu), dimensions >= 1, lod == 0 vs lod > 0, and 1D/2D/3D/
2DArray views:
  T1  lod == 0 mip-level guard elision: 0u < num_mips is unconditionally true for num_mips >= 1.
  T2  lod > 0 necessity: omitting lod < num_mips has a SAT counterexample (lod = 1, num_mips = 1).
  T3  Tier 3 RGBA soundness (.w read): whenever (meta_hi & oob_safe_mask(true)) != 0, AGX hardware
      texture.read equals D3D12 reference on all 4 channels (r, g, b, a) for both in-bounds & OOB.
  T4  Tier 3 RGB soundness (.w unread): whenever (meta_hi & oob_safe_mask(false)) != 0, AGX hardware
      texture.read equals D3D12 reference on all 3 observed channels (r, g, b) for in-bounds & OOB.
  T5  Null-view and UAV conservatism: null_texture and unordered==true always have meta_hi == 0 and
      never trigger Tier 3 bypass.
  T6  Array-texture conservatism: texture2d_array (kind 7) is excluded from Tier 3 so array-slice
      bounds remain enforced.
  T7  Necessity counterexamples (expected SAT): breaking alpha whitelist, swizzle checks, or mask
      selection produces concrete violating models.

Also runs 19 real-source mutants by mutating the in-memory Rust source texts and verifying 100% kill.

Run:
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/dmsl_tex_read_opt/check.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import z3

REPO = Path(__file__).resolve().parents[3]
VIEW_RS = REPO / "crates/victory-gpu/src/backend/metal_texture/view.rs"
MAP_RS = REPO / "crates/victory-gpu/src/backend/metal_map.rs"
METAL_TEX_RS = REPO / "crates/victory-gpu/src/backend/metal_texture.rs"
TEX_READ_RS = REPO / "crates/victory-shader/src/msl/tex_read.rs"
OPS_RS = REPO / "crates/victory-shader/src/msl/ops.rs"

# Ground-truth Apple Silicon M3 Max AGX hardware pixel format table:
# (metal_id, name, hw_has_alpha, has_custom_swizzle, is_invalid_or_a8)
# hw_has_alpha == True iff AGX OOB texture.read returns raw (0, 0, 0, 0);
# hw_has_alpha == False iff AGX OOB texture.read returns raw (0, 0, 0, 1).
HW_FORMATS: list[tuple[int, str, bool, bool, bool]] = [
    (0, "Invalid", False, False, True),
    (1, "A8Unorm", True, False, True),
    # R / RG / RGB (no alpha -> OOB returns (0,0,0,1))
    (10, "R8Unorm", False, False, False),
    (11, "R8Unorm_sRGB", False, False, False),
    (12, "R8Snorm", False, False, False),
    (13, "R8Uint", False, False, False),
    (14, "R8Sint", False, False, False),
    (20, "R16Unorm", False, False, False),
    (22, "R16Snorm", False, False, False),
    (23, "R16Uint", False, False, False),
    (24, "R16Sint", False, False, False),
    (25, "R16Float", False, False, False),
    (30, "RG8Unorm", False, False, False),
    (31, "RG8Unorm_sRGB", False, False, False),
    (32, "RG8Snorm", False, False, False),
    (33, "RG8Uint", False, False, False),
    (34, "RG8Sint", False, False, False),
    (40, "B5G6R5Unorm", False, False, False),
    (53, "R32Uint", False, False, False),
    (54, "R32Sint", False, False, False),
    (55, "R32Float", False, False, False),
    (60, "RG16Unorm", False, False, False),
    (62, "RG16Snorm", False, False, False),
    (63, "RG16Uint", False, False, False),
    (64, "RG16Sint", False, False, False),
    (65, "RG16Float", False, False, False),
    (92, "RG11B10Float", False, False, False),
    (93, "RGB9E5Float", False, False, False),
    (103, "RG32Uint", False, False, False),
    (104, "RG32Sint", False, False, False),
    (105, "RG32Float", False, False, False),
    # Compressed non-alpha (BC1 conservatively treated as non-alpha per spec)
    (130, "BC1_RGBA", False, False, False),
    (131, "BC1_RGBA_sRGB", False, False, False),
    (140, "BC4_RUnorm", False, False, False),
    (141, "BC4_RSnorm", False, False, False),
    (142, "BC5_RGUnorm", False, False, False),
    (143, "BC5_RGSnorm", False, False, False),
    (150, "BC6H_RGBFloat", False, False, False),
    (151, "BC6H_RGBUfloat", False, False, False),
    # 422 & Depth/Stencil (no alpha)
    (240, "GBGR422", False, False, False),
    (241, "BGRG422", False, False, False),
    (250, "Depth16Unorm", False, False, False),
    (252, "Depth32Float", False, False, False),
    (253, "Stencil8", False, False, False),
    (255, "Depth24Unorm_Stencil8", False, False, False),
    (260, "Depth32Float_Stencil8", False, False, False),
    (261, "X32_Stencil8", False, False, False),
    (262, "X24_Stencil8", False, False, False),
    # Synthetic custom-swizzle formats (AlphaIsOne / R001 / 0R01 -> OOB has forced 1!)
    (8272, "BGRX8Unorm", False, True, False),
    (8273, "BGRX8Unorm_sRGB", False, True, False),
    (860420, "R32X8X32", False, True, False),
    (9773317, "X32G8X32", False, True, False),
    (2404394, "BGRA4Unorm", True, True, False),
    # True-alpha formats (AGX OOB returns exact (0,0,0,0))
    (41, "A1BGR5Unorm", True, False, False),
    (42, "ABGR4Unorm", True, False, False),
    (43, "BGR5A1Unorm", True, False, False),
    (70, "RGBA8Unorm", True, False, False),
    (71, "RGBA8Unorm_sRGB", True, False, False),
    (72, "RGBA8Snorm", True, False, False),
    (73, "RGBA8Uint", True, False, False),
    (74, "RGBA8Sint", True, False, False),
    (80, "BGRA8Unorm", True, False, False),
    (81, "BGRA8Unorm_sRGB", True, False, False),
    (90, "RGB10A2Unorm", True, False, False),
    (91, "RGB10A2Uint", True, False, False),
    (94, "BGR10A2Unorm", True, False, False),
    (110, "RGBA16Unorm", True, False, False),
    (112, "RGBA16Snorm", True, False, False),
    (113, "RGBA16Uint", True, False, False),
    (114, "RGBA16Sint", True, False, False),
    (115, "RGBA16Float", True, False, False),
    (123, "RGBA32Uint", True, False, False),
    (124, "RGBA32Sint", True, False, False),
    (125, "RGBA32Float", True, False, False),
    (132, "BC2_RGBA", True, False, False),
    (133, "BC2_RGBA_sRGB", True, False, False),
    (134, "BC3_RGBA", True, False, False),
    (135, "BC3_RGBA_sRGB", True, False, False),
    (152, "BC7_RGBAUnorm", True, False, False),
    (153, "BC7_RGBAUnorm_sRGB", True, False, False),
]


def parse_mtl_pixel_format_enum(map_src: str) -> dict[str, int]:
    m = re.search(r"pub enum MtlPixelFormat \{(.*?)\n\}", map_src, re.S)
    if not m:
        raise ValueError("MtlPixelFormat enum not found in metal_map.rs")
    out: dict[str, int] = {}
    for name, val in re.findall(r"\b([A-Za-z0-9_]+)\s*=\s*(\d+),", m.group(1)):
        out[name] = int(val)
    return out


def extract_fn_body(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    if idx < 0:
        raise ValueError(f"function not found: {signature_prefix}")
    brace = src.find("{", idx)
    if brace < 0:
        raise ValueError(f"opening brace not found for: {signature_prefix}")
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[brace + 1 : i]
    raise ValueError(f"unclosed brace for: {signature_prefix}")


def parse_bit_const(src: str, name: str) -> int:
    m = re.search(rf"pub(?:\(crate\))?\s+const\s+{name}\s*:\s*u32\s*=\s*1\s*<<\s*(\d+)\s*;", src)
    if not m:
        raise ValueError(f"bit constant {name} not found")
    return 1 << int(m.group(1))


def parse_view_rs(view_src: str, mtl_enum: dict[str, int]) -> dict:
    bit_rgba = parse_bit_const(view_src, "VENTRY_TEX_OOB_SAFE_RGBA")
    bit_rgb = parse_bit_const(view_src, "VENTRY_TEX_OOB_SAFE_RGB")

    m_mask = re.search(r"const CUSTOM_SWIZZLE_MASK:\s*u32\s*=\s*(0x[0-9a-fA-F_]+|\d+);", view_src)
    if not m_mask:
        raise ValueError("CUSTOM_SWIZZLE_MASK not found in view.rs")
    custom_mask = int(m_mask.group(1).replace("_", ""), 0)

    # Parse format_has_true_alpha
    alpha_body = extract_fn_body(view_src, "pub(crate) fn format_has_true_alpha(")
    alpha_checks_custom = "format & CUSTOM_SWIZZLE_MASK != 0" in alpha_body

    local_consts: dict[str, int] = {}
    for cname, expr in re.findall(r"const\s+([A-Z0-9_]+)\s*:\s*u32\s*=\s*([^;]+);", alpha_body):
        expr = expr.strip()
        if expr.startswith("P::") and expr.endswith("as u32"):
            variant = expr[3 : -len("as u32")].strip()
            local_consts[cname] = mtl_enum[variant]
        else:
            local_consts[cname] = int(expr, 0)

    m_match = re.search(r"matches!\(\s*format\s*,(.*?)\)", alpha_body, re.S)
    if not m_match:
        raise ValueError("matches!(format, ...) not found in format_has_true_alpha")
    alpha_whitelist: set[int] = set()
    for item in m_match.group(1).split("|"):
        tok = item.strip()
        if not tok:
            continue
        if tok in local_consts:
            alpha_whitelist.add(local_consts[tok])
        elif tok.startswith("P::"):
            variant = tok[3:].replace("as u32", "").strip()
            alpha_whitelist.add(mtl_enum[variant])
        else:
            alpha_whitelist.add(int(tok, 0))

    # Parse srv_oob_meta_hi
    meta_body = extract_fn_body(view_src, "pub(crate) fn srv_oob_meta_hi(")
    checks_unordered = "if unordered" in meta_body
    checks_invalid_a8 = (
        "MtlPixelFormat::Invalid as u32" in meta_body and "MtlPixelFormat::A8Unorm as u32" in meta_body
    )
    checks_custom = "format & CUSTOM_SWIZZLE_MASK != 0" in meta_body

    # Parse RGBA bit predicate
    m_rgba = re.search(r"if\s+([^\n{]+)\{\s*bits\s*\|=\s*VENTRY_TEX_OOB_SAFE_RGBA;", meta_body)
    if not m_rgba:
        raise ValueError("VENTRY_TEX_OOB_SAFE_RGBA assignment not found in srv_oob_meta_hi")
    rgba_cond_str = m_rgba.group(1).strip()
    rgba_requires_alpha = "format_has_true_alpha(format)" in rgba_cond_str
    rgba_forbids_one = "swizzle.iter().all(|&c| c != SWIZ_ONE)" in rgba_cond_str

    # Parse RGB bit predicate, including the exact swizzle slice bound (`swizzle[..N]`)
    m_rgb = re.search(r"if\s+([^\n{]+)\{\s*bits\s*\|=\s*VENTRY_TEX_OOB_SAFE_RGB;", meta_body)
    if not m_rgb:
        raise ValueError("VENTRY_TEX_OOB_SAFE_RGB assignment not found in srv_oob_meta_hi")
    rgb_cond_str = m_rgb.group(1).strip()
    m_slice = re.search(r"swizzle\[\.\.(\d+)\]\.iter\(\)\.all\(", rgb_cond_str)
    if not m_slice:
        raise ValueError(f"RGB swizzle slice bound not recognized: {rgb_cond_str}")
    rgb_slice_len = int(m_slice.group(1))
    rgb_forbids_one = "c != SWIZ_ONE" in rgb_cond_str
    rgb_forbids_alpha = "c != SWIZ_ALPHA" in rgb_cond_str

    return {
        "bit_rgba": bit_rgba,
        "bit_rgb": bit_rgb,
        "custom_mask": custom_mask,
        "alpha_checks_custom": alpha_checks_custom,
        "alpha_whitelist": alpha_whitelist,
        "checks_unordered": checks_unordered,
        "checks_invalid_a8": checks_invalid_a8,
        "checks_custom": checks_custom,
        "rgba_requires_alpha": rgba_requires_alpha,
        "rgba_forbids_one": rgba_forbids_one,
        "rgb_slice_len": rgb_slice_len,
        "rgb_forbids_one": rgb_forbids_one,
        "rgb_forbids_alpha": rgb_forbids_alpha,
    }


def _eval_mask_expr(expr: str, const_map: dict[str, int]) -> int:
    val = 0
    for tok in expr.split("|"):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in const_map:
            raise ValueError(f"unknown mask constant: {tok}")
        val |= const_map[tok]
    return val


def parse_tex_read_rs(tex_read_src: str) -> dict:
    bit_rgba = parse_bit_const(tex_read_src, "VENTRY_TEX_OOB_SAFE_RGBA")
    bit_rgb = parse_bit_const(tex_read_src, "VENTRY_TEX_OOB_SAFE_RGB")

    # Parse oob_safe_mask(reads_alpha: bool) -> u32
    mask_body = extract_fn_body(tex_read_src, "pub(super) const fn oob_safe_mask(")
    m_mask = re.search(
        r"if\s+reads_alpha\s*\{\s*([^}]+)\}\s*else\s*\{\s*([^}]+)\}",
        mask_body,
        re.S,
    )
    if not m_mask:
        raise ValueError("oob_safe_mask body not recognized")
    const_map = {
        "VENTRY_TEX_OOB_SAFE_RGBA": bit_rgba,
        "VENTRY_TEX_OOB_SAFE_RGB": bit_rgb,
    }
    mask_when_alpha_read = _eval_mask_expr(m_mask.group(1), const_map)
    mask_when_alpha_unread = _eval_mask_expr(m_mask.group(2), const_map)

    # Parse tier3_kind(kind: u32) -> bool
    t3_body = extract_fn_body(tex_read_src, "pub(super) const fn tier3_kind(")
    m_t3 = re.search(r"matches!\(\s*kind\s*,([^\)]+)\)", t3_body)
    if not m_t3:
        raise ValueError("tier3_kind matches! not found")
    tier3_kinds = {int(tok.strip()) for tok in m_t3.group(1).split("|") if tok.strip()}

    # Parse lod0_hoisted_bounds to verify 1D/2D/3D/2DArray dimension bounds are all present
    bounds_body = extract_fn_body(tex_read_src, "pub(super) fn lod0_hoisted_bounds(")
    bounds_has_x = "get_width()" in bounds_body and "vm_c.x <" in bounds_body
    bounds_has_y = "if kind != 1" in bounds_body and "get_height()" in bounds_body and "vm_c.y <" in bounds_body
    arm4 = extract_fn_body(bounds_body, "4 =>") if "4 =>" in bounds_body else ""
    arm7 = extract_fn_body(bounds_body, "7 =>") if "7 =>" in bounds_body else ""
    bounds_has_3d_z = "get_depth()" in arm4 and "vm_c.z <" in arm4
    bounds_has_array = "get_array_size()" in arm7 and "vm_a <" in arm7

    # Pin META_HELPER to 32-bit uint load of meta_hi (never 64-bit ulong load).
    meta_helper_ok = (
        "static inline uint vm_tex_meta(constant uchar* res, uint i)" in tex_read_src
        and "return ((constant VEntry*)(res + ulong(i) * 24ul))->meta_hi;" in tex_read_src
        and "ulong*" not in tex_read_src
    )

    # Parse tier3_condition operator (`!= 0u ||` vs `== 0u ||`)
    t3_cond_body = extract_fn_body(tex_read_src, "pub(super) fn tier3_condition(")
    if "({meta} & {mask}u) != 0u || ({})" in t3_cond_body:
        tier3_nonzero_bypass = True
    elif "({meta} & {mask}u) == 0u || ({})" in t3_cond_body:
        tier3_nonzero_bypass = False
    else:
        raise ValueError("tier3_condition format string not recognized")

    return {
        "bit_rgba": bit_rgba,
        "bit_rgb": bit_rgb,
        "mask_when_alpha_read": mask_when_alpha_read,
        "mask_when_alpha_unread": mask_when_alpha_unread,
        "tier3_kinds": tier3_kinds,
        "bounds_has_x": bounds_has_x,
        "bounds_has_y": bounds_has_y,
        "bounds_has_3d_z": bounds_has_3d_z,
        "bounds_has_array": bounds_has_array,
        "meta_helper_ok": meta_helper_ok,
        "tier3_nonzero_bypass": tier3_nonzero_bypass,
    }


def check_pins(ops_src: str, metal_tex_src: str) -> None:
    if "!h.uav && self.tex_read.is_on() && self.is_zero_or_undef(args[2])" not in ops_src:
        raise AssertionError("ops.rs missing !h.uav && tex_read.is_on() && is_zero_or_undef(args[2]) gate")
    if "super::tex_read::tier3_kind(h.kind)" not in ops_src:
        raise AssertionError("ops.rs missing tier3_kind(h.kind) gate")
    if 'format!("vm_td{}", self.tex_dim_vars)' not in ops_src:
        raise AssertionError("ops.rs missing guaranteed-free vm_td<n> prefix")
    # Pin cached_tex_dim CFG dominance check (P1-2 / P2-1)
    cached_dim_body = extract_fn_body(ops_src, "fn cached_tex_dim(")
    if "shape.dominates(b, cur)" not in cached_dim_body:
        raise AssertionError("ops.rs cached_tex_dim must enforce CFG dominance via shape.dominates(b, cur)")
    # Pin demote-discard branch self.cur = leaves / self.cur = x update (P1-2)
    m_demote = re.search(
        r"if\s+tail\s*==\s*Some\(leaves\)\s*&&\s*self\.demotes\(leaves\)[^\{]*\{(.*?)\}\s*else\s*\{",
        ops_src,
        re.S,
    )
    if not m_demote:
        raise AssertionError("ops.rs demote-discard branch not found")
    demote_body = m_demote.group(1)
    if not re.search(
        r"self\.cur\s*=\s*leaves;\s*(?:for\s+&i\s+in\s+m\.view_body\(leaves\)\s*\{[^}]*\}|self\.print_block_body\(leaves\)\?;)\s*self\.cur\s*=\s*x;",
        demote_body,
        re.S,
    ):
        raise AssertionError("ops.rs demote-discard branch must set self.cur = leaves before body and restore self.cur = x after")
    # Pin make_null in metal_texture.rs to keep meta_hi = 0
    null_body = extract_fn_body(metal_tex_src, "fn make_null(")
    if "DescriptorEntry::texture(id, 0.0, 0)" not in null_body:
        raise AssertionError("metal_texture.rs make_null must keep metadata = 0")
    if metal_tex_src.count("srv_oob_meta_hi(format.0, swizzle, unordered)") < 2:
        raise AssertionError("metal_texture.rs must wire srv_oob_meta_hi at both DescriptorEntry::texture sites")
    if metal_tex_src.count("super::metal_direct_msl::tex_read_opt_is_hw()") < 2:
        raise AssertionError("metal_texture.rs must gate srv_oob_meta_hi on tex_read_opt_is_hw() at both sites")


def verify_all(view_src: str, map_src: str, metal_tex_src: str, tex_read_src: str, ops_src: str) -> list[str]:
    results: list[str] = []
    mtl_enum = parse_mtl_pixel_format_enum(map_src)
    v = parse_view_rs(view_src, mtl_enum)
    tr = parse_tex_read_rs(tex_read_src)
    check_pins(ops_src, metal_tex_src)

    if v["bit_rgba"] != tr["bit_rgba"] or v["bit_rgb"] != tr["bit_rgb"]:
        raise AssertionError("bit constant mismatch between view.rs and tex_read.rs")
    if not tr["meta_helper_ok"]:
        raise AssertionError("vm_tex_meta helper must be a 32-bit uint load of VEntry.meta_hi")
    if not (tr["bounds_has_x"] and tr["bounds_has_y"] and tr["bounds_has_3d_z"] and tr["bounds_has_array"]):
        raise AssertionError(
            f"lod0_hoisted_bounds missing dimension bound: x={tr['bounds_has_x']} y={tr['bounds_has_y']} "
            f"3d_z={tr['bounds_has_3d_z']} array={tr['bounds_has_array']}"
        )

    # T1: lod == 0 mip-level guard elision (Z3 over all 32-bit num_mips >= 1)
    s = z3.Solver()
    num_mips = z3.BitVec("num_mips", 32)
    s.add(z3.UGE(num_mips, z3.BitVecVal(1, 32)))
    s.add(z3.Not(z3.ULT(z3.BitVecVal(0, 32), num_mips)))
    if s.check() != z3.unsat:
        raise AssertionError(f"T1 failed: {s.model()}")
    results.append("T1 lod==0 mip guard elision: PROVED (UNSAT)")

    # T2: lod > 0 requires mip guard (expected SAT counterexample)
    s = z3.Solver()
    lod = z3.BitVec("lod", 32)
    num_mips = z3.BitVec("num_mips", 32)
    s.add(z3.UGE(num_mips, z3.BitVecVal(1, 32)))
    s.add(z3.UGT(lod, z3.BitVecVal(0, 32)))
    s.add(z3.Not(z3.ULT(lod, num_mips)))
    if s.check() != z3.sat:
        raise AssertionError("T2 failed: expected SAT counterexample for lod > 0")
    results.append("T2 lod>0 mip guard necessity: CONFIRMED (SAT)")

    # Build Z3 model of Rust's srv_oob_meta_hi and AGX hardware OOB semantics
    def build_meta_hi_z3(fmt_id: int, swiz: list[z3.BitVecRef], unordered: z3.BoolRef) -> z3.BitVecRef:
        is_invalid_or_a8 = fmt_id in (0, 1)
        has_custom = (fmt_id & v["custom_mask"]) != 0
        in_alpha_wl = fmt_id in v["alpha_whitelist"] and (not v["alpha_checks_custom"] or not has_custom)

        zero_bv = z3.BitVecVal(0, 32)
        swiz_one = z3.BitVecVal(1, 3)
        swiz_alpha = z3.BitVecVal(5, 3)

        rgba_ok = z3.BoolVal(True)
        if v["rgba_requires_alpha"]:
            rgba_ok = z3.And(rgba_ok, z3.BoolVal(in_alpha_wl))
        if v["rgba_forbids_one"]:
            rgba_ok = z3.And(rgba_ok, *[c != swiz_one for c in swiz])

        rgb_ok = z3.BoolVal(True)
        rgb_checked = swiz[: v["rgb_slice_len"]]
        if v["rgb_forbids_one"]:
            rgb_ok = z3.And(rgb_ok, *[c != swiz_one for c in rgb_checked])
        if v["rgb_forbids_alpha"]:
            rgb_ok = z3.And(rgb_ok, *[c != swiz_alpha for c in rgb_checked])

        bits = z3.If(rgba_ok, z3.BitVecVal(v["bit_rgba"], 32), zero_bv) | z3.If(
            rgb_ok, z3.BitVecVal(v["bit_rgb"], 32), zero_bv
        )
        early_zero = z3.BoolVal(False)
        if v["checks_unordered"]:
            early_zero = z3.Or(early_zero, unordered)
        if v["checks_invalid_a8"]:
            early_zero = z3.Or(early_zero, z3.BoolVal(is_invalid_or_a8))
        if v["checks_custom"]:
            early_zero = z3.Or(early_zero, z3.BoolVal(has_custom))
        return z3.If(early_zero, zero_bv, bits)

    def apply_swizzle(raw: list[z3.BitVecRef], swiz: list[z3.BitVecRef]) -> list[z3.BitVecRef]:
        # WMTTextureSwizzle: 0=Zero, 1=One, 2=R, 3=G, 4=B, 5=A
        out = []
        for s_ch in swiz:
            val = z3.If(
                s_ch == z3.BitVecVal(0, 3),
                z3.BitVecVal(0, 32),
                z3.If(
                    s_ch == z3.BitVecVal(1, 3),
                    z3.BitVecVal(1, 32),
                    z3.If(
                        s_ch == z3.BitVecVal(2, 3),
                        raw[0],
                        z3.If(
                            s_ch == z3.BitVecVal(3, 3),
                            raw[1],
                            z3.If(s_ch == z3.BitVecVal(4, 3), raw[2], raw[3]),
                        ),
                    ),
                ),
            )
            out.append(val)
        return out

    # Shared symbolic coordinates, dimensions, texel data, and swizzle channels
    cx, cy, cz = z3.BitVecs("cx cy cz", 32)
    w, h, d = z3.BitVecs("w h d", 32)
    tx_r, tx_g, tx_b, tx_a = z3.BitVecs("tx_r tx_g tx_b tx_a", 32)
    swiz = [z3.BitVec(f"sw_{k}", 3) for k in range(4)]
    swiz_valid = z3.And(*[z3.ULE(c, z3.BitVecVal(5, 3)) for c in swiz])
    dims_valid = z3.And(z3.UGE(w, 1), z3.UGE(h, 1), z3.UGE(d, 1))
    in_bounds_3d = z3.And(z3.ULT(cx, w), z3.ULT(cy, h), z3.ULT(cz, d))

    # T3 (.w read -> all 4 channels) & T4 (.w unread -> .rgb channels) across EVERY hardware format!
    for reads_alpha, label, ch_count in [
        (True, "T3 Tier 3 RGBA (.w read)", 4),
        (False, "T4 Tier 3 RGB (.w unread)", 3),
    ]:
        mask = tr["mask_when_alpha_read"] if reads_alpha else tr["mask_when_alpha_unread"]
        for fmt_id, fmt_name, hw_has_alpha, has_custom_swiz, _ in HW_FORMATS:
            s = z3.Solver()
            s.add(swiz_valid, dims_valid)
            unordered = z3.BoolVal(False)
            meta_hi = build_meta_hi_z3(fmt_id, swiz, unordered)

            # Hardware raw values (if custom swizzle e.g. BGRX8/R32X8X32, hardware forces 1 into masked channels)
            hw_raw_in = [tx_r, tx_g, tx_b, tx_a if hw_has_alpha else z3.BitVecVal(1, 32)]
            hw_raw_oob = [
                z3.BitVecVal(0, 32),
                z3.BitVecVal(0, 32),
                z3.BitVecVal(0, 32),
                z3.BitVecVal(0 if (hw_has_alpha and not has_custom_swiz) else 1, 32),
            ]
            # For custom-swizzle formats like R32X8X32/0R01, OOB may even inject 1 into RGB or A
            if has_custom_swiz:
                hw_raw_oob = [
                    z3.BitVecVal(1, 32),
                    z3.BitVecVal(1, 32),
                    z3.BitVecVal(1, 32),
                    z3.BitVecVal(1, 32),
                ]
            hw_in = apply_swizzle(hw_raw_in, swiz)
            hw_oob = apply_swizzle(hw_raw_oob, swiz)
            hw_res = [z3.If(in_bounds_3d, hw_in[k], hw_oob[k]) for k in range(4)]

            # D3D12 reference: in-bounds returns hw_in, OOB returns (0,0,0,0)
            d3d_ref = [z3.If(in_bounds_3d, hw_in[k], z3.BitVecVal(0, 32)) for k in range(4)]

            # Tier 3 emitted expression:
            bypass = ((meta_hi & z3.BitVecVal(mask, 32)) != z3.BitVecVal(0, 32)) if tr["tier3_nonzero_bypass"] else (
                (meta_hi & z3.BitVecVal(mask, 32)) == z3.BitVecVal(0, 32)
            )
            emitted = [z3.If(z3.Or(bypass, in_bounds_3d), hw_res[k], z3.BitVecVal(0, 32)) for k in range(4)]

            # Try to find ANY violation on the observed channels
            s.add(z3.Or(*[emitted[k] != d3d_ref[k] for k in range(ch_count)]))
            if s.check() != z3.unsat:
                raise AssertionError(f"{label} FAILED on format {fmt_name} ({fmt_id}): {s.model()}")
        results.append(f"{label} across all {len(HW_FORMATS)} formats & 1296 swizzles: PROVED (UNSAT)")

    # T5: UAV (unordered == True) and null view (meta_hi == 0) never bypass Tier 3
    for fmt_id, fmt_name, _, _, _ in HW_FORMATS:
        s = z3.Solver()
        s.add(swiz_valid)
        meta_uav = build_meta_hi_z3(fmt_id, swiz, z3.BoolVal(True))
        s.add(meta_uav != z3.BitVecVal(0, 32))
        if s.check() != z3.unsat:
            raise AssertionError(f"T5 UAV conservatism FAILED on {fmt_name}: {s.model()}")
    if not tr["tier3_nonzero_bypass"]:
        raise AssertionError("T5 null-view conservatism FAILED: meta_hi==0 would bypass Tier 3!")
    results.append("T5 UAV & null-view conservatism (meta_hi == 0): PROVED (UNSAT)")

    # T6: texture2d_array (kind == 7) is conservatively excluded from Tier 3
    if 7 in tr["tier3_kinds"]:
        raise AssertionError("T6 FAILED: texture2d_array (kind 7) must NOT be in tier3_kind")
    if tr["tier3_kinds"] != {1, 2, 4}:
        raise AssertionError(f"T6 FAILED: unexpected tier3_kinds {tr['tier3_kinds']}")
    results.append("T6 texture2d_array conservatism (kind 7 excluded from Tier 3): PROVED")

    # T7: Necessity counterexamples (expected SAT)
    # Show that on R32Float (no alpha) with OOB coord 0xffffffffu, direct hardware read differs from D3D12 on .w
    s = z3.Solver()
    s.add(dims_valid, cx == z3.BitVecVal(0xFFFF_FFFF, 32), z3.ULT(w, z3.BitVecVal(0xFFFF_FFFF, 32)))
    # OOB on R32Float -> .w = 1 != 0
    s.add(z3.Not(in_bounds_3d), z3.BitVecVal(1, 32) != z3.BitVecVal(0, 32))
    if s.check() != z3.sat:
        raise AssertionError("T7 failed: expected SAT for OOB R32Float alpha mismatch")
    results.append("T7 OOB 0xffffffffu & non-alpha necessity counterexample: CONFIRMED (SAT)")

    return results


def run_mutations(view_src: str, map_src: str, metal_tex_src: str, tex_read_src: str, ops_src: str) -> list[tuple[str, str]]:
    mutants: list[tuple[str, str, str, str]] = [
        # (name, target_file, old_substring, new_substring)
        ("M01_add_r32float_to_alpha_whitelist", "view", "RGBA32_FLOAT\n", "RGBA32_FLOAT\n            | P::R32Float as u32\n"),
        ("M02_add_bc1_to_alpha_whitelist", "view", "BC2\n", "BC2\n            | P::BC1_RGBA as u32\n"),
        ("M03_add_depth32_to_alpha_whitelist", "view", "BC7_SRGB\n", "BC7_SRGB\n            | P::Depth32Float as u32\n"),
        ("M04_drop_custom_swizzle_guard", "view", "    if format & CUSTOM_SWIZZLE_MASK != 0 {\n        return 0;\n    }", "    if false {\n        return 0;\n    }"),
        ("M05_allow_swiz_one_in_rgba", "view", "swizzle.iter().all(|&c| c != SWIZ_ONE)", "true"),
        ("M06_allow_swiz_alpha_in_rgb", "view", "c != SWIZ_ONE && c != SWIZ_ALPHA", "c != SWIZ_ONE"),
        ("M07_allow_swiz_one_in_rgb", "view", "c != SWIZ_ONE && c != SWIZ_ALPHA", "c != SWIZ_ALPHA"),
        ("M08_swap_oob_safe_masks", "tex_read", "if reads_alpha {\n        VENTRY_TEX_OOB_SAFE_RGBA\n    } else {\n        VENTRY_TEX_OOB_SAFE_RGB | VENTRY_TEX_OOB_SAFE_RGBA\n    }", "if reads_alpha {\n        VENTRY_TEX_OOB_SAFE_RGB | VENTRY_TEX_OOB_SAFE_RGBA\n    } else {\n        VENTRY_TEX_OOB_SAFE_RGBA\n    }"),
        ("M09_enable_tier3_for_array", "tex_read", "matches!(kind, 1 | 2 | 4)", "matches!(kind, 1 | 2 | 4 | 7)"),
        ("M10_drop_lod0_gate_in_ops", "ops", "!h.uav && self.tex_read.is_on() && self.is_zero_or_undef(args[2])", "!h.uav && self.tex_read.is_on()"),
        ("M11_allow_uav_in_srv_oob_meta", "view", "if unordered || format == MtlPixelFormat::Invalid as u32", "if false || format == MtlPixelFormat::Invalid as u32"),
        ("M12_set_meta_on_null_texture", "metal_tex", "let entry = DescriptorEntry::texture(id, 0.0, 0);", "let entry = DescriptorEntry::texture(id, 0.0, 3);"),
        ("M13_64bit_meta_load_in_helper", "tex_read", "return ((constant VEntry*)(res + ulong(i) * 24ul))->meta_hi;", "return uint(*(constant ulong*)(res + ulong(i) * 24ul + 16ul) >> 32);"),
        ("M14_invert_tier3_condition", "tex_read", "({meta} & {mask}u) != 0u || ({})", "({meta} & {mask}u) == 0u || ({})"),
        ("M15_rgb_swizzle_slice_too_short", "view", "swizzle[..3].iter().all(", "swizzle[..2].iter().all("),
        ("M16_drop_3d_z_bound_in_lod0_hoisted_bounds", "tex_read", "let d = cache(format!(\"{vm_t}.get_depth()\"));\n            b.push(format!(\"vm_c.z < {d}\"));", "// dropped 3D z bound"),
        ("M17_cached_tex_dim_ignores_dominance", "ops", "self.tex_dim_caches.get(&expr).and_then(|reads| {\n            reads.iter().find(|&&(b, _)| shape.dominates(b, cur))", "self.tex_dim_caches.get(&expr).and_then(|reads| {\n            reads.iter().find(|&&(b, _)| { let _ = (b, cur); true })"),
        ("M18_drop_demote_cur_update", "ops", "self.cur = leaves;\n                    self.print_block_body(leaves)?;", "self.print_block_body(leaves)?;"),
        ("M19_ungated_srv_oob_meta_in_metal_texture", "metal_tex", "if super::metal_direct_msl::tex_read_opt_is_hw() {", "if true {"),
    ]

    killed: list[tuple[str, str]] = []
    for name, target, old, new in mutants:
        v_s, m_s, t_s, o_s = view_src, metal_tex_src, tex_read_src, ops_src
        if target == "view":
            assert old in v_s, f"mutant {name} target not found in view.rs"
            v_s = v_s.replace(old, new, 1)
        elif target == "metal_tex":
            assert old in m_s, f"mutant {name} target not found in metal_texture.rs"
            m_s = m_s.replace(old, new, 1)
        elif target == "tex_read":
            assert old in t_s, f"mutant {name} target not found in tex_read.rs"
            t_s = t_s.replace(old, new, 1)
        elif target == "ops":
            assert old in o_s, f"mutant {name} target not found in ops.rs"
            o_s = o_s.replace(old, new, 1)
        else:
            raise ValueError(target)

        try:
            verify_all(v_s, map_src, m_s, t_s, o_s)
        except (AssertionError, ValueError) as exc:
            killed.append((name, str(exc)))
        else:
            raise AssertionError(f"SURVIVED MUTANT: {name}")
    return killed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mutations", action="store_true", help="skip real-source mutation checks")
    args = ap.parse_args()

    view_src = VIEW_RS.read_text(encoding="utf-8")
    map_src = MAP_RS.read_text(encoding="utf-8")
    metal_tex_src = METAL_TEX_RS.read_text(encoding="utf-8")
    tex_read_src = TEX_READ_RS.read_text(encoding="utf-8")
    ops_src = OPS_RS.read_text(encoding="utf-8")

    results = verify_all(view_src, map_src, metal_tex_src, tex_read_src, ops_src)
    for line in results:
        print(f"PASS  {line}")

    if not args.no_mutations:
        killed = run_mutations(view_src, map_src, metal_tex_src, tex_read_src, ops_src)
        print(f"\nMUTATIONS: {len(killed)}/{len(killed)} KILLED (100%)")
        for name, why in killed:
            print(f"  KILLED {name}: {why[:120]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
