#!/usr/bin/env python3
"""Checks VICTORY_SHADER_DMSL_FAST_BOUNDS=1 (msl::Options::fast_bounds, crates/victory-shader/src/msl/fast_bounds.rs).

Under the lever every `cbufferLoadLegacy` of a root or heap constant buffer view prints
`vm_crow(vm_b, off)` in place of `vm_cld4(vm_b, off)`. This proves, by Z3 over every view size,
`full` bit, memory and offset the printer forms, with 32-bit (`Addr::U32`) and 64-bit
(`Addr::Wide`) offsets, that each lane of `vm_crow` equals the lane of `vm_cld4` (plain abi.rs,
whose reads lean.rs's `vm_cld4` repeats lane for lane), and that `vm_crow` reads the view only
where all 16 bytes lie inside it (a null view, address 0 and size 0, is never read; nothing past
a view is read):

  E1  Wide, heap view: size < 2^32 with size & 12 == 0 (every D3D12 constant buffer view: its
      size is a multiple of 256 and the backend writes it unchanged), off = (row * 16) mod 2^32.
  E2  Wide, root view: size ~0 (unbounded), the same offsets: every row is inside, so the test
      is constant once the root is inlined (no per-read bound is left: the hoisted form).
  E3  U32, heap view: the same sizes, off = row * 16 for row < 2^28, else 0xffffffff
      (`vm_off_mad` past 32 bits).
  E4  U32, full view (a root descriptor, all 2^32 bytes): the same offsets, every size.
  S1  every address `vm_crow` reads is the zero row or [off, off + 16) inside the view.
  N1  a null view (size 0, not full) reads the zero row for every offset.
  W1  the 0xffffffff offset and every offset at or past 0xfffffff0 (wraparound) reads only the
      zero row unless the view holds the whole row.

The rule E1/E3 rests on is shown necessary: with size & 12 != 0 (no D3D12 size) Z3 finds the
row where `vm_crow` reads 0 and `vm_cld4` the view's dwords (`ragged`, expected sat), and with an
offset not 16-byte aligned likewise (`unaligned`, expected sat).

`vm_crow`'s test is read from fast_bounds.rs (both forms, parsed as C), and the plain `vm_cld4`
it is compared with is pinned to its lines in abi.rs and lean.rs. ops.rs is pinned to print
`vm_crow` only in place of `vm_cld4`, with the same offset.

Every rule is then broken one at a time (`--mutations`): the source mutants rewrite the text of
fast_bounds.rs read here (never the file), the model mutants the offsets or the reference; each
mutant must be caught.

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/dmsl_fast_bounds/check.py --mutations
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
FAST_RS = REPO / "crates/victory-shader/src/msl/fast_bounds.rs"
BOUNDS_V3_RS = REPO / "crates/victory-shader/src/msl/bounds_v3.rs"
ABI_RS = REPO / "crates/victory-shader/src/msl/abi.rs"
LEAN_RS = REPO / "crates/victory-shader/src/msl/lean.rs"
OPS_RS = REPO / "crates/victory-shader/src/msl/ops.rs"

# ---------------------------------------------------------------------------------------------
# A small C expression reader: what vm_crow's test is made of.
# ---------------------------------------------------------------------------------------------

TOKEN = re.compile(r"\s*(0x[0-9a-fA-F]+u?l?|\d+u?l?|b\.size|b\.full|off|lim|<=|>=|<|>|&|~|\-|\+|\?|:|\(|\))")


def tokens(text):
    out, i = [], 0
    text = text.strip()
    while i < len(text):
        m = TOKEN.match(text, i)
        if not m:
            raise ValueError(f"cannot read {text[i:]!r}")
        out.append(m.group(1))
        i = m.end()
    return out


def parse(text, env, width):
    """`text` as a Z3 term of `width` bits (bools for comparisons); `env` names off, b.size, b.full, lim."""
    import z3

    toks = tokens(text)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take(t=None):
        tok = toks[pos[0]]
        if t is not None and tok != t:
            raise ValueError(f"expected {t}, got {tok} in {text!r}")
        pos[0] += 1
        return tok

    def atom():
        tok = take()
        if tok == "(":
            e = ternary()
            take(")")
            return e
        if tok == "~":
            return ~atom()
        if tok in env:
            return env[tok]
        lit = tok.rstrip("ul")
        value = int(lit, 16) if lit.startswith("0x") else int(lit)
        # A `u` literal is 32 bits wide: zero-extended into a 64-bit expression after `~`.
        if tok.endswith("u") and width == 64:
            return ("u32", value)
        return z3.BitVecVal(value, width)

    def unary():
        if peek() == "~":
            take()
            x = atom() if peek() not in ("~",) else unary()
            if isinstance(x, tuple):
                return z3.ZeroExt(32, z3.BitVecVal(~x[1] & 0xFFFF_FFFF, 32))
            return ~x
        x = atom()
        if isinstance(x, tuple):
            return z3.BitVecVal(x[1], width)
        return x

    def additive():
        x = unary()
        while peek() in ("+", "-"):
            op = take()
            y = unary()
            x = x + y if op == "+" else x - y
        return x

    def band():
        x = additive()
        while peek() == "&":
            take()
            x = x & additive()
        return x

    def compare():
        x = band()
        ops = {"<": z3.ULT, "<=": z3.ULE, ">": z3.UGT, ">=": z3.UGE}
        if peek() in ops:
            op = take()
            return ops[op](x, band())
        return x

    def ternary():
        c = compare()
        if peek() == "?":
            take()
            a = ternary()
            take(":")
            b = ternary()
            return z3.If(c, a, b)
        return c

    e = ternary()
    if pos[0] != len(toks):
        raise ValueError(f"trailing {toks[pos[0]:]} in {text!r}")
    return e


# ---------------------------------------------------------------------------------------------
# The helpers as read from fast_bounds.rs
# ---------------------------------------------------------------------------------------------

def helper(text, form):
    """The body of vm_crow in `form` ("wide" or "u32") of fast_bounds.rs `text`."""
    macro = {"wide": "rows_wide", "u32": "rows_u32"}[form]
    start = text.index(f"macro_rules! {macro}")
    body = text[start:text.index('"#', text.index('r#"', start))]
    fn = body[body.index("static inline uint4 vm_crow("):]
    return fn


def crow_parts(text, form):
    """(the lim expression or None, the select condition, the in-view address, the other address)."""
    fn = helper(text, form)
    lim = re.search(r"uint lim = (.+?);", fn)
    sel = re.search(r"\*\(constant packed_uint4\*\)\((.+) \? (.+?) : (.+?)\)\);", fn)
    if not sel:
        raise ValueError(f"vm_crow ({form}): no address select")
    return (lim.group(1) if lim else None, sel.group(1), sel.group(2), sel.group(3))


def v3_crow_parts(v3_text, form, uniform):
    """Parse `vm_crow` from `bounds_v3.rs` (when `bounds_v3=true, fast_bounds=false`)."""
    macro = f"v3_crow_{form}_{'uniform' if uniform else 'ptr'}"
    start = v3_text.index(f"macro_rules! {macro}")
    body = v3_text[start:v3_text.index('"#', v3_text.index('r#"', start))]
    fn = body[body.index("static inline uint4 vm_crow("):]
    lim = re.search(r"uint lim = (.+?);", fn)
    if uniform:
        sel = re.search(
            r"return (.+?) \? uint4\(\*\(constant packed_uint4\*\)\((.+?)\)\) : uint4\(0u\);",
            fn,
        )
        if not sel:
            raise ValueError(f"{macro}: no uniform select")
        return (lim.group(1) if lim else None, sel.group(1), sel.group(2), "uint4(0u)")
    sel = re.search(r"\*\(constant packed_uint4\*\)\((.+) \? (.+?) : (.+?)\)\);", fn)
    if not sel:
        raise ValueError(f"{macro}: no address select")
    return (lim.group(1) if lim else None, sel.group(1), sel.group(2), sel.group(3))


SOURCE_PINS = [
    # The plain vm_cld4 the model below follows (abi.rs, both forms).
    (ABI_RS, "static inline bool vm_fits(ulong size, ulong off, ulong n) { return size >= n && off <= size - n; }"),
    (ABI_RS, "    if (vm_fits(b.size, off, 16ul)) return uint4(*(constant packed_uint4*)(b.p + off));\n    return vm_cld4_tail(b, off);"),
    (ABI_RS, "    if (off >= b.size) return uint4(0u);\n    ulong rem = b.size - off;\n    return uint4(rem >= 4ul ? *(constant uint*)(b.p + off) : 0u,\n                 rem >= 8ul ? *(constant uint*)(b.p + off + 4ul) : 0u,\n                 rem >= 12ul ? *(constant uint*)(b.p + off + 8ul) : 0u,\n                 0u);"),
    (ABI_RS, "static inline bool vm_bfits(bool full, uint size, uint off, uint n) { return full ? off <= 0xffffffffu - (n - 1u) : vm_fits(size, off, n); }"),
    (ABI_RS, "    if (vm_bfits(b.full, b.size, off, 16u)) return uint4(*(constant packed_uint4*)(b.p + off));\n    return vm_cld4_tail(b, off);"),
    (ABI_RS, "    return uint4(vm_bfits(b.full, b.size, off, 4u) ? *(constant uint*)(b.p + off) : 0u,\n                 vm_bfits(b.full, b.size, off, 8u) ? *(constant uint*)(b.p + off + 4u) : 0u,\n                 vm_bfits(b.full, b.size, off, 12u) ? *(constant uint*)(b.p + off + 8u) : 0u,\n                 0u);"),
    (ABI_RS, "static inline uint vm_off_mad(uint i, uint stride, uint e) { return mulhi(i, stride) != 0u ? 0xffffffffu : vm_off_add(i * stride, e); }"),
    (ABI_RS, "    return VCBuf{((constant VCPtr*)(top + off))->p, ~0ul};"),
    (ABI_RS, "    return VCBuf{((constant VCPtr*)(top + off))->p, 0xffffffffu, true};"),
    # lean.rs's vm_cld4: the same lanes (whole row, else each dword inside, else the zero row).
    (LEAN_RS, "    uint4 v = uint4(*(constant packed_uint4*)vm_cat(b, off, 16ul));\n    return vm_fits(b.size, off, 16ul) ? v : vm_cld4_tail(b, off);"),
    (LEAN_RS, "    uint4 v = uint4(*(constant packed_uint4*)vm_cat(b, off, 16u));\n    return vm_bfits(b.full, b.size, off, 16u) ? v : vm_cld4_tail(b, off);"),
    # ops.rs: the offsets E1-E4 take, and vm_crow only in place of vm_cld4 (under fast_bounds OR bounds_v3).
    (OPS_RS, 'self.line(&format!("uint vm_o = vm_off_mad({row}, 16u, 0u);"));'),
    (OPS_RS, 'self.line(&format!("uint vm_o = {row} * 16u;"));'),
    (OPS_RS, 'let read = if self.fast_bounds || self.bounds_v3 { "vm_crow" } else { "vm_cld4" };'),
    (OPS_RS, 'let off = if u32_view { "vm_o" } else { "ulong(vm_o)" };'),
    (OPS_RS, 'self.line(&format!("uint4 vm_v = {read}(vm_b, {off});"));'),
    # abi.rs: when bounds_v3=true (even with fast_bounds=false), bounds_v3::buffers supplies vm_crow.
    (ABI_RS, "if options.bounds_v3 {"),
    (ABI_RS, "let buffers = super::bounds_v3::buffers(options.addr, options.agx_uniform);"),
]


def pins_part():
    bad = []
    for path, text in SOURCE_PINS:
        if path.read_text().count(text) < 1:
            bad.append(f"{path.name}: {text[:70]!r}")
    if OPS_RS.read_text().count('"vm_crow"') != 1:
        bad.append("ops.rs prints vm_crow once (the row read)")
    return bad


# ---------------------------------------------------------------------------------------------
# Z3
# ---------------------------------------------------------------------------------------------

def prove_parts(parts_by_form, m, label_prefix=""):
    """Verify E1-E4, S1, N1, W1 for parsed `(lim_text, cond_text, in_addr, other_addr)` per form."""
    import z3

    fails = []
    for form, width in (("wide", 64), ("u32", 32)):
        lim_text, cond_text, in_addr, other_addr = parts_by_form[form]
        bv = lambda x: z3.BitVecVal(x, width)
        size, off, row = z3.BitVecs(f"size off row", width)
        full = z3.Bool("full")
        mem = z3.Function(f"mem{width}", z3.BitVecSort(width), z3.BitVecSort(32))
        Z = z3.BitVecVal(0, 32)
        MAX = (1 << width) - 1

        if form == "wide":
            env = {"b.size": size, "off": off}
        else:
            env = {"b.size": size, "off": off, "b.full": full}
        if lim_text is not None:
            env["lim"] = parse(lim_text, env, width)
        whole = parse(cond_text, env, width)

        # The reference: plain vm_cld4 lane k (abi.rs).
        def ref_lane(k):
            if form == "wide":
                fits = lambda n: z3.And(z3.UGE(size, bv(n)), z3.ULE(off, size - bv(n)))
                if "ref_fits_lt" in m:
                    fits = lambda n: z3.And(z3.UGE(size, bv(n)), z3.ULT(off, size - bv(n)))
                lane_in = z3.And(z3.ULT(off, size), z3.UGE(size - off, bv(4 * (k + 1))))
            else:
                plain = lambda n: z3.And(z3.UGE(size, bv(n)), z3.ULE(off, size - bv(n)))
                last = (lambda n: MAX - n) if "ref_full_last" in m else (lambda n: MAX - (n - 1))
                fits = lambda n: z3.If(full, z3.ULE(off, bv(last(n))), plain(n))
                lane_in = fits(4 * (k + 1))
            tail = z3.If(lane_in, mem(off + bv(4 * k)), Z) if k < 3 else Z
            return z3.If(fits(16), mem(off + bv(4 * k)), tail)

        def view_holds(n):
            plain = z3.And(z3.UGE(size, bv(n)), z3.ULE(off, size - bv(n)))
            if form == "wide":
                return plain
            return z3.If(full, z3.ULE(off, bv(MAX - (n - 1))), plain)

        # The address vm_crow reads: the view's bytes at off, else the zero row / uint4(0u).
        reads_view = whole
        if in_addr.strip() != "b.p + off":
            fails.append(f"{label_prefix}{form}: vm_crow's in-view address is {in_addr!r}")
        if other_addr.strip() != "uint4(0u)" and "(constant uchar*)&vm_row_zero" not in other_addr:
            fails.append(f"{label_prefix}{form}: vm_crow's other address is {other_addr!r}, not zero")
        crow_lane = lambda k: z3.If(reads_view, mem(off + bv(4 * k)), Z)

        # Offsets the printer forms, and the views.
        if form == "wide":
            formed = z3.And(z3.ULT(off, bv(1 << 32)), off & bv(15) == bv(0))
            if "unaligned" in m:
                formed = z3.ULT(off, bv(1 << 32))
            views = {
                "E1 heap": z3.And(z3.ULE(size, bv(0xFFFF_FFFF)), (size & bv(12)) == bv(0)),
                "E2 root": size == bv(MAX),
            }
            if "ragged" in m:
                views["E1 heap"] = z3.ULE(size, bv(0xFFFF_FFFF))
        else:
            if "unaligned" in m:
                formed = z3.BoolVal(True)
            else:
                formed = z3.Or(z3.And(z3.ULT(row, bv(1 << 28)), off == row * bv(16)), z3.And(z3.UGE(row, bv(1 << 28)), off == bv(MAX)))
            heap = z3.And(z3.Not(full), (size & bv(12)) == bv(0))
            if "ragged" in m:
                heap = z3.Not(full)
            views = {"E3 heap": heap, "E4 full": z3.And(full, size == bv(MAX))}

        for name, view in views.items():
            s = z3.Solver()
            s.set("timeout", 60_000)
            differs = z3.Or([crow_lane(k) != ref_lane(k) for k in range(4)])
            s.add(view, formed, differs)
            if s.check() != z3.unsat:
                fails.append(f"{label_prefix}{form} {name}: a lane differs ({s.model() if s.check() == z3.sat else 'unknown'})")
            # S1: the view is read only where it holds all 16 bytes.
            s = z3.Solver()
            s.add(view, formed, reads_view, z3.Not(view_holds(16)))
            if s.check() != z3.unsat:
                fails.append(f"{label_prefix}{form} {name}: reads past the view ({s.model()})")
        # N1: a null view reads the zero row.
        s = z3.Solver()
        null = size == bv(0) if form == "wide" else z3.And(size == bv(0), z3.Not(full))
        s.add(null, reads_view)
        if s.check() != z3.unsat:
            fails.append(f"{label_prefix}{form}: a null view is read ({s.model()})")
        # W1: the wrapped offsets read only a row the view holds whole.
        s = z3.Solver()
        all_views = z3.Or(list(views.values()))
        s.add(all_views, formed, z3.UGE(off, bv(0xFFFF_FFF0)), reads_view, z3.Not(view_holds(16)))
        if s.check() != z3.unsat:
            fails.append(f"{label_prefix}{form}: a wrapped offset reads past the view ({s.model()})")
        # E2: a root view's test is constant over every formed offset (no bound left per read).
        if form == "wide" and "ragged" not in m and "unaligned" not in m:
            s = z3.Solver()
            s.add(size == bv(MAX), formed, z3.Not(reads_view))
            if s.check() != z3.unsat:
                fails.append(f"{label_prefix}wide: a root view's row is not always read ({s.model()})")
    return fails


def prove(text, m):
    """Failures (empty: every property holds) of fast_bounds.rs `text` under model mutants `m`."""
    return prove_parts({"wide": crow_parts(text, "wide"), "u32": crow_parts(text, "u32")}, m)


def prove_bounds_v3_crow(v3_text, m):
    """Verify `bounds_v3.rs` `vm_crow` (when `bounds_v3=true, fast_bounds=false`) for both ptr & uniform forms."""
    fails = []
    for uniform, tag in ((False, "bv3-ptr "), (True, "bv3-uniform ")):
        parts = {
            "wide": v3_crow_parts(v3_text, "wide", uniform),
            "u32": v3_crow_parts(v3_text, "u32", uniform),
        }
        fails.extend(prove_parts(parts, m, label_prefix=tag))
    return fails


# The source mutants: (old, new) in fast_bounds.rs's text, each must be caught.
SOURCE_MUTANTS = {
    "wide_le": ("off < (b.size & ~15ul)", "off <= (b.size & ~15ul)"),
    "wide_mask_1": ("off < (b.size & ~15ul)", "off < (b.size & ~1ul)"),
    "wide_mask_31": ("off < (b.size & ~15ul)", "off < (b.size & ~31ul)"),
    "wide_no_mask": ("off < (b.size & ~15ul)", "off < (b.size)"),
    "wide_mask_32bit": ("off < (b.size & ~15ul)", "off < (b.size & ~15u)"),
    "wide_size_minus": ("off < (b.size & ~15ul)", "off < (b.size - 1ul & ~15ul)"),
    "wide_view_always": ("? b.p + off : (constant uchar*)&vm_row_zero));\n}\n\"#\n    };\n}\n\nmacro_rules! rows_u32", "? b.p + off : b.p + off));\n}\n\"#\n    };\n}\n\nmacro_rules! rows_u32"),
    "u32_le": ("off < lim ?", "off <= lim ?"),
    "u32_full_lim_low": ("b.full ? 0xfffffff1u", "b.full ? 0xfffffff0u"),
    "u32_mask_1": ("(b.size & ~15u);", "(b.size & ~1u);"),
    "u32_full_swapped": ("b.full ? 0xfffffff1u : (b.size & ~15u)", "b.full ? (b.size & ~15u) : 0xfffffff1u"),
    "u32_size_minus_16": ("(b.size & ~15u);", "(b.size - 16u);"),
    "u32_no_mask": ("(b.size & ~15u);", "(b.size);"),
    "u32_wraps": ("uint lim = b.full ? 0xfffffff1u : (b.size & ~15u);\n    return uint4(*(constant packed_uint4*)(off < lim ?", "uint lim = b.full ? 0xfffffff1u : (b.size & ~15u);\n    return uint4(*(constant packed_uint4*)(off + 16u <= b.size + (b.full ? 0xfffffff1u : 0u) ?"),
}

# Source mutants on bounds_v3.rs's vm_crow (bounds_v3=true, fast_bounds=false).
BV3_SOURCE_MUTANTS = {
    "bv3_wide_ptr_le": (
        "return uint4(*(constant packed_uint4*)(off < (b.size & ~15ul) ? b.p + off : (constant uchar*)&vm_row_zero));",
        "return uint4(*(constant packed_uint4*)(off <= (b.size & ~15ul) ? b.p + off : (constant uchar*)&vm_row_zero));",
    ),
    "bv3_wide_uniform_no_mask": (
        "return off < (b.size & ~15ul) ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);",
        "return off < (b.size) ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);",
    ),
    "bv3_u32_ptr_full_low": (
        "    uint lim = b.full ? 0xfffffff1u : (b.size & ~15u);\n    return uint4(*(constant packed_uint4*)(off < lim ? b.p + off : (constant uchar*)&vm_row_zero));",
        "    uint lim = b.full ? 0xfffffff0u : (b.size & ~15u);\n    return uint4(*(constant packed_uint4*)(off < lim ? b.p + off : (constant uchar*)&vm_row_zero));",
    ),
    "bv3_u32_uniform_le": (
        "return off < lim ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);",
        "return off <= lim ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);",
    ),
}

# Model mutants: the reference or the offsets.
MODEL_MUTANTS = ["ref_fits_lt", "ref_full_last"]

# Mutants that drop a rule the proof rests on: Z3 must find the row they read differently.
NECESSARY = ["ragged", "unaligned"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", action="store_true")
    args = ap.parse_args()
    text = FAST_RS.read_text()
    v3_text = BOUNDS_V3_RS.read_text()
    ok = True

    bad = pins_part()
    for b in bad:
        print(f"pin FAIL {b}")
    ok &= not bad
    print(f"source pins: {len(SOURCE_PINS) + 1 - len(bad)}/{len(SOURCE_PINS) + 1}")

    fails = prove(text, set())
    for f in fails:
        print(f"proof FAIL {f}")
    ok &= not fails
    print("Z3 E1-E4, S1, N1, W1 (fast_bounds 64-bit and 32-bit offsets): " + ("proved" if not fails else "FAILED"))

    v3_fails = prove_bounds_v3_crow(v3_text, set())
    for f in v3_fails:
        print(f"proof FAIL {f}")
    ok &= not v3_fails
    print("Z3 E1-E4, S1, N1, W1 (bounds_v3=true, fast_bounds=false, ptr & uniform): " + ("proved" if not v3_fails else "FAILED"))

    for name in NECESSARY:
        caught = bool(prove(text, {name})) and bool(prove_bounds_v3_crow(v3_text, {name}))
        print(f"rule {name}: {'needed (counterexample found)' if caught else 'NOT needed?'}")
        ok &= caught

    if args.mutations:
        killed = total = 0
        for name, (old, new) in SOURCE_MUTANTS.items():
            total += 1
            if text.count(old) != 1:
                print(f"mutant {name}: its text is not in fast_bounds.rs once")
                ok = False
                continue
            try:
                caught = bool(prove(text.replace(old, new), set()))
            except ValueError as e:
                caught = True
                print(f"  ({name} unreadable: {e})")
            killed += caught
            print(f"mutant {name}: {'killed' if caught else 'SURVIVED'}")
        for name, (old, new) in BV3_SOURCE_MUTANTS.items():
            total += 1
            if v3_text.count(old) != 1:
                print(f"mutant {name}: its text is not in bounds_v3.rs once")
                ok = False
                continue
            try:
                caught = bool(prove_bounds_v3_crow(v3_text.replace(old, new), set()))
            except ValueError as e:
                caught = True
                print(f"  ({name} unreadable: {e})")
            killed += caught
            print(f"mutant {name}: {'killed' if caught else 'SURVIVED'}")
        for name in MODEL_MUTANTS:
            total += 1
            caught = bool(prove(text, {name})) and bool(prove_bounds_v3_crow(v3_text, {name}))
            killed += caught
            print(f"mutant {name}: {'killed' if caught else 'SURVIVED'}")
        print(f"mutants killed: {killed}/{total}")
        ok &= killed == total

    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
