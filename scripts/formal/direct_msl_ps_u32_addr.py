#!/usr/bin/env python3
"""Z3 proof that direct MSL fragments under `VICTORY_SHADER_DIRECT_MSL_PS_U32_ADDR=1` read and
write exactly the dwords the default (`ulong`) fragments do (W12-161).

The two forms differ only in the buffer prelude (`abi.rs` `prelude_buffers_wide!` and
`prelude_buffers_u32!`) and in how `ops.rs` prints an offset (`offset`, `plus`). The helper
lines are read from this checkout and must match the model below byte for byte, so an edit
to either prelude fails the proof until the model follows it.

Every buffer access is one of `vm_ld`/`vm_cld`/`vm_st` (one dword), `vm_ld2`/`vm_st2`,
`vm_ld4`/`vm_cld4`/`vm_st4` with their `_tail`s. For each, at each dword lane, the model gives
(is the lane accessed, its byte offset from the view base); an unaccessed lane reads 0 and
drops its write in both forms. Offsets are raw (`ulong(x)` / `x`, a DXIL i32) or structured
(`ulong(i) * stride + ulong(e)` / `vm_off_mad(i, stride, e)`), then `plus(k)`.

Claims, for all 32-bit indices, elements, raw offsets, strides 1..2048, and k in 0..12:
  1. heap and table views (`size` = the descriptor's 32-bit `meta_lo`, not full): each lane is
     accessed in one form iff in the other, at the same byte offset;
  2. root views (Wide size ~0, U32 `full`): a lane U32 accesses is one Wide accesses at the
     same byte offset (32-bit offsets never wrap back into the view), and every lane Wide
     accesses within the first 4 GiB of the view U32 accesses too. The two differ only on
     bytes at or past 4 GiB of a root view: D3D12 root descriptors carry no bounds, so such
     an access is past any buffer a title binds there, and the root views the pixel programs
     of the title corpus read are the emulator's own tables (`t255`, 16 MiB).
  3. constant-buffer rows (`cbufferLoadLegacy`, heap views): U32 reads row `r` (`vm_off_mad(r,
     16u, 0u)`) exactly when D3D does (the 16 bytes at 16r lie in the view, in exact
     arithmetic); Wide (`r * 16u`, then `ulong`) does too for every row below 2^28, and for a
     row at or past it reads row `r mod 2^28` where D3D reads zeros. So the forms differ only
     there, and U32 is the one that keeps D3D's bounds;
  4. `getDimensions` widths of heap views: `uint(size / stride)` in 64 bits equals
     `size / stride` in 32 for every 32-bit size and stride 1..2048 (raw: the size itself).
  5. every heap lane both forms access is the one D3D's exact-arithmetic bounds name
     (`off + 4(j + 1) <= size` per dword, or the whole vector).
  6. precondition of claim 2 (#5904): `vm_bfits`'s full arm needs a width n >= 2. For n in
     2..16 no 32-bit offset an access past 2^32 saturates to (0xffffffff) passes it; with n = 1
     one does (a witness). Every width the U32 helper texts (`abi.rs`, `lean.rs`,
     `agx_vec_ballot.rs`) pass to `vm_bfits` / `vm_cat` is a literal in 2..16 or a forwarded
     `n`, and the compile-time guard `vm_bfits_widths_ok` that enforces it is pinned.
Mutants of each helper must be killed.

Run: ~/formal-venv/bin/python scripts/formal/direct_msl_ps_u32_addr.py [repo-root]
"""
import pathlib
import re
import sys

import z3

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2])
ABI = (ROOT / "crates/victory-shader/src/msl/abi.rs").read_text()
LEAN = (ROOT / "crates/victory-shader/src/msl/lean.rs").read_text()
AGX_VEC = (ROOT / "crates/victory-shader/src/msl/agx_vec_ballot.rs").read_text()
OPS = (ROOT / "crates/victory-shader/src/msl/ops.rs").read_text()
FRAGMENT = (ROOT / "crates/victory-shader/src/msl/fragment.rs").read_text()
GPU = (
    (ROOT / "crates/victory-gpu/src/backend/metal_direct_msl.rs").read_text()
    + "\n"
    + (ROOT / "crates/victory-gpu/src/backend/metal_direct_msl_entry.rs").read_text()
)


def macro(name):
    m = re.search(r"macro_rules! " + name + r" \{\s*\(\) => \{\s*r#\"(.*?)\"#", ABI, re.S)
    assert m, name
    return m.group(1)


WIDE_SRC, U32_SRC = macro("prelude_buffers_wide"), macro("prelude_buffers_u32")

# The prelude lines the model below stands for.
PINNED = {
    "wide": [
        "    return VBuf{e->va, ulong(e->meta_lo)};",
        "    return VBuf{((constant VPtr*)(top + off))->p, ~0ul};",
        "static inline bool vm_fits(ulong size, ulong off, ulong n) { return size >= n && off <= size - n; }",
        "static inline bool vm_in(ulong size, ulong off) { return vm_fits(size, off, 4ul); }",
        "    return vm_in(b.size, off) ? *(device const uint*)(b.p + off) : 0u;",
        "    if (off >= b.size) return uint4(0u);",
        "    ulong rem = b.size - off;",
        "    return uint4(rem >= 4ul ? *(device const uint*)(b.p + off) : 0u,",
        "                 rem >= 8ul ? *(device const uint*)(b.p + off + 4ul) : 0u,",
        "                 rem >= 12ul ? *(device const uint*)(b.p + off + 8ul) : 0u,",
        "    if (vm_fits(b.size, off, 16ul)) return uint4(*(device const packed_uint4*)(b.p + off));",
        "    if (vm_fits(b.size, off, 8ul)) return uint2(*(device const packed_uint2*)(b.p + off));",
        "    return uint2(vm_ld(b, off), 0u);",
        "    if (rem >= 4ul) *(device uint*)(b.p + off) = v.x;",
        "    if (rem >= 8ul) *(device uint*)(b.p + off + 4ul) = v.y;",
        "    if (rem >= 12ul) *(device uint*)(b.p + off + 8ul) = v.z;",
    ],
    "u32": [
        "    return VBuf{e->va, e->meta_lo, false};",
        "    return VBuf{((constant VPtr*)(top + off))->p, 0xffffffffu, true};",
        "static inline uint vm_off_add(uint a, uint b) { uint s = a + b; return s < a ? 0xffffffffu : s; }",
        "static inline uint vm_off_mad(uint i, uint stride, uint e) { return mulhi(i, stride) != 0u ? 0xffffffffu : vm_off_add(i * stride, e); }",
        "static inline bool vm_fits(uint size, uint off, uint n) { return size >= n && off <= size - n; }",
        "static inline bool vm_bfits(bool full, uint size, uint off, uint n) { return full ? off <= 0xffffffffu - (n - 1u) : vm_fits(size, off, n); }",
        "static inline bool vm_bin(bool full, uint size, uint off) { return vm_bfits(full, size, off, 4u); }",
        "    return vm_bin(b.full, b.size, off) ? *(device const uint*)(b.p + off) : 0u;",
        "    return uint4(vm_bfits(b.full, b.size, off, 4u) ? *(device const uint*)(b.p + off) : 0u,",
        "                 vm_bfits(b.full, b.size, off, 8u) ? *(device const uint*)(b.p + off + 4u) : 0u,",
        "                 vm_bfits(b.full, b.size, off, 12u) ? *(device const uint*)(b.p + off + 8u) : 0u,",
        "    if (vm_bfits(b.full, b.size, off, 16u)) return uint4(*(device const packed_uint4*)(b.p + off));",
        "    if (vm_bfits(b.full, b.size, off, 8u)) return uint2(*(device const packed_uint2*)(b.p + off));",
        "    return uint2(vm_ld(b, off), 0u);",
        "    if (vm_bfits(b.full, b.size, off, 4u)) *(device uint*)(b.p + off) = v.x;",
        "    if (vm_bfits(b.full, b.size, off, 8u)) *(device uint*)(b.p + off + 4u) = v.y;",
        "    if (vm_bfits(b.full, b.size, off, 12u)) *(device uint*)(b.p + off + 8u) = v.z;",
    ],
}
# The offsets `ops.rs` prints in each form, and the fragment's addressing plumbing.
PINNED_OPS = [
    '(11, Addr::Wide) => Ok(format!("ulong({})", self.val(index)?)),',
    "(11, Addr::U32) => self.val(index),",
    '"ulong({}) * {}ul + ulong({})",',
    '"vm_off_mad({}, {}u, {})",',
    'Addr::Wide => format!("{base} + {k}ul"),',
    "Addr::U32 if k == 0 => base.to_string(),",
    'Addr::U32 => format!("vm_off_add({base}, {k}u)"),',
    "Options { addr, lean, fast_bounds, bounds_v2, bounds_v3, tex_read, bool_fold, typed_buf_cse, agx_uniform, agx_fp16_sat, agx_vec_ballot, ..Options::DEFAULT },",
    'self.line(&format!("uint vm_o = vm_off_mad({row}, 16u, 0u);"));',
    'self.line(&format!("uint vm_o = {row} * 16u;"));',
    'let off = if u32_view { "vm_o" } else { "ulong(vm_o)" };',
    'self.line(&format!("uint4 vm_v = {read}(vm_b, {off});"));',
    '(_, Addr::Wide) => format!("uint(({buffer}).size / {}ul)", h.props1.max(1)),',
    '(_, Addr::U32) => format!("(({buffer}).size / {}u)", h.props1.max(1)),',
    '(Addr::Wide, false, _) => "vm_in(vm_b.size, vm_o)",',
    '(Addr::U32, false, true) => "(vm_b.full ? vm_o <= 0xfffffffcu : vm_in(vm_b.size, vm_o))",',
    '(Addr::U32, false, false) => "vm_bin(vm_b.full, vm_b.size, vm_o)",',
]
PINNED_FRAGMENT = [
    "static FRAGMENT_ADDR: Cell<Addr> = const { Cell::new(Addr::Wide) };",
    (
        "        let options = Options {\n"
        "            addr: self.addr,\n"
        "            lean: self.lean,\n"
        "            fast_bounds: self.fast_bounds,\n"
        "            bounds_v2: self.bounds_v2,\n"
        "            bounds_v3: self.bounds_v3,\n"
        "            tex_read: self.tex_read,\n"
        "            bool_fold: self.bool_fold,\n"
        "            typed_buf_cse: self.typed_buf_cse,\n"
        "            agx_uniform: self.agx_uniform,\n"
        "            agx_vec_ballot: self.agx_vec_ballot,\n"
        "            ..Options::DEFAULT\n"
        "        };"
    ),
]
PINNED_GPU = [
    "let addr = if fragment_enabled() { addressing_for(value.as_deref()) } else { msl::Addr::Wide };",
    "native_fcmp_apart(source_version(fragment_cache::version(), addr, false), native_fcmp_keyed()),",
    "Addr::Wide => *version,",
    'fn addressing_for(value: Option<&str>) -> msl::Addr {\n    if value == Some("1") { msl::Addr::U32 } else { msl::Addr::Wide }',
]

# The compile-time guard of claim 6's precondition and where it applies.
PINNED_WIDTH_GUARD = [
    (ABI, 'const _: () = assert!(vm_bfits_widths_ok(BUFFERS_U32), "prelude_buffers_u32!: a vm_bfits call takes n outside 2..=16");'),
    (ABI, "let literal = digits != 0 && k + 1 == j && s[k] == b'u' && n >= 2 && n <= 16;"),
    (ABI, "    takes_n == defs\n}"),
    (LEAN, 'const _: () = assert!(super::abi::vm_bfits_widths_ok(BUFFERS_U32), "lean_views_u32!: a vm_bfits call takes n outside 2..=16");'),
    (AGX_VEC, 'const _: () = assert!(super::abi::vm_bfits_widths_ok(VEC_U32), "VEC_U32: a vm_bfits call takes n outside 2..=16");'),
]
WIDTH_CALL = re.compile(r"\b(vm_bfits|vm_cat)\(([^()]*(?:\([^()]*\)[^()]*)*)\)")


def u32_texts():
    lean = re.search(r"macro_rules! lean_views_u32 \{\s*\(\) => \{\s*r#\"(.*?)\"#", LEAN, re.S)
    vec = re.search(r'const VEC_U32: &str = r#"(.*?)"#;', AGX_VEC, re.S)
    assert lean and vec
    return {"abi prelude_buffers_u32!": U32_SRC, "lean_views_u32!": lean.group(1), "agx_vec_ballot VEC_U32": vec.group(1)}


def width_census():
    """Claim 6, text side: (calls seen, [bad calls]) of `vm_bfits` / `vm_cat` in the U32 texts."""
    seen, bad = 0, []
    for name, text in u32_texts().items():
        for m in WIDTH_CALL.finditer(text):
            args = [a.strip() for a in m.group(2).split(",")]
            if args[0].startswith(("bool ", "VCBuf ")):
                continue  # the definition
            seen += 1
            last = args[-1]
            lit = re.fullmatch(r"(\d+)u", last)
            if not (last == "n" or (lit and 2 <= int(lit.group(1)) <= 16)):
                bad.append(f"{name}: {m.group(0)}")
        if text.count("uint n)") != sum(text.count(d) for d in (
                "vm_fits(uint size, uint off, uint n)", "vm_bfits(bool full, uint size, uint off, uint n)",
                "vm_cat(VCBuf b, uint off, uint n)")):
            bad.append(f"{name}: a helper other than vm_fits/vm_bfits/vm_cat takes a width n")
    return seen, bad


B32, B64 = 32, 64
OOB = z3.BitVecVal(0xFFFFFFFF, B32)


def zx(x):
    return z3.ZeroExt(B64 - B32, x)


# ---- the Wide prelude (64-bit) ----
def w_fits(size, off, n):
    n = z3.BitVecVal(n, B64)
    return z3.And(z3.UGE(size, n), z3.ULE(off, size - n))


def w_tail_lane(size, off, j):
    """`rem >= 4(j+1)` after `off >= size` returns zeros (lanes 0..2; lane 3 is 0)."""
    if j == 3:
        return z3.BoolVal(False)
    return z3.And(z3.ULT(off, size), z3.UGE(size - off, z3.BitVecVal(4 * (j + 1), B64)))


def wide_access(kind, size, off):
    """[(accessed, byte offset)] per dword lane of `kind` at 64-bit `off` in a view of `size`."""
    if kind == 1:
        return [(w_fits(size, off, 4), off)]
    if kind == 2:  # vm_ld2 / vm_st2: whole pair, else the first dword alone
        whole = w_fits(size, off, 8)
        return [(z3.Or(whole, w_fits(size, off, 4)), off), (whole, off + 4)]
    whole = w_fits(size, off, 16)  # vm_ld4 / vm_cld4 / vm_st4
    return [(z3.Or(whole, w_tail_lane(size, off, j)), off + 4 * j) for j in range(4)]


# ---- the U32 prelude ----
def u_off_add(a, b, mut):
    s = a + b
    if mut == "off_add wraps":
        return s
    return z3.If(z3.ULT(s, a), OOB, s)


def u_off_mad(i, stride, e, mut):
    hi = z3.Extract(63, 32, zx(i) * zx(stride))
    if mut == "off_mad no mulhi":
        return u_off_add(i * stride, e, mut)
    return z3.If(hi != 0, OOB, u_off_add(i * stride, e, mut))


def u_fits(size, off, n, mut):
    n = z3.BitVecVal(n, B32)
    if mut == "fits as off + n <= size":
        return z3.ULE(off + n, size)
    return z3.And(z3.UGE(size, n), z3.ULE(off, size - n))


def u_bfits(full, size, off, n, mut):
    last = z3.BitVecVal(0xFFFFFFFF - (n - 1), B32)
    if mut == "bfits full ignores n":
        last = OOB
    return z3.If(full, z3.ULE(off, last), u_fits(size, off, n, mut))


def u32_access(kind, full, size, off, mut):
    if kind == 1:
        return [(u_bfits(full, size, off, 4, mut), off)]
    if kind == 2:
        whole = u_bfits(full, size, off, 8, mut)
        return [(z3.Or(whole, u_bfits(full, size, off, 4, mut)), off), (whole, off + 4)]
    whole = u_bfits(full, size, off, 16, mut)
    tail = [u_bfits(full, size, off, 4 * (j + 1), mut) for j in range(3)] + [z3.BoolVal(False)]
    if mut == "tail lane 2 checks 8":
        tail[2] = u_bfits(full, size, off, 8, mut)
    return [(z3.Or(whole, tail[j]), off + 4 * j) for j in range(4)]


def offsets(structured, raw, i, stride, e, k, mut):
    """(Wide 64-bit offset, U32 32-bit offset) as ops.rs prints them, then `plus(k)`."""
    if structured:
        w = zx(i) * zx(stride) + zx(e)
        u = u_off_mad(i, stride, e, mut)
    else:
        w, u = zx(raw), raw
    if k:
        w = w + k
        u = u_off_add(u, z3.BitVecVal(k, B32), mut)
    return w, u


def d3d_access(kind, size, off):
    """D3D's bounds in exact (65-bit) arithmetic: the whole vector if it lies in the view,
    else each dword that does (a pair's second dword only with the whole pair)."""
    ext = lambda x: z3.ZeroExt(1, x)
    inside = lambda n: z3.ULE(ext(off) + n, ext(size))
    if kind == 1:
        return [(inside(4), off)]
    if kind == 2:
        return [(inside(4), off), (inside(8), off + 4)]
    return [(z3.Or(inside(16), inside(4 * (j + 1)) if j < 3 else z3.BoolVal(False)), off + 4 * j) for j in range(4)]


def prove_cbuf(mut=None):
    """Claim 3: constant-buffer rows of heap views."""
    row, meta = z3.BitVec("row", B32), z3.BitVec("meta", B32)
    w_off = zx(row * 16)  # `{row} * 16u` wraps in 32 bits, then `ulong`
    u_off = u_off_mad(row, z3.BitVecVal(16, B32), z3.BitVecVal(0, B32), mut)
    exact = zx(row) * 16  # D3D: byte 16r, no wrap (below 2^36)
    wl = wide_access(4, zx(meta), w_off)
    ul = u32_access(4, z3.BoolVal(False), meta, u_off, mut)
    dl = d3d_access(4, zx(meta), exact)
    u_is_d3d = z3.And([z3.And(ua == da, z3.Implies(ua, zx(uo) == do)) for (ua, uo), (da, do) in zip(ul, dl)])
    w_is_d3d_low = z3.Implies(z3.ULT(row, 2**28),
                              z3.And([z3.And(wa == da, z3.Implies(wa, wo == do)) for (wa, wo), (da, do) in zip(wl, dl)]))
    # Non-vacuity: Wide does read a wrapped row somewhere past 2^28.
    s = z3.Solver()
    s.add(z3.UGE(row, 2**28), wl[0][0])
    wraps = s.check() == z3.sat
    return valid(u_is_d3d)[0] and valid(w_is_d3d_low)[0] and wraps


def prove_dims():
    """Claim 4: structured widths of heap views, for each stride 1..2048 (a printed constant)."""
    size = z3.BitVec("size", B32)
    for stride in range(1, 2049):
        wide = z3.Extract(31, 0, z3.UDiv(zx(size), z3.BitVecVal(stride, B64)))
        if not valid(wide == z3.UDiv(size, z3.BitVecVal(stride, B32)))[0]:
            return False
    return True


def prove_d3d(mut=None):
    """Claim 5: heap lanes of both forms are D3D's (raw offsets; structured ones below 2^32)."""
    raw, meta = z3.BitVec("raw", B32), z3.BitVec("meta", B32)
    ok = True
    for kind in (1, 2, 4):
        dl = d3d_access(kind, meta, raw)
        for lanes in (wide_access(kind, zx(meta), zx(raw)), u32_access(kind, z3.BoolVal(False), meta, raw, mut)):
            ok &= valid(z3.And([z3.Implies(a, da) for (a, _), (da, _) in zip(lanes, dl)]))[0]
    return ok


def prove_full_width_pre():
    """Claim 6, model side: on a full view, the saturated offset (any access whose exact end
    passes 2^32) never passes `vm_bfits` for n in 2..16, and does for n = 1."""
    off = z3.BitVec("off", B32)
    holds = all(valid(z3.Not(u_bfits(z3.BoolVal(True), OOB, OOB, n, None)))[0] for n in range(2, 17))
    s = z3.Solver()
    s.add(off == OOB, u_bfits(z3.BoolVal(True), OOB, off, 1, None))
    witness = s.check() == z3.sat
    return holds and witness


def valid(claim):
    s = z3.Solver()
    s.add(z3.Not(claim))
    r = s.check()
    return r == z3.unsat, (s.model() if r == z3.sat else None)


def prove(mut=None):
    """All claims under `mut` (None: the printed helpers). True when every claim holds."""
    i, e, raw, meta = (z3.BitVec(n, B32) for n in ("i", "e", "raw", "meta"))
    stride = z3.BitVec("stride", B32)
    ok = True
    for structured in (False, True):
        for k in (0, 4, 8, 12):
            for kind in (1, 2, 4):
                pre = z3.And(z3.UGE(stride, 1), z3.ULE(stride, 2048)) if structured else z3.BoolVal(True)
                w_off, u_off = offsets(structured, raw, i, stride, e, k, mut)
                # 1. heap / table views: Wide size zext(meta), U32 size meta, not full.
                heap_full = z3.BoolVal(True) if mut == "heap view full" else z3.BoolVal(False)
                wl = wide_access(kind, zx(meta), w_off)
                ul = u32_access(kind, heap_full, meta, u_off, mut)
                heap = z3.And([z3.And(wa == ua, z3.Implies(wa, wo == zx(uo))) for (wa, wo), (ua, uo) in zip(wl, ul)])
                # 2. root views: Wide size ~0, U32 full with stand-in size 0xffffffff.
                wl = wide_access(kind, z3.BitVecVal(2**64 - 1, B64), w_off)
                ul = u32_access(kind, z3.BoolVal(True), OOB, u_off, mut)
                never_wraps = z3.And([z3.Implies(ua, z3.And(wa, wo == zx(uo))) for (wa, wo), (ua, uo) in zip(wl, ul)])
                low = z3.And([z3.Implies(z3.And(wa, z3.ULE(wo + 4, 2**32)), z3.And(ua, wo == zx(uo)))
                              for (wa, wo), (ua, uo) in zip(wl, ul)])
                for claim in (heap, never_wraps, low):
                    good, _ = valid(z3.Implies(pre, claim))
                    ok &= good
    return ok


def main():
    results = []
    for form, src in (("wide", WIDE_SRC), ("u32", U32_SRC)):
        missing = [line for line in PINNED[form] if line not in src]
        results.append((f"{form} prelude lines pinned ({len(PINNED[form]) - len(missing)}/{len(PINNED[form])})", not missing, missing))
    for name, src, lines in (("ops.rs offsets", OPS, PINNED_OPS), ("fragment.rs addressing", FRAGMENT, PINNED_FRAGMENT),
                             ("metal_direct_msl.rs switch and key", GPU, PINNED_GPU)):
        missing = [line for line in lines if line not in src]
        results.append((f"{name} pinned ({len(lines) - len(missing)}/{len(lines)})", not missing, missing))
    results.append(("heap/table lanes equal, root lanes never wrap and agree below 4 GiB (raw+structured, k 0..12, 1/2/4 dwords)",
                    prove(), None))
    results.append(("constant-buffer rows: U32 is D3D's bounds for every row, Wide below 2^28 (wraps past it)", prove_cbuf(), None))
    results.append(("getDimensions widths of heap views equal", prove_dims(), None))
    results.append(("heap lanes of both forms lie within D3D's exact bounds", prove_d3d(), None))
    missing = [line for src, line in PINNED_WIDTH_GUARD if line not in src]
    results.append((f"vm_bfits width guard pinned ({len(PINNED_WIDTH_GUARD) - len(missing)}/{len(PINNED_WIDTH_GUARD)})",
                    not missing, missing))
    seen, bad = width_census()
    results.append((f"full-view width precondition: n in 2..16 refuses the saturated offset, n = 1 passes it; "
                    f"{seen} U32 helper calls pass 2..16 or a forwarded n", prove_full_width_pre() and seen >= 20 and not bad, bad))
    mutants = ["off_add wraps", "off_mad no mulhi", "fits as off + n <= size", "bfits full ignores n",
               "tail lane 2 checks 8", "heap view full"]
    survivors = [m for m in mutants if prove(m) and prove_cbuf(m) and prove_d3d(m)]
    results.append((f"mutants killed {len(mutants) - len(survivors)}/{len(mutants)}", not survivors, survivors))
    failed = 0
    for name, good, detail in results:
        print(("PASS " if good else "FAIL ") + name + ("" if good or not detail else f": {detail}"))
        failed += not good
    print(f"{len(results) - failed}/{len(results)} PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
