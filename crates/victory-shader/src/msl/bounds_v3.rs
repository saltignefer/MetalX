//! Lossless Direct MSL bounds-check elimination v3, loop-invariant range hoisting,
//! aligned tail-free vector helpers, and IEEE-safe `contract(on)` ([`super::Options::bounds_v3`],
//! `VICTORY_SHADER_DMSL_BOUNDS_V3=1` on the GPU side, W12-316).
//!
//! Built cleanly on top of `bounds_v2` (W12-250), opt-in and off by default:
//! - **Lever 2A (Tail-free / heap-specialized buffer helpers):**
//!   Replaces the legacy `_tail` / `vm_bfits` / `vm_bin` prelude helpers with heap-specialized
//!   (`vm_ld_h`, `vm_st_h`, `vm_ld4_h`, `vm_ld2_h`, `vm_st4_h`, `vm_st2_h`) and alignment-specialized
//!   (`vm_ld4_a16`, `vm_st4_a16`, `vm_ld2_a8`, `vm_st2_a8`) helpers with a single-compare fast path
//!   `off < (b.size & ~15u)` (loop-invariant mask!) and compact branchless ragged-end fallback for
//!   arbitrary non-16B-aligned buffer sizes, plus `vm_off_mad` / `vm_off_add` elision when `KnownBits`
//!   and range analysis prove zero 32-bit overflow.
//! - **Lever 2B (KnownBits + dominating guards + generalized VRL collapse + loop-invariant hoisting):**
//!   1. `KnownBits` (`zeros`/`ones`) + dominating `if (x < C)` / `if (idx < (size >> s))` guards +
//!      disjoint `Bin::Or` offset decomposition (`(x << k) | c == (x << k) + c`).
//!   2. Generalized `vec_raw_load` diamond collapse for `span = 4*n`, `n ∈ 2..=8`, both constant
//!      offsets and proven 4B-aligned non-wrapping variable offsets (eliminating `getDimensions`,
//!      the `if/else` branch, all `slow_bb` scalar `vm_ld`s, and `join_bb` phis).
//!   3. Wider same-BB coalescing allowing pure `dx.op` math/bit intrinsics between loads/stores.
//!   4. Loop-invariant & affine-IV preheader range hoisting: hoists ONE overflow-safe range check
//!      into the loop preheader (`bool vm_lgK`) for loop-invariant `(handle, base)` or affine
//!      `base + iv * stride + delta` accesses with header- or latch-bounded IV `iv < bound` / `iv <= bound`.
//! - **Lever 2C (IEEE-safe `contract(on)` under `math_mode(safe)`):**
//!   Under `MathMode::Safe` + `bounds_v3`, emits `#pragma METAL fp math_mode(safe)` with
//!   `#pragma METAL fp contract(on)` so AGX fuses `a * b + c` into 1-cycle `ffma` while preserving
//!   strict IEEE NaN/Inf/signed-zero comparisons.
//!
//! This file is keyed apart (`crate::BOUNDS_V3_PATH`): only a source printed with `bounds_v3`
//! reads it, and only those keys hash it. Formal Z3 proofs and C++ guard-page tests live in
//! `scripts/formal/dmsl_bounds_v3/check.py`.

use crate::fxhash::{FxHashMap, FxHashSet};

use crate::emit::bitcode::view::{ConstView, OpView, TyView};
use crate::emit::bitcode::{Bin, Cast, Module, Term, Ty, V, pred};

use super::Addr;
use super::bounds_v2::{BaseKey, CoalesceRun, GuardFact, HeapKey, mask_span, max_u32 as bv2_max_u32, raw_heap_key};
use super::cfg::{Shape, successors};

/// Whether a `VICTORY_SHADER_DMSL_BOUNDS_V3` value asks for bounds v3: `1` or `on`, trimmed.
pub fn lever_on(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

// ---- Lever 2A: slim, zero-_tail, zero-vm_bfits/vm_bin buffer prelude ----

macro_rules! v3_views_wide {
    () => {
        r#"// A buffer view: its base and its size in bytes (~0: a root descriptor, unbounded).
struct VBuf { device uchar* p; ulong size; };
struct VCBuf { constant uchar* p; ulong size; };

static inline VBuf vm_heap_buf(constant uchar* res, uint i) {
    constant VEntry* e = (constant VEntry*)(res + ulong(i) * 24ul);
    return VBuf{e->va, ulong(e->meta_lo)};
}
static inline VCBuf vm_heap_cbuf(constant uchar* res, uint i) {
    constant VEntryC* e = (constant VEntryC*)(res + ulong(i) * 24ul);
    return VCBuf{e->va, ulong(e->meta_lo)};
}
static inline VBuf vm_root_buf(constant uchar* top, uint off) {
    return VBuf{((constant VPtr*)(top + off))->p, ~0ul};
}
static inline VCBuf vm_root_cbuf(constant uchar* top, uint off) {
    return VCBuf{((constant VCPtr*)(top + off))->p, ~0ul};
}
static inline VBuf vm_table_buf(constant uchar* top, uint off) {
    constant VEntry* e = (constant VEntry*)(((constant VTab*)(top + off))->e);
    return VBuf{e->va, ulong(e->meta_lo)};
}
static inline VCBuf vm_table_cbuf(constant uchar* top, uint off) {
    constant VEntryC* e = (constant VEntryC*)(((constant VTabC*)(top + off))->e);
    return VCBuf{e->va, ulong(e->meta_lo)};
}

// Bounds v3 (Wide): branchless aligned fast paths and heap-specialized helpers.
static inline bool vm_fits(ulong size, ulong off, ulong n) { return size >= n && off <= size - n; }
static inline bool vm_in(ulong size, ulong off) { return vm_fits(size, off, 4ul); }
static inline uint vm_ld_h(VBuf b, ulong off) {
    return vm_in(b.size, off) ? *(device const uint*)(b.p + off) : 0u;
}
static inline void vm_st_h(VBuf b, ulong off, uint v) {
    if (vm_in(b.size, off)) { *(device uint*)(b.p + off) = v; }
}
static inline uint vm_ld_nw(VBuf b, ulong off) {
    if (b.size == ~0ul) return *(device const uint*)(b.p + off);
    return vm_ld_h(b, off);
}
static inline void vm_st_nw(VBuf b, ulong off, uint v) {
    if (b.size == ~0ul) { *(device uint*)(b.p + off) = v; return; }
    vm_st_h(b, off, v);
}
static inline uint4 vm_ld4_h(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 16ul)) return uint4(*(device const packed_uint4*)(b.p + off));
    if (!vm_in(b.size, off)) return uint4(0u);
    ulong rem = b.size - off;
    device const uchar* q = b.p + off;
    bool y = rem >= 8ul, z = rem >= 12ul;
    uint ly = *(device const uint*)(y ? q + 4ul : q);
    uint lz = *(device const uint*)(z ? q + 8ul : q);
    return uint4(*(device const uint*)q, y ? ly : 0u, z ? lz : 0u, 0u);
}
static inline uint4 vm_ld4_a16(VBuf b, ulong off) {
    if (off < (b.size & ~15ul)) return uint4(*(device const packed_uint4*)(b.p + off));
    if ((b.size & 12ul) == 0ul || off >= b.size) return uint4(0u);
    ulong rem = b.size - off;
    device const uchar* q = b.p + off;
    bool y = rem >= 8ul, z = rem >= 12ul;
    uint ly = *(device const uint*)(y ? q + 4ul : q);
    uint lz = *(device const uint*)(z ? q + 8ul : q);
    return uint4(*(device const uint*)q, y ? ly : 0u, z ? lz : 0u, 0u);
}
static inline uint2 vm_ld2_h(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 8ul)) return uint2(*(device const packed_uint2*)(b.p + off));
    return uint2(vm_ld_h(b, off), 0u);
}
static inline uint2 vm_ld2_a8(VBuf b, ulong off) {
    if (off < (b.size & ~7ul)) return uint2(*(device const packed_uint2*)(b.p + off));
    return ((b.size & 4ul) != 0ul && off < b.size) ? uint2(*(device const uint*)(b.p + off), 0u) : uint2(0u);
}
static inline void vm_st4_h(VBuf b, ulong off, uint4 v) {
    if (vm_fits(b.size, off, 16ul)) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    if (!vm_in(b.size, off)) return;
    ulong rem = b.size - off;
    *(device uint*)(b.p + off) = v.x;
    if (rem >= 8ul) *(device uint*)(b.p + off + 4ul) = v.y;
    if (rem >= 12ul) *(device uint*)(b.p + off + 8ul) = v.z;
}
static inline void vm_st4_a16(VBuf b, ulong off, uint4 v) {
    if (off < (b.size & ~15ul)) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    if ((b.size & 12ul) == 0ul || off >= b.size) return;
    ulong rem = b.size - off;
    *(device uint*)(b.p + off) = v.x;
    if (rem >= 8ul) *(device uint*)(b.p + off + 4ul) = v.y;
    if (rem >= 12ul) *(device uint*)(b.p + off + 8ul) = v.z;
}
static inline void vm_st2_h(VBuf b, ulong off, uint2 v) {
    if (vm_fits(b.size, off, 8ul)) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st_h(b, off, v.x);
}
static inline void vm_st2_a8(VBuf b, ulong off, uint2 v) {
    if (off < (b.size & ~7ul)) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    if ((b.size & 4ul) != 0ul && off < b.size) *(device uint*)(b.p + off) = v.x;
}
static inline uint4 vm_ld4_nw(VBuf b, ulong off) {
    if (b.size == ~0ul) return uint4(*(device const packed_uint4*)(b.p + off));
    return vm_ld4_h(b, off);
}
static inline uint2 vm_ld2_nw(VBuf b, ulong off) {
    if (b.size == ~0ul) return uint2(*(device const packed_uint2*)(b.p + off));
    return vm_ld2_h(b, off);
}
static inline void vm_st4_nw(VBuf b, ulong off, uint4 v) {
    if (b.size == ~0ul) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    vm_st4_h(b, off, v);
}
static inline void vm_st2_nw(VBuf b, ulong off, uint2 v) {
    if (b.size == ~0ul) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st2_h(b, off, v);
}
static inline uint vm_ld_r(VBuf b, ulong off) { return vm_ld_h(b, off); }
static inline void vm_st_r(VBuf b, ulong off, uint v) { vm_st_h(b, off, v); }
static inline uint4 vm_ld4_r(VBuf b, ulong off) { return vm_ld4_h(b, off); }
static inline uint2 vm_ld2_r(VBuf b, ulong off) { return vm_ld2_h(b, off); }
static inline void vm_st4_r(VBuf b, ulong off, uint4 v) { vm_st4_h(b, off, v); }
static inline void vm_st2_r(VBuf b, ulong off, uint2 v) { vm_st2_h(b, off, v); }
static inline uint4 vm_ld4_w(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 16ul)) return uint4(*(device const packed_uint4*)(b.p + off));
    uint o = uint(off);
    return uint4(vm_ld_h(b, ulong(o)), vm_ld_h(b, ulong(o + 4u)), vm_ld_h(b, ulong(o + 8u)), vm_ld_h(b, ulong(o + 12u)));
}
static inline uint3 vm_ld3_w(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 12ul)) return uint3(uint2(*(device const packed_uint2*)(b.p + off)), *(device const uint*)(b.p + off + 8ul));
    uint o = uint(off);
    return uint3(vm_ld_h(b, ulong(o)), vm_ld_h(b, ulong(o + 4u)), vm_ld_h(b, ulong(o + 8u)));
}
static inline uint2 vm_ld2_w(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 8ul)) return uint2(*(device const packed_uint2*)(b.p + off));
    uint o = uint(off);
    return uint2(vm_ld_h(b, ulong(o)), vm_ld_h(b, ulong(o + 4u)));
}
"#
    };
}

macro_rules! v3_crow_wide_ptr {
    () => {
        r#"constant uint4 vm_row_zero = uint4(0u);
static inline uint4 vm_crow(VCBuf b, ulong off) {
    return uint4(*(constant packed_uint4*)(off < (b.size & ~15ul) ? b.p + off : (constant uchar*)&vm_row_zero));
}
"#
    };
}

macro_rules! v3_crow_wide_uniform {
    () => {
        r#"static inline uint4 vm_crow(VCBuf b, ulong off) {
    return off < (b.size & ~15ul) ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);
}
"#
    };
}

macro_rules! v3_views_u32 {
    () => {
        r#"// A buffer view: its base, its size in bytes, and `full`: a root descriptor (2^32 bytes).
struct VBuf { device uchar* p; uint size; bool full; };
struct VCBuf { constant uchar* p; uint size; bool full; };

static inline VBuf vm_heap_buf(constant uchar* res, uint i) {
    constant VEntry* e = (constant VEntry*)(res + ulong(i) * 24ul);
    return VBuf{e->va, e->meta_lo, false};
}
static inline VCBuf vm_heap_cbuf(constant uchar* res, uint i) {
    constant VEntryC* e = (constant VEntryC*)(res + ulong(i) * 24ul);
    return VCBuf{e->va, e->meta_lo, false};
}
static inline VBuf vm_root_buf(constant uchar* top, uint off) {
    return VBuf{((constant VPtr*)(top + off))->p, 0xffffffffu, true};
}
static inline VCBuf vm_root_cbuf(constant uchar* top, uint off) {
    return VCBuf{((constant VCPtr*)(top + off))->p, 0xffffffffu, true};
}
static inline VBuf vm_table_buf(constant uchar* top, uint off) {
    constant VEntry* e = (constant VEntry*)(((constant VTab*)(top + off))->e);
    return VBuf{e->va, e->meta_lo, false};
}
static inline VCBuf vm_table_cbuf(constant uchar* top, uint off) {
    constant VEntryC* e = (constant VEntryC*)(((constant VTabC*)(top + off))->e);
    return VCBuf{e->va, e->meta_lo, false};
}

// Bounds v3 (U32): branchless aligned fast paths and heap-specialized helpers.
static inline uint vm_off_add(uint a, uint b) { uint s = a + b; return s < a ? 0xffffffffu : s; }
static inline uint vm_off_mad(uint i, uint stride, uint e) { return mulhi(i, stride) != 0u ? 0xffffffffu : vm_off_add(i * stride, e); }
static inline bool vm_fits(uint size, uint off, uint n) { return size >= n && off <= size - n; }
static inline bool vm_in(uint size, uint off) { return vm_fits(size, off, 4u); }
static inline uint vm_ld_h(VBuf b, uint off) {
    return vm_in(b.size, off) ? *(device const uint*)(b.p + off) : 0u;
}
static inline void vm_st_h(VBuf b, uint off, uint v) {
    if (vm_in(b.size, off)) { *(device uint*)(b.p + off) = v; }
}
static inline uint vm_ld_nw(VBuf b, uint off) {
    if (b.full) return *(device const uint*)(b.p + off);
    return vm_ld_h(b, off);
}
static inline void vm_st_nw(VBuf b, uint off, uint v) {
    if (b.full) { *(device uint*)(b.p + off) = v; return; }
    vm_st_h(b, off, v);
}
static inline uint vm_ld_r(VBuf b, uint off) {
    return (b.full ? off <= 0xfffffffcu : vm_in(b.size, off)) ? *(device const uint*)(b.p + off) : 0u;
}
static inline void vm_st_r(VBuf b, uint off, uint v) {
    if (b.full ? off <= 0xfffffffcu : vm_in(b.size, off)) { *(device uint*)(b.p + off) = v; }
}
static inline uint4 vm_ld4_h(VBuf b, uint off) {
    if (vm_fits(b.size, off, 16u)) return uint4(*(device const packed_uint4*)(b.p + off));
    if (!vm_in(b.size, off)) return uint4(0u);
    uint rem = b.size - off;
    device const uchar* q = b.p + off;
    bool y = rem >= 8u, z = rem >= 12u;
    uint ly = *(device const uint*)(y ? q + 4u : q);
    uint lz = *(device const uint*)(z ? q + 8u : q);
    return uint4(*(device const uint*)q, y ? ly : 0u, z ? lz : 0u, 0u);
}
static inline uint4 vm_ld4_a16(VBuf b, uint off) {
    if (off < (b.size & ~15u)) return uint4(*(device const packed_uint4*)(b.p + off));
    if ((b.size & 12u) == 0u || off >= b.size) return uint4(0u);
    uint rem = b.size - off;
    device const uchar* q = b.p + off;
    bool y = rem >= 8u, z = rem >= 12u;
    uint ly = *(device const uint*)(y ? q + 4u : q);
    uint lz = *(device const uint*)(z ? q + 8u : q);
    return uint4(*(device const uint*)q, y ? ly : 0u, z ? lz : 0u, 0u);
}
static inline uint2 vm_ld2_h(VBuf b, uint off) {
    if (vm_fits(b.size, off, 8u)) return uint2(*(device const packed_uint2*)(b.p + off));
    return uint2(vm_ld_h(b, off), 0u);
}
static inline uint2 vm_ld2_a8(VBuf b, uint off) {
    if (off < (b.size & ~7u)) return uint2(*(device const packed_uint2*)(b.p + off));
    return ((b.size & 4u) != 0u && off < b.size) ? uint2(*(device const uint*)(b.p + off), 0u) : uint2(0u);
}
static inline void vm_st4_h(VBuf b, uint off, uint4 v) {
    if (vm_fits(b.size, off, 16u)) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    if (!vm_in(b.size, off)) return;
    uint rem = b.size - off;
    *(device uint*)(b.p + off) = v.x;
    if (rem >= 8u) *(device uint*)(b.p + off + 4u) = v.y;
    if (rem >= 12u) *(device uint*)(b.p + off + 8u) = v.z;
}
static inline void vm_st4_a16(VBuf b, uint off, uint4 v) {
    if (off < (b.size & ~15u)) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    if ((b.size & 12u) == 0u || off >= b.size) return;
    uint rem = b.size - off;
    *(device uint*)(b.p + off) = v.x;
    if (rem >= 8u) *(device uint*)(b.p + off + 4u) = v.y;
    if (rem >= 12u) *(device uint*)(b.p + off + 8u) = v.z;
}
static inline void vm_st2_h(VBuf b, uint off, uint2 v) {
    if (vm_fits(b.size, off, 8u)) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st_h(b, off, v.x);
}
static inline void vm_st2_a8(VBuf b, uint off, uint2 v) {
    if (off < (b.size & ~7u)) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    if ((b.size & 4u) != 0u && off < b.size) *(device uint*)(b.p + off) = v.x;
}
static inline uint4 vm_ld4_nw(VBuf b, uint off) {
    if (b.full) return uint4(*(device const packed_uint4*)(b.p + off));
    return vm_ld4_h(b, off);
}
static inline uint2 vm_ld2_nw(VBuf b, uint off) {
    if (b.full) return uint2(*(device const packed_uint2*)(b.p + off));
    return vm_ld2_h(b, off);
}
static inline void vm_st4_nw(VBuf b, uint off, uint4 v) {
    if (b.full) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    vm_st4_h(b, off, v);
}
static inline void vm_st2_nw(VBuf b, uint off, uint2 v) {
    if (b.full) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st2_h(b, off, v);
}
static inline uint4 vm_ld4_r(VBuf b, uint off) {
    if (b.full) {
        if (off <= 0xfffffff0u) return uint4(*(device const packed_uint4*)(b.p + off));
        return uint4(off <= 0xfffffffcu ? *(device const uint*)(b.p + off) : 0u,
                     off <= 0xfffffff8u ? *(device const uint*)(b.p + off + 4u) : 0u,
                     off <= 0xfffffff4u ? *(device const uint*)(b.p + off + 8u) : 0u,
                     0u);
    }
    return vm_ld4_h(b, off);
}
static inline uint2 vm_ld2_r(VBuf b, uint off) {
    if (b.full) {
        if (off <= 0xfffffff8u) return uint2(*(device const packed_uint2*)(b.p + off));
        return uint2(off <= 0xfffffffcu ? *(device const uint*)(b.p + off) : 0u, 0u);
    }
    return vm_ld2_h(b, off);
}
static inline void vm_st4_r(VBuf b, uint off, uint4 v) {
    if (b.full) {
        if (off <= 0xfffffff0u) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
        if (off <= 0xfffffffcu) *(device uint*)(b.p + off) = v.x;
        if (off <= 0xfffffff8u) *(device uint*)(b.p + off + 4u) = v.y;
        if (off <= 0xfffffff4u) *(device uint*)(b.p + off + 8u) = v.z;
        return;
    }
    vm_st4_h(b, off, v);
}
static inline void vm_st2_r(VBuf b, uint off, uint2 v) {
    if (b.full) {
        if (off <= 0xfffffff8u) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
        if (off <= 0xfffffffcu) *(device uint*)(b.p + off) = v.x;
        return;
    }
    vm_st2_h(b, off, v);
}
static inline uint4 vm_ld4_w(VBuf b, uint off) {
    if (vm_fits(b.size, off, 16u)) return uint4(*(device const packed_uint4*)(b.p + off));
    return uint4(vm_ld_h(b, off), vm_ld_h(b, off + 4u), vm_ld_h(b, off + 8u), vm_ld_h(b, off + 12u));
}
static inline uint3 vm_ld3_w(VBuf b, uint off) {
    if (vm_fits(b.size, off, 12u)) return uint3(uint2(*(device const packed_uint2*)(b.p + off)), *(device const uint*)(b.p + off + 8u));
    return uint3(vm_ld_h(b, off), vm_ld_h(b, off + 4u), vm_ld_h(b, off + 8u));
}
static inline uint2 vm_ld2_w(VBuf b, uint off) {
    if (vm_fits(b.size, off, 8u)) return uint2(*(device const packed_uint2*)(b.p + off));
    return uint2(vm_ld_h(b, off), vm_ld_h(b, off + 4u));
}
"#
    };
}

macro_rules! v3_crow_u32_ptr {
    () => {
        r#"constant uint4 vm_row_zero = uint4(0u);
static inline uint4 vm_crow(VCBuf b, uint off) {
    uint lim = b.full ? 0xfffffff1u : (b.size & ~15u);
    return uint4(*(constant packed_uint4*)(off < lim ? b.p + off : (constant uchar*)&vm_row_zero));
}
"#
    };
}

macro_rules! v3_crow_u32_uniform {
    () => {
        r#"static inline uint4 vm_crow(VCBuf b, uint off) {
    uint lim = b.full ? 0xfffffff1u : (b.size & ~15u);
    return off < lim ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);
}
"#
    };
}

const BUFFERS_WIDE_PTR: &str = concat!(v3_views_wide!(), v3_crow_wide_ptr!());
const BUFFERS_WIDE_UNIFORM: &str = concat!(v3_views_wide!(), v3_crow_wide_uniform!());
const BUFFERS_U32_PTR: &str = concat!(v3_views_u32!(), v3_crow_u32_ptr!());
const BUFFERS_U32_UNIFORM: &str = concat!(v3_views_u32!(), v3_crow_u32_uniform!());

const V3_VEC3_WIDE: &str = r#"// Bounds v3 + AGX Rank #6 (Wide): 3-dword vector helpers.
static inline uint3 vm_ld3_h(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 12ul)) return uint3(*(device const packed_uint3*)(b.p + off));
    if (!vm_in(b.size, off)) return uint3(0u);
    ulong rem = b.size - off;
    device const uchar* q = b.p + off;
    bool y = rem >= 8ul;
    uint ly = *(device const uint*)(y ? q + 4ul : q);
    return uint3(*(device const uint*)q, y ? ly : 0u, 0u);
}
static inline void vm_st3_h(VBuf b, ulong off, uint3 v) {
    if (vm_fits(b.size, off, 12ul)) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    if (!vm_in(b.size, off)) return;
    ulong rem = b.size - off;
    *(device uint*)(b.p + off) = v.x;
    if (rem >= 8ul) *(device uint*)(b.p + off + 4ul) = v.y;
}
static inline uint3 vm_ld3_nw(VBuf b, ulong off) {
    if (b.size == ~0ul) return uint3(*(device const packed_uint3*)(b.p + off));
    return vm_ld3_h(b, off);
}
static inline void vm_st3_nw(VBuf b, ulong off, uint3 v) {
    if (b.size == ~0ul) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    vm_st3_h(b, off, v);
}
static inline uint3 vm_ld3_r(VBuf b, ulong off) { return vm_ld3_h(b, off); }
static inline void vm_st3_r(VBuf b, ulong off, uint3 v) { vm_st3_h(b, off, v); }
"#;

const V3_VEC3_U32: &str = r#"// Bounds v3 + AGX Rank #6 (U32): 3-dword vector helpers.
static inline uint3 vm_ld3_h(VBuf b, uint off) {
    if (vm_fits(b.size, off, 12u)) return uint3(*(device const packed_uint3*)(b.p + off));
    if (!vm_in(b.size, off)) return uint3(0u);
    uint rem = b.size - off;
    device const uchar* q = b.p + off;
    bool y = rem >= 8u;
    uint ly = *(device const uint*)(y ? q + 4u : q);
    return uint3(*(device const uint*)q, y ? ly : 0u, 0u);
}
static inline void vm_st3_h(VBuf b, uint off, uint3 v) {
    if (vm_fits(b.size, off, 12u)) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    if (!vm_in(b.size, off)) return;
    uint rem = b.size - off;
    *(device uint*)(b.p + off) = v.x;
    if (rem >= 8u) *(device uint*)(b.p + off + 4u) = v.y;
}
static inline uint3 vm_ld3_nw(VBuf b, uint off) {
    if (b.full) return uint3(*(device const packed_uint3*)(b.p + off));
    return vm_ld3_h(b, off);
}
static inline void vm_st3_nw(VBuf b, uint off, uint3 v) {
    if (b.full) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    vm_st3_h(b, off, v);
}
static inline uint3 vm_ld3_r(VBuf b, uint off) {
    if (b.full) {
        if (off <= 0xfffffff4u) return uint3(*(device const packed_uint3*)(b.p + off));
        return uint3(off <= 0xfffffffcu ? *(device const uint*)(b.p + off) : 0u,
                     off <= 0xfffffff8u ? *(device const uint*)(b.p + off + 4u) : 0u,
                     0u);
    }
    return vm_ld3_h(b, off);
}
static inline void vm_st3_r(VBuf b, uint off, uint3 v) {
    if (b.full) {
        if (off <= 0xfffffff4u) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
        if (off <= 0xfffffffcu) *(device uint*)(b.p + off) = v.x;
        if (off <= 0xfffffff8u) *(device uint*)(b.p + off + 4u) = v.y;
        return;
    }
    vm_st3_h(b, off, v);
}
"#;

const V3_ATOMIC_WIDE: &str = r#"// Bounds v3 + AGX Rank #10 (Wide): SIMD-coalesced uniform-address buffer atomic_fetch_add.
static inline uint vm_atomic_add(VBuf b, ulong off, uint val, bool buf_u) {
    bool in_bounds = vm_in(b.size, off);
    uint lo = uint(off), hi = uint(off >> 32);
    if (buf_u && simd_all(lo == simd_broadcast_first(lo) && hi == simd_broadcast_first(hi))) {
        if (!in_bounds) return 0u;
        uint tot = simd_sum(val);
        uint pre = simd_prefix_exclusive_sum(val);
        uint base = 0u;
        if (simd_is_first()) {
            base = atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), tot, memory_order_relaxed);
        }
        return simd_broadcast_first(base) + pre;
    }
    return in_bounds ? atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), val, memory_order_relaxed) : 0u;
}
"#;

const V3_ATOMIC_U32: &str = r#"// Bounds v3 + AGX Rank #10 (U32): SIMD-coalesced uniform-address buffer atomic_fetch_add.
static inline uint vm_atomic_add(VBuf b, uint off, uint val, bool buf_u) {
    bool in_bounds = b.full ? (off <= 0xfffffffcu) : vm_in(b.size, off);
    if (buf_u && simd_all(off == simd_broadcast_first(off))) {
        if (!in_bounds) return 0u;
        uint tot = simd_sum(val);
        uint pre = simd_prefix_exclusive_sum(val);
        uint base = 0u;
        if (simd_is_first()) {
            base = atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), tot, memory_order_relaxed);
        }
        return simd_broadcast_first(base) + pre;
    }
    return in_bounds ? atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), val, memory_order_relaxed) : 0u;
}
"#;

/// The bounds-v3 buffer prelude for `(addr, agx_uniform)`.
pub(super) fn buffers(addr: Addr, agx_uniform: bool) -> &'static str {
    match (addr, agx_uniform) {
        (Addr::Wide, false) => BUFFERS_WIDE_PTR,
        (Addr::Wide, true) => BUFFERS_WIDE_UNIFORM,
        (Addr::U32, false) => BUFFERS_U32_PTR,
        (Addr::U32, true) => BUFFERS_U32_UNIFORM,
    }
}

/// Optional `vm_ld3`/`vm_st3` (`_h`, `_nw`, `_r`) helpers for `bounds_v3` when
/// `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` enables 3-element raw loads/stores (`n == 3`).
pub(super) fn vec3_helpers(addr: Addr, opt: super::AgxVecBallotOpt) -> &'static str {
    if !opt.vec_on() {
        return "";
    }
    match addr {
        Addr::Wide => V3_VEC3_WIDE,
        Addr::U32 => V3_VEC3_U32,
    }
}

/// Optional `vm_atomic_add` helper for `bounds_v3` (without `vm_bin`) when
/// `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` enables uniform-address buffer atomic coalescing.
pub(super) fn atomic_helpers(addr: Addr, opt: super::AgxVecBallotOpt) -> &'static str {
    if !opt.atomic_on() {
        return "";
    }
    match addr {
        Addr::Wide => V3_ATOMIC_WIDE,
        Addr::U32 => V3_ATOMIC_U32,
    }
}

// ---- Lever 2B: KnownBits abstract domain ----

/// Sound per-bit knowledge for a 32-bit unsigned value (`zeros & ones == 0`).
/// Bit `i` set in `zeros` guarantees `(val >> i) & 1 == 0`; bit `i` set in `ones` guarantees `1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct KnownBits {
    pub zeros: u32,
    pub ones: u32,
}

impl KnownBits {
    pub const UNKNOWN: Self = Self { zeros: 0, ones: 0 };

    #[inline]
    pub const fn constant(c: u32) -> Self {
        Self { zeros: !c, ones: c }
    }

    #[inline]
    pub const fn low_zeros(self) -> u32 {
        self.zeros.trailing_ones()
    }

    #[inline]
    pub const fn max_u32(self) -> u32 {
        !self.zeros
    }

    /// Mask of the lowest `k` bits (`0` for `k == 0`, `u32::MAX` for `k >= 32`).
    #[inline]
    pub const fn low_mask(k: u32) -> u32 {
        if k == 0 {
            0
        } else if k >= 32 {
            u32::MAX
        } else {
            (1u32 << k) - 1
        }
    }

    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            zeros: self.zeros & other.zeros,
            ones: self.ones & other.ones,
        }
    }

    /// Whether `self` and `other` have no bit position that could be 1 in both.
    #[inline]
    pub const fn disjoint(self, other: Self) -> bool {
        ((!self.zeros) & (!other.zeros)) == 0
    }
}

/// Computes sound `KnownBits` for `v` (bounded recursion with cycle guard for phis).
pub(super) fn known_bits(m: &Module, v: V, depth: u8) -> KnownBits {
    let mut visiting = FxHashSet::default();
    known_bits_rec(m, v, depth, &mut visiting)
}

fn known_bits_rec(m: &Module, v: V, depth: u8, visiting: &mut FxHashSet<u32>) -> KnownBits {
    if let Some(c) = m.int_value(v) {
        return KnownBits::constant(c as u32);
    }
    if depth == 0 {
        return KnownBits::UNKNOWN;
    }
    let V::Inst(i) = v else {
        return KnownBits::UNKNOWN;
    };
    if !visiting.insert(i) {
        return KnownBits::UNKNOWN;
    }
    let (_, op) = m.view_inst(i);
    let res = match op {
        OpView::Bin(Bin::And, a, b) => {
            let ka = known_bits_rec(m, a, depth - 1, visiting);
            let kb = known_bits_rec(m, b, depth - 1, visiting);
            KnownBits {
                zeros: ka.zeros | kb.zeros,
                ones: ka.ones & kb.ones,
            }
        }
        OpView::Bin(Bin::Or, a, b) => {
            let ka = known_bits_rec(m, a, depth - 1, visiting);
            let kb = known_bits_rec(m, b, depth - 1, visiting);
            KnownBits {
                zeros: ka.zeros & kb.zeros,
                ones: ka.ones | kb.ones,
            }
        }
        OpView::Bin(Bin::Xor, a, b) => {
            let ka = known_bits_rec(m, a, depth - 1, visiting);
            let kb = known_bits_rec(m, b, depth - 1, visiting);
            KnownBits {
                zeros: (ka.zeros & kb.zeros) | (ka.ones & kb.ones),
                ones: (ka.zeros & kb.ones) | (ka.ones & kb.zeros),
            }
        }
        OpView::Bin(Bin::Shl, a, b) => {
            if let Some(k) = m.int_value(b)
                && (1..32).contains(&k)
            {
                let k = k as u32;
                let ka = known_bits_rec(m, a, depth - 1, visiting);
                KnownBits {
                    zeros: (ka.zeros << k) | KnownBits::low_mask(k),
                    ones: ka.ones << k,
                }
            } else {
                KnownBits::UNKNOWN
            }
        }
        OpView::Bin(Bin::LShr, a, b) => {
            if let Some(k) = m.int_value(b)
                && (1..32).contains(&k)
            {
                let k = k as u32;
                let ka = known_bits_rec(m, a, depth - 1, visiting);
                let hi_zeros = !KnownBits::low_mask(32 - k);
                KnownBits {
                    zeros: (ka.zeros >> k) | hi_zeros,
                    ones: ka.ones >> k,
                }
            } else {
                KnownBits::UNKNOWN
            }
        }
        OpView::Bin(Bin::Add, a, b) => {
            let ka = known_bits_rec(m, a, depth - 1, visiting);
            let kb = known_bits_rec(m, b, depth - 1, visiting);
            if ka.disjoint(kb) {
                // Disjoint possible-1 bits: `a + b == a | b` with zero carry anywhere.
                KnownBits {
                    zeros: ka.zeros & kb.zeros,
                    ones: ka.ones | kb.ones,
                }
            } else if let Some(c) = m.int_value(b).map(|x| x as u32) {
                // If `a` has `k` trailing zero bits, low `k` bits of `a + c` equal `c`'s low `k` bits.
                let k = ka.low_zeros();
                let mask = KnownBits::low_mask(k);
                KnownBits {
                    zeros: (!c) & mask,
                    ones: c & mask,
                }
            } else if let Some(c) = m.int_value(a).map(|x| x as u32) {
                let k = kb.low_zeros();
                let mask = KnownBits::low_mask(k);
                KnownBits {
                    zeros: (!c) & mask,
                    ones: c & mask,
                }
            } else {
                let lz = ka.low_zeros().min(kb.low_zeros());
                KnownBits {
                    zeros: KnownBits::low_mask(lz),
                    ones: 0,
                }
            }
        }
        OpView::Bin(Bin::Sub, a, b) => {
            let ka = known_bits_rec(m, a, depth - 1, visiting);
            let kb = known_bits_rec(m, b, depth - 1, visiting);
            let lz = ka.low_zeros().min(kb.low_zeros());
            KnownBits {
                zeros: KnownBits::low_mask(lz),
                ones: 0,
            }
        }
        OpView::Bin(Bin::Mul, a, b) => {
            let ka = known_bits_rec(m, a, depth - 1, visiting);
            let kb = known_bits_rec(m, b, depth - 1, visiting);
            let lz = (ka.low_zeros() + kb.low_zeros()).min(32);
            KnownBits {
                zeros: KnownBits::low_mask(lz),
                ones: 0,
            }
        }
        OpView::Cast(Cast::ZExt, a) => match m.view_ty(m.view_type_of(a)) {
            TyView::Int(1) => KnownBits { zeros: !1u32, ones: 0 },
            TyView::Int(8) => KnownBits { zeros: !0xffu32, ones: 0 },
            TyView::Int(16) => KnownBits { zeros: !0xffffu32, ones: 0 },
            _ => known_bits_rec(m, a, depth - 1, visiting),
        },
        OpView::Select(_, a, b) => {
            let ka = known_bits_rec(m, a, depth - 1, visiting);
            let kb = known_bits_rec(m, b, depth - 1, visiting);
            ka.intersect(kb)
        }
        OpView::Phi(inc) if !inc.is_empty() => {
            // Handle simple loop induction phis `phi = (init, phi + step)` / `(init, phi | step)`
            // preserving trailing zero alignment, and general acyclic phis via bit intersection.
            let mut acc_lz: Option<u32> = None;
            let mut exact_all = true;
            let mut acc_kb: Option<KnownBits> = None;
            for &(v_in, _) in inc {
                if v_in == V::Inst(i) {
                    continue;
                }
                // Check self-referential additive step `Add(i, step)` / `Sub(i, step)` / `Or(i, step)`.
                if let V::Inst(si) = v_in
                    && let OpView::Bin(Bin::Add | Bin::Sub | Bin::Or, x, y) = m.view_inst(si).1
                    && (x == V::Inst(i) || y == V::Inst(i))
                {
                    let step = if x == V::Inst(i) { y } else { x };
                    let ks = known_bits_rec(m, step, depth - 1, visiting);
                    let lz = ks.low_zeros();
                    acc_lz = Some(acc_lz.map_or(lz, |a| a.min(lz)));
                    exact_all = false;
                    continue;
                }
                let kv = known_bits_rec(m, v_in, depth - 1, visiting);
                let lz = kv.low_zeros();
                acc_lz = Some(acc_lz.map_or(lz, |a| a.min(lz)));
                acc_kb = Some(acc_kb.map_or(kv, |a| a.intersect(kv)));
            }
            if exact_all {
                acc_kb.unwrap_or(KnownBits::UNKNOWN)
            } else {
                KnownBits {
                    zeros: KnownBits::low_mask(acc_lz.unwrap_or(0)),
                    ones: 0,
                }
            }
        }
        OpView::Call(name, args) if name.starts_with("dx.op.") => {
            match args.first().and_then(|&c| m.int_value(c)) {
                Some(40) if args.len() >= 3 => {
                    // dx.op.binary UMin (40): high zero bits of `min(a, b)` include the max of both
                    // leading-zero counts.
                    let ka = known_bits_rec(m, args[1], depth - 1, visiting);
                    let kb = known_bits_rec(m, args[2], depth - 1, visiting);
                    let hi = ka.max_u32().min(kb.max_u32());
                    let lz_hi = hi.leading_zeros();
                    let hi_zeros = if lz_hi == 0 {
                        0
                    } else if lz_hi >= 32 {
                        u32::MAX
                    } else {
                        !((1u32 << (32 - lz_hi)) - 1)
                    };
                    KnownBits { zeros: hi_zeros, ones: 0 }
                }
                Some(52) if args.len() >= 4 => {
                    // dx.op.tertiary Ubfe (52): `ubfe(width, offset, val)` zero-extends to at most `w` bits.
                    // (Opcode 51 is `Ibfe`, which sign-extends and can produce 0xffff_ffff!)
                    if let Some(w) = m.int_value(args[1]) {
                        let w = (w as u32) & 31;
                        KnownBits {
                            zeros: !KnownBits::low_mask(w),
                            ones: 0,
                        }
                    } else {
                        KnownBits::UNKNOWN
                    }
                }
                _ => KnownBits::UNKNOWN,
            }
        }
        _ => KnownBits::UNKNOWN,
    };
    visiting.remove(&i);
    res
}

/// Sound upper bound on a `u32` mask covering `0..=x`: `(1 << ceil_log2(x + 1)) - 1`.
#[inline]
fn next_mask(x: u32) -> u32 {
    if x == 0 {
        0
    } else {
        u32::MAX >> x.leading_zeros()
    }
}

/// A dominating unsigned upper-bound fact: in blocks dominated by `guard_bb`, `inst <= max_val`.
#[derive(Debug, Clone, Copy)]
pub(super) struct DomBound {
    pub guard_bb: usize,
    pub inst: u32,
    pub max_val: u32,
}

/// A dominating size-scaled index guard: in blocks dominated by `guard_bb`,
/// `idx_inst < (handle.size / stride)` (so `idx_inst * stride + delta + width <= handle.size`
/// with zero 32-bit overflow whenever `delta + width <= stride`).
#[derive(Debug, Clone, Copy)]
pub(super) struct ScaledGuardFact {
    pub guard_bb: usize,
    pub handle: HeapKey,
    pub idx_inst: u32,
    pub stride: u32,
}

/// A generalized collapsed `vec_raw_load` diamond (`n ∈ 2..=8` dwords, constant OR proven
/// 4B-aligned non-wrapping variable offset).
#[derive(Debug, Clone)]
pub(super) struct CollapsedDiamondV3 {
    pub join_bb: usize,
    pub handle_v: V,
    pub at_v: V,
    /// Number of dwords (`2..=8`).
    pub count: u32,
    /// Proven trailing-zero alignment of `at_v` (`>= 2`).
    pub low_zeros: u32,
    /// True when a dominating guard already covers `[at_v, at_v + 4 * count)`.
    pub unchecked: bool,
    /// True when `at_v + 4 * (count - 1)` is not proven free of 32-bit unsigned wrap; uses
    /// wrap-preserving `vm_ld{4,3,2}_w` helpers matching the slow path bit-for-bit.
    pub may_wrap: bool,
    /// Live phis of `join_bb`: `(phi_inst, lane_index, phi_ty)`.
    pub phis: Vec<(u32, u32, Ty)>,
}

/// How a loop-hoisted preheader guard checks its range.
#[derive(Debug, Clone)]
pub(super) enum LoopGuardKind {
    /// Loop-invariant `(handle, base)` covering `[base, base + max_end)`.
    Invariant {
        base: BaseKey,
        max_end: u32,
    },
    /// Affine induction variable `iv` bounded by loop-invariant `bound_v`:
    /// accesses `base + iv * stride + delta` with `delta + width <= max_end`.
    Affine {
        base: BaseKey,
        init_v: V,
        bound_v: V,
        /// `true` for `iv <= bound_v`, `false` for `iv < bound_v`.
        inclusive: bool,
        /// `true` if the bound check is at the loop latch (so preheader must also check `init <=/< bound`).
        latch_guarded: bool,
        stride: u32,
        max_end: u32,
    },
}

/// One preheader bounds check hoisted before `while (true)` of loop header `header_bb`.
#[derive(Debug, Clone)]
pub(super) struct LoopHoist {
    pub id: usize,
    pub handle_v: V,
    pub handle: HeapKey,
    pub kind: LoopGuardKind,
}

/// Precomputed bounds-v3 analysis for a module.
#[derive(Debug, Default)]
pub(super) struct AnalysisV3 {
    /// Dominating unsigned upper bounds (`x <= C`).
    pub dom_bounds: Vec<DomBound>,
    /// Dominating size-scaled index guards (`idx < size / stride`).
    pub scaled_guards: Vec<ScaledGuardFact>,
    /// Additional dominated raw bounds guards (including disjoint-OR offsets).
    pub guards: Vec<GuardFact>,
    /// Collapsed VRL diamonds (`n ∈ 2..=8`, const & aligned non-wrapping var), keyed by `head_bb`.
    pub diamonds: FxHashMap<usize, CollapsedDiamondV3>,
    /// Blocks skipped because they belong to a collapsed diamond.
    pub skipped_blocks: FxHashSet<usize>,
    /// Dead instructions skipped because their diamond collapsed.
    pub dead_insts: FxHashSet<u32>,
    /// Same-BB coalesced runs (with disjoint-OR decomposition & pure math intrinsics allowed).
    pub runs: FxHashMap<usize, Vec<CoalesceRun>>,
    /// Instructions whose `def_site_locals` must be disabled.
    pub non_local_insts: FxHashSet<u32>,
    /// Pressure-safe descriptor cache allowlist (inherited from `bounds_v2`).
    pub cache_allowed: FxHashSet<u32>,
    /// Preheader range hoists keyed by loop header block ID.
    pub loop_hoists: FxHashMap<usize, Vec<LoopHoist>>,
    /// Map from covered raw buffer op instruction ID -> `(header_bb, hoist_id)`.
    pub hoisted_op: FxHashMap<u32, (usize, usize)>,
}

/// Maximum `max_end` for variable-base coalesced runs and loop hoists.
const MAX_COALESCE_SPAN: u64 = 4096;
/// Maximum instruction span of a coalesced run.
const MAX_RUN_LEN: usize = 64;
/// Maximum hoisted preheader guards per loop (keeps register pressure bounded).
const MAX_HOISTS_PER_LOOP: usize = 8;

impl AnalysisV3 {
    pub(super) fn build(
        m: &Module,
        shape: &Shape,
        live: &[bool],
        is_fragment: bool,
        in_machine: bool,
    ) -> Self {
        let mut a = Self::default();
        let n_blocks = m.view_block_count();
        let mut pred_count = vec![0usize; n_blocks];
        for &b in &shape.order {
            for s in successors(m.view_term(b)) {
                pred_count[s] += 1;
            }
        }

        let mut def_block: FxHashMap<u32, usize> = FxHashMap::default();
        for &b in &shape.order {
            for &p in m.view_phis(b) {
                def_block.insert(p, b);
            }
            for &i in m.view_body(b) {
                def_block.insert(i, b);
            }
        }

        // Reuse `bounds_v2`'s pressure-safe descriptor cache selection directly.
        let bv2_base = super::bounds_v2::Analysis::build(m, shape, live, is_fragment);
        a.cache_allowed = bv2_base.cache_allowed;

        // Pass 1: collect dominating unsigned upper bounds (`x < C`, `x <= C`) and size-scaled
        // index guards (`idx < size >> s` or `idx < size / stride`).
        for &head in &shape.order {
            let Some(Term::CondBr(cond, true_bb, false_bb)) = m.view_term(head) else {
                continue;
            };
            if true_bb == false_bb {
                continue;
            }
            let true_demote_hazard =
                is_fragment && super::ops::is_demoting_discard_block(m, shape, false_bb);
            let false_demote_hazard =
                is_fragment && super::ops::is_demoting_discard_block(m, shape, true_bb);

            if pred_count[true_bb] == 1 && !true_demote_hazard {
                collect_dom_facts(m, cond, true_bb, true, &mut a.dom_bounds, &mut a.scaled_guards);
            }
            if pred_count[false_bb] == 1 && !false_demote_hazard {
                collect_dom_facts(m, cond, false_bb, false, &mut a.dom_bounds, &mut a.scaled_guards);
            }
        }

        // Count instruction uses across reached blocks for safe dead-code elimination on
        // collapsed diamonds.
        let mut uses: FxHashMap<u32, u32> = FxHashMap::default();
        for &b in &shape.order {
            for &p in m.view_phis(b) {
                if !live[p as usize] {
                    continue;
                }
                if let OpView::Phi(inc) = m.view_inst(p).1 {
                    for &(v, _) in inc {
                        if let V::Inst(k) = v {
                            *uses.entry(k).or_default() += 1;
                        }
                    }
                }
            }
            for &i in m.view_body(b) {
                visit_inst_uses(m, i, |k| *uses.entry(k).or_default() += 1);
            }
            if let Some(Term::CondBr(V::Inst(k), _, _)) = m.view_term(b) {
                *uses.entry(k).or_default() += 1;
            }
        }

        // Pass 2: discover dominated raw bounds guards AND generalized VRL diamonds (`n ∈ 2..=8`,
        // both constant and proven 4B-aligned non-wrapping variable offsets).
        let mut vrl_slow_blocks: FxHashSet<usize> = FxHashSet::default();
        for &head in &shape.order {
            let Some(Term::CondBr(cond, true_bb, false_bb)) = m.view_term(head) else {
                continue;
            };
            if true_bb == false_bb || pred_count[true_bb] != 1 {
                continue;
            }
            let Some(parsed) = parse_guard_cond_v3(m, cond) else {
                continue;
            };

            let n_dwords = parsed.span / 4;
            let collapsible_span = parsed.span.is_multiple_of(4) && (2..=8).contains(&n_dwords);
            let at_lz = known_bits(m, parsed.at_v, 6).low_zeros();
            let at_max = max_u32_in(m, shape, &a.dom_bounds, head, parsed.at_v, 6);
            let non_wrapping = (at_max as u64) + (4 * (n_dwords.saturating_sub(1)) as u64)
                <= u32::MAX as u64;

            let cond_exact = match parsed.base {
                BaseKey::Zero => parsed.exact_const_cond && (parsed.base_const & 3 == 0),
                BaseKey::Inst(_) => parsed.exact_var_cond && at_lz >= 2,
            };

            if collapsible_span
                && cond_exact
                && pred_count[false_bb] == 1
                && let Some(mut diamond) = try_collapse_diamond_v3(
                    m,
                    live,
                    &pred_count,
                    &uses,
                    true_bb,
                    false_bb,
                    parsed.handle,
                    parsed.handle_v,
                    parsed.at_v,
                    parsed.span,
                    at_lz,
                )
            {
                diamond.may_wrap = !non_wrapping;
                // If an enclosing guard already proves `[at_v, at_v + span)` in-bounds at `head`,
                // emit unchecked vector loads directly!
                if !diamond.may_wrap
                    && is_guarded_span(
                        m,
                        shape,
                        head,
                        parsed.handle,
                        parsed.at_v,
                        parsed.span,
                        &a.guards,
                        &a.scaled_guards,
                    )
                {
                    diamond.unchecked = true;
                }
                a.skipped_blocks.insert(true_bb);
                a.skipped_blocks.insert(false_bb);
                for &i in m.view_body(true_bb).iter().chain(m.view_body(false_bb)) {
                    a.dead_insts.insert(i);
                }
                mark_dead_cond_tree(m, cond, &mut uses, &mut a.dead_insts, head, &def_block);
                a.diamonds.insert(head, diamond);
                continue;
            }

            if pred_count[false_bb] == 1
                && matches!(
                    (m.view_term(true_bb), m.view_term(false_bb)),
                    (Some(Term::Br(j1)), Some(Term::Br(j2))) if j1 == j2
                )
            {
                vrl_slow_blocks.insert(false_bb);
            }

            if is_fragment && super::ops::is_demoting_discard_block(m, shape, false_bb) {
                continue;
            }

            a.guards.push(GuardFact {
                guard_bb: true_bb,
                handle: parsed.handle,
                base: parsed.base,
                base_const: parsed.base_const,
                span: parsed.span,
            });
        }

        // Pass 3: loop-invariant & affine-IV preheader range hoisting (structured mode only).
        if !in_machine {
            discover_loop_hoists(
                m,
                shape,
                &pred_count,
                &def_block,
                is_fragment,
                &a.skipped_blocks,
                &vrl_slow_blocks,
                &a.dead_insts,
                &a.diamonds,
                &a.guards,
                &a.scaled_guards,
                &mut a.loop_hoists,
                &mut a.hoisted_op,
            );
            // Any SSA value referenced in a loop preheader must not stay block-local in its
            // defining predecessor block.
            for hoists in a.loop_hoists.values() {
                for hoist in hoists {
                    if let HeapKey::Inst(idx) = hoist.handle {
                        a.non_local_insts.insert(idx);
                    }
                    match &hoist.kind {
                        LoopGuardKind::Invariant { base: BaseKey::Inst(bi), .. } => {
                            a.non_local_insts.insert(*bi);
                        }
                        LoopGuardKind::Affine { base, init_v, bound_v, .. } => {
                            if let BaseKey::Inst(bi) = base {
                                a.non_local_insts.insert(*bi);
                            }
                            if let V::Inst(k) = init_v {
                                a.non_local_insts.insert(*k);
                            }
                            if let V::Inst(k) = bound_v {
                                a.non_local_insts.insert(*k);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Pass 4: same-BB coalescing runs (with disjoint-OR decomposition and pure math ops).
        for &b in &shape.order {
            if a.skipped_blocks.contains(&b) || vrl_slow_blocks.contains(&b) {
                continue;
            }
            let body = m.view_body(b);
            let runs = find_coalesce_runs_v3(
                m,
                shape,
                b,
                body,
                &a.guards,
                &a.scaled_guards,
                &a.dead_insts,
                &a.hoisted_op,
                &def_block,
            );
            if !runs.is_empty() {
                for r in &runs {
                    if let BaseKey::Inst(bi) = r.base {
                        a.non_local_insts.insert(bi);
                    }
                    for &i in &body[r.start..=r.end] {
                        a.non_local_insts.insert(i);
                    }
                }
                a.runs.insert(b, runs);
            }
        }

        a
    }

    /// Sound upper bound on `v` at block `cur`, combining `KnownBits`, `bounds_v2::max_u32`,
    /// `UDiv`/`URem`/`Or`/`Ubfe`, and dominating `if (x < C)` / `if (x <= C)` guards.
    pub(super) fn max_u32(&self, m: &Module, shape: &Shape, cur: usize, v: V) -> u32 {
        max_u32_in(m, shape, &self.dom_bounds, cur, v, 6)
    }

    /// Whether a `rawBufferLoad` on raw heap buffer `handle` at `off_v` with `mask` in block `cur`
    /// is proven strictly in-bounds and non-wrapping by a dominating guard or scaled-index guard.
    pub(super) fn is_guarded_load(
        &self,
        m: &Module,
        shape: &Shape,
        cur: usize,
        handle: HeapKey,
        off_v: V,
        mask: i64,
    ) -> bool {
        let Some(width) = mask_span(mask) else {
            return false;
        };
        is_guarded_span(m, shape, cur, handle, off_v, width, &self.guards, &self.scaled_guards)
    }

    /// Whether `off_v` (for a raw buffer `h.kind == 11`) or `(index, stride, elem)` (for a
    /// structured buffer `h.kind == 12`) has at least `min_zeros` trailing zero bits (or is the
    /// `0xffffffffu` U32 overflow sentinel, which every aligned helper rejects safely).
    pub(super) fn offset_low_zeros(
        m: &Module,
        kind: u32,
        index: V,
        stride: u32,
        element: V,
    ) -> u32 {
        match kind {
            11 => known_bits(m, index, 6).low_zeros(),
            12 => {
                let iz = known_bits(m, index, 6).low_zeros();
                let sz = if stride == 0 { 32 } else { stride.trailing_zeros() };
                let ez = known_bits(m, element, 6).low_zeros();
                (iz + sz).min(32).min(ez)
            }
            _ => 0,
        }
    }

    /// Whether a structured buffer offset `index * stride + element` is provably non-overflowing
    /// in unsigned 32-bit arithmetic at block `cur`.
    pub(super) fn structured_no_overflow(
        &self,
        m: &Module,
        shape: &Shape,
        cur: usize,
        index: V,
        stride: u32,
        element: V,
    ) -> bool {
        self.offset_plus_no_overflow(m, shape, cur, 12, index, stride, element, 0)
    }

    /// Whether `offset(kind, index, stride, element) + k` is provably non-overflowing in
    /// unsigned 32-bit arithmetic at block `cur`:
    /// - Raw (`kind == 11`): `max(index) + k <= u32::MAX`
    /// - Structured (`kind == 12`): `max(index) * stride + max(element) + k <= u32::MAX`
    ///   (evaluated in saturating `u64` so `vm_off_mad` saturation to `0xffffffff` is ruled out).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn offset_plus_no_overflow(
        &self,
        m: &Module,
        shape: &Shape,
        cur: usize,
        kind: u32,
        index: V,
        stride: u32,
        element: V,
        k: u32,
    ) -> bool {
        match kind {
            11 => (self.max_u32(m, shape, cur, index) as u64) + (k as u64) <= u32::MAX as u64,
            12 => {
                let mi = self.max_u32(m, shape, cur, index) as u64;
                let me = if let V::Const(c) = element
                    && matches!(m.view_const(c).1, ConstView::Undef)
                {
                    0u64
                } else {
                    self.max_u32(m, shape, cur, element) as u64
                };
                mi.saturating_mul(stride as u64)
                    .saturating_add(me)
                    .saturating_add(k as u64)
                    <= u32::MAX as u64
            }
            _ => false,
        }
    }

    /// Whether raw buffer offset `off_v + delta` is provably non-wrapping for a `width`-byte
    /// access on an unbounded root view at block `cur`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn root_non_wrapping(
        &self,
        m: &Module,
        shape: &Shape,
        cur: usize,
        addr: Addr,
        off_v: V,
        delta: u32,
        width: u32,
    ) -> bool {
        match addr {
            Addr::Wide => true,
            Addr::U32 => {
                let max_off = self.max_u32(m, shape, cur, off_v) as u64;
                max_off + (delta as u64) + (width as u64) <= (u32::MAX as u64) + 1
            }
        }
    }
}

/// Computes a sound 32-bit unsigned upper bound for `v` at block `cur`.
pub(super) fn max_u32_in(
    m: &Module,
    shape: &Shape,
    dom_bounds: &[DomBound],
    cur: usize,
    v: V,
    depth: u8,
) -> u32 {
    if let Some(c) = m.int_value(v) {
        return c as u32;
    }
    let mut best = known_bits(m, v, depth).max_u32();
    if let V::Inst(i) = v {
        for db in dom_bounds {
            if db.inst == i && shape.dominates(db.guard_bb, cur) {
                best = best.min(db.max_val);
            }
        }
    }
    if depth == 0 {
        return best;
    }
    let V::Inst(i) = v else {
        return best;
    };
    let (_, op) = m.view_inst(i);
    let rec = match op {
        OpView::Bin(Bin::And, a, b) => {
            max_u32_in(m, shape, dom_bounds, cur, a, depth - 1)
                .min(max_u32_in(m, shape, dom_bounds, cur, b, depth - 1))
        }
        OpView::Bin(Bin::Or, a, b) => {
            let ma = max_u32_in(m, shape, dom_bounds, cur, a, depth - 1);
            let mb = max_u32_in(m, shape, dom_bounds, cur, b, depth - 1);
            let ka = known_bits(m, a, depth - 1);
            let kb = known_bits(m, b, depth - 1);
            if ka.disjoint(kb) {
                u32::try_from((ma as u64) + (mb as u64)).unwrap_or(u32::MAX)
            } else {
                next_mask(ma) | next_mask(mb)
            }
        }
        OpView::Bin(Bin::LShr, a, b) => {
            if let Some(k) = m.int_value(b)
                && (1..32).contains(&k)
            {
                max_u32_in(m, shape, dom_bounds, cur, a, depth - 1) >> (k as u32)
            } else {
                u32::MAX
            }
        }
        OpView::Bin(Bin::Shl, a, b) => {
            if let Some(k) = m.int_value(b)
                && (1..32).contains(&k)
            {
                let k = k as u32;
                let ma = max_u32_in(m, shape, dom_bounds, cur, a, depth - 1) as u64;
                let shifted = ma << k;
                if shifted <= u32::MAX as u64 {
                    shifted as u32
                } else {
                    u32::MAX << k
                }
            } else {
                u32::MAX
            }
        }
        OpView::Bin(Bin::Add, a, b) => {
            let sum = (max_u32_in(m, shape, dom_bounds, cur, a, depth - 1) as u64)
                + (max_u32_in(m, shape, dom_bounds, cur, b, depth - 1) as u64);
            u32::try_from(sum).unwrap_or(u32::MAX)
        }
        OpView::Bin(Bin::Mul, a, b) => {
            let prod = (max_u32_in(m, shape, dom_bounds, cur, a, depth - 1) as u64)
                * (max_u32_in(m, shape, dom_bounds, cur, b, depth - 1) as u64);
            u32::try_from(prod).unwrap_or(u32::MAX)
        }
        OpView::Bin(Bin::UDiv, a, b) => {
            if let Some(k) = m.int_value(b).map(|x| x as u32)
                && k > 0
            {
                max_u32_in(m, shape, dom_bounds, cur, a, depth - 1) / k
            } else {
                u32::MAX
            }
        }
        OpView::Bin(Bin::URem, a, b) => {
            if let Some(k) = m.int_value(b).map(|x| x as u32)
                && k > 0
            {
                max_u32_in(m, shape, dom_bounds, cur, a, depth - 1).min(k - 1)
            } else {
                u32::MAX
            }
        }
        OpView::Cast(Cast::ZExt, a) => match m.view_ty(m.view_type_of(a)) {
            TyView::Int(1) => 1,
            TyView::Int(8) => u8::MAX as u32,
            TyView::Int(16) => u16::MAX as u32,
            _ => max_u32_in(m, shape, dom_bounds, cur, a, depth - 1),
        },
        OpView::Select(_, a, b) => {
            max_u32_in(m, shape, dom_bounds, cur, a, depth - 1)
                .max(max_u32_in(m, shape, dom_bounds, cur, b, depth - 1))
        }
        OpView::Call(name, args) if name.starts_with("dx.op.") => {
            match args.first().and_then(|&c| m.int_value(c)) {
                Some(40) if args.len() >= 3 => {
                    max_u32_in(m, shape, dom_bounds, cur, args[1], depth - 1)
                        .min(max_u32_in(m, shape, dom_bounds, cur, args[2], depth - 1))
                }
                Some(52) if args.len() >= 4 => {
                    if let Some(w) = m.int_value(args[1]) {
                        KnownBits::low_mask((w as u32) & 31)
                    } else {
                        u32::MAX
                    }
                }
                _ => u32::MAX,
            }
        }
        _ => bv2_max_u32(m, v, depth.min(4)),
    };
    best.min(rec)
}

/// Decomposes a 32-bit byte offset `v` into `(BaseKey, delta)`, recognizing `Add(x, C)`,
/// disjoint `Or(x, C)` (where `(!kb(x).zeros) & C == 0`), and non-carrying `Add(Or(x, C1), C2)`.
pub(super) fn decompose_offset_v3(m: &Module, v: V) -> (BaseKey, u32) {
    if let Some(c) = m.int_value(v) {
        return (BaseKey::Zero, c as u32);
    }
    if let V::Inst(i) = v {
        match m.view_inst(i).1 {
            OpView::Bin(Bin::Add, x, y) => {
                if let Some(c) = m.int_value(y).map(|k| k as u32)
                    && let V::Inst(b) = x
                {
                    if let OpView::Bin(Bin::Or, ox, oy) = m.view_inst(b).1
                        && let Some((base_inst, c1)) = match_disjoint_or_const(m, ox, oy)
                    {
                        let lz = known_bits(m, V::Inst(base_inst), 6).low_zeros();
                        let limit = if lz >= 32 { u64::MAX } else { 1u64 << lz };
                        let sum = (c1 as u64) + (c as u64);
                        if sum < limit {
                            return (BaseKey::Inst(base_inst), sum as u32);
                        }
                    }
                    return (BaseKey::Inst(b), c);
                }
                if let Some(c) = m.int_value(x).map(|k| k as u32)
                    && let V::Inst(b) = y
                {
                    if let OpView::Bin(Bin::Or, ox, oy) = m.view_inst(b).1
                        && let Some((base_inst, c1)) = match_disjoint_or_const(m, ox, oy)
                    {
                        let lz = known_bits(m, V::Inst(base_inst), 6).low_zeros();
                        let limit = if lz >= 32 { u64::MAX } else { 1u64 << lz };
                        let sum = (c1 as u64) + (c as u64);
                        if sum < limit {
                            return (BaseKey::Inst(base_inst), sum as u32);
                        }
                    }
                    return (BaseKey::Inst(b), c);
                }
            }
            OpView::Bin(Bin::Or, x, y) => {
                if let Some((base_inst, c)) = match_disjoint_or_const(m, x, y) {
                    return (BaseKey::Inst(base_inst), c);
                }
            }
            _ => {}
        }
    }
    match v {
        V::Inst(i) => (BaseKey::Inst(i), 0),
        _ => (BaseKey::Zero, 0),
    }
}

/// Matches `Or(Inst(b), Const(c))` or `Or(Const(c), Inst(b))` when `b` and `c` have disjoint
/// possible-1 bits (`(!kb(b).zeros) & c == 0`), proving `b | c == b + c` with zero carry.
fn match_disjoint_or_const(m: &Module, x: V, y: V) -> Option<(u32, u32)> {
    let (b, c) = if let (V::Inst(b), Some(c)) = (x, m.int_value(y)) {
        (b, c as u32)
    } else if let (Some(c), V::Inst(b)) = (m.int_value(x), y) {
        (b, c as u32)
    } else {
        return None;
    };
    let kb = known_bits(m, V::Inst(b), 6);
    if ((!kb.zeros) & c) == 0 {
        Some((b, c))
    } else {
        None
    }
}

// ---- Dominating guard collection ----

fn collect_conjuncts(m: &Module, v: V, out: &mut Vec<V>, depth: u8) {
    if depth == 0 {
        out.push(v);
        return;
    }
    if let V::Inst(i) = v
        && let OpView::Bin(Bin::And, a, b) = m.view_inst(i).1
    {
        collect_conjuncts(m, a, out, depth - 1);
        collect_conjuncts(m, b, out, depth - 1);
        return;
    }
    out.push(v);
}

fn collect_disjuncts(m: &Module, v: V, out: &mut Vec<V>, depth: u8) {
    if depth == 0 {
        out.push(v);
        return;
    }
    if let V::Inst(i) = v
        && let OpView::Bin(Bin::Or, a, b) = m.view_inst(i).1
    {
        collect_disjuncts(m, a, out, depth - 1);
        collect_disjuncts(m, b, out, depth - 1);
        return;
    }
    out.push(v);
}

/// Matches `size = extractvalue(getDimensions(h, _), 0)` on a raw heap buffer `h`.
fn match_raw_size(m: &Module, v: V) -> Option<(HeapKey, V)> {
    let V::Inst(i) = v else { return None };
    let OpView::Extract(V::Inst(call_i), 0) = m.view_inst(i).1 else {
        return None;
    };
    let OpView::Call(name, args) = m.view_inst(call_i).1 else {
        return None;
    };
    if !name.starts_with("dx.op.") || args.first().and_then(|&c| m.int_value(c)) != Some(72) {
        return None;
    }
    let h_v = *args.get(1)?;
    let key = raw_heap_key(m, h_v)?;
    Some((key, h_v))
}

/// Matches `size >> s` (`stride = 1 << s`, `1 <= s < 32`) or `size / stride` (`stride > 0`) on a
/// raw heap buffer `h`.
fn match_scaled_size(m: &Module, v: V) -> Option<(HeapKey, u32)> {
    let V::Inst(i) = v else { return None };
    match m.view_inst(i).1 {
        OpView::Bin(Bin::LShr, a, b) => {
            let s = m.int_value(b)?;
            if !(1..32).contains(&s) {
                return None;
            }
            let (hk, _) = match_raw_size(m, a)?;
            Some((hk, 1u32 << (s as u32)))
        }
        OpView::Bin(Bin::UDiv, a, b) => {
            let stride = m.int_value(b).map(|x| x as u32)?;
            if stride == 0 {
                return None;
            }
            let (hk, _) = match_raw_size(m, a)?;
            Some((hk, stride))
        }
        _ => None,
    }
}

/// Records dominating integer upper-bound facts and size-scaled index guards on `guard_bb`.
fn collect_dom_facts(
    m: &Module,
    cond: V,
    guard_bb: usize,
    arm_is_true: bool,
    dom_bounds: &mut Vec<DomBound>,
    scaled_guards: &mut Vec<ScaledGuardFact>,
) {
    let mut terms = Vec::new();
    if arm_is_true {
        collect_conjuncts(m, cond, &mut terms, 4);
    } else {
        // When `!(a | b)` holds on the false arm, both `!a` and `!b` hold!
        collect_disjuncts(m, cond, &mut terms, 4);
    }
    for term in terms {
        let V::Inst(ci) = term else { continue };
        let OpView::Cmp(p, x, y) = m.view_inst(ci).1 else { continue };
        let eff_p = if arm_is_true {
            p
        } else {
            match p {
                pred::IULT => pred::IUGE,
                pred::IULE => pred::IUGT,
                pred::IUGT => pred::IULE,
                pred::IUGE => pred::IULT,
                _ => continue,
            }
        };
        // Constant upper bound: `x < C` / `x <= C` / `C > x` / `C >= x`.
        let const_bound = match eff_p {
            pred::IULT => m.int_value(y).and_then(|c| (c as u32).checked_sub(1)).map(|mv| (x, mv)),
            pred::IULE => m.int_value(y).map(|c| (x, c as u32)),
            pred::IUGT => m.int_value(x).and_then(|c| (c as u32).checked_sub(1)).map(|mv| (y, mv)),
            pred::IUGE => m.int_value(x).map(|c| (y, c as u32)),
            _ => None,
        };
        if let Some((V::Inst(inst), max_val)) = const_bound {
            dom_bounds.push(DomBound { guard_bb, inst, max_val });
        }
        // Scaled size guard: `idx < (size / stride)` (strict `<` only, so `idx + 1 <= size / stride`).
        let scaled = match eff_p {
            pred::IULT => match_scaled_size(m, y).map(|(hk, stride)| (x, hk, stride)),
            pred::IUGT => match_scaled_size(m, x).map(|(hk, stride)| (y, hk, stride)),
            _ => None,
        };
        if let Some((V::Inst(idx_inst), handle, stride)) = scaled {
            scaled_guards.push(ScaledGuardFact {
                guard_bb,
                handle,
                idx_inst,
                stride,
            });
        }
    }
}

/// Checks if `[base + delta, base + delta + width)` lies within `g`.
fn offset_in_guard(base: BaseKey, delta: u32, g: &GuardFact, width: u32) -> bool {
    if base != g.base {
        return false;
    }
    if delta < g.base_const {
        return false;
    }
    let rel = (delta - g.base_const) as u64;
    rel + (width as u64) <= (g.span as u64)
}

/// Checks if `off_v` matches `(idx * stride) + delta` or `(idx << s) + delta` for a dominating
/// `ScaledGuardFact` `idx < (size / stride)` with `delta + width <= stride`.
fn offset_in_scaled_guard(
    m: &Module,
    shape: &Shape,
    cur: usize,
    handle: HeapKey,
    off_v: V,
    width: u32,
    scaled_guards: &[ScaledGuardFact],
) -> bool {
    let (base, delta) = decompose_offset_v3(m, off_v);
    let BaseKey::Inst(bi) = base else {
        return false;
    };
    let (idx_v, stride) = match m.view_inst(bi).1 {
        OpView::Bin(Bin::Shl, a, b) => {
            let Some(s) = m.int_value(b) else { return false };
            if !(1..32).contains(&s) {
                return false;
            }
            (a, 1u32 << (s as u32))
        }
        OpView::Bin(Bin::Mul, a, b) => {
            if let Some(c) = m.int_value(b).map(|x| x as u32) {
                (a, c)
            } else if let Some(c) = m.int_value(a).map(|x| x as u32) {
                (b, c)
            } else {
                return false;
            }
        }
        _ => return false,
    };
    let V::Inst(idx_inst) = idx_v else { return false };
    let need = (delta as u64) + (width as u64);
    scaled_guards.iter().any(|sg| {
        sg.handle == handle
            && sg.idx_inst == idx_inst
            && sg.stride == stride
            && need <= (sg.stride as u64)
            && shape.dominates(sg.guard_bb, cur)
    })
}

#[allow(clippy::too_many_arguments)]
fn is_guarded_span(
    m: &Module,
    shape: &Shape,
    cur: usize,
    handle: HeapKey,
    off_v: V,
    width: u32,
    guards: &[GuardFact],
    scaled_guards: &[ScaledGuardFact],
) -> bool {
    let (base, delta) = decompose_offset_v3(m, off_v);
    if guards.iter().any(|g| {
        g.handle == handle
            && shape.dominates(g.guard_bb, cur)
            && offset_in_guard(base, delta, g, width)
    }) {
        return true;
    }
    offset_in_scaled_guard(m, shape, cur, handle, off_v, width, scaled_guards)
}

// ---- Generalized VRL diamond parsing & collapse (n ∈ 2..=8, const & aligned non-wrapping var) ----

struct ParsedGuardV3 {
    handle: HeapKey,
    handle_v: V,
    at_v: V,
    base: BaseKey,
    base_const: u32,
    span: u32,
    /// Exactly 2 conjuncts: `size >= span && at <= size - span`.
    exact_const_cond: bool,
    /// Exactly 3 conjuncts: `size >= span && at <= size - span && (at & 3) == 0`
    /// (or 2 conjuncts without the alignment test).
    exact_var_cond: bool,
}

fn is_align4_check(m: &Module, cond: V, at_v: V) -> bool {
    let V::Inst(ci) = cond else { return false };
    let OpView::Cmp(pred::EQ, x, y) = m.view_inst(ci).1 else {
        return false;
    };
    let masked = if m.int_value(y) == Some(0) {
        x
    } else if m.int_value(x) == Some(0) {
        y
    } else {
        return false;
    };
    let V::Inst(ai) = masked else { return false };
    let OpView::Bin(Bin::And, a, b) = m.view_inst(ai).1 else {
        return false;
    };
    (a == at_v && m.int_value(b) == Some(3)) || (b == at_v && m.int_value(a) == Some(3))
}

fn parse_guard_cond_v3(m: &Module, cond: V) -> Option<ParsedGuardV3> {
    let mut conjs = Vec::new();
    collect_conjuncts(m, cond, &mut conjs, 4);

    let mut room: Option<(usize, V, HeapKey, V, u32)> = None;
    for (idx, &c) in conjs.iter().enumerate() {
        let V::Inst(i) = c else { continue };
        let OpView::Cmp(p, x, y) = m.view_inst(i).1 else { continue };
        let candidate = match p {
            pred::IUGE => m.int_value(y).map(|s| (x, s as u32)),
            pred::IULE => m.int_value(x).map(|s| (y, s as u32)),
            _ => None,
        };
        if let Some((size_v, span)) = candidate
            && span > 0
            && let Some((hkey, hv)) = match_raw_size(m, size_v)
        {
            room = Some((idx, size_v, hkey, hv, span));
            break;
        }
    }
    let (room_idx, size_v, handle, handle_v, span) = room?;

    let mut inside: Option<(usize, V)> = None;
    for (idx, &c) in conjs.iter().enumerate() {
        if idx == room_idx {
            continue;
        }
        let V::Inst(i) = c else { continue };
        let OpView::Cmp(p, x, y) = m.view_inst(i).1 else { continue };
        let is_sub = |v: V| -> bool {
            let V::Inst(si) = v else { return false };
            matches!(m.view_inst(si).1, OpView::Bin(Bin::Sub, a, b)
                if a == size_v && m.int_value(b).map(|k| k as u32) == Some(span))
        };
        let at = match p {
            pred::IULE if is_sub(y) => Some(x),
            pred::IUGE if is_sub(x) => Some(y),
            _ => None,
        };
        if let Some(at_v) = at {
            inside = Some((idx, at_v));
            break;
        }
    }
    let (inside_idx, at_v) = inside?;
    let (base, base_const) = decompose_offset_v3(m, at_v);
    let exact_const_cond = conjs.len() == 2 && room_idx != inside_idx;
    let exact_var_cond = exact_const_cond
        || (conjs.len() == 3
            && conjs.iter().enumerate().any(|(idx, &c)| {
                idx != room_idx && idx != inside_idx && is_align4_check(m, c, at_v)
            }));
    Some(ParsedGuardV3 {
        handle,
        handle_v,
        at_v,
        base,
        base_const,
        span,
        exact_const_cond,
        exact_var_cond,
    })
}

/// Resolves an offset `v` inside `fast_bb`/`slow_bb` relative to `at_v`, returning byte delta
/// `0..span` if `v == at_v` or `v == Add(at_v, delta)` (including constant-folded `at_v + delta`
/// when `at_v` is a constant).
fn match_rel_offset(m: &Module, v: V, at_v: V, block_adds: &FxHashMap<u32, u32>) -> Option<u32> {
    if v == at_v {
        return Some(0);
    }
    if let V::Inst(k) = v
        && let Some(&delta) = block_adds.get(&k)
    {
        return Some(delta);
    }
    if let (Some(at_c), Some(vc)) = (m.int_value(at_v), m.int_value(v)) {
        let at_c = at_c as u32;
        let vc = vc as u32;
        if vc >= at_c {
            return Some(vc - at_c);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn try_collapse_diamond_v3(
    m: &Module,
    live: &[bool],
    pred_count: &[usize],
    uses: &FxHashMap<u32, u32>,
    fast_bb: usize,
    slow_bb: usize,
    handle: HeapKey,
    handle_v: V,
    at_v: V,
    span: u32,
    low_zeros: u32,
) -> Option<CollapsedDiamondV3> {
    let Term::Br(join_fast) = m.view_term(fast_bb)? else {
        return None;
    };
    let Term::Br(join_slow) = m.view_term(slow_bb)? else {
        return None;
    };
    if join_fast != join_slow || pred_count[join_fast] != 2 {
        return None;
    }
    let join_bb = join_fast;
    let n = span / 4; // 2..=8

    // Validate `fast_bb`: wide `rawBufferLoad`s covering lanes within `0..n` at `at_v + 4*start`,
    // plus only `Bin::Add(at_v, c)`, `Extract`, `Cast(Bitcast)`, handle annotations.
    let mut fast_adds: FxHashMap<u32, u32> = FxHashMap::default();
    let mut fast_load_base: FxHashMap<u32, (u32, u32)> = FxHashMap::default(); // load_inst -> (start_lane, width_lanes)
    let mut fast_lane: FxHashMap<u32, u32> = FxHashMap::default();
    let mut fast_set: FxHashSet<u32> = FxHashSet::default();
    for &i in m.view_body(fast_bb) {
        fast_set.insert(i);
        match m.view_inst(i).1 {
            OpView::Call("dx.op.annotateHandle" | "dx.op.createHandleFromHeap", _) => {}
            OpView::Bin(Bin::Add, x, y) => {
                let delta = if x == at_v {
                    m.int_value(y).map(|c| c as u32)?
                } else if y == at_v {
                    m.int_value(x).map(|c| c as u32)?
                } else if let (Some(at_c), Some(a), Some(b)) =
                    (m.int_value(at_v), m.int_value(x), m.int_value(y))
                {
                    let sum = (a as u32).wrapping_add(b as u32);
                    sum.checked_sub(at_c as u32)?
                } else {
                    return None;
                };
                fast_adds.insert(i, delta);
            }
            OpView::Call(name, args)
                if name.starts_with("dx.op.")
                    && args.first().and_then(|&c| m.int_value(c)) == Some(139) =>
            {
                let h = raw_heap_key(m, *args.get(1)?)?;
                if h != handle {
                    return None;
                }
                let rel_bytes = match_rel_offset(m, *args.get(2)?, at_v, &fast_adds)?;
                if !rel_bytes.is_multiple_of(4) {
                    return None;
                }
                let start_lane = rel_bytes / 4;
                let mask = m.int_value(*args.get(4)?)?;
                let w_lanes = match mask {
                    0x1 => 1,
                    0x3 => 2,
                    0x7 => 3,
                    0xf => 4,
                    _ => return None,
                };
                if start_lane + w_lanes > n {
                    return None;
                }
                fast_load_base.insert(i, (start_lane, w_lanes));
            }
            OpView::Extract(V::Inst(src), lane) => {
                let &(start_lane, w_lanes) = fast_load_base.get(&src)?;
                if lane >= w_lanes {
                    return None;
                }
                fast_lane.insert(i, start_lane + lane);
            }
            OpView::Cast(Cast::Bitcast, V::Inst(src)) if fast_lane.contains_key(&src) => {
                fast_lane.insert(i, fast_lane[&src]);
            }
            _ => return None,
        }
    }
    if fast_load_base.is_empty() {
        return None;
    }

    // Validate `slow_bb`: scalar `rawBufferLoad`s (mask 1) at `at_v + 4*lane`, plus `Bin::Add`,
    // `Extract(_, 0)`, `Cast(Bitcast)`, handle annotations.
    let mut slow_adds: FxHashMap<u32, u32> = FxHashMap::default();
    let mut slow_loads: FxHashMap<u32, u32> = FxHashMap::default();
    let mut slow_lane: FxHashMap<u32, u32> = FxHashMap::default();
    let mut slow_set: FxHashSet<u32> = FxHashSet::default();
    for &i in m.view_body(slow_bb) {
        slow_set.insert(i);
        match m.view_inst(i).1 {
            OpView::Call("dx.op.annotateHandle" | "dx.op.createHandleFromHeap", _) => {}
            OpView::Bin(Bin::Add, x, y) => {
                let delta = if x == at_v {
                    m.int_value(y).map(|c| c as u32)?
                } else if y == at_v {
                    m.int_value(x).map(|c| c as u32)?
                } else if let (Some(at_c), Some(a), Some(b)) =
                    (m.int_value(at_v), m.int_value(x), m.int_value(y))
                {
                    let sum = (a as u32).wrapping_add(b as u32);
                    sum.checked_sub(at_c as u32)?
                } else {
                    return None;
                };
                slow_adds.insert(i, delta);
            }
            OpView::Call(name, args)
                if name.starts_with("dx.op.")
                    && args.first().and_then(|&c| m.int_value(c)) == Some(139) =>
            {
                let h = raw_heap_key(m, *args.get(1)?)?;
                if h != handle {
                    return None;
                }
                if m.int_value(*args.get(4)?) != Some(1) {
                    return None;
                }
                let rel_bytes = match_rel_offset(m, *args.get(2)?, at_v, &slow_adds)?;
                if !rel_bytes.is_multiple_of(4) {
                    return None;
                }
                let lane = rel_bytes / 4;
                if lane >= n {
                    return None;
                }
                slow_loads.insert(i, lane);
            }
            OpView::Extract(V::Inst(src), 0) if slow_loads.contains_key(&src) => {
                slow_lane.insert(i, slow_loads[&src]);
            }
            OpView::Cast(Cast::Bitcast, V::Inst(src)) if slow_lane.contains_key(&src) => {
                slow_lane.insert(i, slow_lane[&src]);
            }
            _ => return None,
        }
    }
    if slow_loads.is_empty() {
        return None;
    }

    // Match every live phi in `join_bb` lane-for-lane.
    let mut phi_uses: FxHashMap<u32, u32> = FxHashMap::default();
    let mut phis = Vec::new();
    for &p in m.view_phis(join_bb) {
        if !live[p as usize] {
            continue;
        }
        let (phi_ty, OpView::Phi(inc)) = m.view_inst(p) else {
            return None;
        };
        if inc.len() != 2 {
            return None;
        }
        let &(fv, _) = inc.iter().find(|&&(_, b)| b == fast_bb)?;
        let &(sv, _) = inc.iter().find(|&&(_, b)| b == slow_bb)?;
        let (V::Inst(fi), V::Inst(si)) = (fv, sv) else {
            return None;
        };
        let fl = *fast_lane.get(&fi)?;
        let sl = *slow_lane.get(&si)?;
        if fl != sl {
            return None;
        }
        if !matches!(m.view_ty(phi_ty), TyView::Int(32) | TyView::Float) {
            return None;
        }
        *phi_uses.entry(fi).or_default() += 1;
        *phi_uses.entry(si).or_default() += 1;
        phis.push((p, fl, phi_ty));
    }

    // Verify zero uses escape `fast_bb`/`slow_bb` except through `join_bb` phis.
    for (bb, set) in [(fast_bb, &fast_set), (slow_bb, &slow_set)] {
        let mut internal_uses: FxHashMap<u32, u32> = FxHashMap::default();
        for &i in m.view_body(bb) {
            visit_inst_uses(m, i, |k| {
                if set.contains(&k) {
                    *internal_uses.entry(k).or_default() += 1;
                }
            });
        }
        for &i in m.view_body(bb) {
            let total = uses.get(&i).copied().unwrap_or(0);
            let accounted = internal_uses.get(&i).copied().unwrap_or(0)
                + phi_uses.get(&i).copied().unwrap_or(0);
            if total != accounted {
                return None;
            }
        }
    }

    Some(CollapsedDiamondV3 {
        join_bb,
        handle_v,
        at_v,
        count: n,
        low_zeros,
        unchecked: false,
        may_wrap: false,
        phis,
    })
}

fn mark_dead_cond_tree(
    m: &Module,
    cond: V,
    uses: &mut FxHashMap<u32, u32>,
    dead: &mut FxHashSet<u32>,
    head: usize,
    def_block: &FxHashMap<u32, usize>,
) {
    let mut work = Vec::new();
    if let V::Inst(k) = cond
        && let Some(u) = uses.get_mut(&k)
    {
        *u = u.saturating_sub(1);
        if *u == 0 {
            work.push(k);
        }
    }
    while let Some(i) = work.pop() {
        if def_block.get(&i) != Some(&head) || dead.contains(&i) {
            continue;
        }
        let deletable = match m.view_inst(i).1 {
            OpView::Bin(..) | OpView::Cmp(..) | OpView::Extract(..) => true,
            OpView::Call(name, args)
                if name.starts_with("dx.op.")
                    && args.first().and_then(|&c| m.int_value(c)) == Some(72) =>
            {
                true
            }
            _ => false,
        };
        if !deletable {
            continue;
        }
        dead.insert(i);
        visit_inst_uses(m, i, |k| {
            if let Some(u) = uses.get_mut(&k) {
                *u = u.saturating_sub(1);
                if *u == 0 {
                    work.push(k);
                }
            }
        });
    }
}

fn visit_inst_uses(m: &Module, i: u32, mut f: impl FnMut(u32)) {
    let mut push = |v: V| {
        if let V::Inst(k) = v {
            f(k);
        }
    };
    match m.view_inst(i).1 {
        OpView::Bin(_, a, b)
        | OpView::Cmp(_, a, b)
        | OpView::Store(a, b)
        | OpView::AtomicRmw(_, a, b) => {
            push(a);
            push(b);
        }
        OpView::Cast(_, a) | OpView::Extract(a, _) | OpView::Load(a) => push(a),
        OpView::Select(a, b, c) | OpView::CmpXchg(a, b, c) => {
            push(a);
            push(b);
            push(c);
        }
        OpView::Gep(_, base, idx) => {
            push(base);
            for &v in idx {
                push(v);
            }
        }
        OpView::Call(_, args) => {
            for &v in args {
                push(v);
            }
        }
        OpView::Alloca(..) | OpView::Phi(_) => {}
    }
}

// ---- Loop-invariant & affine-IV preheader range hoisting ----

struct BoundedIv {
    iv: u32,
    init_v: V,
    bound_v: V,
    inclusive: bool,
    latch_guarded: bool,
    guard_bb: usize,
}

fn is_loop_invariant(v: V, header: usize, shape: &Shape, def_block: &FxHashMap<u32, usize>) -> bool {
    match v {
        V::Const(_) => true,
        V::Inst(i) => def_block
            .get(&i)
            .is_some_and(|&db| db != header && shape.dominates(db, header)),
        _ => false,
    }
}

fn handle_loop_invariant(
    hk: HeapKey,
    header: usize,
    shape: &Shape,
    def_block: &FxHashMap<u32, usize>,
) -> bool {
    match hk {
        HeapKey::Const(_) => true,
        HeapKey::Inst(idx) => is_loop_invariant(V::Inst(idx), header, shape, def_block),
    }
}

fn base_loop_invariant(
    bk: BaseKey,
    header: usize,
    shape: &Shape,
    def_block: &FxHashMap<u32, usize>,
) -> bool {
    match bk {
        BaseKey::Zero => true,
        BaseKey::Inst(bi) => is_loop_invariant(V::Inst(bi), header, shape, def_block),
    }
}

/// Matches an unsigned comparison `iv < bound` or `iv <= bound` (or reversed `bound > iv` / `bound >= iv`)
/// with `bound` loop-invariant for `header`. Returns `(bound_v, inclusive)`.
fn match_iv_upper_cmp(
    m: &Module,
    cond: V,
    target_var: u32,
    arm_is_true: bool,
    header: usize,
    shape: &Shape,
    def_block: &FxHashMap<u32, usize>,
) -> Option<(V, bool)> {
    let mut terms = Vec::new();
    if arm_is_true {
        collect_conjuncts(m, cond, &mut terms, 3);
    } else {
        collect_disjuncts(m, cond, &mut terms, 3);
    }
    for term in terms {
        let V::Inst(ci) = term else { continue };
        let OpView::Cmp(p, x, y) = m.view_inst(ci).1 else { continue };
        let eff_p = if arm_is_true {
            p
        } else {
            match p {
                pred::IULT => pred::IUGE,
                pred::IULE => pred::IUGT,
                pred::IUGT => pred::IULE,
                pred::IUGE => pred::IULT,
                _ => continue,
            }
        };
        let found = match eff_p {
            pred::IULT if x == V::Inst(target_var) => Some((y, false)),
            pred::IULE if x == V::Inst(target_var) => Some((y, true)),
            pred::IUGT if y == V::Inst(target_var) => Some((x, false)),
            pred::IUGE if y == V::Inst(target_var) => Some((x, true)),
            _ => None,
        };
        if let Some((bound_v, inclusive)) = found
            && is_loop_invariant(bound_v, header, shape, def_block)
        {
            return Some((bound_v, inclusive));
        }
    }
    None
}

/// Decomposes `off_v` as `base + iv * stride + delta` where `iv` is one of `ivs`, `stride >= 1`,
/// `base` is loop-invariant (or `Zero`), and `delta` is a constant `u32`.
fn match_affine_offset(
    m: &Module,
    off_v: V,
    ivs: &[BoundedIv],
    header: usize,
    shape: &Shape,
    def_block: &FxHashMap<u32, usize>,
) -> Option<(usize, BaseKey, u32, u32)> {
    let (top_base, delta) = decompose_offset_v3(m, off_v);
    let BaseKey::Inst(bi) = top_base else {
        return None;
    };
    // Helper: match `term` as `iv * stride` (or `iv << sh` or bare `iv`).
    let match_scaled_iv = |v: V| -> Option<(usize, u32)> {
        let V::Inst(id) = v else { return None };
        if let Some(pos) = ivs.iter().position(|b| b.iv == id) {
            return Some((pos, 1));
        }
        match m.view_inst(id).1 {
            OpView::Bin(Bin::Shl, a, b) => {
                let s = m.int_value(b)?;
                if !(1..32).contains(&s) {
                    return None;
                }
                let V::Inst(ai) = a else { return None };
                let pos = ivs.iter().position(|iv| iv.iv == ai)?;
                Some((pos, 1u32 << (s as u32)))
            }
            OpView::Bin(Bin::Mul, a, b) => {
                let (iv_v, stride) = if let Some(c) = m.int_value(b) {
                    (a, c as u32)
                } else {
                    (b, m.int_value(a)? as u32)
                };
                if stride == 0 {
                    return None;
                }
                let V::Inst(ai) = iv_v else { return None };
                let pos = ivs.iter().position(|iv| iv.iv == ai)?;
                Some((pos, stride))
            }
            _ => None,
        }
    };

    // Case 1: `iv * stride + delta` (zero base).
    if let Some((pos, stride)) = match_scaled_iv(V::Inst(bi)) {
        return Some((pos, BaseKey::Zero, stride, delta));
    }
    // Case 2: `base + iv * stride + delta` (or `iv * stride + base + delta`).
    if let OpView::Bin(Bin::Add, x, y) = m.view_inst(bi).1 {
        if let Some((pos, stride)) = match_scaled_iv(y)
            && is_loop_invariant(x, header, shape, def_block)
            && let V::Inst(b_inst) = x
        {
            return Some((pos, BaseKey::Inst(b_inst), stride, delta));
        }
        if let Some((pos, stride)) = match_scaled_iv(x)
            && is_loop_invariant(y, header, shape, def_block)
            && let V::Inst(b_inst) = y
        {
            return Some((pos, BaseKey::Inst(b_inst), stride, delta));
        }
    }
    None
}

/// Extracts `HeapKey` if `v` is an annotated resource-heap handle (`createHandleFromHeap(idx, 0)`).
fn resource_heap_key(m: &Module, v: V) -> Option<HeapKey> {
    let V::Inst(i) = v else { return None };
    let OpView::Call("dx.op.annotateHandle", args) = m.view_inst(i).1 else {
        return None;
    };
    let V::Inst(h) = *args.get(1)? else { return None };
    let OpView::Call("dx.op.createHandleFromHeap", hargs) = m.view_inst(h).1 else {
        return None;
    };
    if m.int_value(*hargs.get(2)?) != Some(0) {
        return None;
    }
    match *hargs.get(1)? {
        V::Const(c) => match m.view_const(c).1 {
            ConstView::Int(idx) => Some(HeapKey::Const(idx as u32)),
            _ => None,
        },
        V::Inst(idx) => Some(HeapKey::Inst(idx)),
        _ => None,
    }
}

/// If `inst` unconditionally dereferences a resource-heap descriptor (`res[idx]`) when executed,
/// returns its `HeapKey`.
fn inst_reads_resource_heap(m: &Module, inst: u32) -> Option<HeapKey> {
    let OpView::Call(name, args) = m.view_inst(inst).1 else {
        return None;
    };
    if !name.starts_with("dx.op.") {
        return None;
    }
    let code = args.first().and_then(|&c| m.int_value(c))? as u32;
    match code {
        59..=69 | 72..=74 | 78 | 79 | 81 | 139 | 140 => resource_heap_key(m, *args.get(1)?),
        _ => None,
    }
}

/// Whether `res[hk]` is ALREADY guaranteed to be dereferenced on every execution entering
/// loop header `header`, so reading `vm_heap_buf(res, <hk>)` in the loop preheader is never
/// speculative:
/// - either a strictly dominating non-skipped block `b` (`shape.dominates(b, header) && b != header`)
///   unconditionally executes a non-dead resource-heap op (or collapsed diamond) on `hk`, OR
/// - `header` itself unconditionally executes a non-dead resource-heap op (or collapsed diamond)
///   on `hk` before any `discard` (`dx.op.discard`, code 82).
fn handle_guaranteed_at_loop_entry(
    m: &Module,
    shape: &Shape,
    header: usize,
    hk: HeapKey,
    skipped_blocks: &FxHashSet<usize>,
    dead_insts: &FxHashSet<u32>,
    diamonds: &FxHashMap<usize, CollapsedDiamondV3>,
) -> bool {
    for &b in &shape.order {
        if skipped_blocks.contains(&b) || !shape.dominates(b, header) {
            continue;
        }
        let is_header = b == header;
        let mut saw_discard = false;
        for &inst in m.view_body(b) {
            if dead_insts.contains(&inst) {
                continue;
            }
            if is_header
                && let OpView::Call(name, args) = m.view_inst(inst).1
                && name.starts_with("dx.op.")
                && args.first().and_then(|&c| m.int_value(c)) == Some(82)
            {
                saw_discard = true;
                break;
            }
            if inst_reads_resource_heap(m, inst) == Some(hk) {
                return true;
            }
        }
        if !(is_header && saw_discard)
            && let Some(diamond) = diamonds.get(&b)
            && resource_heap_key(m, diamond.handle_v) == Some(hk)
        {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn discover_loop_hoists(
    m: &Module,
    shape: &Shape,
    pred_count: &[usize],
    def_block: &FxHashMap<u32, usize>,
    is_fragment: bool,
    skipped_blocks: &FxHashSet<usize>,
    vrl_slow_blocks: &FxHashSet<usize>,
    dead_insts: &FxHashSet<u32>,
    diamonds: &FxHashMap<usize, CollapsedDiamondV3>,
    guards: &[GuardFact],
    scaled_guards: &[ScaledGuardFact],
    loop_hoists: &mut FxHashMap<usize, Vec<LoopHoist>>,
    hoisted_op: &mut FxHashMap<u32, (usize, usize)>,
) {
    let mut next_hoist_id = 0usize;
    // Process outermost loops first (`shape.order` visits outer headers before inner headers) so
    // an invariant access gets hoisted as far out as possible.
    for &h in &shape.order {
        if !shape.loop_header[h] {
            continue;
        }
        let loop_blocks: Vec<usize> = shape
            .order
            .iter()
            .copied()
            .filter(|&b| shape.in_loop(b, h))
            .collect();
        let latches: Vec<usize> = loop_blocks
            .iter()
            .copied()
            .filter(|&b| successors(m.view_term(b)).contains(&h))
            .collect();

        // Discover canonical bounded IVs at header `h`.
        let mut bounded_ivs: Vec<BoundedIv> = Vec::new();
        for &phi in m.view_phis(h) {
            let OpView::Phi(inc) = m.view_inst(phi).1 else {
                continue;
            };
            let mut init_v: Option<V> = None;
            let mut next_v: Option<V> = None;
            let mut ok = true;
            for &(v, pred) in inc {
                if shape.backward(pred, h) {
                    if next_v.is_some_and(|nv| nv != v) {
                        ok = false;
                        break;
                    }
                    next_v = Some(v);
                } else {
                    if init_v.is_some_and(|iv| iv != v) {
                        ok = false;
                        break;
                    }
                    init_v = Some(v);
                }
            }
            let (Some(init_v), Some(next_v)) = (init_v, next_v) else {
                continue;
            };
            if !ok || !is_loop_invariant(init_v, h, shape, def_block) {
                continue;
            }
            // Verify `next_v = Add(phi, const step)` with `step > 0`.
            let V::Inst(ni) = next_v else { continue };
            let step_ok = match m.view_inst(ni).1 {
                OpView::Bin(Bin::Add, a, b) => {
                    (a == V::Inst(phi) && m.int_value(b).is_some_and(|c| (c as u32) > 0))
                        || (b == V::Inst(phi) && m.int_value(a).is_some_and(|c| (c as u32) > 0))
                }
                _ => false,
            };
            if !step_ok {
                continue;
            }
            // Pattern 1: header guard `CondBr(c, t, f)` where one arm stays in loop (`pred_count == 1`)
            // and the other exits loop.
            let mut found_bound = None;
            if let Some(Term::CondBr(c, t, f)) = m.view_term(h) {
                let t_in = shape.in_loop(t, h);
                let f_in = shape.in_loop(f, h);
                if t_in && !f_in && pred_count[t] == 1
                    && !(is_fragment && super::ops::is_demoting_discard_block(m, shape, f))
                    && let Some((bound_v, inclusive)) =
                        match_iv_upper_cmp(m, c, phi, true, h, shape, def_block)
                {
                    found_bound = Some((bound_v, inclusive, false, t));
                } else if f_in && !t_in && pred_count[f] == 1
                    && !(is_fragment && super::ops::is_demoting_discard_block(m, shape, t))
                    && let Some((bound_v, inclusive)) =
                        match_iv_upper_cmp(m, c, phi, false, h, shape, def_block)
                {
                    found_bound = Some((bound_v, inclusive, false, f));
                }
            }
            // Pattern 2: single-latch guard `CondBr(c, h, exit)` or `CondBr(c, exit, h)` checking
            // `next < bound` or `next <= bound`.
            if found_bound.is_none() && latches.len() == 1 {
                let latch = latches[0];
                if let Some(Term::CondBr(c, t, f)) = m.view_term(latch) {
                    if t == h && !shape.in_loop(f, h)
                        && let Some((bound_v, inclusive)) =
                            match_iv_upper_cmp(m, c, ni, true, h, shape, def_block)
                    {
                        found_bound = Some((bound_v, inclusive, true, h));
                    } else if f == h && !shape.in_loop(t, h)
                        && let Some((bound_v, inclusive)) =
                            match_iv_upper_cmp(m, c, ni, false, h, shape, def_block)
                    {
                        found_bound = Some((bound_v, inclusive, true, h));
                    }
                }
            }
            if let Some((bound_v, inclusive, latch_guarded, guard_bb)) = found_bound {
                bounded_ivs.push(BoundedIv {
                    iv: phi,
                    init_v,
                    bound_v,
                    inclusive,
                    latch_guarded,
                    guard_bb,
                });
            }
        }

        // Group candidate raw heap ops in `loop_blocks`:
        // Key 1: invariant `(handle, base)` -> `(handle_v, max_end, members)`
        // Key 2: affine `(handle, base, iv_pos, stride)` -> `(handle_v, max_end, members)`
        let mut inv_groups: Vec<(HeapKey, V, BaseKey, u32, FxHashSet<u32>)> = Vec::new();
        let mut aff_groups: Vec<(HeapKey, V, BaseKey, usize, u32, u32, FxHashSet<u32>)> = Vec::new();
        let mut guaranteed_hk: FxHashMap<HeapKey, bool> = FxHashMap::default();

        for &b in &loop_blocks {
            if skipped_blocks.contains(&b) || vrl_slow_blocks.contains(&b) {
                continue;
            }
            for &inst in m.view_body(b) {
                if dead_insts.contains(&inst) || hoisted_op.contains_key(&inst) {
                    continue;
                }
                let OpView::Call(name, args) = m.view_inst(inst).1 else {
                    continue;
                };
                if !name.starts_with("dx.op.") {
                    continue;
                }
                let Some(code) = args.first().and_then(|&c| m.int_value(c)).map(|c| c as u32) else {
                    continue;
                };
                if !matches!(code, 139 | 140) {
                    continue;
                }
                let Some(&handle_v) = args.get(1) else { continue };
                let Some(hk) = raw_heap_key(m, handle_v) else { continue };
                if !handle_loop_invariant(hk, h, shape, def_block) {
                    continue;
                }
                // Never speculate a `vm_heap_buf(res, <hk>)` read in the loop preheader unless
                // `res[hk]` is already guaranteed to be read on every entry into loop `h`.
                let guaranteed = *guaranteed_hk.entry(hk).or_insert_with(|| {
                    handle_guaranteed_at_loop_entry(m, shape, h, hk, skipped_blocks, dead_insts, diamonds)
                });
                if !guaranteed {
                    continue;
                }
                let Some(&off_v) = args.get(2) else { continue };
                let mask_idx = if code == 139 { 4 } else { 8 };
                let Some(mask) = args.get(mask_idx).and_then(|&v| m.int_value(v)) else {
                    continue;
                };
                let Some(width) = mask_span(mask) else { continue };
                if code == 139 && is_guarded_span(m, shape, b, hk, off_v, width, guards, scaled_guards)
                {
                    continue;
                }

                // Try loop-invariant `(handle, base)` first.
                let (base, delta) = decompose_offset_v3(m, off_v);
                if base_loop_invariant(base, h, shape, def_block) {
                    let end_byte = (delta as u64) + (width as u64);
                    let max_allowed = match base {
                        BaseKey::Zero => u32::MAX as u64,
                        BaseKey::Inst(_) => MAX_COALESCE_SPAN,
                    };
                    if end_byte > 0 && end_byte <= max_allowed {
                        let end_u32 = end_byte as u32;
                        if let Some(g) = inv_groups
                            .iter_mut()
                            .find(|g| g.0 == hk && g.2 == base)
                        {
                            g.3 = g.3.max(end_u32);
                            g.4.insert(inst);
                        } else {
                            let mut set = FxHashSet::default();
                            set.insert(inst);
                            inv_groups.push((hk, handle_v, base, end_u32, set));
                        }
                        continue;
                    }
                }

                // Try affine-IV offset `base + iv * stride + delta`.
                if let Some((iv_pos, aff_base, stride, aff_delta)) =
                    match_affine_offset(m, off_v, &bounded_ivs, h, shape, def_block)
                    && shape.dominates(bounded_ivs[iv_pos].guard_bb, b)
                {
                    let end_byte = (aff_delta as u64) + (width as u64);
                    if end_byte > 0 && end_byte <= MAX_COALESCE_SPAN {
                        let end_u32 = end_byte as u32;
                        if let Some(g) = aff_groups.iter_mut().find(|g| {
                            g.0 == hk && g.2 == aff_base && g.3 == iv_pos && g.4 == stride
                        }) {
                            g.5 = g.5.max(end_u32);
                            g.6.insert(inst);
                        } else {
                            let mut set = FxHashSet::default();
                            set.insert(inst);
                            aff_groups.push((hk, handle_v, aff_base, iv_pos, stride, end_u32, set));
                        }
                    }
                }
            }
        }

        // Materialize up to `MAX_HOISTS_PER_LOOP` guards, prioritizing affine groups then largest invariant groups.
        let mut hoists: Vec<LoopHoist> = Vec::new();
        for (hk, handle_v, aff_base, iv_pos, stride, max_end, members) in aff_groups {
            if hoists.len() >= MAX_HOISTS_PER_LOOP {
                break;
            }
            let iv = &bounded_ivs[iv_pos];
            let id = next_hoist_id;
            next_hoist_id += 1;
            for &op in &members {
                hoisted_op.insert(op, (h, id));
            }
            hoists.push(LoopHoist {
                id,
                handle_v,
                handle: hk,
                kind: LoopGuardKind::Affine {
                    base: aff_base,
                    init_v: iv.init_v,
                    bound_v: iv.bound_v,
                    inclusive: iv.inclusive,
                    latch_guarded: iv.latch_guarded,
                    stride,
                    max_end,
                },
            });
        }
        inv_groups.sort_by_key(|g| std::cmp::Reverse(g.4.len()));
        for (hk, handle_v, base, max_end, members) in inv_groups {
            if hoists.len() >= MAX_HOISTS_PER_LOOP {
                break;
            }
            let id = next_hoist_id;
            next_hoist_id += 1;
            for &op in &members {
                hoisted_op.insert(op, (h, id));
            }
            hoists.push(LoopHoist {
                id,
                handle_v,
                handle: hk,
                kind: LoopGuardKind::Invariant { base, max_end },
            });
        }

        if !hoists.is_empty() {
            loop_hoists.insert(h, hoists);
        }
    }
}

// ---- Wider same-BB coalescing (disjoint-OR + pure dx.op math intrinsics) ----

struct HeapOpInfo {
    inst: u32,
    handle_v: V,
    handle: HeapKey,
    base: BaseKey,
    end_byte: u64,
}

#[allow(clippy::too_many_arguments)]
fn inspect_coalesce_op_v3(
    m: &Module,
    shape: &Shape,
    block: usize,
    inst: u32,
    guards: &[GuardFact],
    scaled_guards: &[ScaledGuardFact],
    hoisted_op: &FxHashMap<u32, (usize, usize)>,
) -> Option<HeapOpInfo> {
    if hoisted_op.contains_key(&inst) {
        return None;
    }
    let OpView::Call(name, args) = m.view_inst(inst).1 else {
        return None;
    };
    if !name.starts_with("dx.op.") {
        return None;
    }
    let code = args.first().and_then(|&c| m.int_value(c))? as u32;
    if !matches!(code, 139 | 140) {
        return None;
    }
    let handle_v = *args.get(1)?;
    let handle = raw_heap_key(m, handle_v)?;
    let off_v = *args.get(2)?;
    let mask_idx = if code == 139 { 4 } else { 8 };
    let mask = m.int_value(*args.get(mask_idx)?)?;
    let width = mask_span(mask)?;

    if code == 139 && is_guarded_span(m, shape, block, handle, off_v, width, guards, scaled_guards) {
        return None;
    }

    let (base, delta) = decompose_offset_v3(m, off_v);
    let end_byte = (delta as u64) + (width as u64);
    let max_allowed = match base {
        BaseKey::Zero => u32::MAX as u64,
        BaseKey::Inst(_) => MAX_COALESCE_SPAN,
    };
    if end_byte == 0 || end_byte > max_allowed {
        return None;
    }
    Some(HeapOpInfo {
        inst,
        handle_v,
        handle,
        base,
        end_byte,
    })
}

/// Whether instruction `i` is pure (zero memory/barrier/discard/cache side effects) and can sit
/// between two ops of a coalesced `(handle, base)` run.
fn is_pure_between_v3(m: &Module, i: u32) -> bool {
    match m.view_inst(i).1 {
        OpView::Bin(..)
        | OpView::Cast(..)
        | OpView::Cmp(..)
        | OpView::Select(..)
        | OpView::Extract(..)
        | OpView::Call("dx.op.annotateHandle" | "dx.op.createHandleFromHeap", _) => true,
        OpView::Call(name, args) if name.starts_with("dx.op.") => {
            matches!(
                args.first().and_then(|&c| m.int_value(c)),
                Some(6..=56 | 130 | 131)
            )
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn find_coalesce_runs_v3(
    m: &Module,
    shape: &Shape,
    block: usize,
    body: &[u32],
    guards: &[GuardFact],
    scaled_guards: &[ScaledGuardFact],
    dead_insts: &FxHashSet<u32>,
    hoisted_op: &FxHashMap<u32, (usize, usize)>,
    def_block: &FxHashMap<u32, usize>,
) -> Vec<CoalesceRun> {
    let pos_in_block: FxHashMap<u32, usize> = body.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let defined_before = |v: Option<u32>, start: usize| -> bool {
        let Some(inst) = v else { return true };
        if def_block.get(&inst) == Some(&block) {
            pos_in_block.get(&inst).is_some_and(|&p| p < start)
        } else {
            true
        }
    };

    let mut runs = Vec::new();
    let mut k = 0usize;
    while k < body.len() {
        let inst = body[k];
        if dead_insts.contains(&inst) {
            k += 1;
            continue;
        }
        let Some(first) =
            inspect_coalesce_op_v3(m, shape, block, inst, guards, scaled_guards, hoisted_op)
        else {
            k += 1;
            continue;
        };
        let base_inst = match first.base {
            BaseKey::Zero => None,
            BaseKey::Inst(bi) => Some(bi),
        };
        let idx_inst = match first.handle {
            HeapKey::Const(_) => None,
            HeapKey::Inst(ii) => Some(ii),
        };
        if !defined_before(base_inst, k) || !defined_before(idx_inst, k) {
            k += 1;
            continue;
        }

        let mut last_pos = k;
        let mut max_end = first.end_byte as u32;
        let mut members = FxHashSet::default();
        members.insert(first.inst);

        let mut j = k + 1;
        while j < body.len() && j - k <= MAX_RUN_LEN {
            let ji = body[j];
            if dead_insts.contains(&ji) {
                j += 1;
                continue;
            }
            if let Some(op) =
                inspect_coalesce_op_v3(m, shape, block, ji, guards, scaled_guards, hoisted_op)
            {
                if op.handle == first.handle && op.base == first.base {
                    max_end = max_end.max(op.end_byte as u32);
                    last_pos = j;
                    members.insert(op.inst);
                    j += 1;
                    continue;
                }
                break;
            }
            if is_pure_between_v3(m, ji) {
                j += 1;
                continue;
            }
            break;
        }

        if members.len() >= 2 {
            runs.push(CoalesceRun {
                start: k,
                end: last_pos,
                handle_v: first.handle_v,
                handle: first.handle,
                base: first.base,
                max_end,
                members,
            });
            k = last_pos + 1;
        } else {
            k += 1;
        }
    }
    runs
}
