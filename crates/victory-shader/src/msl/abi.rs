//! The MSL side of MetalVI's compute and fragment ABI: the descriptor entry, the three bound buffers and
//! the helpers that read views the way MSC's code does, plus the top-level offsets of one
//! root signature as defines.

use std::fmt::Write;

use super::ops::assemble;
use super::{Addr, Binding, Location, MathMode, Options, Root, TexReadOpt, Unsupported, unsupported};

// The prelude in three parts: the descriptor entry, the buffer views and their bounds (one
// form per [`Addr`]), and the rest. Macros, so that each whole prelude is one literal.
macro_rules! prelude_head {
    () => {
        r#"using namespace metal;

// IRDescriptorTableEntry (victory_metal::ir::DescriptorEntry), 24 bytes:
//   +0  u64 gpu_va    buffer device address
//   +8  u64 view      texture / typed-buffer MTLResourceID
//   +16 u64 metadata  buffer: size in bytes in bits 0..31
// A null entry is all zero: size 0, so reads give 0 and writes are dropped.
// The metadata is read as two 32-bit words, never as one 64-bit load: AGX's load/store
// vectorizer joins equal-sized neighbours, and a 64-bit metadata load right after the
// texture handle at +8 became one <2 x i64> load whose handle half then needed an
// inttoptr to addrspace(1) that AGX's GlobalISel cannot legalize (MTLCompilerService
// SIGABRT). MSC's AIR never loads +8 and +16 of one entry at the same width either.
// The heaps and tables are `constant uchar*` and an entry is found by its byte offset
// (i * 24): through a `constant VEntry*` with a 64-bit integer field at +8, the texture
// handle read became a bitcast of an i64 slot to a pointer, which AGX folds into the
// same unlegalizable G_INTTOPTR. No struct here types +8 as an integer.
struct VEntry { device uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; };
struct VEntryC { constant uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; };
static_assert(sizeof(VEntry) == 24 && sizeof(VEntryC) == 24, "IRDescriptorTableEntry");
struct VPtr { device uchar* p; };
struct VCPtr { constant uchar* p; };
struct VTab { constant uchar* e; };
struct VTabC { constant uchar* e; };

"#
    };
}
macro_rules! prelude_buffers_wide {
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

// D3D bounds per dword: a read past the view gives 0, a write past it is dropped.
// Offsets are `ulong` so `index * stride + element + 4k` cannot wrap back into the view.
// `vm_fits`: bytes [off, off + n) lie in the view. One test that never forms `off + n`, so
// it cannot wrap for any `off` (an unbounded root view has size ~0).
static inline bool vm_fits(ulong size, ulong off, ulong n) { return size >= n && off <= size - n; }
static inline bool vm_in(ulong size, ulong off) { return vm_fits(size, off, 4ul); }
static inline uint vm_ld(VBuf b, ulong off) {
    return vm_in(b.size, off) ? *(device const uint*)(b.p + off) : 0u;
}
static inline void vm_st(VBuf b, ulong off, uint v) {
    if (vm_in(b.size, off)) { *(device uint*)(b.p + off) = v; }
}
static inline uint vm_cld(VCBuf b, ulong off) {
    return vm_in(b.size, off) ? *(constant uint*)(b.p + off) : 0u;
}
// Packed vectors need only dword alignment. The whole vector inside the view is one
// `vm_fits` test and one access. Otherwise the `_tail` helper keeps the per-dword bounds:
// past the view (off >= size) nothing; at its end (rem = size - off < the vector) each
// whole dword inside, the rest 0 or dropped. A lane is offset only once `rem` covers it,
// so the addition cannot wrap.
static inline uint4 vm_cld4_tail(VCBuf b, ulong off) {
    if (off >= b.size) return uint4(0u);
    ulong rem = b.size - off;
    return uint4(rem >= 4ul ? *(constant uint*)(b.p + off) : 0u,
                 rem >= 8ul ? *(constant uint*)(b.p + off + 4ul) : 0u,
                 rem >= 12ul ? *(constant uint*)(b.p + off + 8ul) : 0u,
                 0u);
}
static inline uint4 vm_cld4(VCBuf b, ulong off) {
    if (vm_fits(b.size, off, 16ul)) return uint4(*(constant packed_uint4*)(b.p + off));
    return vm_cld4_tail(b, off);
}
static inline uint4 vm_ld4_tail(VBuf b, ulong off) {
    if (off >= b.size) return uint4(0u);
    ulong rem = b.size - off;
    return uint4(rem >= 4ul ? *(device const uint*)(b.p + off) : 0u,
                 rem >= 8ul ? *(device const uint*)(b.p + off + 4ul) : 0u,
                 rem >= 12ul ? *(device const uint*)(b.p + off + 8ul) : 0u,
                 0u);
}
static inline uint4 vm_ld4(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 16ul)) return uint4(*(device const packed_uint4*)(b.p + off));
    return vm_ld4_tail(b, off);
}
// At most the first dword of a pair at the end of a view is inside: `vm_ld` of `off` alone.
static inline uint2 vm_ld2(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 8ul)) return uint2(*(device const packed_uint2*)(b.p + off));
    return uint2(vm_ld(b, off), 0u);
}
static inline void vm_st4_tail(VBuf b, ulong off, uint4 v) {
    if (off >= b.size) return;
    ulong rem = b.size - off;
    if (rem >= 4ul) *(device uint*)(b.p + off) = v.x;
    if (rem >= 8ul) *(device uint*)(b.p + off + 4ul) = v.y;
    if (rem >= 12ul) *(device uint*)(b.p + off + 8ul) = v.z;
}
static inline void vm_st4(VBuf b, ulong off, uint4 v) {
    if (vm_fits(b.size, off, 16ul)) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    vm_st4_tail(b, off, v);
}
static inline void vm_st2(VBuf b, ulong off, uint2 v) {
    if (vm_fits(b.size, off, 8ul)) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st(b, off, v.x);
}
"#
    };
}
macro_rules! prelude_buffers_u32 {
    () => {
        r#"// A buffer view: its base, its size in bytes, and `full`: a root descriptor, all 2^32 bytes the
// 32-bit offsets reach (its `size` 0xffffffff is then only a stand-in for `getDimensions`). A
// heap view of 0xffffffff bytes is not full: its last byte is 0xfffffffe.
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

// D3D bounds per dword: a read past the view gives 0, a write past it is dropped.
// Offsets are `uint` (AGX has no 64-bit integer ALU). A view's size is 32 bits, so an offset
// that does not fit 32 bits is past it: `vm_off_mad` (`mulhi`) and `vm_off_add` (carry) give
// 0xffffffff for one, and that offset passes no bounds test (size - n < 0xffffffff for n >= 1;
// a full view takes no n >= 2 at it) and stays 0xffffffff through `vm_off_add`. So no offset
// wraps back into a view.
static inline uint vm_off_add(uint a, uint b) { uint s = a + b; return s < a ? 0xffffffffu : s; }
static inline uint vm_off_mad(uint i, uint stride, uint e) { return mulhi(i, stride) != 0u ? 0xffffffffu : vm_off_add(i * stride, e); }
// `vm_fits`: bytes [off, off + n) lie in the view. One test that never forms `off + n`.
static inline bool vm_fits(uint size, uint off, uint n) { return size >= n && off <= size - n; }
static inline bool vm_in(uint size, uint off) { return vm_fits(size, off, 4u); }
// `vm_bfits`: the same for a view. A full one (2^32 bytes) holds [off, off + n), 1 <= n <= 16,
// when its last byte off + n - 1 does not pass 0xffffffff.
static inline bool vm_bfits(bool full, uint size, uint off, uint n) { return full ? off <= 0xffffffffu - (n - 1u) : vm_fits(size, off, n); }
static inline bool vm_bin(bool full, uint size, uint off) { return vm_bfits(full, size, off, 4u); }
static inline uint vm_ld(VBuf b, uint off) {
    return vm_bin(b.full, b.size, off) ? *(device const uint*)(b.p + off) : 0u;
}
static inline void vm_st(VBuf b, uint off, uint v) {
    if (vm_bin(b.full, b.size, off)) { *(device uint*)(b.p + off) = v; }
}
static inline uint vm_cld(VCBuf b, uint off) {
    return vm_bin(b.full, b.size, off) ? *(constant uint*)(b.p + off) : 0u;
}
// Packed vectors need only dword alignment. The whole vector inside the view is one
// `vm_fits` test and one access. Otherwise the `_tail` helper keeps the per-dword bounds:
// at the view's end each whole dword inside, the rest 0 or dropped. A lane is offset only
// once `vm_bfits` covers it, so the addition cannot wrap.
static inline uint4 vm_cld4_tail(VCBuf b, uint off) {
    return uint4(vm_bfits(b.full, b.size, off, 4u) ? *(constant uint*)(b.p + off) : 0u,
                 vm_bfits(b.full, b.size, off, 8u) ? *(constant uint*)(b.p + off + 4u) : 0u,
                 vm_bfits(b.full, b.size, off, 12u) ? *(constant uint*)(b.p + off + 8u) : 0u,
                 0u);
}
static inline uint4 vm_cld4(VCBuf b, uint off) {
    if (vm_bfits(b.full, b.size, off, 16u)) return uint4(*(constant packed_uint4*)(b.p + off));
    return vm_cld4_tail(b, off);
}
static inline uint4 vm_ld4_tail(VBuf b, uint off) {
    return uint4(vm_bfits(b.full, b.size, off, 4u) ? *(device const uint*)(b.p + off) : 0u,
                 vm_bfits(b.full, b.size, off, 8u) ? *(device const uint*)(b.p + off + 4u) : 0u,
                 vm_bfits(b.full, b.size, off, 12u) ? *(device const uint*)(b.p + off + 8u) : 0u,
                 0u);
}
static inline uint4 vm_ld4(VBuf b, uint off) {
    if (vm_bfits(b.full, b.size, off, 16u)) return uint4(*(device const packed_uint4*)(b.p + off));
    return vm_ld4_tail(b, off);
}
// At most the first dword of a pair at the end of a view is inside: `vm_ld` of `off` alone.
static inline uint2 vm_ld2(VBuf b, uint off) {
    if (vm_bfits(b.full, b.size, off, 8u)) return uint2(*(device const packed_uint2*)(b.p + off));
    return uint2(vm_ld(b, off), 0u);
}
static inline void vm_st4_tail(VBuf b, uint off, uint4 v) {
    if (vm_bfits(b.full, b.size, off, 4u)) *(device uint*)(b.p + off) = v.x;
    if (vm_bfits(b.full, b.size, off, 8u)) *(device uint*)(b.p + off + 4u) = v.y;
    if (vm_bfits(b.full, b.size, off, 12u)) *(device uint*)(b.p + off + 8u) = v.z;
}
static inline void vm_st4(VBuf b, uint off, uint4 v) {
    if (vm_bfits(b.full, b.size, off, 16u)) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    vm_st4_tail(b, off, v);
}
static inline void vm_st2(VBuf b, uint off, uint2 v) {
    if (vm_bfits(b.full, b.size, off, 8u)) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st(b, off, v.x);
}
"#
    };
}
macro_rules! prelude_tail_rest {
    () => {
        r#"static inline uint vm_cas(device atomic_uint* p, uint expected, uint desired) {
    uint e = expected;
    bool ok;
    do {
        e = expected;
        ok = atomic_compare_exchange_weak_explicit(p, &e, desired, memory_order_relaxed, memory_order_relaxed);
    } while (!ok && e == expected);
    return e;
}
static inline uint vm_cas_tg(threadgroup atomic_uint* p, uint expected, uint desired) {
    uint e = expected;
    bool ok;
    do {
        e = expected;
        ok = atomic_compare_exchange_weak_explicit(p, &e, desired, memory_order_relaxed, memory_order_relaxed);
    } while (!ok && e == expected);
    return e;
}

// Texture handles: the MTLResourceID at +8 of an entry.
template <typename T> struct VTexRef { T t; };
// A typed buffer's view starts aligned; its first element is this many elements in
// (metadata bits 32..39, as MSC reads them), and its width counts them.
static inline uint vm_skip(constant uchar* res, uint i) {
    return ((constant VEntry*)(res + ulong(i) * 24ul))->meta_hi & 0xffu;
}
template <typename T> static inline T vm_tex(constant uchar* res, uint i) {
    return ((constant VTexRef<T>*)(res + ulong(i) * 24ul + 8ul))->t;
}
// A texture entry's minimum LOD (ResourceMinLODClamp, or the finest level whose bytes are
// in): an f32 in metadata bits 0..31, as MSC reads it under
// IRCompatibilityFlagTextureMinLODClamp. A null entry gives 0.
static inline float vm_min_lod(constant uchar* res, uint i) {
    return as_type<float>(((constant VEntry*)(res + ulong(i) * 24ul))->meta_lo);
}

// Sampler entries (IRDescriptorTableSetSampler, victory_metal::ir::DescriptorEntry::sampler):
//   +0  u64 gpu_va    the sampler's MTLResourceID
//   +16 u64 metadata  its LOD bias, an f32 in bits 0..31
// The sampler heap is bound at buffer(1); a root signature's static samplers are a table
// of the same entries whose address is the top-level entry after the root parameters.
struct VSmpRef { sampler s; };
static inline sampler vm_smp(constant uchar* e, uint i) {
    return ((constant VSmpRef*)(e + ulong(i) * 24ul))->s;
}
static inline float vm_smp_bias(constant uchar* e, uint i) {
    return as_type<float>(((constant VEntry*)(e + ulong(i) * 24ul))->meta_lo);
}
static inline constant uchar* vm_smp_table(constant uchar* top, uint off) {
    return ((constant VTab*)(top + off))->e;
}
// D3D's array slice of a sample: the coordinate rounded to nearest even, clamped to the
// view's slices (a NaN gives slice 0, and so does a view without slices).
static inline uint vm_layer(float c, uint n) {
    return n == 0u ? 0u : uint(fmin(fmax(rint(c), 0.0f), float(n - 1u)));
}
// Memory fences without a threadgroup barrier (`atomic_thread_fence` is MSL 3.2; earlier
// versions call the underlying builtin directly). Keeping `#if` in the prelude leaves
// kernel and fragment bodies free of preprocessor directives so `lean::scope()` succeeds.
#if defined(__HAVE_ATOMIC_FENCE__)
static inline void vm_fence_tg_lds() { atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup); }
static inline void vm_fence_tg_uav() { atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_texture, memory_order_seq_cst, thread_scope_threadgroup); }
static inline void vm_fence_tg_all() { atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_texture | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup); }
static inline void vm_fence_dev_uav() { atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_texture, memory_order_seq_cst, thread_scope_device); }
static inline void vm_fence_dev_all() { atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_texture | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device); }
#else
static inline void vm_fence_tg_lds() { __metal_atomic_fence(int(mem_flags::mem_threadgroup), __METAL_MEMORY_ORDER_SEQ_CST__, __METAL_MEMORY_SCOPE_THREADGROUP__); }
static inline void vm_fence_tg_uav() { __metal_atomic_fence(int(mem_flags::mem_device | mem_flags::mem_texture), __METAL_MEMORY_ORDER_SEQ_CST__, __METAL_MEMORY_SCOPE_THREADGROUP__); }
static inline void vm_fence_tg_all() { __metal_atomic_fence(int(mem_flags::mem_device | mem_flags::mem_texture | mem_flags::mem_threadgroup), __METAL_MEMORY_ORDER_SEQ_CST__, __METAL_MEMORY_SCOPE_THREADGROUP__); }
static inline void vm_fence_dev_uav() { __metal_atomic_fence(int(mem_flags::mem_device | mem_flags::mem_texture), __METAL_MEMORY_ORDER_SEQ_CST__, __METAL_MEMORY_SCOPE_DEVICE__); }
static inline void vm_fence_dev_all() { __metal_atomic_fence(int(mem_flags::mem_device | mem_flags::mem_texture | mem_flags::mem_threadgroup), __METAL_MEMORY_ORDER_SEQ_CST__, __METAL_MEMORY_SCOPE_DEVICE__); }
#endif
"#
    };
}

macro_rules! prelude_bitfields_legacy {
    () => {
        r#"
// D3D bit-field semantics (offsets and widths taken mod 32; a zero width gives 0).
static inline uint vm_ubfe(uint width, uint offset, uint v) {
    uint w = width & 31u, o = offset & 31u;
    if (w == 0u) { return 0u; }
    return w + o < 32u ? (v << (32u - w - o)) >> (32u - w) : v >> o;
}
static inline uint vm_ibfe(uint width, uint offset, uint v) {
    uint w = width & 31u, o = offset & 31u;
    if (w == 0u) { return 0u; }
    return as_type<uint>(w + o < 32u ? as_type<int>(v << (32u - w - o)) >> (32u - w) : as_type<int>(v) >> o);
}
static inline uint vm_bfi(uint width, uint offset, uint insert, uint base) {
    uint w = width & 31u, o = offset & 31u;
    uint mask = ((1u << w) - 1u) << o;
    return ((insert << o) & mask) | (base & ~mask);
}
"#
    };
}

macro_rules! prelude_bitfields_native {
    () => {
        r#"
// D3D bit-field semantics via native Metal extract_bits/insert_bits (AGX bfeil/bfi).
static inline uint vm_ubfe(uint width, uint offset, uint v) {
    uint w = width & 31u, o = offset & 31u;
    return extract_bits(v, o, min(w, 32u - o));
}
static inline uint vm_ibfe(uint width, uint offset, uint v) {
    uint w = width & 31u, o = offset & 31u;
    return as_type<uint>(extract_bits(as_type<int>(v), o, min(w, 32u - o)));
}
static inline uint vm_bfi(uint width, uint offset, uint insert, uint base) {
    uint w = width & 31u, o = offset & 31u;
    return insert_bits(base, insert, o, min(w, 32u - o));
}
"#
    };
}

macro_rules! prelude_fbshi {
    () => {
        r#"static inline uint vm_fbshi(uint v) {
    uint x = as_type<int>(v) < 0 ? ~v : v;
    return x == 0u ? 0xFFFFFFFFu : clz(x);
}
"#
    };
}

macro_rules! prelude_tail {
    () => {
        concat!(prelude_tail_rest!(), prelude_bitfields_legacy!(), prelude_fbshi!())
    };
}

macro_rules! prelude_tail_bit {
    () => {
        concat!(prelude_tail_rest!(), prelude_bitfields_native!(), prelude_fbshi!())
    };
}

/// Everything before the defines, after the include and the [`MathMode`] pragmas, with
/// `ulong` buffer offsets ([`Addr::Wide`]). The transcendental and rounding calls the printer
/// emits are `metal::fast::*` on purpose: MSC's AIR calls the `air.fast_*` forms of the same
/// functions.
pub(super) const PRELUDE: &str = concat!(prelude_head!(), prelude_buffers_wide!(), prelude_tail!());

/// [`PRELUDE`] with `uint` buffer offsets ([`Addr::U32`]).
pub(super) const PRELUDE_U32: &str = concat!(prelude_head!(), prelude_buffers_u32!(), prelude_tail!());

/// [`PRELUDE`] with native AGX bitfield helpers (`VICTORY_SHADER_AGX_EXCHANGE_SLIM` `bit`).
const PRELUDE_BIT: &str = concat!(prelude_head!(), prelude_buffers_wide!(), prelude_tail_bit!());

/// [`PRELUDE_U32`] with native AGX bitfield helpers (`VICTORY_SHADER_AGX_EXCHANGE_SLIM` `bit`).
const PRELUDE_U32_BIT: &str = concat!(prelude_head!(), prelude_buffers_u32!(), prelude_tail_bit!());

/// The prelude's parts around its buffer helpers, for the lean form ([`super::lean`]).
const HEAD: &str = prelude_head!();
const BUFFERS_WIDE: &str = prelude_buffers_wide!();
const BUFFERS_U32: &str = prelude_buffers_u32!();
const TAIL: &str = prelude_tail!();
const TAIL_BIT: &str = prelude_tail_bit!();

const _: () = assert!(vm_bfits_widths_ok(BUFFERS_U32), "prelude_buffers_u32!: a vm_bfits call takes n outside 2..=16");

/// Whether every width `src` passes to `vm_bfits` lies in 2..=16. A full view's arm tests
/// `off <= 0xffffffff - (n - 1)`; with `n = 1` the saturated offset 0xffffffff that `vm_off_add`
/// / `vm_off_mad` give for one past 32 bits passes it, and an out-of-view byte reads the view's
/// last one (Z3: `scripts/formal/direct_msl_ps_u32_addr.py`). A call of `vm_bfits` or of the lean
/// `vm_cat`, which hands its width on, passes a literal (`4u`) in 2..=16 or that forwarded `n`;
/// and only `vm_fits`, `vm_bfits` and `vm_cat` take a `uint n` (so every `n` comes from a
/// checked call). Every U32 helper text that calls `vm_bfits` is checked at compile time.
pub(super) const fn vm_bfits_widths_ok(src: &str) -> bool {
    const CALLS: [&[u8]; 2] = [b"vm_bfits(", b"vm_cat("];
    const DEFS: [&[u8]; 3] = [
        b"vm_fits(uint size, uint off, uint n)",
        b"vm_bfits(bool full, uint size, uint off, uint n)",
        b"vm_cat(VCBuf b, uint off, uint n)",
    ];
    const fn at(s: &[u8], i: usize, what: &[u8]) -> bool {
        if i + what.len() > s.len() {
            return false;
        }
        let mut k = 0;
        while k < what.len() {
            if s[i + k] != what[k] {
                return false;
            }
            k += 1;
        }
        true
    }
    let s = src.as_bytes();
    let (mut takes_n, mut defs) = (0usize, 0usize);
    let mut i = 0;
    while i < s.len() {
        if at(s, i, b"uint n)") {
            takes_n += 1;
        }
        let mut d = 0;
        while d < DEFS.len() {
            if at(s, i, DEFS[d]) {
                defs += 1;
            }
            d += 1;
        }
        let (mut c, mut call) = (0, 0);
        while c < CALLS.len() {
            if at(s, i, CALLS[c]) && !at(s, i, DEFS[c + 1]) {
                call = CALLS[c].len();
            }
            c += 1;
        }
        if call == 0 {
            i += 1;
            continue;
        }
        // The closing parenthesis, and the last comma before it at the same depth.
        let mut j = i + call;
        let (mut depth, mut comma) = (0u32, usize::MAX);
        loop {
            if j >= s.len() {
                return false;
            }
            match s[j] {
                b'(' => depth += 1,
                b')' if depth == 0 => break,
                b')' => depth -= 1,
                b',' if depth == 0 => comma = j,
                _ => {}
            }
            j += 1;
        }
        if comma == usize::MAX {
            return false;
        }
        let mut k = comma + 1;
        while k < j && s[k] == b' ' {
            k += 1;
        }
        let forwarded = k + 1 == j && s[k] == b'n';
        let (mut n, mut digits) = (0u32, 0u32);
        while k < j && s[k].is_ascii_digit() && digits < 3 {
            n = n * 10 + (s[k] - b'0') as u32;
            digits += 1;
            k += 1;
        }
        let literal = digits != 0 && k + 1 == j && s[k] == b'u' && n >= 2 && n <= 16;
        if !forwarded && !literal {
            return false;
        }
        i = j;
    }
    takes_n == defs
}

const INCLUDE: &str = "#include <metal_stdlib>\n";

/// The lean form's buffer helpers for `addr`, in place of [`prelude`]'s.
/// Under `agx_uniform`, reuse the plain buffer prelude (which already has zero ternary
/// `b.p + off` pointer selects and keeps `b.p` in AGX `UReg64`).
fn lean_buffers(addr: Addr, agx_uniform: bool) -> &'static str {
    if agx_uniform {
        return match addr {
            Addr::Wide => BUFFERS_WIDE,
            Addr::U32 => BUFFERS_U32,
        };
    }
    match addr {
        Addr::Wide => super::lean::BUFFERS_WIDE,
        Addr::U32 => super::lean::BUFFERS_U32,
    }
}

/// The lean prelude of `addr`: [`prelude`] with the lean buffer helpers.
#[cfg(test)]
pub(super) fn lean_prelude(addr: Addr) -> String {
    [HEAD, lean_buffers(addr, false), TAIL].concat()
}

/// The longest root define [`source_with`] writes, newline included, for any `u8` register and
/// `u32` offset: the static samplers' (checked in `tests.rs`).
pub(super) const MAX_DEFINE: usize = "#define VM_STATIC_SMP vm_smp_table(top, 4294967295u)\n".len();

/// At most what [`source_with`] puts before a lean body of a program reading `roots` root
/// bindings: the include, either mode's pragmas, the lean prelude of `addr` (with the row helper
/// under `fast_bounds`) and the defines.
/// A body printed lean that fits the limit with this much before it is kept outright; past
/// that the shorter of the two layouts is printed ([`super::ops`] `laid_out`).
pub(super) fn lean_head_bound(
    addr: Addr,
    roots: usize,
    fast_bounds: bool,
    bounds_v2: bool,
    bounds_v3: bool,
    tex_read: TexReadOpt,
    agx_uniform: bool,
    agx_vec_ballot: super::AgxVecBallotOpt,
) -> usize {
    let pragmas = MathMode::Safe.pragmas().len().max(MathMode::Fast.pragmas().len());
    let tex_meta = super::tex_read::helper(tex_read).len();
    let tail = TAIL.len().max(TAIL_BIT.len());
    if bounds_v3 {
        let bv3_vec3 = super::bounds_v3::vec3_helpers(addr, agx_vec_ballot).len();
        let bv3_atomic = super::bounds_v3::atomic_helpers(addr, agx_vec_ballot).len();
        return INCLUDE.len()
            + pragmas
            + HEAD.len()
            + super::bounds_v3::buffers(addr, agx_uniform).len()
            + bv3_vec3
            + bv3_atomic
            + tail
            + tex_meta
            + 1
            + roots * MAX_DEFINE;
    }
    let rows = if fast_bounds {
        if agx_uniform {
            super::agx_uniform::rows(addr).len()
        } else {
            super::fast_bounds::rows(addr).len()
        }
    } else {
        0
    };
    let bv2 = if bounds_v2 { super::bounds_v2::helpers(addr).len() } else { 0 };
    let agx_vec = super::agx_vec_ballot::vec_helpers(addr, agx_vec_ballot).len();
    let agx_vec_bv2 = super::agx_vec_ballot::vec_bounds_v2_helpers(addr, agx_vec_ballot, bounds_v2).len();
    let agx_atomic = super::agx_vec_ballot::atomic_helpers(addr, agx_vec_ballot).len();
    INCLUDE.len()
        + pragmas
        + HEAD.len()
        + lean_buffers(addr, agx_uniform).len()
        + rows
        + bv2
        + agx_vec
        + agx_vec_bv2
        + agx_atomic
        + tail
        + tex_meta
        + 1
        + roots * MAX_DEFINE
}

/// The prelude of `addr`.
pub(super) fn prelude(addr: Addr) -> &'static str {
    match addr {
        Addr::Wide => PRELUDE,
        Addr::U32 => PRELUDE_U32,
    }
}

/// The include, `math`'s pragmas and the prelude of `options.addr` ([`prelude`]; the row helper
/// of [`super::fast_bounds`] at the end of its buffer helpers under `options.fast_bounds`), then the
/// defines of the root bindings a kernel or fragment reads, then its body: refused past
/// `options.source_limit`.
pub(super) fn source_with(
    roots: &[Root],
    body: &str,
    layout: &[Location],
    math: MathMode,
    options: Options,
) -> Result<String, Unsupported> {
    let mut defines = String::with_capacity(64 * roots.len());
    for &root in roots {
        let at = |b: Binding| layout.iter().find(|l| l.binding == b).map(|l| l.offset);
        let define = match root {
            Root::UserData => at(Binding::UserData).map(|o| format!("#define VM_UD_OFF {o}u")),
            Root::Cbv(n) => at(Binding::RootCbv(n))
                .map(|o| format!("#define VM_CBV_{n} vm_root_cbuf(top, {o}u)")),
            Root::Srv(n) => at(Binding::RootSrv(n))
                .map(|o| format!("#define VM_SRV_{n} vm_root_buf(top, {o}u)"))
                .or_else(|| {
                    at(Binding::TableSrv(n))
                        .map(|o| format!("#define VM_SRV_{n} vm_table_buf(top, {o}u)"))
                }),
            Root::Uav(n) => at(Binding::RootUav(n))
                .map(|o| format!("#define VM_UAV_{n} vm_root_buf(top, {o}u)"))
                .or_else(|| {
                    at(Binding::TableUav(n))
                        .map(|o| format!("#define VM_UAV_{n} vm_table_buf(top, {o}u)"))
                }),
            Root::StaticSamplers => at(Binding::StaticSamplers)
                .map(|o| format!("#define VM_STATIC_SMP vm_smp_table(top, {o}u)")),
        };
        let Some(define) = define else {
            return unsupported(format!("{root:?} is not in the top-level layout"));
        };
        let _ = writeln!(defines, "{define}");
    }
    // The body was printed within the limit; the whole source must be too.
    let bit = crate::agx_exchange_slim::mode().bit();
    let pragmas = math.pragmas_for(options.bounds_v3);
    let tex_meta = super::tex_read::helper(options.tex_read);
    if options.bounds_v3 {
        let buffers = super::bounds_v3::buffers(options.addr, options.agx_uniform);
        let bv3_vec3 = super::bounds_v3::vec3_helpers(options.addr, options.agx_vec_ballot);
        let bv3_atomic = super::bounds_v3::atomic_helpers(options.addr, options.agx_vec_ballot);
        let tail = if bit { TAIL_BIT } else { TAIL };
        let parts = [INCLUDE, pragmas, HEAD, buffers, bv3_vec3, bv3_atomic, tail, tex_meta, "\n", defines.as_str(), body];
        return assemble(&parts, options.source_limit);
    }
    let rows = if options.fast_bounds {
        if options.agx_uniform {
            super::agx_uniform::rows(options.addr)
        } else {
            super::fast_bounds::rows(options.addr)
        }
    } else {
        ""
    };
    let bv2 = if options.bounds_v2 { super::bounds_v2::helpers(options.addr) } else { "" };
    let agx_vec = super::agx_vec_ballot::vec_helpers(options.addr, options.agx_vec_ballot);
    let agx_vec_bv2 = super::agx_vec_ballot::vec_bounds_v2_helpers(
        options.addr,
        options.agx_vec_ballot,
        options.bounds_v2,
    );
    let agx_atomic = super::agx_vec_ballot::atomic_helpers(options.addr, options.agx_vec_ballot);
    if options.lean {
        let buffers = lean_buffers(options.addr, options.agx_uniform);
        let tail = if bit { TAIL_BIT } else { TAIL };
        let parts = [INCLUDE, pragmas, HEAD, buffers, rows, bv2, agx_vec, agx_vec_bv2, agx_atomic, tail, tex_meta, "\n", defines.as_str(), body];
        return assemble(&parts, options.source_limit);
    }
    let head = if bit {
        match options.addr {
            Addr::Wide => PRELUDE_BIT,
            Addr::U32 => PRELUDE_U32_BIT,
        }
    } else {
        prelude(options.addr)
    };
    assemble(&[INCLUDE, pragmas, head, rows, bv2, agx_vec, agx_vec_bv2, agx_atomic, tex_meta, "\n", defines.as_str(), body], options.source_limit)
}

#[cfg(test)]
mod bfits_tests {
    use super::vm_bfits_widths_ok as ok;

    #[test]
    fn every_u32_helper_text_passes_vm_bfits_a_width_of_two_to_sixteen() {
        for (name, src) in [
            ("abi BUFFERS_U32", super::BUFFERS_U32),
            ("lean BUFFERS_U32", super::super::lean::BUFFERS_U32),
            ("agx_vec_ballot VEC_U32", super::super::agx_vec_ballot::VEC_U32),
        ] {
            assert!(src.contains("vm_bfits(b.full"), "{name} calls vm_bfits");
            assert!(ok(src), "{name}");
        }
    }

    #[test]
    fn a_one_byte_or_unknown_width_on_a_full_view_is_refused() {
        // The definitions are not calls; their `n` is the width a checked call passes.
        assert!(ok("static inline bool vm_bfits(bool full, uint size, uint off, uint n) { return full ? 0u : vm_fits(size, off, n); }"));
        assert!(ok("static inline constant uchar* vm_cat(VCBuf b, uint off, uint n) { return vm_bfits(b.full, b.size, off, n) ? b.p : z; }"));
        assert!(ok("vm_cat(b, off, 4u)"));
        assert!(!ok("vm_cat(b, off, 1u)"));
        // A new helper that takes a width and hands it to `vm_bfits` unchecked.
        assert!(!ok("static inline bool vm_any(VBuf b, uint off, uint n) { return vm_bfits(b.full, b.size, off, n); }"));
        assert!(ok("vm_bfits(b.full, b.size, off, 2u) && vm_bfits(b.full, b.size, off + (4u), 16u)"));
        // n = 1 lets the saturated offset 0xffffffff pass a full view's arm.
        assert!(!ok("vm_bfits(b.full, b.size, off, 1u)"));
        assert!(!ok("vm_bfits(b.full, b.size, off, 0u)"));
        assert!(!ok("vm_bfits(b.full, b.size, off, 17u)"));
        assert!(!ok("vm_bfits(b.full, b.size, off, m)"));
        assert!(!ok("vm_bfits(b.full, b.size, off, 4u + k)"));
        assert!(!ok("vm_bfits(b.full, b.size, off, 0x4u)"));
        assert!(!ok("vm_bfits(b.full, b.size, off)"));
        assert!(!ok("vm_bfits(b.full, b.size, off, 4u"));
        assert!(!ok("vm_bfits(b.full, b.size, off, 8u) || vm_bfits(b.full, b.size, off, 1u)"));
    }
}
