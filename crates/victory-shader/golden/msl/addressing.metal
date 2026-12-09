// == Addr::Wide ==
#include <metal_stdlib>
#if __METAL_VERSION__ < 320
#error "math_mode(safe) needs MSL 3.2"
#endif
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
using namespace metal;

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

// A buffer view: its base and its size in bytes (~0: a root descriptor, unbounded).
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
static inline uint vm_cas(device atomic_uint* p, uint expected, uint desired) {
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
static inline uint vm_fbshi(uint v) {
    uint x = as_type<int>(v) < 0 ? ~v : v;
    return x == 0u ? 0xFFFFFFFFu : clz(x);
}

#define VM_UAV_2 vm_table_buf(top, 64u)
[[max_total_threads_per_threadgroup(32)]]
kernel void vm_main(
    constant uchar* res [[buffer(0)]],
    constant uchar* smp [[buffer(1)]],
    constant uchar* top [[buffer(2)]],
    uint3 vm_tid [[thread_position_in_grid]],
    uint3 vm_gid [[threadgroup_position_in_grid]],
    uint3 vm_ltid [[thread_position_in_threadgroup]],
    uint vm_lidx [[thread_index_in_threadgroup]],
    uint vm_lane [[thread_index_in_simdgroup]],
    uint vm_lanes [[threads_per_simdgroup]])
{
uint v0, v3_4, v15_0, v15_1, v15_2, v15_3;
float v3_0, v3_1, v3_2, v3_3;
VBuf vm_d0;
const VCBuf vm_h0 = vm_heap_cbuf(res, 0x7u);
    uint vm_j = 0u;
    (void)vm_j;
v0 = vm_tid.x;
vm_d0 = vm_heap_buf(res, v0);
{
VBuf vm_b = vm_d0;
ulong vm_o = ulong(v0) * 16ul + ulong(0x8u);
v3_0 = as_type<float>(vm_ld(vm_b, vm_o + 0ul));
v3_1 = as_type<float>(0u);
v3_2 = as_type<float>(vm_ld(vm_b, vm_o + 8ul));
v3_3 = as_type<float>(0u);
v3_4 = 0u;
}
const float v4 = v3_0;
const uint v5 = as_type<uint>(v4);
const uint v6 = vm_tid.x;
{
VBuf vm_b = VM_UAV_2;
ulong vm_o = ulong(v6);
vm_st(vm_b, vm_o + 0ul, v5);
}
{
VBuf vm_b = vm_d0;
ulong vm_o = ulong(v0);
vm_st2(vm_b, vm_o + 8ul, uint2(0x3u, 0x4u));
}
{
VCBuf vm_b = vm_h0;
uint vm_o = 0x2u * 16u;
uint4 vm_v = vm_cld4(vm_b, ulong(vm_o));
v15_0 = vm_v.x;
v15_1 = vm_v.y;
v15_2 = vm_v.z;
v15_3 = vm_v.w;
}
const uint v16 = v15_0;
{
VBuf vm_b = VM_UAV_2;
ulong vm_o = ulong(v0);
vm_st(vm_b, vm_o + 0ul, v16);
}
return;
}
// == Addr::U32 ==
#include <metal_stdlib>
#if __METAL_VERSION__ < 320
#error "math_mode(safe) needs MSL 3.2"
#endif
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
using namespace metal;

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

// A buffer view: its base, its size in bytes, and `full`: a root descriptor, all 2^32 bytes the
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
static inline uint vm_cas(device atomic_uint* p, uint expected, uint desired) {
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
static inline uint vm_fbshi(uint v) {
    uint x = as_type<int>(v) < 0 ? ~v : v;
    return x == 0u ? 0xFFFFFFFFu : clz(x);
}

#define VM_UAV_2 vm_table_buf(top, 64u)
[[max_total_threads_per_threadgroup(32)]]
kernel void vm_main(
    constant uchar* res [[buffer(0)]],
    constant uchar* smp [[buffer(1)]],
    constant uchar* top [[buffer(2)]],
    uint3 vm_tid [[thread_position_in_grid]],
    uint3 vm_gid [[threadgroup_position_in_grid]],
    uint3 vm_ltid [[thread_position_in_threadgroup]],
    uint vm_lidx [[thread_index_in_threadgroup]],
    uint vm_lane [[thread_index_in_simdgroup]],
    uint vm_lanes [[threads_per_simdgroup]])
{
uint v0, v3_4, v15_0, v15_1, v15_2, v15_3;
float v3_0, v3_1, v3_2, v3_3;
VBuf vm_d0;
const VCBuf vm_h0 = vm_heap_cbuf(res, 0x7u);
    uint vm_j = 0u;
    (void)vm_j;
v0 = vm_tid.x;
vm_d0 = vm_heap_buf(res, v0);
{
VBuf vm_b = vm_d0;
uint vm_o = vm_off_mad(v0, 16u, 0x8u);
v3_0 = as_type<float>(vm_ld(vm_b, vm_o));
v3_1 = as_type<float>(0u);
v3_2 = as_type<float>(vm_ld(vm_b, vm_off_add(vm_o, 8u)));
v3_3 = as_type<float>(0u);
v3_4 = 0u;
}
const float v4 = v3_0;
const uint v5 = as_type<uint>(v4);
const uint v6 = vm_tid.x;
{
VBuf vm_b = VM_UAV_2;
uint vm_o = v6;
vm_st(vm_b, vm_o, v5);
}
{
VBuf vm_b = vm_d0;
uint vm_o = v0;
vm_st2(vm_b, vm_off_add(vm_o, 8u), uint2(0x3u, 0x4u));
}
{
VCBuf vm_b = vm_h0;
uint vm_o = vm_off_mad(0x2u, 16u, 0u);
uint4 vm_v = vm_cld4(vm_b, vm_o);
v15_0 = vm_v.x;
v15_1 = vm_v.y;
v15_2 = vm_v.z;
v15_3 = vm_v.w;
}
const uint v16 = v15_0;
{
VBuf vm_b = VM_UAV_2;
uint vm_o = v0;
vm_st(vm_b, vm_o, v16);
}
return;
}
